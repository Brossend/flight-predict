"""Atomic pipeline run state management, stage status tracking, and resume support."""

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

VALID_STATES = ("PENDING", "RUNNING", "SUCCESS", "SKIPPED", "FAILED", "BLOCKED")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically using a sibling temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def generate_run_id(prefix: str = "run") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}"


class PipelineRunStore:
    """Manage manifest, resolved config, stage statuses, metrics, and execution log for one run."""

    def __init__(self, state_root: Path, run_id: str) -> None:
        self.state_root = state_root.resolve()
        self.run_id = run_id
        self.run_dir = self.state_root / "runs" / run_id
        self.manifest_path = self.run_dir / "manifest.json"
        self.resolved_config_path = self.run_dir / "resolved_config.json"
        self.stages_path = self.run_dir / "stages.json"
        self.metrics_path = self.run_dir / "metrics.json"
        self.log_path = self.run_dir / "execution.log"
        self.latest_path = self.state_root / "latest_run.json"

    @classmethod
    def create(
        cls,
        state_root: Path,
        *,
        mode: str,
        stage_ids: list[str],
        resolved_config: dict,
        config_fingerprint: str,
        run_id: str | None = None,
    ) -> "PipelineRunStore":
        store = cls(state_root, run_id or generate_run_id(mode))
        store.run_dir.mkdir(parents=True, exist_ok=True)
        now = utc_now_iso()
        atomic_write_json(store.resolved_config_path, {
            "config_fingerprint": config_fingerprint,
            "resolved": resolved_config,
        })
        manifest = {
            "run_id": store.run_id,
            "mode": mode,
            "status": "RUNNING",
            "started_at": now,
            "finished_at": None,
            "config_fingerprint": config_fingerprint,
            "stage_order": stage_ids,
        }
        stages = {
            stage_id: {
                "stage_id": stage_id,
                "status": "PENDING",
                "started_at": None,
                "finished_at": None,
                "elapsed_seconds": None,
                "skip_reason": None,
                "input_fingerprints": {},
                "config_fingerprint": config_fingerprint,
                "output_artifacts": [],
                "error": None,
                "details": {},
            }
            for stage_id in stage_ids
        }
        atomic_write_json(store.manifest_path, manifest)
        atomic_write_json(store.stages_path, stages)
        atomic_write_json(store.metrics_path, {"run_id": store.run_id, "stages": {}, "resources": {}})
        store.log(f"START run_id={store.run_id} mode={mode} config_fingerprint={config_fingerprint}")
        store._update_latest(manifest)
        return store

    @classmethod
    def load(cls, state_root: Path, run_id: str | None = None) -> "PipelineRunStore":
        root = state_root.resolve()
        if run_id is None:
            latest_file = root / "latest_run.json"
            if not latest_file.is_file():
                raise FileNotFoundError(f"No latest_run.json found under {root}")
            run_id = json.loads(latest_file.read_text(encoding="utf-8"))["run_id"]
        store = cls(root, run_id)
        if not store.manifest_path.is_file() or not store.stages_path.is_file():
            raise FileNotFoundError(f"Pipeline run not found: {store.run_dir}")
        return store

    def read_manifest(self) -> dict:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def read_stages(self) -> dict:
        return json.loads(self.stages_path.read_text(encoding="utf-8"))

    def read_metrics(self) -> dict:
        return json.loads(self.metrics_path.read_text(encoding="utf-8"))

    def read_resolved_config(self) -> dict:
        return json.loads(self.resolved_config_path.read_text(encoding="utf-8"))

    def log(self, message: str) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        stamp = utc_now_iso()
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"[{stamp}] {message.rstrip()}\n")

    def _update_latest(self, manifest: dict) -> None:
        atomic_write_json(self.latest_path, {
            "run_id": manifest["run_id"],
            "mode": manifest["mode"],
            "status": manifest["status"],
            "started_at": manifest["started_at"],
            "finished_at": manifest["finished_at"],
            "config_fingerprint": manifest["config_fingerprint"],
            "run_dir": str(self.run_dir),
        })

    def update_stage(self, stage_id: str, **updates) -> dict:
        stages = self.read_stages()
        if stage_id not in stages:
            raise KeyError(f"Unknown stage_id in state store: {stage_id}")
        status = updates.get("status", stages[stage_id]["status"])
        if status not in VALID_STATES:
            raise ValueError(f"Invalid stage state: {status}")
        stages[stage_id].update(updates)
        atomic_write_json(self.stages_path, stages)
        return stages[stage_id]

    def mark_running(self, stage_id: str, input_fingerprints: dict | None = None) -> float:
        self.update_stage(
            stage_id,
            status="RUNNING",
            started_at=utc_now_iso(),
            finished_at=None,
            error=None,
            skip_reason=None,
            input_fingerprints=input_fingerprints or {},
        )
        self.log(f"STAGE {stage_id} RUNNING")
        return time.perf_counter()

    def mark_success(
        self,
        stage_id: str,
        started_perf: float,
        *,
        output_artifacts: list[str] | None = None,
        input_fingerprints: dict | None = None,
        details: dict | None = None,
    ) -> None:
        elapsed = round(time.perf_counter() - started_perf, 4)
        current = self.read_stages()[stage_id]
        self.update_stage(
            stage_id,
            status="SUCCESS",
            finished_at=utc_now_iso(),
            elapsed_seconds=elapsed,
            output_artifacts=output_artifacts or [],
            input_fingerprints=input_fingerprints if input_fingerprints is not None else current["input_fingerprints"],
            details=details or {},
            error=None,
        )
        self.log(f"STAGE {stage_id} SUCCESS elapsed={elapsed:.4f}s")

    def mark_skipped(
        self,
        stage_id: str,
        reason: str,
        *,
        output_artifacts: list[str] | None = None,
        input_fingerprints: dict | None = None,
        details: dict | None = None,
    ) -> None:
        now = utc_now_iso()
        self.update_stage(
            stage_id,
            status="SKIPPED",
            started_at=now,
            finished_at=now,
            elapsed_seconds=0.0,
            skip_reason=reason,
            output_artifacts=output_artifacts or [],
            input_fingerprints=input_fingerprints or {},
            details=details or {},
            error=None,
        )
        self.log(f"STAGE {stage_id} SKIPPED reason={reason}")

    def mark_failed(self, stage_id: str, started_perf: float, error: BaseException, details: dict | None = None) -> None:
        elapsed = round(time.perf_counter() - started_perf, 4)
        self.update_stage(
            stage_id,
            status="FAILED",
            finished_at=utc_now_iso(),
            elapsed_seconds=elapsed,
            error={"type": type(error).__name__, "message": str(error)},
            details=details or {},
        )
        self.log(f"STAGE {stage_id} FAILED {type(error).__name__}: {error}")

    def mark_blocked(self, stage_id: str, failed_dependency: str) -> None:
        now = utc_now_iso()
        self.update_stage(
            stage_id,
            status="BLOCKED",
            started_at=now,
            finished_at=now,
            elapsed_seconds=0.0,
            error={"type": "BlockedByDependency", "message": f"Blocked by failed dependency: {failed_dependency}"},
        )
        self.log(f"STAGE {stage_id} BLOCKED by={failed_dependency}")

    def record_metrics(self, stage_metrics: dict, resource_metrics: dict) -> None:
        atomic_write_json(self.metrics_path, {
            "run_id": self.run_id,
            "stages": stage_metrics,
            "resources": resource_metrics,
        })

    def finalize(self, status: str) -> dict:
        manifest = self.read_manifest()
        manifest["status"] = status
        manifest["finished_at"] = utc_now_iso()
        atomic_write_json(self.manifest_path, manifest)
        self._update_latest(manifest)
        self.log(f"FINISH run_id={self.run_id} status={status}")
        return manifest
