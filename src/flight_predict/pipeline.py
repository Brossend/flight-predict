"""FlightPredict end-to-end ML pipeline orchestrator, DAG planner, and CLI."""

import argparse
import json
import logging
import shutil
import sys
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from flight_predict.pipeline_artifacts import (
    build_test_report_integrity_receipt,
    load_trusted_checkpoint,
    verify_all_artifacts,
    verify_bronze,
    verify_eda,
    verify_gold,
    verify_release_lock,
    verify_silver,
    verify_test_evaluation,
    verify_training,
    verify_validation,
    write_test_report_integrity_receipt,
)
from flight_predict.pipeline_config import ResolvedPipelineConfig, resolve_pipeline_config
from flight_predict.pipeline_monitoring import build_historical_monitoring_report
from flight_predict.pipeline_runner import check_stage_resources, run_module_subprocess
from flight_predict.pipeline_state import PipelineRunStore

LOGGER = logging.getLogger(__name__)
PROTECTED_RELEASE_STAGES = frozenset({"release_lock", "test_evaluation", "release_verification"})
ACCEPTED_RELEASE_PROTECTED_STAGES = frozenset({
    "ingestion",
    "etl",
    "features",
    "training",
    "validation",
    "release_lock",
    "test_evaluation",
})


def _is_accepted_release_active(cfg: ResolvedPipelineConfig) -> bool:
    if cfg.active_release_id != "fp007-v1":
        return False
    release_dir = cfg.path("releases_dir") / "fp007-v1"
    return (
        (release_dir / "release_manifest.json").is_file()
        or (release_dir / "test_report.json").is_file()
        or load_trusted_checkpoint("fp007-v1", cfg=cfg) is not None
    )


@dataclass(frozen=True)
class StageSpec:
    """Declarative specification of one ML pipeline DAG stage."""

    stage_id: str
    dependencies: tuple[str, ...]
    input_artifacts: tuple[str, ...]
    output_artifacts: tuple[str, ...]
    command: str
    spark_profile: str | None
    success_criteria: str
    skip_rules: str
    rerun_rules: str


def build_dag(*, include_eda: bool = True) -> dict[str, StageSpec]:
    """Construct the acyclic stage dependency graph for FlightPredict."""
    stages = [
        StageSpec(
            stage_id="ingestion",
            dependencies=(),
            input_artifacts=("https://transtats.bts.gov/PREZIP/",),
            output_artifacts=("data/raw/bts/", "docs/data-acquisition/manifest.json"),
            command="python -m flight_predict.ingestion --start 2023-01 --end 2024-12",
            spark_profile=None,
            success_criteria="24 verified BTS ZIPs with matching sizes, columns, row counts, and SHA-256.",
            skip_rules="All 24 ZIPs exist, sizes and SHA-256 match manifest.json for configured period.",
            rerun_rules="Missing ZIP, SHA-256 mismatch, or changed raw_period.",
        ),
    ]
    if include_eda:
        stages.append(
            StageSpec(
                stage_id="eda",
                dependencies=("ingestion",),
                input_artifacts=("data/raw/bts/", "docs/data-acquisition/manifest.json"),
                output_artifacts=("docs/exploratory-analysis/summary.json",),
                command="python -m flight_predict.eda --physical-volume /mnt/c",
                spark_profile="default",
                success_criteria="EDA summary reconciles row and month counts with Bronze manifest.",
                skip_rules="summary.json exists, manifest_reconciled=true, and counts match Bronze.",
                rerun_rules="Bronze changed or summary.json missing/inconsistent.",
            )
        )
    stages.extend([
        StageSpec(
            stage_id="etl",
            dependencies=("ingestion",),
            input_artifacts=("data/raw/bts/", "docs/data-acquisition/manifest.json"),
            output_artifacts=("data/processed/flights/", "docs/data-processing/processed_manifest.json"),
            command="python -m flight_predict.etl --physical-volume /mnt/c",
            spark_profile="default",
            success_criteria="24 Snappy Parquet Silver v1 partitions with verified SHA-256.",
            skip_rules="Silver v1 partitions, partition receipts, codecs, and SHA-256 match Bronze.",
            rerun_rules="Bronze changed, Silver partition corrupted/missing, or schema version changed.",
        ),
        StageSpec(
            stage_id="features",
            dependencies=("etl",),
            input_artifacts=("data/processed/flights/", "docs/data-processing/processed_manifest.json"),
            output_artifacts=(
                "data/processed/ml_ready/",
                "data/processed/ml_ready/_preprocessor/",
                "docs/feature-engineering/feature_manifest.json",
            ),
            command="python -m flight_predict.gold --physical-volume /mnt/c",
            spark_profile="default",
            success_criteria="Gold v1 Parquet splits, 110-dim preprocessor, and SHA-256 verified.",
            skip_rules="Gold v1 files, preprocessor fingerprint, and Silver SHA-256 link verify.",
            rerun_rules="Silver changed, Gold/preprocessor corrupted, or feature schema changed.",
        ),
        StageSpec(
            stage_id="training",
            dependencies=("features",),
            input_artifacts=("data/processed/ml_ready/", "configs/training.json"),
            output_artifacts=("artifacts/models/", "docs/model-training/model_manifest.json"),
            command="python -m flight_predict.train --experiment suite",
            spark_profile="default",
            success_criteria="Saved dummy/lr/gbt models match Gold fingerprint, registry, and file SHA-256.",
            skip_rules="model_registry.json, model files SHA-256, and Gold input fingerprints match.",
            rerun_rules="Explicit candidate training only; never auto-retrains over Logistic Regression v1.",
        ),
        StageSpec(
            stage_id="validation",
            dependencies=("training",),
            input_artifacts=("data/processed/ml_ready/", "artifacts/models/"),
            output_artifacts=(
                "docs/model-evaluation/validation_metrics.json",
                "docs/model-evaluation/threshold_selection.json",
                "docs/model-evaluation/model_selection.json",
            ),
            command="python -m flight_predict.evaluate --phase validation --physical-volume /mnt/c",
            spark_profile="default",
            success_criteria="Validation threshold sweep, calibration, ROC/PR curves, and LR selection verified.",
            skip_rules="Validation artifacts exist, match LR metrics, and classification_rule is score > threshold.",
            rerun_rules="Explicit candidate evaluation only when no accepted release is locked.",
        ),
        StageSpec(
            stage_id="release_lock",
            dependencies=("validation",),
            input_artifacts=("artifacts/models/lr/", "docs/model-evaluation/validation_metrics.json"),
            output_artifacts=("artifacts/releases/fp007-v1/release_manifest.json",),
            command="python -m flight_predict.evaluate --phase validation --physical-volume /mnt/c",
            spark_profile=None,
            success_criteria="Immutable release_manifest.json with valid config_fingerprint locked before test.",
            skip_rules="release_manifest.json config_fingerprint, Gold, preprocessor, and LR model checksums verify.",
            rerun_rules="Forbidden for Logistic Regression v1; new candidates lock into separate release ID.",
        ),
        StageSpec(
            stage_id="test_evaluation",
            dependencies=("release_lock", "features"),
            input_artifacts=("data/processed/ml_ready/", "artifacts/releases/fp007-v1/release_manifest.json"),
            output_artifacts=(
                "artifacts/releases/fp007-v1/test_report.json",
                "artifacts/releases/fp007-v1/test_report_integrity.json",
                "docs/model-evaluation/test_metrics.json",
            ),
            command="python -m flight_predict.evaluate --phase test --physical-volume /mnt/c",
            spark_profile="default",
            success_criteria="Full test metrics, error analysis, and tamper-evident SHA-256 integrity receipt verified.",
            skip_rules="test_report.json, test_metrics.json, and test_report_integrity.json checksums match.",
            rerun_rules="Requires locked release; never re-tunes threshold or model on test.",
        ),
        StageSpec(
            stage_id="release_verification",
            dependencies=("release_lock", "test_evaluation"),
            input_artifacts=(
                "artifacts/releases/fp007-v1/release_manifest.json",
                "artifacts/releases/fp007-v1/test_report.json",
                "artifacts/releases/fp007-v1/test_report_integrity.json",
            ),
            output_artifacts=("docs/pipeline/release_integrity.json",),
            command="python -m flight_predict.pipeline --mode verify",
            spark_profile=None,
            success_criteria="All stage manifests, checksums, and immutable Logistic Regression v1 receipts verified.",
            skip_rules="Always confirms release integrity matches locked Logistic Regression v1 and test receipt.",
            rerun_rules="Runs whenever upstream test_evaluation or verification is requested.",
        ),
    ])
    return {spec.stage_id: spec for spec in stages}


def validate_and_order_dag(dag: dict[str, StageSpec]) -> list[str]:
    """Validate dependencies and return deterministic topological execution order; reject cycles."""
    for stage_id, spec in dag.items():
        if spec.stage_id != stage_id:
            raise ValueError(f"Mismatched stage_id key {stage_id} != {spec.stage_id}")
        for dep in spec.dependencies:
            if dep not in dag:
                raise ValueError(f"Stage '{stage_id}' depends on unknown stage '{dep}'")

    in_degree = {stage_id: len(spec.dependencies) for stage_id, spec in dag.items()}
    dependents = {stage_id: [] for stage_id in dag}
    for stage_id, spec in dag.items():
        for dep in spec.dependencies:
            dependents[dep].append(stage_id)

    queue = deque(stage_id for stage_id, deg in in_degree.items() if deg == 0)
    ordered = []
    while queue:
        current = queue.popleft()
        ordered.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(dag):
        remaining = sorted(set(dag) - set(ordered))
        raise ValueError(f"Cyclic dependency detected in pipeline DAG involving: {remaining}")
    return ordered


def downstream_closure(dag: dict[str, StageSpec], root_stage: str) -> set[str]:
    """Collect all stages transitively depending on root_stage."""
    dependents = {stage_id: [] for stage_id in dag}
    for stage_id, spec in dag.items():
        for dep in spec.dependencies:
            dependents[dep].append(stage_id)
    seen = set()
    queue = deque(dependents[root_stage])
    while queue:
        cur = queue.popleft()
        if cur not in seen:
            seen.add(cur)
            queue.extend(dependents[cur])
    return seen


def _stage_verifier(stage_id: str, cfg: ResolvedPipelineConfig, context: dict, *, check_zip_sha256: bool = True) -> dict:
    if stage_id == "ingestion":
        return verify_bronze(cfg, check_zip_sha256=check_zip_sha256)
    if stage_id == "eda":
        return verify_eda(cfg, context.get("ingestion"))
    if stage_id == "etl":
        return verify_silver(cfg, context.get("ingestion"))
    if stage_id == "features":
        return verify_gold(cfg, context.get("etl"))
    if stage_id == "training":
        return verify_training(cfg, context.get("features"))
    if stage_id == "validation":
        return verify_validation(cfg, context.get("training"))
    if stage_id == "release_lock":
        return verify_release_lock(cfg, context.get("features"), context.get("training"))
    if stage_id == "test_evaluation":
        return verify_test_evaluation(cfg, context["release_lock"])
    if stage_id == "release_verification":
        release_info = context["release_lock"]
        test_info = context["test_evaluation"]
        return {
            "release_id": release_info["release_id"],
            "config_fingerprint": release_info["config_fingerprint"],
            "test_report_sha256": test_info["test_report_sha256"],
            "test_metrics_sha256": test_info["test_metrics_sha256"],
            "artifacts": test_info["artifacts"],
        }
    raise KeyError(f"Unknown stage_id: {stage_id}")


def plan_pipeline(
    cfg: ResolvedPipelineConfig,
    *,
    dag: dict[str, StageSpec] | None = None,
    check_zip_sha256: bool = True,
) -> dict:
    """Inspect DAG, artifact integrity, and expected skips without mutating any data or models."""
    graph = dag or build_dag(include_eda=bool(cfg.resolved.get("include_eda_in_default_run", True)))
    order = validate_and_order_dag(graph)
    accepted_active = _is_accepted_release_active(cfg)
    context: dict[str, dict] = {}
    planned_rerun: set[str] = set()
    stage_plans = []

    for stage_id in order:
        spec = graph[stage_id]
        failed_deps = [dep for dep in spec.dependencies if dep in planned_rerun]
        if failed_deps:
            planned_rerun.add(stage_id)
            blocked_by_release = accepted_active and stage_id in ACCEPTED_RELEASE_PROTECTED_STAGES
            stage_plans.append({
                "stage_id": stage_id,
                "dependencies": list(spec.dependencies),
                "action": "BLOCKED_BY_ACCEPTED_RELEASE" if blocked_by_release else "RUN",
                "allowed_in_run": not blocked_by_release,
                "reason": (
                    f"blocked_by_accepted_release_dependency: {', '.join(failed_deps)}"
                    if blocked_by_release else f"upstream_requires_execution: {', '.join(failed_deps)}"
                ),
                "existing_artifacts_ok": False,
                "protected_release": stage_id in ACCEPTED_RELEASE_PROTECTED_STAGES,
            })
            continue
        try:
            info = _stage_verifier(stage_id, cfg, context, check_zip_sha256=check_zip_sha256)
            context[stage_id] = info
            stage_plans.append({
                "stage_id": stage_id,
                "dependencies": list(spec.dependencies),
                "action": "SKIP",
                "allowed_in_run": True,
                "reason": "verified_artifacts_and_config_match",
                "existing_artifacts_ok": True,
                "protected_release": stage_id in ACCEPTED_RELEASE_PROTECTED_STAGES,
                "output_artifacts": info.get("artifacts", list(spec.output_artifacts)),
            })
        except (FileNotFoundError, ValueError, KeyError) as error:
            # Check if release_verification can safely restore missing receipt from trusted checkpoint.
            can_restore_receipt = False
            if stage_id == "release_verification" and accepted_active and "release_lock" in context and "test_evaluation" in context:
                can_restore_receipt = True
            elif stage_id == "test_evaluation" and accepted_active and isinstance(error, FileNotFoundError) and "test_report_integrity.json" in str(error):
                try:
                    rel_dir = cfg.path("releases_dir") / cfg.active_release_id
                    trusted = load_trusted_checkpoint(cfg.active_release_id, cfg=cfg)
                    build_test_report_integrity_receipt(
                        rel_dir, cfg.path("evaluation_report") / "test_metrics.json",
                        context["release_lock"]["manifest"], trusted_checkpoint=trusted,
                    )
                    can_restore_receipt = True
                except (FileNotFoundError, ValueError, KeyError):
                    can_restore_receipt = False

            if can_restore_receipt:
                stage_plans.append({
                    "stage_id": stage_id,
                    "dependencies": list(spec.dependencies),
                    "action": "RESTORE_VERIFIED_RECEIPT",
                    "allowed_in_run": True,
                    "reason": "restore_trusted_integrity_receipt_only",
                    "existing_artifacts_ok": False,
                    "protected_release": True,
                })
                continue

            planned_rerun.add(stage_id)
            blocked_by_release = accepted_active and stage_id in ACCEPTED_RELEASE_PROTECTED_STAGES
            stage_plans.append({
                "stage_id": stage_id,
                "dependencies": list(spec.dependencies),
                "action": "BLOCKED_BY_ACCEPTED_RELEASE" if blocked_by_release else "RUN",
                "allowed_in_run": not blocked_by_release,
                "reason": (
                    f"accepted_release_protects_dependencies ({type(error).__name__}: {error}); "
                    "use --mode train-candidate-synthetic"
                    if blocked_by_release else f"{type(error).__name__}: {error}"
                ),
                "existing_artifacts_ok": False,
                "protected_release": stage_id in ACCEPTED_RELEASE_PROTECTED_STAGES,
            })

    return {
        "pipeline_version": cfg.resolved["pipeline_version"],
        "config_fingerprint": cfg.config_fingerprint,
        "active_release_id": cfg.active_release_id,
        "accepted_release_protected": accepted_active,
        "execution_order": order,
        "stages": stage_plans,
        "skipped_count": sum(1 for item in stage_plans if item["action"] == "SKIP"),
        "run_count": sum(1 for item in stage_plans if item["action"] in ("RUN", "RESTORE_VERIFIED_RECEIPT")),
        "blocked_count": sum(1 for item in stage_plans if item["action"] == "BLOCKED_BY_ACCEPTED_RELEASE"),
    }


def _default_stage_executor(stage_id: str, cfg: ResolvedPipelineConfig, work_dir: Path) -> dict:
    """Execute one production stage by delegating to existing FlightPredict modules."""
    vol_args = ["--physical-volume", str(cfg.physical_volume)] if cfg.physical_volume else []
    profile = cfg.resolved["stage_spark_profiles"].get(stage_id)
    if stage_id in ("ingestion", "etl", "features", "training", "validation", "release_lock", "test_evaluation") and _is_accepted_release_active(cfg):
        raise RuntimeError(
            f"Accepted release '{cfg.active_release_id}' protects dependency stage '{stage_id}' from modification; "
            "use an isolated candidate directory via '--mode train-candidate-synthetic'."
        )
    if stage_id == "ingestion":
        return run_module_subprocess(
            "flight_predict.ingestion",
            [
                "--start", cfg.resolved["raw_period"]["start"],
                "--end", cfg.resolved["raw_period"]["end"],
                "--directory", str(cfg.path("bronze_dir")),
                "--manifest", str(cfg.path("bronze_manifest")),
                *vol_args,
            ],
            cfg=cfg, spark_profile=profile, work_dir=work_dir,
        )
    if stage_id == "eda":
        return run_module_subprocess(
            "flight_predict.eda",
            [
                "--archives", str(cfg.path("bronze_dir")),
                "--manifest", str(cfg.path("bronze_manifest")),
                "--output", str(cfg.path("eda_report")),
                "--start", cfg.resolved["raw_period"]["start"],
                "--end", cfg.resolved["raw_period"]["end"],
                *vol_args,
            ],
            cfg=cfg, spark_profile=profile, work_dir=work_dir,
        )
    if stage_id == "etl":
        return run_module_subprocess(
            "flight_predict.etl",
            [
                "--archives", str(cfg.path("bronze_dir")),
                "--manifest", str(cfg.path("bronze_manifest")),
                "--output", str(cfg.path("silver_dir")),
                "--report", str(cfg.path("silver_report")),
                "--start", cfg.resolved["raw_period"]["start"],
                "--end", cfg.resolved["raw_period"]["end"],
                *vol_args,
            ],
            cfg=cfg, spark_profile=profile, work_dir=work_dir,
        )
    if stage_id == "features":
        return run_module_subprocess(
            "flight_predict.gold",
            [
                "--silver", str(cfg.path("silver_dir")),
                "--silver-manifest", str(cfg.path("silver_report") / "processed_manifest.json"),
                "--output", str(cfg.path("gold_dir")),
                "--report", str(cfg.path("gold_report")),
                *vol_args,
            ],
            cfg=cfg, spark_profile=profile, work_dir=work_dir,
        )
    if stage_id in ("training", "validation", "release_lock", "test_evaluation"):
        raise RuntimeError(
            f"Refusing hidden retraining or modification of locked release '{cfg.active_release_id}' "
            f"during stage '{stage_id}'. Use '--mode train-candidate' for isolated candidate runs."
        )
    if stage_id == "release_verification":
        release_dir = cfg.path("releases_dir") / cfg.active_release_id
        test_metrics_path = cfg.path("evaluation_report") / "test_metrics.json"
        release_manifest = json.loads((release_dir / "release_manifest.json").read_text(encoding="utf-8"))
        trusted = load_trusted_checkpoint(cfg.active_release_id, cfg=cfg)
        receipt = write_test_report_integrity_receipt(
            release_dir, test_metrics_path, release_manifest, trusted_checkpoint=trusted
        )
        return {"receipt": receipt}
    raise KeyError(f"Unknown stage_id: {stage_id}")


def run_pipeline(
    cfg: ResolvedPipelineConfig,
    *,
    mode: str = "run",
    run_id: str | None = None,
    stages_to_rebuild: tuple[str, ...] = (),
    dag: dict[str, StageSpec] | None = None,
    stage_executors: dict[str, Callable] | None = None,
    stage_verifiers: dict[str, Callable] | None = None,
    check_zip_sha256: bool = True,
) -> tuple[int, dict]:
    """Execute, resume, or explicitly rebuild pipeline stages with atomic state tracking."""
    if mode not in ("run", "resume", "rebuild"):
        raise ValueError(f"Unsupported execution mode: {mode}")
    graph = dag or build_dag(include_eda=bool(cfg.resolved.get("include_eda_in_default_run", True)))
    order = validate_and_order_dag(graph)
    state_root = cfg.path("pipeline_state_dir")
    check_stage_resources(cfg, state_root)

    accepted_active = _is_accepted_release_active(cfg)
    if mode == "rebuild":
        if not stages_to_rebuild:
            raise ValueError("--mode rebuild requires --stages")
        invalid = sorted(set(stages_to_rebuild) - set(graph))
        if invalid:
            raise ValueError(f"Unknown stage(s) for rebuild: {invalid}")
        if accepted_active:
            blocked_targets = sorted(set(stages_to_rebuild) & ACCEPTED_RELEASE_PROTECTED_STAGES)
            if blocked_targets:
                raise ValueError(
                    f"Refusing to rebuild dependency stage(s) {blocked_targets} of accepted release '{cfg.active_release_id}'; "
                    "use --mode train-candidate-synthetic in an isolated candidate directory."
                )

    if mode == "resume":
        store = PipelineRunStore.load(state_root, run_id=run_id)
        prior_manifest = store.read_manifest()
        if prior_manifest.get("config_fingerprint") != cfg.config_fingerprint:
            raise ValueError("Cannot resume run: resolved config_fingerprint has changed")
        prior_stages = store.read_stages()
        store.log(f"RESUME run_id={store.run_id}")
        store.finalize("RUNNING")
    else:
        store = PipelineRunStore.create(
            state_root,
            mode=mode,
            stage_ids=order,
            resolved_config=cfg.resolved,
            config_fingerprint=cfg.config_fingerprint,
            run_id=run_id,
        )
        prior_stages = {}

    rebuild_targets = set(stages_to_rebuild) if mode == "rebuild" else set()
    if rebuild_targets:
        for target in list(rebuild_targets):
            for dep_stage in downstream_closure(graph, target):
                if not (accepted_active and dep_stage in ACCEPTED_RELEASE_PROTECTED_STAGES):
                    rebuild_targets.add(dep_stage)

    context: dict[str, dict] = {}
    stage_metrics: dict[str, dict] = {}
    failed_stages: set[str] = set()
    blocked_stages: set[str] = set()
    executors = stage_executors or {}
    verifiers = stage_verifiers or {}

    with tempfile.TemporaryDirectory(prefix=f"pipeline-work-{store.run_id}-", dir=state_root) as run_work:
        work_dir = Path(run_work)
        for stage_id in order:
            spec = graph[stage_id]
            failed_deps = [dep for dep in spec.dependencies if dep in failed_stages or dep in blocked_stages]
            if failed_deps:
                blocked_stages.add(stage_id)
                store.mark_blocked(stage_id, failed_deps[0])
                stage_metrics[stage_id] = {"status": "BLOCKED", "elapsed_seconds": 0.0}
                continue

            verify_fn = verifiers.get(stage_id)
            def _verify() -> dict:
                if verify_fn is not None:
                    return verify_fn(cfg, context)
                return _stage_verifier(stage_id, cfg, context, check_zip_sha256=check_zip_sha256)

            should_force = stage_id in rebuild_targets
            resumed_ok = (
                mode == "resume"
                and prior_stages.get(stage_id, {}).get("status") in ("SUCCESS", "SKIPPED")
            )
            if not should_force:
                try:
                    info = _verify()
                    context[stage_id] = info
                    reason = "resumed_verified_stage" if resumed_ok else "verified_artifacts_and_config"
                    store.mark_skipped(
                        stage_id,
                        reason,
                        output_artifacts=info.get("artifacts", list(spec.output_artifacts)),
                        input_fingerprints={dep: context[dep] for dep in spec.dependencies if dep in context},
                        details={k: v for k, v in info.items() if k != "manifest"},
                    )
                    stage_metrics[stage_id] = {"status": "SKIPPED", "elapsed_seconds": 0.0}
                    continue
                except (FileNotFoundError, ValueError, KeyError) as verify_error:
                    # Safe restoration of missing test_report_integrity.json when original reports match trusted checkpoint.
                    if (
                        stage_id == "test_evaluation"
                        and accepted_active
                        and stage_executors is None
                        and isinstance(verify_error, FileNotFoundError)
                        and "test_report_integrity.json" in str(verify_error)
                        and "release_lock" in context
                    ):
                        rel_dir = cfg.path("releases_dir") / cfg.active_release_id
                        trusted = load_trusted_checkpoint(cfg.active_release_id, cfg=cfg)
                        try:
                            started = store.mark_running(stage_id)
                            write_test_report_integrity_receipt(
                                rel_dir,
                                cfg.path("evaluation_report") / "test_metrics.json",
                                context["release_lock"]["manifest"],
                                trusted_checkpoint=trusted,
                            )
                            verified_info = _verify()
                            context[stage_id] = verified_info
                            store.mark_success(
                                stage_id, started,
                                output_artifacts=verified_info.get("artifacts", list(spec.output_artifacts)),
                                details={"restored_trusted_receipt": True},
                            )
                            stage_metrics[stage_id] = {
                                "status": "SUCCESS",
                                "elapsed_seconds": store.read_stages()[stage_id]["elapsed_seconds"],
                            }
                            continue
                        except Exception as restore_error:
                            store.mark_failed(stage_id, started, restore_error)
                            failed_stages.add(stage_id)
                            stage_metrics[stage_id] = {
                                "status": "FAILED",
                                "elapsed_seconds": store.read_stages()[stage_id]["elapsed_seconds"],
                            }
                            continue

                    if (
                        accepted_active
                        and stage_executors is None
                        and stage_id in ACCEPTED_RELEASE_PROTECTED_STAGES
                    ):
                        err = RuntimeError(
                            f"Stage '{stage_id}' failed verification ({verify_error}) while accepted release "
                            f"'{cfg.active_release_id}' is active; refusing to overwrite dependencies or retrain. "
                            "Use '--mode train-candidate-synthetic' for isolated experiments."
                        )
                        started = store.mark_running(stage_id)
                        store.mark_failed(stage_id, started, err)
                        failed_stages.add(stage_id)
                        stage_metrics[stage_id] = {
                            "status": "FAILED",
                            "elapsed_seconds": store.read_stages()[stage_id]["elapsed_seconds"],
                        }
                        continue

            started = store.mark_running(
                stage_id,
                input_fingerprints={dep: list(context[dep].get("artifacts", [])) for dep in spec.dependencies if dep in context},
            )
            try:
                exec_fn = executors.get(stage_id)
                exec_details = exec_fn(cfg, context, work_dir) if exec_fn is not None else _default_stage_executor(stage_id, cfg, work_dir)
                verified_info = _verify()
                context[stage_id] = verified_info
                store.mark_success(
                    stage_id,
                    started,
                    output_artifacts=verified_info.get("artifacts", list(spec.output_artifacts)),
                    details={"execution": exec_details, "verified": {k: v for k, v in verified_info.items() if k != "manifest"}},
                )
                stage_metrics[stage_id] = {
                    "status": "SUCCESS",
                    "elapsed_seconds": store.read_stages()[stage_id]["elapsed_seconds"],
                }
            except Exception as error:
                store.mark_failed(stage_id, started, error)
                failed_stages.add(stage_id)
                stage_metrics[stage_id] = {
                    "status": "FAILED",
                    "elapsed_seconds": store.read_stages()[stage_id]["elapsed_seconds"],
                }

    final_resources = check_stage_resources(cfg, state_root)
    store.record_metrics(stage_metrics, final_resources)
    final_status = "FAILED" if failed_stages else "SUCCESS"
    manifest = store.finalize(final_status)
    return (1 if failed_stages else 0), {
        "manifest": manifest,
        "stages": store.read_stages(),
        "metrics": store.read_metrics(),
        "run_dir": str(store.run_dir),
    }


def generate_mermaid_dag(dag: dict[str, StageSpec] | None = None) -> str:
    """Render an editable Mermaid flowchart for the logical ML pipeline DAG."""
    graph = dag or build_dag(include_eda=True)
    lines = [
        "flowchart TD",
        '    ingestion["ingestion<br/>BTS ZIPs + manifest.json"]',
        '    eda["eda<br/>Профилирование данных"]',
        '    etl["etl<br/>Silver v1 (Parquet)"]',
        '    features["features<br/>Gold v1 + Preprocessor 110d"]',
        '    training["training<br/>Dummy, LR и GBT"]',
        '    validation["validation<br/>Порог, калибровка, ROC/PR"]',
        '    subgraph boundary ["Граница до test: фиксация конфигурации"]',
        '        release_lock["release_lock<br/>Logistic Regression v1"]',
        "    end",
        '    test_evaluation["test_evaluation<br/>Оценка test + test_report.json"]',
        '    release_verification["release_verification<br/>SHA-256 проверка целостности"]',
        '    error_handler[["Ошибка -> зависимые заблокированы -> возобновление"]]',
        "",
        "    ingestion --> eda",
        "    ingestion --> etl",
        "    etl --> features",
        "    features --> training",
        "    training --> validation",
        "    validation --> release_lock",
        "    release_lock --> test_evaluation",
        "    features --> test_evaluation",
        "    test_evaluation --> release_verification",
        "    release_lock --> release_verification",
        "    validation -. при ошибке .-> error_handler",
        "    test_evaluation -. при ошибке .-> error_handler",
    ]
    return "\n".join(lines) + "\n"


def _cli_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("plan", "verify", "run", "resume", "rebuild", "train-candidate", "train-candidate-synthetic", "monitor"),
        default="plan",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    parser.add_argument("--run-id", help="Run ID to resume in --mode resume")
    parser.add_argument("--stages", nargs="+", default=[], help="Stages to rebuild in --mode rebuild")
    parser.add_argument("--candidate-id", help="Isolated candidate ID for synthetic candidate training")
    parser.add_argument(
        "--candidate-source",
        choices=("synthetic", "real"),
        default="synthetic",
        help="Candidate data source; only 'synthetic' isolated execution is supported.",
    )
    parser.add_argument("--skip-zip-sha256", action="store_true", help="Skip full Bronze ZIP hashing in plan/verify")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        cfg = resolve_pipeline_config(args.config)
    except (OSError, ValueError) as error:
        print(json.dumps({"error": type(error).__name__, "message": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1

    if args.mode == "plan":
        result = plan_pipeline(cfg, check_zip_sha256=not args.skip_zip_sha256)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "verify":
        try:
            result = verify_all_artifacts(cfg, check_zip_sha256=not args.skip_zip_sha256)
        except (OSError, ValueError) as error:
            print(json.dumps({"status": "FAIL", "error": type(error).__name__, "message": str(error)}, ensure_ascii=False), file=sys.stderr)
            return 1
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "monitor":
        result = build_historical_monitoring_report(cfg)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.mode in ("train-candidate", "train-candidate-synthetic"):
        from flight_predict.pipeline_candidate import run_synthetic_candidate_pipeline

        if not args.candidate_id:
            parser.error(f"--mode {args.mode} requires --candidate-id")
        if args.candidate_source != "synthetic":
            print(
                json.dumps(
                    {
                        "error": "UnsupportedCandidateSource",
                        "message": (
                            "Обучение кандидата на новом реальном наборе недоступно; "
                            "поддерживается только изолированный синтетический режим (--candidate-source synthetic)."
                        ),
                        "requirements_for_real_independent_dataset": cfg.resolved["candidate_mode"][
                            "requirements_for_real_independent_dataset"
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2
        try:
            result = run_synthetic_candidate_pipeline(cfg, candidate_id=args.candidate_id)
        except (OSError, ValueError, RuntimeError) as error:
            print(json.dumps({"error": type(error).__name__, "message": str(error)}, ensure_ascii=False), file=sys.stderr)
            return 1
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(result["exit_code"])

    try:
        code, summary = run_pipeline(
            cfg,
            mode=args.mode,
            run_id=args.run_id,
            stages_to_rebuild=tuple(args.stages),
            check_zip_sha256=not args.skip_zip_sha256,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"error": type(error).__name__, "message": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(code)


if __name__ == "__main__":
    raise SystemExit(_cli_main())
