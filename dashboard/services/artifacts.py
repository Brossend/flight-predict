"""Read compact repository reports without starting Spark."""

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "fp007-v1"
LOCAL_RELEASE = ROOT / "artifacts" / "releases" / RELEASE / "release_manifest.json"
GOLD = ROOT / "data/processed/ml_ready"
MODELS = ROOT / "artifacts/models"


class ArtifactError(ValueError):
    """A dashboard source could not be read."""


@st.cache_data(show_spinner=False)
def _read(path: Path, revision: tuple[int, int]):
    if path.suffix == ".csv":
        return pd.read_csv(path, keep_default_na=False)
    return json.loads(path.read_text(encoding="utf-8"))


def read(relative):
    path = ROOT / relative
    try:
        stat = path.stat()
        return _read(path, (stat.st_mtime_ns, stat.st_size))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Источник недоступен: {path.name}") from error


def report(stage, filename):
    return read(f"docs/fp-{stage:03d}/{filename}")


def overview_kpis():
    silver = report(4, "summary.json")
    gold = report(5, "summary.json")
    test = report(7, "test_metrics.json")
    registry = report(6, "experiment_results.csv")
    source = report(2, "manifest.json")
    return {
        "source_rows": silver["rows"],
        "eligible_rows": gold["rows"],
        "source_files": len(source["archives"]),
        "period": read("configs/pipeline.json")["raw_period"],
        "dimensions": gold["dimension"],
        "models": registry["id"].isin(["lr", "gbt"]).sum(),
        "roc_auc": test["roc_auc"],
        "pr_auc": test["pr_auc"],
        "release_id": test["release_id"],
    }


def latest_pipeline():
    try:
        latest = read("artifacts/pipeline/latest_run.json")
        run_id = latest["run_id"]
        if not re.fullmatch(r"run-[0-9A-Za-z-]+", run_id):
            raise ArtifactError("Некорректный идентификатор запуска")
        prefix = f"artifacts/pipeline/runs/{run_id}"
        return (
            "Локальный запуск",
            read(f"{prefix}/manifest.json"),
            read(f"{prefix}/stages.json"),
            read(f"{prefix}/metrics.json"),
        )
    except (ArtifactError, KeyError, TypeError):
        stages = report(8, "stage_results.csv")
        return (
            "Опубликованный исторический снимок FP-008",
            report(8, "pipeline_run_manifest.json"),
            {r.stage_id: {"status": r.real_run_status, "reason": r.real_skip_reason}
             for r in stages.itertuples()},
            report(8, "resource_metrics.json")["run_metrics"],
        )
