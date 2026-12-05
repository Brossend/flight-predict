"""Cryptographic artifact verification and tamper-evident test report receipts for FP-008."""

import json
from pathlib import Path

from flight_predict.etl import _file_sha256
from flight_predict.features import Preprocessor, fingerprint
from flight_predict.gold import RECEIPT as GOLD_RECEIPT, verify_silver as verify_silver_layer
from flight_predict.ingestion import month_range
from flight_predict.model_registry import model_files, read_json, verify_gold as verify_gold_layer
from flight_predict.pipeline_config import ResolvedPipelineConfig
from flight_predict.release import CLASSIFICATION_RULE, compute_release_fingerprint

INTEGRITY_RECEIPT_NAME = "test_report_integrity.json"
ACCEPTED_FP007_V1 = {
    "release_id": "fp007-v1",
    "algorithm": "Logistic Regression",
    "fp006_experiment_id": "lr",
    "feature_version": "fp005-v1",
    "feature_dimension": 110,
    "threshold": 0.225,
    "classification_rule": "score > threshold",
    "model_bytes": 6268,
    "spark_version": "4.1.4",
    "config_fingerprint": "a387bd80781624c5835b817a0538f5ff8a1db5d821aa008b64ebc187e2c67b1c",
}


def build_test_report_integrity_receipt(
    release_dir: Path,
    test_metrics_path: Path,
    release_manifest: dict,
) -> dict:
    """Compute SHA-256 integrity receipt over immutable test_report.json and test_metrics.json."""
    release_manifest_path = release_dir / "release_manifest.json"
    test_report_path = release_dir / "test_report.json"
    if not release_manifest_path.is_file():
        raise FileNotFoundError(f"Missing release manifest: {release_manifest_path}")
    if not test_report_path.is_file():
        raise FileNotFoundError(f"Missing test report: {test_report_path}")
    if not test_metrics_path.is_file():
        raise FileNotFoundError(f"Missing published test metrics: {test_metrics_path}")

    test_report = read_json(test_report_path)
    published = read_json(test_metrics_path)
    expected_fp = release_manifest["config_fingerprint"]
    if test_report.get("config_fingerprint") != expected_fp:
        raise ValueError("test_report.json config_fingerprint differs from release_manifest.json")
    if published.get("config_fingerprint") != expected_fp:
        raise ValueError("test_metrics.json config_fingerprint differs from release_manifest.json")

    report_metrics = test_report.get("test_metrics")
    if not isinstance(report_metrics, dict):
        raise ValueError("test_report.json is missing test_metrics")
    for key, value in report_metrics.items():
        if key not in published:
            raise ValueError(f"Published test_metrics.json missing field '{key}'")
        if isinstance(value, float):
            if abs(float(published[key]) - value) > 1e-12:
                raise ValueError(f"Published test_metrics.json differs on '{key}'")
        elif published[key] != value:
            raise ValueError(f"Published test_metrics.json differs on '{key}'")

    return {
        "release_id": release_manifest["release_id"],
        "config_fingerprint": expected_fp,
        "release_manifest_sha256": _file_sha256(release_manifest_path),
        "test_report_sha256": _file_sha256(test_report_path),
        "test_report_bytes": test_report_path.stat().st_size,
        "test_metrics_sha256": _file_sha256(test_metrics_path),
        "test_metrics_bytes": test_metrics_path.stat().st_size,
        "test_metrics_canonical_sha256": fingerprint(report_metrics),
    }


def write_test_report_integrity_receipt(
    release_dir: Path,
    test_metrics_path: Path,
    release_manifest: dict,
) -> dict:
    """Create or verify existing separate integrity receipt without mutating release_manifest.json."""
    receipt = build_test_report_integrity_receipt(release_dir, test_metrics_path, release_manifest)
    receipt_path = release_dir / INTEGRITY_RECEIPT_NAME
    if receipt_path.exists():
        existing = read_json(receipt_path)
        if existing != receipt:
            raise ValueError("Existing test_report_integrity.json differs from current test artifacts")
        return existing
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def verify_test_report_integrity_receipt(
    release_dir: Path,
    test_metrics_path: Path,
    release_manifest: dict,
) -> dict:
    """Verify test_report.json and test_metrics.json against test_report_integrity.json."""
    receipt_path = release_dir / INTEGRITY_RECEIPT_NAME
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Missing test report integrity receipt: {receipt_path}")
    stored = read_json(receipt_path)
    computed = build_test_report_integrity_receipt(release_dir, test_metrics_path, release_manifest)
    for key in (
        "release_id",
        "config_fingerprint",
        "release_manifest_sha256",
        "test_report_sha256",
        "test_report_bytes",
        "test_metrics_sha256",
        "test_metrics_bytes",
        "test_metrics_canonical_sha256",
    ):
        if stored.get(key) != computed.get(key):
            raise ValueError(
                f"Test report integrity violation on '{key}': expected {stored.get(key)}, got {computed.get(key)}"
            )
    return stored


def verify_bronze(cfg: ResolvedPipelineConfig, *, check_zip_sha256: bool = True) -> dict:
    """Verify Bronze manifest and all raw BTS ZIP archives."""
    bronze_dir = cfg.path("bronze_dir")
    manifest_path = cfg.path("bronze_manifest")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bronze manifest missing: {manifest_path}")
    manifest = read_json(manifest_path)
    start = cfg.resolved["raw_period"]["start"]
    end = cfg.resolved["raw_period"]["end"]
    expected_months = month_range(start, end)
    archives = manifest.get("archives", [])
    by_month = {item["month"]: item for item in archives}
    if [item["month"] for item in archives] != expected_months:
        raise ValueError(f"Bronze manifest months differ from configured {start}..{end}")

    total_rows = 0
    total_zip_bytes = 0
    for month in expected_months:
        item = by_month[month]
        if item.get("status") != "verified":
            raise ValueError(f"Bronze archive {month} is not verified")
        zip_path = bronze_dir / item["filename"]
        if not zip_path.is_file():
            raise FileNotFoundError(f"Bronze ZIP missing: {zip_path}")
        if zip_path.stat().st_size != item["zip_bytes"]:
            raise ValueError(f"Bronze ZIP size mismatch for {month}")
        if check_zip_sha256 and _file_sha256(zip_path) != item["sha256"]:
            raise ValueError(f"Bronze ZIP SHA-256 mismatch for {month}")
        total_rows += int(item["rows"])
        total_zip_bytes += int(item["zip_bytes"])

    return {
        "months": len(expected_months),
        "rows": total_rows,
        "zip_bytes": total_zip_bytes,
        "manifest_sha256": fingerprint(manifest),
        "artifacts": [str(manifest_path), str(bronze_dir)],
    }


def verify_eda(cfg: ResolvedPipelineConfig, bronze_info: dict | None = None) -> dict:
    """Verify EDA summary and reconciliation with Bronze."""
    eda_dir = cfg.path("eda_report")
    summary_path = eda_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"EDA summary missing: {summary_path}")
    summary = read_json(summary_path)
    if not summary.get("manifest_reconciled"):
        raise ValueError("EDA summary is not manifest_reconciled")
    if bronze_info is not None:
        if int(summary["period"]["months"]) != bronze_info["months"]:
            raise ValueError("EDA month count disagrees with Bronze")
        if int(summary["population"]["rows"]) != bronze_info["rows"]:
            raise ValueError("EDA row count disagrees with Bronze")
    return {
        "rows": int(summary["population"]["rows"]),
        "eligible": int(summary["population"]["eligible"]),
        "summary_sha256": fingerprint(summary),
        "artifacts": [str(summary_path)],
    }


def verify_silver(cfg: ResolvedPipelineConfig, bronze_info: dict | None = None) -> dict:
    """Verify Silver Parquet/Snappy partitions, receipts, and SHA-256 checksums."""
    silver_dir = cfg.path("silver_dir")
    silver_manifest_path = cfg.path("silver_report") / "processed_manifest.json"
    if not silver_manifest_path.is_file():
        raise FileNotFoundError(f"Silver manifest missing: {silver_manifest_path}")
    manifest, digest = verify_silver_layer(silver_dir, silver_manifest_path)
    if manifest["schema_version"] != cfg.resolved["schemas"]["silver_version"]:
        raise ValueError("Silver schema version mismatch")
    rows = sum(int(part["quality"]["rows"]) for part in manifest["partitions"])
    if bronze_info is not None and rows != bronze_info["rows"]:
        raise ValueError(f"Silver rows ({rows}) differ from Bronze rows ({bronze_info['rows']})")
    return {
        "partitions": len(manifest["partitions"]),
        "rows": rows,
        "silver_manifest_sha256": digest,
        "artifacts": [str(silver_manifest_path), str(silver_dir)],
    }


def verify_gold(cfg: ResolvedPipelineConfig, silver_info: dict | None = None) -> dict:
    """Verify Gold Parquet/Snappy files, receipts, and FP-005 preprocessor integrity."""
    gold_dir = cfg.path("gold_dir")
    gold_manifest_path = cfg.path("gold_report") / "feature_manifest.json"
    if not gold_manifest_path.is_file():
        raise FileNotFoundError(f"Gold manifest missing: {gold_manifest_path}")
    if not (gold_dir / GOLD_RECEIPT).is_file():
        raise FileNotFoundError(f"Gold receipt missing: {gold_dir / GOLD_RECEIPT}")

    identity, manifest = verify_gold_layer(gold_dir, gold_manifest_path)
    if silver_info is not None and manifest["silver_manifest_sha256_canonical"] != silver_info["silver_manifest_sha256"]:
        raise ValueError("Gold silver_manifest_sha256_canonical disagrees with Silver")

    expected_version = cfg.resolved["schemas"]["feature_version"]
    expected_dim = int(cfg.resolved["schemas"]["feature_dimension"])
    if identity["feature_version"] != expected_version:
        raise ValueError(f"Gold feature version {identity['feature_version']} != {expected_version}")

    preprocessor_dir = cfg.path("preprocessor_dir")
    params = read_json(preprocessor_dir / "parameters.json")
    param_copy = {k: v for k, v in params.items() if k != "fingerprint"}
    if params.get("version") != expected_version or fingerprint(param_copy) != params.get("fingerprint"):
        raise ValueError("Preprocessor parameter fingerprint verification failed")
    if params.get("fingerprint") != identity["preprocessor_fingerprint"]:
        raise ValueError("Preprocessor fingerprint disagrees with Gold manifest")
    if len(params.get("component_order", [])) != expected_dim:
        raise ValueError(f"Preprocessor dimension != {expected_dim}")

    rows = sum(int(split["rows"]) for split in manifest["splits"])
    return {
        "rows": rows,
        "dimension": expected_dim,
        "identity": identity,
        "splits": manifest["splits"],
        "artifacts": [str(gold_manifest_path), str(gold_dir), str(preprocessor_dir)],
    }


def verify_training(cfg: ResolvedPipelineConfig, gold_info: dict | None = None) -> dict:
    """Verify saved FP-006 model releases, file SHA-256 checksums, and registry."""
    models_dir = cfg.path("models_dir")
    registry_path = models_dir / "model_registry.json"
    if not registry_path.is_file():
        raise FileNotFoundError(f"Model registry missing: {registry_path}")
    registry = read_json(registry_path).get("experiments", [])
    releases = [path.parent for path in sorted(models_dir.glob("*/experiment.json")) if not path.parent.name.startswith(".")]
    if not releases:
        raise FileNotFoundError(f"No model releases found under {models_dir}")
    records = [read_json(path / "experiment.json") for path in releases]
    if registry != records:
        raise ValueError("model_registry.json differs from saved experiment.json files")

    by_id = {}
    for release_dir, record in zip(releases, records, strict=True):
        if gold_info is not None and record["input"] != gold_info["identity"]:
            raise ValueError(f"Model {record['id']} input fingerprint differs from Gold")
        actual_files = model_files(release_dir / "model") if record["algorithm"] != "dummy" else {}
        if actual_files != record["files"]:
            raise ValueError(f"Model {record['id']} files differ from experiment.json SHA-256")
        if not (release_dir / "evaluation.json").is_file():
            raise FileNotFoundError(f"Missing evaluation.json for {record['id']}")
        by_id[record["id"]] = record

    for required in ("dummy", "lr"):
        if required not in by_id:
            raise FileNotFoundError(f"Required model '{required}' missing from {models_dir}")

    training_report = cfg.path("training_report")
    model_manifest_path = training_report / "model_manifest.json"
    if not model_manifest_path.is_file():
        raise FileNotFoundError(f"Training model_manifest.json missing: {model_manifest_path}")
    manifest = read_json(model_manifest_path)
    for model_id, entry in manifest.items():
        if model_id not in by_id or entry["files"] != by_id[model_id]["files"]:
            raise ValueError(f"Training model_manifest.json disagrees with {model_id}")

    return {
        "models": sorted(by_id),
        "lr_files": by_id["lr"]["files"],
        "lr_metrics": by_id["lr"]["metrics"],
        "artifacts": [str(registry_path), str(model_manifest_path)],
    }


def verify_validation(cfg: ResolvedPipelineConfig, training_info: dict | None = None) -> dict:
    """Verify FP-007 Phase A validation reports without touching test."""
    eval_dir = cfg.path("evaluation_report")
    required_files = [
        eval_dir / name
        for name in (
            "model_selection.json",
            "threshold_selection.json",
            "validation_metrics.json",
            "threshold_metrics.csv",
            "roc_curve.csv",
            "precision_recall_curve.csv",
        )
    ]
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing validation artifact: {path}")

    val_metrics = read_json(eval_dir / "validation_metrics.json")
    thr_sel = read_json(eval_dir / "threshold_selection.json")
    model_sel = read_json(eval_dir / "model_selection.json")
    if model_sel.get("selected_model") != "lr":
        raise ValueError(f"Unexpected selected_model: {model_sel.get('selected_model')}")
    if val_metrics.get("classification_rule") != CLASSIFICATION_RULE:
        raise ValueError("Invalid classification rule in validation_metrics.json")
    if float(val_metrics["threshold"]) != float(thr_sel["optimal_f1"]["threshold"]):
        raise ValueError("validation_metrics.json threshold disagrees with threshold_selection.json")
    if training_info is not None:
        if abs(val_metrics["pr_auc"] - training_info["lr_metrics"]["pr_auc"]) > 1e-4:
            raise ValueError("Validation PR-AUC disagrees with FP-006 LR metric")
    return {
        "selected_model": model_sel["selected_model"],
        "threshold": float(val_metrics["threshold"]),
        "validation_f1": float(val_metrics["f1"]),
        "validation_ece": float(val_metrics["ece"]),
        "artifacts": [str(p) for p in required_files],
    }


def verify_release_lock(cfg: ResolvedPipelineConfig, gold_info: dict | None = None, training_info: dict | None = None) -> dict:
    """Verify locked release manifest and ensure accepted fp007-v1 remains immutable."""
    release_id = cfg.active_release_id
    release_dir = cfg.path("releases_dir") / release_id
    release_path = release_dir / "release_manifest.json"
    if not release_path.is_file():
        raise FileNotFoundError(f"Locked release manifest missing: {release_path}")
    manifest = read_json(release_path)
    if compute_release_fingerprint(manifest) != manifest.get("config_fingerprint"):
        raise ValueError("Release manifest config_fingerprint verification failed")
    if manifest.get("release_id") != release_id:
        raise ValueError(f"Release ID mismatch: {manifest.get('release_id')} != {release_id}")

    if release_id == ACCEPTED_FP007_V1["release_id"]:
        for key, expected in ACCEPTED_FP007_V1.items():
            if manifest.get(key) != expected:
                raise ValueError(f"Accepted fp007-v1 field '{key}' was altered: {manifest.get(key)} != {expected}")

    if gold_info is not None:
        if (
            manifest["gold_fingerprint"] != gold_info["identity"]["gold_fingerprint"]
            or manifest["preprocessor_fingerprint"] != gold_info["identity"]["preprocessor_fingerprint"]
        ):
            raise ValueError("Locked release disagrees with Gold/preprocessor fingerprint")
    if training_info is not None and manifest["model_files"] != training_info["lr_files"]:
        raise ValueError("Locked release model_files disagree with saved LR model")

    published_release = cfg.path("evaluation_report") / "release_manifest.json"
    if published_release.is_file() and read_json(published_release) != manifest:
        raise ValueError("Published docs/fp-007/release_manifest.json differs from locked release manifest")

    return {
        "release_id": release_id,
        "config_fingerprint": manifest["config_fingerprint"],
        "threshold": float(manifest["threshold"]),
        "manifest": manifest,
        "artifacts": [str(release_path)],
    }


def verify_test_evaluation(cfg: ResolvedPipelineConfig, release_info: dict) -> dict:
    """Verify immutable test_report.json, docs/fp-007/test_metrics.json, and integrity receipt."""
    release_dir = cfg.path("releases_dir") / cfg.active_release_id
    eval_dir = cfg.path("evaluation_report")
    test_metrics_path = eval_dir / "test_metrics.json"
    receipt = verify_test_report_integrity_receipt(release_dir, test_metrics_path, release_info["manifest"])
    required_eval_files = [
        test_metrics_path,
        eval_dir / "summary.json",
        eval_dir / "baseline_comparison.csv",
        eval_dir / "confusion_matrices.csv",
        eval_dir / "calibration_statistics.csv",
        eval_dir / "monthly_test_metrics.csv",
        eval_dir / "error_analysis.csv",
    ]
    for path in required_eval_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing test evaluation artifact: {path}")
    return {
        "release_id": cfg.active_release_id,
        "config_fingerprint": receipt["config_fingerprint"],
        "test_report_sha256": receipt["test_report_sha256"],
        "test_metrics_sha256": receipt["test_metrics_sha256"],
        "artifacts": [str(release_dir / "test_report.json"), str(release_dir / INTEGRITY_RECEIPT_NAME), str(test_metrics_path)],
    }


def verify_all_artifacts(cfg: ResolvedPipelineConfig, *, check_zip_sha256: bool = True) -> dict:
    """Verify the complete chain of Bronze, EDA, Silver, Gold, Models, Validation, Release, and Test."""
    bronze = verify_bronze(cfg, check_zip_sha256=check_zip_sha256)
    eda = verify_eda(cfg, bronze)
    silver = verify_silver(cfg, bronze)
    gold = verify_gold(cfg, silver)
    training = verify_training(cfg, gold)
    validation = verify_validation(cfg, training)
    release_lock = verify_release_lock(cfg, gold, training)
    test_eval = verify_test_evaluation(cfg, release_lock)
    return {
        "status": "PASS",
        "bronze": bronze,
        "eda": eda,
        "silver": silver,
        "gold": gold,
        "training": training,
        "validation": validation,
        "release_lock": {k: v for k, v in release_lock.items() if k != "manifest"},
        "test_evaluation": test_eval,
    }
