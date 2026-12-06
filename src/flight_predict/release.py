"""Immutable release locking and cryptographic verification for FP-007."""

from datetime import datetime, timezone
from pathlib import Path

from flight_predict.etl import _file_sha256
from flight_predict.features import VERSION, Preprocessor, fingerprint
from flight_predict.gold import PREPROCESSOR
from flight_predict.ingestion import _write_json
from flight_predict.model_registry import load_model, model_files, read_json, verify_gold

RELEASE_ID = "fp007-v1"
CLASSIFICATION_RULE = "score > threshold"
EXPECTED_FEATURE_DIM = 110
DECISION_KEYS = (
    "release_id",
    "algorithm",
    "fp006_experiment_id",
    "model_files",
    "model_bytes",
    "feature_version",
    "preprocessor_fingerprint",
    "gold_fingerprint",
    "threshold",
    "classification_rule",
    "threshold_selection_rule",
    "spark_version",
)


def compute_release_fingerprint(manifest: dict) -> str:
    """Compute canonical SHA-256 over all locked release manifest fields."""
    payload = {key: value for key, value in manifest.items() if key != "config_fingerprint"}
    return fingerprint(payload)


def verify_inference_files(
    release_path: Path, *, gold_path: Path, models_root: Path,
    gold_metadata: Path, trusted_checkpoint: Path,
) -> dict:
    """Verify the accepted inference payload without reading Gold data partitions."""
    trusted = read_json(trusted_checkpoint)
    manifest = read_json(release_path)
    if (
        trusted.get("release_id") != RELEASE_ID or manifest.get("release_id") != RELEASE_ID
        or _file_sha256(release_path) != trusted.get("release_manifest_sha256")
        or compute_release_fingerprint(manifest) != trusted.get("config_fingerprint")
        or manifest.get("config_fingerprint") != trusted.get("config_fingerprint")
    ):
        raise ValueError("Release differs from the accepted checkpoint")
    gold = read_json(gold_metadata)
    if fingerprint(gold) != manifest["gold_fingerprint"]:
        raise ValueError("Gold manifest differs from the accepted checkpoint")
    files = model_files(gold_path / PREPROCESSOR)
    if {name: file["sha256"] for name, file in files.items()} != gold["pipeline_files"]:
        raise ValueError("Preprocessor inventory differs")
    if model_files(models_root / manifest["fp006_experiment_id"] / "model") != manifest["model_files"]:
        raise ValueError("Model inventory differs")
    return manifest


def create_release_manifest(
    release_path: Path,
    *,
    gold_path: Path,
    gold_manifest_path: Path,
    models_root: Path,
    experiment_id: str,
    threshold: float,
    threshold_selection_rule: str,
    validation_metrics: dict,
    spark_version: str,
    release_id: str = RELEASE_ID,
    expected_feature_dim: int = EXPECTED_FEATURE_DIM,
) -> dict:
    """Verify inputs and write the immutable FP-007 release manifest prior to test evaluation."""
    identity, _ = verify_gold(gold_path, gold_manifest_path)
    if identity["feature_version"] != VERSION:
        raise ValueError(f"Expected feature version {VERSION}, found {identity['feature_version']}")

    preprocessor = Preprocessor.load(gold_path / PREPROCESSOR)
    if preprocessor.parameters["fingerprint"] != identity["preprocessor_fingerprint"]:
        raise ValueError("Preprocessor fingerprint differs from Gold manifest")
    if len(preprocessor.parameters["component_order"]) != expected_feature_dim:
        raise ValueError(
            f"Expected {expected_feature_dim} features, found {len(preprocessor.parameters['component_order'])}"
        )

    model_dir = models_root / experiment_id
    _, record = load_model(model_dir, identity)
    if record["algorithm"] != "lr":
        raise ValueError(f"FP-007 release requires Logistic Regression, found {record['algorithm']}")
    if record["spark_version"] != spark_version:
        raise ValueError(
            f"Spark version mismatch: model trained on {record['spark_version']}, current {spark_version}"
        )
    files = model_files(model_dir / "model")
    if files != record["files"]:
        raise ValueError("Model files differ from saved FP-006 experiment record")

    manifest = {
        "release_id": release_id,
        "algorithm": "Logistic Regression",
        "algorithm_id": record["algorithm"],
        "fp006_experiment_id": record["id"],
        "model_files": files,
        "model_bytes": sum(item["bytes"] for item in files.values()),
        "feature_version": identity["feature_version"],
        "feature_dimension": expected_feature_dim,
        "preprocessor_fingerprint": identity["preprocessor_fingerprint"],
        "gold_fingerprint": identity["gold_fingerprint"],
        "threshold": float(threshold),
        "classification_rule": CLASSIFICATION_RULE,
        "threshold_selection_rule": threshold_selection_rule,
        "validation_metrics": validation_metrics,
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "spark_version": spark_version,
    }
    manifest["config_fingerprint"] = compute_release_fingerprint(manifest)

    if release_path.exists():
        existing = read_json(release_path)
        if compute_release_fingerprint(existing) != existing.get("config_fingerprint"):
            raise ValueError(f"Existing release manifest is corrupted: {release_path}")
        for key in DECISION_KEYS:
            if existing.get(key) != manifest.get(key):
                raise FileExistsError(
                    f"Existing release manifest differs on '{key}'; refusing to overwrite locked release"
                )
        return existing

    release_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(release_path, manifest)
    return manifest


def load_and_verify_release(
    release_path: Path,
    *,
    gold_path: Path,
    models_root: Path,
    gold_manifest_path: Path | None = None,
    spark_version: str | None = None,
    expected_feature_dim: int | None = None,
) -> tuple[object, dict, Preprocessor, dict]:
    """Load and cryptographically verify locked release, Gold (if manifest given), preprocessor, and LR model."""
    if not release_path.is_file():
        raise FileNotFoundError(
            f"Locked release manifest not found: {release_path}. Lock configuration on validation first."
        )
    manifest = read_json(release_path)
    if compute_release_fingerprint(manifest) != manifest.get("config_fingerprint"):
        raise ValueError("Release manifest config_fingerprint verification failed")
    if manifest.get("classification_rule") != CLASSIFICATION_RULE:
        raise ValueError(f"Unsupported classification rule: {manifest.get('classification_rule')}")
    if manifest.get("feature_version") != VERSION:
        raise ValueError(f"Unsupported feature version: {manifest.get('feature_version')}")
    if spark_version is not None and manifest.get("spark_version") != spark_version:
        raise ValueError(
            f"Spark version mismatch: release requires {manifest.get('spark_version')}, running {spark_version}"
        )

    if gold_manifest_path is not None:
        identity, _ = verify_gold(gold_path, gold_manifest_path)
        if (
            identity["gold_fingerprint"] != manifest["gold_fingerprint"]
            or identity["preprocessor_fingerprint"] != manifest["preprocessor_fingerprint"]
        ):
            raise ValueError("Gold or preprocessor fingerprint differs from locked release manifest")
    else:
        identity = {
            "feature_version": manifest["feature_version"],
            "gold_fingerprint": manifest["gold_fingerprint"],
            "preprocessor_fingerprint": manifest["preprocessor_fingerprint"],
        }

    preprocessor = Preprocessor.load(gold_path / PREPROCESSOR)
    if preprocessor.parameters["fingerprint"] != manifest["preprocessor_fingerprint"]:
        raise ValueError("Loaded preprocessor fingerprint differs from locked release manifest")
    required_dim = EXPECTED_FEATURE_DIM if expected_feature_dim is None else expected_feature_dim
    if len(preprocessor.parameters["component_order"]) != required_dim:
        raise ValueError(f"Loaded preprocessor feature dimension differs from {required_dim}")

    model_dir = models_root / manifest["fp006_experiment_id"]
    model, record = load_model(model_dir, identity)
    if model is None or record["algorithm"] != "lr":
        raise ValueError("Locked release must point to a valid Logistic Regression model")
    if model_files(model_dir / "model") != manifest["model_files"]:
        raise ValueError("Saved LR model files differ from locked release manifest checksums")

    return model, record, preprocessor, manifest
