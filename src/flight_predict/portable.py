"""Build and check a compact, read-only inference bundle."""

import argparse
import io
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from flight_predict.etl import _file_sha256
from flight_predict.inference import FlightPredictionService, normalize_flight_record
from flight_predict.model_registry import model_files, read_json
from flight_predict.pipeline_artifacts import verify_test_report_integrity_receipt
from flight_predict.release import RELEASE_ID, verify_inference_files
from flight_predict.spark import SparkConfig, create_local_session

RELEASE = Path("artifacts/releases") / RELEASE_ID
MODELS = Path("artifacts/models")
GOLD = Path("data/processed/ml_ready")
GOLD_METADATA = Path("docs/feature-engineering/feature_manifest.json")
LEGACY_GOLD_METADATA = Path("docs/fp-005/feature_manifest.json")
CHECKPOINT = Path("configs/trusted-release.json")
LEGACY_CHECKPOINT = Path("configs/fp007_v1_trusted.json")
METRICS = Path("docs/model-evaluation/test_metrics.json")
LEGACY_METRICS = Path("docs/fp-007/test_metrics.json")
EXAMPLES = Path("docs/model-evaluation/inference_examples.json")
LEGACY_EXAMPLES = Path("docs/fp-007/inference_examples.json")
RESTORE_DOC = Path("docs/reproducibility/restore.md")
INVENTORY = "bundle_manifest.json"
TOLERANCE = 1e-9


def _resolve_existing_path(root: Path, primary: Path, legacy: Path) -> Path:
    """Resolve reorganized path while preserving compatibility with legacy sealed bundles."""
    candidate = root / primary
    return candidate if candidate.is_file() else root / legacy


def verify_payload(root: Path, trusted_checkpoint: Path) -> tuple[dict, dict]:
    gold_metadata = _resolve_existing_path(root, GOLD_METADATA, LEGACY_GOLD_METADATA)
    checkpoint_file = _resolve_existing_path(root, CHECKPOINT, LEGACY_CHECKPOINT)
    metrics_file = _resolve_existing_path(root, METRICS, LEGACY_METRICS)
    manifest = verify_inference_files(
        root / RELEASE / "release_manifest.json",
        gold_path=root / GOLD, models_root=root / MODELS,
        gold_metadata=gold_metadata, trusted_checkpoint=trusted_checkpoint,
    )
    if read_json(checkpoint_file) != read_json(trusted_checkpoint):
        raise ValueError("Bundled checkpoint differs from the independent checkpoint")
    receipt = verify_test_report_integrity_receipt(
        root / RELEASE, metrics_file, manifest, trusted_checkpoint=read_json(trusted_checkpoint),
    )
    return manifest, receipt


def build_archive(root: Path, destination: Path) -> dict:
    """Publish an archive of accepted files and recorded control cases."""
    manifest, _ = verify_payload(root, root / CHECKPOINT)
    files = [CHECKPOINT, GOLD_METADATA, METRICS, EXAMPLES, MODELS / "lr/experiment.json",
             RELEASE / "release_manifest.json", RELEASE / "test_report.json",
             RELEASE / "test_report_integrity.json"]
    files.extend(GOLD / "_preprocessor" / name for name in model_files(root / GOLD / "_preprocessor"))
    files.extend(MODELS / "lr/model" / name for name in manifest["model_files"])

    contents = {path.as_posix(): (root / path).read_bytes() for path in sorted(files)}
    contents["README.md"] = (root / RESTORE_DOC).read_bytes()
    inventory = {
        "version": "portable-v1",
        "release_id": RELEASE_ID,
        "config_fingerprint": manifest["config_fingerprint"],
        "spark_version": manifest["spark_version"],
        "absolute_score_tolerance": TOLERANCE,
        "files": {name: {"bytes": len(data), "sha256": sha256(data).hexdigest()}
                  for name, data in contents.items()},
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo(INVENTORY), json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
                         compress_type=ZIP_DEFLATED)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as target:
        target.write(buffer.getvalue())
    return {"archive": destination.name, "bytes": destination.stat().st_size,
            "sha256": _file_sha256(destination), **inventory}


def check_bundle(root: Path, trusted_checkpoint: Path, spark, *, reference_root: Path | None = None) -> dict:
    """Compare restored scores with published examples and optionally the original release."""
    inventory = read_json(root / INVENTORY)
    files = model_files(root)
    if files.pop(INVENTORY, None) is None or files != inventory["files"]:
        raise ValueError("Bundle file inventory differs")
    manifest, receipt = verify_payload(root, trusted_checkpoint)
    if inventory["config_fingerprint"] != manifest["config_fingerprint"]:
        raise ValueError("Bundle release fingerprint differs")

    examples_file = _resolve_existing_path(root, EXAMPLES, LEGACY_EXAMPLES)
    examples = read_json(examples_file)["examples"]
    cases = [case for case in examples if not case.get("rejected")]
    rejected = []
    for case in examples:
        if not case.get("rejected"):
            continue
        try:
            normalize_flight_record(case["input"])
        except ValueError as error:
            if str(error) != case["error"]:
                raise
            rejected.append(case["case"])
        else:
            raise ValueError(f"Invalid control flight was accepted: {case['case']}")
    records = [case["input"] for case in cases]
    if not records:
        raise ValueError("Bundle contains no control flights")
    restored = FlightPredictionService.from_release(
        spark, root / RELEASE / "release_manifest.json", gold_path=root / GOLD, models_root=root / MODELS,
    )
    scored = restored.predict_batch(records)
    original = None
    if reference_root is not None:
        verify_payload(reference_root, trusted_checkpoint)
        original = FlightPredictionService.from_release(
            spark, reference_root / RELEASE / "release_manifest.json",
            gold_path=reference_root / GOLD, models_root=reference_root / MODELS,
        ).predict_batch(records)
    rows = []
    for index, (case, result) in enumerate(zip(cases, scored, strict=True)):
        expected = case["output"]
        delta = abs(result["score"] - expected["score"])
        if not delta <= TOLERANCE or any(result[key] != value for key, value in expected.items() if key != "score"):
            raise ValueError(f"Restored prediction differs from published example {case['case']}")
        single_delta = None
        if original is not None and index == 0:
            single = restored.predict_one(records[index])
            single_delta = abs(single["score"] - result["score"])
            if not single_delta <= TOLERANCE or single["prediction"] != result["prediction"]:
                raise ValueError("Single prediction differs from batch")
        reference_delta = None
        if original is not None:
            reference_delta = abs(result["score"] - original[index]["score"])
            if not reference_delta <= TOLERANCE or original[index]["prediction"] != result["prediction"]:
                raise ValueError(f"Restored prediction differs from original release for {case['case']}")
        rows.append({"case": case["case"], "score": result["score"], "prediction": result["prediction"],
                     "warnings": result["warnings"], "published_delta": delta,
                     "original_delta": reference_delta, "single_batch_delta": single_delta})
    return {
        "status": "PASS", "spark_version": spark.version, "release_id": restored.release_id,
        "threshold": restored.threshold, "algorithm": manifest["algorithm"],
        "classification_rule": manifest["classification_rule"], "feature_dimension": manifest["feature_dimension"],
        "model_bytes": manifest["model_bytes"], "preprocessor_fingerprint": manifest["preprocessor_fingerprint"],
        "model_files": manifest["model_files"], "receipt": receipt, "score_tolerance": TOLERANCE,
        "cases": rows, "rejected_cases": rejected, "verified_files": len(files),
        "gold_data_files": len(list((root / GOLD).glob("split=*/**/*.parquet"))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("build")
    build.add_argument("archive", type=Path)
    build.add_argument("--root", type=Path, default=Path.cwd())
    check = modes.add_parser("check")
    check.add_argument("directory", type=Path)
    check.add_argument("--trusted-checkpoint", type=Path, required=True)
    check.add_argument("--reference-root", type=Path)
    args = parser.parse_args()
    if args.mode == "build":
        result = build_archive(args.root, args.archive)
    else:
        spark = create_local_session(SparkConfig.from_env())
        try:
            result = check_bundle(args.directory, args.trusted_checkpoint, spark, reference_root=args.reference_root)
        finally:
            spark.stop()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
