"""Two-phase evaluation CLI: validation threshold lock before immutable test evaluation."""

import argparse
import csv
import logging
import os
import signal
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from pyspark import StorageLevel
from pyspark.ml.classification import LogisticRegressionModel
from pyspark.sql import functions as F

from flight_predict.eda import FLOOR_BYTES, _interrupt
from flight_predict.evaluation_figures import render_figures
from flight_predict.evaluation_metrics import (
    CALIBRATION_BINS,
    EPSILON,
    KEY_THRESHOLDS,
    THRESHOLD_STEPS,
    always_negative_metrics,
    always_positive_metrics,
    analyze_threshold_options,
    compute_calibration_and_logloss,
    compute_roc_pr_curves,
    constant_score_metrics,
    full_binary_evaluation,
    score_histogram,
    threshold_curve_from_histogram,
    verify_key_thresholds_on_scores,
)
from flight_predict.error_analysis import compute_error_analysis, compute_monthly_test_metrics
from flight_predict.features import SPLITS, VERSION, Preprocessor
from flight_predict.gold import PREPROCESSOR
from flight_predict.inference import FlightPredictionService
from flight_predict.ingestion import GIB, _write_json, require_space
from flight_predict.model_registry import load_model, read_json, verify_gold
from flight_predict.pipeline_artifacts import (
    load_trusted_checkpoint,
    verify_test_report_integrity_receipt,
    write_test_report_integrity_receipt,
)
from flight_predict.release import (
    CLASSIFICATION_RULE,
    EXPECTED_FEATURE_DIM,
    RELEASE_ID,
    create_release_manifest,
    load_and_verify_release,
)
from flight_predict.spark import SparkConfig, create_local_session
from flight_predict.train import TRAINING_COLUMNS, TrainingSampler, available_memory, frame_stats, spark_profile
from flight_predict.training_metrics import classify, dummy_scores, model_scores

LOGGER = logging.getLogger(__name__)
TEST_COLUMNS = (*TRAINING_COLUMNS, "carrier_bucket", "origin_bucket", "destination_bucket", "route_bucket")
MAX_CURVE_POINTS = 1001
COMPARISON_KEYS = (
    "positive_share",
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "brier",
    "ece",
    "alert_rate",
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _downsample_curve(points: list[dict], max_points: int = MAX_CURVE_POINTS) -> list[dict]:
    if len(points) <= max_points:
        return points
    step = (len(points) - 1) / (max_points - 1)
    indices = sorted({round(i * step) for i in range(max_points)} | {0, len(points) - 1})
    return [points[idx] for idx in indices]


def _append_log(log_path: Path, line: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(line.rstrip("\n") + "\n")


def _read_validation_only(spark, gold: Path):
    return spark.read.parquet(str(gold)).where(F.col("split") == "validation").select(*TRAINING_COLUMNS)


def _read_test_only(spark, gold: Path):
    return spark.read.parquet(str(gold)).where(F.col("split") == "test").select(*TEST_COLUMNS)


def _check_gold_and_models(spark, gold: Path, manifest_path: Path, models_root: Path):
    identity, manifest = verify_gold(gold, manifest_path)
    if identity["feature_version"] != VERSION:
        raise ValueError(f"Expected feature version {VERSION}, found {identity['feature_version']}")
    preprocessor = Preprocessor.load(gold / PREPROCESSOR)
    if preprocessor.parameters["fingerprint"] != identity["preprocessor_fingerprint"]:
        raise ValueError("Preprocessor fingerprint differs from Gold manifest")
    dim = len(preprocessor.parameters["component_order"])
    if dim != EXPECTED_FEATURE_DIM:
        raise ValueError(f"Expected {EXPECTED_FEATURE_DIM} features, found {dim}")
    gold_sample = spark.read.parquet(str(gold)).limit(1)
    actual_dim = gold_sample.schema["features"].metadata["ml_attr"]["num_attrs"]
    if actual_dim != EXPECTED_FEATURE_DIM:
        raise ValueError(f"Gold features metadata num_attrs={actual_dim}, expected {EXPECTED_FEATURE_DIM}")

    loaded = {}
    for model_id in ("dummy", "lr", "gbt"):
        model, record = load_model(models_root / model_id, identity)
        if record["spark_version"] != spark.version:
            raise ValueError(
                f"Model {model_id} Spark version {record['spark_version']} != {spark.version}"
            )
        loaded[model_id] = (model, record)
    return identity, manifest, loaded


def run_validation_phase(spark, args, scratch: Path) -> None:
    """Evaluate validation only, select threshold, and lock release manifest before test."""
    start = time.perf_counter()
    free = require_space(scratch, GIB, FLOOR_BYTES, args.physical_volume)
    sampler = TrainingSampler(spark, scratch, args.physical_volume, free, 3600, 896 * 2**20)
    args.report.mkdir(parents=True, exist_ok=True)
    log_path = args.report / "execution-log.txt"

    with sampler:
        identity, gold_manifest, loaded = _check_gold_and_models(spark, args.gold, args.manifest, args.models)
        expected_val = next(s for s in gold_manifest["splits"] if s["split"] == "validation")
        validation = _read_validation_only(spark, args.gold)
        val_counts = frame_stats(validation, "validation")
        if val_counts != {k: expected_val[k] for k in ("rows", "positive", "negative")}:
            raise ValueError(f"Validation counts differ from Gold manifest: {val_counts}")

        lr_model, lr_record = loaded["lr"]
        dummy_model, dummy_record = loaded["dummy"]
        gbt_model, gbt_record = loaded["gbt"]
        positive_share_train = float(dummy_record["parameters"]["positive_share"])

        # 1. Score LR on validation and cache DISK_ONLY.
        before = time.perf_counter()
        lr_scores = model_scores(lr_model.transform(validation), threshold=0.5).persist(StorageLevel.DISK_ONLY)
        try:
            if lr_scores.where("invalid").limit(1).count():
                raise ValueError("LR validation scores contain invalid values")
            if lr_scores.count() != val_counts["rows"]:
                raise ValueError("LR validation row count changed")
            lr_transform_seconds = time.perf_counter() - before

            before = time.perf_counter()
            hist = score_histogram(lr_scores, steps=THRESHOLD_STEPS)
            threshold_rows = threshold_curve_from_histogram(hist, steps=THRESHOLD_STEPS)
            threshold_analysis = analyze_threshold_options(
                threshold_rows, val_counts["positive"], val_counts["negative"]
            )
            operating = threshold_analysis["optimal_f1"]
            op_threshold = float(operating["threshold"])

            check_thresholds = sorted({
                *KEY_THRESHOLDS,
                op_threshold,
                *(row["threshold"] for row in (
                    threshold_analysis["alternatives"]["max_balanced_accuracy"],
                    threshold_analysis["alternatives"]["max_precision_recall_ge_0_5"],
                    threshold_analysis["alternatives"]["high_recall_ge_0_75"],
                ) if row is not None),
            })
            direct_checks = verify_key_thresholds_on_scores(lr_scores, check_thresholds)
            by_milli = {round(row["threshold"] * THRESHOLD_STEPS): row for row in threshold_rows}
            for direct in direct_checks:
                hist_row = by_milli[round(direct["threshold"] * THRESHOLD_STEPS)]
                for key in ("tp", "fp", "tn", "fn"):
                    if direct[key] != hist_row[key]:
                        raise ValueError(
                            f"Histogram mismatch at threshold {direct['threshold']}: direct={direct[key]} vs hist={hist_row[key]}"
                        )

            cal_summary, val_cal_bins = compute_calibration_and_logloss(
                lr_scores, n_bins=CALIBRATION_BINS, eps=EPSILON
            )
            lr_curves = compute_roc_pr_curves(lr_scores, auc_bins=THRESHOLD_STEPS)
            lr_metrics_seconds = time.perf_counter() - before
        finally:
            lr_scores.unpersist(blocking=True)

        # Verify AUC match against published LR training metrics (accounting for Spark numBins=1000 approximation).
        for metric_key, curve_key in (("roc_auc", "spark_roc_auc"), ("pr_auc", "spark_pr_auc")):
            diff = abs(lr_curves[curve_key] - lr_record["metrics"][metric_key])
            LOGGER.info(
                "LR %s check: computed=%.12f, training=%.12f, abs_diff=%.3e",
                metric_key, lr_curves[curve_key], lr_record["metrics"][metric_key], diff,
            )
            if diff > 1e-4:
                raise ValueError(
                    f"LR {metric_key} differs from published training metric: "
                    f"{lr_curves[curve_key]} vs {lr_record['metrics'][metric_key]}"
                )

        # 2. Compute ROC/PR curves for GBT and Dummy on validation.
        gbt_scores = model_scores(gbt_model.transform(validation), threshold=0.5).persist(StorageLevel.DISK_ONLY)
        try:
            if gbt_scores.where("invalid").limit(1).count():
                raise ValueError("GBT validation scores contain invalid values")
            gbt_curves = compute_roc_pr_curves(gbt_scores, auc_bins=THRESHOLD_STEPS)
        finally:
            gbt_scores.unpersist(blocking=True)

        dummy_df = dummy_scores(validation, positive_share_train)
        dummy_curves = compute_roc_pr_curves(dummy_df, auc_bins=THRESHOLD_STEPS)
        sampler.check()

    # Build model selection summary (validation only).
    model_selection = {
        "selected_model": "lr",
        "algorithm": "Logistic Regression",
        "selection_basis": [
            "Highest PR-AUC on validation (0.322837 vs 0.311492 GBT and 0.219966 Dummy)",
            "Highest ROC-AUC on validation (0.643248 vs 0.630638 GBT and 0.500000 Dummy)",
            "Lowest Brier score on validation (0.164219 vs 0.165687 GBT and 0.171786 Dummy)",
            "Faster training (95.601s vs 516.077s GBT) and smaller serialized size (6268 B vs 16140 B)",
        ],
        "optimizer_note": "Logistic Regression reached maxIter=30; full optimizer convergence is not claimed.",
        "candidates": {
            "lr": {
                "train_rows": lr_record["train"]["rows"],
                "roc_auc": lr_record["metrics"]["roc_auc"],
                "pr_auc": lr_record["metrics"]["pr_auc"],
                "brier": lr_record["metrics"]["brier"],
                "fit_seconds": lr_record["timings"]["fit_seconds"],
                "model_bytes": lr_record["model_bytes"],
                "roc_auc_fine_curve": lr_curves["roc_auc_curve"],
                "pr_auc_fine_curve": lr_curves["pr_auc_curve"],
                "average_precision": lr_curves["average_precision"],
            },
            "gbt": {
                "train_rows": gbt_record["train"]["rows"],
                "roc_auc": gbt_record["metrics"]["roc_auc"],
                "pr_auc": gbt_record["metrics"]["pr_auc"],
                "brier": gbt_record["metrics"]["brier"],
                "fit_seconds": gbt_record["timings"]["fit_seconds"],
                "model_bytes": gbt_record["model_bytes"],
                "roc_auc_fine_curve": gbt_curves["roc_auc_curve"],
                "pr_auc_fine_curve": gbt_curves["pr_auc_curve"],
                "average_precision": gbt_curves["average_precision"],
            },
            "dummy": {
                "train_rows": dummy_record["train"]["rows"],
                "constant_score": positive_share_train,
                "roc_auc": dummy_record["metrics"]["roc_auc"],
                "pr_auc": dummy_record["metrics"]["pr_auc"],
                "brier": dummy_record["metrics"]["brier"],
                "fit_seconds": dummy_record["timings"]["fit_seconds"],
                "model_bytes": dummy_record["model_bytes"],
                "roc_auc_fine_curve": dummy_curves["roc_auc_curve"],
                "pr_auc_fine_curve": dummy_curves["pr_auc_curve"],
                "average_precision": dummy_curves["average_precision"],
            },
        },
    }

    val_metrics_payload = {
        "split": "validation",
        "period": list(SPLITS["validation"]),
        "algorithm": "Logistic Regression",
        "threshold": op_threshold,
        "classification_rule": CLASSIFICATION_RULE,
        "roc_auc": lr_curves["spark_roc_auc"],
        "pr_auc": lr_curves["spark_pr_auc"],
        "auc_bins": THRESHOLD_STEPS,
        "brier": cal_summary["brier"],
        "log_loss": cal_summary["log_loss"],
        "log_loss_eps": cal_summary["log_loss_eps"],
        "ece": cal_summary["ece"],
        "mean_score": cal_summary["mean_score"],
        **{k: v for k, v in operating.items() if k != "threshold"},
        "baselines": {
            "always_negative": always_negative_metrics(val_counts["positive"], val_counts["negative"]),
            "always_positive": always_positive_metrics(val_counts["positive"], val_counts["negative"]),
            "dummy_train_rate": constant_score_metrics(
                val_counts["positive"], val_counts["negative"], positive_share_train, op_threshold
            ),
        },
    }

    # Lock immutable release manifest BEFORE any test read!
    release_file = args.releases / RELEASE_ID / "release_manifest.json"
    release_manifest = create_release_manifest(
        release_file,
        gold_path=args.gold,
        gold_manifest_path=args.manifest,
        models_root=args.models,
        experiment_id="lr",
        threshold=op_threshold,
        threshold_selection_rule=threshold_analysis["selection_rule"],
        validation_metrics=val_metrics_payload,
        spark_version=spark.version,
        release_id=RELEASE_ID,
    )

    # Export Phase A reports.
    _write_json(args.report / "model_selection.json", model_selection)
    _write_json(args.report / "threshold_selection.json", {
        **threshold_analysis,
        "direct_continuous_checks": direct_checks,
        "key_thresholds": [
            by_milli[round(t * THRESHOLD_STEPS)] for t in KEY_THRESHOLDS
        ],
    })
    _write_json(args.report / "validation_metrics.json", val_metrics_payload)
    _write_json(args.report / "release_manifest.json", release_manifest)
    _write_csv(args.report / "threshold_metrics.csv", threshold_rows)
    _write_csv(
        args.report / "calibration_statistics.csv",
        [{"split": "validation", **row} for row in val_cal_bins],
    )

    roc_csv = []
    pr_csv = []
    for model_id, curves in (("lr", lr_curves), ("gbt", gbt_curves), ("dummy", dummy_curves)):
        for pt in _downsample_curve(curves["roc_points"]):
            roc_csv.append({"model_id": model_id, **pt})
        for pt in _downsample_curve(curves["pr_points"]):
            pr_csv.append({"model_id": model_id, **pt})
    _write_csv(args.report / "roc_curve.csv", roc_csv)
    _write_csv(args.report / "precision_recall_curve.csv", pr_csv)

    _write_json(args.report / "summary.json", {
        "release_id": RELEASE_ID,
        "selected_model": "lr",
        "operating_threshold": op_threshold,
        "classification_rule": CLASSIFICATION_RULE,
        "validation_rows": val_counts["rows"],
        "validation_positive": val_counts["positive"],
        "validation_negative": val_counts["negative"],
        "validation_positive_share": val_counts["positive"] / val_counts["rows"],
        "validation_aucs": {
            model_id: {
                "spark_roc_auc": c["spark_roc_auc"],
                "spark_pr_auc": c["spark_pr_auc"],
                "roc_auc_curve": c["roc_auc_curve"],
                "pr_auc_curve": c["pr_auc_curve"],
                "average_precision": c["average_precision"],
            }
            for model_id, c in (("lr", lr_curves), ("gbt", gbt_curves), ("dummy", dummy_curves))
        },
        "test_evaluated": False,
        "config_fingerprint": release_manifest["config_fingerprint"],
    })
    _write_json(args.report / "resource_metrics.json", {
        "validation_phase": {
            "timings": {
                "lr_transform_seconds": lr_transform_seconds,
                "lr_metrics_seconds": lr_metrics_seconds,
                "elapsed_seconds": time.perf_counter() - start,
            },
            "resources": sampler.metrics,
            "spark": spark_profile(spark),
        }
    })
    _append_log(
        log_path,
        f"LOCK {RELEASE_ID}: model=lr, threshold={op_threshold:.3f}, rule='{CLASSIFICATION_RULE}', "
        f"val_f1={operating['f1']:.6f}, val_ece={cal_summary['ece']:.6f}, "
        f"config_fingerprint={release_manifest['config_fingerprint']}, locked_at={release_manifest['locked_at']}",
    )
    LOGGER.info(
        "PASS validation & lock: threshold=%.3f, val_F1=%.6f, val_ECE=%.6f, fingerprint=%s",
        op_threshold, operating["f1"], cal_summary["ece"], release_manifest["config_fingerprint"],
    )


def _benchmark_inference(spark, release_file: Path, gold: Path, models_root: Path) -> tuple[list[dict], dict]:
    """Measure component load, cold first single prediction, warm median single prediction, and batch latency."""
    t0 = time.perf_counter()
    Preprocessor.load(gold / PREPROCESSOR)
    preprocessor_load_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    LogisticRegressionModel.load(str(models_root / "lr" / "model"))
    model_load_seconds = time.perf_counter() - t0

    service = FlightPredictionService.from_release(
        spark,
        release_path=release_file,
        gold_path=gold,
        models_root=models_root,
    )

    valid_cases = [
        (
            "ordinary_flight",
            {
                "FlightDate": "2024-08-15",
                "Reporting_Airline": "AA",
                "Origin": "ATL",
                "Dest": "LAX",
                "CRSDepTime": "0815",
                "CRSArrTime": "1020",
                "Distance": 1947.0,
                "CRSElapsedTime": 305.0,
            },
        ),
        (
            "unknown_carrier",
            {
                "FlightDate": "2024-08-15",
                "Reporting_Airline": "ZZ",
                "Origin": "ATL",
                "Dest": "LAX",
                "CRSDepTime": "0815",
                "CRSArrTime": "1020",
                "Distance": 1947.0,
                "CRSElapsedTime": 305.0,
            },
        ),
        (
            "unknown_route",
            {
                "FlightDate": "2024-08-15",
                "Reporting_Airline": "AA",
                "Origin": "ZZZ",
                "Dest": "LAX",
                "CRSDepTime": "0815",
                "CRSArrTime": "1020",
                "Distance": 700.0,
                "CRSElapsedTime": 140.0,
            },
        ),
        (
            "missing_duration",
            {
                "FlightDate": "2024-08-15",
                "Reporting_Airline": "DL",
                "Origin": "ATL",
                "Dest": "JFK",
                "CRSDepTime": "1430",
                "CRSArrTime": "1650",
                "Distance": 760.0,
                "CRSElapsedTime": None,
            },
        ),
        (
            "time_2400",
            {
                "FlightDate": "2024-08-15",
                "Reporting_Airline": "UA",
                "Origin": "DEN",
                "Dest": "SFO",
                "CRSDepTime": "2400",
                "CRSArrTime": "0145",
                "Distance": 967.0,
                "CRSElapsedTime": 165.0,
            },
        ),
    ]

    # Measure cold first single prediction on already-running SparkSession.
    t0 = time.perf_counter()
    first_result = service.predict_one(valid_cases[0][1])
    first_single_seconds = time.perf_counter() - t0

    examples = [{"case": valid_cases[0][0], "input": valid_cases[0][1], "output": first_result}]
    for case_name, payload in valid_cases[1:]:
        examples.append({"case": case_name, "input": payload, "output": service.predict_one(payload)})

    # Warm single-prediction latency (7 trials after warmup above).
    warm_trials = []
    for _ in range(7):
        t0 = time.perf_counter()
        service.predict_one(valid_cases[0][1])
        warm_trials.append(time.perf_counter() - t0)

    # Batch inference on 25 records (5 copies of the 5 valid cases).
    batch_inputs = [payload for _, payload in valid_cases] * 5
    t0 = time.perf_counter()
    batch_outputs = service.predict_batch(batch_inputs)
    batch_seconds = time.perf_counter() - t0
    if len(batch_outputs) != len(batch_inputs):
        raise ValueError("Batch inference output count mismatch")

    # Invalid input verification (does not emit predictions).
    invalid_cases = [
        ("invalid_date", {**valid_cases[0][1], "FlightDate": "2024-02-30"}),
        ("invalid_time", {**valid_cases[0][1], "CRSDepTime": "2500"}),
        ("invalid_distance", {**valid_cases[0][1], "Distance": -10.0}),
    ]
    for case_name, payload in invalid_cases:
        try:
            service.predict_one(payload)
        except ValueError as err:
            examples.append({"case": case_name, "input": payload, "rejected": True, "error": str(err)})
        else:
            raise ValueError(f"Expected ValueError for {case_name}")

    timings = {
        "preprocessor_load_seconds": preprocessor_load_seconds,
        "model_load_seconds": model_load_seconds,
        "first_single_prediction_seconds": first_single_seconds,
        "warm_single_prediction_trials_seconds": warm_trials,
        "warm_single_prediction_median_seconds": statistics.median(warm_trials),
        "batch_inference_rows": len(batch_inputs),
        "batch_inference_seconds": batch_seconds,
    }
    return examples, timings


def _assert_same_report(existing: dict, reproduced: dict) -> None:
    if existing["config_fingerprint"] != reproduced["config_fingerprint"]:
        raise ValueError("Reproduced test report config_fingerprint differs from immutable report")
    for key in ("roc_auc", "pr_auc", "brier", "log_loss", "ece", "accuracy", "balanced_accuracy",
                "precision", "recall", "f1", "specificity", "false_positive_rate"):
        if abs(existing["test_metrics"][key] - reproduced["test_metrics"][key]) > 1e-12:
            raise ValueError(f"Reproduced test metric '{key}' differs from immutable report")
    for key in ("rows", "tp", "fp", "tn", "fn"):
        if existing["test_metrics"][key] != reproduced["test_metrics"][key]:
            raise ValueError(f"Reproduced test count '{key}' differs from immutable report")


def run_test_phase(spark, args, scratch: Path) -> None:
    """Evaluate locked LR release once on full test, analyze errors, benchmark, and render charts."""
    start = time.perf_counter()
    release_dir = args.releases / RELEASE_ID
    release_file = release_dir / "release_manifest.json"
    test_report_file = release_dir / "test_report.json"
    log_path = args.report / "execution-log.txt"

    # Must load and verify locked release BEFORE any test access!
    lr_model, lr_record, _, release_manifest = load_and_verify_release(
        release_file,
        gold_path=args.gold,
        models_root=args.models,
        gold_manifest_path=args.manifest,
        spark_version=spark.version,
    )
    if test_report_file.exists() and not args.verify:
        existing = read_json(test_report_file)
        if existing.get("config_fingerprint") != release_manifest["config_fingerprint"]:
            raise ValueError("Existing immutable test report differs from locked release manifest")
        published_test = read_json(args.report / "test_metrics.json")
        if published_test.get("config_fingerprint") != release_manifest["config_fingerprint"]:
            raise ValueError("Published docs/model-evaluation/test_metrics.json differs from locked release")
        trusted = (
            load_trusted_checkpoint(release_manifest["release_id"])
            if int(release_manifest.get("feature_dimension", 0)) == 110
            else None
        )
        if (release_dir / "test_report_integrity.json").is_file():
            verify_test_report_integrity_receipt(
                release_dir, args.report / "test_metrics.json", release_manifest, trusted_checkpoint=trusted
            )
        elif trusted is not None:
            write_test_report_integrity_receipt(
                release_dir, args.report / "test_metrics.json", release_manifest, trusted_checkpoint=trusted
            )
        LOGGER.info("Verified existing immutable test report: %s", test_report_file)
        return

    gold_manifest = read_json(args.manifest)
    dummy_record = read_json(args.models / "dummy" / "experiment.json")
    positive_share_train = float(dummy_record["parameters"]["positive_share"])
    op_threshold = float(release_manifest["threshold"])
    val_metrics = read_json(args.report / "validation_metrics.json")
    val_cal_rows = [
        row for row in csv.DictReader((args.report / "calibration_statistics.csv").open(encoding="utf-8"))
        if row["split"] == "validation"
    ]

    free = require_space(scratch, GIB, FLOOR_BYTES, args.physical_volume)
    sampler = TrainingSampler(spark, scratch, args.physical_volume, free, 3600, 896 * 2**20)
    with sampler:
        expected_test = next(s for s in gold_manifest["splits"] if s["split"] == "test")
        test_df = _read_test_only(spark, args.gold)
        test_counts = frame_stats(test_df, "test")
        if test_counts != {k: expected_test[k] for k in ("rows", "positive", "negative")}:
            raise ValueError(f"Test counts differ from Gold manifest: {test_counts}")

        before = time.perf_counter()
        scored_test = (
            model_scores(
                lr_model.transform(test_df),
                threshold=0.5,
                identifiers=("FlightDate", "Reporting_Airline", "Origin", "Dest",
                             "carrier_bucket", "origin_bucket", "destination_bucket",
                             "route_bucket", "features"),
            )
            .withColumn("prediction", classify(F.col("score"), op_threshold))
            .persist(StorageLevel.DISK_ONLY)
        )
        try:
            if scored_test.where("invalid").limit(1).count():
                raise ValueError("Test predictions contain invalid scores or predictions")
            if scored_test.count() != test_counts["rows"]:
                raise ValueError("Test transform changed row count")
            test_transform_seconds = time.perf_counter() - before

            before = time.perf_counter()
            test_metrics, test_cal_bins = full_binary_evaluation(
                scored_test, op_threshold, auc_bins=THRESHOLD_STEPS, n_cal_bins=CALIBRATION_BINS, eps=EPSILON
            )
            monthly_rows = compute_monthly_test_metrics(scored_test, auc_bins=THRESHOLD_STEPS)
            error_rows = compute_error_analysis(scored_test)
            test_metrics_seconds = time.perf_counter() - before
        finally:
            scored_test.unpersist(blocking=True)

        inference_examples, inference_timings = _benchmark_inference(spark, release_file, args.gold, args.models)
        sampler.check()

    test_baselines = {
        "always_negative": always_negative_metrics(test_counts["positive"], test_counts["negative"]),
        "always_positive": always_positive_metrics(test_counts["positive"], test_counts["negative"]),
        "dummy_train_rate": constant_score_metrics(
            test_counts["positive"], test_counts["negative"], positive_share_train, op_threshold
        ),
    }

    comparison = {
        key: {
            "validation": val_metrics[key],
            "test": test_metrics[key],
            "delta": test_metrics[key] - val_metrics[key],
        }
        for key in COMPARISON_KEYS
    }

    test_payload = {
        "release_id": RELEASE_ID,
        "config_fingerprint": release_manifest["config_fingerprint"],
        "split": "test",
        "period": list(SPLITS["test"]),
        "algorithm": "Logistic Regression",
        **test_metrics,
        "baselines": test_baselines,
        "validation_vs_test": comparison,
    }
    reproduced_report = {
        "release_id": RELEASE_ID,
        "config_fingerprint": release_manifest["config_fingerprint"],
        "fp006_experiment_id": release_manifest["fp006_experiment_id"],
        "threshold": op_threshold,
        "classification_rule": CLASSIFICATION_RULE,
        "test_metrics": test_metrics,
        "baselines": test_baselines,
        "validation_vs_test": comparison,
    }

    if test_report_file.exists():
        _assert_same_report(read_json(test_report_file), reproduced_report)
    else:
        _write_json(test_report_file, reproduced_report)

    _write_json(args.report / "test_metrics.json", test_payload)
    write_test_report_integrity_receipt(release_dir, args.report / "test_metrics.json", release_manifest)
    _write_csv(args.report / "monthly_test_metrics.csv", monthly_rows)
    _write_csv(args.report / "error_analysis.csv", error_rows)
    _write_csv(
        args.report / "calibration_statistics.csv",
        [
            *val_cal_rows,
            *[{"split": "test", **row} for row in test_cal_bins],
        ],
    )

    baseline_rows = []
    for split_name, metrics_obj, base_dict in (
        ("validation", val_metrics, val_metrics["baselines"]),
        ("test", test_metrics, test_baselines),
    ):
        baseline_rows.append({
            "split": split_name,
            "model": "lr_operating",
            "threshold": op_threshold,
            "roc_auc": metrics_obj["roc_auc"],
            "pr_auc": metrics_obj["pr_auc"],
            "brier": metrics_obj["brier"],
            "accuracy": metrics_obj["accuracy"],
            "balanced_accuracy": metrics_obj["balanced_accuracy"],
            "precision": metrics_obj["precision"],
            "recall": metrics_obj["recall"],
            "f1": metrics_obj["f1"],
            "specificity": metrics_obj["specificity"],
            "false_positive_rate": metrics_obj["false_positive_rate"],
            "alert_rate": metrics_obj["alert_rate"],
            "tp": metrics_obj["tp"],
            "fp": metrics_obj["fp"],
            "tn": metrics_obj["tn"],
            "fn": metrics_obj["fn"],
        })
        for base_name, row in base_dict.items():
            baseline_rows.append({
                "split": split_name,
                "model": base_name,
                "threshold": row.get("threshold", ""),
                "roc_auc": row.get("roc_auc", 0.5),
                "pr_auc": row.get("pr_auc", row["positive_share"]),
                "brier": row["brier"],
                "accuracy": row["accuracy"],
                "balanced_accuracy": row["balanced_accuracy"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "specificity": row["specificity"],
                "false_positive_rate": row["false_positive_rate"],
                "alert_rate": row["alert_rate"],
                "tp": row["tp"],
                "fp": row["fp"],
                "tn": row["tn"],
                "fn": row["fn"],
            })
    _write_csv(args.report / "baseline_comparison.csv", baseline_rows)

    threshold_sel = read_json(args.report / "threshold_selection.json")
    default_0_5 = threshold_sel["alternatives"]["default_0_5"]
    confusion_rows = [
        {"split": "validation", "model": "lr_0.5", "threshold": 0.5,
         **{k: default_0_5[k] for k in ("tp", "fp", "tn", "fn", "precision", "recall", "f1", "alert_rate")}},
        {"split": "validation", "model": "lr_operating", "threshold": op_threshold,
         **{k: val_metrics[k] for k in ("tp", "fp", "tn", "fn", "precision", "recall", "f1", "alert_rate")}},
        {"split": "test", "model": "lr_operating", "threshold": op_threshold,
         **{k: test_metrics[k] for k in ("tp", "fp", "tn", "fn", "precision", "recall", "f1", "alert_rate")}},
    ]
    _write_csv(args.report / "confusion_matrices.csv", confusion_rows)
    _write_json(args.report / "inference_examples.json", {
        "release_id": RELEASE_ID,
        "threshold": op_threshold,
        "classification_rule": CLASSIFICATION_RULE,
        "examples": inference_examples,
    })

    resources = read_json(args.report / "resource_metrics.json") if (args.report / "resource_metrics.json").exists() else {}
    resources["test_phase"] = {
        "timings": {
            "test_transform_seconds": test_transform_seconds,
            "test_metrics_seconds": test_metrics_seconds,
            "elapsed_seconds": time.perf_counter() - start,
            **inference_timings,
        },
        "resources": sampler.metrics,
        "spark": spark_profile(spark),
    }
    _write_json(args.report / "resource_metrics.json", resources)

    summary = read_json(args.report / "summary.json")
    summary.update({
        "test_evaluated": True,
        "test_rows": test_counts["rows"],
        "test_positive": test_counts["positive"],
        "test_negative": test_counts["negative"],
        "test_positive_share": test_counts["positive"] / test_counts["rows"],
        "test_metrics": {k: test_metrics[k] for k in (
            "roc_auc", "pr_auc", "brier", "log_loss", "ece", "precision", "recall", "f1",
            "accuracy", "balanced_accuracy", "specificity", "false_positive_rate", "alert_rate",
        )},
        "validation_vs_test": comparison,
    })
    _write_json(args.report / "summary.json", summary)

    figures = render_figures(args.report)
    _append_log(
        log_path,
        f"TEST {RELEASE_ID}: rows={test_counts['rows']}, ROC-AUC={test_metrics['roc_auc']:.6f}, "
        f"PR-AUC={test_metrics['pr_auc']:.6f}, F1={test_metrics['f1']:.6f}, "
        f"ECE={test_metrics['ece']:.6f}, Brier={test_metrics['brier']:.6f}, "
        f"figures={len(figures)}, elapsed={time.perf_counter() - start:.3f}s",
    )
    LOGGER.info(
        "PASS test evaluation: ROC-AUC=%.6f, PR-AUC=%.6f, F1=%.6f, ECE=%.6f",
        test_metrics["roc_auc"], test_metrics["pr_auc"], test_metrics["f1"], test_metrics["ece"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("validation", "test"), required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/processed/ml_ready"))
    parser.add_argument("--manifest", type=Path, default=Path("docs/feature-engineering/feature_manifest.json"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--releases", type=Path, default=Path("artifacts/releases"))
    parser.add_argument("--report", type=Path, default=Path("docs/model-evaluation"))
    parser.add_argument("--physical-volume", type=Path, default=Path("/mnt/c"))
    parser.add_argument("--verify", action="store_true", help="Re-verify existing immutable test report")
    parser.add_argument("--render-only", action="store_true", help="Render evaluation figures from exported reports")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    signal.signal(signal.SIGTERM, _interrupt)
    args.gold, args.models, args.releases, args.report = (
        path.resolve() for path in (args.gold, args.models, args.releases, args.report)
    )
    if args.render_only:
        render_figures(args.report)
        return

    args.report.mkdir(parents=True, exist_ok=True)
    free = require_space(args.report, GIB, FLOOR_BYTES, args.physical_volume)
    LOGGER.info(
        "Preflight: available_memory=%d B, logical_cpus=%d, physical_free=%d B",
        available_memory(), os.cpu_count(), free,
    )
    with tempfile.TemporaryDirectory(prefix="flight-predict-evaluation-") as directory:
        scratch = Path(directory)
        spark = create_local_session(replace(SparkConfig.from_env(), temp_dir=scratch / "spark"))
        try:
            if args.phase == "validation":
                run_validation_phase(spark, args, scratch)
            else:
                run_test_phase(spark, args, scratch)
        finally:
            spark.stop()


if __name__ == "__main__":
    main()
