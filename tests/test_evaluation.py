import json
import math
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from pyspark.sql import functions as F

from flight_predict.error_analysis import compute_error_analysis
from flight_predict.evaluate import run_test_phase
from flight_predict.evaluation_metrics import (
    always_negative_metrics,
    always_positive_metrics,
    compute_calibration_and_logloss,
    compute_ece,
    constant_score_metrics,
    exact_score_bin,
    extended_confusion_metrics,
    score_histogram,
    select_operating_threshold,
    threshold_curve_from_histogram,
    verify_key_thresholds_on_scores,
)
from flight_predict.features import fit
from flight_predict.gold import PREPROCESSOR
from flight_predict.inference import FlightPredictionService, normalize_flight_record
from flight_predict.ingestion import _write_json
from flight_predict.model_registry import model_files
from flight_predict.release import (
    RELEASE_ID,
    compute_release_fingerprint,
    create_release_manifest,
    load_and_verify_release,
)
from flight_predict.spark import SparkConfig, create_local_session
from flight_predict.train import fit_model, read_split


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    session = create_local_session(SparkConfig(temp_dir=tmp_path_factory.mktemp("spark-eval")))
    yield session
    session.stop()


@pytest.fixture(scope="module")
def synthetic_release(spark, tmp_path_factory):
    root = tmp_path_factory.mktemp("fp007-release")
    gold = root / "gold"
    models = root / "models"
    releases = root / "releases"
    manifest_path = root / "feature_manifest.json"

    scheduled = spark.range(30).selectExpr(
        "date_add(DATE '2023-02-01', int(id)) AS FlightDate",
        "CASE WHEN id % 3 = 0 THEN 'AA' ELSE 'DL' END AS Reporting_Airline",
        "'ATL' AS Origin",
        "'LAX' AS Dest",
        "int(id % 24) AS scheduled_departure_hour",
        "15 AS scheduled_departure_minute",
        "10 AS scheduled_arrival_hour",
        "20 AS scheduled_arrival_minute",
        "double(300 + id * 20) AS Distance",
        "305D AS CRSElapsedTime",
        "'valid' AS scheduled_duration_quality",
        "double(id >= 18) AS label",
    )
    preprocessor, _ = fit(scheduled)
    train_df = preprocessor.transform(scheduled, include_label=True).select(
        "FlightDate",
        "Reporting_Airline",
        "Origin",
        "Dest",
        "carrier_bucket",
        "origin_bucket",
        "destination_bucket",
        "route_bucket",
        "scheduled_duration_imputed",
        "features",
        "label",
    )
    val_df = train_df.withColumn("FlightDate", F.add_months("FlightDate", 12))
    test_df = train_df.withColumn("FlightDate", F.add_months("FlightDate", 18))
    (
        train_df.withColumn("split", F.lit("train"))
        .unionByName(val_df.withColumn("split", F.lit("validation")))
        .unionByName(test_df.withColumn("split", F.lit("test")))
        .write.partitionBy("split")
        .parquet(str(gold))
    )
    preprocessor.save(gold / PREPROCESSOR)

    lr_model, _ = fit_model("lr", read_split(spark, gold, "train"), {"maxIter": 5, "regParam": 0.01})
    lr_dir = models / "lr"
    lr_model.save(str(lr_dir / "model"))
    identity = {
        "feature_version": "fp005-v1",
        "gold_fingerprint": "synthetic-gold",
        "preprocessor_fingerprint": preprocessor.parameters["fingerprint"],
    }
    _write_json(
        lr_dir / "experiment.json",
        {
            "id": "lr",
            "algorithm": "lr",
            "input": identity,
            "threshold": 0.5,
            "spark_version": spark.version,
            "files": model_files(lr_dir / "model"),
        },
    )
    return {
        "root": root,
        "gold": gold,
        "models": models,
        "releases": releases,
        "manifest_path": manifest_path,
        "identity": identity,
        "preprocessor": preprocessor,
        "lr_model": lr_model,
    }


def test_confusion_and_baselines():
    metrics = extended_confusion_metrics(tp=3, fp=2, tn=4, fn=1)
    assert metrics["rows"] == 10
    assert metrics["accuracy"] == pytest.approx(0.7)
    assert metrics["precision"] == pytest.approx(0.6)
    assert metrics["recall"] == pytest.approx(0.75)
    assert metrics["specificity"] == pytest.approx(4 / 6)
    assert metrics["false_positive_rate"] == pytest.approx(2 / 6)
    assert metrics["balanced_accuracy"] == pytest.approx((0.75 + 4 / 6) / 2)
    assert metrics["f1"] == pytest.approx(6 / 9)
    assert metrics["alert_rate"] == pytest.approx(0.5)

    neg = always_negative_metrics(positive=2, negative=8)
    assert (neg["tp"], neg["fp"], neg["tn"], neg["fn"]) == (0, 0, 8, 2)
    assert neg["precision"] == 0.0 and neg["recall"] == 0.0 and neg["f1"] == 0.0
    assert neg["specificity"] == 1.0 and neg["accuracy"] == pytest.approx(0.8)

    pos = always_positive_metrics(positive=2, negative=8)
    assert (pos["tp"], pos["fp"], pos["tn"], pos["fn"]) == (2, 8, 0, 0)
    assert pos["recall"] == 1.0 and pos["precision"] == pytest.approx(0.2)
    assert pos["f1"] == pytest.approx(4 / 12)
    assert pos["specificity"] == 0.0 and pos["balanced_accuracy"] == pytest.approx(0.5)

    dummy = constant_score_metrics(positive=2, negative=8, score=0.25, threshold=0.225)
    assert dummy["predicted_positives"] == 10
    assert dummy["f1"] == pytest.approx(4 / 12)


def test_threshold_selection_and_tie_breaking():
    rows = [
        {"threshold": 0.10, "f1": 0.50, "precision": 0.40, "recall": 0.66},
        {"threshold": 0.20, "f1": 0.60, "precision": 0.50, "recall": 0.75},
        {"threshold": 0.25, "f1": 0.60, "precision": 0.55, "recall": 0.66},
        {"threshold": 0.30, "f1": 0.60, "precision": 0.55, "recall": 0.66},
    ]
    winner = select_operating_threshold(rows)
    assert winner["threshold"] == 0.30


def test_ece_skips_empty_bins():
    bins = [
        {"rows": 4, "abs_difference": 0.1},
        {"rows": 0, "abs_difference": None},
        {"rows": 6, "abs_difference": 0.2},
    ]
    assert compute_ece(bins) == pytest.approx(0.4 * 0.1 + 0.6 * 0.2)


def test_normalize_flight_record_validation_and_2400():
    norm_2400 = normalize_flight_record({
        "FlightDate": "2024-08-15",
        "Reporting_Airline": "AA",
        "Origin": "ATL",
        "Dest": "LAX",
        "CRSDepTime": "2400",
        "CRSArrTime": "0145",
        "Distance": 1947,
        "CRSElapsedTime": None,
    })
    assert norm_2400["FlightDate"] == date(2024, 8, 15)
    assert (norm_2400["scheduled_departure_hour"], norm_2400["scheduled_departure_minute"]) == (0, 0)
    assert norm_2400["scheduled_duration_quality"] == "missing"

    for bad in (
        {"FlightDate": "2024-02-30", "CRSDepTime": "0800", "CRSArrTime": "0900", "Distance": 100},
        {"FlightDate": "2024-08-15", "CRSDepTime": "2500", "CRSArrTime": "0900", "Distance": 100},
        {"FlightDate": "2024-08-15", "CRSDepTime": "1260", "CRSArrTime": "0900", "Distance": 100},
        {"FlightDate": "2024-08-15", "CRSDepTime": "0800", "CRSArrTime": "0900", "Distance": 0},
        {"FlightDate": "2024-08-15", "CRSDepTime": "0800", "CRSArrTime": "0900", "Distance": -5},
    ):
        with pytest.raises(ValueError):
            normalize_flight_record(bad)


@pytest.mark.integration
def test_strict_boundary_histogram_and_calibration(spark):
    # Includes exact IEEE-754 decimal boundary 0.113 and 0.500 and exact 0.0 / 1.0 scores.
    data = [
        (0.0, 0.0),
        (0.0, 0.113),
        (1.0, 0.1130001),
        (1.0, 0.225),
        (0.0, 0.500),
        (1.0, 0.501),
        (1.0, 1.0),
    ]
    scores = spark.createDataFrame(data, ["label", "score"])
    assert scores.select(exact_score_bin(F.col("score")).alias("b")).collect()[1].b == 113

    hist = score_histogram(scores)
    curve = threshold_curve_from_histogram(hist)
    by_milli = {round(row["threshold"] * 1000): row for row in curve}
    direct = verify_key_thresholds_on_scores(scores, [0.0, 0.113, 0.225, 0.500, 1.0])
    for row in direct:
        milli = round(row["threshold"] * 1000)
        assert row["tp"] == by_milli[milli]["tp"]
        assert row["fp"] == by_milli[milli]["fp"]
        assert row["tn"] == by_milli[milli]["tn"]
        assert row["fn"] == by_milli[milli]["fn"]

    # Boundary 0.113: score=0.113 is NOT > 0.113; score=0.1130001 IS > 0.113.
    assert by_milli[113]["tp"] == 4 and by_milli[113]["fp"] == 1
    # Boundary 0.225: score=0.225 is NOT > 0.225.
    assert by_milli[225]["tp"] == 2 and by_milli[225]["fp"] == 1
    # Boundary 0.500: score=0.500 is NOT > 0.500.
    assert by_milli[500]["tp"] == 2 and by_milli[500]["fp"] == 0

    eps = 1e-15
    cal_summary, cal_bins = compute_calibration_and_logloss(scores, n_bins=10, eps=eps)
    expected_loss = sum(
        -(y * math.log(min(max(s, eps), 1 - eps)) + (1 - y) * math.log(1 - min(max(s, eps), 1 - eps)))
        for y, s in data
    ) / len(data)
    assert cal_summary["log_loss"] == pytest.approx(expected_loss)
    empty_bins = [b for b in cal_bins if b["rows"] == 0]
    assert empty_bins and all(b["mean_score"] is None for b in empty_bins)
    assert cal_summary["ece"] == pytest.approx(compute_ece(cal_bins))


@pytest.mark.integration
def test_release_lock_guards_and_inference(spark, synthetic_release, monkeypatch, tmp_path):
    gold = synthetic_release["gold"]
    models = synthetic_release["models"]
    releases = synthetic_release["releases"]
    identity = synthetic_release["identity"]

    monkeypatch.setattr("flight_predict.release.verify_gold", lambda g, m: (identity, {"splits": []}))
    monkeypatch.setattr("flight_predict.evaluate.verify_gold", lambda g, m: (identity, {"splits": []}))

    # 1. Test evaluation must be blocked before release manifest exists.
    missing_manifest = releases / RELEASE_ID / "release_manifest.json"
    with pytest.raises(FileNotFoundError):
        load_and_verify_release(missing_manifest, gold_path=gold, models_root=models)

    args = SimpleNamespace(
        gold=gold,
        manifest=synthetic_release["manifest_path"],
        models=models,
        releases=releases,
        report=tmp_path / "report",
        physical_volume=Path("/"),
        verify=False,
    )
    with pytest.raises(FileNotFoundError):
        run_test_phase(spark, args, tmp_path / "scratch")

    # 1b. Default 110-feature dimension check rejects a 30-dim synthetic preprocessor.
    with pytest.raises(ValueError, match="110"):
        create_release_manifest(
            missing_manifest,
            gold_path=gold,
            gold_manifest_path=synthetic_release["manifest_path"],
            models_root=models,
            experiment_id="lr",
            threshold=0.10,
            threshold_selection_rule="synthetic test",
            validation_metrics={"rows": 30, "f1": 0.5},
            spark_version=spark.version,
        )

    # 2. Lock release with low threshold (e.g., 0.10) to verify non-0.5 operating threshold is used.
    dim = len(synthetic_release["preprocessor"].parameters["component_order"])
    manifest = create_release_manifest(
        missing_manifest,
        gold_path=gold,
        gold_manifest_path=synthetic_release["manifest_path"],
        models_root=models,
        experiment_id="lr",
        threshold=0.10,
        threshold_selection_rule="synthetic test",
        validation_metrics={"rows": 30, "f1": 0.5},
        spark_version=spark.version,
        expected_feature_dim=dim,
    )
    # Idempotent re-creation with identical decision succeeds; conflicting threshold raises FileExistsError.
    assert create_release_manifest(
        missing_manifest,
        gold_path=gold,
        gold_manifest_path=synthetic_release["manifest_path"],
        models_root=models,
        experiment_id="lr",
        threshold=0.10,
        threshold_selection_rule="synthetic test",
        validation_metrics={"rows": 30, "f1": 0.5},
        spark_version=spark.version,
        expected_feature_dim=dim,
    )["config_fingerprint"] == manifest["config_fingerprint"]

    with pytest.raises(FileExistsError):
        create_release_manifest(
            missing_manifest,
            gold_path=gold,
            gold_manifest_path=synthetic_release["manifest_path"],
            models_root=models,
            experiment_id="lr",
            threshold=0.25,
            threshold_selection_rule="synthetic test",
            validation_metrics={"rows": 30, "f1": 0.5},
            spark_version=spark.version,
            expected_feature_dim=dim,
        )

    # 3. Inference uses locked threshold (not 0.5), works without label, handles OTHER and missing duration.
    monkeypatch.setattr("flight_predict.release.EXPECTED_FEATURE_DIM", dim)
    service = FlightPredictionService.from_release(spark, missing_manifest, gold_path=gold, models_root=models)
    res_other = service.predict_one({
        "FlightDate": "2024-08-15",
        "Reporting_Airline": "UNSEEN",
        "Origin": "ZZZ",
        "Dest": "LAX",
        "CRSDepTime": "2400",
        "CRSArrTime": "0300",
        "Distance": 700.0,
        "CRSElapsedTime": None,
    })
    assert res_other["release_id"] == RELEASE_ID
    assert res_other["threshold"] == 0.10
    assert res_other["carrier_bucket"] == "OTHER"
    assert res_other["origin_bucket"] == "OTHER"
    assert res_other["route_bucket"] == "OTHER"
    assert res_other["scheduled_duration_imputed"] == 1
    assert res_other["prediction"] == int(res_other["score"] > 0.10)

    # 4. Tampering with preprocessor fingerprint or model file must fail verification.
    tampered_release = tmp_path / "tampered_release.json"
    bad_manifest = {**manifest, "preprocessor_fingerprint": "0" * 64}
    bad_manifest["config_fingerprint"] = compute_release_fingerprint(bad_manifest)
    _write_json(tampered_release, bad_manifest)
    with pytest.raises(ValueError, match="preprocessor"):
        load_and_verify_release(tampered_release, gold_path=gold, models_root=models)

    tampered_model_release = tmp_path / "tampered_model_release.json"
    bad_model = {**manifest, "model_files": {}}
    bad_model["config_fingerprint"] = compute_release_fingerprint(bad_model)
    _write_json(tampered_model_release, bad_model)
    with pytest.raises(ValueError, match="model"):
        load_and_verify_release(tampered_model_release, gold_path=gold, models_root=models)

    # 4b. Idempotency check on existing immutable test_report.json.
    report_dir = tmp_path / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    _write_json(releases / RELEASE_ID / "test_report.json", {"config_fingerprint": manifest["config_fingerprint"]})
    _write_json(report_dir / "test_metrics.json", {"config_fingerprint": manifest["config_fingerprint"]})
    run_test_phase(spark, args, tmp_path / "scratch")
    _write_json(releases / RELEASE_ID / "test_report.json", {"config_fingerprint": "tampered"})
    with pytest.raises(ValueError, match="immutable test report"):
        run_test_phase(spark, args, tmp_path / "scratch")

    # 4c. Modifying actual model directory on disk fails release verification.
    extra_file = models / "lr" / "model" / "tamper.tmp"
    extra_file.touch()
    try:
        with pytest.raises(ValueError, match="Saved model or input fingerprint differs"):
            load_and_verify_release(missing_manifest, gold_path=gold, models_root=models)
    finally:
        extra_file.unlink()

    # 5. Error analysis runs cleanly on synthetic scored frame.
    scored = spark.read.parquet(str(gold)).where("split = 'test'")
    from flight_predict.training_metrics import classify, model_scores
    scored_pred = model_scores(
        synthetic_release["lr_model"].transform(scored),
        threshold=0.5,
        identifiers=(
            "FlightDate", "Reporting_Airline", "Origin", "Dest",
            "carrier_bucket", "origin_bucket", "destination_bucket", "route_bucket", "features",
        ),
    ).withColumn("prediction", classify(F.col("score"), 0.10))
    ea = compute_error_analysis(scored_pred, min_rows=10, min_positives=2)
    assert any(r["dimension"] == "carrier" for r in ea)
    assert any(r["dimension"] == "route_other" for r in ea)
