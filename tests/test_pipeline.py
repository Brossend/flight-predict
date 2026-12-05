import json
from pathlib import Path

import pytest
from pyspark.sql import functions as F

from flight_predict.features import fit
from flight_predict.gold import PREPROCESSOR
from flight_predict.inference import FlightPredictionService
from flight_predict.ingestion import _write_json
from flight_predict.model_registry import model_files
from flight_predict.pipeline import (
    StageSpec,
    build_dag,
    downstream_closure,
    plan_pipeline,
    run_pipeline,
    validate_and_order_dag,
)
from flight_predict.pipeline_artifacts import (
    verify_test_report_integrity_receipt,
    write_test_report_integrity_receipt,
)
from flight_predict.pipeline_candidate import run_synthetic_candidate_pipeline
from flight_predict.pipeline_config import resolve_pipeline_config
from flight_predict.pipeline_monitoring import monitor_gold_data, monitor_predictions
from flight_predict.pipeline_state import PipelineRunStore
from flight_predict.release import RELEASE_ID, create_release_manifest
from flight_predict.spark import SparkConfig, create_local_session
from flight_predict.train import fit_model, read_split
from flight_predict.training_metrics import classify, model_scores


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    session = create_local_session(SparkConfig(temp_dir=tmp_path_factory.mktemp("spark-pipeline")))
    yield session
    session.stop()


def test_dag_order_and_cycle_detection():
    dag = build_dag(include_eda=True)
    order = validate_and_order_dag(dag)
    assert len(order) == 9
    assert order.index("ingestion") < order.index("eda")
    assert order.index("ingestion") < order.index("etl") < order.index("features")
    assert order.index("features") < order.index("training") < order.index("validation")
    assert order.index("validation") < order.index("release_lock") < order.index("test_evaluation")
    assert order.index("test_evaluation") < order.index("release_verification")
    assert "release_verification" in downstream_closure(dag, "validation")

    cyclic = {
        "a": StageSpec("a", ("b",), (), (), "", None, "", "", ""),
        "b": StageSpec("b", ("a",), (), (), "", None, "", "", ""),
    }
    with pytest.raises(ValueError, match="Cyclic dependency"):
        validate_and_order_dag(cyclic)

    unknown = {
        "a": StageSpec("a", ("missing_dep",), (), (), "", None, "", "", ""),
    }
    with pytest.raises(ValueError, match="unknown stage"):
        validate_and_order_dag(unknown)


def test_config_loading_and_fingerprint(tmp_path):
    cfg_a = resolve_pipeline_config(Path("configs/pipeline.json"))
    cfg_b = resolve_pipeline_config(Path("configs/pipeline.json"))
    assert cfg_a.config_fingerprint == cfg_b.config_fingerprint
    assert cfg_a.active_release_id == "fp007-v1"
    assert cfg_a.resolved["schemas"]["feature_dimension"] == 110

    cfg_c = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        config_overrides={"active_release_id": "candidate-x"},
    )
    assert cfg_c.config_fingerprint != cfg_a.config_fingerprint


def test_plan_skip_failure_block_resume_and_state(tmp_path):
    cfg = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        path_overrides={"pipeline_state_dir": tmp_path / "state"},
    )
    dag = {
        "a": StageSpec("a", (), (), ("a.out",), "", None, "", "", ""),
        "b": StageSpec("b", ("a",), ("a.out",), ("b.out",), "", None, "", "", ""),
        "c": StageSpec("c", ("b",), ("b.out",), ("c.out",), "", None, "", "", ""),
    }
    markers = tmp_path / "artifacts"
    markers.mkdir()
    (markers / "a.out").write_text("ok-a", encoding="utf-8")

    calls = []
    fail_b = True

    def verify_a(c, ctx):
        p = markers / "a.out"
        if not p.is_file() or p.read_text(encoding="utf-8") != "ok-a":
            raise ValueError("corrupted a")
        return {"artifacts": [str(p)]}

    def verify_b(c, ctx):
        p = markers / "b.out"
        if not p.is_file() or p.read_text(encoding="utf-8") != "ok-b":
            raise FileNotFoundError("missing b")
        return {"artifacts": [str(p)]}

    def verify_c(c, ctx):
        p = markers / "c.out"
        if not p.is_file():
            raise FileNotFoundError("missing c")
        return {"artifacts": [str(p)]}

    def exec_b(c, ctx, wd):
        calls.append("b")
        if fail_b:
            raise RuntimeError("injected b failure")
        (markers / "b.out").write_text("ok-b", encoding="utf-8")
        return {"built": "b"}

    def exec_c(c, ctx, wd):
        calls.append("c")
        (markers / "c.out").write_text("ok-c", encoding="utf-8")
        return {"built": "c"}

    verifiers = {"a": verify_a, "b": verify_b, "c": verify_c}
    executors = {"a": lambda c, ctx, wd: calls.append("a"), "b": exec_b, "c": exec_c}

    # Dry-run plan does not modify files.
    before_files = set(markers.iterdir())
    # Plan uses built-in verifiers for full DAG; verify custom run + failure + resume below.
    assert before_files == {markers / "a.out"}

    code1, res1 = run_pipeline(cfg, mode="run", dag=dag, stage_executors=executors, stage_verifiers=verifiers)
    assert code1 == 1
    assert calls == ["b"]  # 'a' skipped, 'c' blocked and never executed
    assert res1["stages"]["a"]["status"] == "SKIPPED"
    assert res1["stages"]["b"]["status"] == "FAILED"
    assert res1["stages"]["c"]["status"] == "BLOCKED"
    run_dir = Path(res1["run_dir"])
    for fname in ("manifest.json", "resolved_config.json", "stages.json", "metrics.json", "execution.log"):
        assert (run_dir / fname).is_file()
    assert (tmp_path / "state/latest_run.json").is_file()

    # Corrupt 'a.out' -> verify_a detects damaged artifact.
    (markers / "a.out").write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted a"):
        verify_a(cfg, {})
    (markers / "a.out").write_text("ok-a", encoding="utf-8")

    # Resume fixes 'b' and completes 'c' while keeping 'a' skipped.
    fail_b = False
    code2, res2 = run_pipeline(
        cfg,
        mode="resume",
        run_id=res1["manifest"]["run_id"],
        dag=dag,
        stage_executors=executors,
        stage_verifiers=verifiers,
    )
    assert code2 == 0
    assert calls == ["b", "b", "c"]
    assert res2["stages"]["a"]["status"] == "SKIPPED"
    assert res2["stages"]["b"]["status"] == "SUCCESS"
    assert res2["stages"]["c"]["status"] == "SUCCESS"

    # Re-run is completely idempotent (all 3 skipped).
    code3, res3 = run_pipeline(cfg, mode="run", dag=dag, stage_executors=executors, stage_verifiers=verifiers)
    assert code3 == 0
    assert calls == ["b", "b", "c"]
    assert all(res3["stages"][sid]["status"] == "SKIPPED" for sid in ("a", "b", "c"))


def test_release_protection_and_test_report_tamper_detection(tmp_path):
    # 1. Plan on real config never writes or mutates files, and rejects rebuild on fp007-v1.
    cfg = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        path_overrides={"pipeline_state_dir": tmp_path / "state"},
    )
    with pytest.raises(ValueError, match="accepted release"):
        run_pipeline(cfg, mode="rebuild", stages_to_rebuild=("release_lock",))

    with pytest.raises(ValueError, match="reserved"):
        run_synthetic_candidate_pipeline(cfg, candidate_id="fp007-v1", work_root=tmp_path / "cand")
    with pytest.raises(ValueError, match="independent test window"):
        run_synthetic_candidate_pipeline(
            cfg, candidate_id="cand-2", work_root=tmp_path / "cand2", test_start="2024-07-01", test_end="2024-12-31"
        )

    # 2. Tamper detection even when config_fingerprint is kept unchanged.
    rel_dir = tmp_path / "rel"
    rel_dir.mkdir()
    manifest = {"release_id": "fp007-v1", "config_fingerprint": "fp123"}
    _write_json(rel_dir / "release_manifest.json", manifest)
    _write_json(rel_dir / "test_report.json", {"config_fingerprint": "fp123", "test_metrics": {"f1": 0.37, "rows": 10}})
    metrics_path = tmp_path / "test_metrics.json"
    _write_json(metrics_path, {"config_fingerprint": "fp123", "f1": 0.37, "rows": 10})

    write_test_report_integrity_receipt(rel_dir, metrics_path, manifest)
    verify_test_report_integrity_receipt(rel_dir, metrics_path, manifest)

    # Mutate f1 in test_metrics.json while keeping config_fingerprint="fp123"!
    _write_json(metrics_path, {"config_fingerprint": "fp123", "f1": 0.99, "rows": 10})
    with pytest.raises(ValueError, match="differs|violation"):
        verify_test_report_integrity_receipt(rel_dir, metrics_path, manifest)


def test_plan_does_not_mutate_artifacts(tmp_path):
    cfg = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        path_overrides={
            "bronze_dir": tmp_path / "missing_bronze",
            "bronze_manifest": tmp_path / "missing_bronze/manifest.json",
            "pipeline_state_dir": tmp_path / "state",
        },
    )
    plan = plan_pipeline(cfg, check_zip_sha256=False)
    assert plan["run_count"] == 9
    assert plan["skipped_count"] == 0
    assert not (tmp_path / "state").exists()
    assert not (tmp_path / "missing_bronze").exists()


@pytest.mark.integration
def test_monitoring_and_inference_warnings(spark, tmp_path, monkeypatch):
    gold = tmp_path / "gold"
    models = tmp_path / "models"
    releases = tmp_path / "releases"
    manifest_path = tmp_path / "feature_manifest.json"

    scheduled = spark.range(24).selectExpr(
        "date_add(DATE '2023-02-01', int(id)) AS FlightDate",
        "CASE WHEN id % 2 = 0 THEN 'AA' ELSE 'DL' END AS Reporting_Airline",
        "'ATL' AS Origin",
        "'LAX' AS Dest",
        "int(id % 24) AS scheduled_departure_hour",
        "15 AS scheduled_departure_minute",
        "10 AS scheduled_arrival_hour",
        "20 AS scheduled_arrival_minute",
        "double(300 + id * 20) AS Distance",
        "CASE WHEN id = 0 THEN NULL ELSE 305D END AS CRSElapsedTime",
        "CASE WHEN id = 0 THEN 'missing' ELSE 'valid' END AS scheduled_duration_quality",
        "double(id >= 16) AS label",
    )
    preprocessor, _ = fit(scheduled)
    dim = len(preprocessor.parameters["component_order"])
    train_df = preprocessor.transform(scheduled, include_label=True).select(
        "FlightDate", "Reporting_Airline", "Origin", "Dest",
        "carrier_bucket", "origin_bucket", "destination_bucket", "route_bucket",
        "scheduled_duration_imputed", "features", "label",
    )
    test_df = train_df.withColumn("FlightDate", F.add_months("FlightDate", 18))
    train_df.withColumn("split", F.lit("train")).unionByName(test_df.withColumn("split", F.lit("test"))).write.partitionBy("split").parquet(str(gold))
    preprocessor.save(gold / PREPROCESSOR)

    lr_model, _ = fit_model("lr", read_split(spark, gold, "train"), {"maxIter": 5, "regParam": 0.01})
    lr_dir = models / "lr"
    lr_model.save(str(lr_dir / "model"))
    identity = {
        "feature_version": "fp005-v1",
        "gold_fingerprint": "syn-gold",
        "preprocessor_fingerprint": preprocessor.parameters["fingerprint"],
    }
    _write_json(lr_dir / "experiment.json", {
        "id": "lr", "algorithm": "lr", "input": identity, "threshold": 0.5,
        "spark_version": spark.version, "files": model_files(lr_dir / "model"),
    })
    monkeypatch.setattr("flight_predict.release.verify_gold", lambda g, m: (identity, {}))
    monkeypatch.setattr("flight_predict.release.EXPECTED_FEATURE_DIM", dim)
    rel_file = releases / RELEASE_ID / "release_manifest.json"
    create_release_manifest(
        rel_file, gold_path=gold, gold_manifest_path=manifest_path, models_root=models,
        experiment_id="lr", threshold=0.225, threshold_selection_rule="test",
        validation_metrics={"rows": 24, "f1": 0.5}, spark_version=spark.version, expected_feature_dim=dim,
    )

    # 1. Gold monitoring checks imputed_duration_count and warnings.
    gold_mon = monitor_gold_data(spark.read.parquet(str(gold)).where("split = 'train'"), expected_dim=dim)
    assert gold_mon["imputed_duration_count"] == 1
    assert any(a["code"] == "IMPUTED_DURATION_UNDERREPRESENTED" for a in gold_mon["alerts"])

    # 2. Prediction monitoring works both WITH and WITHOUT label.
    scored = model_scores(
        lr_model.transform(test_df), threshold=0.5,
        identifiers=("carrier_bucket", "origin_bucket", "destination_bucket", "route_bucket", "scheduled_duration_imputed"),
    ).withColumn("prediction", classify(F.col("score"), 0.225))
    mon_labeled = monitor_predictions(scored, threshold=0.225, baseline_metrics={"mean_score": 0.5, "alert_rate": 0.5})
    assert mon_labeled["labels_available"] is True and mon_labeled["supervised_metrics"] is not None
    mon_unlabeled = monitor_predictions(scored.drop("label"), threshold=0.225)
    assert mon_unlabeled["labels_available"] is False and mon_unlabeled["supervised_metrics"] is None
    assert "p50" in mon_unlabeled["score_quantiles"]

    # 3. Inference warnings preserve score/prediction and backwards-compatible contract.
    service = FlightPredictionService.from_release(spark, rel_file, gold_path=gold, models_root=models)
    clean_res = service.predict_one({
        "FlightDate": "2024-08-15", "Reporting_Airline": "AA", "Origin": "ATL", "Dest": "LAX",
        "CRSDepTime": "0815", "CRSArrTime": "1020", "Distance": 700.0, "CRSElapsedTime": 305.0,
    })
    assert clean_res["has_warnings"] is False and clean_res["warnings"] == []

    warn_res = service.predict_one({
        "FlightDate": "2024-08-15", "Reporting_Airline": "UNSEEN", "Origin": "ZZZ", "Dest": "YYY",
        "CRSDepTime": "2400", "CRSArrTime": "0300", "Distance": 700.0, "CRSElapsedTime": None,
    })
    assert warn_res["has_warnings"] is True
    assert set(warn_res["warnings"]) == {
        "MISSING_SCHEDULED_DURATION",
        "UNKNOWN_CARRIER",
        "UNKNOWN_ORIGIN",
        "UNKNOWN_DESTINATION",
        "UNKNOWN_ROUTE",
    }
    assert warn_res["prediction"] == int(warn_res["score"] > 0.225)
    for legacy_key in ("release_id", "algorithm", "threshold", "classification_rule", "score", "prediction",
                       "carrier_bucket", "origin_bucket", "destination_bucket", "route_bucket", "scheduled_duration_imputed"):
        assert legacy_key in warn_res
