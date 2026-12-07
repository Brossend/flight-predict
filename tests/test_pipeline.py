import json
import shutil
import sys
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
    _cli_main,
    build_dag,
    downstream_closure,
    plan_pipeline,
    run_pipeline,
    validate_and_order_dag,
)
from flight_predict.pipeline_artifacts import (
    INTEGRITY_RECEIPT_NAME,
    load_trusted_checkpoint,
    verify_test_report_integrity_receipt,
    verify_training,
    verify_validation,
    write_test_report_integrity_receipt,
)
from flight_predict.pipeline_candidate import (
    resolve_candidate_work_root,
    run_synthetic_candidate_pipeline,
    validate_candidate_id,
)
from flight_predict.pipeline_config import resolve_pipeline_config
from flight_predict.pipeline_monitoring import monitor_gold_data, monitor_predictions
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


def test_config_loading_and_fingerprint():
    cfg_a = resolve_pipeline_config(Path("configs/pipeline.json"))
    cfg_b = resolve_pipeline_config(Path("configs/pipeline.json"))
    assert cfg_a.config_fingerprint == cfg_b.config_fingerprint
    assert cfg_a.active_release_id == "fp007-v1"
    assert cfg_a.resolved["schemas"]["feature_dimension"] == 110
    assert cfg_a.resolved["candidate_mode"]["engine"] == "synthetic_isolated"
    assert cfg_a.resolved["candidate_mode"]["real_data_retraining_supported"] is False

    cfg_c = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        config_overrides={"active_release_id": "candidate-x"},
    )
    assert cfg_c.config_fingerprint != cfg_a.config_fingerprint


def test_candidate_id_validation_and_symlink_containment(tmp_path):
    assert validate_candidate_id("cand-01_A") == "cand-01_A"
    resolved = resolve_candidate_work_root(tmp_path, "cand-01")
    assert resolved == (tmp_path / "artifacts/candidates/cand-01").resolve()

    invalid_ids = [
        "",
        ".",
        "..",
        "../escape",
        "/abs/path",
        "sub/dir",
        "sub\\dir",
        "a" * 65,
        "has space",
        "кандидат",
        "-leading-dash",
        "fp007-v1",
        "lr",
    ]
    for bad in invalid_ids:
        with pytest.raises(ValueError):
            validate_candidate_id(bad)

    outside = tmp_path / "outside"
    outside.mkdir()
    cand_dir = tmp_path / "artifacts/candidates/sym-cand"
    try:
        cand_dir.symlink_to(outside, target_is_directory=True)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match="symbolic link"):
            resolve_candidate_work_root(tmp_path, "sym-cand")


def test_cli_train_candidate_exit_codes_and_contract(monkeypatch, capsys):
    # 1. Success propagates exit code 0.
    monkeypatch.setattr(
        "flight_predict.pipeline_candidate.run_synthetic_candidate_pipeline",
        lambda cfg, candidate_id: {"candidate_id": candidate_id, "execution_scope": "synthetic_isolated", "exit_code": 0},
    )
    monkeypatch.setattr(sys, "argv", ["pipeline", "--mode", "train-candidate-synthetic", "--candidate-id", "cand-ok"])
    assert _cli_main() == 0

    # 2. Failure propagates non-zero exit code 1.
    monkeypatch.setattr(
        "flight_predict.pipeline_candidate.run_synthetic_candidate_pipeline",
        lambda cfg, candidate_id: {"candidate_id": candidate_id, "execution_scope": "synthetic_isolated", "exit_code": 1},
    )
    monkeypatch.setattr(sys, "argv", ["pipeline", "--mode", "train-candidate", "--candidate-id", "cand-fail"])
    assert _cli_main() == 1

    # 3. Unsupported real dataset candidate mode is explicitly rejected with non-zero code.
    monkeypatch.setattr(
        sys, "argv",
        ["pipeline", "--mode", "train-candidate", "--candidate-id", "cand-real", "--candidate-source", "real"],
    )
    assert _cli_main() == 2
    assert "UnsupportedCandidateSource" in capsys.readouterr().err

    # 4. Unused real-period arguments are not accepted by CLI.
    monkeypatch.setattr(
        sys, "argv",
        ["pipeline", "--mode", "train-candidate", "--candidate-id", "cand-1", "--test-start", "2024-07-01"],
    )
    with pytest.raises(SystemExit) as exc:
        _cli_main()
    assert exc.value.code == 2


def test_plan_skip_failure_block_resume_and_state(tmp_path):
    cfg = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        path_overrides={"pipeline_state_dir": tmp_path / "state"},
        config_overrides={"active_release_id": "synthetic-test-rel"},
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
        if not p.is_file() or p.read_text(encoding="utf-8") != "ok-c":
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

    code1, res1 = run_pipeline(cfg, mode="run", dag=dag, stage_executors=executors, stage_verifiers=verifiers)
    assert code1 == 1
    assert calls == ["b"]
    assert res1["stages"]["a"]["status"] == "SKIPPED"
    assert res1["stages"]["b"]["status"] == "FAILED"
    assert res1["stages"]["c"]["status"] == "BLOCKED"
    run_dir = Path(res1["run_dir"])
    for fname in ("manifest.json", "resolved_config.json", "stages.json", "metrics.json", "execution.log"):
        assert (run_dir / fname).is_file()
    assert (tmp_path / "state/latest_run.json").is_file()

    (markers / "a.out").write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted a"):
        verify_a(cfg, {})
    (markers / "a.out").write_text("ok-a", encoding="utf-8")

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

    code3, res3 = run_pipeline(cfg, mode="run", dag=dag, stage_executors=executors, stage_verifiers=verifiers)
    assert code3 == 0
    assert calls == ["b", "b", "c"]
    assert all(res3["stages"][sid]["status"] == "SKIPPED" for sid in ("a", "b", "c"))


def test_accepted_release_dependency_protection_in_plan_run_and_rebuild(tmp_path):
    cfg = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        path_overrides={
            "bronze_dir": tmp_path / "missing_bronze",
            "bronze_manifest": tmp_path / "missing_bronze/manifest.json",
            "pipeline_state_dir": tmp_path / "state",
        },
    )
    # 1. Plan marks protected dependencies as BLOCKED_BY_ACCEPTED_RELEASE (never plain RUN).
    plan = plan_pipeline(cfg, check_zip_sha256=False)
    by_stage = {s["stage_id"]: s for s in plan["stages"]}
    for protected_stage in ("ingestion", "etl", "features", "training", "validation", "release_lock", "test_evaluation"):
        assert by_stage[protected_stage]["action"] == "BLOCKED_BY_ACCEPTED_RELEASE"
        assert by_stage[protected_stage]["allowed_in_run"] is False
    assert plan["blocked_count"] == 7
    assert not (tmp_path / "missing_bronze").exists()

    # 2. Run fails cleanly on protected stage without attempting recomputation.
    code, res = run_pipeline(cfg, mode="run", check_zip_sha256=False)
    assert code == 1
    assert res["stages"]["ingestion"]["status"] == "FAILED"
    assert res["stages"]["etl"]["status"] == "BLOCKED"
    assert res["stages"]["features"]["status"] == "BLOCKED"

    # 3. Rebuild forbids overwriting any dependency stage of fp007-v1.
    for stage in ("ingestion", "etl", "features", "training", "validation", "release_lock", "test_evaluation"):
        with pytest.raises(ValueError, match="accepted release"):
            run_pipeline(cfg, mode="rebuild", stages_to_rebuild=(stage,))

    # 4. Non-protected candidate config shows normal RUN in plan without modifying files.
    cand_cfg = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        path_overrides={
            "bronze_dir": tmp_path / "missing_bronze",
            "bronze_manifest": tmp_path / "missing_bronze/manifest.json",
            "pipeline_state_dir": tmp_path / "state2",
        },
        config_overrides={"active_release_id": "fresh-candidate"},
    )
    cand_plan = plan_pipeline(cand_cfg, check_zip_sha256=False)
    assert cand_plan["run_count"] == 9
    assert cand_plan["blocked_count"] == 0


def test_trusted_checkpoint_and_simultaneous_tamper_detection(tmp_path):
    trusted = load_trusted_checkpoint("fp007-v1")
    assert trusted is not None

    real_rel_dir = Path("artifacts/releases/fp007-v1")
    real_metrics = Path("docs/model-evaluation/test_metrics.json")
    copy_rel = tmp_path / "accepted-release"
    copy_rel.mkdir()
    for fname in ("release_manifest.json", "test_report.json", INTEGRITY_RECEIPT_NAME):
        shutil.copy2(real_rel_dir / fname, copy_rel / fname)
    copy_metrics = tmp_path / "test_metrics.json"
    shutil.copy2(real_metrics, copy_metrics)
    manifest = json.loads((copy_rel / "release_manifest.json").read_text(encoding="utf-8"))

    # 0. Unmodified copies verify cleanly.
    verify_test_report_integrity_receipt(copy_rel, copy_metrics, manifest, trusted_checkpoint=trusted)

    # 1. Deleting receipt on original unmodified files safely restores identical receipt.
    (copy_rel / INTEGRITY_RECEIPT_NAME).unlink()
    restored = write_test_report_integrity_receipt(copy_rel, copy_metrics, manifest, trusted_checkpoint=trusted)
    assert restored == json.loads((real_rel_dir / INTEGRITY_RECEIPT_NAME).read_text(encoding="utf-8"))

    # 2. Tampering ONE report (test_metrics.json) with unchanged config_fingerprint is detected.
    tampered_m = json.loads(copy_metrics.read_text(encoding="utf-8"))
    tampered_m["f1"] = 0.999999
    _write_json(copy_metrics, tampered_m)
    with pytest.raises(ValueError, match="differs"):
        verify_test_report_integrity_receipt(copy_rel, copy_metrics, manifest, trusted_checkpoint=trusted)

    # 3. Simultaneously tampering BOTH test_report.json AND test_metrics.json consistently
    #    AND deleting test_report_integrity.json is STILL rejected by trusted checkpoint!
    tampered_r = json.loads((copy_rel / "test_report.json").read_text(encoding="utf-8"))
    tampered_r["test_metrics"]["f1"] = 0.999999
    _write_json(copy_rel / "test_report.json", tampered_r)
    (copy_rel / INTEGRITY_RECEIPT_NAME).unlink()
    with pytest.raises(ValueError, match="trusted fp007-v1 checkpoint"):
        write_test_report_integrity_receipt(copy_rel, copy_metrics, manifest, trusted_checkpoint=trusted)
    with pytest.raises(FileNotFoundError):
        verify_test_report_integrity_receipt(copy_rel, copy_metrics, manifest, trusted_checkpoint=trusted)


def test_material_config_change_invalidates_skip(tmp_path):
    models = tmp_path / "models"
    training = tmp_path / "training"
    paths = {"models_dir": models, "training_report": training}
    base_cfg = resolve_pipeline_config(path_overrides=paths)
    validation = json.loads(
        (base_cfg.path("evaluation_report") / "validation_metrics.json").read_text(encoding="utf-8"),
    )
    training.mkdir()
    records = []
    for model_id in ("dummy", "lr"):
        directory = models / model_id
        directory.mkdir(parents=True)
        if model_id == "lr":
            (directory / "model").mkdir()
            (directory / "model" / "fixture").write_bytes(b"model payload for checksum verification")
        record = {
            "id": model_id, "algorithm": model_id, "files": model_files(directory / "model"),
            "auc_bins": base_cfg.training_config["auc_bins"],
            "threshold": base_cfg.training_config["threshold"],
            "parameters": base_cfg.training_config["lr"] if model_id == "lr" else {},
            "metrics": {"pr_auc": validation["pr_auc"]},
        }
        _write_json(directory / "experiment.json", record)
        _write_json(directory / "evaluation.json", record["metrics"])
        records.append(record)
    _write_json(models / "model_registry.json", {"experiments": records})
    _write_json(training / "model_manifest.json", {item["id"]: {"files": item["files"]} for item in records})

    training_info = verify_training(base_cfg)
    verify_validation(base_cfg, training_info)

    # Changing material training parameter (regParam) must fail verify_training even if files exist.
    changed_lr_cfg = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        path_overrides=paths,
        config_overrides={"training_config": {**base_cfg.training_config, "lr": {**base_cfg.training_config["lr"], "regParam": 0.05}}},
    )
    with pytest.raises(ValueError, match="regParam"):
        verify_training(changed_lr_cfg)

    # Changing material validation rule must fail verify_validation even if files exist.
    changed_rule_cfg = resolve_pipeline_config(
        Path("configs/pipeline.json"),
        path_overrides=paths,
        config_overrides={"threshold_selection_rule": "max balanced_accuracy"},
    )
    with pytest.raises(ValueError, match="threshold_selection_rule"):
        verify_validation(changed_rule_cfg, training_info)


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

    gold_mon = monitor_gold_data(spark.read.parquet(str(gold)).where("split = 'train'"), expected_dim=dim)
    assert gold_mon["imputed_duration_count"] == 1
    assert any(a["code"] == "IMPUTED_DURATION_UNDERREPRESENTED" for a in gold_mon["alerts"])

    scored = model_scores(
        lr_model.transform(test_df), threshold=0.5,
        identifiers=("carrier_bucket", "origin_bucket", "destination_bucket", "route_bucket", "scheduled_duration_imputed"),
    ).withColumn("prediction", classify(F.col("score"), 0.225))
    mon_labeled = monitor_predictions(scored, threshold=0.225, baseline_metrics={"mean_score": 0.5, "alert_rate": 0.5})
    assert mon_labeled["labels_available"] is True and mon_labeled["supervised_metrics"] is not None
    mon_unlabeled = monitor_predictions(scored.drop("label"), threshold=0.225)
    assert mon_unlabeled["labels_available"] is False and mon_unlabeled["supervised_metrics"] is None
    assert "p50" in mon_unlabeled["score_quantiles"]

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
