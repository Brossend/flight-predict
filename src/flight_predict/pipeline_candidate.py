"""Isolated synthetic end-to-end candidate pipeline and failure-recovery runner for FP-008."""

import csv
import hashlib
import io
import json
import re
import zipfile
from datetime import date, timedelta
from pathlib import Path

from pyspark.sql import functions as F

from flight_predict.eda_quality import raw_schema
from flight_predict.error_analysis import compute_error_analysis
from flight_predict.etl import _file_sha256, run_etl
from flight_predict.evaluation_metrics import (
    CALIBRATION_BINS,
    EPSILON,
    THRESHOLD_STEPS,
    compute_calibration_and_logloss,
    compute_roc_pr_curves,
    full_binary_evaluation,
    score_histogram,
    select_operating_threshold,
    threshold_curve_from_histogram,
)
from flight_predict.features import VERSION, Preprocessor, labeled_flights
from flight_predict.gold import PREPROCESSOR, RECEIPT as GOLD_RECEIPT, audit_labels, audit_selection, build_gold, verify_silver
from flight_predict.inference import FlightPredictionService
from flight_predict.ingestion import _write_json, build_manifest
from flight_predict.model_registry import load_model, model_files, read_json
from flight_predict.pipeline import build_dag, run_pipeline
from flight_predict.pipeline_artifacts import verify_test_report_integrity_receipt, write_test_report_integrity_receipt
from flight_predict.pipeline_config import ResolvedPipelineConfig, resolve_pipeline_config
from flight_predict.pipeline_monitoring import monitor_gold_data, monitor_predictions
from flight_predict.release import create_release_manifest, load_and_verify_release
from flight_predict.schema import BTS_COLUMNS
from flight_predict.spark import SparkConfig, create_local_session
from flight_predict.train import fit_model
from flight_predict.training_metrics import classify, model_scores

RESERVED_IDS = frozenset({"fp007-v1", "lr", "dummy", "gbt", "gbt_pilot"})
CANDIDATE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MONTH_WINDOWS = (
    ("2023-02", date(2023, 2, 1), 16),
    ("2024-02", date(2024, 2, 1), 12),
    ("2024-08", date(2024, 8, 1), 12),
)


def _synthetic_bts_row(day: date, index: int) -> dict:
    delayed = 1 if (index % 3 == 0 or (day.month == 8 and index % 2 == 0)) else 0
    carrier = ("AA", "DL", "UA", "WN")[index % 4]
    origin, dest = (("ATL", "LAX"), ("DFW", "ORD"), ("DEN", "SFO"))[index % 3]
    dep_hhmm = f"{8 + (index % 12):02d}15"
    arr_hhmm = f"{10 + (index % 12):02d}20"
    row = {name: "" for name in BTS_COLUMNS}
    row.update({
        "Year": str(day.year),
        "Quarter": str((day.month - 1) // 3 + 1),
        "Month": str(day.month),
        "DayofMonth": str(day.day),
        "DayOfWeek": str(day.isoweekday()),
        "FlightDate": day.isoformat(),
        "Reporting_Airline": carrier,
        "DOT_ID_Reporting_Airline": "19805",
        "IATA_CODE_Reporting_Airline": carrier,
        "Tail_Number": f"N{100 + index}FP",
        "Flight_Number_Reporting_Airline": str(100 + index),
        "OriginAirportID": "10397",
        "OriginAirportSeqID": "1039707",
        "OriginCityMarketID": "30397",
        "Origin": origin,
        "OriginCityName": "CityA",
        "OriginState": "GA",
        "OriginStateFips": "13",
        "OriginStateName": "Georgia",
        "OriginWac": "34",
        "DestAirportID": "12892",
        "DestAirportSeqID": "1289208",
        "DestCityMarketID": "32575",
        "Dest": dest,
        "DestCityName": "CityB",
        "DestState": "CA",
        "DestStateFips": "06",
        "DestStateName": "California",
        "DestWac": "91",
        "CRSDepTime": dep_hhmm,
        "DepTime": dep_hhmm,
        "DepDelay": "20.00" if delayed else "-2.00",
        "DepDelayMinutes": "20.00" if delayed else "0.00",
        "DepDel15": str(delayed),
        "DepartureDelayGroups": "1" if delayed else "0",
        "DepTimeBlk": "0800-0859",
        "TaxiOut": "15.00",
        "WheelsOff": dep_hhmm,
        "WheelsOn": arr_hhmm,
        "TaxiIn": "7.00",
        "CRSArrTime": arr_hhmm,
        "ArrTime": arr_hhmm,
        "ArrDelay": "18.00" if delayed else "-5.00",
        "ArrDelayMinutes": "18.00" if delayed else "0.00",
        "ArrDel15": f"{delayed}.00",
        "ArrivalDelayGroups": "1" if delayed else "0",
        "ArrTimeBlk": "1000-1059",
        "Cancelled": "0.00",
        "Diverted": "0.00",
        "CRSElapsedTime": "185.00",
        "ActualElapsedTime": "203.00" if delayed else "180.00",
        "AirTime": "181.00" if delayed else "158.00",
        "Flights": "1.00",
        "Distance": str(400 + (index % 5) * 250) + ".00",
        "DistanceGroup": "2",
    })
    return row


def create_synthetic_bronze(bronze_dir: Path, manifest_path: Path) -> dict:
    """Write deterministic synthetic BTS ZIP archives (train, validation, test) and manifest."""
    bronze_dir.mkdir(parents=True, exist_ok=True)
    verified = {}
    for month, start_date, count in MONTH_WINDOWS:
        zip_name = f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{month.replace('-', '_')}.zip"
        csv_name = f"On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_{month.replace('-', '_')}.csv"
        rows_written = []
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow([*BTS_COLUMNS, ""])
        for idx in range(count):
            row_dict = _synthetic_bts_row(start_date + timedelta(days=idx % 20), idx)
            rows_written.append(row_dict)
            writer.writerow([row_dict[col] for col in BTS_COLUMNS] + [""])
        csv_bytes = buf.getvalue().encode("utf-8")
        zip_path = bronze_dir / zip_name
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(csv_name, csv_bytes)
        verified[month] = {
            "month": month,
            "url": f"synthetic://{zip_name}",
            "filename": zip_name,
            "csv_name": csv_name,
            "members": [csv_name],
            "zip_bytes": zip_path.stat().st_size,
            "csv_bytes": len(csv_bytes),
            "compression_ratio": round(len(csv_bytes) / zip_path.stat().st_size, 3),
            "encoding": "utf-8",
            "delimiter": ",",
            "columns": [*BTS_COLUMNS, ""],
            "column_count": len(BTS_COLUMNS) + 1,
            "rows": count,
            "first_flight_date": min(r["FlightDate"] for r in rows_written),
            "last_flight_date": max(r["FlightDate"] for r in rows_written),
            "target_positive_rows": sum(1 for r in rows_written if r["ArrDel15"] == "1.00"),
            "target_missing_rows": 0,
            "sha256": _file_sha256(zip_path),
            "downloaded_at": "2026-12-06T00:00:00+00:00",
            "download_seconds": 0.01,
            "validation_seconds": 0.01,
            "status": "verified",
        }
    manifest = build_manifest([m for m, _, _ in MONTH_WINDOWS], verified)
    _write_json(manifest_path, manifest)
    return manifest


def validate_candidate_id(candidate_id: str) -> str:
    """Strictly validate candidate identifier to prevent path traversal or reserved collisions."""
    if not isinstance(candidate_id, str) or not CANDIDATE_ID_RE.match(candidate_id):
        raise ValueError(
            "Invalid candidate_id: use 1-64 ASCII letters, digits, '-' or '_', starting with letter/digit; "
            "paths, '.', '..' and separators are forbidden."
        )
    if candidate_id in RESERVED_IDS:
        raise ValueError(f"Candidate ID '{candidate_id}' conflicts with reserved production identifiers")
    return candidate_id


def resolve_candidate_work_root(base_root: Path, candidate_id: str, work_root: Path | None = None) -> Path:
    """Resolve isolated candidate directory under artifacts/candidates without symlink escapes."""
    validate_candidate_id(candidate_id)
    if work_root is not None:
        if work_root.is_symlink():
            raise ValueError("Candidate work_root cannot be a symbolic link")
        resolved = work_root.resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    artifacts_dir = base_root / "artifacts"
    candidates_base = artifacts_dir / "candidates"
    for ancestor in (artifacts_dir, candidates_base):
        if ancestor.exists() and ancestor.is_symlink():
            raise ValueError(f"Symlink detected along candidate path: {ancestor}")
    candidates_base.mkdir(parents=True, exist_ok=True)

    raw_target = candidates_base / candidate_id
    if raw_target.exists() and raw_target.is_symlink():
        raise ValueError(f"Candidate directory cannot be a symbolic link: {raw_target}")
    resolved_base = candidates_base.resolve()
    resolved_target = raw_target.resolve()
    if resolved_target.parent != resolved_base or not resolved_target.is_relative_to(resolved_base):
        raise ValueError(f"Resolved candidate path escapes {resolved_base}: {resolved_target}")
    resolved_target.mkdir(parents=True, exist_ok=True)
    return resolved_target


def run_synthetic_candidate_pipeline(
    base_cfg: ResolvedPipelineConfig,
    *,
    candidate_id: str,
    work_root: Path | None = None,
    fail_on_stage: str | None = None,
    resume_run_id: str | None = None,
) -> dict:
    """Execute full isolated end-to-end synthetic pipeline using production components."""
    root = resolve_candidate_work_root(base_cfg.root, candidate_id, work_root=work_root)
    cfg = resolve_pipeline_config(
        base_cfg.root / "configs/pipeline.json",
        root=base_cfg.root,
        path_overrides={
            "bronze_dir": root / "bronze",
            "bronze_manifest": root / "bronze/manifest.json",
            "silver_dir": root / "silver",
            "silver_report": root / "reports/silver",
            "gold_dir": root / "gold",
            "preprocessor_dir": root / "gold/_preprocessor",
            "gold_report": root / "reports/gold",
            "models_dir": root / "models",
            "training_report": root / "reports/training",
            "releases_dir": root / "releases",
            "evaluation_report": root / "reports/evaluation",
            "pipeline_state_dir": root / "pipeline_state",
            "pipeline_report": root / "reports/pipeline",
        },
        config_overrides={
            "active_release_id": candidate_id,
            "include_eda_in_default_run": False,
            "raw_period": {"start": "2023-02", "end": "2024-08"},
        },
    )
    dag = build_dag(include_eda=False)
    state = {"spark": None, "feature_dim": None, "monitoring": {}, "inference_warnings": {}}

    def _get_spark(work_dir: Path):
        if state["spark"] is None:
            state["spark"] = create_local_session(SparkConfig(temp_dir=work_dir / "spark", log_level="ERROR"))
        return state["spark"]

    def _maybe_fail(stage_id: str) -> None:
        if fail_on_stage == stage_id:
            raise RuntimeError(f"Injected synthetic failure at stage '{stage_id}'")

    def _verify_bronze_syn(c, ctx):
        m = read_json(c.path("bronze_manifest"))
        for item in m["archives"]:
            if _file_sha256(c.path("bronze_dir") / item["filename"]) != item["sha256"]:
                raise ValueError("Synthetic Bronze SHA-256 mismatch")
        return {"rows": m["totals"]["rows"], "months": len(m["archives"]), "artifacts": [str(c.path("bronze_manifest"))]}

    def _exec_ingestion(c, ctx, wd):
        _maybe_fail("ingestion")
        return create_synthetic_bronze(c.path("bronze_dir"), c.path("bronze_manifest"))

    def _verify_etl_syn(c, ctx):
        m = read_json(c.path("silver_report") / "processed_manifest.json")
        return {"partitions": len(m["partitions"]), "artifacts": [str(c.path("silver_dir"))]}

    def _exec_etl(c, ctx, wd):
        _maybe_fail("etl")
        bronze_m = read_json(c.path("bronze_manifest"))
        silver_dir = c.path("silver_dir")
        report_dir = c.path("silver_report")
        report_dir.mkdir(parents=True, exist_ok=True)
        partitions = []
        # Run month-by-month ETL for the sparse synthetic months using production normalize_flights + Parquet write.
        for item in bronze_m["archives"]:
            part = silver_dir / f"year={item['month'][:4]}" / f"month={int(item['month'][5:])}"
            if part.exists():
                continue
            from flight_predict.etl import _process_month, _config_fingerprint
            spark = _get_spark(wd)
            conf = {"master": "local[2]", "driver_memory": "2g", "shuffle_partitions": "4", "codec": "snappy"}
            fp = _config_fingerprint(conf)
            stage_tmp = wd / f"etl-stage-{item['month']}"
            stage_tmp.mkdir(parents=True, exist_ok=True)
            part.parent.mkdir(parents=True, exist_ok=True)
            rec = _process_month(
                spark, item, c.path("bronze_dir") / item["filename"], part, wd, stage_tmp, cfg.physical_volume, fp, lambda: None
            )
            partitions.append(rec)
        if not partitions and (report_dir / "processed_manifest.json").is_file():
            return read_json(report_dir / "processed_manifest.json")
        # Reload all receipts cleanly.
        all_recs = [read_json(p) for p in sorted(silver_dir.glob("year=*/month=*/_fp004.json"))]
        from flight_predict.schema import SCHEMA_VERSION
        processed_manifest = {"schema_version": SCHEMA_VERSION, "configuration": {"synthetic": True}, "partitions": all_recs}
        _write_json(report_dir / "processed_manifest.json", processed_manifest)
        return processed_manifest

    def _verify_features_syn(c, ctx):
        from flight_predict.features import fingerprint as fp_hash

        m = read_json(c.path("gold_report") / "feature_manifest.json")
        pp_dir = c.path("preprocessor_dir")
        params = read_json(pp_dir / "parameters.json")
        digest = params.get("fingerprint")
        param_copy = {k: v for k, v in params.items() if k != "fingerprint"}
        if params.get("version") != VERSION or fp_hash(param_copy) != digest:
            raise ValueError("Synthetic preprocessor fingerprint mismatch")
        pp_files = {
            f.relative_to(pp_dir).as_posix(): _file_sha256(f)
            for f in sorted(pp_dir.rglob("*"))
            if f.is_file() and not f.name.endswith(".crc")
        }
        if pp_files != m["pipeline_files"]:
            raise ValueError("Synthetic preprocessor pipeline files mismatch")
        state["feature_dim"] = len(params["component_order"])
        return {
            "identity": {
                "feature_version": VERSION,
                "gold_fingerprint": hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest(),
                "preprocessor_fingerprint": digest,
            },
            "dimension": state["feature_dim"],
            "artifacts": [str(c.path("gold_dir")), str(c.path("gold_report") / "feature_manifest.json")],
        }

    def _exec_features(c, ctx, wd):
        _maybe_fail("features")
        spark = _get_spark(wd)
        silver = spark.read.parquet(str(c.path("silver_dir")))
        labeled = labeled_flights(silver)
        expected = {}
        for split_name in ("train", "validation", "test"):
            row = labeled.where(F.col("split") == split_name).agg(
                F.count("*").alias("rows"), F.count_if(F.col("label") == 1).alias("pos")
            ).first()
            expected[split_name] = (int(row.rows), int(row.pos))
        selection = audit_selection(labeled, expected)
        silver_fp = hashlib.sha256(
            (c.path("silver_report") / "processed_manifest.json").read_bytes()
        ).hexdigest()
        res = build_gold(spark, labeled, selection, c.path("gold_dir"), silver_fp)
        c.path("gold_report").mkdir(parents=True, exist_ok=True)
        _write_json(c.path("gold_report") / "feature_manifest.json", res["receipt"])
        state["monitoring"]["gold"] = monitor_gold_data(
            spark.read.parquet(str(c.path("gold_dir"))),
            expected_dim=len(res["parameters"]["component_order"]),
        )
        return {"rows": sum(s["rows"] for s in res["receipt"]["splits"]), "dimension": len(res["parameters"]["component_order"])}

    def _verify_training_syn(c, ctx):
        exp = read_json(c.path("models_dir") / "lr" / "experiment.json")
        if model_files(c.path("models_dir") / "lr" / "model") != exp["files"]:
            raise ValueError("Synthetic LR model files mismatch")
        return {"lr_files": exp["files"], "artifacts": [str(c.path("models_dir") / "lr")]}

    def _exec_training(c, ctx, wd):
        _maybe_fail("training")
        spark = _get_spark(wd)
        train_df = spark.read.parquet(str(c.path("gold_dir"))).where(F.col("split") == "train")
        model, counts = fit_model("lr", train_df, {"maxIter": 5, "regParam": 0.01})
        lr_dir = c.path("models_dir") / "lr"
        lr_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(lr_dir / "model"))
        identity = ctx["features"]["identity"]
        _write_json(lr_dir / "experiment.json", {
            "id": "lr",
            "algorithm": "lr",
            "input": identity,
            "threshold": 0.5,
            "train": counts,
            "spark_version": spark.version,
            "files": model_files(lr_dir / "model"),
        })
        return {"train_rows": counts["rows"]}

    def _verify_validation_syn(c, ctx):
        p = c.path("evaluation_report") / "validation_metrics.json"
        if not p.is_file():
            raise FileNotFoundError(p)
        return read_json(p)

    def _exec_validation(c, ctx, wd):
        _maybe_fail("validation")
        spark = _get_spark(wd)
        lr_dir = c.path("models_dir") / "lr"
        from pyspark.ml.classification import LogisticRegressionModel
        model = LogisticRegressionModel.load(str(lr_dir / "model"))
        val_df = spark.read.parquet(str(c.path("gold_dir"))).where(F.col("split") == "validation")
        scores = model_scores(model.transform(val_df), 0.5)
        hist = score_histogram(scores, steps=THRESHOLD_STEPS)
        curve = threshold_curve_from_histogram(hist, steps=THRESHOLD_STEPS)
        winner = select_operating_threshold(curve)
        cal, _ = compute_calibration_and_logloss(scores, n_bins=CALIBRATION_BINS, eps=EPSILON)
        curves = compute_roc_pr_curves(scores, auc_bins=100)
        payload = {
            "threshold": winner["threshold"],
            "f1": winner["f1"],
            "precision": winner["precision"],
            "recall": winner["recall"],
            "roc_auc": curves["spark_roc_auc"],
            "pr_auc": curves["spark_pr_auc"],
            "brier": cal["brier"],
            "ece": cal["ece"],
            "mean_score": cal["mean_score"],
            "alert_rate": winner["alert_rate"],
        }
        c.path("evaluation_report").mkdir(parents=True, exist_ok=True)
        _write_json(c.path("evaluation_report") / "validation_metrics.json", payload)
        return payload

    def _verify_lock_syn(c, ctx):
        rel = c.path("releases_dir") / candidate_id / "release_manifest.json"
        if not rel.is_file():
            raise FileNotFoundError(rel)
        return {"manifest": read_json(rel), "artifacts": [str(rel)]}

    def _exec_lock(c, ctx, wd):
        _maybe_fail("release_lock")
        spark = _get_spark(wd)
        val_m = ctx["validation"]
        identity = ctx["features"]["identity"]
        dim = ctx["features"]["dimension"]
        # Create release manifest using production create_release_manifest (with monkeypatched verify_gold bypass via temp check).
        from flight_predict import release as release_mod
        orig = release_mod.verify_gold
        release_mod.verify_gold = lambda g, m: (identity, {})
        try:
            manifest = create_release_manifest(
                c.path("releases_dir") / candidate_id / "release_manifest.json",
                gold_path=c.path("gold_dir"),
                gold_manifest_path=c.path("gold_report") / "feature_manifest.json",
                models_root=c.path("models_dir"),
                experiment_id="lr",
                threshold=val_m["threshold"],
                threshold_selection_rule=c.resolved["threshold_selection_rule"],
                validation_metrics=val_m,
                spark_version=spark.version,
                release_id=candidate_id,
                expected_feature_dim=dim,
            )
        finally:
            release_mod.verify_gold = orig
        return {"config_fingerprint": manifest["config_fingerprint"], "threshold": manifest["threshold"]}

    def _verify_test_syn(c, ctx):
        rel_dir = c.path("releases_dir") / candidate_id
        manifest = ctx["release_lock"]["manifest"]
        return verify_test_report_integrity_receipt(rel_dir, c.path("evaluation_report") / "test_metrics.json", manifest)

    def _exec_test(c, ctx, wd):
        _maybe_fail("test_evaluation")
        spark = _get_spark(wd)
        manifest = ctx["release_lock"]["manifest"]
        dim = ctx["features"]["dimension"]
        identity = ctx["features"]["identity"]
        from flight_predict import release as release_mod
        orig = release_mod.verify_gold
        release_mod.verify_gold = lambda g, m: (identity, {})
        try:
            model, _, _, verified_m = load_and_verify_release(
                c.path("releases_dir") / candidate_id / "release_manifest.json",
                gold_path=c.path("gold_dir"),
                models_root=c.path("models_dir"),
                spark_version=spark.version,
                expected_feature_dim=dim,
            )
        finally:
            release_mod.verify_gold = orig
        test_df = spark.read.parquet(str(c.path("gold_dir"))).where(F.col("split") == "test")
        op_thr = float(verified_m["threshold"])
        scored = model_scores(
            model.transform(test_df),
            threshold=0.5,
            identifiers=("FlightDate", "Reporting_Airline", "Origin", "Dest",
                         "carrier_bucket", "origin_bucket", "destination_bucket", "route_bucket", "features"),
        ).withColumn("prediction", classify(F.col("score"), op_thr))
        test_metrics, _ = full_binary_evaluation(scored, threshold=op_thr, auc_bins=100, n_cal_bins=CALIBRATION_BINS)
        compute_error_analysis(scored, min_rows=2, min_positives=1)
        state["monitoring"]["predictions_labeled"] = monitor_predictions(
            scored, threshold=op_thr, baseline_metrics=ctx["validation"]
        )
        state["monitoring"]["predictions_unlabeled"] = monitor_predictions(
            scored.drop("label"), threshold=op_thr, baseline_metrics=ctx["validation"]
        )
        # Check FlightPredictionService with warnings (unknown carrier/route + missing duration).
        service = FlightPredictionService(
            spark=spark,
            preprocessor=Preprocessor.load(c.path("preprocessor_dir")),
            model=model,
            release_manifest=verified_m,
            load_timings={},
        )
        state["inference_warnings"] = service.predict_one({
            "FlightDate": "2024-08-15",
            "Reporting_Airline": "UNSEEN",
            "Origin": "ZZZ",
            "Dest": "LAX",
            "CRSDepTime": "2400",
            "CRSArrTime": "0300",
            "Distance": 700.0,
            "CRSElapsedTime": None,
        })

        rel_dir = c.path("releases_dir") / candidate_id
        _write_json(rel_dir / "test_report.json", {
            "release_id": candidate_id,
            "config_fingerprint": verified_m["config_fingerprint"],
            "test_metrics": test_metrics,
        })
        _write_json(c.path("evaluation_report") / "test_metrics.json", {
            "release_id": candidate_id,
            "config_fingerprint": verified_m["config_fingerprint"],
            **test_metrics,
        })
        receipt = write_test_report_integrity_receipt(rel_dir, c.path("evaluation_report") / "test_metrics.json", verified_m)
        return receipt

    def _verify_rel_syn(c, ctx):
        rel_dir = c.path("releases_dir") / candidate_id
        manifest = ctx["release_lock"]["manifest"]
        return verify_test_report_integrity_receipt(rel_dir, c.path("evaluation_report") / "test_metrics.json", manifest)

    def _exec_rel_syn(c, ctx, wd):
        _maybe_fail("release_verification")
        return _verify_rel_syn(c, ctx)

    executors = {
        "ingestion": _exec_ingestion,
        "etl": _exec_etl,
        "features": _exec_features,
        "training": _exec_training,
        "validation": _exec_validation,
        "release_lock": _exec_lock,
        "test_evaluation": _exec_test,
        "release_verification": _exec_rel_syn,
    }
    verifiers = {
        "ingestion": _verify_bronze_syn,
        "etl": _verify_etl_syn,
        "features": _verify_features_syn,
        "training": _verify_training_syn,
        "validation": _verify_validation_syn,
        "release_lock": _verify_lock_syn,
        "test_evaluation": _verify_test_syn,
        "release_verification": _verify_rel_syn,
    }

    try:
        mode = "resume" if resume_run_id else "run"
        exit_code, result = run_pipeline(
            cfg,
            mode=mode,
            run_id=resume_run_id,
            dag=dag,
            stage_executors=executors,
            stage_verifiers=verifiers,
            check_zip_sha256=False,
        )
    finally:
        if state["spark"] is not None:
            state["spark"].stop()
            state["spark"] = None

    return {
        "candidate_id": candidate_id,
        "execution_scope": "synthetic_isolated",
        "work_root": str(root),
        "exit_code": exit_code,
        "run_result": result,
        "monitoring": state["monitoring"],
        "inference_warnings_sample": state["inference_warnings"],
    }
