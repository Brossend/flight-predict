"""Verify Silver and publish the ML-ready layer and its evidence."""

import argparse
import json
import logging
import platform
import signal
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from pyspark.ml.linalg import VectorUDT
from pyspark.sql import Observation, functions as F
from pyspark.sql.types import DateType, DoubleType, IntegerType, StringType

from flight_predict.eda import FLOOR_BYTES, ResourceSampler, _interrupt
from flight_predict.eda_artifacts import _write_csv
from flight_predict.eda_quality import count_if
from flight_predict.etl import _codec_inventory, _file_sha256, _partition_path
from flight_predict.features import (
    ALLOWLIST, CATEGORY_FIELDS, FILTER_FIELDS, NUMERIC, SCORE_COLUMNS, SPLITS, TARGET_FIELDS, VERSION,
    Preprocessor, eligible_condition, exclusion_reason, finite, fingerprint, fit, labeled_flights,
)
from flight_predict.ingestion import GIB, _write_json, month_range, require_space
from flight_predict.schema import SCHEMA_VERSION, SILVER_SCHEMA
from flight_predict.spark import SparkConfig, create_local_session

LOGGER = logging.getLogger(__name__)
RECEIPT = "_fp005.json"
PREPROCESSOR = "_preprocessor"
BUCKETS = tuple(f"{name}_bucket" for name in CATEGORY_FIELDS)
GOLD_COLUMNS = (*SCORE_COLUMNS, *BUCKETS, "scheduled_duration_imputed", "features", "label")
EXPECTED = {"train": (6743403, 1386699), "validation": (3403465, 748647), "test": (3561782, 701319)}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_silver(root: Path, manifest_path: Path) -> tuple[dict, str]:
    manifest = _json(manifest_path)
    partitions = manifest["partitions"]
    months = month_range("2023-01", "2024-12")
    expected_paths = {_partition_path(root, month) for month in months}
    if (manifest["schema_version"] != SCHEMA_VERSION or [p["month"] for p in partitions] != months
            or set(root.glob("year=*/month=*")) != expected_paths):
        raise ValueError("Silver schema version or inventory disagrees with the published Silver manifest")
    if set(root.rglob("*.parquet")) != {
        root / item["partition"] / file["name"] for item in partitions for file in item["files"]
    }:
        raise ValueError("Silver has a missing or unexpected Parquet file")
    for item in partitions:
        path = _partition_path(root, item["month"])
        if path.is_symlink() or path.parent.is_symlink() or _json(path / "_fp004.json") != item:
            raise ValueError(f"{item['month']}: Silver receipt differs from the published Silver manifest")
        if _codec_inventory(path) != item["files"]:
            raise ValueError(f"{item['month']}: Silver Parquet differs from the published Silver manifest")
    return manifest, fingerprint(manifest)


def audit_labels(silver, manifest: dict) -> dict:
    # Parquet reads widen nullability, including map values, while preserving logical types.
    expected_schema = {field.name: field.dataType.simpleString() for field in SILVER_SCHEMA}
    if {field.name: field.dataType.simpleString() for field in silver.schema} != expected_schema:
        raise ValueError("Silver logical schema differs from fp004-v1")
    eligible = F.col("ml_eligible")
    delay = F.col("ArrDelay")
    report = silver.agg(
        F.count("*").alias("rows"), count_if(eligible).alias("eligible"),
        count_if(F.col("ArrDel15").isNull()).alias("missing_label"),
        count_if(eligible & (F.col("ArrDel15") == 1)).alias("positive"),
        count_if(eligible & (F.col("ArrDel15") == 0)).alias("negative"),
        count_if(~eligible.eqNullSafe(eligible_condition())).alias("eligibility_mismatches"),
        count_if(eligible & (~finite(delay) | ~(delay >= 15).cast("int").eqNullSafe(F.col("ArrDel15"))))
        .alias("threshold_mismatches"),
    ).first().asDict()
    for key in ("rows", "eligible", "missing_label", "positive", "negative"):
        if report[key] != sum(item["quality"][key] for item in manifest["partitions"]):
            raise ValueError(f"Silver {key} differs from the published Silver manifest: {report}")
    if report["eligibility_mismatches"] or report["threshold_mismatches"]:
        raise ValueError(f"Silver label audit failed: {report}")
    return report


def audit_selection(labeled, expected: dict) -> dict:
    selections = labeled.withColumn("reason", exclusion_reason()).groupBy("split", "reason").agg(
        F.count("*").alias("rows"), count_if(F.col("label") == 1).alias("positive"),
    ).collect()
    if any(row.split not in expected for row in selections):
        raise ValueError("An eligible flight is outside the three date intervals")
    report = {}
    for split, (rows, positive) in expected.items():
        groups = [row for row in selections if row.split == split]
        if (sum(row.rows for row in groups), sum(row.positive for row in groups)) != (rows, positive):
            raise ValueError(f"{split}: Silver labels differ from the published exploratory split totals")
        accepted = next((row for row in groups if row.reason is None), None)
        if accepted is None:
            raise ValueError(f"{split}: no rows after feature quality checks")
        report[split] = {
            "before": {"rows": rows, "positive": positive, "negative": rows - positive},
            "after": {"rows": accepted.rows, "positive": accepted.positive,
                      "negative": accepted.rows - accepted.positive},
            "excluded": [{"reason": row.reason, "rows": row.rows, "positive": row.positive,
                          "negative": row.rows - row.positive} for row in groups if row.reason],
        }
    return report


def _numeric_metrics():
    for name in NUMERIC:
        column = F.col(name)
        yield from (F.min(column).alias(f"{name}:min"), F.max(column).alias(f"{name}:max"),
                    F.avg(column).alias(f"{name}:mean"), F.stddev_pop(column).alias(f"{name}:stddev"))


HISTOGRAMS = {"distance_miles": 250, "scheduled_duration_minutes": 30}


def _histogram_metrics():
    for name, step in HISTOGRAMS.items():
        # Fixed widths and a bounded overflow bucket, chosen before validation or test are read.
        bins = 35 if name == "distance_miles" else 49
        for index in range(bins):
            column = F.col(name)
            condition = column >= index * step
            if index < bins - 1:
                condition &= column < (index + 1) * step
            yield count_if(condition).alias(f"{name}:{index}")


def write_split(frame, model: Preprocessor, target: Path, split: str) -> tuple[dict, list, dict]:
    started = time.perf_counter()
    transformed = model.transform(frame, include_label=True)
    plan_seconds = time.perf_counter() - started
    observed = Observation()
    metrics = [*_numeric_metrics()]
    if split == "train":
        metrics.extend(_histogram_metrics())
    observed_frame = transformed.observe(observed, *metrics)
    started = time.perf_counter()
    (observed_frame.select(*GOLD_COLUMNS, F.date_format("FlightDate", "yyyy-MM").alias("flight_month"))
     .repartition("flight_month").write.mode("error").option("compression", "snappy")
     .partitionBy("flight_month").parquet(str(target)))
    elapsed = time.perf_counter() - started
    stats = observed.get
    numeric = [{"split": split, "feature": name,
                **{stat: stats[f"{name}:{stat}"] for stat in ("min", "max", "mean", "stddev")}}
               for name in NUMERIC]
    histograms = {key: value for key, value in stats.items() if key.rsplit(":", 1)[1].isdigit()}
    return {"transform_plan_seconds": round(plan_seconds, 3),
            "transform_and_write_seconds": round(elapsed, 3)}, numeric, histograms


def _vector_metrics(frame, size: int):
    # Inspect the stored VectorUDT representation using Spark SQL, without expanding sparse vectors.
    vector = F.col("_vector")
    sparse = vector["type"] == 0
    stored = vector["values"]
    return frame.withColumn("_vector", F.unwrap_udt("features")).select(
        "*", F.when(sparse, vector["size"]).otherwise(F.size(stored)).alias("_dimension"),
        sparse.alias("_sparse"), F.size(F.filter(stored, lambda number: number != 0)).alias("_nnz"),
        (vector.isNull() | ~vector["type"].isin(0, 1) | stored.isNull()
         | F.exists(stored, lambda number: ~finite(number))
         | F.when(sparse, vector["indices"].isNull() | (F.size(vector["indices"]) != F.size(stored))
                  | F.exists(vector["indices"], lambda index: (index < 0) | (index >= size)))
         .otherwise(F.lit(False))).alias("_invalid"),
    )


def audit_schema(frame, model: Preprocessor) -> dict:
    expected = {**dict.fromkeys((*SCORE_COLUMNS, *BUCKETS, "split", "flight_month"), StringType()),
                "FlightDate": DateType(), "scheduled_duration_imputed": IntegerType(),
                "features": VectorUDT(), "label": DoubleType()}
    if {field.name: field.dataType for field in frame.schema} != expected:
        raise ValueError("Gold schema differs after Parquet read-back")
    meta = frame.schema["features"].metadata["ml_attr"]
    attrs = meta["attrs"]
    present = sorted((entry for group in attrs.values() for entry in group), key=lambda entry: entry["idx"])
    names = [row["component"] for row in model.lineage]
    if (meta["num_attrs"] != len(names) or [entry["idx"] for entry in present] != list(range(len(names)))
            or [entry["name"] for entry in present] != names or set(attrs) != {"numeric", "binary"}
            or len(attrs["numeric"]) != len(NUMERIC) or len(attrs["binary"]) != len(names) - len(NUMERIC)):
        raise ValueError(f"Unexpected Spark ML feature metadata: {meta}")
    return meta


def inspect_gold(spark, path: Path, model: Preprocessor, selection: dict) -> tuple[dict, list[dict], list[dict]]:
    frame = spark.read.parquet(str(path))
    meta = audit_schema(frame, model)
    size = meta["num_attrs"]
    vector_digest = F.xxhash64(*GOLD_COLUMNS[:-2], "_vector", "label").cast("decimal(38,0)")
    summaries = _vector_metrics(frame, size).groupBy("split", "flight_month").agg(
        F.count("*").alias("rows"), count_if(F.col("label") == 1).alias("positive"),
        count_if(F.col("label") == 0).alias("negative"), count_if(F.col("label").isNull()).alias("null_labels"),
        count_if(~F.col("label").isin(0, 1)).alias("invalid_labels"),
        count_if(F.col("_invalid") | ~F.col("_dimension").eqNullSafe(F.lit(size))).alias("invalid_features"),
        count_if(F.col("flight_month") != F.date_format("FlightDate", "yyyy-MM")).alias("wrong_month"),
        F.min("_dimension").alias("min_dimension"), F.max("_dimension").alias("max_dimension"),
        F.min("FlightDate").cast("string").alias("first_date"), F.max("FlightDate").cast("string").alias("last_date"),
        F.sum("scheduled_duration_imputed").alias("imputed"), count_if(F.col("_sparse")).alias("sparse"),
        F.sum("_nnz").alias("nnz"), F.sum(vector_digest).cast("string").alias("row_hash_sum"),
    ).orderBy("split", "flight_month").collect()
    partitions = [row.asDict() for row in summaries]
    paths = {f"split={row['split']}/flight_month={row['flight_month']}" for row in partitions}
    if paths != {str(folder.relative_to(path)) for folder in path.glob("split=*/flight_month=*")}:
        raise ValueError("Unexpected Gold partition inventory")
    manifest = []
    for row in partitions:
        partition = f"split={row['split']}/flight_month={row['flight_month']}"
        files = _codec_inventory(path / partition)
        if sum(file["rows"] for file in files) != row["rows"]:
            raise ValueError(f"{partition}: Parquet footer and Spark row counts differ")
        manifest.append({"partition": partition, "rows": row["rows"], "files": files})

    stats = []
    if {row["split"] for row in partitions} != set(SPLITS):
        raise ValueError("Unexpected split names in Gold")
    for split, (start, end) in SPLITS.items():
        rows = [row for row in partitions if row["split"] == split]
        quantities = ("rows", "positive", "negative", "null_labels", "invalid_labels", "invalid_features",
                      "wrong_month", "imputed", "sparse", "nnz")
        merged = {key: sum(row[key] for row in rows) for key in quantities}
        first, last = min(row["first_date"] for row in rows), max(row["last_date"] for row in rows)
        if (any(merged[key] for key in ("null_labels", "invalid_labels", "invalid_features", "wrong_month"))
                or not start <= first <= last <= end
                or any(merged[key] != value for key, value in selection[split]["after"].items())):
            raise ValueError(f"{split}: Gold quality failed: {merged}")
        stats.append({"split": split, **merged, "first_date": first, "last_date": last,
                      "positive_share": merged["positive"] / merged["rows"],
                      "sparse_share": merged["sparse"] / merged["rows"],
                      "mean_nnz": merged["nnz"] / merged["rows"], "dimension": size})
    return {"spark_schema": frame.schema.jsonValue(), "spark_ml_metadata": meta}, stats, manifest


def verify_preprocessor(model: Preprocessor, loaded: Preprocessor, training) -> dict:
    # One feature-only record with an unknown carrier and missing route endpoint.
    example = (training.select(*ALLOWLIST).limit(1).withColumn("Reporting_Airline", F.lit("UNSEEN_CARRIER"))
               .withColumn("Dest", F.lit(None).cast("string")))
    first = model.transform(example).select("features", "carrier_bucket", "route_bucket").first()
    second = loaded.transform(example).select("features", "carrier_bucket", "route_bucket").first()
    changed = example.withColumns({name: F.lit(999) for name in (*TARGET_FIELDS, *FILTER_FIELDS,
                                                                 "DepTime", "label", "Tail_Number")})
    counterfactual = loaded.transform(changed).select("features").first()[0]
    if (first != second or first.features != counterfactual or second.carrier_bucket != "OTHER"
            or second.route_bucket != "MISSING" or fingerprint(model.parameters) != fingerprint(loaded.parameters)):
        raise ValueError("Preprocessor reload, inference or counterfactual leakage check failed")
    return {"single_row_without_label": True, "equal_after_reload": True, "counterfactual_vector_equal": True,
            "unknown_carrier_bucket": second.carrier_bucket, "missing_route_bucket": second.route_bucket,
            "vector_dimension": second.features.size}


def build_gold(spark, labeled, selection: dict, destination: Path, silver_fingerprint: str,
               check_resources=lambda: None) -> dict:
    """Stage the complete release under a sibling directory and publish it with one rename."""
    lock = destination.with_name(f".{destination.name}-gold-lock")
    lock.mkdir()
    try:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Gold exists. Verify it with --verify-only or build to a new --output")
        with tempfile.TemporaryDirectory(prefix=".gold-stage-", dir=destination.parent) as temp:
            staged = Path(temp) / "gold"
            staged.mkdir()
            accepted = labeled.where(exclusion_reason().isNull())
            train = accepted.where(F.col("split") == "train")
            started = time.perf_counter()
            model, categories = fit(train)
            timings = {"fit_seconds": round(time.perf_counter() - started, 3)}
            LOGGER.info("Fit complete: %.3fs, median=%s, dimension=%d", timings["fit_seconds"],
                        model.parameters["duration_median_minutes"], len(model.lineage))
            started = time.perf_counter()
            model.save(staged / PREPROCESSOR)
            loaded = Preprocessor.load(staged / PREPROCESSOR)
            inference = verify_preprocessor(model, loaded, train)
            timings["save_reload_inference_seconds"] = round(time.perf_counter() - started, 3)
            numeric, histogram = [], {}
            for split in SPLITS:
                check_resources()
                timing, stats, bins = write_split(accepted.where(F.col("split") == split), loaded,
                                                 staged / f"split={split}", split)
                timings[split] = timing
                numeric.extend(stats)
                histogram.update(bins)
                LOGGER.info("%s transform and write: %.3fs", split, timing["transform_and_write_seconds"])

            started = time.perf_counter()
            schema, splits, partitions = inspect_gold(spark, staged, loaded, selection)
            timings["gold_check_seconds"] = round(time.perf_counter() - started, 3)
            check_resources()
            pipeline_files = {file.relative_to(staged / PREPROCESSOR).as_posix(): _file_sha256(file)
                              for file in sorted((staged / PREPROCESSOR).rglob("*"))
                              if file.is_file() and not file.name.endswith(".crc")}
            receipt = {"version": VERSION, "silver_manifest_sha256_canonical": silver_fingerprint,
                       "preprocessor_fingerprint": model.parameters["fingerprint"], "pipeline_files": pipeline_files,
                       "partitions": partitions, "splits": splits, "selection": selection}
            _write_json(staged / RECEIPT, receipt)
            staged.rename(destination)
            return {"receipt": receipt, "parameters": model.parameters, "lineage": model.lineage, "schema": schema,
                    "numeric": numeric, "categories": categories, "histogram": histogram, "timings": timings,
                    "inference": inference}
    finally:
        lock.rmdir()


def verify_existing(destination: Path, silver_fingerprint: str) -> dict:
    receipt = _json(destination / RECEIPT)
    if (destination.is_symlink() or receipt["version"] != VERSION
            or receipt["silver_manifest_sha256_canonical"] != silver_fingerprint):
        raise ValueError("Existing Gold belongs to another version or Silver input")
    root = destination / PREPROCESSOR
    parameters = _json(root / "parameters.json")
    digest = parameters.pop("fingerprint")
    if digest != receipt["preprocessor_fingerprint"] or digest != fingerprint(parameters):
        raise ValueError("Stored preprocessor parameter fingerprint differs")
    files = {file.relative_to(root).as_posix(): _file_sha256(file) for file in sorted(root.rglob("*"))
             if file.is_file() and not file.name.endswith(".crc")}
    if files != receipt["pipeline_files"]:
        raise ValueError("Stored preprocessor files differ")
    if set(destination.rglob("*.parquet")) - set(root.rglob("*.parquet")) != {
        destination / partition["partition"] / file["name"]
        for partition in receipt["partitions"] for file in partition["files"]
    }:
        raise ValueError("Stored Gold inventory differs")
    for partition in receipt["partitions"]:
        if _codec_inventory(destination / partition["partition"]) != partition["files"]:
            raise ValueError(f"Stored Gold differs: {partition['partition']}")
    return receipt


def _report(path: Path, result: dict, source: dict, resources: dict, configuration: dict) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    manifest = result["receipt"]
    partitions = manifest["partitions"]
    size = sum(file["bytes"] for partition in partitions for file in partition["files"])
    vectors = result["lineage"]
    splits = manifest["splits"]
    rows = sum(split["rows"] for split in splits)
    nnz = sum(split["nnz"] for split in splits)
    summary = {"status": "PASS", "version": VERSION, "rows": rows, "parquet_bytes": size,
               "files": sum(len(partition["files"]) for partition in partitions), "partitions": len(partitions),
               "dimension": len(vectors), "numeric_components": len(NUMERIC),
               "categorical_components": len(vectors) - len(NUMERIC), "splits": splits,
               "sparse_share": sum(split["sparse"] for split in splits) / rows, "mean_nnz": nnz / rows,
               "estimated_sparse_index_value_bytes": nnz * 12, "estimated_dense_value_bytes": rows * len(vectors) * 8,
               "configuration": configuration, "preprocessor_fingerprint": manifest["preprocessor_fingerprint"]}
    leakage = {"input_allowlist": ALLOWLIST, "target_and_threshold_audit": TARGET_FIELDS,
               "filter_fields": FILTER_FIELDS, "label_column": "label", "metadata": list(GOLD_COLUMNS[:-2]),
               "excluded_silver_fields": [field.name for field in SILVER_SCHEMA if field.name not in ALLOWLIST],
               "feature_sources_subset_of_allowlist": all(set(row["source_fields"].split(",")) <= set(ALLOWLIST)
                                                          for row in vectors), "fit_period": SPLITS["train"],
               "inference_checks": result["inference"]}
    if not leakage["feature_sources_subset_of_allowlist"]:
        raise ValueError("Feature lineage has a non-allowlisted source")
    for name, content in (
        ("summary", summary), ("feature_schema", {"version": VERSION, **result["schema"],
                                                 "component_order": result["parameters"]["component_order"]}),
        ("feature_manifest", manifest), ("preprocessing_parameters", result["parameters"]),
        ("leakage_audit", leakage), ("quality_report", {"silver": source, "splits": splits,
                                                      "selection": manifest["selection"],
                                                      "inference": result["inference"]}),
        ("resource_metrics", {**resources, **result["timings"], "gold_parquet_bytes": size}),
    ):
        _write_json(path / f"{name}.json", content)
    _write_csv(path / "feature_lineage.csv", vectors)
    _write_csv(path / "feature_statistics.csv", result["numeric"])
    _write_csv(path / "category_statistics.csv", result["categories"])
    _write_csv(path / "split_statistics.csv", splits)
    _write_csv(path / "train_histograms.csv", [
        {"feature": name, "lower_edge": int(index) * HISTOGRAMS[name], "rows": rows}
        for key, rows in result["histogram"].items() for name, index in [key.split(":")]
    ])
    return summary


def run(silver: Path, manifest_path: Path, destination: Path, report: Path, physical_volume: Path | None,
        *, verify_only: bool = False) -> dict:
    started = time.perf_counter()
    if "microsoft" in platform.release().lower() and physical_volume is None:
        raise ValueError("Specify the physical Windows volume with --physical-volume")
    if destination.is_symlink():
        raise ValueError("Gold output cannot be a symbolic link")
    destination, silver = destination.resolve(), silver.resolve()
    if destination == silver or silver in destination.parents or destination in silver.parents:
        raise ValueError("Silver and Gold must use separate directory trees")
    report = report.resolve()
    if any(report == root or root in report.parents or report in root.parents for root in (silver, destination)):
        raise ValueError("Reports must be outside the Silver and Gold directory trees")
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(tempfile.gettempdir())
    initial = min(require_space(path, 0 if destination.exists() else 4 * GIB, FLOOR_BYTES, physical_volume)
                  for path in (scratch_root, destination.parent, report.parent))
    mem_available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))) * 1024
    LOGGER.info("Preflight: free=%d B, available memory=%d B", initial, mem_available)
    manifest, digest = verify_silver(silver, manifest_path)
    source_seconds = round(time.perf_counter() - started, 3)
    LOGGER.info("Silver verified: %d months in %.3fs", len(manifest["partitions"]), source_seconds)
    if verify_only or destination.exists():
        receipt = verify_existing(destination, digest)
        rows = sum(row["rows"] for row in receipt["splits"])
        LOGGER.info("PASS: existing Gold verified, %d rows, %d partitions, no data written, %.3fs",
                    rows, len(receipt["partitions"]), time.perf_counter() - started)
        return {"verified_existing": True, "rows": rows}
    if mem_available < 3 * GIB:
        raise ValueError("At least 3 GiB of available memory is required for the local Spark profile")
    config = SparkConfig.from_env()
    with tempfile.TemporaryDirectory(prefix="flight-predict-gold-", dir=scratch_root) as temp:
        scratch = Path(temp)
        spark = create_local_session(replace(config, temp_dir=scratch / "spark"))
        try:
            configuration = {"master": spark.sparkContext.master, "driver_memory": config.driver_memory,
                             "shuffle_partitions": config.shuffle_partitions, "spark_version": spark.version,
                             "python_version": platform.python_version(), "codec": "snappy",
                             "partition_columns": ["split", "flight_month"]}
            with ResourceSampler(spark, scratch, physical_volume, initial) as sampler:
                audit_start = time.perf_counter()
                frame = spark.read.parquet(str(silver))
                labels = audit_labels(frame, manifest)
                labeled = labeled_flights(frame)
                selection = audit_selection(labeled, EXPECTED)
                audit_seconds = round(time.perf_counter() - audit_start, 3)
                LOGGER.info("Labels and pre-feature counts verified in %.3fs", audit_seconds)
                result = build_gold(spark, labeled, selection, destination, digest, sampler.check)
                sampler.check()
        finally:
            spark.stop()
    result["timings"]["silver_file_check_seconds"] = source_seconds
    result["timings"]["silver_label_and_selection_check_seconds"] = audit_seconds
    result["timings"]["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    resources = {**sampler.metrics, "initial_mem_available_bytes": mem_available,
                 "final_free_bytes": require_space(destination, 0, FLOOR_BYTES, physical_volume),
                 "method": "Linux /proc RSS and logical file sizes under the Spark scratch root, sampled every second. "
                           "Staged Gold data are counted separately as output; free bytes include staging."}
    summary = _report(report, result, labels, resources, configuration)
    LOGGER.info("PASS: %d Gold rows, %d files, %d B, %.3fs", summary["rows"], summary["files"],
                summary["parquet_bytes"], result["timings"]["elapsed_seconds"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver", type=Path, default=Path("data/processed/flights"))
    parser.add_argument("--silver-manifest", type=Path, default=Path("docs/data-processing/processed_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/ml_ready"))
    parser.add_argument("--report", type=Path, default=Path("docs/feature-engineering"))
    parser.add_argument("--physical-volume", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    signal.signal(signal.SIGTERM, _interrupt)
    run(args.silver, args.silver_manifest, args.output, args.report, args.physical_volume,
        verify_only=args.verify_only)


if __name__ == "__main__":
    main()
