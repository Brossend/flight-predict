"""Reproduce the FP-004 storage, scan, partitioning and cache experiments."""

import argparse
import json
import math
import re
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession, functions as F

from flight_predict.eda_artifacts import _write_csv
from flight_predict.eda_quality import count_if
from flight_predict.etl import FLOOR_BYTES, GIB, _codec_inventory, _partition_path, require_space
from flight_predict.ingestion import _write_json
from flight_predict.schema import SOURCE_FIELDS
from flight_predict.spark import SparkConfig, create_local_session

SAMPLE = "2023-01"
PARTITION_MONTHS = (SAMPLE, "2023-02", "2024-01")
COLUMNS = ("FlightDate", "Reporting_Airline", "Origin", "Dest", "Flight_Number_Reporting_Airline",
           "ArrDelay", "ArrDel15", "year", "month")
TRIALS = 3
DAG_GROUP = "fp004-dag-demo"
LOGICAL_PLAN = """flowchart LR
  RAW["BTS ZIP · SHA-256"] --> CSV["Месячный временный CSV"]
  CSV --> SQL["Spark SQL · явная схема и типизация"]
  SQL --> STAGE["Временный Parquet · Snappy"]
  STAGE --> CHECK["Проверка строк, схемы и кодека"]
  CHECK --> SILVER["Silver · year/month"]
"""


def volume_query(frame: DataFrame) -> DataFrame:
    return frame.agg(F.count("*").alias("rows"),
                     F.sum(F.length("Flight_Number_Reporting_Airline")).alias("flight_number_characters"))


def carrier_query(frame: DataFrame) -> DataFrame:
    return frame.where(F.col("Origin") == "ATL").groupBy("Reporting_Airline").agg(
        F.count("*").alias("flights"), F.count("ArrDel15").alias("known"),
        F.sum("ArrDel15").alias("delayed"),
    )


def delay_query(frame: DataFrame) -> DataFrame:
    return frame.agg(F.count("ArrDel15").alias("known"), F.sum("ArrDel15").alias("delayed"),
                     F.avg("ArrDel15").alias("delay_rate"))


def narrow_query(frame: DataFrame) -> DataFrame:
    return frame.agg(F.sum(F.length("Origin") + F.length("Dest")).alias("airport_code_characters"))


def _action(query: DataFrame) -> list[dict]:
    records = query.collect()
    if len(records) > 1000:
        raise ValueError("Benchmark attempted to collect non-aggregate results")
    return sorted((record.asDict() for record in records), key=lambda row: json.dumps(row, sort_keys=True, default=str))


def _explain(spark: SparkSession, query: DataFrame, mode: str) -> str:
    raw = spark.sparkContext._jvm.PythonSQLUtils.explainString(query._jdf.queryExecution(), mode)
    return re.sub(r"file:(?://)?/[^\s,\]\)>]+", "file:<local-storage>", raw)


def _save_plan(spark: SparkSession, query: DataFrame, path: Path, mode: str = "formatted") -> None:
    plan = "\n".join(line.rstrip() for line in _explain(spark, query, mode).splitlines()).rstrip()
    path.write_text(plan + "\n", encoding="utf-8", newline="\n")


def scan_metrics(query: DataFrame) -> dict:
    nodes = [query._jdf.queryExecution().executedPlan()]
    scans = []
    while nodes:
        node = nodes.pop()
        name = node.nodeName()
        if name == "AdaptiveSparkPlan":
            nodes.append(node.executedPlan())
            continue
        if name.endswith("QueryStage"):
            nodes.append(node.plan())
            continue
        if "Scan" in name:
            metrics = {}
            entries = node.metrics().iterator()
            while entries.hasNext():
                entry = entries.next()
                metrics[entry._1()] = entry._2().value()
            scans.append({"operator": name, "metrics": metrics})
        children = node.children().iterator()
        while children.hasNext():
            nodes.append(children.next())
    return {
        "selected_files": _metric_sum(scans, "numFiles"),
        "selected_partitions": _metric_sum(scans, "numPartitions"),
        "selected_file_bytes": _metric_sum(scans, "filesSize"),
        "scans": scans,
    }


def _metric_sum(scans: list[dict], name: str) -> int | None:
    values = [scan["metrics"][name] for scan in scans if name in scan["metrics"]]
    return sum(values) if values else None


def _timed(make_query) -> tuple[DataFrame, list[dict], float]:
    started = time.perf_counter()
    query = make_query()
    result = _action(query)
    return query, result, round(time.perf_counter() - started, 6)


def _measure(spark, experiment: str, workload: str, variants: dict, plans: Path, observations: list[dict]) -> dict:
    expected = None
    for make_query in variants.values():
        _, result, _ = _timed(make_query)
        if expected is not None and result != expected:
            raise ValueError(f"{experiment}/{workload}: warm-up results disagree")
        expected = result
    scans = {}
    for iteration in range(1, TRIALS + 1):
        order = list(variants)
        if iteration % 2 == 0:
            order.reverse()
        for position, variant in enumerate(order, 1):
            query, result, seconds = _timed(variants[variant])
            if result != expected:
                raise ValueError(f"{experiment}/{workload}/{variant}: aggregate differs")
            metrics = scan_metrics(query)
            observations.append({
                "experiment": experiment, "workload": workload, "variant": variant,
                "iteration": iteration, "order": position, "seconds": seconds,
                "selected_files": metrics["selected_files"],
                "selected_partitions": metrics["selected_partitions"],
                "selected_file_bytes": metrics["selected_file_bytes"],
            })
            if iteration == 1:
                _save_plan(spark, query, plans / f"{experiment}-{workload}-{variant}.txt")
                scans[variant] = metrics
    return {"result": expected, "scan_metrics": scans}


def _load_sample(spark: SparkSession, silver: Path, month: str) -> DataFrame:
    year, number = map(int, month.split("-"))
    return spark.read.option("basePath", str(silver)).parquet(str(_partition_path(silver, month))).select(
        *(F.col(column).cast("int").alias(column) if column in {"year", "month"} else F.col(column)
          for column in COLUMNS)
    ).where((F.col("year") == year) & (F.col("month") == number))


def _write_sample(spark: SparkSession, silver: Path, scratch: Path):
    flat = scratch / "flat"
    partitioned = scratch / "partitioned"
    sample = _load_sample(spark, silver, SAMPLE)
    sample.coalesce(2).write.mode("error").option("header", True).csv(str(scratch / "sample-csv"))
    sample.coalesce(2).write.mode("error").option("compression", "snappy").parquet(str(scratch / "sample-parquet"))
    for month in PARTITION_MONTHS:
        projection = _load_sample(spark, silver, month).coalesce(2)
        projection.write.mode("append").option("compression", "snappy").parquet(str(flat))
        projection.drop("year", "month").write.mode("error").option("compression", "snappy").parquet(
            str(_partition_path(partitioned, month)),
        )
    return sample.schema, flat, partitioned


def _storage_comparison(spark, silver: Path, scratch: Path, etl_report: Path) -> list[dict]:
    summary = json.loads((etl_report / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((etl_report / "processed_manifest.json").read_text(encoding="utf-8"))
    january = next(item for item in manifest["partitions"] if item["month"] == SAMPLE)
    rows = []
    for variant, key, file_count in (
        ("zip", "zip_bytes", summary["partitions"]), ("raw_csv", "csv_bytes", summary["partitions"]),
        ("parquet_snappy", "parquet_bytes", summary["file_count"]),
    ):
        rows.append({"sample": "full", "variant": variant, "bytes": summary[key], "files": file_count,
                     "rows": summary["rows"], "logical_columns": summary["named_source_fields"]
                     + (summary["technical_fields"] if variant == "parquet_snappy" else 0)})
    for variant, key in (("zip", "source_zip_bytes"), ("raw_csv", "source_csv_bytes")):
        rows.append({"sample": SAMPLE, "variant": variant, "bytes": january[key], "files": 1,
                     "rows": january["quality"]["rows"], "logical_columns": summary["named_source_fields"]})
    same = spark.read.parquet(str(_partition_path(silver, SAMPLE))).coalesce(2)
    for codec, metadata in (("uncompressed", "UNCOMPRESSED"), ("snappy", "SNAPPY")):
        path = scratch / f"codec-{codec}"
        same.write.mode("error").option("compression", codec).parquet(str(path))
        files = _codec_inventory(path, metadata)
        if sum(item["rows"] for item in files) != january["quality"]["rows"]:
            raise ValueError("Codec comparison has a different row count from January Silver")
        rows.append({"sample": SAMPLE, "variant": f"parquet_{codec}", "bytes": sum(item["bytes"] for item in files),
                     "files": len(files), "rows": january["quality"]["rows"], "logical_columns": len(same.columns)})
    return rows


def _validate_full_layout(spark: SparkSession, silver: Path, report: Path) -> dict:
    manifest = json.loads((report / "processed_manifest.json").read_text(encoding="utf-8"))
    expected = {(item["year"], item["month_number"]): item["quality"] for item in manifest["partitions"]}
    frame = spark.read.parquet(str(silver))
    for column in ("year", "month"):
        if frame.schema[column].dataType.simpleString() != "int":
            raise ValueError(f"Silver partition column {column} is not INT32")
    target = F.col("ArrDel15")
    counters = frame.groupBy("year", "month").agg(
        F.count("*").alias("rows"), count_if(target == 1).alias("positive"),
        count_if(target == 0).alias("negative"), count_if(target.isNull()).alias("missing_label"),
        count_if(F.col("Cancelled") == 1).alias("cancelled"),
        count_if(F.col("Diverted") == 1).alias("diverted"),
        count_if(F.col("ml_eligible")).alias("eligible"),
    ).limit(25).collect()
    actual = {(row["year"], row["month"]): row.asDict() for row in counters}
    if set(expected) != set(actual) or any(
        counts[field] != expected[key][field] for key, counts in actual.items()
        for field in counts if field not in {"year", "month"}
    ):
        raise ValueError("Full Silver scan disagrees with partition receipts")
    return {"rows": sum(row["rows"] for row in counters), "months": len(actual)}


def _partition_experiment(spark, silver, flat, partitioned, plans, observations) -> dict:
    result = {}
    for name, condition in (
        ("month", (F.col("year") == 2023) & (F.col("month") == 1)),
        ("year", F.col("year") == 2023), ("all", F.lit(True)),
    ):
        variants = {
            "flat": lambda: volume_query(spark.read.parquet(str(flat)).where(condition)),
            "partitioned": lambda: volume_query(spark.read.parquet(str(partitioned)).where(condition)),
        }
        result[name] = _measure(spark, "partition", name, variants, plans, observations)
    full = lambda: volume_query(spark.read.parquet(str(silver)).where(
        (F.col("year") == 2023) & (F.col("month") == 1),
    ))
    query, aggregate, elapsed = _timed(full)
    _save_plan(spark, query, plans / "silver-one-month.txt")
    result["full_silver_month"] = {"result": aggregate, "seconds": elapsed, **scan_metrics(query)}
    return result


def _cache_experiment(spark, scratch: Path, plans: Path, observations: list[dict]) -> dict:
    projection = spark.read.parquet(str(scratch / "sample-parquet")).select("Origin", "Reporting_Airline", "ArrDel15")
    baseline = lambda: carrier_query(projection)
    baseline_plan, expected, _ = _timed(baseline)
    _save_plan(spark, baseline_plan, plans / "cache-uncached.txt")
    def storage_ids():
        return {rdd.id() for rdd in spark.sparkContext._jsc.sc().getRDDStorageInfo()}

    before = storage_ids()
    uncached_rows = []
    for iteration in range(1, TRIALS + 1):
        query, value, seconds = _timed(baseline)
        if value != expected:
            raise ValueError("Uncached aggregate differs")
        uncached_rows.append(seconds)
        metrics = scan_metrics(query)
        observations.append({"experiment": "cache", "workload": "carriers_atl", "variant": "uncached",
                             "iteration": iteration, "order": 1, "seconds": seconds,
                             **{key: metrics[key] for key in ("selected_files", "selected_partitions", "selected_file_bytes")}})
    cached = projection.persist(StorageLevel.MEMORY_AND_DISK)
    try:
        materialized, complete, initial_seconds = _timed(lambda: cached.agg(
            F.count("*").alias("rows"), F.sum(F.length("Origin")).alias("origin_characters"),
            F.sum(F.length("Reporting_Airline")).alias("airline_characters"), F.sum("ArrDel15").alias("delayed"),
        ))
        _save_plan(spark, materialized, plans / "cache-materialization.txt")
        storage = [
            {"memory_bytes": rdd.memSize(), "disk_bytes": rdd.diskSize(), "cached_partitions": rdd.numCachedPartitions(),
             "partitions": rdd.numPartitions()}
            for rdd in spark.sparkContext._jsc.sc().getRDDStorageInfo() if rdd.id() not in before
        ]
        _, warm, _ = _timed(lambda: carrier_query(cached))
        if warm != expected:
            raise ValueError("Cached aggregate differs")
        cached_rows = []
        for iteration in range(1, TRIALS + 1):
            query, value, seconds = _timed(lambda: carrier_query(cached))
            if value != expected:
                raise ValueError("Cached aggregate differs")
            cached_rows.append(seconds)
            if iteration == 1:
                _save_plan(spark, query, plans / "cache-materialized-query.txt")
                plan = _explain(spark, query, "formatted")
                if "InMemoryTableScan" not in plan and "Scan In-memory table" not in plan:
                    raise ValueError("Spark did not use the explicitly materialized cache")
            observations.append({"experiment": "cache", "workload": "carriers_atl", "variant": "cached",
                                 "iteration": iteration, "order": 1, "seconds": seconds, "selected_files": None,
                                 "selected_partitions": None, "selected_file_bytes": None})
    finally:
        cached.unpersist(blocking=True)
    difference = statistics.median(uncached_rows) - statistics.median(cached_rows)
    return {
        "storage_level": "MEMORY_AND_DISK", "storage": storage, "materialized_rows": complete[0]["rows"],
        "materialization_seconds": initial_seconds, "uncached_median_seconds": statistics.median(uncached_rows),
        "cached_median_seconds": statistics.median(cached_rows),
        "break_even_repetitions": max(1, math.ceil(initial_seconds / difference)) if difference > 0 else None,
        "speedup": statistics.median(uncached_rows) / statistics.median(cached_rows), "result": expected,
    }


def _write_dag(event_dir: Path, destination: Path) -> None:
    jobs = []
    completed = {}
    for path in sorted(event_dir.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.name.startswith("appstatus"):
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["Event"] == "SparkListenerJobStart" and (
                    (event.get("Properties") or {}).get("spark.jobGroup.id") == DAG_GROUP
                ):
                    jobs.append(event)
                if event["Event"] == "SparkListenerStageCompleted":
                    info = event["Stage Info"]
                    completed[info["Stage ID"]] = info
    if not jobs:
        raise ValueError("No matching executed jobs in Spark event logs")
    nodes = {}
    rdds = {}
    for job in jobs:
        for initial in job["Stage Infos"]:
            stage_id = initial["Stage ID"]
            info = completed.get(stage_id, initial)
            nodes[stage_id] = {"id": stage_id, "parents": info["Parent IDs"], "tasks": info["Number of Tasks"]}
            for rdd in info["RDD Info"]:
                rdds[rdd["RDD ID"]] = {"id": rdd["RDD ID"], "parents": rdd["Parent IDs"],
                                       "partitions": rdd["Number of Partitions"], "stage": stage_id}
    payload = {
        "source": "Spark event log: SparkListenerJobStart and SparkListenerStageCompleted",
        "job_group": DAG_GROUP, "jobs": [job["Job ID"] for job in jobs],
        "stages": list(nodes.values()), "rdds": list(rdds.values()),
    }
    _write_json(destination / "executed-dag.json", payload)
    lines = ["flowchart LR"]
    for stage in nodes.values():
        lines.append(f'  S{stage["id"]}["Stage {stage["id"]} · {stage["tasks"]} tasks"]')
        for parent in stage["parents"]:
            if parent in nodes:
                lines.append(f'  S{parent} --> S{stage["id"]}')
    for rdd in rdds.values():
        lines.append(f'  R{rdd["id"]}["RDD {rdd["id"]} · Stage {rdd["stage"]}"]')
        for parent in rdd["parents"]:
            if parent in rdds:
                lines.append(f'  R{parent} --> R{rdd["id"]}')
    (destination / "executed-dag.mmd").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (destination / "etl-logical.mmd").write_text(LOGICAL_PLAN, encoding="utf-8")
    (destination / "executed-dag.md").write_text(
        "# Фактический DAG запроса Spark\n\n"
        "Зависимости стадий и RDD извлечены из Spark event log после действия над Silver.\n\n"
        "```mermaid\n" + "\n".join(lines) + "\n```\n",
        encoding="utf-8",
    )


def _aggregate_runs(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        key = (row["experiment"], row["workload"], row["variant"])
        groups.setdefault(key, []).append(row["seconds"])
    return [
        {"experiment": key[0], "workload": key[1], "variant": key[2], "trials_seconds": times,
         "min_seconds": min(times), "median_seconds": statistics.median(times), "max_seconds": max(times)}
        for key, times in groups.items()
    ]


def run_benchmarks(silver: Path, report: Path, physical_volume: Path, scratch_root: Path | None = None) -> dict:
    started = time.perf_counter()
    silver, report = silver.resolve(), report.resolve()
    scratch_root = (scratch_root or Path(tempfile.gettempdir())).resolve()
    require_space(scratch_root, 2 * GIB, FLOOR_BYTES, physical_volume)
    plans, dag = report / "plans", report / "dag"
    plans.mkdir(parents=True, exist_ok=True)
    dag.mkdir(parents=True, exist_ok=True)
    observations = []
    with tempfile.TemporaryDirectory(prefix="flight-predict-benchmark-", dir=scratch_root) as work_dir:
        scratch = Path(work_dir)
        event_dir = scratch / "events"
        spark = create_local_session(replace(SparkConfig.from_env(), temp_dir=scratch / "spark", event_log_dir=event_dir))
        try:
            spark.conf.set("spark.sql.debug.maxToStringFields", "200")
            silver_validation = _validate_full_layout(spark, silver, report)
            print(f"Full Silver recount: {silver_validation['rows']} rows", flush=True)
            storage = _storage_comparison(spark, silver, scratch, report)
            print("Storage comparison complete", flush=True)
            require_space(scratch, GIB, FLOOR_BYTES, physical_volume)
            schema, flat, partitioned = _write_sample(spark, silver, scratch)
            require_space(scratch, GIB, FLOOR_BYTES, physical_volume)
            config = {"version": spark.version, "master": spark.sparkContext.master,
                      "driver_memory": spark.sparkContext.getConf().get("spark.driver.memory"),
                      "shuffle_partitions": int(spark.conf.get("spark.sql.shuffle.partitions")),
                      "adaptive": spark.conf.get("spark.sql.adaptive.enabled")}
            formats = {}
            for name, workload in (
                ("volume", volume_query), ("carriers_atl", carrier_query),
                ("delay_rate", delay_query), ("airport_codes", narrow_query),
            ):
                formats[name] = _measure(spark, "format", name, {
                    "csv": lambda: workload(spark.read.schema(schema).option("header", True).csv(str(scratch / "sample-csv"))),
                    "parquet": lambda: workload(spark.read.schema(schema).parquet(str(scratch / "sample-parquet"))),
                }, plans, observations)
                print(f"CSV/Parquet: {name} complete", flush=True)
            partitions = _partition_experiment(spark, silver, flat, partitioned, plans, observations)
            print("Partition comparison complete", flush=True)
            cache = _cache_experiment(spark, scratch, plans, observations)
            print("Cache comparison complete", flush=True)
            full = spark.read.parquet(str(silver))
            jan = full.where((F.col("year") == 2023) & (F.col("month") == 1))
            # Use a wide sum so signed 64-bit hashes cannot overflow the accumulator.
            wide_query = jan.agg(F.sum(F.xxhash64(*[F.col(field.name) for field in SOURCE_FIELDS]).cast("decimal(38,0)"))
                                 .alias("wide_checksum"))
            for name, query in (("wide-projection", wide_query), ("narrow-projection", narrow_query(jan)),
                                ("nonpartition-filter", carrier_query(jan)),
                                ("partition-filter", volume_query(jan))):
                _action(query)
                _save_plan(spark, query, plans / f"optimizer-{name}.txt")
            spark.sparkContext.setJobGroup(DAG_GROUP, "FP-004 representative grouped query")
            try:
                representative = carrier_query(jan)
                result = _action(representative)
            finally:
                spark.sparkContext.setLocalProperty("spark.jobGroup.id", None)
            _save_plan(spark, representative, plans / "dag-query-extended.txt", "extended")
            _save_plan(spark, representative, plans / "dag-query-formatted.txt")
            if "Exchange" not in _explain(spark, representative, "formatted"):
                raise ValueError("The chosen DAG query does not contain a shuffle exchange")
        finally:
            spark.stop()
        _write_dag(event_dir, dag)
    aggregates = _aggregate_runs(observations)
    for experiment, left, right in (("format", "csv", "parquet"), ("partition", "flat", "partitioned")):
        details = formats if experiment == "format" else partitions
        for key, item in details.items():
            if key == "full_silver_month":
                continue
            matching = {record["variant"]: record["median_seconds"] for record in aggregates
                        if record["experiment"] == experiment and record["workload"] == key}
            item["speedup"] = matching[left] / matching[right]
    combined = {
        "spark": config, "format_month": SAMPLE, "format_columns": list(COLUMNS),
        "format_rows": formats["volume"]["result"][0]["rows"], "partition_months": list(PARTITION_MONTHS),
        "partition_file_sizes_bytes": {
            variant: {"available_files": partitions["all"]["scan_metrics"][variant]["selected_files"],
                      "bytes": partitions["all"]["scan_metrics"][variant]["selected_file_bytes"]}
            for variant in ("flat", "partitioned")
        },
        "cache": cache, "format": formats, "partition": partitions, "full_silver_validation": silver_validation,
        "aggregates": aggregates, "dag_result": result, "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    _write_csv(report / "storage_comparison.csv", storage)
    _write_csv(report / "benchmark_results.csv", observations)
    _write_json(report / "benchmark_summary.json", combined)
    print("PASS: storage, benchmark tables, plans and actual Spark DAG published", flush=True)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver", type=Path, default=Path("data/processed/flights"))
    parser.add_argument("--report", type=Path, default=Path("docs/fp-004"))
    parser.add_argument("--physical-volume", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path)
    args = parser.parse_args()
    run_benchmarks(args.silver, args.report, args.physical_volume, args.scratch_root)


if __name__ == "__main__":
    main()
