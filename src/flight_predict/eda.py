"""Reproduce the FlightPredict BTS exploratory analysis and its exported evidence."""

import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
import signal
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from pyspark.sql import Observation, SparkSession
from pyspark.errors import PySparkException

from flight_predict.eda_artifacts import feature_inventory, write_results
from flight_predict.eda_quality import (
    HISTOGRAM_END, HISTOGRAM_START, HISTOGRAM_WIDTH, QUANTILES, divide, field_type,
    profile_projection, quality_aggregates, raw_schema, structural_rule,
)
from flight_predict.eda_statistics import MIN_RANKING_FLIGHTS, calculate_tables, duplicate_statistics, population_statistics
from flight_predict.ingestion import GIB, month_range, require_space
from flight_predict.spark import SparkConfig, create_local_session

LOGGER = logging.getLogger(__name__)
FLOOR_BYTES = 15 * GIB
WORKING_ALLOWANCE = 8 * GIB


def _rss_bytes(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


class ResourceSampler:
    """Track local process memory, scratch area and both storage limits."""

    def __init__(self, spark: SparkSession, scratch: Path, physical_volume: Path | None, initial_free: int,
                 additional_scratch: tuple[Path, ...] = ()):
        self.spark = spark
        self.physical_volume = physical_volume
        self.scratch_roots = (scratch, *additional_scratch)
        self.jvm_pid = spark.sparkContext._jvm.java.lang.ProcessHandle.current().pid()
        self.stopped = threading.Event()
        self.worker = threading.Thread(target=self._sample_loop, daemon=True)
        self.failure = None
        self.metrics = {
            "initial_free_bytes": initial_free, "min_free_bytes": initial_free,
            "peak_scratch_bytes": 0, "peak_jvm_rss_bytes": 0, "peak_python_rss_bytes": 0,
            "driver_max_heap_bytes": spark.sparkContext._jvm.java.lang.Runtime.getRuntime().maxMemory(),
            "sample_interval_seconds": 1,
        }

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stopped.set()
        self.worker.join()

    def _sample_loop(self):
        while not self.stopped.is_set():
            try:
                self._sample()
            except (OSError, ValueError) as error:
                self.failure = error
                self.spark.sparkContext.cancelAllJobs()
                return
            self.stopped.wait(self.metrics["sample_interval_seconds"])

    def _sample(self):
        # Stop Spark a GiB ahead of the hard floor to allow in-flight writes to finish.
        free = min(require_space(root, GIB, FLOOR_BYTES, self.physical_volume) for root in self.scratch_roots)
        self.metrics["min_free_bytes"] = min(free, self.metrics["min_free_bytes"])
        size = 0
        for root in self.scratch_roots:
            for directory, _, filenames in os.walk(root):
                for filename in filenames:
                    try:
                        size += (Path(directory) / filename).stat().st_size
                    except FileNotFoundError:
                        pass
        self.metrics["peak_scratch_bytes"] = max(size, self.metrics["peak_scratch_bytes"])
        for name, pid in (("jvm", self.jvm_pid), ("python", os.getpid())):
            metric = f"peak_{name}_rss_bytes"
            self.metrics[metric] = max(_rss_bytes(pid), self.metrics[metric])

    def check(self) -> None:
        if self.failure is not None:
            raise RuntimeError(f"Spark resource guard stopped processing: {self.failure}")


def _read_manifest(path: Path, start: str, end: str) -> tuple[list[str], list[dict]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    columns = manifest["columns"]
    if not columns or columns[-1] != "" or any(not name for name in columns[:-1]):
        raise ValueError("Expected a single trailing empty position in the BTS header")
    by_month = {item["month"]: item for item in manifest["archives"]}
    selected = []
    for month in month_range(start, end):
        item = by_month.get(month)
        if item is None or item["status"] != "verified":
            raise ValueError(f"{month}: a verified BTS archive is required")
        for field in ("filename", "csv_name"):
            name = item[field]
            if Path(name).name != name or "\\" in name:
                raise ValueError(f"{month}: invalid manifest member name")
        selected.append(item)
    return columns, selected


def _extract_csv(archive_path: Path, destination: Path, item: dict, physical_volume: Path | None) -> None:
    require_space(destination.parent, item["csv_bytes"], FLOOR_BYTES, physical_volume)
    with archive_path.open("rb") as archive_stream:
        if archive_path.stat().st_size != item["zip_bytes"] or (
            hashlib.file_digest(archive_stream, "sha256").hexdigest() != item["sha256"]
        ):
            raise ValueError(f"{item['month']}: archive differs from BTS ingestion manifest")
        with ZipFile(archive_stream) as archive:
            member = archive.getinfo(item["csv_name"])
            if member.file_size != item["csv_bytes"]:
                raise ValueError(f"{item['month']}: CSV size differs from BTS ingestion manifest")
            with archive.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)


def _monthly_profile(
    spark: SparkSession, item: dict, archives: Path, scratch: Path, columns: list[str],
    physical_volume: Path | None, check_resources,
) -> tuple[dict, dict]:
    month = item["month"]
    started = time.perf_counter()
    csv_path = scratch / f"{month}.csv"
    profile_dir = scratch / "profile" / f"month={month}"
    try:
        _extract_csv(archives / item["filename"], csv_path, item, physical_volume)
        check_resources()
        raw = spark.read.csv(
            csv_path.as_uri(), schema=raw_schema(columns), header=True, mode="FAILFAST",
            ignoreLeadingWhiteSpace=False, ignoreTrailingWhiteSpace=False, encoding=item["encoding"],
        )
        observation = Observation()
        observed = raw.observe(observation, *quality_aggregates(columns[:-1], month))
        profile_projection(observed, columns[:-1]).write.mode("error").parquet(str(profile_dir))
        check_resources()
        quality = observation.get
        if quality["rows"] != item["rows"] or quality["records_outside_month"]:
            raise ValueError(f"{month}: row count or FlightDate disagrees with validated archive")
        duplicates = duplicate_statistics(spark.read.parquet(str(profile_dir)), raw, columns[:-1])
        check_resources()
        LOGGER.info(
            "%s rows=%d exact_extra=%d key_extra=%d elapsed=%.3fs",
            month, quality["rows"], duplicates["exact"]["extra_rows"],
            duplicates["candidate_key"]["extra_rows"], time.perf_counter() - started,
        )
        return quality, duplicates
    finally:
        csv_path.unlink(missing_ok=True)


def _combine_quality(quality: list[dict], columns: list[str]) -> tuple[dict, list[dict]]:
    rows = sum(month["rows"] for month in quality)
    totals = {
        "first_date": min(month["first_date"] for month in quality).isoformat(),
        "last_date": max(month["last_date"] for month in quality).isoformat(),
        "min_duration": min(month["min_duration"] for month in quality),
        "max_duration": max(month["max_duration"] for month in quality),
    }
    for key in (
        "bad_calendar", "records_outside_month", "departure_2400", "arrival_2400", "negative_distance", "zero_distance",
        "nonpositive_duration", "duration_over_24h", "target_threshold_mismatches",
        "target_delay_unpaired", "incomplete_candidate_key",
    ):
        totals[key] = sum(month[key] for month in quality)
    fields = []
    for column in columns:
        total_missing = sum(month[f"missing_{column}"] for month in quality)
        rule, _ = structural_rule(column)
        structural = sum(month[f"structural_{column}"] for month in quality) if rule is not None else None
        fields.append({
            "column": column, "expected_type": field_type(column),
            "missing_count": total_missing, "missing_pct": divide(100 * total_missing, rows),
            "structural_missing_count": structural,
            "other_missing_count": total_missing - structural if structural is not None else None,
            "format_invalid_count": (
                sum(month.get(f"invalid_{column}", 0) for month in quality)
                if field_type(column) != "string" else None
            ),
            "structural_rule": rule,
        })
    return totals, fields


def _combine_duplicates(monthly: list[dict]) -> dict:
    totals = {"hash_candidate_groups": sum(month["hash_candidate_groups"] for month in monthly)}
    for category in ("exact", "candidate_key"):
        totals[category] = {
            metric: (max if metric == "largest_group" else sum)(row[category][metric] for row in monthly)
            for metric in monthly[0][category]
        }
    return {
        "exact_definition": "All 109 parsed CSV values, including null positions",
        "candidate_key": ["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline",
                          "Origin", "Dest", "CRSDepTime"],
        "totals": totals, "months": monthly,
    }


def _classes(population: dict) -> list[dict]:
    known = population["positive"] + population["negative"]
    return [
        {"label": label, "rows": population[key], "share_all": divide(population[key], population["rows"]),
         "share_known": divide(population[key], known) if label in ("0", "1") else None}
        for label, key in (("0", "negative"), ("1", "positive"), ("missing", "missing_target"),
                           ("invalid", "invalid_target"))
    ]


def reconcile_manifest(monthly: list[dict], archives: list[dict]) -> None:
    if len(monthly) != len(archives):
        raise ValueError("The exploratory and ingestion reports contain different numbers of months")
    for result, source in zip(monthly, archives, strict=True):
        expected = (source["month"], source["rows"], source["target_positive_rows"], source["target_missing_rows"])
        actual = (result["month"], result["source_rows"], result["positive"], result["missing_target"])
        if actual != expected or result["invalid_target"] or (
            result["negative"] != source["rows"] - source["target_positive_rows"] - source["target_missing_rows"]
        ):
            raise ValueError(f"{source['month']}: EDA and BTS ingestion target counts disagree")


def run_eda(
    archives_dir: Path, manifest: Path, output: Path, *, start: str = "2023-01", end: str = "2024-12",
    physical_volume: Path | None = None, scratch_root: Path | None = None,
) -> dict:
    started = time.perf_counter()
    columns, archives = _read_manifest(manifest, start, end)
    scratch_root = (scratch_root or Path(tempfile.gettempdir())).resolve()
    if "microsoft" in platform.release().lower() and physical_volume is None and not scratch_root.is_relative_to(Path("/mnt")):
        raise ValueError("Supply --physical-volume for scratch space inside the WSL virtual disk")
    initial_free = require_space(scratch_root, WORKING_ALLOWANCE, FLOOR_BYTES, physical_volume)
    LOGGER.info("Start %s..%s: %d ZIP, free=%d B, floor=%d B", start, end, len(archives), initial_free, FLOOR_BYTES)
    with tempfile.TemporaryDirectory(prefix="flight-predict-eda-", dir=scratch_root) as work_dir:
        scratch = Path(work_dir)
        spark = create_local_session(replace(SparkConfig.from_env(), temp_dir=scratch / "spark"))
        try:
            spark_profile = {
                "version": spark.version, "master": spark.sparkContext.master,
                "driver_memory": spark.sparkContext.getConf().get("spark.driver.memory"),
                "shuffle_partitions": int(spark.conf.get("spark.sql.shuffle.partitions")),
            }
            quality, duplicates = [], []
            with ResourceSampler(spark, scratch, physical_volume, initial_free) as resources:
                for item in archives:
                    month_quality, month_duplicates = _monthly_profile(
                        spark, item, archives_dir, scratch, columns, physical_volume, resources.check,
                    )
                    quality.append(month_quality)
                    duplicates.append({"month": item["month"], **month_duplicates})
                LOGGER.info("Monthly profiles complete; calculating aggregate tables")
                profile = spark.read.parquet(str(scratch / "profile"))
                population = population_statistics(profile)
                resources.check()
                tables = calculate_tables(profile)
                resources.check()
                anomaly_counts, missing_table = _combine_quality(quality, columns[:-1])
        finally:
            spark.stop()
    resource_metrics = resources.metrics
    resource_metrics["final_free_bytes"] = require_space(scratch_root, 0, FLOOR_BYTES, physical_volume)
    LOGGER.info("Temporary CSV, profiles and Spark scratch removed")
    named_columns = columns[:-1]
    reconcile_manifest(tables["monthly_statistics"], archives)
    tables.update(
        missing_values=missing_table, feature_inventory=feature_inventory(named_columns),
        class_distribution=_classes(population),
    )
    summary = {
        "source": "BTS Reporting Carrier On-Time Performance (1987-present)",
        "period": {"from": start, "to": end, "months": len(archives)},
        "named_columns": len(named_columns), "trailing_empty_positions": len(columns) - len(named_columns),
        "population": population, "quality": anomaly_counts, "manifest_reconciled": True,
        "raw_known_delay_rate": divide(population["positive"], population["positive"] + population["negative"]),
        "eligible_delay_rate": divide(population["eligible_positive"], population["eligible"]),
        "delay_quantile_probabilities": QUANTILES, "quantile_method": "Spark exact percentile",
        "histogram": {"from_minutes": HISTOGRAM_START, "to_minutes_exclusive": HISTOGRAM_END,
                      "bin_width_minutes": HISTOGRAM_WIDTH},
        "ranking_min_flights": MIN_RANKING_FLIGHTS, "spark": spark_profile, "resources": resource_metrics,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    write_results(output, summary, _combine_duplicates(duplicates), tables)
    LOGGER.info("PASS rows=%d eligible=%d elapsed=%.3fs", population["rows"], population["eligible"],
                summary["elapsed_seconds"])
    return summary


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/raw/bts"))
    parser.add_argument("--manifest", type=Path, default=Path("docs/data-acquisition/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/exploratory-analysis"))
    parser.add_argument("--physical-volume", type=Path, help="host volume under WSL, for example /mnt/c")
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--start", default="2023-01")
    parser.add_argument("--end", default="2024-12")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tables-only", action="store_true")
    modes.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _interrupt)
    args.output.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler()]
    if not args.render_only:
        handlers.append(logging.FileHandler(args.output / "execution-log.txt", mode="w", encoding="utf-8"))
    # Keep volatile JVM diagnostics separate from the reproducible analysis log.
    LOGGER.addHandler(handlers[0])
    for handler in handlers[1:]:
        LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    try:
        if not args.render_only:
            run_eda(args.archives, args.manifest, args.output, start=args.start, end=args.end,
                    physical_volume=args.physical_volume, scratch_root=args.scratch_root)
        if not args.tables_only:
            from flight_predict.eda_figures import render_figures

            render_figures(args.output)
    except (OSError, ValueError, RuntimeError, BadZipFile, PySparkException, KeyboardInterrupt) as error:
        LOGGER.error("EDA stopped: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
