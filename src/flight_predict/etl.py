"""Verify BTS archives and publish typed monthly Parquet/Snappy partitions."""

import argparse
import hashlib
import json
import logging
import platform
import shutil
import signal
import statistics
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

from pyarrow.parquet import ParquetFile
from pyspark.errors import PySparkException
from pyspark.sql import Observation, SparkSession, functions as F

from flight_predict.eda import FLOOR_BYTES, ResourceSampler, _extract_csv, _interrupt, _read_manifest
from flight_predict.eda_artifacts import _write_csv
from flight_predict.eda_quality import count_if, missing
from flight_predict.ingestion import GIB, _write_json, require_space
from flight_predict.schema import (
    BTS_COLUMNS, RAW_SCHEMA, SCHEMA_VERSION, SILVER_FIELDS, SILVER_SCHEMA, TRAILER, normalize_flights,
)
from flight_predict.spark import SparkConfig, create_local_session

LOGGER = logging.getLogger(__name__)
RECEIPT = "_fp004.json"
CODEC = "snappy"
OUTPUT_FILES = 1
WORKING_ALLOWANCE = 4 * GIB
COUNT_FIELDS = (
    "rows", "positive", "negative", "missing_label", "cancelled", "diverted", "eligible",
    "duration_missing", "duration_invalid", "duration_nonpositive", "duration_over_24h",
    "departure_2400", "arrival_2400", "invalid_departure", "invalid_arrival", "error_rows", "error_values",
)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _partition_path(output: Path, month: str) -> Path:
    year, number = map(int, month.split("-"))
    return output / f"year={year}" / f"month={number}"


def _codec_inventory(path: Path, expected_codec: str = "SNAPPY") -> list[dict]:
    records = []
    for file in sorted(path.glob("*.parquet")):
        with ParquetFile(file) as parquet:
            metadata = parquet.metadata
            codecs = {
                metadata.row_group(group).column(column).compression
                for group in range(metadata.num_row_groups) for column in range(metadata.num_columns)
            }
            if codecs != {expected_codec}:
                raise ValueError(f"{path.name}: expected {expected_codec}, found {sorted(codecs)}")
            records.append({
                "name": file.name, "bytes": file.stat().st_size, "rows": metadata.num_rows,
                "row_groups": metadata.num_row_groups, "codec": expected_codec, "sha256": _file_sha256(file),
            })
    if not records:
        raise ValueError(f"{path.name}: no Parquet files")
    return records


def _check_archive(path: Path, item: dict) -> None:
    if not path.is_file() or path.stat().st_size != item["zip_bytes"] or _file_sha256(path) != item["sha256"]:
        raise ValueError(f"{item['month']}: source archive size or SHA-256 disagrees with the BTS ingestion report")


def _config_fingerprint(configuration: dict) -> str:
    schema = {"version": SCHEMA_VERSION, "schema": SILVER_SCHEMA.jsonValue(),
              "mapping": [field.as_record() for field in SILVER_FIELDS], "config": configuration}
    encoded = json.dumps(schema, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verified_receipt(path: Path, item: dict, fingerprint: str) -> dict:
    if path.is_symlink() or not (path / RECEIPT).is_file():
        raise ValueError(f"{item['month']}: existing partition lacks a verification receipt")
    receipt = json.loads((path / RECEIPT).read_text(encoding="utf-8"))
    if (
        receipt["month"] != item["month"] or receipt["source_sha256"] != item["sha256"]
        or receipt["schema_version"] != SCHEMA_VERSION or receipt["etl_fingerprint"] != fingerprint
        or receipt["quality"]["rows"] != item["rows"]
    ):
        raise ValueError(f"{item['month']}: source, schema or ETL configuration changed; use --reprocess")
    if _codec_inventory(path) != receipt["files"]:
        raise ValueError(f"{item['month']}: processed files differ from verification receipt; use --reprocess")
    return receipt


def _backup_path(destination: Path) -> Path:
    return destination.with_name(f".silver-backup-{destination.name}")


def _recover_partition(destination: Path) -> None:
    backup = _backup_path(destination)
    if not backup.exists():
        return
    if backup.is_symlink() or not (backup / RECEIPT).is_file():
        raise ValueError("Unrecognised partition backup")
    if not destination.exists():
        backup.rename(destination)
    elif not destination.is_symlink() and (destination / RECEIPT).is_file():
        shutil.rmtree(backup)
    else:
        raise ValueError("Partition backup requires manual inspection")


def _publish_partition(staged: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not (staged / RECEIPT).is_file():
        raise ValueError("Cannot publish an unverified partition")
    if not destination.exists() and not destination.is_symlink():
        staged.rename(destination)
        return
    if destination.is_symlink() or not (destination / RECEIPT).is_file():
        raise ValueError("Refusing to replace an unrecognised partition")
    backup = _backup_path(destination)
    if backup.exists() or backup.is_symlink():
        raise ValueError("Partition backup already exists")
    destination.rename(backup)
    try:
        staged.rename(destination)
    except BaseException:
        backup.rename(destination)
        raise
    shutil.rmtree(backup)


def _read_back(spark: SparkSession, path: Path, item: dict, files: list[dict]) -> dict:
    frame = spark.read.parquet(str(path))
    expected = [(field.name, field.data_type.simpleString()) for field in SILVER_FIELDS if field.name not in {"year", "month"}]
    actual = [(field.name, field.dataType.simpleString()) for field in frame.schema.fields]
    if actual != expected:
        differences = [(left, right) for left, right in zip(expected, actual) if left != right]
        raise ValueError(f"{item['month']}: persisted schema expected {len(expected)} fields, observed {len(actual)}; "
                         f"first differences: {differences[:4]}")
    target = F.col("ArrDel15")
    duration = F.col("scheduled_duration_quality")
    quality = frame.agg(
        F.count("*").alias("rows"),
        count_if(target == 1).alias("positive"), count_if(target == 0).alias("negative"),
        count_if(target.isNull()).alias("missing_label"),
        count_if(F.col("Cancelled") == 1).alias("cancelled"),
        count_if(F.col("Diverted") == 1).alias("diverted"),
        count_if(F.col("ml_eligible")).alias("eligible"),
        *(count_if(duration == state).alias(f"duration_{state}")
          for state in ("missing", "invalid", "nonpositive", "over_24h")),
        count_if(F.col("scheduled_departure_is_2400")).alias("departure_2400"),
        count_if(F.col("scheduled_arrival_is_2400")).alias("arrival_2400"),
        count_if(F.col("scheduled_departure_invalid")).alias("invalid_departure"),
        count_if(F.col("scheduled_arrival_invalid")).alias("invalid_arrival"),
        count_if(F.size("conversion_errors") > 0).alias("error_rows"),
        F.sum(F.size("conversion_errors")).alias("error_values"),
        F.min(F.date_format("FlightDate", "yyyy-MM-dd")).alias("first_date"),
        F.max(F.date_format("FlightDate", "yyyy-MM-dd")).alias("last_date"),
        F.min("ArrDelay").alias("delay_min"), F.max("ArrDelay").alias("delay_max"),
    ).first().asDict()
    if (
        quality["rows"] != item["rows"] or sum(file["rows"] for file in files) != item["rows"]
        or quality["positive"] != item["target_positive_rows"]
        or quality["missing_label"] != item["target_missing_rows"]
        or quality["negative"] != item["rows"] - item["target_positive_rows"] - item["target_missing_rows"]
        or quality["first_date"] != item["first_flight_date"] or quality["last_date"] != item["last_flight_date"]
    ):
        raise ValueError(f"{item['month']}: stored rows, dates or target differ from the BTS ingestion report")
    quality["conversion_errors_by_field"] = {}
    if quality["error_rows"]:
        values = frame.select(F.explode(F.map_keys("conversion_errors")).alias("field")).groupBy("field").count()
        quality["conversion_errors_by_field"] = {row.field: row["count"] for row in values.collect()}
    return quality


def _process_month(
    spark: SparkSession, item: dict, archive_path: Path, destination: Path, scratch: Path,
    staging: Path, physical_volume: Path | None, fingerprint: str, check_resources,
) -> dict:
    started = time.perf_counter()
    csv_path = scratch / f"{item['month']}.csv"
    staged = staging / item["month"]
    year, month = map(int, item["month"].split("-"))
    try:
        _extract_csv(archive_path, csv_path, item, physical_volume)
        extraction_seconds = time.perf_counter() - started
        check_resources()
        raw = spark.read.csv(
            str(csv_path), schema=RAW_SCHEMA, header=True, mode="FAILFAST",
            ignoreLeadingWhiteSpace=False, ignoreTrailingWhiteSpace=False, encoding=item["encoding"],
        )
        input_check = Observation()
        observed_input = raw.observe(
            input_check, F.count("*").alias("rows"), count_if(~missing(F.col(TRAILER))).alias("trailer_values"),
        )
        partition_check = Observation()
        correct_month = (F.col("year") == year) & (F.col("month") == month) & (
            F.date_format("FlightDate", "yyyy-MM") == item["month"]
        )
        typed = normalize_flights(observed_input).observe(
            partition_check, count_if(~F.coalesce(correct_month, F.lit(False))).alias("wrong_month"),
        )
        writing = time.perf_counter()
        typed.drop("year", "month").repartition(OUTPUT_FILES).write.option("compression", CODEC).parquet(str(staged))
        write_seconds = time.perf_counter() - writing
        check_resources()
        validation = time.perf_counter()
        if input_check.get != {"rows": item["rows"], "trailer_values": 0} or partition_check.get["wrong_month"]:
            raise ValueError(f"{item['month']}: unexpected CSV row count, trailer or partition keys")
        files = _codec_inventory(staged)
        quality = _read_back(spark, staged, item, files)
        check_resources()
        receipt = {
            "month": item["month"], "year": year, "month_number": month,
            "source_sha256": item["sha256"], "schema_version": SCHEMA_VERSION, "etl_fingerprint": fingerprint,
            "source_zip_bytes": item["zip_bytes"], "source_csv_bytes": item["csv_bytes"],
            "partition": f"year={year}/month={month}", "files": files, "quality": quality,
            "extraction_seconds": round(extraction_seconds, 3), "write_seconds": round(write_seconds, 3),
            "validation_seconds": round(time.perf_counter() - validation, 3),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        _write_json(staged / RECEIPT, receipt)
        _publish_partition(staged, destination)
        return receipt
    finally:
        csv_path.unlink(missing_ok=True)


def _quality_summary(receipts: list[dict], baseline: Path | None) -> dict:
    records = [receipt["quality"] for receipt in receipts]
    totals = {field: sum(row[field] for row in records) for field in COUNT_FIELDS}
    totals.update(
        first_date=min(row["first_date"] for row in records), last_date=max(row["last_date"] for row in records),
        delay_min=min((row["delay_min"] for row in records if row["delay_min"] is not None), default=None),
        delay_max=max((row["delay_max"] for row in records if row["delay_max"] is not None), default=None),
    )
    errors = Counter()
    for row in records:
        errors.update(row["conversion_errors_by_field"])
    result = {"totals": totals, "conversion_errors_by_field": dict(sorted(errors.items())), "fp003_reconciled": False}
    if baseline is not None and (receipts[0]["month"], receipts[-1]["month"]) == ("2023-01", "2024-12"):
        eda = json.loads(baseline.read_text(encoding="utf-8"))
        base = eda["population"]
        for field in ("rows", "positive", "negative", "cancelled", "diverted", "eligible", "delay_min", "delay_max"):
            if totals[field] != base[field]:
                raise ValueError(f"Silver {field} disagrees with the exploratory report")
        checks = (
            (totals["missing_label"], base["missing_target"]),
            (totals["duration_nonpositive"], eda["quality"]["nonpositive_duration"]),
            (totals["duration_over_24h"], eda["quality"]["duration_over_24h"]),
            (totals["departure_2400"], eda["quality"]["departure_2400"]),
            (totals["arrival_2400"], eda["quality"]["arrival_2400"]),
            (totals["duration_missing"], 6),
            (totals["first_date"], eda["quality"]["first_date"]),
            (totals["last_date"], eda["quality"]["last_date"]),
        )
        if any(actual != expected for actual, expected in checks):
            raise ValueError("Silver flags or dates disagree with the exploratory report")
        result["fp003_reconciled"] = True
    return result


def _export_report(report: Path, receipts: list[dict], summary: dict, quality: dict, resources: dict) -> None:
    _write_json(report / "processed_manifest.json", {
        "schema_version": SCHEMA_VERSION, "configuration": summary["configuration"],
        "partitions": receipts,
    })
    _write_json(report / "summary.json", summary)
    _write_json(report / "quality_report.json", quality)
    _write_json(report / "resource_metrics.json", resources)
    _write_json(report / "schema.json", SILVER_SCHEMA.jsonValue())
    _write_csv(report / "data_dictionary.csv", [field.as_record() for field in SILVER_FIELDS])
    _write_csv(report / "monthly_etl_statistics.csv", [{
        "month": month["month"], "rows": month["quality"]["rows"], "files": len(month["files"]),
        "parquet_bytes": sum(file["bytes"] for file in month["files"]),
        "extraction_seconds": month["extraction_seconds"], "write_seconds": month["write_seconds"],
        "validation_seconds": month["validation_seconds"], "elapsed_seconds": month["elapsed_seconds"],
    } for month in receipts])


def run_etl(
    archives_dir: Path, manifest: Path, output: Path, report: Path, *, start: str = "2023-01",
    end: str = "2024-12", reprocess: set[str] | None = None, physical_volume: Path | None = None,
    scratch_root: Path | None = None, eda_summary: Path | None = None,
) -> dict:
    started = time.perf_counter()
    raw_columns, archives = _read_manifest(manifest, start, end)
    if raw_columns != [*BTS_COLUMNS, ""]:
        raise ValueError("BTS header differs from the explicit BTS schema")
    reprocess = reprocess or set()
    if not reprocess <= {item["month"] for item in archives}:
        raise ValueError("--reprocess months must be within the requested range")
    if "microsoft" in platform.release().lower() and physical_volume is None:
        raise ValueError("Specify the physical Windows volume supporting WSL scratch with --physical-volume")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    scratch_root = (scratch_root or Path(tempfile.gettempdir())).resolve()
    free = min(require_space(path, WORKING_ALLOWANCE, FLOOR_BYTES, physical_volume)
               for path in (scratch_root, output.parent))
    config = SparkConfig.from_env()
    configuration = {
        "master": f"local[{config.threads}]", "driver_memory": config.driver_memory,
        "shuffle_partitions": config.shuffle_partitions, "codec": CODEC, "target_files_per_month": OUTPUT_FILES,
        "writer_partitioning": "repartition", "partition_columns": ["year", "month"],
    }
    LOGGER.info("Start %s..%s: %d months, available=%d B, reserve=%d B", start, end, len(archives), free, FLOOR_BYTES)
    lock = output.parent / f".{output.name}-etl-lock"
    lock.mkdir()
    receipts, skipped = [], 0
    try:
        with (
            tempfile.TemporaryDirectory(prefix="flight-predict-etl-", dir=scratch_root) as work_dir,
            tempfile.TemporaryDirectory(prefix=".silver-staging-", dir=output.parent) as stage_dir,
        ):
            scratch, staging = Path(work_dir), Path(stage_dir)
            spark = create_local_session(replace(config, temp_dir=scratch / "spark"))
            try:
                configuration["spark_version"] = spark.version
                fingerprint = _config_fingerprint(configuration)
                with ResourceSampler(spark, scratch, physical_volume, free, (staging,)) as resources:
                    for item in archives:
                        partition = _partition_path(output, item["month"])
                        _recover_partition(partition)
                        archive = archives_dir / item["filename"]
                        if partition.exists() and item["month"] not in reprocess:
                            _check_archive(archive, item)
                            receipts.append(_verified_receipt(partition, item, fingerprint))
                            skipped += 1
                            LOGGER.info("%s: verified and skipped", item["month"])
                            continue
                        receipt = _process_month(
                            spark, item, archive, partition, scratch, staging, physical_volume, fingerprint, resources.check,
                        )
                        receipts.append(receipt)
                        LOGGER.info(
                            "%s: rows=%d, files=%d, extract=%.3fs write=%.3fs check=%.3fs total=%.3fs",
                            item["month"], receipt["quality"]["rows"], len(receipt["files"]),
                            receipt["extraction_seconds"], receipt["write_seconds"], receipt["validation_seconds"],
                            receipt["elapsed_seconds"],
                        )
                    resources.check()
            finally:
                spark.stop()
        resource_metrics = resources.metrics
        resource_metrics["final_free_bytes"] = min(require_space(path, 0, FLOOR_BYTES, physical_volume)
                                                   for path in (scratch_root, output.parent))
        quality = _quality_summary(receipts, eda_summary)
        sizes = [item["bytes"] for receipt in receipts for item in receipt["files"]]
        log_times = ("extraction_seconds", "write_seconds", "validation_seconds", "elapsed_seconds")
        summary = {
            "period": {"from": start, "to": end}, "rows": quality["totals"]["rows"],
            "named_source_fields": len(BTS_COLUMNS), "technical_fields": len(SILVER_FIELDS) - len(BTS_COLUMNS),
            "partitions": len(receipts), "newly_processed": len(receipts) - skipped, "skipped": skipped,
            "file_count": len(sizes), "parquet_bytes": sum(sizes),
            "file_sizes_bytes": {"min": min(sizes), "mean": statistics.mean(sizes),
                                 "median": statistics.median(sizes), "max": max(sizes)},
            "zip_bytes": sum(item["source_zip_bytes"] for item in receipts),
            "csv_bytes": sum(item["source_csv_bytes"] for item in receipts),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "partition_times_seconds": {key: round(sum(item[key] for item in receipts), 3) for key in log_times},
            "configuration": configuration, "schema_version": SCHEMA_VERSION,
        }
        _export_report(report, receipts, summary, quality, resource_metrics)
        LOGGER.info("PASS: %d rows, %d months, %d files, %d B, elapsed=%.3fs",
                    summary["rows"], len(receipts), len(sizes), sum(sizes), summary["elapsed_seconds"])
        return summary
    finally:
        lock.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/raw/bts"))
    parser.add_argument("--manifest", type=Path, default=Path("docs/data-acquisition/manifest.json"))
    parser.add_argument("--eda-summary", type=Path, default=Path("docs/exploratory-analysis/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/flights"))
    parser.add_argument("--report", type=Path, default=Path("docs/data-processing"))
    parser.add_argument("--start", default="2023-01")
    parser.add_argument("--end", default="2024-12")
    parser.add_argument("--reprocess", action="append", default=[], metavar="YYYY-MM")
    parser.add_argument("--physical-volume", type=Path)
    parser.add_argument("--scratch-root", type=Path)
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(logging.StreamHandler())
    LOGGER.addHandler(logging.FileHandler(args.report / "execution-log.txt", mode="w", encoding="utf-8"))
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        run_etl(
            args.archives, args.manifest, args.output, args.report, start=args.start, end=args.end,
            reprocess=set(args.reprocess), physical_volume=args.physical_volume, scratch_root=args.scratch_root,
            eda_summary=args.eda_summary,
        )
    except (OSError, ValueError, RuntimeError, BadZipFile, PySparkException, KeyboardInterrupt) as error:
        LOGGER.error("ETL stopped: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
