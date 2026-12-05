"""Verify local Spark execution and a Snappy Parquet round trip."""

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pyarrow.parquet import read_metadata
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from flight_predict.spark import SparkConfig, create_local_session

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SmokeResult:
    spark_version: str
    row_count: int
    codec: str
    elapsed_seconds: float


def _parquet_codecs(path: Path) -> set[str]:
    codecs = set()
    for file in path.glob("*.parquet"):
        metadata = read_metadata(file)
        for index in range(metadata.num_row_groups):
            row_group = metadata.row_group(index)
            for column in range(row_group.num_columns):
                codecs.add(row_group.column(column).compression)
    return codecs


def run_smoke_test(config: SparkConfig | None = None) -> SmokeResult:
    start = perf_counter()
    config = config if config is not None else SparkConfig.from_env()
    temp_dir = config.temp_dir.expanduser().resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    schema = StructType(
        [
            StructField("flight_id", IntegerType()),
            StructField("carrier", StringType()),
            StructField("arrival_delay", IntegerType()),
        ]
    )
    expected_rows = [(2, "AA", 15), (3, "AA", 28), (5, "DL", 34)]

    with TemporaryDirectory(prefix="smoke-", dir=temp_dir) as work_dir:
        work_path = Path(work_dir)
        parquet_path = work_path / "flights.parquet"
        smoke_config = replace(config, temp_dir=work_path / "spark", parquet_codec="snappy")
        spark = create_local_session(smoke_config)
        try:
            spark_version = spark.version
            flights = spark.createDataFrame(
                [(1, "AA", 14), (2, "AA", 15), (3, "AA", 28), (4, "DL", None), (5, "DL", 34)],
                schema=schema,
            )
            delayed = flights.where(flights.arrival_delay >= 15)
            counts = delayed.groupBy("carrier").count().orderBy("carrier")
            if [tuple(row) for row in counts.collect()] != [("AA", 2), ("DL", 1)]:
                raise AssertionError("Unexpected aggregation by carrier")

            delayed.write.parquet(parquet_path.as_uri())
            restored = spark.read.parquet(parquet_path.as_uri())
            row_count = restored.count()
            if row_count != len(expected_rows):
                raise AssertionError(f"Unexpected Parquet row count: {row_count}")
            if restored.schema != schema:
                raise AssertionError(f"Unexpected Parquet schema: {restored.schema}")
            if [tuple(row) for row in restored.orderBy("flight_id").collect()] != expected_rows:
                raise AssertionError("Unexpected Parquet row values")

            codecs = _parquet_codecs(parquet_path)
            if codecs != {"SNAPPY"}:
                raise AssertionError(f"Unexpected Parquet codecs: {sorted(codecs)}")
        finally:
            spark.stop()

    return SmokeResult(spark_version, row_count, "SNAPPY", perf_counter() - start)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("py4j").setLevel(logging.WARNING)
    result = run_smoke_test()
    LOGGER.info(
        "PASS: Spark %s | rows=%d | Parquet codec=%s | elapsed=%.2fs",
        result.spark_version,
        result.row_count,
        result.codec,
        result.elapsed_seconds,
    )


if __name__ == "__main__":
    main()
