"""Configuration and lifecycle for a local Spark session."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import gettempdir

from pyspark.sql import SparkSession


@dataclass(frozen=True)
class SparkConfig:
    threads: int = 2
    driver_memory: str = "2g"
    shuffle_partitions: int = 4
    parquet_codec: str = "snappy"
    temp_dir: Path = field(default_factory=lambda: Path(gettempdir()) / "flight-predict-spark")
    log_level: str = "WARN"
    app_name: str = "FlightPredict"
    event_log_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.threads < 1:
            raise ValueError("Spark threads must be positive")
        if self.shuffle_partitions < 1:
            raise ValueError("Spark shuffle partitions must be positive")
        if self.log_level not in {"ALL", "TRACE", "DEBUG", "INFO", "WARN", "ERROR", "FATAL", "OFF"}:
            raise ValueError(f"Unknown Spark log level: {self.log_level}")

    @classmethod
    def from_env(cls) -> "SparkConfig":
        defaults = cls()
        event_log_dir = os.getenv("FLIGHT_PREDICT_SPARK_EVENT_LOG_DIR")
        return cls(
            threads=int(os.getenv("FLIGHT_PREDICT_SPARK_THREADS", defaults.threads)),
            driver_memory=os.getenv("FLIGHT_PREDICT_SPARK_DRIVER_MEMORY", defaults.driver_memory),
            shuffle_partitions=int(
                os.getenv("FLIGHT_PREDICT_SPARK_SHUFFLE_PARTITIONS", defaults.shuffle_partitions)
            ),
            parquet_codec=os.getenv("FLIGHT_PREDICT_SPARK_PARQUET_CODEC", defaults.parquet_codec),
            temp_dir=Path(os.getenv("FLIGHT_PREDICT_SPARK_TEMP_DIR", str(defaults.temp_dir))),
            log_level=os.getenv("FLIGHT_PREDICT_SPARK_LOG_LEVEL", defaults.log_level).upper(),
            app_name=os.getenv("FLIGHT_PREDICT_SPARK_APP_NAME", defaults.app_name),
            event_log_dir=Path(event_log_dir) if event_log_dir else None,
        )


def create_local_session(config: SparkConfig | None = None) -> SparkSession:
    """Create the local session before any other Spark context in the process."""
    config = config if config is not None else SparkConfig.from_env()
    temp_dir = config.temp_dir.expanduser().resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    builder = (
        SparkSession.builder.appName(config.app_name)
        .master(f"local[{config.threads}]")
        .config("spark.driver.memory", config.driver_memory)
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.local.dir", str(temp_dir))
        .config("spark.sql.shuffle.partitions", str(config.shuffle_partitions))
        .config("spark.sql.parquet.compression.codec", config.parquet_codec)
        .config("spark.ui.enabled", "false")
    )
    if config.event_log_dir is not None:
        event_log_dir = config.event_log_dir.expanduser().resolve()
        event_log_dir.mkdir(parents=True, exist_ok=True)
        builder = (
            builder.config("spark.eventLog.enabled", "true")
            .config("spark.eventLog.dir", event_log_dir.as_uri())
            .config("spark.eventLog.compress", "false")
            .config("spark.eventLog.rolling.enabled", "false")
        )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(config.log_level)
    return spark
