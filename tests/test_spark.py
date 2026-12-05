import pytest

from flight_predict.spark import SparkConfig


def test_spark_config_reads_environment(monkeypatch, tmp_path):
    settings = {
        "THREADS": "3",
        "DRIVER_MEMORY": "1536m",
        "SHUFFLE_PARTITIONS": "6",
        "PARQUET_CODEC": "gzip",
        "TEMP_DIR": str(tmp_path),
        "LOG_LEVEL": "info",
        "APP_NAME": "FlightPredict tests",
    }
    for name, value in settings.items():
        monkeypatch.setenv(f"FLIGHT_PREDICT_SPARK_{name}", value)

    assert SparkConfig.from_env() == SparkConfig(
        threads=3,
        driver_memory="1536m",
        shuffle_partitions=6,
        parquet_codec="gzip",
        temp_dir=tmp_path,
        log_level="INFO",
        app_name="FlightPredict tests",
    )


@pytest.mark.parametrize(
    "overrides",
    [{"threads": 0}, {"shuffle_partitions": 0}, {"log_level": "UNKNOWN"}],
)
def test_spark_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        SparkConfig(**overrides)
