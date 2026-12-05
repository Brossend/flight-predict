from unittest.mock import Mock

import pytest
from pyspark.sql import SparkSession

from flight_predict import smoke
from flight_predict.spark import SparkConfig


@pytest.mark.integration
def test_smoke_checks_snappy_parquet_and_removes_work_files(tmp_path):
    result = smoke.run_smoke_test(SparkConfig(temp_dir=tmp_path))

    assert result.row_count == 3
    assert result.codec == "SNAPPY"
    assert result.elapsed_seconds > 0
    assert SparkSession.getActiveSession() is None
    assert list(tmp_path.iterdir()) == []


def test_smoke_stops_session_and_removes_work_files_on_failure(monkeypatch, tmp_path):
    spark = Mock()
    spark.createDataFrame.side_effect = RuntimeError("DataFrame creation failed")

    def create_session(config):
        config.temp_dir.mkdir()
        return spark

    monkeypatch.setattr(smoke, "create_local_session", create_session)

    with pytest.raises(RuntimeError, match="DataFrame creation failed"):
        smoke.run_smoke_test(SparkConfig(temp_dir=tmp_path))

    spark.stop.assert_called_once_with()
    assert list(tmp_path.iterdir()) == []
