import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from flight_predict.etl import (
    RECEIPT, _check_archive, _partition_path, _process_month, _publish_partition, _recover_partition, _verified_receipt,
)
from flight_predict.schema import BTS_COLUMNS, RAW_SCHEMA, SILVER_SCHEMA, normalize_flights
from flight_predict.spark import SparkConfig, create_local_session

BASE = {
    "Year": "2023.00", "Month": "1.00", "Quarter": "1", "FlightDate": "2023-01-01",
    "Reporting_Airline": "B6", "Origin": "JFK", "Dest": "LAX", "Flight_Number_Reporting_Airline": "0078",
    "OriginAirportID": "01234", "OriginStateFips": "06", "CRSDepTime": "2400", "CRSArrTime": "0000",
    "ArrDelay": "-126.00", "ArrDel15": "0.00", "Cancelled": "0.00", "Diverted": "0.00",
    "CRSElapsedTime": "135.50", "Distance": "2300.25",
}


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    session = create_local_session(SparkConfig(temp_dir=tmp_path_factory.mktemp("etl-spark")))
    yield session
    session.stop()


def _raw_values(changes):
    row = BASE | changes
    return tuple(row.get(field) for field in BTS_COLUMNS) + (None,)


def test_schema_covers_the_verified_bts_header():
    manifest = json.loads(Path("docs/data-acquisition/manifest.json").read_text(encoding="utf-8"))
    assert [*BTS_COLUMNS, ""] == manifest["columns"]
    assert len(BTS_COLUMNS) == 109
    assert len(SILVER_SCHEMA) == 120
    assert {"year", "month", "conversion_errors", "ml_eligible"} <= set(SILVER_SCHEMA.names)
    assert "_trailing_empty" not in SILVER_SCHEMA.names


@pytest.mark.integration
def test_normalization_preserves_values_and_exposes_type_errors(spark):
    changes = [
        {},
        {"CRSDepTime": "1261", "CRSArrTime": "9999", "CRSElapsedTime": " ",
         "ArrDel15": None, "Cancelled": "1", "Distance": "Infinity", "Month": "1.2"},
        {"CRSDepTime": "0959", "CRSElapsedTime": "-272", "ArrDel15": "1.0", "Diverted": "1",
         "DayOfWeek": "2147483648"},
        {"CRSElapsedTime": "str", "ArrDel15": "2.0", "FlightDate": "2023-02-29"},
        {"CRSElapsedTime": "0", "ArrDelay": "4405", "ArrDel15": "1", "CRSArrTime": "1205"},
    ]
    frame = normalize_flights(spark.createDataFrame([_raw_values(row) for row in changes], RAW_SCHEMA))
    records = {row["CRSDepTime"] + str(row["CRSElapsedTime"]) + str(row["ArrDel15"]): row.asDict()
               for row in frame.collect()}
    good = records["2400135.50"]
    assert good["year"] == 2023 and good["month"] == 1
    assert good["Flight_Number_Reporting_Airline"] == "0078" and good["OriginAirportID"] == "01234"
    assert good["OriginStateFips"] == "06" and good["CRSElapsedTime"] == 135.5 and good["Distance"] == 2300.25
    assert good["ArrDelay"] == -126 and good["ArrDel15"] == 0 and good["ml_eligible"]
    assert (good["scheduled_departure_hour"], good["scheduled_departure_minute"]) == (0, 0)
    assert good["scheduled_departure_is_2400"] and not good["scheduled_arrival_is_2400"]
    assert (good["scheduled_arrival_hour"], good["scheduled_arrival_minute"]) == (0, 0)
    missing = records["1261NoneNone"]
    assert missing["scheduled_departure_hour"] is None and missing["scheduled_departure_invalid"]
    assert missing["scheduled_arrival_invalid"] and missing["scheduled_duration_quality"] == "missing"
    assert missing["ArrDel15"] is None and not missing["ml_eligible"]
    assert missing["conversion_errors"] == {"Month": "1.2", "Distance": "Infinity"}
    diverted = records["0959-272.01"]
    assert diverted["scheduled_duration_quality"] == "nonpositive" and not diverted["ml_eligible"]
    assert diverted["conversion_errors"] == {"DayOfWeek": "2147483648"}
    invalid = records["2400NoneNone"]
    assert invalid["scheduled_duration_quality"] == "invalid" and invalid["FlightDate"] is None
    assert invalid["conversion_errors"] == {"CRSElapsedTime": "str", "ArrDel15": "2.0", "FlightDate": "2023-02-29"}
    extreme = records["24000.01"]
    assert extreme["ArrDelay"] == 4405 and extreme["ml_eligible"]
    assert (extreme["scheduled_arrival_hour"], extreme["scheduled_arrival_minute"]) == (12, 5)


@pytest.mark.integration
def test_verified_partition_round_trip_and_source_fingerprint(spark, tmp_path):
    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text)
    writer.writerow([*BTS_COLUMNS, ""])
    writer.writerow(_raw_values({}))
    writer.writerow(_raw_values({"Cancelled": "1", "ArrDel15": None, "ArrDelay": None}))
    archive_path = tmp_path / "month.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("month.csv", csv_text.getvalue())
    item = {
        "month": "2023-01", "csv_name": "month.csv", "zip_bytes": archive_path.stat().st_size,
        "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "csv_bytes": len(csv_text.getvalue().encode()), "encoding": "utf-8",
        "rows": 2, "target_positive_rows": 0, "target_missing_rows": 1,
        "first_flight_date": "2023-01-01", "last_flight_date": "2023-01-01",
    }
    scratch, staging = tmp_path / "scratch", tmp_path / "staging"
    scratch.mkdir()
    staging.mkdir()
    output = tmp_path / "flights"
    partition = _partition_path(output, item["month"])
    receipt = _process_month(spark, item, archive_path, partition, scratch, staging, None, "fingerprint", lambda: None)
    assert receipt["quality"]["rows"] == 2 and receipt["quality"]["missing_label"] == 1
    assert all(file["codec"] == "SNAPPY" for file in receipt["files"])
    assert not list(scratch.iterdir()) and not list(staging.iterdir())
    read_back = spark.read.parquet(str(output)).select("year", "month", "ArrDel15").collect()
    assert {(row.year, row.month, row.ArrDel15) for row in read_back} == {(2023, 1, None), (2023, 1, 0)}
    assert _verified_receipt(partition, item, "fingerprint") == receipt
    _check_archive(archive_path, item)
    with pytest.raises(ValueError, match="use --reprocess"):
        _verified_receipt(partition, item | {"sha256": "0" * 64}, "fingerprint")
    with pytest.raises(ValueError, match="use --reprocess"):
        _verified_receipt(partition, item, "different")
    archive_path.write_bytes(archive_path.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        _check_archive(archive_path, item)
    assert _verified_receipt(partition, item, "fingerprint") == receipt


def test_failed_replacement_preserves_old_partition(monkeypatch, tmp_path):
    partition = tmp_path / "month=1"
    staged = tmp_path / "staged"
    partition.mkdir()
    staged.mkdir()
    (partition / RECEIPT).write_text('{"old": true}', encoding="utf-8")
    (staged / RECEIPT).write_text('{"new": true}', encoding="utf-8")
    rename = Path.rename

    def fail(source, target):
        if source == staged:
            raise OSError("incomplete publish")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError, match="incomplete publish"):
        _publish_partition(staged, partition)
    assert json.loads((partition / RECEIPT).read_text()) == {"old": True}
    backup = partition.with_name(".silver-backup-month=1")
    partition.rename(backup)
    _recover_partition(partition)
    assert (partition / RECEIPT).exists() and not backup.exists()


def test_failed_extraction_removes_partial_csv(monkeypatch, tmp_path):
    def fail(_archive, path, _item, _physical):
        path.write_text("partial", encoding="utf-8")
        raise OSError("extract failed")

    monkeypatch.setattr("flight_predict.etl._extract_csv", fail)
    with pytest.raises(OSError, match="extract failed"):
        _process_month(None, {"month": "2023-01"}, tmp_path / "src", tmp_path / "dest",
                       tmp_path, tmp_path, None, "version", lambda: None)
    assert not list(tmp_path.iterdir())
