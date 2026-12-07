from pathlib import Path

import pytest
from pyspark.sql import functions as F

from flight_predict.eda import _classes, _monthly_profile, reconcile_manifest
from flight_predict.eda_artifacts import (
    feature_inventory, load_results, write_results, write_yearly_class_distribution,
)
from flight_predict.eda_quality import divide, eligible, profile_projection, quality_aggregates, split_name
from flight_predict.eda_statistics import duplicate_statistics, group_statistics, population_statistics
from flight_predict.spark import SparkConfig, create_local_session

FIELDS = [
    "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate", "Reporting_Airline",
    "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime",
    "ArrDelay", "ArrDel15", "Cancelled", "Diverted", "Distance", "CancellationCode",
]
BASE = {
    "Year": "2023", "Quarter": "1", "Month": "1", "DayofMonth": "1", "DayOfWeek": "7",
    "FlightDate": "2023-01-01", "Reporting_Airline": "AA", "Flight_Number_Reporting_Airline": "100",
    "Origin": "JFK", "Dest": "LAX", "CRSDepTime": "2400", "CRSArrTime": "0300",
    "CRSElapsedTime": "360.00", "ArrDelay": "15.00", "ArrDel15": "1.00", "Cancelled": "0.00",
    "Diverted": "0.00", "Distance": "2475.00", "CancellationCode": None,
}


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    session = create_local_session(SparkConfig(temp_dir=tmp_path_factory.mktemp("eda-spark")))
    yield session
    session.stop()


def _raw(spark, *changes):
    rows = [BASE | change for change in changes]
    return spark.createDataFrame(
        [tuple(row[name] for name in FIELDS) for row in rows],
        ", ".join(f"{name} STRING" for name in FIELDS),
    )


@pytest.mark.integration
def test_target_filter_missing_values_and_midnight(spark):
    raw = _raw(
        spark, {},
        {"Reporting_Airline": "DL", "CRSDepTime": "1234", "ArrDelay": "-1.00", "ArrDel15": "0"},
        {"Cancelled": "1.00", "ArrDelay": None, "ArrDel15": None, "CRSDepTime": " "},
        {"Diverted": "1.00", "ArrDelay": None, "ArrDel15": None, "CRSDepTime": "1260"},
        {"ArrDelay": "18.00", "ArrDel15": "not a label", "CRSDepTime": "2500"},
    )
    quality = raw.agg(*quality_aggregates(FIELDS, "2023-01")).first().asDict()
    assert quality["rows"] == 5
    assert quality["missing_CRSDepTime"] == 1
    assert quality["invalid_CRSDepTime"] == 2
    assert quality["missing_ArrDel15"] == quality["structural_ArrDel15"] == 2
    assert quality["invalid_ArrDel15"] == 1
    assert quality["departure_2400"] == 1
    assert quality["bad_calendar"] == 0

    profile = profile_projection(raw, FIELDS)
    assert sorted(row.departure_hour for row in profile.where(eligible()).collect()) == [0, 12]
    population = population_statistics(profile)
    assert (population["positive"], population["negative"], population["missing_target"], population["invalid_target"]) == (
        1, 1, 2, 1,
    )
    assert population["eligible"] == 2
    assert population["eligible_positive"] == 1
    assert _classes(population)[1]["share_known"] == 0.5
    assert _classes(population)[1]["share_all"] == 0.2
    assert _classes(population)[2]["share_known"] is None
    assert [(row["airline"], row["flights"], row["delay_rate"]) for row in group_statistics(
        profile.where(eligible()), "airline",
    )] == [("AA", 1, 1.0), ("DL", 1, 0.0)]


@pytest.mark.integration
def test_duplicate_candidates_are_verified_on_full_values(spark):
    raw = _raw(spark, {}, {}, {"ArrDelay": "16.00"}, {"Origin": None})
    result = duplicate_statistics(profile_projection(raw, FIELDS), raw, FIELDS)
    assert result["candidate_key"] == {
        "duplicate_groups": 1, "rows_in_groups": 3, "extra_rows": 2, "largest_group": 3,
    }
    assert result["exact"] == {
        "duplicate_groups": 1, "rows_in_groups": 2, "extra_rows": 1,
        "largest_group": 2, "hash_collision_groups": 0,
    }


@pytest.mark.integration
def test_temporal_splits_at_boundaries(spark):
    months = ["2022-12", "2023-01", "2023-12", "2024-01", "2024-06", "2024-07", "2024-12", "2025-01"]
    source = spark.createDataFrame([(month,) for month in months], "month STRING")
    partitions = {row.month: row.period for row in source.select("month", split_name(F.col("month")).alias("period")).collect()}
    assert [partitions[month] for month in months] == [
        None, "train", "train", "validation", "validation", "test", "test", None,
    ]


@pytest.mark.parametrize("numerator", [0, 1])
def test_zero_denominator_remains_undefined(numerator):
    assert divide(numerator, 0) is None


def test_artifact_round_trip_and_feature_inventory(tmp_path):
    summary = {"population": {"rows": 2}}
    rows = feature_inventory(["CRSDepTime", "ArrDel15", "Cancelled", "ArrDelay", "DOT_ID_Reporting_Airline", "Tail_Number"])
    write_results(tmp_path, summary, {"exact": 0}, {"feature_inventory": rows})
    assert load_results(tmp_path) == (summary, {"feature_inventory": rows})
    assert len({row["classification"] for row in rows}) == 6
    assert (tmp_path / "duplicate_analysis.json").is_file()
    write_yearly_class_distribution(tmp_path, [
        {"month": "2023-01", "source_rows": 1, "negative": 0, "positive": 1,
         "missing_target": 0, "invalid_target": 0, "flights": 1, "delayed": 1},
        {"month": "2023-02", "source_rows": 4, "negative": 3, "positive": 0,
         "missing_target": 1, "invalid_target": 0, "flights": 3, "delayed": 0},
    ])
    annual = load_results(tmp_path)[1]["yearly_class_distribution"][0]
    assert annual["raw_known_delay_rate"] == annual["eligible_delay_rate"] == "0.25"


def test_source_manifest_mismatch_is_rejected():
    source = {"month": "2023-01", "rows": 3, "target_positive_rows": 1, "target_missing_rows": 1}
    result = {"month": "2023-01", "source_rows": 3, "positive": 1, "negative": 1,
              "missing_target": 1, "invalid_target": 0}
    reconcile_manifest([result], [source])
    with pytest.raises(ValueError, match="disagree"):
        reconcile_manifest([result | {"positive": 0}], [source])


def test_temporary_csv_is_removed_when_extraction_fails(monkeypatch, tmp_path):
    def fail(_archive: Path, destination: Path, _item: dict, _physical: Path | None):
        destination.write_text("partial", encoding="utf-8")
        raise OSError("extraction interrupted")

    monkeypatch.setattr("flight_predict.eda._extract_csv", fail)
    with pytest.raises(OSError, match="interrupted"):
        _monthly_profile(None, {"month": "2023-01", "filename": "test.zip"}, tmp_path, tmp_path,
                         [], None, lambda: None)
    assert not list(tmp_path.iterdir())
