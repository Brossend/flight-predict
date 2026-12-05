from math import cos, isfinite, sin, tau

import pytest
from pyspark.errors import SparkRuntimeException
from pyspark.sql import functions as F

from flight_predict.features import ALLOWLIST, NUMERIC, Preprocessor, fit, labeled_flights
from flight_predict.gold import audit_selection, build_gold, verify_existing
from flight_predict.schema import RAW_SCHEMA, normalize_flights
from flight_predict.spark import SparkConfig, create_local_session

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    temp = tmp_path_factory.mktemp("spark-features")
    session = create_local_session(SparkConfig(temp_dir=temp))
    yield session
    session.stop()


def raw_flight(flight_date, **changes):
    fields = {
        "FlightDate": flight_date, "Distance": "250", "CRSElapsedTime": "120",
        "CRSDepTime": "0000", "CRSArrTime": "0059", "Reporting_Airline": "AA",
        "Origin": "JFK", "Dest": "LAX", "Cancelled": "0", "Diverted": "0",
        "ArrDel15": "0", "ArrDelay": "14",
    } | changes
    return tuple(fields.get(name) for name in RAW_SCHEMA.names)


@pytest.fixture(scope="module")
def silver(spark):
    raw = [
        raw_flight("2022-12-31"),
        raw_flight("2023-01-01", CRSElapsedTime="80", CRSDepTime="0000", CRSArrTime="2359", Reporting_Airline="ZZ"),
        raw_flight("2023-04-03", CRSElapsedTime="160", CRSDepTime="0059", CRSArrTime="1200", Reporting_Airline="AA"),
        raw_flight("2023-12-31", CRSElapsedTime=None, CRSDepTime="2400", CRSArrTime="2400",
                   ArrDel15="1", ArrDelay="15", Reporting_Airline=None),
        raw_flight("2024-01-01", CRSElapsedTime="0", Reporting_Airline="NEW", Origin=None),
        raw_flight("2024-06-30", CRSElapsedTime="700", ArrDel15="1", ArrDelay="150"),
        raw_flight("2024-07-01", CRSElapsedTime="900", Reporting_Airline="AA", Origin="LAX", Dest="JFK"),
        raw_flight("2024-12-31", CRSElapsedTime="1000"),
        raw_flight("2025-01-01"),
        raw_flight("2023-01-03", Cancelled="1"),
        raw_flight("2023-01-04", Diverted="1"),
        raw_flight("2023-01-05", ArrDel15=None),
    ]
    return normalize_flights(spark.createDataFrame(raw, RAW_SCHEMA))


@pytest.fixture(scope="module")
def labeled(silver):
    return labeled_flights(silver)


@pytest.fixture(scope="module")
def fitted(labeled, tmp_path_factory):
    training = labeled.where("split = 'train'")
    model, counts = fit(training)
    path = tmp_path_factory.mktemp("features-model") / "preprocessor"
    model.save(path)
    return model, Preprocessor.load(path), counts


def test_label_and_temporal_boundaries(labeled, silver):
    rows = {str(row.FlightDate): (row.split, row.label) for row in labeled.select("FlightDate", "split", "label").collect()}
    assert rows == {
        "2022-12-31": (None, 0.0), "2023-01-01": ("train", 0.0), "2023-04-03": ("train", 0.0),
        "2023-12-31": ("train", 1.0), "2024-01-01": ("validation", 0.0), "2024-06-30": ("validation", 1.0),
        "2024-07-01": ("test", 0.0), "2024-12-31": ("test", 0.0), "2025-01-01": (None, 0.0),
    }
    invalid = silver.where("Cancelled = 1 OR Diverted = 1 OR ArrDel15 IS NULL").withColumn("ml_eligible", F.lit(True))
    assert labeled_flights(invalid).count() == 0
    assert labeled.schema["label"].dataType.simpleString() == "double"


def test_train_median_imputation_and_fixed_transform(labeled, fitted):
    _, loaded, _ = fitted
    before = loaded.parameters["fingerprint"]
    assert loaded.parameters["duration_median_minutes"] == 120.0
    with pytest.raises(ValueError, match="train rows"):
        fit(labeled.where("split IS NOT NULL"))
    rows = loaded.transform(labeled.where("split IS NOT NULL")).select(
        "FlightDate", "scheduled_duration_minutes", "scheduled_duration_imputed", "features",
    ).collect()
    by_date = {str(row.FlightDate): row for row in rows}
    for day in ("2023-12-31", "2024-01-01"):
        assert by_date[day].scheduled_duration_minutes == 120.0
        assert by_date[day].scheduled_duration_imputed == 1
    assert by_date["2024-07-01"].scheduled_duration_minutes == 900.0
    assert loaded.parameters["fingerprint"] == before
    assert all(row.features.size == len(loaded.lineage) and all(map(isfinite, row.features)) for row in rows)


def test_scheduled_time_and_calendar(silver, fitted):
    model, _, _ = fitted
    rows = {str(row.FlightDate): row for row in model.transform(silver.where("ml_eligible")).select(
        "FlightDate", *NUMERIC,
    ).collect()}
    for flight, minutes in {"2023-01-01": (0, 1439), "2023-04-03": (59, 720), "2023-12-31": (0, 0)}.items():
        row = rows[flight]
        for phase, expected in zip(("departure", "arrival"), minutes):
            assert row[f"scheduled_{phase}_minutes"] == expected
            assert row[f"{phase}_time_sin"] == pytest.approx(sin(tau * expected / 1440))
            assert row[f"{phase}_time_cos"] == pytest.approx(cos(tau * expected / 1440))
    assert rows["2023-12-31"].day_of_week == 7 and rows["2023-12-31"].is_weekend == 1
    assert rows["2023-04-03"].day_of_week == 1 and rows["2023-04-03"].is_weekend == 0
    assert rows["2023-01-01"].month_sin == 0.0 and rows["2023-01-01"].month_cos == 1.0


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("scheduled_departure_hour", 24, "invalid_departure_time"),
    ("Distance", float("nan"), "invalid_distance"),
    ("Distance", float("inf"), "invalid_distance"),
])
def test_invalid_inference_inputs_are_rejected(labeled, fitted, field, value, reason):
    _, model, _ = fitted
    broken = labeled.limit(1).withColumn(field, F.lit(value))
    train = broken.withColumns({"split": F.lit("train"), "label": F.lit(0.0)})
    with pytest.raises(ValueError, match="no rows"):
        audit_selection(train, {"train": (1, 0)})
    with pytest.raises(SparkRuntimeException, match=reason):
        model.transform(broken).select("features").first()


def test_deterministic_categories_and_reserved_levels(labeled, fitted):
    _, loaded, counts = fitted
    assert loaded.parameters["vocabularies"]["carrier"] == ["AA", "ZZ", "OTHER", "MISSING"]
    assert loaded.parameters["vocabularies"]["route"] == ["JFK→LAX", "OTHER", "MISSING"]
    train = labeled.where("split = 'train'")
    reordered, _ = fit(train.orderBy(F.desc("FlightDate")))
    assert reordered.parameters["fingerprint"] == loaded.parameters["fingerprint"]
    assert sum(row["rows"] for row in counts if row["group"] == "carrier") == 3
    rows = {str(row.FlightDate): row for row in loaded.transform(labeled.where("split = 'validation' OR split = 'test'"))
            .select("FlightDate", "carrier_bucket", "route_bucket", "features").collect()}
    assert rows["2024-01-01"].carrier_bucket == "OTHER"
    assert rows["2024-01-01"].route_bucket == "MISSING"
    assert rows["2024-07-01"].route_bucket == "OTHER"
    index = loaded.parameters["component_order"].index("carrier_one_hot_OTHER")
    assert rows["2024-01-01"].features[index] == 1.0


def test_equal_frequencies_use_lexical_order(labeled, fitted):
    _, model, _ = fitted
    # ZZ occurs first in the source, but AA wins the tie for the first two training rows.
    assert model.parameters["vocabularies"]["carrier"][:2] == ["AA", "ZZ"]


def test_single_inference_without_label_survives_reload(labeled, fitted):
    model, loaded, _ = fitted
    example = labeled.select(*ALLOWLIST).limit(1)
    assert model.transform(example).select("features").first() == loaded.transform(example).select("features").first()
    assert model.parameters["fingerprint"] == loaded.parameters["fingerprint"]


def test_saved_preprocessor_ignores_target_and_actual_flight_fields(silver, fitted):
    _, model, _ = fitted
    original = silver.where("FlightDate = '2023-12-31'").withColumn("label", F.lit(1.0))
    changed_columns = [name for name in silver.columns if name not in ALLOWLIST]
    changed = original.withColumns({name: F.lit(-100) for name in changed_columns + ["label"]})
    before = model.transform(original, include_label=True).select("features", "label").first()
    after = model.transform(changed, include_label=True).select("features", "label").first()
    assert before.label != after.label and before.features == after.features
    assert all(set(row["source_fields"].split(",")) <= set(ALLOWLIST) for row in model.lineage)


def test_gold_readback_and_rerun(spark, labeled, tmp_path):
    eligible = labeled.where("split IS NOT NULL")
    selection = audit_selection(eligible, {"train": (3, 1), "validation": (2, 1), "test": (2, 0)})
    output = tmp_path / "gold"
    result = build_gold(spark, eligible, selection, output, "test-input")
    assert result["receipt"] == verify_existing(output, "test-input")
    with pytest.raises(FileExistsError):
        build_gold(spark, eligible, selection, output, "test-input")
    assert verify_existing(output, "test-input") == result["receipt"]
    assert spark.read.parquet(str(output)).count() == 7
    extra = output / "split=train" / "flight_month=2023-01" / "unexpected.parquet"
    extra.touch()
    with pytest.raises(ValueError, match="Gold inventory differs"):
        verify_existing(output, "test-input")
