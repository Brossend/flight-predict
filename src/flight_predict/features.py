"""Fit train-only parameters and derive prediction-time Spark ML features."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.ml.feature import OneHotEncoder, StringIndexerModel, VectorAssembler
from pyspark.sql import DataFrame, functions as F

from flight_predict.ingestion import _write_json

VERSION = "fp005-v1"
SPLITS = {
    "train": ("2023-01-01", "2023-12-31"),
    "validation": ("2024-01-01", "2024-06-30"),
    "test": ("2024-07-01", "2024-12-31"),
}
TIME_FIELDS = {
    phase: (f"scheduled_{phase}_hour", f"scheduled_{phase}_minute")
    for phase in ("departure", "arrival")
}
DURATION_FIELDS = ("CRSElapsedTime", "scheduled_duration_quality")
CATEGORY_FIELDS = {
    "carrier": ("Reporting_Airline",), "origin": ("Origin",),
    "destination": ("Dest",), "route": ("Origin", "Dest"),
}
CATEGORY_LIMITS = {"carrier": None, "origin": 20, "destination": 20, "route": 30}
ALLOWLIST = (
    "FlightDate", "Distance", *DURATION_FIELDS, *TIME_FIELDS["departure"],
    *TIME_FIELDS["arrival"], "Reporting_Airline", "Origin", "Dest",
)
FILTER_FIELDS = ("ml_eligible", "Cancelled", "Diverted")
TARGET_FIELDS = ("ArrDel15", "ArrDelay")
SCORE_COLUMNS = ("FlightDate", "Reporting_Airline", "Origin", "Dest")
RESERVED = ("OTHER", "MISSING")
NUMERIC_SOURCES = {
    "month_of_year": (("FlightDate",), "Calendar month 1–12", False),
    "day_of_month": (("FlightDate",), "Calendar day 1–31", False),
    "day_of_week": (("FlightDate",), "ISO weekday, Monday=1 (BTS)", False),
    "is_weekend": (("FlightDate",), "Saturday or Sunday", False),
    "month_sin": (("FlightDate",), "sin(2π × (month-1) / 12)", False),
    "month_cos": (("FlightDate",), "cos(2π × (month-1) / 12)", False),
    "weekday_sin": (("FlightDate",), "sin(2π × (weekday-1) / 7)", False),
    "weekday_cos": (("FlightDate",), "cos(2π × (weekday-1) / 7)", False),
    "scheduled_departure_minutes": (TIME_FIELDS["departure"], "60 × hour + minute", False),
    "scheduled_arrival_minutes": (TIME_FIELDS["arrival"], "60 × hour + minute", False),
    "departure_time_sin": (TIME_FIELDS["departure"], "sin(2π × minutes / 1440)", False),
    "departure_time_cos": (TIME_FIELDS["departure"], "cos(2π × minutes / 1440)", False),
    "arrival_time_sin": (TIME_FIELDS["arrival"], "sin(2π × minutes / 1440)", False),
    "arrival_time_cos": (TIME_FIELDS["arrival"], "cos(2π × minutes / 1440)", False),
    "distance_miles": (("Distance",), "Positive finite distance in miles", False),
    "scheduled_duration_minutes": (DURATION_FIELDS, "Valid duration or exact train median", True),
    "scheduled_duration_imputed": (DURATION_FIELDS, "1 when duration is missing or invalid", False),
}
NUMERIC = tuple(NUMERIC_SOURCES)
RULES = {
    "training_period": SPLITS["train"], "numeric_order": NUMERIC,
    "category_order": tuple(CATEGORY_FIELDS), "category_limits": CATEGORY_LIMITS,
    "category_sort": "count descending, code ascending; then OTHER, MISSING",
    "other": "nonblank unknown or outside train vocabulary; reserved literal codes map to OTHER",
    "missing": "null or blank; route is missing when either airport is missing",
    "one_hot": "one dimension per category including OTHER and MISSING; no dropped level",
    "invalid_distance_or_time": "exclude from Gold with reason; reject during inference",
    "duration": "finite, 0 < minutes <= 1440 and Silver quality valid; otherwise exact train median",
    "time": "local minutes in [0,1439]; Silver represents HHMM 2400 as 00:00",
    "calendar": "ISO weekday; zero-based phase offsets for cycles of 12 months and 7 days",
    "scaling": "none",
}


def fingerprint(value: dict) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def finite(column):
    return column.isNotNull() & ~F.isnan(column) & (F.abs(column) < float("inf"))


def eligible_condition():
    return F.coalesce((F.col("Cancelled") == 0) & (F.col("Diverted") == 0)
                      & F.col("ArrDel15").isin(0, 1), F.lit(False))


def labeled_flights(silver: DataFrame) -> DataFrame:
    """Filter supervised records and attach the double label before any fit."""
    date = F.col("FlightDate")
    split = F.when(date.between(*SPLITS["train"]), "train").when(
        date.between(*SPLITS["validation"]), "validation"
    ).when(date.between(*SPLITS["test"]), "test")
    return silver.where(F.col("ml_eligible") & eligible_condition()).select(
        *ALLOWLIST, F.col("ArrDel15").cast("double").alias("label"), split.alias("split"),
    )


def _minutes(phase: str):
    hour, minute = map(F.col, TIME_FIELDS[phase])
    return F.when(hour.between(0, 23) & minute.between(0, 59), hour * 60 + minute)


def exclusion_reason():
    distance = F.col("Distance")
    return (F.when(F.col("FlightDate").isNull(), "missing_date")
            .when(~(finite(distance) & (distance > 0)), "invalid_distance")
            .when(_minutes("departure").isNull(), "invalid_departure_time")
            .when(_minutes("arrival").isNull(), "invalid_arrival_time"))


def _valid_duration():
    duration = F.col("CRSElapsedTime")
    return F.when((F.col("scheduled_duration_quality") == "valid") & finite(duration)
                  & (duration > 0) & (duration <= 1440), duration.cast("double"))


def _code(name: str):
    value = F.trim(F.col(name))
    return F.when(F.length(value) > 0, value)


def _categories() -> dict:
    origin, destination = _code("Origin"), _code("Dest")
    return {"carrier": _code("Reporting_Airline"), "origin": origin, "destination": destination,
            "route": F.concat(origin, F.lit("→"), destination)}


def _bucket(value, vocabulary):
    return F.when(value.isNull(), "MISSING").when(value.isin(*vocabulary[:-2]), value).otherwise("OTHER")


def _cycle(name: str, value, period: int, offset: int = 0) -> tuple:
    angle = (value - offset) * (math.tau / period)
    return F.sin(angle).alias(f"{name}_sin"), F.cos(angle).alias(f"{name}_cos")


def _derive(inputs: DataFrame, median: float, vocabularies: dict, carry: tuple = ()) -> DataFrame:
    date = F.col("FlightDate")
    month, weekday = F.month(date), F.weekday(date) + 1
    departure, arrival = _minutes("departure"), _minutes("arrival")
    duration = _valid_duration()
    return inputs.select(
        *SCORE_COLUMNS, *carry, month.alias("month_of_year"), F.dayofmonth(date).alias("day_of_month"),
        weekday.alias("day_of_week"), (weekday >= 6).cast("int").alias("is_weekend"),
        *_cycle("month", month, 12, 1), *_cycle("weekday", weekday, 7, 1),
        departure.alias("scheduled_departure_minutes"), arrival.alias("scheduled_arrival_minutes"),
        *_cycle("departure_time", departure, 1440), *_cycle("arrival_time", arrival, 1440),
        F.col("Distance").cast("double").alias("distance_miles"),
        F.coalesce(duration, F.lit(median)).alias("scheduled_duration_minutes"),
        duration.isNull().cast("int").alias("scheduled_duration_imputed"),
        *(_bucket(value, vocabularies[name]).alias(f"{name}_bucket") for name, value in _categories().items()),
    )


def _lineage(vocabularies: dict) -> list[dict]:
    rows = [
        {"component": name, "source_fields": ",".join(sources), "transformation": rule,
         "type": "numeric", "available_at_prediction": True, "fit_on_train": fitted}
        for name, (sources, rule, fitted) in NUMERIC_SOURCES.items()
    ]
    for name, sources in CATEGORY_FIELDS.items():
        rows.extend(
            {"component": f"{name}_one_hot_{code}", "source_fields": ",".join(sources),
             "transformation": f"Train vocabulary, bucket = {code}", "type": "binary",
             "available_at_prediction": True, "fit_on_train": True}
            for code in vocabularies[name]
        )
    return [{"index": index, **row} for index, row in enumerate(rows)]


@dataclass(frozen=True)
class Preprocessor:
    parameters: dict
    pipeline: PipelineModel

    @property
    def lineage(self) -> list[dict]:
        return _lineage(self.parameters["vocabularies"])

    def transform(self, inputs: DataFrame, *, include_label: bool = False) -> DataFrame:
        """Transform only allowlisted fields. A supervised caller may carry label through unchanged."""
        invalid = exclusion_reason()
        carry = ("label",) if include_label else ()
        checked = inputs.select(*ALLOWLIST, *carry)
        # Attach the validation to an input of the assembler so a feature read cannot bypass it.
        checked = checked.withColumn(
            "Distance", F.when(invalid.isNotNull(), F.raise_error(invalid)).otherwise(F.col("Distance")),
        )
        derived = _derive(checked, self.parameters["duration_median_minutes"],
                          self.parameters["vocabularies"], carry)
        return self.pipeline.transform(derived)

    def save(self, path: Path) -> None:
        path.mkdir()
        self.pipeline.save(str(path / "pipeline"))
        _write_json(path / "parameters.json", self.parameters)

    @classmethod
    def load(cls, path: Path) -> "Preprocessor":
        parameters = json.loads((path / "parameters.json").read_text(encoding="utf-8"))
        digest = parameters.pop("fingerprint")
        if parameters["version"] != VERSION or fingerprint(parameters) != digest:
            raise ValueError("Preprocessor version or parameter fingerprint differs")
        return cls({**parameters, "fingerprint": digest}, PipelineModel.load(str(path / "pipeline")))


def fit(training: DataFrame) -> tuple[Preprocessor, list[dict]]:
    """Fit on accepted 2023 inputs. Only bounded frequency tables reach the driver."""
    date = F.col("FlightDate")
    inputs = training.select(*ALLOWLIST)
    if inputs.where(date.isNull() | ~date.between(*SPLITS["train"]) | exclusion_reason().isNotNull()).limit(1).count():
        raise ValueError("Fit requires valid train rows exclusively")
    median = inputs.agg(F.median(_valid_duration())).first()[0]
    if median is None:
        raise ValueError("Train contains no valid duration for fit")

    vocabularies, statistics = {}, []
    for name, category in _categories().items():
        counts = inputs.select(category.alias("code")).groupBy("code").count()
        totals = counts.agg(F.sum("count"), F.sum(F.when(F.col("code").isNull(), F.col("count")).otherwise(0))).first()
        ordered = counts.where(F.col("code").isNotNull() & ~F.col("code").isin(*RESERVED)).orderBy(
            F.desc("count"), F.asc("code"),
        )
        limit = CATEGORY_LIMITS[name]
        selected = ordered.limit(limit or 256).collect()
        if limit is None and len(selected) == 256:
            raise ValueError("Unexpectedly large airline vocabulary")
        vocabularies[name] = [row.code for row in selected] + list(RESERVED)
        frequencies = [(row.code, row["count"]) for row in selected]
        frequencies += [("OTHER", totals[0] - totals[1] - sum(count for _, count in frequencies)),
                        ("MISSING", totals[1])]
        statistics.extend({"split": "train", "group": name, "category": code, "rows": count,
                           "share": count / totals[0]} for code, count in frequencies)

    # The explicit indexer metadata includes reserved levels even when they are absent in train.
    buckets = [f"{name}_bucket" for name in CATEGORY_FIELDS]
    indices = [f"{name}_index" for name in CATEGORY_FIELDS]
    encoded = [f"{name}_one_hot" for name in CATEGORY_FIELDS]
    indexers = [StringIndexerModel.from_labels(labels, inputCol=bucket, outputCol=index, handleInvalid="error")
                for labels, bucket, index in zip(vocabularies.values(), buckets, indices)]
    # OHE takes category sizes from the indexer metadata. The fit needs no scan of feature rows.
    domain = inputs.sparkSession.createDataFrame([], ",".join(f"{name} string" for name in buckets))
    for indexer in indexers:
        domain = indexer.transform(domain)
    encoder = OneHotEncoder(inputCols=indices, outputCols=encoded, dropLast=False).fit(domain)
    assembler = VectorAssembler(inputCols=[*NUMERIC, *encoded], outputCol="features", handleInvalid="error")
    pipeline = PipelineModel(stages=[*indexers, encoder, assembler])
    params = {"version": VERSION, "input_allowlist": ALLOWLIST, "rules": RULES,
              "duration_median_minutes": median, "vocabularies": vocabularies,
              "assembler_inputs": assembler.getInputCols(),
              "component_order": [row["component"] for row in _lineage(vocabularies)]}
    return Preprocessor({**params, "fingerprint": fingerprint(params)}, pipeline), statistics
