"""Spark checks for the raw BTS CSV and pre-departure analysis population."""

from pyspark.sql import Column, DataFrame, functions as F
from pyspark.sql.types import StringType, StructField, StructType

KEY_COLUMNS = ("FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime")
HHMM_FIELDS = (
    "CRSDepTime", "CRSArrTime", "DepTime", "ArrTime", "WheelsOff", "WheelsOn",
    "FirstDepTime", *(f"Div{i}{field}" for i in range(1, 6) for field in ("WheelsOn", "WheelsOff")),
)
DIVERSION_AIRPORT_CODES = {f"Div{i}{field}" for i in range(1, 6) for field in ("Airport", "TailNum")}
TEXT_FIELDS = {
    "Reporting_Airline", "IATA_CODE_Reporting_Airline", "Tail_Number", "Origin",
    "OriginCityName", "OriginState", "OriginStateName", "Dest", "DestCityName", "DestState",
    "DestStateName", "DepTimeBlk", "ArrTimeBlk", "CancellationCode", *DIVERSION_AIRPORT_CODES,
}
BINARY_FIELDS = {"DepDel15", "ArrDel15", "Cancelled", "Diverted", "DivReachedDest"}
INTEGER_FIELDS = {
    "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "DOT_ID_Reporting_Airline",
    "Flight_Number_Reporting_Airline", "DepartureDelayGroups", "ArrivalDelayGroups", "DistanceGroup",
    "DivAirportLandings",
    *(f"{point}{field}" for point in ("Origin", "Dest") for field in
      ("AirportID", "AirportSeqID", "CityMarketID", "StateFips", "Wac")),
    *(f"Div{i}{field}" for i in range(1, 6) for field in ("AirportID", "AirportSeqID")),
}
CAUSE_FIELDS = {"CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"}
QUANTILES = [0.01, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
HISTOGRAM_START, HISTOGRAM_END, HISTOGRAM_WIDTH = -60, 300, 15


def divide(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def count_if(condition: Column) -> Column:
    return F.count(F.when(condition, 1))


def missing(column: Column) -> Column:
    return column.isNull() | (F.trim(column) == "")


def number(column: Column) -> Column:
    return column.try_cast("double")


def valid_hhmm(column: Column) -> Column:
    value = F.trim(column)
    parsed = value.try_cast("int")
    return value.rlike(r"^[0-9]{1,4}$") & (
        (parsed == 2400) | ((parsed.between(0, 2359)) & (parsed % 100 < 60))
    )


def scheduled_hour(column: Column) -> Column:
    parsed = F.trim(column).try_cast("int")
    return F.when(valid_hhmm(column), F.floor(parsed / 100).cast("int") % 24)


def eligible() -> Column:
    return (F.col("cancelled") == 0) & (F.col("diverted") == 0) & F.col("target").isin(0, 1)


def split_name(month: Column) -> Column:
    return (
        F.when(month.between("2023-01", "2023-12"), "train")
        .when(month.between("2024-01", "2024-06"), "validation")
        .when(month.between("2024-07", "2024-12"), "test")
    )


def field_type(field: str) -> str:
    if field in TEXT_FIELDS:
        return "string"
    if field == "FlightDate":
        return "date"
    if field in HHMM_FIELDS:
        return "HHMM"
    if field in BINARY_FIELDS:
        return "binary"
    if field in INTEGER_FIELDS:
        return "integer"
    return "decimal"


def invalid_value(field: str, column: Column) -> Column:
    expected = field_type(field)
    if expected == "string":
        return F.lit(False)
    if expected == "date":
        valid = column.rlike(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$") & column.try_cast("date").isNotNull()
    elif expected == "HHMM":
        valid = valid_hhmm(column)
    elif expected == "binary":
        valid = number(column).isin(0, 1)
    elif expected == "integer":
        valid = column.rlike(r"^[+-]?[0-9]+(?:\.0+)?$")
    else:
        valid = column.rlike(r"^[+-]?[0-9]+(?:\.[0-9]+)?$")
    return ~missing(column) & ~F.coalesce(valid, F.lit(False))


def structural_rule(field: str) -> tuple[str | None, Column]:
    cancelled = number(F.col("Cancelled")) == 1
    diverted = number(F.col("Diverted")) == 1
    if field == "CancellationCode":
        return "рейс не отменён", number(F.col("Cancelled")) == 0
    if field in {"ArrDelay", "ArrDel15", "ArrDelayMinutes", "ArrivalDelayGroups", "ActualElapsedTime"}:
        return "рейс отменён или перенаправлен", cancelled | diverted
    if field in CAUSE_FIELDS:
        return "нет задержки от 15 минут либо рейс отменён или перенаправлен", (
            (number(F.col("ArrDel15")) == 0) | cancelled | diverted
        )
    if field.startswith("Div"):
        if field in {"Diverted", "DivAirportLandings"}:
            return None, F.lit(False)
        if len(field) > 3 and field[3] in "12345":
            index = int(field[3])
            return f"нет перенаправления или меньше {index} посадок при перенаправлении", (
                (number(F.col("Diverted")) == 0) | (number(F.col("DivAirportLandings")) < index)
            )
        return "рейс не перенаправлен", number(F.col("Diverted")) == 0
    return None, F.lit(False)


def quality_aggregates(columns: list[str], month: str) -> list[Column]:
    result = []
    for field in columns:
        column = F.col(field)
        absent = missing(column)
        rule, condition = structural_rule(field)
        result.append(count_if(absent).alias(f"missing_{field}"))
        if field_type(field) != "string":
            result.append(count_if(invalid_value(field, column)).alias(f"invalid_{field}"))
        if rule is not None:
            result.append(count_if(absent & condition).alias(f"structural_{field}"))

    date = F.col("FlightDate").try_cast("date")
    delay, target, distance, duration = (
        number(F.col(field)) for field in ("ArrDelay", "ArrDel15", "Distance", "CRSElapsedTime")
    )
    in_month = F.date_format(date, "yyyy-MM") == month
    calendar_match = (
        in_month
        & (F.year(date) == number(F.col("Year")))
        & (F.month(date) == number(F.col("Month")))
        & (F.dayofmonth(date) == number(F.col("DayofMonth")))
        & (F.weekday(date) + 1 == number(F.col("DayOfWeek")))
        & (F.quarter(date) == number(F.col("Quarter")))
    )
    key_incomplete = F.lit(False)
    for field in KEY_COLUMNS:
        key_incomplete = key_incomplete | missing(F.col(field))
    result.extend([
        F.count("*").alias("rows"),
        F.min(date).alias("first_date"),
        F.max(date).alias("last_date"),
        count_if(~F.coalesce(in_month, F.lit(False))).alias("records_outside_month"),
        count_if(~F.coalesce(calendar_match, F.lit(False))).alias("bad_calendar"),
        count_if(F.trim(F.col("CRSDepTime")) == "2400").alias("departure_2400"),
        count_if(F.trim(F.col("CRSArrTime")) == "2400").alias("arrival_2400"),
        count_if(distance < 0).alias("negative_distance"),
        count_if(distance == 0).alias("zero_distance"),
        count_if(duration <= 0).alias("nonpositive_duration"),
        count_if(duration > 1440).alias("duration_over_24h"),
        F.min(duration).alias("min_duration"),
        F.max(duration).alias("max_duration"),
        count_if(
            F.col("ArrDelay").isNotNull() & target.isin(0, 1)
            & (target != (delay >= 15).cast("int"))
        ).alias("target_threshold_mismatches"),
        count_if(missing(F.col("ArrDelay")) != missing(F.col("ArrDel15"))).alias("target_delay_unpaired"),
        count_if(key_incomplete).alias("incomplete_candidate_key"),
    ])
    return result


def raw_schema(columns: list[str]) -> StructType:
    return StructType([StructField(column or "_trailing_empty", StringType()) for column in columns])


def canonical_row(columns: list[str]) -> Column:
    return F.to_json(F.array(*(F.col(column) for column in columns)), {"ignoreNullFields": "false"})


def row_digest(row: Column) -> Column:
    return F.unhex(F.sha2(row, 256))


def profile_projection(raw: DataFrame, columns: list[str]) -> DataFrame:
    date = F.col("FlightDate").try_cast("date")
    delay = number(F.col("ArrDelay"))
    return raw.select(
        date.alias("flight_date"), (F.weekday(date) + 1).alias("weekday"),
        *(F.when(~missing(F.col(field)), F.col(field)).alias(alias) for field, alias in (
            ("Reporting_Airline", "airline"), ("Origin", "origin"), ("Dest", "dest"),
            ("Flight_Number_Reporting_Airline", "flight_number"), ("CRSDepTime", "scheduled_departure"),
        )),
        scheduled_hour(F.col("CRSDepTime")).alias("departure_hour"),
        F.when(~F.isnan(delay) & (F.abs(delay) != float("inf")), delay).alias("arr_delay"),
        number(F.col("ArrDel15")).alias("target"), missing(F.col("ArrDel15")).alias("target_missing"),
        number(F.col("Cancelled")).alias("cancelled"), number(F.col("Diverted")).alias("diverted"),
        number(F.col("Distance")).alias("distance"),
        row_digest(canonical_row(columns)).alias("row_hash"),
    )
