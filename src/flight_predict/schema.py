"""Versioned BTS-to-Silver schema and Spark SQL normalization rules."""

from dataclasses import dataclass

from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import (
    BooleanType, DataType, DateType, DoubleType, IntegerType, MapType, StringType,
    StructField, StructType,
)

from flight_predict.eda_quality import HHMM_FIELDS, field_type, missing, scheduled_hour, valid_hhmm

SCHEMA_VERSION = "fp004-v1"
BTS_COLUMNS = tuple("""
Year Quarter Month DayofMonth DayOfWeek FlightDate Reporting_Airline DOT_ID_Reporting_Airline
IATA_CODE_Reporting_Airline Tail_Number Flight_Number_Reporting_Airline OriginAirportID
OriginAirportSeqID OriginCityMarketID Origin OriginCityName OriginState OriginStateFips OriginStateName
OriginWac DestAirportID DestAirportSeqID DestCityMarketID Dest DestCityName DestState DestStateFips
DestStateName DestWac CRSDepTime DepTime DepDelay DepDelayMinutes DepDel15 DepartureDelayGroups
DepTimeBlk TaxiOut WheelsOff WheelsOn TaxiIn CRSArrTime ArrTime ArrDelay ArrDelayMinutes ArrDel15
ArrivalDelayGroups ArrTimeBlk Cancelled CancellationCode Diverted CRSElapsedTime ActualElapsedTime
AirTime Flights Distance DistanceGroup CarrierDelay WeatherDelay NASDelay SecurityDelay LateAircraftDelay
FirstDepTime TotalAddGTime LongestAddGTime DivAirportLandings DivReachedDest DivActualElapsedTime
DivArrDelay DivDistance Div1Airport Div1AirportID Div1AirportSeqID Div1WheelsOn Div1TotalGTime
Div1LongestGTime Div1WheelsOff Div1TailNum Div2Airport Div2AirportID Div2AirportSeqID Div2WheelsOn
Div2TotalGTime Div2LongestGTime Div2WheelsOff Div2TailNum Div3Airport Div3AirportID Div3AirportSeqID
Div3WheelsOn Div3TotalGTime Div3LongestGTime Div3WheelsOff Div3TailNum Div4Airport Div4AirportID
Div4AirportSeqID Div4WheelsOn Div4TotalGTime Div4LongestGTime Div4WheelsOff Div4TailNum Div5Airport
Div5AirportID Div5AirportSeqID Div5WheelsOn Div5TotalGTime Div5LongestGTime Div5WheelsOff Div5TailNum
""".split())
PARTITIONS = {"Year": "year", "Month": "month"}
TRAILER = "_trailing_empty"
IDENTIFIERS = {
    "DOT_ID_Reporting_Airline", "Flight_Number_Reporting_Airline",
    *(f"{point}{kind}" for point in ("Origin", "Dest")
      for kind in ("AirportID", "AirportSeqID", "CityMarketID", "StateFips", "Wac")),
    *(f"Div{index}{kind}" for index in range(1, 6) for kind in ("AirportID", "AirportSeqID")),
}
MEASURES_IN_MINUTES = {
    "TaxiOut", "TaxiIn", "AirTime", "CRSElapsedTime", "ActualElapsedTime", "DivActualElapsedTime",
    "TotalAddGTime", "LongestAddGTime", "ArrDelay", "ArrDelayMinutes", "DepDelay", "DepDelayMinutes",
    "DivArrDelay", "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
    *(f"Div{index}{kind}" for index in range(1, 6) for kind in ("TotalGTime", "LongestGTime")),
}


@dataclass(frozen=True)
class Field:
    source: str
    name: str
    data_type: DataType
    nullable: bool
    rule: str
    purpose: str
    unit: str = ""

    def as_record(self) -> dict:
        return {
            "source": self.source, "name": self.name, "spark_sql_type": self.data_type.simpleString(),
            "nullable": self.nullable, "conversion": self.rule, "purpose": self.purpose, "unit": self.unit,
        }


def _bts_field(name: str) -> Field:
    kind = field_type(name)
    if name in IDENTIFIERS:
        return Field(name, name, StringType(), True, "Исходный текст, пробельное значение → null",
                     "Идентификатор BTS. Сохраняет ведущие нули")
    if kind == "HHMM":
        return Field(name, name, StringType(), True, "Исходный текст HHMM, пробельное значение → null",
                     "Исходное локальное время для аудита", "HHMM")
    if kind == "date":
        return Field(name, name, DateType(), False, "Дата ISO yyyy-MM-dd, ошибки в conversion_errors",
                     "Исходная дата рейса")
    if kind == "binary":
        purpose = "Целевая переменная задержки ≥15 минут" if name == "ArrDel15" else "Индикатор BTS"
        return Field(name, name, IntegerType(), True, "Точное целое 0/1, ошибки в conversion_errors", purpose)
    if kind == "integer":
        return Field(name, PARTITIONS.get(name, name), IntegerType(), name not in PARTITIONS,
                     "Точное INT32, допускается дробная запись с нулевой дробной частью",
                     "Календарь рейса" if name in {"Year", "Quarter", "Month", "DayofMonth", "DayOfWeek"}
                     else "Числовая категория или счётчик BTS")
    if kind == "decimal":
        unit = "мин" if name in MEASURES_IN_MINUTES else "мили" if name in {"Distance", "DivDistance"} else "рейсы"
        return Field(name, name, DoubleType(), True, "Конечное десятичное значение, знак сохраняется",
                     "Числовое измерение BTS", unit)
    return Field(name, name, StringType(), True, "Исходный текст, пробельное значение → null",
                 "Код категории или текстовое поле BTS")


SOURCE_FIELDS = tuple(_bts_field(name) for name in BTS_COLUMNS)
TECHNICAL_FIELDS = (
    *(Field(f"CRS{raw}Time", f"scheduled_{phase}_{part}", IntegerType(), True,
            "HHMM → компонента, 2400 → 0, некорректное время → null",
            "Нормализованное местное плановое время", "ч" if part == "hour" else "мин")
      for phase, raw in (("departure", "Dep"), ("arrival", "Arr")) for part in ("hour", "minute")),
    *(Field(f"CRS{raw}Time", f"scheduled_{phase}_{flag}", BooleanType(), False,
            rule, "Флаг качества или обозначения полночи")
      for phase, raw in (("departure", "Dep"), ("arrival", "Arr"))
      for flag, rule in (("is_2400", "Исходный HHMM равен 2400"),
                         ("invalid", "Непустое значение вне допустимого HHMM"))),
    Field("CRSElapsedTime", "scheduled_duration_quality", StringType(), False,
          "missing, invalid, nonpositive, over_24h или valid", "Флаг качества плановой длительности"),
    Field("Cancelled,Diverted,ArrDel15", "ml_eligible", BooleanType(), False,
          "Cancelled=0, Diverted=0 и ArrDel15 в {0,1}", "Фильтр обучения, исключён из признаков"),
    Field("", "conversion_errors", MapType(StringType(), StringType(), False), False,
          "Имя поля → исходное непустое значение, не поддавшееся типизации", "Аудит ошибок преобразования"),
)
SILVER_FIELDS = (*SOURCE_FIELDS, *TECHNICAL_FIELDS)
SILVER_SCHEMA = StructType([StructField(field.name, field.data_type, field.nullable) for field in SILVER_FIELDS])
RAW_SCHEMA = StructType([StructField(name, StringType()) for name in (*BTS_COLUMNS, TRAILER)])


def _typed_value(field: Field):
    source = F.col(field.source)
    trimmed = F.trim(source)
    if isinstance(field.data_type, StringType):
        return F.when(~missing(source), source)
    if isinstance(field.data_type, DateType):
        return F.when(trimmed.rlike(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"), trimmed.try_cast("date"))
    if isinstance(field.data_type, IntegerType):
        integral = trimmed.rlike(r"^[+-]?[0-9]+(?:\.0+)?$")
        integer = F.when(integral, F.regexp_replace(trimmed, r"\.0+$", "").try_cast("int"))
        if field_type(field.source) == "binary":
            return F.when(integer.isin(0, 1), integer)
        return integer
    parsed = trimmed.try_cast("double")
    return F.when(trimmed.rlike(r"^[+-]?[0-9]+(?:\.[0-9]+)?$") & (F.abs(parsed) != float("inf")), parsed)


def normalize_flights(raw: DataFrame) -> DataFrame:
    """Keep one Silver row per BTS row, with the original values of failed casts."""
    typed = raw.select(
        "*",
        *(_typed_value(field).alias(f"_typed_{field.name}") for field in SOURCE_FIELDS
          if not isinstance(field.data_type, StringType)),
    )
    converted = {
        field.name: F.col(f"_typed_{field.name}") if not isinstance(field.data_type, StringType)
        else _typed_value(field)
        for field in SOURCE_FIELDS
    }
    errors = F.array(*(
        F.when(~missing(F.col(field.source)) & converted[field.name].isNull(),
               F.struct(F.lit(field.source).alias("key"), F.col(field.source).alias("value")))
        for field in SOURCE_FIELDS if not isinstance(field.data_type, StringType)
    ))
    time_columns, time_flags = [], []
    for phase, field in (("departure", "CRSDepTime"), ("arrival", "CRSArrTime")):
        original = F.col(field)
        hhmm = F.trim(original).try_cast("int")
        time_columns.extend([
            scheduled_hour(original).alias(f"scheduled_{phase}_hour"),
            F.when(valid_hhmm(original), hhmm % 100).alias(f"scheduled_{phase}_minute"),
        ])
        time_flags.extend([
            F.coalesce(F.trim(original) == "2400", F.lit(False)).alias(f"scheduled_{phase}_is_2400"),
            (~missing(original) & ~F.coalesce(valid_hhmm(original), F.lit(False))).alias(f"scheduled_{phase}_invalid"),
        ])
    duration = converted["CRSElapsedTime"]
    quality = (
        F.when(missing(F.col("CRSElapsedTime")), "missing")
        .when(duration.isNull(), "invalid").when(duration <= 0, "nonpositive")
        .when(duration > 1440, "over_24h").otherwise("valid")
    )
    eligibility = F.coalesce(
        (converted["Cancelled"] == 0) & (converted["Diverted"] == 0) & converted["ArrDel15"].isin(0, 1),
        F.lit(False),
    )
    return typed.select(
        *(converted[field.name].alias(field.name) for field in SOURCE_FIELDS),
        *time_columns, *time_flags, quality.alias("scheduled_duration_quality"), eligibility.alias("ml_eligible"),
        F.map_from_entries(F.filter(errors, lambda entry: entry.isNotNull())).alias("conversion_errors"),
    )
