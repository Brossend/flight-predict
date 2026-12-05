"""Write and load compact FP-003 results shared by the CLI and notebook."""

import csv
import json
from pathlib import Path

from flight_predict.eda_quality import CAUSE_FIELDS, divide, field_type

SCHEDULED = {
    "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate", "Reporting_Airline",
    "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
    "DistanceGroup", "DepTimeBlk", "ArrTimeBlk",
}
QC = {"Cancelled", "Diverted", "Flights", "CancellationCode"}
IDENTIFIERS = {"IATA_CODE_Reporting_Airline", "DOT_ID_Reporting_Airline", "Flight_Number_Reporting_Airline"}
POST_OUTCOME = {
    "DepTime", "DepDelay", "DepDelayMinutes", "DepDel15", "DepartureDelayGroups", "TaxiOut", "WheelsOff",
    "WheelsOn", "TaxiIn", "ArrTime", "ArrDelay", "ArrDelayMinutes", "ArrivalDelayGroups",
    "ActualElapsedTime", "AirTime", "FirstDepTime", "TotalAddGTime", "LongestAddGTime", *CAUSE_FIELDS,
}


def feature_inventory(columns: list[str]) -> list[dict]:
    records = []
    for column in columns:
        if column in SCHEDULED:
            category, reason = "known_before_departure", "Опубликованное расписание, календарь или характеристики маршрута"
        elif column == "ArrDel15":
            category, reason = "target", "Индикатор фактической задержки прибытия от 15 минут"
        elif column in QC:
            category, reason = "filter_or_quality", "Итоговый статус или служебное поле для отбора и контроля"
        elif column in POST_OUTCOME or column.startswith("Div"):
            category, reason = "post_outcome", "Значение зависит от фактического выполнения рейса"
        elif column in IDENTIFIERS or column.startswith(("Origin", "Dest")):
            category, reason = "identifier_or_metadata", "Идентификатор или справочный дубль, доступность сверять на дату прогноза"
        else:
            category, reason = "availability_uncertain", "Фактический борт может отличаться от назначенного до вылета"
        records.append({"column": column, "expected_type": field_type(column), "classification": category,
                        "reason": reason})
    return records


def write_results(output: Path, summary: dict, duplicates: dict, tables: dict[str, list[dict]]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for filename, payload in (("summary", summary), ("duplicate_analysis", duplicates)):
        (output / f"{filename}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    for filename, rows in tables.items():
        _write_csv(output / f"{filename}.csv", rows)
    if "monthly_statistics" in tables:
        write_yearly_class_distribution(output, tables["monthly_statistics"])


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No aggregate rows to export for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_yearly_class_distribution(output: Path, monthly: list[dict]) -> None:
    fields = ("source_rows", "negative", "positive", "missing_target", "invalid_target", "flights", "delayed")
    totals = {}
    for row in monthly:
        year = row["month"][:4]
        counts = totals.setdefault(year, dict.fromkeys(fields, 0))
        for field in fields:
            counts[field] += int(row[field])
    _write_csv(output / "yearly_class_distribution.csv", [
        {"year": year, **counts,
         "raw_known_delay_rate": divide(counts["positive"], counts["positive"] + counts["negative"]),
         "eligible_delay_rate": divide(counts["delayed"], counts["flights"])}
        for year, counts in sorted(totals.items())
    ])


def load_results(output: Path) -> tuple[dict, dict[str, list[dict]]]:
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    tables = {}
    for path in sorted(output.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            tables[path.stem] = list(csv.DictReader(stream))
    return summary, tables
