"""Streaming integrity and schema checks for a BTS monthly archive."""

import csv
import io
import math
import stat
from datetime import date
from pathlib import Path, PureWindowsPath
from zipfile import ZipFile, ZipInfo

REQUIRED_FIELDS = (
    "Year", "Month", "DayofMonth", "DayOfWeek", "FlightDate", "Reporting_Airline",
    "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
    "ArrDelay", "ArrDel15", "Cancelled", "Diverted",
)
MAX_EXPANDED_BYTES = 2 * 1024**3


def _csv_member(archive: ZipFile) -> ZipInfo:
    members = archive.infolist()
    seen = set()
    for member in members:
        name = member.orig_filename
        mode = stat.S_IFMT(member.external_attr >> 16)
        if (
            not name or name in {".", ".."} or name.endswith((".", " "))
            or any(character in name for character in "/\\:\x00")
            or PureWindowsPath(name).is_reserved()
            or member.is_dir() or mode not in {0, stat.S_IFREG}
            or name.casefold() in seen or member.flag_bits & 1
        ):
            raise ValueError(f"Unsafe ZIP member: {name!r}")
        seen.add(name.casefold())

    if sum(member.file_size for member in members) > MAX_EXPANDED_BYTES:
        raise ValueError("ZIP exceeds the expanded size limit")
    csv_members = [member for member in members if member.filename.lower().endswith(".csv")]
    if len(csv_members) != 1:
        raise ValueError("Expected one CSV per monthly ZIP")
    return csv_members[0]


def _inspect_csv(stream: io.TextIOBase, month: str) -> dict:
    reader = csv.reader(stream, delimiter=",", strict=True)
    columns = next(reader, [])
    trailing_empty = bool(columns and columns[-1] == "")
    named_columns = columns[:-1] if trailing_empty else columns
    missing = set(REQUIRED_FIELDS) - set(named_columns)
    if missing or "" in named_columns or len(named_columns) != len(set(named_columns)):
        raise ValueError(f"Invalid CSV header, missing fields: {sorted(missing)}")

    indexes = {field: columns.index(field) for field in REQUIRED_FIELDS}
    year_index, month_index, day_index, weekday_index, date_index = (
        indexes[field] for field in REQUIRED_FIELDS[:5]
    )
    delay_index, target_index = indexes["ArrDelay"], indexes["ArrDel15"]
    dates = {}
    rows = target_positive = target_missing = 0
    expected_year, expected_month = (int(part) for part in month.split("-"))
    for rows, row in enumerate(reader, 1):
        if len(row) != len(columns) or (trailing_empty and row[-1] != ""):
            raise ValueError(f"Record {rows}: width or trailing field differs from header")
        date_text = row[date_index]
        if date_text not in dates:
            flight_date = date.fromisoformat(date_text)
            if (flight_date.year, flight_date.month) != (expected_year, expected_month):
                raise ValueError(f"Record {rows}: FlightDate is outside {month}")
            dates[date_text] = flight_date
        flight_date = dates[date_text]
        if (
            (int(row[year_index]), int(row[month_index]), int(row[day_index]))
            != (flight_date.year, flight_date.month, flight_date.day)
            or int(row[weekday_index]) != flight_date.isoweekday()
        ):
            raise ValueError(f"Record {rows}: calendar fields disagree with FlightDate")

        delay, target = row[delay_index], row[target_index]
        if delay == target == "":
            target_missing += 1
            continue
        delay_value, target_value = float(delay), float(target)
        if not math.isfinite(delay_value) or target_value != int(delay_value >= 15):
            raise ValueError(f"Record {rows}: ArrDel15 disagrees with ArrDelay")
        target_positive += int(target_value)

    if rows == 0:
        raise ValueError("CSV contains no records")
    return {
        "columns": columns, "rows": rows, "delimiter": ",",
        "first_flight_date": min(dates.values()).isoformat(),
        "last_flight_date": max(dates.values()).isoformat(),
        "target_positive_rows": target_positive, "target_missing_rows": target_missing,
    }


def inspect_archive(path: Path, month: str) -> dict:
    # Read each member to EOF so zipfile verifies its CRC. No member is extracted.
    with ZipFile(path) as archive:
        member = _csv_member(archive)
        with archive.open(member) as raw:
            encoding = "utf-8-sig" if raw.peek(3).startswith(b"\xef\xbb\xbf") else "utf-8"
            with io.TextIOWrapper(raw, encoding=encoding, newline="") as stream:
                details = _inspect_csv(stream, month)
        for extra in archive.infolist():
            if extra != member:
                with archive.open(extra) as stream:
                    while stream.read(1024 * 1024):
                        pass
        return {
            **details, "encoding": encoding, "csv_name": member.filename,
            "csv_bytes": member.file_size, "members": archive.namelist(),
        }
