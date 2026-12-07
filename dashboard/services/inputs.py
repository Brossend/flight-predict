"""Bounded CSV parsing and validation before opening a Spark session."""

import csv
import io
import re

from flight_predict.inference import normalize_flight_record

FIELDS = ("FlightDate", "Reporting_Airline", "Origin", "Dest",
          "CRSDepTime", "CRSArrTime", "Distance", "CRSElapsedTime")
MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 1000
EXAMPLE = (
    ",".join(FIELDS) + "\n"
    "2024-07-12,AA,JFK,LAX,0800,1115,2475,375\n"
    "2024-07-12,ZZ,AAA,BBB,2400,0130,450,\n"
)
ERROR_LABELS = {
    "FlightDate": "Дата рейса должна соответствовать формату ГГГГ-ММ-ДД.",
    "departure": "Время вылета должно быть в формате ЧЧММ, включая 0000 и 2400.",
    "arrival": "Время прибытия должно быть в формате ЧЧММ, включая 0000 и 2400.",
    "Distance": "Расстояние должно быть конечным числом больше нуля.",
}


def validate_record(raw):
    record = {field: raw.get(field) for field in FIELDS}
    for field, pattern, label in [
        ("Reporting_Airline", r"[A-Z0-9]{2,4}", "перевозчика"),
        ("Origin", r"[A-Z]{3}", "аэропорта отправления"),
        ("Dest", r"[A-Z]{3}", "аэропорта назначения"),
    ]:
        code = str(record[field] or "").strip().upper()
        if not re.fullmatch(pattern, code, flags=re.ASCII):
            raise ValueError(f"Проверьте код {label}.")
        record[field] = code

    for field in ("CRSDepTime", "CRSArrTime"):
        if isinstance(record[field], str):
            time = record[field].strip()
            if re.fullmatch(r"[0-9]{1,2}:[0-9]{2}", time):
                time = time.replace(":", "").zfill(4)
            record[field] = time

    try:
        normalized = normalize_flight_record(record)
    except (ValueError, TypeError) as error:
        message = next((label for token, label in ERROR_LABELS.items() if token in str(error)),
                       "Проверьте формат плановых характеристик.")
        raise ValueError(message) from error

    if normalized["scheduled_duration_quality"] not in ("valid", "missing"):
        raise ValueError("Укажите плановую длительность от 0 до 1440 минут, исключая ноль, или оставьте поле пустым.")
    return normalized


def parse_batch(payload):
    if len(payload) > MAX_BYTES:
        raise ValueError("Размер CSV должен быть не больше 5 МиБ.")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Сохраните CSV в кодировке UTF-8.") from error
    if "\x00" in text:
        raise ValueError("Загрузите текстовый CSV.")
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    valid, errors = [], []
    try:
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns):
            raise ValueError("Имена столбцов CSV должны быть уникальны.")
        missing = set(FIELDS) - set(columns)
        if missing:
            raise ValueError("Отсутствуют столбцы: " + ", ".join(sorted(missing)))
        for position, row in enumerate(reader, start=1):
            if position > MAX_ROWS:
                raise ValueError("В CSV допускается до 1 000 записей.")
            try:
                if None in row or any(row[field] is None for field in FIELDS):
                    raise ValueError("Количество полей отличается от заголовка.")
                valid.append((position, validate_record(row)))
            except ValueError as error:
                errors.append({"record": position, "status": "Ошибка ввода", "error": str(error)})
    except csv.Error as error:
        raise ValueError("CSV повреждён. Проверьте разделители и кавычки.") from error
    if not valid and not errors:
        raise ValueError("CSV не содержит записей.")
    return valid, errors


def safe_cell(value):
    if isinstance(value, str) and (value.startswith(("\t", "\r", "\n"))
                                   or value.lstrip().startswith(("=", "+", "-", "@"))):
        return "'" + value
    return value


def export_csv(rows):
    columns = ["record", "status", "score", "prediction", "threshold", "release_id", "algorithm",
               "has_warnings", "warnings", "warning_messages", "error"]
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows({key: safe_cell(value) for key, value in item.items()} for item in rows)
    return target.getvalue().encode("utf-8-sig")
