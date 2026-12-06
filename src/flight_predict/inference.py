"""Reusable single-record and batch inference interface for the locked FlightPredict release."""

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

from pyspark.ml.functions import vector_to_array
from pyspark.sql import Row, SparkSession, functions as F
from pyspark.sql.types import DateType, DoubleType, IntegerType, StringType, StructField, StructType

from flight_predict.features import ALLOWLIST
from flight_predict.model_registry import read_json
from flight_predict.release import CLASSIFICATION_RULE, RELEASE_ID, load_and_verify_release, verify_inference_files
from flight_predict.spark import SparkConfig, create_local_session
from flight_predict.training_metrics import classify

INPUT_SCHEMA = StructType([
    StructField("FlightDate", DateType(), False),
    StructField("Distance", DoubleType(), False),
    StructField("CRSElapsedTime", DoubleType(), True),
    StructField("scheduled_duration_quality", StringType(), False),
    StructField("scheduled_departure_hour", IntegerType(), False),
    StructField("scheduled_departure_minute", IntegerType(), False),
    StructField("scheduled_arrival_hour", IntegerType(), False),
    StructField("scheduled_arrival_minute", IntegerType(), False),
    StructField("Reporting_Airline", StringType(), True),
    StructField("Origin", StringType(), True),
    StructField("Dest", StringType(), True),
])

WARNING_DESCRIPTIONS = {
    "MISSING_SCHEDULED_DURATION": (
        "Отсутствует плановая длительность (выполнена импутация медианой train): "
        "модель недостаточно проверена на таких входах (в train FP-005 был 1 пример с весом +4.3976), "
        "оценка score не является надёжной вероятностью задержки."
    ),
    "UNKNOWN_CARRIER": "Неизвестный код перевозчика отнесён к категории OTHER.",
    "UNKNOWN_ORIGIN": "Аэропорт отправления вне словаря топ-20 отнесён к категории OTHER.",
    "UNKNOWN_DESTINATION": "Аэропорт назначения вне словаря топ-20 отнесён к категории OTHER.",
    "UNKNOWN_ROUTE": "Направленный маршрут вне словаря топ-30 отнесён к категории OTHER.",
}


def input_quality_warnings(item) -> tuple[list[str], list[str]]:
    """Build deterministic input quality warning codes without altering model score or prediction."""
    warnings = []
    if int(item.scheduled_duration_imputed) == 1:
        warnings.append("MISSING_SCHEDULED_DURATION")
    if item.carrier_bucket in ("OTHER", "MISSING"):
        warnings.append("UNKNOWN_CARRIER")
    if item.origin_bucket in ("OTHER", "MISSING"):
        warnings.append("UNKNOWN_ORIGIN")
    if item.destination_bucket in ("OTHER", "MISSING"):
        warnings.append("UNKNOWN_DESTINATION")
    if item.route_bucket in ("OTHER", "MISSING"):
        warnings.append("UNKNOWN_ROUTE")
    return warnings, [WARNING_DESCRIPTIONS[code] for code in warnings]


def _parse_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if len(text) == 10:
            try:
                return date.fromisoformat(text)
            except ValueError as exc:
                raise ValueError(f"Invalid FlightDate: {value!r}") from exc
    raise ValueError(f"Invalid FlightDate: {value!r}")


def _parse_hhmm(raw_value, phase: str) -> tuple[int, int]:
    if raw_value is None or isinstance(raw_value, bool):
        raise ValueError(f"Missing scheduled {phase} time")
    if isinstance(raw_value, int):
        text = f"{raw_value:04d}" if 0 <= raw_value <= 2400 else str(raw_value)
    elif isinstance(raw_value, str):
        text = raw_value.strip()
    else:
        raise ValueError(f"Invalid scheduled {phase} time: {raw_value!r}")
    if not text.isdigit() or not 1 <= len(text) <= 4:
        raise ValueError(f"Invalid scheduled {phase} HHMM time: {raw_value!r}")
    hhmm = int(text)
    if hhmm == 2400:
        return 0, 0
    hour, minute = divmod(hhmm, 100)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid scheduled {phase} HHMM time: {raw_value!r}")
    return hour, minute


def _parse_time_parts(record: dict, phase: str, hhmm_key: str) -> tuple[int, int]:
    hour_key = f"scheduled_{phase}_hour"
    minute_key = f"scheduled_{phase}_minute"
    if hour_key in record or minute_key in record:
        hour = record.get(hour_key)
        minute = record.get(minute_key)
        if isinstance(hour, bool) or isinstance(minute, bool) or not isinstance(hour, int) or not isinstance(minute, int):
            raise ValueError(f"Invalid scheduled {phase} hour/minute: {hour!r}, {minute!r}")
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"Scheduled {phase} hour/minute out of range: {hour}:{minute}")
        return hour, minute
    if hhmm_key in record:
        return _parse_hhmm(record[hhmm_key], phase)
    raise ValueError(f"Missing scheduled {phase} time")


def _parse_distance(value) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid Distance: {value!r}")
    try:
        distance = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Distance: {value!r}") from exc
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError(f"Distance must be finite and positive, got {value!r}")
    return distance


def _parse_duration(record: dict) -> tuple[float | None, str]:
    raw_duration = record.get("CRSElapsedTime")
    explicit_quality = record.get("scheduled_duration_quality")
    if raw_duration is None or (isinstance(raw_duration, str) and not raw_duration.strip()):
        return None, explicit_quality or "missing"
    if isinstance(raw_duration, bool):
        return None, explicit_quality or "invalid"
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError):
        return None, explicit_quality or "invalid"
    if not math.isfinite(duration):
        return None, explicit_quality or "invalid"
    if duration <= 0:
        return duration, explicit_quality or "nonpositive"
    if duration > 1440:
        return duration, explicit_quality or "over_24h"
    return duration, explicit_quality or "valid"


def _clean_code(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def normalize_flight_record(record: dict) -> dict:
    """Validate and normalize one scheduled flight record strictly from prediction-time inputs."""
    if not isinstance(record, dict):
        raise TypeError("Flight record must be a dict")
    flight_date = _parse_date(record.get("FlightDate"))
    dep_hour, dep_minute = _parse_time_parts(record, "departure", "CRSDepTime")
    arr_hour, arr_minute = _parse_time_parts(record, "arrival", "CRSArrTime")
    distance = _parse_distance(record.get("Distance"))
    duration, duration_quality = _parse_duration(record)
    return {
        "FlightDate": flight_date,
        "Distance": distance,
        "CRSElapsedTime": duration,
        "scheduled_duration_quality": duration_quality,
        "scheduled_departure_hour": dep_hour,
        "scheduled_departure_minute": dep_minute,
        "scheduled_arrival_hour": arr_hour,
        "scheduled_arrival_minute": arr_minute,
        "Reporting_Airline": _clean_code(record.get("Reporting_Airline")),
        "Origin": _clean_code(record.get("Origin")),
        "Dest": _clean_code(record.get("Dest")),
    }


@dataclass(frozen=True)
class FlightPredictionService:
    """Reusable inference service bound to a verified locked FP-007 release."""

    spark: SparkSession
    preprocessor: object
    model: object
    release_manifest: dict
    load_timings: dict

    @classmethod
    def from_release(
        cls,
        spark: SparkSession,
        release_path: Path = Path("artifacts/releases/fp007-v1/release_manifest.json"),
        *,
        gold_path: Path = Path("data/processed/ml_ready"),
        models_root: Path = Path("artifacts/models"),
        gold_manifest_path: Path | None = None,
    ) -> "FlightPredictionService":
        started = time.perf_counter()
        model, _, preprocessor, manifest = load_and_verify_release(
            release_path,
            gold_path=gold_path,
            models_root=models_root,
            gold_manifest_path=gold_manifest_path,
            spark_version=spark.version,
        )
        total_load = time.perf_counter() - started
        return cls(
            spark=spark,
            preprocessor=preprocessor,
            model=model,
            release_manifest=manifest,
            load_timings={"release_and_components_load_seconds": total_load},
        )

    @property
    def release_id(self) -> str:
        return self.release_manifest["release_id"]

    @property
    def threshold(self) -> float:
        return float(self.release_manifest["threshold"])

    def predict_batch(self, records: Iterable[dict]) -> list[dict]:
        """Score a batch of scheduled flight records without label using the locked threshold."""
        normalized = [normalize_flight_record(item) for item in records]
        if not normalized:
            return []
        rows = [
            Row(**{field.name: item[field.name] for field in INPUT_SCHEMA.fields})
            for item in normalized
        ]
        frame = self.spark.createDataFrame(rows, schema=INPUT_SCHEMA)
        features_df = self.preprocessor.transform(frame.select(*ALLOWLIST), include_label=False)
        # Re-attach index deterministically when single-row or multi-row via monotonically_increasing_id fallback,
        # or pass through monotonically preserving row order on single-partition/small batches:
        # Actually, Preprocessor.transform preserves row order for local createDataFrame, OR even cleaner:
        # collect with index by zipping when small, or join? Wait: createDataFrame preserves order when not shuffled,
        # and PipelineModel stages (StringIndexer, OneHotEncoder, VectorAssembler) are map-only!
        scored = (
            self.model.transform(features_df)
            .withColumn("score", vector_to_array("probability")[1])
            .withColumn("prediction", classify(F.col("score"), self.threshold))
            .select(
                "Reporting_Airline",
                "Origin",
                "Dest",
                "carrier_bucket",
                "origin_bucket",
                "destination_bucket",
                "route_bucket",
                "scheduled_duration_imputed",
                "score",
                "prediction",
            )
            .collect()
        )
        results = []
        for item in scored:
            warnings, warning_messages = input_quality_warnings(item)
            results.append({
                "release_id": self.release_id,
                "algorithm": self.release_manifest["algorithm"],
                "threshold": self.threshold,
                "classification_rule": CLASSIFICATION_RULE,
                "score": float(item.score),
                "prediction": int(item.prediction),
                "carrier_bucket": item.carrier_bucket,
                "origin_bucket": item.origin_bucket,
                "destination_bucket": item.destination_bucket,
                "route_bucket": item.route_bucket,
                "scheduled_duration_imputed": int(item.scheduled_duration_imputed),
                "has_warnings": bool(warnings),
                "warnings": warnings,
                "warning_messages": warning_messages,
            })
        return results

    def predict_one(self, record: dict) -> dict:
        """Score a single scheduled flight record without label."""
        return self.predict_batch([record])[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("artifacts/releases/fp007-v1/release_manifest.json"))
    parser.add_argument("--gold", type=Path, default=Path("data/processed/ml_ready"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--gold-metadata", type=Path, default=Path("docs/fp-005/feature_manifest.json"))
    parser.add_argument("--trusted-checkpoint", type=Path, default=Path("configs/fp007_v1_trusted.json"))
    parser.add_argument("--flight-date", required=True, help="Scheduled flight date YYYY-MM-DD")
    parser.add_argument("--carrier", help="Reporting_Airline code")
    parser.add_argument("--origin", help="Origin IATA code")
    parser.add_argument("--dest", help="Destination IATA code")
    parser.add_argument("--dep-time", required=True, help="Scheduled departure HHMM (supports 2400)")
    parser.add_argument("--arr-time", required=True, help="Scheduled arrival HHMM (supports 2400)")
    parser.add_argument("--distance", type=float, required=True, help="Distance in miles (> 0)")
    parser.add_argument("--duration", type=float, default=None, help="Scheduled duration CRSElapsedTime in minutes")
    args = parser.parse_args()

    record = {
        "FlightDate": args.flight_date,
        "Reporting_Airline": args.carrier,
        "Origin": args.origin,
        "Dest": args.dest,
        "CRSDepTime": args.dep_time,
        "CRSArrTime": args.arr_time,
        "Distance": args.distance,
        "CRSElapsedTime": args.duration,
    }
    try:
        normalize_flight_record(record)
        if args.release.parent.name == RELEASE_ID or read_json(args.release).get("release_id") == RELEASE_ID:
            verify_inference_files(
                args.release, gold_path=args.gold, models_root=args.models,
                gold_metadata=args.gold_metadata, trusted_checkpoint=args.trusted_checkpoint,
            )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    spark = create_local_session(SparkConfig.from_env())
    try:
        service = FlightPredictionService.from_release(
            spark,
            release_path=args.release,
            gold_path=args.gold,
            models_root=args.models,
        )
        result = service.predict_one(record)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
