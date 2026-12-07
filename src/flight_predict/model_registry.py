"""Immutable local model releases linked to the verified Gold and preprocessing manifests."""

import json
from pathlib import Path

from pyspark.ml.classification import GBTClassificationModel, LogisticRegressionModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from flight_predict.etl import _file_sha256
from flight_predict.features import VERSION, Preprocessor, fingerprint
from flight_predict.gold import PREPROCESSOR, verify_existing
from flight_predict.ingestion import _write_json
from flight_predict.training_metrics import classify

LOADERS = {"lr": LogisticRegressionModel, "gbt": GBTClassificationModel}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_gold(path, manifest_path):
    manifest = read_json(manifest_path)
    if verify_existing(path, manifest["silver_manifest_sha256_canonical"]) != manifest:
        raise ValueError("Local Gold receipt differs from the published feature manifest")
    return {"feature_version": VERSION, "gold_fingerprint": fingerprint(manifest),
            "preprocessor_fingerprint": manifest["preprocessor_fingerprint"]}, manifest


def model_files(path):
    return {file.relative_to(path).as_posix(): {"sha256": _file_sha256(file), "bytes": file.stat().st_size}
            for file in sorted(path.rglob("*")) if file.is_file() and not file.name.endswith(".crc")}


def load_model(path, identity):
    record = read_json(path / "experiment.json")
    if record["input"] != identity or record["files"] != model_files(path / "model"):
        raise ValueError("Saved model or input fingerprint differs")
    algorithm = record["algorithm"]
    if algorithm == "dummy":
        if not 0 <= record["parameters"]["positive_share"] <= 1 or record["files"]:
            raise ValueError("Invalid dummy release")
        return None, record
    return LOADERS[algorithm].load(str(path / "model")), record


def refresh_registry(root):
    records = [read_json(path) for path in sorted(root.glob("*/experiment.json")) if not path.parent.name.startswith(".")]
    _write_json(root / "model_registry.json", {"experiments": records})
    return records


def predictions(model, frame, record):
    if model is None:
        return frame.withColumns({"score": F.lit(record["parameters"]["positive_share"]),
                                  "prediction": F.lit(0.0)})
    scored = model.transform(frame).withColumn("score", vector_to_array("probability")[1])
    return scored.withColumn("prediction", classify(F.col("score"), record["threshold"]))


def inference_examples(spark, gold, model, record):
    preprocessor = Preprocessor.load(gold / PREPROCESSOR)
    if preprocessor.parameters["fingerprint"] != record["input"]["preprocessor_fingerprint"]:
        raise ValueError("Preprocessor fingerprint differs from model input")
    examples = spark.sql("""SELECT * FROM VALUES
        (DATE '2024-02-01', 'AA', 'ATL', 'LAX', 8, 15, 10, 20, 1947D, 305D, 'valid'),
        (DATE '2024-02-03', 'UNSEEN', 'ZZZ', 'LAX', 0, 0, 4, 0, 700D, 140D, 'valid')
        AS t(FlightDate, Reporting_Airline, Origin, Dest,
             scheduled_departure_hour, scheduled_departure_minute, scheduled_arrival_hour,
             scheduled_arrival_minute, Distance, CRSElapsedTime, scheduled_duration_quality)""")
    features = preprocessor.transform(examples)
    rows = predictions(model, features, record).select("Reporting_Airline", "carrier_bucket", "origin_bucket",
                                                       "route_bucket", "score", "prediction").orderBy("Reporting_Airline").collect()
    if (len(rows) != 2 or any(not 0 <= row.score <= 1 or row.prediction not in (0, 1) for row in rows)
            or (rows[-1].carrier_bucket, rows[-1].origin_bucket, rows[-1].route_bucket) != ("OTHER",) * 3):
        raise ValueError("Synthetic inference failed")
    return [{"model_id": record["id"], **row.asDict()} for row in rows]
