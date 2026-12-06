"""Lazily reuse one verified inference service per Streamlit process."""

import hashlib
import logging
import time
from threading import RLock

import streamlit as st

from flight_predict.features import fingerprint
from flight_predict.inference import FlightPredictionService
from flight_predict.model_registry import model_files
from flight_predict.release import compute_release_fingerprint
from flight_predict.spark import SparkConfig, create_local_session

from dashboard.services.artifacts import GOLD, LOCAL_RELEASE, MODELS, RELEASE, read, report

LOGGER = logging.getLogger(__name__)


class InferenceError(RuntimeError):
    """An inference operation failed."""


def verify_files():
    trusted = read("configs/fp007_v1_trusted.json")
    manifest = read(LOCAL_RELEASE)
    digest = hashlib.sha256(LOCAL_RELEASE.read_bytes()).hexdigest()
    if (manifest["release_id"] != RELEASE or digest != trusted["release_manifest_sha256"]
            or compute_release_fingerprint(manifest) != trusted["config_fingerprint"]
            or manifest != report(7, "release_manifest.json")):
        raise ValueError("Release differs from the accepted checkpoint")
    gold = report(5, "feature_manifest.json")
    if fingerprint(gold) != manifest["gold_fingerprint"]:
        raise ValueError("Gold manifest differs from the accepted checkpoint")
    files = model_files(GOLD / "_preprocessor")
    if {name: file["sha256"] for name, file in files.items()} != gold["pipeline_files"]:
        raise ValueError("Preprocessor inventory differs")
    if model_files(MODELS / "lr" / "model") != manifest["model_files"]:
        raise ValueError("Model inventory differs")
    return manifest


class Predictor:
    def __init__(self):
        self.lock = RLock()
        self.spark = None
        self.service = None

    def load(self, *, refresh=False):
        with self.lock:
            if self.service is not None and not refresh:
                return self.service, {"cold": False}
            self.service = None
            start = time.perf_counter()
            try:
                manifest = verify_files()
                timings = {"cold": True, "verification_seconds": time.perf_counter() - start,
                           "spark_init_seconds": 0.0}
                if self.spark is None:
                    start = time.perf_counter()
                    self.spark = create_local_session(SparkConfig.from_env())
                    timings["spark_init_seconds"] = time.perf_counter() - start
                service = FlightPredictionService.from_release(
                    self.spark, release_path=LOCAL_RELEASE, gold_path=GOLD, models_root=MODELS,
                )
                if service.release_manifest != manifest:
                    raise ValueError("Release changed during loading")
                self.service = service
                return service, {**timings, **service.load_timings}
            except Exception:
                LOGGER.exception("Accepted release could not be loaded")
                raise InferenceError(
                    "Релиз fp007-v1 недоступен. Восстановите проверенные файлы релиза, "
                    "модели LR и препроцессора из локальных артефактов FP-005–FP-007. "
                    "В WSL запустите bash scripts/dashboard-wsl.sh, затем повторите проверку."
                ) from None

    def predict(self, records, *, single=False):
        with self.lock:
            service, timings = self.load()
            start = time.perf_counter()
            try:
                results = [service.predict_one(records[0])] if single else service.predict_batch(records)
                if len(results) != len(records):
                    raise ValueError("Unexpected inference result count")
            except Exception:
                LOGGER.exception("Inference failed")
                raise InferenceError("Прогноз не получен. Проверьте журнал приложения и повторите запрос.") from None
            return results, {**timings, "inference_seconds": time.perf_counter() - start}


@st.cache_resource(show_spinner=False)
def predictor():
    return Predictor()
