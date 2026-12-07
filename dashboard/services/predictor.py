"""Lazily reuse one verified inference service per Streamlit process."""

import logging
import time
from threading import RLock

import streamlit as st

from flight_predict.inference import FlightPredictionService
from flight_predict.release import verify_inference_files
from flight_predict.spark import SparkConfig, create_local_session

from dashboard.services.artifacts import GOLD, LOCAL_RELEASE, MODELS, ROOT, report

LOGGER = logging.getLogger(__name__)


class InferenceError(RuntimeError):
    """An inference operation failed."""


def verify_files():
    manifest = verify_inference_files(
        LOCAL_RELEASE, gold_path=GOLD, models_root=MODELS,
        gold_metadata=ROOT / "docs/feature-engineering/feature_manifest.json",
        trusted_checkpoint=ROOT / "configs/trusted-release.json",
    )
    if manifest != report("model-evaluation", "release_manifest.json"):
        raise ValueError("Published release differs from the accepted checkpoint")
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
                    "Файлы итоговой модели недоступны. Восстановите проверенные файлы итоговой "
                    "модели и препроцессора из переносимого пакета. "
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
