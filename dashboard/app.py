"""Streamlit entry point for FlightPredict FP-009."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from dashboard.services.artifacts import ArtifactError, GOLD, LOCAL_RELEASE, MODELS, RELEASE, report
from dashboard.services.predictor import predictor
from dashboard.views import analytics, models, overview, pipeline, prediction

st.set_page_config(page_title="FlightPredict", layout="wide", initial_sidebar_state="expanded")

PAGES = {
    "Обзор проекта": overview.render,
    "Аналитика рейсов": analytics.render,
    "Качество моделей": models.render,
    "Прогнозирование": prediction.render,
    "ML Pipeline": pipeline.render,
}

with st.sidebar:
    st.header("FlightPredict")
    st.caption("BTS · США · январь 2023 — декабрь 2024")
    page = st.radio("Раздел", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption(f"Принятый релиз · {RELEASE}")
    try:
        report(7, "test_metrics.json")
        st.caption("✓ Опубликованный отчёт test доступен")
    except ArtifactError:
        st.warning("Отчёт test недоступен")
    release_status = st.empty()
    st.link_button("Репозиторий GitHub ↗", "https://github.com/Brossend/flight-predict")

try:
    PAGES[page]()
except ArtifactError as error:
    st.error(str(error))
    st.info("Восстановите опубликованный отчёт из репозитория и обновите страницу.")

if predictor().service is not None:
    release_status.success("Релиз загружен и проверен")
elif LOCAL_RELEASE.is_file() and (GOLD / "_preprocessor").is_dir() and (MODELS / "lr").is_dir():
    release_status.caption("Локальные файлы найдены · проверка при прогнозе")
else:
    release_status.warning("Локальные файлы инференса отсутствуют")
