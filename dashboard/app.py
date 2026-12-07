"""Streamlit entry point for FlightPredict."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from dashboard.services.artifacts import ArtifactError, GOLD, LOCAL_RELEASE, MODELS, report
from dashboard.services.predictor import predictor
from dashboard.views import analytics, models, overview, pipeline, prediction

st.set_page_config(page_title="FlightPredict", layout="wide", initial_sidebar_state="expanded")

PAGES = {
    "Обзор": overview.render,
    "Аналитика авиарейсов": analytics.render,
    "Модели машинного обучения": models.render,
    "Прогнозирование": prediction.render,
    "Конвейер и мониторинг": pipeline.render,
}

with st.sidebar:
    st.header("FlightPredict")
    st.caption("Рейсы США по данным BTS с января 2023 по декабрь 2024")
    page = st.radio("Раздел", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("Модель Logistic Regression")
    try:
        report("model-evaluation", "test_metrics.json")
        st.caption("Отчёт по тестовой выборке доступен")
    except ArtifactError:
        st.warning("Отчёт по тестовой выборке недоступен")
    release_status = st.empty()
    st.link_button("Репозиторий GitHub", "https://github.com/Brossend/flight-predict")

try:
    PAGES[page]()
except ArtifactError as error:
    st.error(str(error))
    st.info("Восстановите опубликованный отчёт из репозитория и обновите страницу.")

if predictor().service is not None:
    release_status.success("Модель загружена, контрольные суммы совпали")
elif LOCAL_RELEASE.is_file() and (GOLD / "_preprocessor").is_dir() and (MODELS / "lr").is_dir():
    release_status.caption("Локальные файлы модели найдены")
else:
    release_status.warning("Локальные файлы инференса отсутствуют")
