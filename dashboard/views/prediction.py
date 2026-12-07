"""Single and batch prediction for the accepted release."""

from collections import Counter
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dashboard.components.charts import heading, limits
from dashboard.services.artifacts import ArtifactError, report
from dashboard.services.inputs import EXAMPLE, export_csv, parse_batch, validate_record
from dashboard.services.predictor import InferenceError, predictor


def _score(records, *, single=False):
    with st.spinner("Проверяем файлы модели и рассчитываем прогноз…"):
        engine = predictor()
        results, timings = engine.predict(records, single=single)
    totals = st.session_state.setdefault("prediction_totals", {"rows": 0, "warned": 0, "codes": Counter()})
    totals["rows"] += len(results)
    totals["warned"] += sum(item["has_warnings"] for item in results)
    totals["codes"].update(code for item in results for code in item["warnings"])
    return results, timings


def _timings(timings):
    with st.expander("Время обработки на сервере"):
        st.caption("Холодная загрузка модели" if timings["cold"] else "Прогретый расчёт")
        labels = {"verification_seconds": "Проверка файлов", "spark_init_seconds": "Инициализация Spark",
                  "release_and_components_load_seconds": "Загрузка модели и препроцессора",
                  "inference_seconds": "Инференс"}
        for name, label in labels.items():
            if name in timings:
                st.write(f"{label} · {timings[name]:.3f} с")


def _warnings(result):
    if result["has_warnings"]:
        st.warning("\n\n".join(result["warning_messages"]))
        st.caption(" · ".join(result["warnings"]))
        st.caption("OTHER объединяет коды вне словаря признаков, включая реально существующие маршруты.")


def _single():
    st.caption("Время указывается по местным часам каждого аэропорта. Плановая длительность вводится отдельно.")
    with st.form("single-flight"):
        a, b, c, d = st.columns(4)
        flight_date = a.date_input("Дата рейса", date(2024, 7, 12), format="YYYY-MM-DD")
        carrier = b.text_input("Код перевозчика", "AA", max_chars=8)
        origin = c.text_input("Аэропорт отправления", "JFK", max_chars=6)
        destination = d.text_input("Аэропорт назначения", "LAX", max_chars=6)
        dep = a.text_input("Вылет (ЧЧММ)", "0800", max_chars=8)
        arr = b.text_input("Прибытие (ЧЧММ)", "1115", max_chars=8)
        distance = c.text_input("Расстояние, мили", "2475", max_chars=24)
        duration = d.text_input("Длительность, мин", "375", max_chars=24, help="Поле можно оставить пустым.")
        submitted = st.form_submit_button("Получить прогноз", type="primary")

    if submitted:
        st.session_state.pop("single_prediction", None)
        try:
            record = validate_record(dict(
                FlightDate=flight_date, Reporting_Airline=carrier, Origin=origin, Dest=destination,
                CRSDepTime=dep, CRSArrTime=arr, Distance=distance, CRSElapsedTime=duration,
            ))
            results, timings = _score([record], single=True)
            st.session_state["single_prediction"] = (
                results[0], timings, datetime.now(ZoneInfo("Asia/Yekaterinburg")).isoformat(timespec="seconds"),
            )
        except (ValueError, InferenceError) as error:
            st.error(str(error))

    if "single_prediction" in st.session_state:
        result, timings, timestamp = st.session_state["single_prediction"]
        label = "Риск выше рабочего порога" if result["prediction"] else "Риск не превышает рабочий порог"
        st.subheader(label)
        a, b, c = st.columns(3)
        a.metric("Оценка риска", f"{result['score']:.6f}", border=True)
        b.metric("Рабочий порог", f"{result['threshold']:.3f}", border=True)
        c.metric("Бинарный прогноз", result["prediction"], border=True)
        st.caption(f"Модель {result['algorithm']}. Прогноз получен {timestamp}.")
        _warnings(result)
        _timings(timings)

    with st.expander("Справочник кодов"):
        try:
            vocab = report("feature-engineering", "preprocessing_parameters.json")["vocabularies"]
            st.caption("Словарь содержит перевозчиков из обучающей выборки и 20 самых частых аэропортов каждого направления.")
            st.caption("Можно вводить коды вне списка. Справочник описывает историческую выборку.")
            for key, label in [("carrier", "Перевозчики"), ("origin", "Отправление"), ("destination", "Назначение")]:
                st.write(f"**{label}** " + ", ".join(code for code in vocab[key] if code not in {"OTHER", "MISSING"}))
        except ArtifactError as error:
            st.caption(str(error))


def _batch():
    st.caption("До 1 000 записей и 5 МиБ в CSV UTF-8. Длительность можно оставить пустой.")
    with st.expander("Пример CSV"):
        st.code(EXAMPLE, language="text")
        st.download_button("Скачать пример CSV", EXAMPLE, "flightpredict-example.csv", "text/csv")
    with st.form("batch-flight"):
        uploaded = st.file_uploader("CSV с плановыми характеристиками", type=["csv"])
        submitted = st.form_submit_button("Рассчитать пакет", type="primary")
    if submitted:
        st.session_state.pop("batch_prediction", None)
        try:
            if uploaded is None:
                raise ValueError("Выберите CSV с плановыми характеристиками рейсов.")
            valid, rows = parse_batch(uploaded.getvalue())
            results, timings = _score([record for _, record in valid]) if valid else ([], None)
            for (position, _), result in zip(valid, results, strict=True):
                rows.append({
                    **result, "record": position, "status": "Прогноз получен",
                    "warnings": " · ".join(result["warnings"]),
                    "warning_messages": " · ".join(result["warning_messages"]),
                })
            st.session_state["batch_prediction"] = (sorted(rows, key=lambda item: item["record"]), timings)
        except (ValueError, InferenceError) as error:
            st.error(str(error))

    if "batch_prediction" in st.session_state:
        rows, timings = st.session_state["batch_prediction"]
        counts = Counter(row["status"] for row in rows)
        warned = [row for row in rows if row.get("has_warnings")]
        a, b, c = st.columns(3)
        a.metric("Получено прогнозов", counts["Прогноз получен"], border=True)
        b.metric("Ошибки ввода", counts["Ошибка ввода"], border=True)
        c.metric("С предупреждениями", len(warned), border=True)
        if warned:
            warning_counts = Counter(code for row in warned for code in row["warnings"].split(" · "))
            if warning_counts["MISSING_SCHEDULED_DURATION"]:
                st.warning(next(row["warning_messages"].split(" · ")[0] for row in warned
                                if "MISSING_SCHEDULED_DURATION" in row["warnings"]))
            with st.expander("Сводка предупреждений"):
                st.write(" · ".join(f"{code} ({total})" for code, total in warning_counts.most_common()))
                st.write("\n\n".join(dict.fromkeys(message for row in warned
                                                   for message in row["warning_messages"].split(" · "))))
        columns = ["record", "status", "score", "prediction", "threshold", "warnings", "error"]
        st.dataframe(pd.DataFrame(rows).reindex(columns=columns).rename(columns={
            "record": "Запись", "status": "Статус", "prediction": "Класс", "threshold": "Порог",
            "warnings": "Предупреждения", "error": "Ошибка ввода",
        }), hide_index=True)
        st.download_button("Скачать прогнозы CSV", export_csv(rows), "flightpredict-results.csv", "text/csv")
        if timings:
            _timings(timings)


def render():
    heading("Прогнозирование", "Оценка риска задержки прибытия от 15 минут")
    mode = st.segmented_control("Режим прогноза", ["Один рейс", "Пакетный CSV"],
                                default="Один рейс", label_visibility="collapsed")
    engine = predictor()
    if engine.service is not None and st.sidebar.button("Повторно проверить модель"):
        try:
            engine.load(refresh=True)
            st.success("Контрольные суммы подтверждены.")
        except InferenceError as error:
            st.session_state.pop("single_prediction", None)
            st.session_state.pop("batch_prediction", None)
            st.error(str(error))
    if mode == "Пакетный CSV":
        _batch()
    else:
        _single()
    limits()
