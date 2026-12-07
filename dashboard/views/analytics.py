"""Historical analytics with filters scoped to the published grain."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import BLUE, heading, plot
from dashboard.services.artifacts import report


def month_slice(frame, year, bounds):
    months = frame["month"].str[-2:].astype(int)
    return frame.loc[
        (frame["month"].str[:4].eq(year) if year != "Все годы" else True)
        & months.between(*bounds)
    ]


def ranked(frame, code, selected, minimum, limit):
    eligible = frame.loc[frame["flights"].ge(minimum)]
    if selected:
        eligible = eligible.loc[eligible[code].isin(selected)]
    return eligible.sort_values(["delay_rate", "flights", code], ascending=[False, False, True]).head(limit)


def render():
    heading("Аналитика авиарейсов", "Показатели задержек рассчитаны для рейсов, пригодных для обучения.")
    months, distributions, groups = st.tabs(["По месяцам", "Распределение и отмены", "Категории и часы"])
    with months:
        monthly = report("exploratory-analysis", "monthly_statistics.csv")
        left, right = st.columns([1, 2])
        year = left.selectbox("Год", ["Все годы", *sorted(monthly["month"].str[:4].unique())])
        bounds = right.slider("Диапазон месяцев каждого выбранного года", 1, 12, (1, 12))
        frame = month_slice(monthly, year, bounds)
        left, right = st.columns(2)
        with left:
            st.subheader("Рейсы по месяцам")
            volume = frame.rename(columns={"source_rows": "Исходные", "flights": "ML-пригодные"})
            chart = px.bar(volume, x="month", y=["Исходные", "ML-пригодные"], barmode="group",
                           labels={"month": "Месяц", "value": "Рейсы", "variable": "Совокупность"})
            chart.update_xaxes(type="category")
            plot(chart, "analytics-volume")
        with right:
            st.subheader("Доля задержек ≥15 мин")
            chart = px.line(frame, x="month", y="delay_rate", markers=True, hover_data=["flights", "delayed"],
                            labels={"month": "Месяц", "delay_rate": "Доля задержек",
                                    "flights": "Рейсы", "delayed": "Задержки"})
            chart.update_xaxes(type="category")
            plot(chart, "analytics-rate", percent=True)
    with distributions:
        st.caption("Распределения за 2023–2024 годы")
        histogram = report("exploratory-analysis", "arrival_delay_histogram.csv").copy()
        histogram["Интервал"] = histogram.apply(
            lambda row: f'[{row["minutes_from"]}, {row["minutes_to_exclusive"]})', axis=1,
        )
        tail = report("exploratory-analysis", "summary.json")["population"]
        data = pd.concat([
            pd.DataFrame({"Интервал": [f'< {histogram.iloc[0]["minutes_from"]}'],
                          "count": [tail["histogram_underflow"]]}),
            histogram[["Интервал", "count"]],
            pd.DataFrame({"Интервал": [f'≥ {histogram.iloc[-1]["minutes_to_exclusive"]}'],
                          "count": [tail["histogram_overflow"]]}),
        ], ignore_index=True)
        st.subheader("Распределение задержки прибытия")
        plot(px.bar(data, x="Интервал", y="count", labels={"Интервал": "Интервал, мин", "count": "Рейсы"}),
             "analytics-histogram")
        st.subheader("Отмены и перенаправления")
        status = report("exploratory-analysis", "cancellation_analysis.csv")
        totals = pd.DataFrame({
            "Статус": ["Отменён", "Перенаправлен"],
            "Рейсы": [status.loc[status[name].eq(1), "count"].sum() for name in ("cancelled", "diverted")],
        })
        plot(px.bar(totals, x="Статус", y="Рейсы", text_auto=True), "analytics-cancellation", height=270)
        st.caption("Отмены и перенаправления по исходным записям BTS")
    with groups:
        st.caption("Группы рассчитаны отдельно по каждому измерению за весь период 2023–2024.")
        scope = st.selectbox("Разрез", ["Перевозчик", "Аэропорт отправления", "Аэропорт назначения"])
        if scope == "Перевозчик":
            frame, code = report("exploratory-analysis", "airline_statistics.csv"), "airline"
        else:
            direction = "origin" if scope == "Аэропорт отправления" else "dest"
            frame = report("exploratory-analysis", "airport_statistics.csv").query("direction == @direction")
            code = "airport"
        a, b, c = st.columns([2, 1, 1])
        selected = a.multiselect(scope, sorted(frame[code].unique()), key=code)
        minimum = b.number_input("Минимум рейсов", min_value=1, value=1000, step=100)
        limit = c.slider("Число категорий", 5, 25, 12)
        chart_data = ranked(frame, code, selected, minimum, limit)
        st.subheader("Доля задержек по категориям")
        if chart_data.empty:
            st.info("По этим условиям нет категорий.")
        else:
            chart = px.bar(chart_data, y=code, x="delay_rate", orientation="h",
                           hover_data=["flights", "delayed"],
                           labels={code: scope, "delay_rate": "Доля задержек", "flights": "Рейсы",
                                   "delayed": "Задержки"}, color_discrete_sequence=[BLUE])
            chart.update_yaxes(autorange="reversed")
            chart.update_xaxes(tickformat=".0%")
            plot(chart, "analytics-groups", height=max(250, 25 * len(chart_data) + 65))
        st.subheader("Доля задержек по плановому часу вылета")
        hourly = report("exploratory-analysis", "hourly_statistics.csv")
        plot(px.line(hourly, x="departure_hour", y="delay_rate", markers=True, hover_data=["flights"],
                     labels={"departure_hour": "Местный час", "delay_rate": "Доля задержек", "flights": "Рейсы"}),
             "analytics-hour", percent=True)
        st.caption("Часовой профиль по всем перевозчикам и аэропортам.")
