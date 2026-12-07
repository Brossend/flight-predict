"""Project scope, storage, and temporal splits."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import COLORS, count, heading, limits, metric, plot, plural
from dashboard.services.artifacts import overview_kpis, report


def render():
    heading("Обзор", "Задержки прибытия внутренних рейсов США по данным BTS")
    kpis = overview_kpis()
    for col, (label, value) in zip(st.columns(4), [
        ("Исходные рейсы", count(kpis["source_rows"])),
        ("ML-пригодные рейсы", count(kpis["eligible_rows"])),
        ("ROC-AUC на тестовой выборке", metric(kpis["roc_auc"])),
        ("PR-AUC на тестовой выборке", metric(kpis["pr_auc"])),
    ]):
        col.metric(label, value, border=True)

    period = kpis["period"]
    sources = plural(kpis["source_files"], "исходный архив ZIP", "исходных архива ZIP", "исходных архивов ZIP")
    features = plural(kpis["dimensions"], "признак", "признака", "признаков")
    models_text = plural(kpis["models"], "основная модель", "основные модели", "основных моделей")
    st.caption(
        f'Период с {period["start"]} по {period["end"]}. '
        f'Загружено {kpis["source_files"]} {sources}, сформировано {kpis["dimensions"]} {features}, '
        f'обучено {kpis["models"]} {models_text}.'
    )
    left, right = st.columns([2, 1])
    monthly = report("exploratory-analysis", "monthly_statistics.csv")
    with left:
        st.subheader("Историческая доля задержек")
        chart = px.line(monthly, x="month", y="delay_rate", markers=True,
                        labels={"month": "Месяц", "delay_rate": "Доля задержек"})
        chart.update_xaxes(tickformat="%Y-%m")
        plot(chart, "overview-delay", height=300, percent=True)
        st.caption("Задержки от 15 минут среди рейсов, пригодных для обучения")
    with right:
        st.subheader("Хранение данных")
        silver = report("data-processing", "summary.json")
        gold = report("feature-engineering", "summary.json")
        storage = pd.DataFrame({
            "Слой": ["Bronze (ZIP)", "Silver", "Gold"],
            "МиБ": [n / 2**20 for n in (silver["zip_bytes"], silver["parquet_bytes"], gold["parquet_bytes"])],
        })
        chart = px.bar(storage, y="Слой", x="МиБ", orientation="h", text_auto=".1f", color="Слой",
                       color_discrete_sequence=COLORS)
        chart.update_layout(showlegend=False)
        plot(chart, "overview-storage", height=300)
        st.caption("Физический объём файлов по слоям хранения")

    st.subheader("Временное разделение")
    splits = report("feature-engineering", "split_statistics.csv").assign(
        end=lambda frame: pd.to_datetime(frame["last_date"]) + pd.Timedelta(days=1),
    )
    chart = px.timeline(splits, x_start="first_date", x_end="end", y="split", color="split",
                        hover_data=["rows", "positive"], color_discrete_sequence=COLORS,
                        category_orders={"split": ["train", "validation", "test"]},
                        labels={"split": "Выборка", "rows": "Рейсы", "positive": "Задержки"})
    chart.update_yaxes(autorange="reversed")
    chart.update_xaxes(tickformat="%Y-%m")
    chart.update_layout(showlegend=False)
    plot(chart, "overview-splits", height=212)
    st.caption("Правая граница каждого интервала исключается.")

    st.subheader("От источника до прогноза")
    st.graphviz_chart("""
        digraph {
            bgcolor=transparent; rankdir=LR;
            node [shape=box, style="rounded,filled", color="#29425E", fillcolor="#182538",
                  fontcolor="#EAF1FA", fontname="Arial", margin="0.18,0.12"];
            edge [color="#6BA8FF"];
            "BTS (ZIP)" -> "Silver (Spark)" -> "Gold (признаки)"
                -> "Logistic Regression" -> "Streamlit";
        }
    """)
    limits()
