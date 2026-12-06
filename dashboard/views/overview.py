"""Project scope, storage, and temporal splits."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import COLORS, count, heading, limits, metric, plot
from dashboard.services.artifacts import overview_kpis, report


def render():
    heading("Обзор проекта", "Задержки прибытия · внутренние рейсы США · исторические данные BTS")
    kpis = overview_kpis()
    for col, (label, value) in zip(st.columns(4), [
        ("Исходные рейсы", count(kpis["source_rows"])),
        ("ML-пригодные рейсы", count(kpis["eligible_rows"])),
        ("ROC-AUC · test", metric(kpis["roc_auc"])),
        ("PR-AUC · test", metric(kpis["pr_auc"])),
    ]):
        col.metric(label, value, border=True)

    period = kpis["period"]
    st.caption(
        f'{period["start"]} — {period["end"]} · {kpis["source_files"]} исходных ZIP · '
        f'{kpis["dimensions"]} признаков · {kpis["models"]} обученные основные модели · '
        f'релиз {kpis["release_id"]}'
    )
    left, right = st.columns([2, 1])
    monthly = report(3, "monthly_statistics.csv")
    with left:
        st.subheader("Историческая доля задержек")
        chart = px.line(monthly, x="month", y="delay_rate", markers=True,
                        labels={"month": "Месяц", "delay_rate": "Доля задержек"})
        chart.update_xaxes(tickformat="%Y-%m")
        plot(chart, "overview-delay", height=300, percent=True)
        st.caption("Задержки ≥15 мин среди ML-пригодных рейсов · FP-003")
    with right:
        st.subheader("Хранение данных")
        silver = report(4, "summary.json")
        gold = report(5, "summary.json")
        storage = pd.DataFrame({
            "Слой": ["Bronze · ZIP", "Silver", "Gold"],
            "МиБ": [n / 2**20 for n in (silver["zip_bytes"], silver["parquet_bytes"], gold["parquet_bytes"])],
        })
        chart = px.bar(storage, y="Слой", x="МиБ", orientation="h", text_auto=".1f", color="Слой",
                       color_discrete_sequence=COLORS)
        chart.update_layout(showlegend=False)
        plot(chart, "overview-storage", height=300)
        st.caption("Физический объём файлов данных · FP-004 и FP-005")

    st.subheader("Временное разделение")
    splits = report(5, "split_statistics.csv").assign(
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
    st.caption("Правая граница интервала исключается · FP-005")

    st.subheader("От источника до прогноза")
    st.graphviz_chart("""
        digraph {
            bgcolor=transparent; rankdir=LR;
            node [shape=box, style="rounded,filled", color="#29425E", fillcolor="#182538",
                  fontcolor="#EAF1FA", fontname="Arial", margin="0.18,0.12"];
            edge [color="#6BA8FF"];
            "BTS · ZIP" -> "Silver · Spark" -> "Gold · признаки"
                -> "Spark ML · fp007-v1" -> "Streamlit";
        }
    """)
    limits()
