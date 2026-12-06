"""Shared presentation and chart conventions."""

import streamlit as st

BLUE = "#6BA8FF"
GREEN = "#4FD1A1"
AMBER = "#F2B768"
RED = "#FF8291"
COLORS = [BLUE, GREEN, AMBER, "#AB9AFA", RED]


def plot(figure, key, *, height=345, percent=False):
    figure.update_layout(
        height=height, margin=dict(t=18, b=35, l=12, r=18),
        legend=dict(orientation="h", y=1.06), hoverlabel=dict(namelength=-1),
        font=dict(size=13),
    )
    if percent:
        figure.update_yaxes(tickformat=".0%")
    st.plotly_chart(figure, width="stretch", key=key, config={"displaylogo": False})


def count(value):
    return f"{value:,}".replace(",", " ")


def metric(value):
    return f"{value:.6f}".replace(".", ",")


def heading(title, caption):
    st.title(title)
    st.caption(caption)


def limits():
    st.info(
        "Модель оценивает риск задержки прибытия состоявшегося рейса на 15 минут или более "
        "по плановым характеристикам. Отмена, перенаправление и длительность задержки "
        "вне области прогноза. Обучение основано на данных 2023–2024 годов. "
        "Оперативная погода и текущая обстановка не учитываются."
    )
