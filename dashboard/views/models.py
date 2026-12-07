"""Published model evaluations and an independent validation threshold explorer."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import AMBER, COLORS, count, heading, metric, plot
from dashboard.services.artifacts import report

NAMES = {"dummy": "Dummy", "lr": "Logistic Regression", "gbt": "Gradient Boosted Trees",
         "gbt_pilot": "GBT (пилот)"}
METRICS = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "accuracy": "Accuracy",
           "balanced_accuracy": "Balanced accuracy", "precision": "Precision", "recall": "Recall",
           "f1": "F1", "brier": "Brier"}
THRESHOLD_METRICS = ["precision", "recall", "f1", "accuracy", "balanced_accuracy", "alert_rate"]
DISPLAY = {**METRICS, "alert_rate": "Доля предупреждений", "threshold": "Порог"}


def model_comparison():
    metrics = report("model-training", "validation_metrics.csv")
    training = report("model-training", "experiment_results.csv")
    cols = ["id", "train_rows", "fit_seconds", "model_bytes"]
    return metrics.merge(training[cols], on="id", validate="one_to_one").assign(
        Модель=lambda table: table["id"].map(NAMES),
    )


def threshold_row(table, threshold):
    return table.iloc[(table["threshold"] - threshold).abs().argmin()]


def comparison():
    st.subheader("Сравнение экспериментов")
    st.caption("Валидационная выборка. Метрики классификации рассчитаны при пороге 0,5.")
    data = model_comparison()
    full = data.loc[data["id"].ne("gbt_pilot")]
    a, b = st.columns([2, 1])
    with a:
        chart = px.bar(full.rename(columns=METRICS), x="Модель", y=["ROC-AUC", "PR-AUC"],
                       barmode="group", text_auto=".3f",
                       labels={"variable": "Метрика", "value": "Значение"})
        chart.update_yaxes(range=[0, 1])
        plot(chart, "model-auc", height=305)
    with b:
        st.markdown("**Ресурсы обучения**")
        st.dataframe(full[["Модель", "train_rows", "fit_seconds", "model_bytes"]].rename(columns={
            "train_rows": "Строки обучения", "fit_seconds": "Обучение, с", "model_bytes": "Модель, байт",
        }), hide_index=True)
    st.dataframe(full[["Модель", *METRICS]].rename(columns=METRICS), hide_index=True)
    with st.expander("Пилотный GBT на подвыборке обучения"):
        st.dataframe(data.loc[data["id"].eq("gbt_pilot"),
                     ["Модель", *METRICS, "train_rows", "fit_seconds", "model_bytes"]].rename(columns={
                         **METRICS, "train_rows": "Строки обучения", "fit_seconds": "Обучение, с",
                         "model_bytes": "Модель, байт",
                     }), hide_index=True)

    left, right = st.columns(2)
    for col, filename, title, x, y, labels in [
        (left, "roc_curve.csv", "ROC на валидационной выборке", "fpr", "tpr",
         {"fpr": "Доля ложноположительных", "tpr": "Доля истинноположительных"}),
        (right, "precision_recall_curve.csv", "Precision-Recall на валидационной выборке", "recall", "precision",
         {"recall": "Recall", "precision": "Precision"}),
    ]:
        with col:
            st.subheader(title)
            points = report("model-evaluation", filename).assign(Модель=lambda frame: frame.model_id.map(NAMES))
            chart = px.line(points, x=x, y=y, color="Модель", hover_data=["threshold"], labels=labels,
                            color_discrete_sequence=COLORS)
            chart.update_xaxes(range=[0, 1])
            chart.update_yaxes(range=[0, 1])
            plot(chart, filename)
    st.caption("Кривые рассчитаны на валидационной выборке.")

    st.subheader("Важность признаков GBT")
    importance = report("model-training", "gbt_feature_importance.csv")
    importance = importance.loc[importance.id.eq("gbt")].nlargest(12, "importance")
    chart = px.bar(importance, x="importance", y="component", orientation="h",
                   labels={"importance": "Важность", "component": "Признак"})
    chart.update_yaxes(autorange="reversed")
    plot(chart, "gbt-importance", height=410)


def thresholds(release):
    st.subheader("Исследовательский порог")
    st.caption("Ползунок показывает метрики на валидационной выборке.")
    table = report("model-evaluation", "threshold_metrics.csv")
    accepted = float(release["threshold"])
    selected = st.slider("Порог на валидационной выборке", 0.0, 1.0, accepted, 0.001, format="%.3f")
    row = threshold_row(table, selected)
    st.caption(f"Рабочий порог модели {accepted:.3f}. Правило {release['classification_rule']}.")
    for col, key in zip(st.columns(6), THRESHOLD_METRICS):
        col.metric(DISPLAY[key], f"{row[key]:.2%}", border=True)
    chart = px.line(table.rename(columns=DISPLAY), x="Порог", y=[DISPLAY[k] for k in THRESHOLD_METRICS],
                    labels={"variable": "Метрика", "value": "Значение"}, color_discrete_sequence=COLORS)
    chart.add_vline(x=accepted, line_dash="dash", line_color=AMBER, annotation_text="Рабочий порог")
    if selected != accepted:
        chart.add_vline(x=selected, line_dash="dot", annotation_text="Выбранный порог")
    plot(chart, "validation-thresholds", percent=True, height=320)
    st.caption("TP, FP, TN и FN для выбранного порога")
    st.dataframe(pd.DataFrame([{key.upper(): int(row[key]) for key in ("tp", "fp", "tn", "fn")}]),
                 hide_index=True)


def confusion_matrix(data, key):
    chart = go.Figure(go.Heatmap(
        z=[[data["tn"], data["fp"]], [data["fn"], data["tp"]]],
        x=["Класс 0", "Класс 1"], y=["Факт 0", "Факт 1"],
        text=[[f"TN · {count(int(data['tn']))}", f"FP · {count(int(data['fp']))}"],
              [f"FN · {count(int(data['fn']))}", f"TP · {count(int(data['tp']))}"]],
        texttemplate="%{text}", colorscale=[[0, "#192D48"], [1, "#3975B4"]], showscale=False,
    ))
    chart.update_xaxes(title="Прогноз")
    chart.update_yaxes(autorange="reversed")
    plot(chart, key, height=235)


def accepted_model(release):
    st.subheader("Итоговая модель")
    validation, test = (report("model-evaluation", f"{name}_metrics.json") for name in ("validation", "test"))
    for col, (label, key) in zip(st.columns(4), [
        ("ROC-AUC на тестовой выборке", "roc_auc"), ("PR-AUC на тестовой выборке", "pr_auc"),
        ("F1 на тестовой выборке", "f1"), ("ECE на тестовой выборке", "ece"),
    ]):
        col.metric(label, metric(test[key]), border=True)
    st.caption(f"Logistic Regression v1 при пороге {release['threshold']:.3f}")
    st.dataframe(pd.DataFrame([
        {"Выборка": name, **{label: data[key] for key, label in METRICS.items()}, "ECE": data["ece"]}
        for name, data in [("Валидация", validation), ("Тест", test)]
    ]), hide_index=True)
    for col, (name, data) in zip(st.columns(2), [("валидация", validation), ("тест", test)]):
        with col:
            st.markdown(f"**Матрица ошибок ({name})**")
            confusion_matrix(data, f"matrix-{name}")
    with st.expander("Матрицы ошибок на валидации при пороге 0,5"):
        matrices = report("model-training", "confusion_matrices.csv")
        choice = st.selectbox("Эксперимент", list(NAMES), format_func=NAMES.get)
        confusion_matrix(matrices.loc[matrices.id.eq(choice)].iloc[0], "matrix-experiment")

    st.subheader("Калибровка на валидационной и тестовой выборках")
    calibration = report("model-evaluation", "calibration_statistics.csv").query("rows > 0")
    chart = px.line(calibration, x="mean_score", y="observed_rate", color="split",
                    markers=True, hover_data=["rows"], color_discrete_sequence=COLORS,
                    labels={"mean_score": "Средняя оценка риска", "observed_rate": "Фактическая доля задержек",
                            "split": "Выборка", "rows": "Рейсы"})
    chart.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dot", "color": "#8799B1"})
    chart.update_xaxes(range=[0, 1], tickformat=".0%")
    chart.update_yaxes(range=[0, 1])
    plot(chart, "reliability", percent=True)
    st.caption("ECE измеряет средневзвешенную разницу между оценкой риска и фактической долей задержек по интервалам риска.")

    st.subheader("Качество по месяцам на тестовой выборке")
    months = report("model-evaluation", "monthly_test_metrics.csv").rename(columns=METRICS)
    chosen = st.multiselect("Метрики по месяцам", list(METRICS.values()), default=["ROC-AUC", "PR-AUC", "F1"])
    if chosen:
        chart = px.line(months, x="flight_month", y=chosen, markers=True, hover_data=["rows"],
                        labels={"flight_month": "Месяц", "value": "Значение", "variable": "Метрика",
                                "rows": "Рейсы"})
        plot(chart, "quality-monthly")
    st.subheader("Ошибки по группам на тестовой выборке")
    groups = report("model-evaluation", "error_analysis.csv")
    group_names = {"month": "Месяц", "carrier": "Перевозчик", "origin": "Аэропорт отправления",
                   "destination": "Аэропорт назначения", "distance_band": "Расстояние",
                   "score_band": "Диапазон оценки риска", "departure_hour": "Час вылета",
                   "scheduled_departure_hour": "Час вылета", "day_of_week": "День недели",
                   "carrier_other": "Перевозчик (OTHER)", "origin_other": "Отправление (OTHER)",
                   "destination_other": "Назначение (OTHER)", "route_other": "Маршрут (OTHER)"}
    dimension = st.selectbox("Группа", list(groups.dimension.unique()),
                             format_func=lambda name: group_names.get(name, name))
    visible = groups.loc[groups.dimension.eq(dimension)]
    st.dataframe(visible[["group_value", "rows", "actual_delays", "fp", "fn", "recall", "f1",
                          "sufficient_rows", "sufficient_positives"]].rename(columns={
                              **METRICS, "group_value": "Категория", "rows": "Рейсы",
                              "actual_delays": "Задержки", "sufficient_rows": "Достаточно рейсов",
                              "sufficient_positives": "Достаточно задержек",
                          }), hide_index=True)


def render():
    heading("Модели машинного обучения", "Сравнение экспериментов и оценка итоговой модели")
    release = report("model-evaluation", "release_manifest.json")
    tab = st.segmented_control(
        "Анализ качества", ["Сравнение", "Анализ порога", "Итоговая модель"],
        default="Сравнение", label_visibility="collapsed",
    )
    if tab == "Анализ порога":
        thresholds(release)
    elif tab == "Итоговая модель":
        accepted_model(release)
    else:
        comparison()
