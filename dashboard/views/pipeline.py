"""Read-only pipeline state and historical monitoring."""

import pandas as pd
import plotly.express as px
import streamlit as st

from flight_predict.pipeline import build_dag

from dashboard.components.charts import AMBER, BLUE, GREEN, RED, heading, plot
from dashboard.services.artifacts import latest_pipeline, read, report

STAGES = {
    "ingestion": "Bronze", "eda": "EDA", "etl": "Silver", "features": "Gold",
    "training": "Обучение", "validation": "Валидация", "release_lock": "Фиксация модели",
    "test_evaluation": "Тестовая оценка", "release_verification": "Проверка целостности",
}
STATES = {
    "SUCCESS": ("Выполнено", GREEN), "SKIPPED": ("Пропущено", BLUE),
    "RUNNING": ("Выполняется", BLUE), "PENDING": ("Ожидает выполнения", "#A8B7C8"),
    "FAILED": ("Ошибка", RED), "BLOCKED": ("Заблокировано", AMBER),
}
UNKNOWN = ("Нет данных", "#A8B7C8")
REASONS = {"verified_artifacts_and_config": "Артефакты и конфигурация проверены"}


def _graph(stages, dag):
    graph = [
        'digraph { bgcolor=transparent; rankdir=LR; nodesep=0.20; ranksep=0.25;',
        'node [shape=box, style="rounded,filled", fillcolor="#182538", fontname="Arial", margin="0.12,0.10"];',
        'edge [color="#8397B0"];',
    ]
    for stage, spec in dag.items():
        label, color = STATES.get(stages.get(stage, {}).get("status"), UNKNOWN)
        graph.append(f'{stage} [label="{STAGES[stage]}\\n{label}", color="{color}", fontcolor="{color}"];')
        for dependency in spec.dependencies:
            graph.append(f"{dependency} -> {stage};")
    return "\n".join([*graph, "}"])


def _pipeline():
    config = read("configs/pipeline.json")
    source, manifest, stages, metrics = latest_pipeline()
    dag = build_dag(include_eda=config["include_eda_in_default_run"])
    st.subheader("Последний запуск")
    st.caption(f"{source} ({manifest['run_id']})")
    a, b, c = st.columns(3)
    dag_version = {"fp008-v1": "Pipeline v1"}.get(config["pipeline_version"], config["pipeline_version"])
    a.metric("Версия DAG", dag_version, border=True)
    b.metric("Статус запуска", STATES.get(manifest["status"], UNKNOWN)[0], border=True)
    c.metric("Итоговая модель", "Logistic Regression v1", border=True)
    st.graphviz_chart(_graph(stages, dag))
    st.caption("Синий обозначает пропуск узла, зелёный обозначает выполнение.")
    verified = report("pipeline", "artifact_verification.json")
    stage_table = []
    for stage, spec in dag.items():
        entry = stages.get(stage, {})
        reason = entry.get("skip_reason", entry.get("reason"))
        stage_table.append({
            "Узел": STAGES[stage], "Зависимости": ", ".join(STAGES[key] for key in spec.dependencies),
            "Состояние": STATES.get(entry.get("status"), UNKNOWN)[0],
            "Причина": REASONS.get(reason, "См. журнал запуска" if reason else ""),
            "Время, с": entry.get("elapsed_seconds"),
            "Проверка": "Подтверждена" if reason == "verified_artifacts_and_config"
                        else "См. исторический отчёт" if stage in verified else "",
        })
    st.dataframe(pd.DataFrame(stage_table), hide_index=True)
    st.caption(f"Отпечаток конфигурации запуска {manifest['config_fingerprint']}")
    receipt = report("pipeline", "release_integrity.json")["receipt"]
    check_status = {"PASS": "пройдена", "FAIL": "ошибка"}.get(verified["status"], "нет данных")
    st.caption(f"Проверка файлов по историческому отчёту {check_status}.")
    st.caption(f"Отпечаток итоговой модели {receipt['config_fingerprint']}")

    a, b = st.columns([2, 1])
    with a:
        st.subheader("Историческое время выполнения")
        elapsed = report("pipeline", "summary.json")["historical_full_timings_seconds"]
        frame = pd.DataFrame([{"Узел": STAGES.get(key, "Оценка качества модели"), "Секунды": value}
                              for key, value in elapsed.items()])
        plot(px.bar(frame, x="Секунды", y="Узел", orientation="h", text_auto=".1f"), "pipeline-time")
    with b:
        st.subheader("Ресурсы запуска")
        resources = metrics.get("resources") or report("pipeline", "resource_metrics.json")["preflight_resources"]
        names = {"free_disk_bytes": "Свободный диск", "available_memory_bytes": "Доступная память",
                 "logical_cpus": "Логические CPU"}
        for key, label in names.items():
            if key in resources:
                value = resources[key]
                st.metric(label, f"{value / 2**30:.2f} ГиБ" if key.endswith("_bytes") else value)
        if not metrics.get("resources"):
            st.caption("Ресурсы при предварительной проверке")

    st.subheader("Проверка восстановления")
    recovery = report("pipeline", "recovery_test.json")
    st.caption(f"В контрольном прогоне сбой возник в узле {STAGES[recovery['failed_stage']]}.")
    st.dataframe(pd.DataFrame([
        {"Узел": STAGES[stage],
         "После сбоя": STATES.get(recovery["failed_run_statuses"].get(stage), UNKNOWN)[0],
         "После возобновления": STATES.get(recovery["resumed_run_statuses"].get(stage), UNKNOWN)[0]}
        for stage in recovery["stage_order"]
    ]), hide_index=True)
    st.caption(f"Сбой через {recovery['fail_elapsed_seconds']:.2f} с. Возобновление заняло {recovery['resume_elapsed_seconds']:.2f} с.")


def _monitoring():
    st.subheader("Мониторинг данных и прогнозов")
    st.caption("Исторические данные за 2023–2024 годы. Предупреждения основаны на инженерных порогах.")
    report_data = report("pipeline", "monitoring_report.json")
    splits = pd.DataFrame(report_data["data_splits"]).T.rename_axis("Выборка").reset_index()
    a, b, c = st.columns(3)
    a.metric("Пригодные записи Silver", f"{report_data['silver_eligible_share']:.2%}", border=True)
    b.metric("Количество признаков Gold", int(splits.feature_dimension.iloc[0]), border=True)
    c.metric("Недопустимые векторы Gold", int(splits.invalid_features.sum()), border=True)

    st.dataframe(splits.assign(
        positive_share=lambda df: df.positive_share.map("{:.2%}".format),
        imputed_duration_share=lambda df: df.imputed_duration_share.map("{:.7%}".format),
    )[["Выборка", "rows", "positive_share", "imputed_duration_count", "imputed_duration_share",
       "null_labels", "invalid_labels", "invalid_features"]].rename(columns={
           "rows": "Рейсы", "positive_share": "Доля задержек", "imputed_duration_count": "Импутации",
           "imputed_duration_share": "Доля импутаций", "null_labels": "Пустые метки",
           "invalid_labels": "Некорректные метки", "invalid_features": "Некорректные векторы",
       }), hide_index=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Категории OTHER в обучающей выборке")
        other = pd.DataFrame([{"Группа": label, "Доля": report_data["train_category_other_missing_shares"][f"{key}_OTHER"]}
                              for key, label in [("carrier", "Перевозчик"), ("origin", "Отправление"),
                                                 ("destination", "Назначение"), ("route", "Маршрут")]])
        plot(px.bar(other, x="Группа", y="Доля", text_auto=".1%"), "monitor-other", percent=True)
    with right:
        st.subheader("Распределение оценок риска")
        bins = report("model-evaluation", "calibration_statistics.csv").copy()
        bins["Доля"] = bins.rows / bins.groupby("split").rows.transform("sum")
        bins["Диапазон риска"] = bins.apply(lambda r: f'{r.bin_lower:.1f}–{r.bin_upper:.1f}', axis=1)
        plot(px.bar(bins, x="Диапазон риска", y="Доля", color="split", barmode="group",
                    hover_data=["rows"], labels={"split": "Выборка", "rows": "Рейсы"}),
             "monitor-scores", percent=True)

    st.subheader("Историческое качество")
    baseline = pd.DataFrame(report_data["prediction_baselines"]).T.rename_axis("Выборка").reset_index()
    st.dataframe(baseline.rename(columns={
        "rows": "Рейсы", "mean_score": "Средняя оценка риска", "alert_rate": "Доля прогнозов выше порога",
        "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision": "Precision", "recall": "Recall",
        "f1": "F1", "brier": "Brier", "ece": "ECE",
    }), hide_index=True)
    for alert in report_data["alerts"]:
        st.warning(alert["message"].replace("В train FP-005", "В обучающей выборке"))
    st.caption("Историческая доля входов с предупреждениями не измерялась.")
    st.subheader("Предупреждения в текущей сессии")
    totals = st.session_state.get("prediction_totals")
    if totals and totals["rows"]:
        st.metric("Прогнозы с предупреждениями", f"{totals['warned'] / totals['rows']:.1%}",
                  help=f"{totals['warned']} из {totals['rows']} прогнозов")
        if totals["codes"]:
            st.dataframe(pd.DataFrame(totals["codes"].most_common(), columns=["Код", "Количество"]),
                         hide_index=True)
    else:
        st.caption("Прогнозов в этой сессии пока нет.")


def render():
    heading("Конвейер и мониторинг", "Состояние девяти узлов Spark и качество данных")
    view = st.segmented_control("Состояние конвейера", ["Запуски", "Мониторинг"],
                               default="Запуски", label_visibility="collapsed")
    if view == "Мониторинг":
        _monitoring()
    else:
        _pipeline()
