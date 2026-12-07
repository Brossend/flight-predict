"""Render pipeline architecture, execution, recovery, and monitoring charts."""

from pathlib import Path

import matplotlib.patches as patches
import numpy as np

from flight_predict.eda_figures import BLUE, DARK, GRID, ORANGE, SLATE, _canvas, _grid, _save
from flight_predict.model_registry import read_json

GREEN = "#2c7a5b"
RED = "#b42318"
AMBER = "#b45309"
STATUS_LABELS = {
    "SUCCESS": "Выполнено", "SKIPPED": "Пропущено", "FAILED": "Ошибка",
    "BLOCKED": "Заблокировано", "PENDING": "Ожидает выполнения", "RUNNING": "Выполняется",
}


def _draw_box(axis, x: float, y: float, w: float, h: float, title: str, subtitle: str, *, face: str, edge: str) -> None:
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=face, edgecolor=edge, linewidth=1.6,
    )
    axis.add_patch(box)
    axis.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=10, weight="bold", color=DARK)
    axis.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=8.3, color=SLATE)


def _arrow(axis, x1: float, y1: float, x2: float, y2: float, *, color: str = SLATE, style: str = "-") -> None:
    axis.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.5, "linestyle": style, "shrinkA": 2, "shrinkB": 2},
    )


def _render_pipeline_dag(output: Path) -> None:
    fig, (axis,) = _canvas(
        "Логический DAG и архитектура ML-пайплайна FlightPredict",
        "Валидация, независимая оценка и защита рабочих артефактов",
        height=6.6,
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    nodes = {
        "ingestion": (0.02, 0.56, 0.16, 0.16, "1. ingestion", "24 BTS ZIP + manifest"),
        "eda": (0.02, 0.18, 0.16, 0.16, "2. eda (ветка)", "Сводки о данных"),
        "etl": (0.22, 0.56, 0.16, 0.16, "3. etl", "Silver fp004-v1"),
        "features": (0.42, 0.56, 0.16, 0.16, "4. features", "Gold + 110d fp005-v1"),
        "training": (0.22, 0.18, 0.16, 0.16, "5. training", "Dummy / LR / GBT"),
        "validation": (0.42, 0.18, 0.16, 0.16, "6. validation", "Порог 0,225 + калибр."),
        "release_lock": (0.63, 0.18, 0.17, 0.16, "7. release_lock", "Манифест до test"),
        "test_evaluation": (0.63, 0.56, 0.17, 0.16, "8. test_evaluation", "Оценка test + отчёт"),
        "release_verification": (0.83, 0.37, 0.15, 0.16, "9. verify", "SHA-256 квитанция"),
    }

    boundary = patches.FancyBboxPatch(
        (0.605, 0.08), 0.215, 0.33,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#eef6f8", edgecolor=BLUE, linestyle="--", linewidth=1.4,
    )
    axis.add_patch(boundary)
    axis.text(0.712, 0.11, "Граница до test (release lock)", ha="center", va="center", fontsize=8.8, color=BLUE, weight="bold")

    for sid, (x, y, w, h, title, sub) in nodes.items():
        face = "#fdf3ef" if sid in ("release_lock", "test_evaluation", "release_verification") else "#f3f7f9"
        edge = ORANGE if sid in ("release_lock", "test_evaluation", "release_verification") else BLUE
        _draw_box(axis, x, y, w, h, title, sub, face=face, edge=edge)

    _draw_box(axis, 0.83, 0.11, 0.15, 0.15, "Сбой", "Возобновление", face="#fef2f2", edge=RED)

    _arrow(axis, 0.10, 0.56, 0.10, 0.34)
    _arrow(axis, 0.18, 0.64, 0.22, 0.64)
    _arrow(axis, 0.38, 0.64, 0.42, 0.64)
    _arrow(axis, 0.50, 0.56, 0.30, 0.34)
    _arrow(axis, 0.38, 0.26, 0.42, 0.26)
    _arrow(axis, 0.58, 0.26, 0.63, 0.26)
    _arrow(axis, 0.715, 0.34, 0.715, 0.56, color=ORANGE)
    _arrow(axis, 0.58, 0.64, 0.63, 0.64)
    _arrow(axis, 0.80, 0.64, 0.905, 0.53)
    _arrow(axis, 0.80, 0.26, 0.83, 0.43)
    _arrow(axis, 0.715, 0.56, 0.83, 0.19, color=RED, style="--")

    _save(fig, output, "01-pipeline-dag")


def _render_run_statuses_and_timings(output: Path, summary: dict, stage_rows: list[dict]) -> None:
    fig, axes = _canvas(
        "Время выполнения конвейера",
        "Полные вычисления на 13,9 млн строк, проверка артефактов и синтетический прогон",
        columns=2,
        height=6.2,
    )
    ax0, ax1 = axes

    hist_labels = ["Загрузка", "Анализ", "Silver", "Gold", "Обучение", "Оценка"]
    hist_secs = [
        summary["historical_full_timings_seconds"]["ingestion"],
        summary["historical_full_timings_seconds"]["eda"],
        summary["historical_full_timings_seconds"]["etl"],
        summary["historical_full_timings_seconds"]["features"],
        summary["historical_full_timings_seconds"]["training"],
        summary["historical_full_timings_seconds"]["evaluation"],
    ]
    x0 = np.arange(len(hist_labels))
    bars0 = ax0.bar(x0, hist_secs, color=BLUE, width=0.58)
    ax0.bar_label(bars0, fmt="%.0f с", padding=4, fontsize=8.5)
    ax0.set(xticks=x0, xticklabels=hist_labels, ylim=(0, max(hist_secs) * 1.18), ylabel="Время, с",
            title="Исторические полные вычисления (13,9 млн записей)")
    _grid(ax0)

    sc_labels = [
        f"Plan\n(пропуск {summary['scenarios']['plan']['skipped_count']}/9)",
        "Verify\n(полная проверка)",
        f"Run (идемпот.)\n(пропуск {summary['scenarios']['idempotent_run']['skipped_count']}/9)",
        f"Синтетика\n(сквозной {summary['scenarios']['synthetic_run']['executed_count']}/8)",
        "Resume после\nсбоя (синтет.)",
    ]
    sc_secs = [
        summary["scenarios"]["plan"]["elapsed_seconds"],
        summary["scenarios"]["verify"]["elapsed_seconds"],
        summary["scenarios"]["idempotent_run"]["elapsed_seconds"],
        summary["scenarios"]["synthetic_run"]["elapsed_seconds"],
        summary["scenarios"]["recovery"]["resume_elapsed_seconds"],
    ]
    sc_colors = [SLATE, BLUE, GREEN, ORANGE, AMBER]
    y1 = np.arange(len(sc_labels))
    bars1 = ax1.barh(y1, sc_secs, color=sc_colors, height=0.58)
    ax1.bar_label(bars1, fmt="%.2f с", padding=4, fontsize=8.5)
    ax1.set(yticks=y1, yticklabels=sc_labels, xlim=(0, max(sc_secs) * 1.25), xlabel="Время, с",
            title="Замеры выполнения конвейера")
    _grid(ax1, "x")
    fig.subplots_adjust(left=0.08, right=0.96, wspace=0.38)
    _save(fig, output, "02-run-statuses-and-timings")


def _render_error_recovery_flow(output: Path, recovery: dict) -> None:
    stages = recovery["stage_order"]
    before = recovery["failed_run_statuses"]
    after = recovery["resumed_run_statuses"]

    fig, (axis,) = _canvas(
        "Обработка сбоя и возобновление синтетического пайплайна",
        f"Сбой в узле {recovery['failed_stage']}. Зависимые узлы заблокированы до возобновления.",
        height=5.8,
    )
    axis.set_xlim(0, len(stages))
    axis.set_ylim(0, 2.4)
    axis.axis("off")

    status_colors = {
        "SUCCESS": ("#e6f4ea", GREEN),
        "SKIPPED": ("#eef6f8", BLUE),
        "FAILED": ("#fef2f2", RED),
        "BLOCKED": ("#fff7ed", AMBER),
        "PENDING": ("#f1f5f9", SLATE),
    }

    axis.text(-0.05, 1.78, "После сбоя", ha="right", va="center", fontsize=10, weight="bold", color=DARK)
    axis.text(-0.05, 0.72, "После\nвозобновления", ha="right", va="center", fontsize=10, weight="bold", color=DARK)

    for idx, stage_id in enumerate(stages):
        x = idx + 0.08
        w = 0.84
        for row_y, status_map in ((1.45, before), (0.40, after)):
            status = status_map[stage_id]
            face, edge = status_colors[status]
            _draw_box(axis, x, row_y, w, 0.65, stage_id.replace("_", "\n"), STATUS_LABELS[status],
                      face=face, edge=edge)
            if idx < len(stages) - 1:
                _arrow(axis, x + w, row_y + 0.325, idx + 1.08, row_y + 0.325, color=edge)

    fig.subplots_adjust(left=0.11, right=0.98)
    _save(fig, output, "03-error-recovery-flow")


def _render_monitoring_report(output: Path, monitoring: dict) -> None:
    fig, axes = _canvas(
        "Мониторинг качества данных Gold и прогнозных оценок",
        "Исторические показатели и синтетическая проверка по инженерным порогам",
        columns=2,
        height=6.1,
    )
    ax0, ax1 = axes

    other_shares = monitoring["train_category_other_missing_shares"]
    items = [
        ("Carrier\nOTHER", other_shares.get("carrier_OTHER", 0.0)),
        ("Origin\nOTHER", other_shares.get("origin_OTHER", 0.0)),
        ("Dest\nOTHER", other_shares.get("destination_OTHER", 0.0)),
        ("Route\nOTHER", other_shares.get("route_OTHER", 0.0)),
        ("Imputed\n(n=1)", monitoring["data_splits"]["train"]["imputed_duration_share"]),
    ]
    x0 = np.arange(len(items))
    vals0 = [v for _, v in items]
    bars0 = ax0.bar(x0, vals0, color=[BLUE, BLUE, BLUE, SLATE, ORANGE], width=0.55)
    ax0.bar_label(bars0, labels=[f"{v:.2%}" if v >= 0.001 else f"{v:.5%}" for v in vals0], padding=4, fontsize=8.5)
    ax0.set(xticks=x0, xticklabels=[k for k, _ in items], ylim=(0, 1.12), ylabel="Доля записей",
            title="Категории OTHER и импутация длительности")
    _grid(ax0)

    val_b = monitoring["prediction_baselines"]["validation"]
    test_b = monitoring["prediction_baselines"]["test"]
    metrics = [
        ("Средний\nscore", val_b["mean_score"], test_b["mean_score"]),
        ("Доля\nтревог", val_b["alert_rate"], test_b["alert_rate"]),
        ("ROC-AUC", val_b["roc_auc"], test_b["roc_auc"]),
        ("PR-AUC", val_b["pr_auc"], test_b["pr_auc"]),
        ("ECE", val_b["ece"], test_b["ece"]),
    ]
    x1 = np.arange(len(metrics))
    b1 = ax1.bar(x1 - 0.18, [m[1] for m in metrics], 0.36, color=BLUE, label="Validation (янв–июн 2024)")
    b2 = ax1.bar(x1 + 0.18, [m[2] for m in metrics], 0.36, color=ORANGE, label="Test (июл–дек 2024)")
    ax1.bar_label(b1, fmt="%.3f", padding=3, fontsize=8)
    ax1.bar_label(b2, fmt="%.3f", padding=3, fontsize=8)
    ax1.set(xticks=x1, xticklabels=[m[0] for m in metrics], ylim=(0, 0.78), ylabel="Значение",
            title="Сдвиг прогнозных оценок и метрик")
    ax1.legend(frameon=False, loc="upper right")
    _grid(ax1)
    _save(fig, output, "04-monitoring-report")


def render_figures(report_dir: Path) -> list[str]:
    """Render all PNG and SVG charts from exported artifacts."""
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = read_json(report_dir / "summary.json")
    recovery = read_json(report_dir / "recovery_test.json")
    monitoring = read_json(report_dir / "monitoring_report.json")
    _render_pipeline_dag(figures_dir)
    _render_run_statuses_and_timings(figures_dir, summary, [])
    _render_error_recovery_flow(figures_dir, recovery)
    _render_monitoring_report(figures_dir, monitoring)
    return sorted(path.name for path in figures_dir.glob("*.png"))


if __name__ == "__main__":
    render_figures(Path("docs/fp-008"))
