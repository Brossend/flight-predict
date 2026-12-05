"""Publication-ready charts for FP-007 model evaluation, calibration, and error analysis."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from flight_predict.eda_figures import BLUE, DARK, ORANGE, SLATE, _canvas, _grid, _n, _save
from flight_predict.model_registry import read_json

GREEN = "#2c7a5b"
COLORS = {"lr": BLUE, "gbt": ORANGE, "dummy": SLATE}
LABELS = {"lr": "Logistic Regression", "gbt": "GBT", "dummy": "Dummy (train rate)"}


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _render_roc_curves(output: Path, roc_rows: list[dict], summary: dict) -> None:
    val_rows = summary["validation_rows"]
    auc_map = summary["validation_aucs"]
    fig, (axis,) = _canvas(
        "ROC-кривые моделей на validation",
        f"Временная validation · январь – июнь 2024 · n = {_n(val_rows)}",
    )
    axis.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1.2, alpha=0.7, label="Случайная база (AUC = 0.500)")
    for model_id in ("lr", "gbt", "dummy"):
        pts = [r for r in roc_rows if r["model_id"] == model_id]
        if not pts:
            continue
        fpr = [float(r["fpr"]) for r in pts]
        tpr = [float(r["tpr"]) for r in pts]
        roc_auc = auc_map[model_id]["spark_roc_auc"]
        axis.plot(
            fpr, tpr,
            color=COLORS[model_id],
            linewidth=2.2 if model_id == "lr" else 1.7,
            linestyle="-" if model_id != "dummy" else ":",
            label=f"{LABELS[model_id]} (ROC-AUC = {roc_auc:.4f})",
        )
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="False Positive Rate (доля ложных тревог)", ylabel="True Positive Rate (полнота / Recall)")
    axis.legend(frameon=False, loc="lower right")
    _grid(axis, "both")
    _save(fig, output, "01-roc-curves")


def _render_pr_curves(output: Path, pr_rows: list[dict], summary: dict, threshold_sel: dict) -> None:
    val_rows = summary["validation_rows"]
    pos_share = summary["validation_positive_share"]
    auc_map = summary["validation_aucs"]
    op = threshold_sel["optimal_f1"]

    fig, (axis,) = _canvas(
        "Precision-Recall кривые на validation",
        f"Временная validation · январь – июнь 2024 · n = {_n(val_rows)} · доля класса 1 = {pos_share:.2%}",
    )
    axis.axhline(
        pos_share, color=SLATE, linestyle="--", linewidth=1.4,
        label=f"Базовая доля задержек ({pos_share:.4f})",
    )
    for model_id in ("lr", "gbt", "dummy"):
        pts = [r for r in pr_rows if r["model_id"] == model_id]
        if not pts:
            continue
        rec = [float(r["recall"]) for r in pts]
        prec = [float(r["precision"]) for r in pts]
        pr_auc = auc_map[model_id]["spark_pr_auc"]
        axis.plot(
            rec, prec,
            color=COLORS[model_id],
            linewidth=2.2 if model_id == "lr" else 1.7,
            linestyle="-" if model_id != "dummy" else ":",
            label=f"{LABELS[model_id]} (PR-AUC = {pr_auc:.4f})",
        )
    axis.scatter(
        [op["recall"]], [op["precision"]],
        color=DARK, s=75, zorder=5,
        label=f"Рабочий порог LR = {op['threshold']:.3f} (P={op['precision']:.3f}, R={op['recall']:.3f})",
    )
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall (полнота)", ylabel="Precision (точность)")
    axis.legend(frameon=False, loc="upper right")
    _grid(axis, "both")
    _save(fig, output, "02-pr-curves")


def _render_threshold_curves(output: Path, thr_rows: list[dict], summary: dict, threshold_sel: dict) -> None:
    op = threshold_sel["optimal_f1"]
    thresholds = [float(r["threshold"]) for r in thr_rows]
    precision = [float(r["precision"]) for r in thr_rows]
    recall = [float(r["recall"]) for r in thr_rows]
    f1 = [float(r["f1"]) for r in thr_rows]
    bal_acc = [float(r["balanced_accuracy"]) for r in thr_rows]

    fig, (axis,) = _canvas(
        "Зависимость метрик Logistic Regression от порога",
        f"Временная validation · январь – июнь 2024 · правило: score > threshold · выбран порог {op['threshold']:.3f}",
    )
    axis.plot(thresholds, precision, color=BLUE, linewidth=2.0, label="Precision")
    axis.plot(thresholds, recall, color=ORANGE, linewidth=2.0, label="Recall")
    axis.plot(thresholds, f1, color=GREEN, linewidth=2.3, label="F1")
    axis.plot(thresholds, bal_acc, color=SLATE, linewidth=1.6, linestyle="--", label="Balanced accuracy")
    axis.axvline(op["threshold"], color=DARK, linestyle="--", linewidth=1.5, label=f"Рабочий порог ({op['threshold']:.3f})")
    axis.axvline(0.5, color=SLATE, linestyle=":", linewidth=1.2, label="Базовый порог (0.500)")
    axis.scatter([op["threshold"]], [op["f1"]], color=DARK, s=60, zorder=5)
    axis.annotate(
        f"max F1 = {op['f1']:.4f}",
        xy=(op["threshold"], op["f1"]),
        xytext=(op["threshold"] + 0.05, op["f1"] + 0.08),
        arrowprops={"arrowstyle": "->", "color": DARK, "lw": 1.0},
        fontsize=10, color=DARK,
    )
    axis.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Порог вероятности (threshold)", ylabel="Значение метрики")
    axis.legend(frameon=False, loc="upper right")
    _grid(axis, "both")
    _save(fig, output, "03-threshold-metrics")


def _draw_confusion(axis, tp: int, fp: int, tn: int, fn: int, title: str) -> None:
    matrix = np.array([[tn, fp], [fn, tp]], dtype=float)
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for actual in (0, 1):
        for pred in (0, 1):
            ratio = shares[actual, pred]
            axis.text(
                pred, actual,
                f"{_n(matrix[actual, pred])}\n({ratio:.1%})",
                ha="center", va="center",
                color="white" if ratio > 0.58 else DARK,
                fontsize=10.5, weight="bold",
            )
    axis.set(
        title=title,
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Прогноз: 0", "Прогноз: 1"],
        yticklabels=["Факт: 0", "Факт: 1"],
    )


def _render_test_confusion(output: Path, test_metrics: dict) -> None:
    fig, (axis,) = _canvas(
        "Матрица ошибок Logistic Regression на test",
        f"Независимый test · июль – декабрь 2024 · n = {_n(test_metrics['rows'])} · порог {test_metrics['threshold']:.3f} (score > threshold)",
    )
    _draw_confusion(
        axis,
        test_metrics["tp"], test_metrics["fp"], test_metrics["tn"], test_metrics["fn"],
        f"Precision = {test_metrics['precision']:.4f} · Recall = {test_metrics['recall']:.4f} · F1 = {test_metrics['f1']:.4f}",
    )
    _save(fig, output, "04-test-confusion-matrix")


def _render_validation_confusion_comparison(output: Path, val_metrics: dict, threshold_sel: dict) -> None:
    op = threshold_sel["optimal_f1"]
    default = threshold_sel["alternatives"]["default_0_5"]
    fig, axes = _canvas(
        "Сравнение матриц ошибок на validation",
        f"Временная validation · январь – июнь 2024 · n = {_n(val_metrics['rows'])} · Logistic Regression (0,5 против {op['threshold']:.3f})",
        columns=2,
    )
    _draw_confusion(
        axes[0], default["tp"], default["fp"], default["tn"], default["fn"],
        f"Порог 0.500 (F1 = {default['f1']:.4f}, Recall = {default['recall']:.4f})",
    )
    _draw_confusion(
        axes[1], op["tp"], op["fp"], op["tn"], op["fn"],
        f"Рабочий порог {op['threshold']:.3f} (F1 = {op['f1']:.4f}, Recall = {op['recall']:.4f})",
    )
    _save(fig, output, "05-validation-confusion-comparison")


def _render_validation_vs_test(output: Path, val_metrics: dict, test_metrics: dict) -> None:
    keys = [
        ("positive_share", "Доля класса 1"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("balanced_accuracy", "Balanced acc."),
        ("alert_rate", "Доля предупреждений"),
    ]
    x = np.arange(len(keys))
    val_vals = [val_metrics[k] for k, _ in keys]
    test_vals = [test_metrics[k] for k, _ in keys]
    fig, (axis,) = _canvas(
        "Сравнение итоговых метрик validation и test",
        f"Logistic Regression · порог {test_metrics['threshold']:.3f} · val (янв–июн 2024) против test (июл–дек 2024)",
    )
    b1 = axis.bar(x - 0.19, val_vals, 0.38, color=BLUE, label="Validation (янв–июн 2024)")
    b2 = axis.bar(x + 0.19, test_vals, 0.38, color=ORANGE, label="Test (июл–дек 2024)")
    axis.bar_label(b1, fmt="%.3f", padding=3, fontsize=8.5)
    axis.bar_label(b2, fmt="%.3f", padding=3, fontsize=8.5)
    axis.set_xticks(x, [label for _, label in keys], rotation=15, ha="right")
    axis.set_ylim(0, max(max(val_vals), max(test_vals)) * 1.18)
    axis.set_ylabel("Значение")
    axis.legend(frameon=False, loc="upper right")
    _grid(axis)
    _save(fig, output, "06-validation-vs-test")


def _render_reliability_diagram(output: Path, cal_rows: list[dict], val_metrics: dict, test_metrics: dict) -> None:
    fig, (axis_top, axis_bot) = plt.subplots(
        2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [2.4, 1.0]}, sharex=True,
    )
    fig.subplots_adjust(left=0.105, right=0.94, top=0.82, bottom=0.11, hspace=0.12)
    fig.text(0.06, 0.94, "Калибровка оценок вероятности (Reliability Diagram)", size=21, weight="bold", color=DARK)
    fig.text(
        0.06, 0.89,
        f"10 равномерных интервалов [0, 1] · Validation ECE = {val_metrics['ece']:.5f}, Brier = {val_metrics['brier']:.5f} · "
        f"Test ECE = {test_metrics['ece']:.5f}, Brier = {test_metrics['brier']:.5f}",
        size=10.5, color=SLATE,
    )

    axis_top.plot([0, 1], [0, 1], color=SLATE, linestyle="--", linewidth=1.3, label="Идеальная калибровка (y = x)")
    centers = [0.05 + 0.1 * i for i in range(10)]
    for split_id, color, label in (
        ("validation", BLUE, "Validation (янв–июн 2024)"),
        ("test", ORANGE, "Test (июл–дек 2024)"),
    ):
        pts = [r for r in cal_rows if r["split"] == split_id and int(r["rows"]) > 0]
        xs = [float(r["mean_score"]) for r in pts]
        ys = [float(r["observed_rate"]) for r in pts]
        axis_top.plot(xs, ys, color=color, marker="o", markersize=6, linewidth=2.0, label=label)

    axis_top.set(xlim=(0, 1), ylim=(0, 1), ylabel="Фактическая доля задержек")
    axis_top.legend(frameon=False, loc="upper left")
    _grid(axis_top, "both")

    val_bins = [r for r in cal_rows if r["split"] == "validation"]
    test_bins = [r for r in cal_rows if r["split"] == "test"]
    axis_bot.bar(np.array(centers) - 0.018, [int(r["rows"]) / 1e6 for r in val_bins], width=0.035, color=BLUE, alpha=0.85, label="Validation")
    axis_bot.bar(np.array(centers) + 0.018, [int(r["rows"]) / 1e6 for r in test_bins], width=0.035, color=ORANGE, alpha=0.85, label="Test")
    axis_bot.set(xlabel="Прогнозный score (среднее по интервалу / центр бина)", ylabel="Рейсы, млн")
    axis_bot.legend(frameon=False, loc="upper right")
    _grid(axis_bot, "y")
    _save(fig, output, "07-reliability-diagram")


def _render_monthly_test(output: Path, monthly_rows: list[dict], test_metrics: dict) -> None:
    months = [r["flight_month"] for r in monthly_rows]
    x = np.arange(len(months))
    fig, axes = _canvas(
        "Качество модели по месяцам test",
        f"Независимый test · июль – декабрь 2024 · порог {test_metrics['threshold']:.3f} · Logistic Regression",
        columns=2,
    )
    ax0, ax1 = axes
    ax0.plot(x, [float(r["roc_auc"]) for r in monthly_rows], color=BLUE, marker="o", linewidth=2.0, label="ROC-AUC")
    ax0.plot(x, [float(r["pr_auc"]) for r in monthly_rows], color=ORANGE, marker="s", linewidth=2.0, label="PR-AUC")
    ax0.plot(x, [float(r["f1"]) for r in monthly_rows], color=GREEN, marker="^", linewidth=2.0, label="F1")
    ax0.set(xticks=x, xticklabels=months, ylim=(0, 0.8), xlabel="Месяц test", ylabel="Значение метрики", title="Ранжирование и F1")
    ax0.legend(frameon=False, loc="upper right")
    _grid(ax0, "both")

    ax1.plot(x, [float(r["positive_rate"]) for r in monthly_rows], color=DARK, marker="o", linewidth=2.0, label="Доля задержек")
    ax1.plot(x, [float(r["alert_rate"]) for r in monthly_rows], color=BLUE, marker="s", linewidth=2.0, label="Доля предупреждений")
    ax1.plot(x, [float(r["recall"]) for r in monthly_rows], color=ORANGE, marker="^", linewidth=1.8, linestyle="--", label="Recall")
    ax1.yaxis.set_major_formatter(PercentFormatter(1))
    ax1.set(xticks=x, xticklabels=months, ylim=(0, 0.8), xlabel="Месяц test", ylabel="Доля рейсов", title="Баланс задержек, тревог и полноты")
    ax1.legend(frameon=False, loc="upper right")
    _grid(ax1, "both")
    _save(fig, output, "08-monthly-test-metrics")


def _render_error_analysis(output: Path, error_rows: list[dict], test_metrics: dict) -> None:
    carriers = [
        r for r in error_rows
        if r["dimension"] == "carrier" and r["sufficient_rows"] in (True, "True", "true")
    ]
    carriers.sort(key=lambda r: float(r["f1"]))

    hours = [r for r in error_rows if r["dimension"] == "scheduled_departure_hour"]
    hours.sort(key=lambda r: int(r["group_value"]))

    fig, axes = _canvas(
        "Анализ ошибок по перевозчикам и часу вылета на test",
        f"Независимый test · июль – декабрь 2024 · порог {test_metrics['threshold']:.3f} · группы ≥ 1 000 рейсов",
        columns=2,
        height=6.5,
    )
    ax0, ax1 = axes
    y_pos = np.arange(len(carriers))
    ax0.barh(y_pos, [float(r["f1"]) for r in carriers], color=BLUE, height=0.65, label="F1")
    ax0.scatter([float(r["positive_rate"]) for r in carriers], y_pos, color=ORANGE, s=36, zorder=4, label="Доля задержек")
    ax0.set_yticks(y_pos, [f"{r['group_value']} ({_n(int(r['rows']))})" for r in carriers], fontsize=8.5)
    ax0.set(xlim=(0, 0.65), xlabel="F1 / доля задержек", title="По перевозчикам")
    ax0.legend(frameon=False, loc="lower right")
    _grid(ax0, "x")

    hx = [int(r["group_value"]) for r in hours]
    ax1.plot(hx, [float(r["recall"]) for r in hours], color=ORANGE, marker="o", linewidth=2.0, label="Recall")
    ax1.plot(hx, [float(r["precision"]) for r in hours], color=BLUE, marker="s", linewidth=2.0, label="Precision")
    ax1.plot(hx, [float(r["f1"]) for r in hours], color=GREEN, marker="^", linewidth=2.0, label="F1")
    ax1.plot(hx, [float(r["positive_rate"]) for r in hours], color=SLATE, linestyle="--", linewidth=1.6, label="Доля задержек")
    ax1.set(xlim=(0, 23), ylim=(0, 1.0), xticks=range(0, 24, 3), xlabel="Плановый час вылета (местное время)", ylabel="Доля / метрика", title="По плановому часу вылета")
    ax1.legend(frameon=False, loc="upper left")
    _grid(ax1, "both")
    fig.subplots_adjust(left=0.14, wspace=0.28)
    _save(fig, output, "09-error-analysis")


def render_figures(report_dir: Path) -> list[str]:
    """Render all FP-007 PNG and SVG charts from exported report tables."""
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = read_json(report_dir / "summary.json")
    threshold_sel = read_json(report_dir / "threshold_selection.json")
    val_metrics = read_json(report_dir / "validation_metrics.json")
    test_metrics = read_json(report_dir / "test_metrics.json")
    roc_rows = _read_csv(report_dir / "roc_curve.csv")
    pr_rows = _read_csv(report_dir / "precision_recall_curve.csv")
    thr_rows = _read_csv(report_dir / "threshold_metrics.csv")
    cal_rows = _read_csv(report_dir / "calibration_statistics.csv")
    monthly_rows = _read_csv(report_dir / "monthly_test_metrics.csv")
    error_rows = _read_csv(report_dir / "error_analysis.csv")

    _render_roc_curves(figures_dir, roc_rows, summary)
    _render_pr_curves(figures_dir, pr_rows, summary, threshold_sel)
    _render_threshold_curves(figures_dir, thr_rows, summary, threshold_sel)
    _render_test_confusion(figures_dir, test_metrics)
    _render_validation_confusion_comparison(figures_dir, val_metrics, threshold_sel)
    _render_validation_vs_test(figures_dir, val_metrics, test_metrics)
    _render_reliability_diagram(figures_dir, cal_rows, val_metrics, test_metrics)
    _render_monthly_test(figures_dir, monthly_rows, test_metrics)
    _render_error_analysis(figures_dir, error_rows, test_metrics)
    return sorted(path.name for path in figures_dir.glob("*.png"))
