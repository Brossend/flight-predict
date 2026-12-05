"""Render FP-006 aggregate charts in the project report style."""

import numpy as np

from flight_predict.eda_figures import BLUE, ORANGE, SLATE, _canvas, _grid, _n, _save

LABELS = {"dummy": "Dummy", "lr": "Logistic Regression", "gbt": "GBT", "gbt_pilot": "GBT · пилот"}


def render_figures(output, records, evaluations):
    output.mkdir(parents=True, exist_ok=True)
    labels = [LABELS[row["id"]] for row in records]
    x = np.arange(len(records))
    subtitle = f"Временная validation · январь – июнь 2024 · n = {_n(records[0]['metrics']['rows'])}"
    for stem, title, keys in (
        ("01-auc", "Ранжирование риска задержки", ("roc_auc", "pr_auc")),
        ("02-threshold", "Качество при пороге 0,5", ("precision", "recall", "f1")),
    ):
        fig, (axis,) = _canvas(title, subtitle)
        for i, (key, color) in enumerate(zip(keys, (BLUE, ORANGE, SLATE))):
            values = [row["metrics"][key] for row in records]
            bars = axis.bar(x + (i - (len(keys) - 1) / 2) * 0.23, values, 0.23,
                            label=key.upper().replace("_", "-"), color=color)
            axis.bar_label(bars, labels=[f"{value:.3g}" for value in values], padding=4)
        axis.legend(frameon=False)
        axis.set_xticks(x, labels)
        axis.set_ylim(0, 1.03)
        _grid(axis)
        _save(fig, output, stem)

    fig, axes = _canvas("Матрицы ошибок", subtitle + " · порог 0,5", columns=len(records))
    for axis, row, label in zip(axes, records, labels):
        metric = row["metrics"]
        matrix = np.array([[metric["tn"], metric["fp"]], [metric["fn"], metric["tp"]]])
        axis.imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for actual in (0, 1):
            for predicted in (0, 1):
                ratio = matrix[actual, predicted] / matrix[actual].sum()
                axis.text(predicted, actual, _n(matrix[actual, predicted]), ha="center", va="center",
                          color="white" if ratio > 0.6 else "black", fontsize=10)
        axis.set(title=label, xticks=[0, 1], yticks=[0, 1], xlabel="Прогноз", ylabel="Факт")
    _save(fig, output, "03-confusion-matrices")

    fig, axes = _canvas("Время обучения и объём train", "fit измерен отдельно от чтения и оценки", columns=2)
    for axis, values, title in zip(axes, ([row["timings"]["fit_seconds"] for row in records],
                                         [row["train"]["rows"] / 1e6 for row in records]),
                                    ("fit, с", "train, млн строк")):
        bars = axis.barh(labels, values, color=BLUE)
        axis.bar_label(bars, fmt="%.2f", padding=4)
        axis.set_xlim(0, max(values) * 1.23 or 1)
        axis.set_title(title, loc="left")
        _grid(axis, "x")
    fig.subplots_adjust(left=0.19, wspace=0.75)
    _save(fig, output, "04-training-cost")

    model_id = "gbt" if "gbt" in evaluations else "gbt_pilot"
    if model_id in evaluations:
        importance = evaluations[model_id]["details"]["feature_importance"]
        top = sorted(importance.items(), key=lambda pair: (-pair[1], pair[0]))[:12][::-1]
        fig, (axis,) = _canvas("Признаки с наибольшей важностью в GBT",
                               f"{LABELS[model_id]} · нормированная важность по разбиениям Spark")
        axis.barh([name for name, _ in top], [value for _, value in top], color=BLUE)
        axis.set_xlabel("Относительная важность")
        fig.subplots_adjust(left=0.31)
        _grid(axis, "x")
        _save(fig, output, "05-gbt-importance")
