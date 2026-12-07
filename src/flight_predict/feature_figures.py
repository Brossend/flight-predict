"""Render feature engineering charts from the verified aggregate tables."""

import argparse
from pathlib import Path

from flight_predict.eda_figures import BLUE, ORANGE, SLATE, _canvas, _grid, _n, _save
from flight_predict.etl_figures import _read_csv, _read_json

SPLIT_NAMES = {"train": "Train", "validation": "Validation", "test": "Test"}


def _sizes(output, stats):
    fig, (axis,) = _canvas("Размеры временных выборок", "Полный Gold · количество рейсов после проверок")
    bars = axis.bar([SPLIT_NAMES[s["split"]] for s in stats], [int(s["rows"]) / 1e6 for s in stats],
                    color=[BLUE, SLATE, ORANGE], width=0.56)
    axis.bar_label(bars, labels=[_n(int(s["rows"])) for s in stats], padding=5)
    axis.set_ylim(0, max(bar.get_height() for bar in bars) * 1.18)
    axis.set_ylabel("Рейсы, млн")
    _grid(axis)
    _save(fig, output, "01-split-sizes")


def _balance(output, stats):
    fig, (axis,) = _canvas("Баланс классов", "Положительный класс · задержка прибытия от 15 минут")
    categories = [SPLIT_NAMES[s["split"]] for s in stats]
    positive = [float(s["positive_share"]) * 100 for s in stats]
    negative = [100 - share for share in positive]
    base = axis.barh(categories, negative, color=BLUE, label="Менее 15 минут", height=0.56)
    delays = axis.barh(categories, positive, left=negative, color=ORANGE, label="От 15 минут", height=0.56)
    for bars, shares in ((base, negative), (delays, positive)):
        axis.bar_label(bars, labels=[f"{share:.2f}%".replace(".", ",") for share in shares],
                       label_type="center", color="white", weight="bold")
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Доля рейсов, %")
    axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0)
    _grid(axis, "x")
    _save(fig, output, "02-class-balance")


def _categories(output, counts):
    fig, (placeholder,) = _canvas("Частые категории и OTHER",
                                  "Train · первые семь выбранных категорий каждой группы", height=8)
    placeholder.remove()
    axes = fig.subplots(2, 2, sharex=True).ravel()
    fig.subplots_adjust(left=0.16, right=0.95, top=0.81, bottom=0.12, hspace=0.37, wspace=0.5)
    titles = {"carrier": "Перевозчик", "origin": "Аэропорт отправления", "destination": "Аэропорт назначения",
              "route": "Направленный маршрут"}
    for axis, (name, title) in zip(axes, titles.items()):
        rows = [row for row in counts if row["group"] == name]
        data = rows[:7] + [row for row in rows if row["category"] in {"OTHER", "MISSING"}]
        axis.barh([row["category"] for row in data], [float(row["share"]) * 100 for row in data],
                  color=[ORANGE if row["category"] == "OTHER" else BLUE for row in data])
        axis.set_title(title, loc="left")
        axis.invert_yaxis()
        _grid(axis, "x")
    for axis in axes[2:]:
        axis.set_xlabel("Доля рейсов, %")
    _save(fig, output, "03-categories")


def _distribution(output, histograms):
    fig, axes = _canvas("Плановая длительность и расстояние", "Train · длительность после импутации", columns=2)
    fig.subplots_adjust(wspace=0.45)
    groups = {"scheduled_duration_minutes": ("Длительность, мин", 30), "distance_miles": ("Расстояние, мили", 250)}
    for axis, (name, (label, width)) in zip(axes, groups.items()):
        rows = sorted((row for row in histograms if row["feature"] == name), key=lambda row: int(row["lower_edge"]))
        active = [row for row in rows if int(row["rows"])]
        axis.bar([int(row["lower_edge"]) for row in active], [int(row["rows"]) / 1e3 for row in active],
                 width=width * 0.93, align="edge", color=BLUE)
        axis.set_xlabel(label)
        axis.set_ylabel("Рейсы, тыс.")
        _grid(axis)
    _save(fig, output, "04-train-distributions")


def _vector(output, summary, params):
    fig, (axis,) = _canvas("Структура вектора features", f"{summary['dimension']} компонент · среднее число ненулевых "
                          f"компонент {summary['mean_nnz']:.2f}".replace(".", ","))
    labels = ["Числовые", "Перевозчик", "Отправление", "Назначение", "Маршрут"]
    sizes = [summary["numeric_components"], *(len(params["vocabularies"][name]) for name in params["rules"]["category_order"])]
    bars = axis.bar(labels, sizes, color=[ORANGE, BLUE, BLUE, BLUE, BLUE], width=0.6)
    axis.bar_label(bars, padding=4)
    axis.set_ylim(0, max(sizes) * 1.18)
    axis.set_ylabel("Компоненты")
    _grid(axis)
    _save(fig, output, "05-vector-structure")


def render(report: Path) -> None:
    output = report / "figures"
    output.mkdir(exist_ok=True)
    stats = _read_csv(report / "split_statistics.csv")
    _sizes(output, stats)
    _balance(output, stats)
    _categories(output, _read_csv(report / "category_statistics.csv"))
    _distribution(output, _read_csv(report / "train_histograms.csv"))
    _vector(output, _read_json(report / "summary.json"), _read_json(report / "preprocessing_parameters.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("docs/feature-engineering"))
    render(parser.parse_args().report)
