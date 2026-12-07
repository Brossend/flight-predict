"""Export the experiment charts from the recorded measurements."""

import argparse
import csv
import json
from pathlib import Path

from flight_predict.eda_figures import BLUE, DARK, GRID, ORANGE, SLATE, _canvas, _grid, _n, _save
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

STORAGE_NAMES = {
    "raw_csv": "CSV", "zip": "ZIP", "parquet_snappy": "Parquet / Snappy",
    "parquet_uncompressed": "Parquet без сжатия",
}
FORMAT_NAMES = {
    "volume": "Подсчёт рейсов", "carriers_atl": "ATL по перевозчикам",
    "delay_rate": "Доля задержек", "airport_codes": "Чтение двух столбцов",
}
PARTITION_NAMES = {"month": "Один месяц", "year": "Один год", "all": "Все месяцы"}


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _label_bars(ax, bars, values, units="", digits=2) -> None:
    ax.bar_label(bars, labels=[f"{value:.{digits}f}".replace(".", ",") + units for value in values],
                 padding=4, fontsize=9)


def _storage_plot(output: Path, storage: list[dict], summary: dict) -> None:
    fig, axes = _canvas("Размер исходных данных и Parquet",
                        f"Весь период n = {_n(summary['rows'])} · кодеки сравниваются на январе 2023",
                        columns=2, height=6.6)
    fig.subplots_adjust(left=0.16, right=0.95, wspace=0.55)
    for (sample, unit, divisor), axis in zip((("full", "ГиБ", 1024**3), ("2023-01", "МиБ", 1024**2)), axes):
        rows = [row for row in storage if row["sample"] == sample][::-1]
        values = [int(row["bytes"]) / divisor for row in rows]
        bars = axis.barh([STORAGE_NAMES[row["variant"]] for row in rows], values,
                         color=[ORANGE if row["variant"] == "parquet_snappy" else BLUE for row in rows])
        axis.set_title("24 месяца" if sample == "full" else "Январь 2023", loc="left")
        axis.set_xlim(0, max(values) * 1.24)
        axis.set_xlabel(f"Размер, {unit}")
        _label_bars(axis, bars, values)
        _grid(axis, "x")
    _save(fig, output, "01-storage")


def _grouped(axis, labels, left, right, left_label, right_label, units) -> None:
    positions = list(range(len(labels)))
    width = 0.35
    before = axis.barh([x - width / 2 for x in positions], left, height=width, color=BLUE, label=left_label)
    after = axis.barh([x + width / 2 for x in positions], right, height=width, color=ORANGE, label=right_label)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, max(*left, *right) * 1.28)
    axis.set_xlabel(units)
    _label_bars(axis, before, left, digits=0 if units.startswith("Файлы") else 2)
    _label_bars(axis, after, right, digits=0 if units.startswith("Файлы") else 2)
    axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2, borderaxespad=0)
    _grid(axis, "x")


def _format_plot(output: Path, records: dict, medians: dict) -> None:
    fig, (axis,) = _canvas("Время запросов к CSV и Parquet",
                           f"Январь 2023 · n = {_n(records['format_rows'])} · медиана трёх запусков после прогрева")
    fig.subplots_adjust(left=0.24, bottom=0.16)
    _grouped(
        axis, list(FORMAT_NAMES.values()),
        [medians["format", key, "csv"] for key in FORMAT_NAMES],
        [medians["format", key, "parquet"] for key in FORMAT_NAMES],
        "CSV", "Parquet / Snappy", "Время запроса, с",
    )
    _save(fig, output, "02-csv-parquet")


def _partition_plot(output: Path, records: dict, medians: dict) -> None:
    months = ", ".join(records["partition_months"])
    sample_rows = records["partition"]["all"]["result"][0]["rows"]
    fig, (time_axis, file_axis) = _canvas("Что меняет партиционирование Parquet",
                                         f"{months} · n = {_n(sample_rows)} · одинаковый набор записей", columns=2)
    fig.subplots_adjust(left=0.16, wspace=0.45)
    labels = list(PARTITION_NAMES.values())
    _grouped(
        time_axis, labels, [medians["partition", key, "flat"] for key in PARTITION_NAMES],
        [medians["partition", key, "partitioned"] for key in PARTITION_NAMES],
        "Плоский", "По году и месяцу", "Медиана, с",
    )
    _grouped(
        file_axis, labels,
        [records["partition"][key]["scan_metrics"]["flat"]["selected_files"] for key in PARTITION_NAMES],
        [records["partition"][key]["scan_metrics"]["partitioned"]["selected_files"] for key in PARTITION_NAMES],
        "Плоский", "По году и месяцу", "Файлы, выбранные Spark",
    )
    file_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    _save(fig, output, "03-partitioning")


def _cache_plot(output: Path, records: dict) -> None:
    cache = records["cache"]
    fig, (axis,) = _canvas("Материализация кеша и повторные запросы",
                           f"Три столбца января 2023 · n = {_n(cache['materialized_rows'])} · группировка по перевозчикам ATL")
    labels = ["Материализация", "Запрос без кеша", "Запрос с кешем"]
    values = [cache["materialization_seconds"], cache["uncached_median_seconds"], cache["cached_median_seconds"]]
    bars = axis.bar(labels, values, color=[SLATE, BLUE, ORANGE], width=0.57)
    axis.set_ylim(0, max(values) * 1.25)
    axis.set_ylabel("Время, с")
    _label_bars(axis, bars, values)
    _grid(axis)
    _save(fig, output, "04-cache")


def _etl_plot(output: Path, rows: list[dict]) -> None:
    fig, (axis,) = _canvas("Длительность ETL по месяцам",
                           f"{len(rows)} месячных запусков · n = {_n(sum(int(row['rows']) for row in rows))} · последовательно")
    base = [0.0] * len(rows)
    for key, label, color in (
        ("extraction_seconds", "ZIP и извлечение", SLATE),
        ("write_seconds", "Типизация и запись", BLUE),
        ("validation_seconds", "Проверка Parquet", ORANGE),
    ):
        values = [float(row[key]) for row in rows]
        axis.bar(range(len(rows)), values, bottom=base, color=color, label=label)
        base = [value + prior for value, prior in zip(values, base)]
    others = [max(0, float(row["elapsed_seconds"]) - partial) for row, partial in zip(rows, base)]
    axis.bar(range(len(rows)), others, bottom=base, color=GRID, label="Остальное")
    ticks = list(range(0, len(rows), 2))
    if ticks[-1] != len(rows) - 1:
        ticks[-1] = len(rows) - 1
    axis.set_xticks(ticks, [rows[index]["month"][2:] for index in ticks])
    axis.set_ylabel("Время, с")
    axis.set_xlabel("Год и месяц")
    axis.legend(frameon=False, ncol=2)
    _grid(axis)
    _save(fig, output, "05-monthly-etl")


def render_etl_figures(report: Path) -> None:
    output = report / "figures"
    output.mkdir(parents=True, exist_ok=True)
    summary = _read_json(report / "summary.json")
    benchmark = _read_json(report / "benchmark_summary.json")
    medians = {(row["experiment"], row["workload"], row["variant"]): row["median_seconds"]
               for row in benchmark["aggregates"]}
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": DARK,
        "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
        "figure.facecolor": "white", "axes.facecolor": "white", "svg.hashsalt": "flight-predict-data-processing",
    }):
        _storage_plot(output, _read_csv(report / "storage_comparison.csv"), summary)
        _format_plot(output, benchmark, medians)
        _partition_plot(output, benchmark, medians)
        _cache_plot(output, benchmark)
        _etl_plot(output, _read_csv(report / "monthly_etl_statistics.csv"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("docs/data-processing"))
    render_etl_figures(parser.parse_args().report)


if __name__ == "__main__":
    main()
