"""Print-ready charts rendered from the published aggregates."""

import math
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

from flight_predict.eda_artifacts import load_results

BLUE = "#186478"
ORANGE = "#b74926"
SLATE = "#627483"
DARK = "#202d39"
GRID = "#dce5eb"
DAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def _n(value) -> str:
    return f"{int(value):,}".replace(",", " ")


def _canvas(title: str, subtitle: str, *, columns: int = 1, height: float = 6.1):
    fig, axes = plt.subplots(1, columns, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(left=0.105, right=0.94, top=0.79, bottom=0.14, wspace=0.4)
    fig.text(0.06, 0.94, title, size=21, weight="bold", color=DARK)
    fig.text(0.06, 0.88, subtitle, size=10.5, color=SLATE)
    return fig, list(axes[0])


def _save(fig, directory: Path, stem: str) -> None:
    fig.savefig(directory / f"{stem}.png", dpi=160, facecolor="white")
    svg = StringIO()
    fig.savefig(svg, format="svg", facecolor="white", metadata={"Date": None})
    normalized = "\n".join(line.rstrip(" \t") for line in svg.getvalue().split("\n"))
    (directory / f"{stem}.svg").write_text(normalized, encoding="utf-8", newline="\n")
    plt.close(fig)


def _grid(axis, dimension: str = "y") -> None:
    axis.set_axisbelow(True)
    axis.grid(axis=dimension, color=GRID, linewidth=0.75)
    axis.tick_params(length=0, pad=6)


def _month_labels(axis, months: list[dict]) -> None:
    ticks = list(range(0, len(months), 2))
    last = len(months) - 1
    if ticks[-1] != last:
        if len(ticks) > 1:
            ticks[-1] = last
        else:
            ticks.append(last)
    axis.set_xticks(ticks, [months[index]["month"][2:] for index in ticks])
    axis.set_xlabel("Год и месяц")


def _monthly_figures(output: Path, months: list[dict], raw: str, cohort: str) -> None:
    fig, (axis,) = _canvas("Количество записей рейсов по месяцам", raw)
    axis.bar(range(len(months)), [int(row["source_rows"]) for row in months], color=BLUE, width=0.75)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}"))
    axis.set_ylabel("Записи, тыс.")
    _month_labels(axis, months)
    _grid(axis)
    _save(fig, output, "01-monthly-flights")

    fig, (axis,) = _canvas("Динамика доли задержек от 15 минут", cohort)
    values = [float(row["delay_rate"]) for row in months]
    axis.plot(values, color=ORANGE, marker="o", markersize=4, linewidth=2)
    axis.set_ylim(0, max(values) * 1.16 or 1)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_ylabel("Доля рейсов")
    _month_labels(axis, months)
    _grid(axis)
    _save(fig, output, "02-monthly-delay-rate")


def _target_figure(output: Path, rows: list[dict], raw: str) -> None:
    labels = {"0": "Задержка < 15 мин", "1": "Задержка ≥ 15 мин",
              "missing": "Метка отсутствует", "invalid": "Метка некорректна"}
    colors = {"0": BLUE, "1": ORANGE, "missing": SLATE, "invalid": DARK}
    shown = [row for row in rows if row["label"] != "invalid" or int(row["rows"])]
    fig, (axis,) = _canvas("Распределение целевой переменной", raw)
    values = [float(row["share_all"]) for row in shown]
    bars = axis.bar([labels[row["label"]] for row in shown], values,
                    color=[colors[row["label"]] for row in shown], width=0.55)
    axis.bar_label(bars, labels=[f"{value:.2%}  ·  {_n(row['rows'])}" for value, row in zip(values, shown)],
                   padding=7)
    axis.set_ylim(0, max(values) * 1.16 or 1)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_ylabel("Доля всех записей")
    _grid(axis)
    _save(fig, output, "03-target-distribution")


def _histogram(output: Path, rows: list[dict], summary: dict) -> None:
    population, bins = summary["population"], summary["histogram"]
    fig, (axis,) = _canvas(
        "Фактическая задержка прибытия",
        f"Известное ArrDelay · n = {_n(population['delay_count'])} · "
        f"окно [{bins['from_minutes']}, {bins['to_minutes_exclusive']}) мин · "
        f"{_n(population['histogram_underflow'])} ниже и {_n(population['histogram_overflow'])} выше",
    )
    starts = [int(row["minutes_from"]) for row in rows]
    axis.bar(starts, [int(row["count"]) for row in rows], width=bins["bin_width_minutes"] * 0.98,
             align="edge", color=BLUE)
    axis.axvline(15, color=ORANGE, linestyle="--", linewidth=1.8, label="Порог 15 минут")
    axis.set_xlim(bins["from_minutes"], bins["to_minutes_exclusive"])
    axis.set_xlabel("Отклонение от расписания, мин")
    axis.set_ylabel("Записи")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _n(value)))
    axis.legend(frameon=False)
    _grid(axis)
    _save(fig, output, "04-arrival-delay-histogram")


def _missing_figure(output: Path, rows: list[dict], raw: str, total: int) -> None:
    shown = sorted(rows, key=lambda row: (-int(row["missing_count"]), row["column"]))[:15][::-1]
    structural = [int(row["structural_missing_count"] or 0) / total for row in shown]
    remaining = [int(row["missing_count"]) / total - value for row, value in zip(shown, structural)]
    fig, (axis,) = _canvas("Поля с наибольшей долей пропусков", raw + " · первые 15 полей", height=7.6)
    fig.subplots_adjust(left=0.26, bottom=0.18)
    labels = [row["column"] for row in shown]
    axis.barh(labels, structural, color=BLUE, label="По структурному правилу")
    axis.barh(labels, remaining, left=structural, color=SLATE, label="Прочие и не классифицированные")
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlim(0, 1)
    axis.set_xlabel("Доля отсутствующих значений")
    axis.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2, frameon=False, borderaxespad=0)
    _grid(axis, "x")
    _save(fig, output, "05-missing-values")


def _ranked(output: Path, rows: list[dict], key: str, title: str, name: str, cohort: str, threshold: int) -> None:
    ranked = [row for row in rows if row["delay_rate_rank"]]
    shown = sorted(ranked, key=lambda row: int(row["delay_rate_rank"]))[:15][::-1]
    fig, (axis,) = _canvas(title, f"{cohort} · от {_n(threshold)} рейсов на группу", height=7.4)
    fig.subplots_adjust(left=0.18)
    rates = [float(row["delay_rate"]) for row in shown]
    bars = axis.barh([f"{row[key]}  ·  {_n(row['flights'])}" for row in shown], rates, color=ORANGE)
    axis.bar_label(bars, labels=[f"{value:.1%}" for value in rates], padding=5, size=9)
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlim(0, (max(rates, default=0) or 0.1) * 1.23)
    axis.set_xlabel("Доля рейсов с задержкой от 15 минут")
    _grid(axis, "x")
    _save(fig, output, name)


def _schedule_figures(output: Path, hours: list[dict], matrix: list[dict], cohort: str) -> None:
    known = [row for row in hours if row["departure_hour"]]
    fig, (axis,) = _canvas("Доля задержек по плановому часу вылета", cohort + " · местное время")
    rates = [float(row["delay_rate"]) for row in known]
    axis.bar([int(row["departure_hour"]) for row in known], rates, color=ORANGE, width=0.76)
    axis.set_xticks(range(0, 24, 2), [f"{hour:02d}:00" for hour in range(0, 24, 2)])
    axis.set_ylim(0, (max(rates, default=0) or 0.1) * 1.15)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel("Плановый час вылета")
    axis.set_ylabel("Доля рейсов с задержкой")
    _grid(axis)
    _save(fig, output, "08-hourly-delay-rate")

    rates_by_cell = {
        (int(row["weekday"]), int(row["departure_hour"])): float(row["delay_rate"])
        for row in matrix if row["weekday"] and row["departure_hour"]
    }
    data = [[rates_by_cell.get((day, hour), math.nan) for hour in range(24)] for day in range(1, 8)]
    fig, (axis,) = _canvas("Доля задержек по дню недели и часу вылета",
                          cohort + " · местное время · белый цвет означает отсутствие рейсов")
    image = axis.imshow(data, cmap="YlOrRd", aspect="auto", interpolation="nearest", vmin=0)
    axis.set_xticks(range(0, 24, 2), [f"{hour:02d}:00" for hour in range(0, 24, 2)])
    axis.set_yticks(range(7), DAYS)
    axis.set_xlabel("Плановый час вылета")
    bar = fig.colorbar(image, ax=axis, pad=0.03, fraction=0.045, format=PercentFormatter(1))
    bar.set_label("Доля задержек от 15 минут")
    _save(fig, output, "09-weekday-hour-heatmap")


def _distance_figure(output: Path, rows: list[dict], cohort: str) -> None:
    by_band = {row["distance_miles"]: row for row in rows}
    order = ("0–249", "250–499", "500–999", "1000–1499", "1500–1999", "2000–2999", "3000+")
    selected = [by_band[band] for band in order if band in by_band]
    unknown = int(by_band.get("unknown", {}).get("flights", 0))
    fig, (axis,) = _canvas("Доля задержек и дальность рейса",
                          f"{cohort} · без корректной дальности {_n(unknown)}")
    rates = [float(row["delay_rate"]) for row in selected]
    bars = axis.bar([row["distance_miles"] for row in selected], rates, color=ORANGE, width=0.65)
    axis.bar_label(bars, labels=[_n(row["flights"]) for row in selected], padding=6, size=9)
    axis.set_ylim(0, (max(rates, default=0) or 0.1) * 1.22)
    axis.set_xlabel("Дальность, мили · над столбцами число рейсов")
    axis.set_ylabel("Доля рейсов с задержкой")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    _grid(axis)
    _save(fig, output, "10-distance-delay-rate")


def _routes_figure(output: Path, rows: list[dict], cohort: str) -> None:
    shown = sorted((row for row in rows if row["origin"] and row["dest"]),
                   key=lambda row: int(row["volume_rank"]))[:12][::-1]
    labels = [f"{row['origin']} → {row['dest']}" for row in shown]
    fig, (volume, rate) = _canvas("Популярные маршруты и доля задержек", cohort, columns=2, height=7.4)
    fig.subplots_adjust(left=0.15, wspace=0.22)
    volume.barh(labels, [int(row["flights"]) for row in shown], color=BLUE)
    volume.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}"))
    volume.set_xlabel("Число рейсов, тыс.")
    rates = [float(row["delay_rate"]) for row in shown]
    rate.barh(labels, rates, color=ORANGE)
    rate.tick_params(labelleft=False)
    rate.xaxis.set_major_formatter(PercentFormatter(1))
    rate.set_xlabel("Доля задержек от 15 минут")
    _grid(volume, "x")
    _grid(rate, "x")
    _save(fig, output, "11-popular-routes")


def render_figures(directory: Path) -> None:
    summary, tables = load_results(directory)
    population, period = summary["population"], summary["period"]
    window = f"{period['from']} / {period['to']}"
    raw = f"{window} · все записи BTS · n = {_n(population['rows'])}"
    cohort = f"{window} · состоявшиеся рейсы с известной меткой · n = {_n(population['eligible'])}"
    figures = directory / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": DARK,
        "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
        "figure.facecolor": "white", "axes.facecolor": "white", "svg.hashsalt": "flight-predict-exploratory-analysis",
    }):
        _monthly_figures(figures, tables["monthly_statistics"], raw, cohort)
        _target_figure(figures, tables["class_distribution"], raw)
        _histogram(figures, tables["arrival_delay_histogram"], summary)
        _missing_figure(figures, tables["missing_values"], raw, population["rows"])
        threshold = summary["ranking_min_flights"]
        _ranked(figures, tables["airline_statistics"], "airline", "Перевозчики с высокой долей задержек",
                "06-airline-delay-rate", cohort, threshold)
        _ranked(figures, [row for row in tables["airport_statistics"] if row["direction"] == "origin"],
                "airport", "Аэропорты вылета с высокой долей задержек",
                "07-origin-airport-delay-rate", cohort, threshold)
        _schedule_figures(figures, tables["hourly_statistics"], tables["weekday_hour_statistics"], cohort)
        _distance_figure(figures, tables["distance_statistics"], cohort)
        _routes_figure(figures, tables["route_statistics"], cohort)
