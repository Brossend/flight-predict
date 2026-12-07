"""Run browser checks and capture evidence from the live local app."""

import argparse
import csv
from datetime import datetime, timezone
import io
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
from playwright.sync_api import expect, sync_playwright

from dashboard.services.inputs import EXAMPLE
from flight_predict.model_registry import model_files
from flight_predict.release import verify_inference_files

DEFAULT_OUTPUT_DIR = Path("docs/reproducibility/regression")
RELEASE_PATH = Path("artifacts/releases/fp007-v1/release_manifest.json")
GOLD_PATH = Path("data/processed/ml_ready")
MODELS_ROOT = Path("artifacts/models")
GOLD_META_PATH = Path("docs/feature-engineering/feature_manifest.json")
TRUSTED_PATH = Path("configs/trusted-release.json")
PAGES = ("Обзор", "Аналитика авиарейсов", "Модели машинного обучения", "Прогнозирование", "Конвейер и мониторинг")


def dump(output_dir: Path, filename: str, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_release_snapshot() -> tuple[dict, dict]:
    manifest = verify_inference_files(
        RELEASE_PATH,
        gold_path=GOLD_PATH,
        models_root=MODELS_ROOT,
        gold_metadata=GOLD_META_PATH,
        trusted_checkpoint=TRUSTED_PATH,
    )
    checksums = model_files(MODELS_ROOT / manifest["fp006_experiment_id"] / "model")
    return manifest, checksums


def run_cli_prediction(record: dict[str, str]) -> dict:
    proc = subprocess.run(
        [
            sys.executable, "-m", "flight_predict.inference",
            "--flight-date", record["FlightDate"],
            "--carrier", record["Reporting_Airline"],
            "--origin", record["Origin"],
            "--dest", record["Dest"],
            "--dep-time", record["CRSDepTime"],
            "--arr-time", record["CRSArrTime"],
            "--distance", record["Distance"],
            "--duration", record["CRSElapsedTime"],
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    start = proc.stdout.find("{")
    if start < 0:
        raise ValueError(f"CLI inference output missing JSON payload: {proc.stdout}")
    return json.loads(proc.stdout[start:])


def rss(process):
    result = {"python_rss_mib": process.memory_info().rss / 2**20, "jvm_rss_mib": 0.0}
    for child in process.children(recursive=True):
        try:
            if child.name() == "java":
                result["jvm_rss_mib"] += child.memory_info().rss / 2**20
        except psutil.NoSuchProcess:
            continue
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--runtime-evidence", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for browser check JSON reports (defaults to docs/reproducibility/regression).",
    )
    parser.add_argument(
        "--screenshots-dir",
        type=Path,
        default=None,
        help="Directory for screenshots (defaults to <output-dir>/screenshots).",
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    screenshots = args.screenshots_dir if args.screenshots_dir is not None else output_dir / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)
    manifest_before, checksums_before = verify_release_snapshot()
    timing = args.runtime_evidence
    process = psutil.Process(int((timing / "server.pid").read_text()))
    performance = {"http_ready_seconds": float((timing / "healthy").read_text()) - float((timing / "start").read_text()),
                   "browser_page_seconds": {}, "rss_mib": {}}
    snapshots = performance["rss_mib"]
    browser_errors, checks, samples = [], [], []
    finish = threading.Event()

    def poll_rss():
        while not finish.wait(0.2):
            samples.append(rss(process))

    sampler = threading.Thread(target=poll_rss, daemon=True)
    sampler.start()

    def capture(page, filename):
        expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
        page.get_by_test_id("stMain").evaluate("el => el.scrollTo(0, 0)")
        assert not re.search(r"\b(?:FP|fp)[-_]?\d{3}(?:\.\d+)?\b|\bfp00[4578]-v1\b", page.locator("body").inner_text())
        page.mouse.move(1100, 70)
        page.screenshot(path=screenshots / filename, animations="disabled")

    def open_page(page, name):
        start = time.perf_counter()
        page.get_by_test_id("stSidebar").get_by_text(name, exact=True).click()
        expect(page.get_by_role("heading", name=name, exact=True)).to_be_visible()
        if name in {"Обзор", "Аналитика авиарейсов", "Модели машинного обучения"}:
            expect(page.locator(".js-plotly-plot:visible").first).to_be_visible()
        expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
        expect(page.get_by_test_id("stException")).to_have_count(0)
        return time.perf_counter() - start

    def inference_timings(page):
        expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
        panel = page.get_by_text("Время обработки на сервере", exact=True)
        panel.click()
        match = re.findall(
            r"(Проверка файлов|Инициализация Spark|Загрузка модели и препроцессора|Инференс) · ([0-9.]+) с",
            page.get_by_test_id("stMain").inner_text(),
        )
        panel.click()
        data = dict(match)
        keys = {"Проверка файлов": "verification_seconds", "Инициализация Spark": "spark_init_seconds",
                "Загрузка модели и препроцессора": "release_and_components_load_seconds",
                "Инференс": "inference_seconds"}
        return {keys[key]: float(value) for key, value in data.items()}

    def score(page):
        return float(page.get_by_test_id("stMetric").filter(has_text="Оценка риска")
                     .get_by_test_id("stMetricValue").inner_text())

    with sync_playwright() as playwright:
        expect.set_options(timeout=15_000)
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.set_default_timeout(35_000)
        page.on("pageerror", lambda error: browser_errors.append(str(error)))
        start = time.perf_counter()
        page.goto(args.url)
        expect(page.get_by_role("heading", name=PAGES[0])).to_be_visible(timeout=45_000)
        expect(page.locator(".js-plotly-plot:visible").first).to_be_visible()
        performance["browser_first_overview_seconds"] = time.perf_counter() - start
        browser_version = browser.version
        snapshots["analytics"] = rss(process)
        assert snapshots["analytics"]["jvm_rss_mib"] == 0
        expect(page.get_by_text("13 926 960", exact=True)).to_be_visible()
        capture(page, "01-overview.png")
        checks.append("Обзор: реальные KPI, графики, Spark ещё не запущен")

        performance["browser_page_seconds"][PAGES[1]] = open_page(page, PAGES[1])
        page.get_by_test_id("stSelectbox").filter(has_text="Год").click()
        page.get_by_role("option", name="2024", exact=True).click()
        expect(page.get_by_test_id("stSelectbox").filter(has_text="Год")).to_contain_text("2024")
        expect(page.locator(".js-plotly-plot:visible").first).to_be_visible()
        capture(page, "02-flight-analytics.png")
        page.get_by_role("tab", name="Распределение и отмены").click()
        expect(page.get_by_role("heading", name="Отмены и перенаправления")).to_be_visible()
        page.get_by_role("tab", name="Категории и часы").click()
        page.get_by_test_id("stSelectbox").filter(has_text="Разрез").click()
        page.get_by_role("option", name="Аэропорт назначения").click()
        expect(page.get_by_role("heading", name="Доля задержек по плановому часу вылета")).to_be_visible()
        checks.append("Аналитика: год, разрез аэропорта и отдельные вкладки распределений")

        performance["browser_page_seconds"][PAGES[2]] = open_page(page, PAGES[2])
        expect(page.get_by_role("heading", name="Сравнение экспериментов")).to_be_visible()
        capture(page, "03-model-comparison.png")
        page.get_by_role("button", name="Анализ порога", exact=True).click()
        slider = page.get_by_role("slider")
        expect(slider).to_have_attribute("aria-valuenow", "0.225")
        slider.focus()
        slider.press("ArrowRight")
        expect(slider).to_have_attribute("aria-valuenow", "0.226")
        expect(page.get_by_text("Рабочий порог модели", exact=False)).to_contain_text("0.225")
        expect(page.locator(".js-plotly-plot:visible").first).to_be_visible()
        capture(page, "04-threshold-analysis.png")
        page.get_by_role("button", name="Итоговая модель", exact=True).click()
        expect(page.get_by_role("heading", name="Калибровка на валидационной и тестовой выборках")).to_be_visible()
        checks.append("Качество: модели, ползунок валидации, неизменный рабочий порог, калибровка")

        performance["browser_page_seconds"][PAGES[3]] = open_page(page, PAGES[3])
        page.get_by_role("textbox", name="Расстояние, мили").fill("-1")
        page.get_by_role("button", name="Получить прогноз").click()
        expect(page.get_by_text("Расстояние должно быть конечным числом больше нуля.")).to_be_visible()
        assert rss(process)["jvm_rss_mib"] == 0
        page.get_by_role("textbox", name="Расстояние, мили").fill("2475")
        start = time.perf_counter()
        page.get_by_role("button", name="Получить прогноз").click()
        first_metric = page.get_by_test_id("stMetric").filter(has_text="Оценка риска")
        expect(first_metric).to_be_visible(timeout=75_000)
        performance["browser_first_prediction_seconds"] = time.perf_counter() - start
        first_score = score(page)
        first_class = int(page.get_by_test_id("stMetric").filter(has_text="Бинарный прогноз")
                          .get_by_test_id("stMetricValue").inner_text())
        expect(page.get_by_test_id("stMetric").filter(has_text="Рабочий порог")).to_contain_text("0.225")
        capture(page, "05-prediction-result.png")
        performance["first_prediction_server"] = inference_timings(page)
        snapshots["warm"] = rss(process)
        jvm_pids = [child.pid for child in process.children(recursive=True) if child.name() == "java"]
        assert len(jvm_pids) == 1

        page.get_by_role("textbox", name="Длительность, мин").fill("")
        page.get_by_role("textbox", name="Код перевозчика").fill("ZZ")
        page.get_by_role("textbox", name="Аэропорт отправления").fill("AAA")
        page.get_by_role("textbox", name="Аэропорт назначения").fill("BBB")
        page.get_by_role("button", name="Получить прогноз").click()
        expect(page.get_by_text("Отсутствует плановая длительность", exact=False)).to_be_visible()
        expect(page.get_by_text("UNKNOWN_DESTINATION", exact=False)).to_be_visible()
        warning_codes = page.get_by_text("UNKNOWN_DESTINATION", exact=False).inner_text().split(" · ")
        assert len(warning_codes) == 5
        capture(page, "06-prediction-warning.png")

        warmed = []
        score_value = first_metric.get_by_test_id("stMetricValue")
        for duration in ("375", "380", "385"):
            previous_score = score_value.inner_text()
            page.get_by_role("textbox", name="Длительность, мин").fill(duration)
            page.get_by_role("button", name="Получить прогноз").click()
            expect(score_value).not_to_have_text(previous_score, timeout=20_000)
            expect(page.get_by_text("MISSING_SCHEDULED_DURATION", exact=False)).to_have_count(0)
            expect(page.get_by_text("Время обработки на сервере", exact=True)).to_be_visible()
            warmed.append(inference_timings(page)["inference_seconds"])
        performance["warm_prediction_server_samples_seconds"] = warmed
        performance["warm_prediction_server_median_seconds"] = statistics.median(warmed)
        checks.append("Единичный прогноз, исходный порог, невалидный ввод и все пять предупреждений")

        page.get_by_role("button", name="Пакетный CSV").click()
        payload = EXAMPLE + "2024-07-12,AA,JFK,LAX,0800,1115,-1,375\n"
        page.locator("input[type=file]").set_input_files({
            "name": "example.csv", "mimeType": "text/csv", "buffer": payload.encode(),
        })
        start = time.perf_counter()
        page.get_by_role("button", name="Рассчитать пакет").click()
        expect(page.get_by_test_id("stMetric").filter(has_text="Получено прогнозов")
               .get_by_test_id("stMetricValue")).to_have_text("2")
        performance["browser_batch_seconds"] = time.perf_counter() - start
        expect(page.get_by_test_id("stMetric").filter(has_text="Ошибки ввода")
               .get_by_test_id("stMetricValue")).to_have_text("1")
        with page.expect_download() as download:
            page.get_by_role("button", name="Скачать прогнозы CSV").click()
        exported = download.value.path().read_text(encoding="utf-8-sig")
        assert "fp007-v1" in exported and "MISSING_SCHEDULED_DURATION" in exported
        batch_results = list(csv.DictReader(io.StringIO(exported)))
        assert len(batch_results) == 3
        assert batch_results[0]["prediction"] == str(first_class)
        assert abs(float(batch_results[0]["score"]) - first_score) <= 5e-7
        capture(page, "07-batch-prediction.png")
        performance["batch_server"] = {"valid_rows": 2, "invalid_rows": 1, **inference_timings(page)}
        assert [child.pid for child in process.children(recursive=True) if child.name() == "java"] == jvm_pids
        checks.append("Холодный и прогретый прогнозы и CSV переиспользуют одну JVM")
        checks.append("CSV: две валидные записи, ошибка третьей, предупреждения и скачивание")

        performance["browser_page_seconds"][PAGES[4]] = open_page(page, PAGES[4])
        expect(page.get_by_role("heading", name="Последний запуск")).to_be_visible()
        expect(page.get_by_text("Отпечаток конфигурации запуска", exact=False)).to_be_visible()
        capture(page, "08-pipeline.png")
        page.get_by_role("button", name="Мониторинг", exact=True).click()
        expect(page.get_by_role("heading", name="Мониторинг данных и прогнозов")).to_be_visible()
        expect(page.get_by_text("Прогнозы с предупреждениями", exact=True)).to_be_visible()
        capture(page, "09-monitoring.png")
        checks.append("DAG, локальный статус, исторические агрегаты и предупреждения сессии")

        page.set_viewport_size({"width": 1366, "height": 768})
        for name in PAGES:
            open_page(page, name)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        checks.append("Все пять разделов при 1920×1080 и 1366×768")
        browser.close()

    finish.set()
    sampler.join()
    snapshots["peak_samples"] = {key: max(sample[key] for sample in samples) for key in snapshots["warm"]}
    assert not browser_errors, browser_errors
    log = (timing / "server.log").read_text(errors="replace")
    critical = [line for line in log.splitlines() if "Traceback (most recent call last)" in line
                or "Uncaught app execution" in line]
    assert not critical, critical
    input_record = dict(zip(EXAMPLE.splitlines()[0].split(","), EXAMPLE.splitlines()[1].split(",")))
    cli_result = run_cli_prediction(input_record)
    manifest_after, checksums_after = verify_release_snapshot()
    cli_batch_delta = abs(float(cli_result["score"]) - float(batch_results[0]["score"]))
    cli_browser_delta = abs(round(float(cli_result["score"]), 6) - float(first_score))
    release_unchanged = (
        manifest_before["config_fingerprint"] == manifest_after["config_fingerprint"]
        and manifest_before["preprocessor_fingerprint"] == manifest_after["preprocessor_fingerprint"]
        and manifest_before["model_bytes"] == manifest_after["model_bytes"]
        and checksums_before == checksums_after
    )
    assert cli_batch_delta <= 1e-12, cli_batch_delta
    assert cli_result["prediction"] == int(batch_results[0]["prediction"]) == first_class
    assert release_unchanged

    dump(output_dir, "ui_test_results.json", {
        "status": "PASS", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "browser": f"Chromium {browser_version}", "mechanism": "Playwright",
        "viewports": [[1920, 1080], [1366, 768]], "checks": checks, "page_errors": browser_errors,
        "critical_server_errors": critical, "screenshots": sorted(item.name for item in screenshots.glob("*.png")),
        "screenshots_dir": screenshots.as_posix(),
    })
    dump(output_dir, "performance_metrics.json", performance)
    dump(output_dir, "inference_verification.json", {
        "status": "PASS",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "browser": {"score_displayed": first_score, "prediction": first_class},
        "batch_export": batch_results,
        "single_warning_codes": warning_codes,
        "input": input_record,
        "cli": cli_result,
        "absolute_cli_batch_score_delta": cli_batch_delta,
        "absolute_cli_browser_display_delta": cli_browser_delta,
        "release_unchanged": release_unchanged,
        "config_fingerprint_before": manifest_before["config_fingerprint"],
        "config_fingerprint_after": manifest_after["config_fingerprint"],
        "model_file_checksums": checksums_after,
        "preprocessor_fingerprint": manifest_after["preprocessor_fingerprint"],
        "model_bytes": manifest_after["model_bytes"],
    })
    print(f"Browser checks passed: {len(checks)} (reports in {output_dir})")


if __name__ == "__main__":
    main()
