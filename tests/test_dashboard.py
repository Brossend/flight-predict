"""Dashboard analytics, input contracts and Streamlit behavior."""

import csv
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from dashboard.services import artifacts, inputs, predictor
from dashboard.views.analytics import month_slice, ranked
from dashboard.views.models import model_comparison, threshold_row

APP = Path(__file__).resolve().parents[1] / "dashboard/app.py"


def test_artifacts_and_kpis():
    kpis = artifacts.overview_kpis()
    assert (kpis["source_rows"], kpis["eligible_rows"], kpis["source_files"]) == (13926960, 13708650, 24)
    assert (kpis["dimensions"], kpis["models"], kpis["release_id"]) == (110, 2, "fp007-v1")
    assert kpis["roc_auc"] == pytest.approx(.646630, abs=1e-6)
    assert kpis["pr_auc"] == pytest.approx(.311794, abs=1e-6)
    with pytest.raises(artifacts.ArtifactError, match="missing.csv"):
        artifacts.report("exploratory-analysis", "missing.csv")


def test_chart_grains_and_comparison():
    monthly = artifacts.report("exploratory-analysis", "monthly_statistics.csv")
    assert month_slice(monthly, "2024", (7, 8)).month.tolist() == ["2024-07", "2024-08"]
    assert month_slice(monthly, "Все годы", (1, 1)).month.tolist() == ["2023-01", "2024-01"]
    carriers = artifacts.report("exploratory-analysis", "airline_statistics.csv")
    assert ranked(carriers, "airline", ["AA"], 1, 5).airline.tolist() == ["AA"]
    assert ranked(carriers, "airline", [], 20_000_000, 5).empty
    comparison = model_comparison().set_index("id")
    assert comparison.loc["gbt_pilot", "train_rows"] == 150000
    assert comparison.loc["gbt", "train_rows"] == 6743403


def example_record():
    return dict(zip(inputs.FIELDS, inputs.EXAMPLE.splitlines()[1].split(",")))


@pytest.mark.parametrize(("field", "value"), [
    ("FlightDate", "2024-02-30"), ("Distance", "-1"), ("Distance", "NaN"),
    ("Distance", "inf"), ("CRSElapsedTime", "NaN"), ("CRSElapsedTime", "1441"),
    ("Origin", "J1K"), ("CRSDepTime", "2460"), ("CRSArrTime", "1275"),
])
def test_invalid_input(field, value):
    with pytest.raises(ValueError):
        inputs.validate_record({**example_record(), field: value})


def test_input_normalization():
    record = inputs.validate_record({
        **example_record(), "Reporting_Airline": " aa ", "Origin": " jfk ",
        "CRSDepTime": "2400", "CRSArrTime": "00:00", "CRSElapsedTime": "",
    })
    assert record["Reporting_Airline"] == "AA" and record["Origin"] == "JFK"
    assert record["scheduled_departure_hour"] == record["scheduled_arrival_hour"] == 0
    assert record["scheduled_departure_minute"] == record["scheduled_arrival_minute"] == 0
    assert record["CRSElapsedTime"] is None


def test_batch_and_export():
    payload = inputs.EXAMPLE + "2024-07-12,AA,JFK,LAX,0800,1115,-1,375\n"
    valid, errors = inputs.parse_batch(payload.encode())
    assert [index for index, _ in valid] == [1, 2]
    assert valid[1][1]["Origin"] == "AAA"
    assert errors[0]["record"] == 3
    exported = inputs.export_csv([{"record": 1, "error": "  =1+1", "score": .35,
                                   "warnings": "@code", "warning_messages": "\tstart"}])
    row = next(csv.DictReader(io.StringIO(exported.decode("utf-8-sig"))))
    assert row["error"] == "'  =1+1" and row["score"] == "0.35"
    assert row["warnings"] == "'@code" and row["warning_messages"] == "'\tstart"


def test_batch_limits_and_headers():
    line = inputs.EXAMPLE.splitlines()[1] + "\n"
    payload = ",".join(inputs.FIELDS) + "\n" + line * inputs.MAX_ROWS
    assert len(inputs.parse_batch(payload.encode())[0]) == inputs.MAX_ROWS
    with pytest.raises(ValueError, match="1 000"):
        inputs.parse_batch((payload + line).encode())
    with pytest.raises(ValueError, match="5 МиБ"):
        inputs.parse_batch(b"x" * (inputs.MAX_BYTES + 1))
    with pytest.raises(ValueError, match="Отсутствуют"):
        inputs.parse_batch(b"FlightDate,Origin\n")
    with pytest.raises(ValueError, match="уникальны"):
        inputs.parse_batch(b"FlightDate,FlightDate\n")


def _page(name):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.radio[0].set_value(name).run()
    assert not app.exception
    return app


def test_app_missing_source(monkeypatch):
    monkeypatch.setattr(artifacts, "ROOT", Path("/missing-dashboard"))
    app = _page("Обзор")
    assert any("Источник недоступен" in item.value for item in app.error)


def test_research_threshold_is_separate(monkeypatch):
    manifest = artifacts.report("model-evaluation", "release_manifest.json")
    expected = manifest["threshold"]
    assert expected == .225
    monkeypatch.setattr(predictor, "create_local_session",
                        lambda *_: pytest.fail("Analytics started Spark"))
    table = artifacts.report("model-evaluation", "threshold_metrics.csv")
    assert threshold_row(table, 0)["threshold"] == 0
    assert threshold_row(table, 1)["threshold"] == 1
    app = _page("Модели машинного обучения")
    app.button_group[0].set_value("Анализ порога").run()
    app.slider[0].set_value(.731).run()
    assert not app.exception
    assert app.slider[0].value == .731
    assert any("0.225" in caption.value for caption in app.caption)
    assert app.metric[0].value == f"{threshold_row(table, .731)['precision']:.2%}"
    assert artifacts.report("model-evaluation", "release_manifest.json") == manifest


def test_ui_validates_and_displays_service_output(monkeypatch):
    calls = []
    manifest = artifacts.report("model-evaluation", "release_manifest.json")

    class Service:
        release_manifest = manifest
        load_timings = {}
        def predict_one(self, record):
            calls.append(record)
            return {
                "release_id": "fp007-v1", "algorithm": "Logistic Regression", "threshold": manifest["threshold"],
                "score": .8, "prediction": 1, "has_warnings": True, "warnings": ["MISSING_SCHEDULED_DURATION"],
                "warning_messages": ["Недостаточно примеров в train."],
            }

    real_predictor = predictor.Predictor()
    monkeypatch.setattr(predictor, "verify_files", lambda: manifest)
    monkeypatch.setattr(predictor, "create_local_session", lambda config: SimpleNamespace())
    monkeypatch.setattr(predictor.FlightPredictionService, "from_release", lambda *a, **k: Service())
    monkeypatch.setattr("dashboard.views.prediction.predictor", lambda: real_predictor)
    app = _page("Прогнозирование")
    distance = next(widget for widget in app.text_input if widget.label == "Расстояние, мили")
    duration = next(widget for widget in app.text_input if widget.label == "Длительность, мин")
    distance.set_value("-1")
    app.button[0].click().run()
    assert app.error and not calls and real_predictor.spark is None
    next(widget for widget in app.text_input if widget.label == distance.label).set_value("2475")
    next(widget for widget in app.text_input if widget.label == duration.label).set_value("")
    app.button[0].click().run()
    assert len(calls) == 1 and calls[0]["CRSElapsedTime"] is None
    assert any(item.value == "0.225" for item in app.metric)
    assert any(item.value == "0.800000" for item in app.metric)
    assert any("Недостаточно примеров" in item.value for item in app.warning)
    assert not app.exception
    assert real_predictor.load()[1] == {"cold": False}


def test_app_does_not_emit_fictional_prediction(monkeypatch):
    engine = predictor.Predictor()
    monkeypatch.setattr(predictor, "verify_files", lambda: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr("dashboard.views.prediction.predictor", lambda: engine)
    app = _page("Прогнозирование")
    app.button[0].click().run()
    assert engine.spark is None
    assert any("Файлы итоговой модели недоступны" in item.value for item in app.error)
    assert not any(item.label == "Оценка риска" for item in app.metric)
