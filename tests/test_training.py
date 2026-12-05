from datetime import date

import pytest
from pyspark.sql import functions as F

from flight_predict.features import fit
from flight_predict.ingestion import _write_json
from flight_predict.model_registry import inference_examples, load_model, model_files
from flight_predict.spark import SparkConfig, create_local_session
from flight_predict.train import TrainingSampler, class_weights, compare_reload, deterministic_sample, fit_model, read_split
from flight_predict.training_metrics import classify, confusion_metrics, dummy_scores, evaluate, model_scores


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    session = create_local_session(SparkConfig(temp_dir=tmp_path_factory.mktemp("spark-training")))
    yield session
    session.stop()


@pytest.fixture(scope="module")
def gold(spark, tmp_path_factory):
    path = tmp_path_factory.mktemp("training-gold") / "gold"
    scheduled = spark.range(24).selectExpr(
        "date_add(DATE '2023-02-01', int(id)) AS FlightDate", "'AA' AS Reporting_Airline",
        "'ATL' AS Origin", "'LAX' AS Dest", "int(id) AS scheduled_departure_hour",
        "15 AS scheduled_departure_minute", "10 AS scheduled_arrival_hour", "20 AS scheduled_arrival_minute",
        "double(100 + id * 10) AS Distance", "305D AS CRSElapsedTime", "'valid' AS scheduled_duration_quality",
        "double(id >= 16) AS label", "'train' AS split",
    )
    preprocessor, _ = fit(scheduled)
    train = preprocessor.transform(scheduled, include_label=True).select(
        "FlightDate", "features", "label", "Reporting_Airline", "Origin", "Dest")
    validation = train.withColumn("FlightDate", F.add_months("FlightDate", 12))
    test = train.withColumn("FlightDate", F.add_months("FlightDate", 18))
    train.withColumn("split", F.lit("train")).unionByName(validation.withColumn("split", F.lit("validation"))) \
        .unionByName(test.withColumn("split", F.lit("test"))).write.partitionBy("split").parquet(str(path))
    preprocessor.save(path / "_preprocessor")
    return path, {"preprocessor_fingerprint": preprocessor.parameters["fingerprint"]}


@pytest.mark.integration
def test_temporal_reads_and_deterministic_sample(spark, gold):
    path, _ = gold
    train = read_split(spark, path, "train")
    validation = read_split(spark, path, "validation")
    assert train.count() == validation.count() == 24
    assert train.select(F.year("FlightDate")).distinct().first()[0] == 2023
    assert validation.select(F.year("FlightDate")).distinct().first()[0] == 2024
    with pytest.raises(ValueError, match="Only train and validation"):
        read_split(spark, path, "test")
    for frame in (validation, train.withColumn("FlightDate", F.lit(date(2024, 7, 1)))):
        with pytest.raises(ValueError, match="Invalid train window"):
            fit_model("lr", frame, {})
    sample = deterministic_sample(train, 8, 42).collect()
    assert len(sample) == 8
    assert sample == deterministic_sample(train.repartition(3), 8, 42).collect()
    assert sample != deterministic_sample(train, 8, 43).collect()


def test_class_weights_and_zero_division():
    assert class_weights({"rows": 10, "negative": 8, "positive": 2}) == {"0": 0.625, "1": 2.5}
    assert confusion_metrics(0, 0, 4, 1)["precision"] == 0


@pytest.mark.integration
def test_resource_guard_cancels_only_its_job_group(spark, tmp_path):
    sampler = TrainingSampler(spark, tmp_path, None, 2**40, 0, 0)
    with sampler:
        sampler.worker.join(timeout=10)
        with pytest.raises(RuntimeError, match="time budget exceeded"):
            sampler.check()
        with pytest.raises(Exception, match="cancel"):
            spark.range(10).count()
    assert spark.range(10).count() == 10


@pytest.mark.integration
def test_metrics_on_continuous_scores(spark):
    sample = spark.createDataFrame([(1., .9), (0., .7), (1., .5), (0., .2)], ["label", "score"])
    metrics, bins = evaluate(sample.withColumns({"prediction": classify(F.col("score")), "invalid": F.lit(False)}), 0)
    assert [metrics[key] for key in ("tp", "fp", "tn", "fn")] == [1, 1, 1, 1]
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == .5
    assert metrics["roc_auc"] == .75
    assert metrics["pr_auc"] == pytest.approx(19 / 24)
    assert metrics["brier"] == pytest.approx(.1975)
    assert bins[1] == {"upper_score": .5, "positive": 1, "negative": 0}
    dummy, _ = evaluate(dummy_scores(sample, .25), 0)
    assert dummy["roc_auc"] == dummy["pr_auc"] == dummy["accuracy"] == .5
    assert dummy["recall"] == dummy["precision"] == dummy["f1"] == 0
    assert dummy["brier"] == pytest.approx(.3125)


@pytest.mark.integration
@pytest.mark.parametrize(("algorithm", "params"), [
    ("lr", {"maxIter": 3}),
    ("gbt", {"maxIter": 2, "maxDepth": 2, "thresholds": [.5, .5]}),
])
def test_fit_reload_and_inference(spark, gold, tmp_path, algorithm, params):
    path, identity = gold
    model, counts = fit_model(algorithm, read_split(spark, path, "train"), params)
    assert counts == {"rows": 24, "positive": 8, "negative": 16}
    model.save(str(tmp_path / "model"))
    record = {"id": algorithm, "algorithm": algorithm, "input": identity, "threshold": .5,
              "files": model_files(tmp_path / "model")}
    _write_json(tmp_path / "experiment.json", record)
    loaded, saved = load_model(tmp_path, identity)
    validation = read_split(spark, path, "validation")
    assert not model_scores(loaded.transform(validation)).where("invalid").count()
    assert compare_reload(model, loaded, validation, .5)["max_absolute_score_difference"] == 0
    examples = inference_examples(spark, path, loaded, saved)
    assert len(examples) == 2 and examples[-1]["carrier_bucket"] == "OTHER"
    with pytest.raises(ValueError, match="Preprocessor fingerprint"):
        inference_examples(spark, path, loaded, {**saved, "input": {"preprocessor_fingerprint": "changed"}})
    (tmp_path / "model/extra").touch()
    with pytest.raises(ValueError, match="fingerprint"):
        load_model(tmp_path, identity)
