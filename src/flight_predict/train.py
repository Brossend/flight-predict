"""Train FlightPredict classifiers and evaluate only the held-out validation period."""

import argparse
import logging
import os
import signal
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path

from pyspark import StorageLevel
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StructField, StructType

from flight_predict.eda import FLOOR_BYTES, ResourceSampler, _interrupt
from flight_predict.features import SPLITS
from flight_predict.ingestion import GIB, _write_json, require_space
from flight_predict.model_registry import (
    inference_examples, load_model, model_files, read_json, refresh_registry, verify_gold,
)
from flight_predict.spark import SparkConfig, create_local_session
from flight_predict.training_metrics import dummy_scores, evaluate, model_scores

LOGGER = logging.getLogger(__name__)
EXPERIMENTS = {"dummy": "dummy", "lr": "lr", "gbt_pilot": "gbt", "gbt": "gbt"}
TRAINING_COLUMNS = ("FlightDate", "features", "label", "Reporting_Airline", "Origin", "Dest")
RELOAD_TOLERANCE = 1e-12


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("MemAvailable is missing from procfs")


def spark_profile(spark):
    return {"master": spark.sparkContext.master, "driver_memory": spark.conf.get("spark.driver.memory"),
            "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
            "max_partition_bytes": spark.conf.get("spark.sql.files.maxPartitionBytes")}


class TrainingSampler(ResourceSampler):
    def __init__(self, spark, scratch, volume, free, seconds, minimum_memory):
        super().__init__(spark, scratch, volume, free)
        self.deadline = time.monotonic() + seconds
        self.minimum_memory = minimum_memory
        self.job_group = f"training-{uuid.uuid4()}"
        self.metrics["initial_available_memory_bytes"] = available_memory()
        self.metrics["minimum_available_memory_bytes"] = self.metrics["initial_available_memory_bytes"]
        self.metrics["logical_cpus"] = os.cpu_count()

    def __enter__(self):
        self.spark.sparkContext.setJobGroup(self.job_group, "Model training experiment", interruptOnCancel=True)
        return super().__enter__()

    def __exit__(self, *exc):
        super().__exit__(*exc)
        self.spark.sparkContext.setLocalProperty("spark.jobGroup.id", None)
        self.spark.sparkContext.setLocalProperty("spark.job.description", None)
        self.spark.sparkContext.setLocalProperty("spark.job.interruptOnCancel", None)

    def _sample_loop(self):
        while not self.stopped.is_set():
            try:
                memory = available_memory()
                self.metrics["minimum_available_memory_bytes"] = min(memory, self.metrics["minimum_available_memory_bytes"])
                if memory < self.minimum_memory:
                    raise ValueError(f"Available memory {memory} B below {self.minimum_memory} B")
                if time.monotonic() >= self.deadline:
                    raise ValueError("Experiment time budget exceeded")
                self._sample()
            except (OSError, ValueError) as error:
                self.failure = error
                LOGGER.error("%s", error)
                self.spark.sparkContext._jsc.sc().cancelJobGroupAndFutureJobs(self.job_group)
                return
            self.stopped.wait(self.metrics["sample_interval_seconds"])


def read_split(spark, gold, split):
    if split not in ("train", "validation"):
        raise ValueError("Only train and validation splits are available during training")
    return spark.read.parquet(str(gold)).where(F.col("split") == split).select(*TRAINING_COLUMNS)


def frame_stats(frame, split):
    start, end = SPLITS[split]
    row = frame.agg(F.count("*").alias("rows"), F.count_if(F.col("label") == 1).alias("positive"),
                    F.count_if(F.col("label") == 0).alias("negative"),
                    F.count_if(~F.coalesce(F.col("FlightDate").between(start, end), F.lit(False))).alias("outside")).first()
    if row.outside or not row.positive or not row.negative or row.rows != row.positive + row.negative:
        raise ValueError(f"Invalid {split} window or labels: {row}")
    return {name: row[name] for name in ("rows", "positive", "negative")}


def deterministic_sample(frame, size, seed):
    # Fully tied rows have identical model inputs and labels, so a tie cannot change the sample.
    key_columns = [name for name in TRAINING_COLUMNS if name != "features"]
    stable = F.to_json(F.struct(*key_columns, F.unwrap_udt("features").alias("vector")),
                       {"ignoreNullFields": "false"})
    return frame.withColumn("_stable", stable).orderBy(F.xxhash64(F.lit(seed), "_stable"), "_stable").limit(size).drop("_stable")


def class_weights(counts):
    return {str(label): counts["rows"] / (2 * counts[key]) for label, key in enumerate(("negative", "positive"))}


def fit_model(algorithm, frame, parameters):
    counts = frame_stats(frame, "train")
    return _classifier(algorithm, parameters).fit(frame), counts


def _classifier(algorithm, parameters):
    if algorithm == "lr":
        return LogisticRegression(**parameters)
    if algorithm == "gbt":
        estimator = GBTClassifier(**{key: value for key, value in parameters.items() if key != "thresholds"})
        if "thresholds" in parameters:
            estimator.setThresholds(parameters["thresholds"])
        return estimator
    raise ValueError(f"Unsupported classifier: {algorithm}")


def model_details(model, algorithm, component_order):
    if algorithm == "lr":
        iterations = model.summary.totalIterations
        history = model.summary.objectiveHistory
        return {"iterations": iterations, "objective_history": history,
                "iteration_limit_reached": iterations >= model.getMaxIter(), "intercept": model.intercept,
                "coefficients": dict(zip(component_order, model.coefficients, strict=True))}
    if algorithm == "gbt":
        return {"trees": len(model.trees),
                "feature_importance": dict(zip(component_order, model.featureImportances, strict=True))}
    return {}


def compare_reload(original, reloaded, validation, threshold):
    selected = deterministic_sample(validation, 64, 42).collect()
    probe = validation.sparkSession.createDataFrame(
        [(index, *row) for index, row in enumerate(selected)],
        StructType([StructField("_probe_id", LongType(), False), *validation.schema.fields]),
    )
    columns = ("score", "prediction", "label")

    def rows(model):
        transformed = model_scores(model.transform(probe), threshold, identifiers=("_probe_id",))
        result = transformed.orderBy("_probe_id").select(*columns, "invalid").collect()
        if any(row.invalid is not False for row in result):
            raise ValueError("Invalid predictions during reload check")
        return [tuple(row)[:3] for row in result]

    before, after = rows(original), rows(reloaded)
    if len(before) != len(selected) or len(after) != len(selected) or not selected:
        raise ValueError("Reload probe row count differs")
    difference = max(abs(old[0] - new[0]) for old, new in zip(before, after, strict=True))
    if difference > RELOAD_TOLERANCE or any(a[1:] != b[1:] for a, b in zip(before, after, strict=True)):
        raise ValueError("Predictions differ after reload")
    return {"rows": len(before), "max_absolute_score_difference": difference, "tolerance": RELOAD_TOLERANCE}


def run_experiment(spark, args, config, identity, manifest, scratch, experiment):
    start = time.perf_counter()
    algorithm = EXPERIMENTS[experiment]
    sealed = args.models / experiment
    if sealed.exists():
        raise FileExistsError(f"Experiment already exists: {experiment}. Use --verify or a new model directory")
    sample_size = config["sample_sizes"].get(experiment)
    if experiment == "gbt":
        sample_size = args.train_limit
    threshold = config["threshold"]
    parameters = {} if algorithm == "dummy" else {"featuresCol": "features", "labelCol": "label", **config[algorithm]}
    if algorithm == "lr":
        parameters["threshold"] = threshold
    if algorithm == "gbt":
        parameters["seed"] = config["seed"]
        parameters["thresholds"] = [1 - threshold, threshold]
    LOGGER.info("Starting %s, train_limit=%s, parameters=%s", experiment, sample_size, parameters)
    free = require_space(scratch, GIB, FLOOR_BYTES, args.physical_volume)
    sampler = TrainingSampler(spark, scratch, args.physical_volume, free, config["max_seconds"],
                              config["minimum_available_mib"] * 2**20)
    timings = {}
    try:
        with sampler:
            train = read_split(spark, args.gold, "train")
            validation = read_split(spark, args.gold, "validation")
            expected = {split["split"]: {key: split[key] for key in ("rows", "positive", "negative")}
                        for split in manifest["splits"] if split["split"] != "test"}
            counts = frame_stats(train, "train")
            if counts != expected["train"] or frame_stats(validation, "validation") != expected["validation"]:
                raise ValueError("Train or validation counts differ from verified Gold")
            if sample_size:
                sample_path = scratch / f"{experiment}-sample"
                deterministic_sample(train, sample_size, config["seed"]).write.parquet(str(sample_path))
                train = spark.read.parquet(str(sample_path))
                counts = frame_stats(train, "train")
                if counts["rows"] != sample_size:
                    raise ValueError("Requested training subsample does not fit the verified train")
            sampler.check()
            timings["input_seconds"] = time.perf_counter() - start
            if algorithm == "dummy":
                parameters["positive_share"] = counts["positive"] / counts["rows"]
                model = None
                timings["fit_seconds"] = 0.0
            else:
                before = time.perf_counter()
                try:
                    model = _classifier(algorithm, parameters).fit(train)
                finally:
                    timings["fit_seconds"] = time.perf_counter() - before
            sampler.check()
            LOGGER.info("%s fit complete, rows=%d, %.3fs", experiment, counts["rows"], timings["fit_seconds"])
            before = time.perf_counter()
            scores = (dummy_scores(validation, parameters["positive_share"]) if model is None
                      else model_scores(model.transform(validation), threshold)).persist(StorageLevel.DISK_ONLY)
            try:
                if scores.count() != expected["validation"]["rows"]:
                    raise ValueError("Validation transform changed row count")
                timings["transform_seconds"] = time.perf_counter() - before
                before = time.perf_counter()
                metrics, histogram = evaluate(scores, config["auc_bins"])
                timings["metrics_seconds"] = time.perf_counter() - before
            finally:
                scores.unpersist(blocking=True)
            sampler.check()
            record = {"id": experiment, "algorithm": algorithm, "input": identity, "parameters": parameters,
                      "train": counts, "threshold": threshold, "auc_bins": config["auc_bins"],
                      "sample": {"seed": config["seed"], "limit": sample_size, "order": "xxhash64(seed, canonical row), canonical row"}
                      if sample_size else None, "metrics": metrics, "spark_version": spark.version,
                      "spark": spark_profile(spark)}
            order = read_json(args.gold / "_preprocessor/parameters.json")["component_order"]
            details = model_details(model, algorithm, order)
            with tempfile.TemporaryDirectory(dir=args.models, prefix=".training-stage-") as staging:
                release = Path(staging) / "release"
                release.mkdir()
                before = time.perf_counter()
                if model is not None:
                    model.save(str(release / "model"))
                record["files"] = model_files(release / "model")
                record["model_bytes"] = sum(item["bytes"] for item in record["files"].values())
                timings["save_seconds"] = time.perf_counter() - before
                _write_json(release / "experiment.json", record)
                before = time.perf_counter()
                reloaded, _ = load_model(release, identity)
                record["reload"] = compare_reload(model, reloaded, validation, threshold) if model is not None else {"parameters_verified": True}
                examples = inference_examples(spark, args.gold, reloaded, record)
                timings["reload_and_inference_seconds"] = time.perf_counter() - before
                timings["elapsed_seconds"] = time.perf_counter() - start
                record.update({"timings": timings, "resources": sampler.metrics})
                _write_json(release / "experiment.json", record)
                _write_json(release / "evaluation.json", {"details": details, "threshold_histogram": histogram,
                                                          "examples": examples})
                sampler.check()
                release.rename(sealed)
    except (Exception, KeyboardInterrupt) as error:
        error_text = str(error).lower()
        reason = next((label for marker, label in (
            ("outofmemoryerror", "JVM out of memory"), ("no space left", "Storage exhausted"),
            ("connection refused", "Spark JVM disconnected"), ("train window", "Invalid train window or labels"),
        ) if marker in error_text), None)
        _write_json(args.models / f"{experiment}-failure-{time.time_ns()}.json", {"experiment": experiment, "parameters": parameters,
                    "timings": timings, "resources": sampler.metrics, "error_type": type(error).__name__,
                    "elapsed_seconds": time.perf_counter() - start, "train_limit": sample_size,
                    "train": locals().get("counts"),
                    "guard": str(sampler.failure) if sampler.failure else None, "reason": reason})
        raise
    refresh_registry(args.models)
    LOGGER.info("PASS %s, validation=%d, ROC-AUC=%.6f, PR-AUC=%.6f, elapsed=%.3fs", experiment, metrics["rows"],
                metrics["roc_auc"], metrics["pr_auc"], timings["elapsed_seconds"])


def verify_releases(spark, args, identity):
    releases = [path.parent for path in sorted(args.models.glob("*/experiment.json"))
                if not path.parent.name.startswith(".")]
    if not releases:
        raise ValueError("No saved experiments to verify")
    registry = read_json(args.models / "model_registry.json")["experiments"]
    if registry != [read_json(path / "experiment.json") for path in releases]:
        raise ValueError("Model registry differs from saved releases")
    for release in releases:
        model, record = load_model(release, identity)
        examples = inference_examples(spark, args.gold, model, record)
        evaluation = read_json(release / "evaluation.json")
        if any(abs(new["score"] - old["score"]) > RELOAD_TOLERANCE
               or {**new, "score": old["score"]} != old
               for new, old in zip(examples, evaluation["examples"], strict=True)):
            raise ValueError(f"Stored synthetic inference results differ: {record['id']}")
        LOGGER.info("Verified saved experiment: %s", record["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "suite"), default="suite")
    parser.add_argument("--config", type=Path, default=Path("configs/training.json"))
    parser.add_argument("--gold", type=Path, default=Path("data/processed/ml_ready"))
    parser.add_argument("--manifest", type=Path, default=Path("docs/feature-engineering/feature_manifest.json"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--report", type=Path, default=Path("docs/model-training"))
    parser.add_argument("--physical-volume", type=Path, default=Path("/mnt/c"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-seconds", type=int)
    parser.add_argument("--train-limit", type=int, help="Explicit train size for an evidence-supported GBT fallback")
    parser.add_argument("--verify", action="store_true", help="Verify saved models and rerun synthetic inference")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.max_seconds is not None:
        config["max_seconds"] = args.max_seconds
    if not 0 < config["threshold"] < 1 or not 1 <= config["max_seconds"] <= 3600 or config["auc_bins"] < 0:
        parser.error("Invalid threshold, time budget or AUC bin count")
    if args.train_limit is not None and (args.experiment != "gbt" or not 2 <= args.train_limit <= 6743403):
        parser.error("--train-limit is available for GBT and must be between 2 and 6743403")
    if not 2 <= config["sample_sizes"]["gbt_pilot"] <= 6743403:
        parser.error("Invalid GBT pilot size")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    signal.signal(signal.SIGTERM, _interrupt)
    args.gold, args.models, args.report = (path.resolve() for path in (args.gold, args.models, args.report))
    for output in (args.models, args.report):
        if output == args.gold or args.gold in output.parents or output in args.gold.parents:
            raise ValueError("Experiment outputs must be separate from Gold")
    if args.models == args.report or args.models in args.report.parents or args.report in args.models.parents:
        raise ValueError("Reports must be separate from local models")
    args.models.mkdir(parents=True, exist_ok=True)
    free = require_space(args.models, GIB, FLOOR_BYTES, args.physical_volume)
    LOGGER.info("Preflight: available_memory=%d B, logical_cpus=%d, physical_free=%d B", available_memory(), os.cpu_count(), free)
    identity, manifest = verify_gold(args.gold, args.manifest)
    LOGGER.info("Verified Gold and its preprocessor: %s", identity)
    experiments = ("dummy", "lr", "gbt_pilot") if args.experiment == "suite" else (args.experiment,)
    lock = args.models / ".training-lock"
    lock.mkdir()
    try:
        if not args.verify:
            if args.experiment == "suite":
                experiments = tuple(name for name in experiments if not (args.models / name).exists())
            budget = read_json(args.models / "training_manifest.json") if (args.models / "training_manifest.json").exists() else {"attempts": []}
            count = sum(EXPERIMENTS[name] != "dummy" for name in experiments)
            if len(budget["attempts"]) + count > min(6, config["max_experiments"]):
                raise ValueError("Classifier experiment budget exhausted")
        with tempfile.TemporaryDirectory(prefix="flight-predict-training-") as directory:
            scratch = Path(directory)
            spark = create_local_session(replace(SparkConfig.from_env(), temp_dir=scratch / "spark"))
            try:
                if args.verify:
                    verify_releases(spark, args, identity)
                else:
                    for experiment in experiments:
                        if (args.models / experiment).exists():
                            raise FileExistsError(f"Experiment already saved: {experiment}")
                        if experiment == "gbt":
                            spark.conf.set("spark.sql.files.maxPartitionBytes", config["gbt_max_partition_bytes"])
                        if EXPERIMENTS[experiment] != "dummy":
                            budget["attempts"].append({"id": experiment, "configuration": config,
                                                       "explicit_train_limit": args.train_limit, "input": identity,
                                                       "spark": spark_profile(spark)})
                            _write_json(args.models / "training_manifest.json", budget)
                        run_experiment(spark, args, config, identity, manifest, scratch, experiment)
            finally:
                spark.stop()
    finally:
        try:
            from flight_predict.training_reports import export_reports
            export_reports(args.models, args.report, args.manifest.parent / "feature_lineage.csv")
        finally:
            lock.rmdir()


if __name__ == "__main__":
    main()
