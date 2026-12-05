"""Validation scores, threshold metrics, and compact score distributions."""

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from flight_predict.features import finite


def classify(score, threshold=0.5):
    return (score > threshold).cast("double")


def model_scores(frame, threshold=0.5, identifiers=()):
    probability = vector_to_array("probability")
    raw = vector_to_array("rawPrediction")
    score = probability[1]
    prediction = classify(score, threshold)
    return frame.select(*identifiers, "label", score.alias("score"), prediction.alias("prediction"),
                        (F.exists(raw, lambda x: ~finite(x))
                         | F.exists(probability, lambda x: ~finite(x) | (x < 0) | (x > 1))
                         | (F.abs(probability[0] + score - 1) > 1e-10)
                         | ~F.col("prediction").eqNullSafe(prediction)).alias("invalid"))


def dummy_scores(frame, positive_share):
    return frame.select("label", F.lit(positive_share).alias("score"), F.lit(0.0).alias("prediction"),
                        F.lit(False).alias("invalid"))


def divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def confusion_metrics(tp, fp, tn, fn):
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": divide(tp + tn, tp + fp + tn + fn),
            "balanced_accuracy": (recall + specificity) / 2, "precision": divide(tp, tp + fp),
            "recall": recall, "f1": divide(2 * tp, 2 * tp + fp + fn), "specificity": specificity}


def evaluate(scores, auc_bins):
    label, pred, score = map(F.col, ("label", "prediction", "score"))
    row = scores.agg(
        F.count("*").alias("rows"), F.count_if((label == 1) & (pred == 1)).alias("tp"),
        F.count_if((label == 0) & (pred == 1)).alias("fp"), F.count_if((label == 0) & (pred == 0)).alias("tn"),
        F.count_if((label == 1) & (pred == 0)).alias("fn"), F.avg(F.pow(score - label, 2)).alias("brier"),
        F.count_if(F.coalesce(F.col("invalid"), F.lit(True)) | ~finite(score) | (score < 0) | (score > 1))
        .alias("invalid"),
    ).first()
    if row.invalid or not row.rows or row.rows != row.tp + row.fp + row.tn + row.fn:
        raise ValueError("Validation contains invalid scores, labels or predictions")
    if not (row.tp + row.fn and row.tn + row.fp):
        raise ValueError("Both classes are required for validation AUC")
    evaluator = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="label", numBins=auc_bins)
    metrics = {"rows": row.rows, "brier": row.brier, **confusion_metrics(row.tp, row.fp, row.tn, row.fn),
               "roc_auc": evaluator.evaluate(scores, {evaluator.metricName: "areaUnderROC"}),
               "pr_auc": evaluator.evaluate(scores, {evaluator.metricName: "areaUnderPR"})}
    # Right-closed intervals preserve the exact operating point at 0.5.
    bins = F.ceil(score * 1000).cast("int").alias("bin")
    histogram = scores.groupBy(bins).agg(F.count_if(label == 1).alias("positive"),
                                        F.count_if(label == 0).alias("negative")).orderBy("bin").collect()
    return metrics, [{"upper_score": item.bin / 1000, "positive": item.positive, "negative": item.negative}
                     for item in histogram]
