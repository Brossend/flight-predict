"""Threshold curves, calibration, ROC/PR curves, and baseline metrics for model evaluation."""

import math

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import functions as F

from flight_predict.features import finite
from flight_predict.training_metrics import divide

EPSILON = 1e-15
CALIBRATION_BINS = 10
THRESHOLD_STEPS = 1000
CURVE_BINS = 10000
KEY_THRESHOLDS = (0.15, 0.20, 0.225, 0.25, 0.261, 0.30, 0.50)


def extended_confusion_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    """Compute binary classification metrics from confusion counts."""
    rows = tp + fp + tn + fn
    actual_positives = tp + fn
    actual_negatives = tn + fp
    predicted_positives = tp + fp
    recall = divide(tp, actual_positives)
    specificity = divide(tn, actual_negatives)
    return {
        "rows": rows,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "actual_positives": actual_positives,
        "actual_negatives": actual_negatives,
        "predicted_positives": predicted_positives,
        "positive_share": divide(actual_positives, rows),
        "alert_rate": divide(predicted_positives, rows),
        "accuracy": divide(tp + tn, rows),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": divide(tp, predicted_positives),
        "recall": recall,
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "specificity": specificity,
        "false_positive_rate": divide(fp, actual_negatives),
    }


def always_negative_metrics(positive: int, negative: int) -> dict:
    """Exact metrics for a constant negative (class 0) predictor."""
    return {
        "id": "always_negative",
        "score": 0.0,
        "rule": "always 0",
        "brier": divide(positive, positive + negative),
        **extended_confusion_metrics(0, 0, negative, positive),
    }


def always_positive_metrics(positive: int, negative: int) -> dict:
    """Exact metrics for a constant positive (class 1) predictor."""
    return {
        "id": "always_positive",
        "score": 1.0,
        "rule": "always 1",
        "brier": divide(negative, positive + negative),
        **extended_confusion_metrics(positive, negative, 0, 0),
    }


def constant_score_metrics(positive: int, negative: int, score: float, threshold: float) -> dict:
    """Exact metrics for a constant probability baseline (Dummy) under score > threshold."""
    rows = positive + negative
    predicted_positive = score > threshold
    tp, fp, tn, fn = (positive, negative, 0, 0) if predicted_positive else (0, 0, negative, positive)
    clipped = min(max(score, EPSILON), 1.0 - EPSILON)
    brier = divide(positive * (1.0 - score) ** 2 + negative * score ** 2, rows)
    log_loss = divide(
        -(positive * math.log(clipped) + negative * math.log(1.0 - clipped)),
        rows,
    )
    return {
        "id": "dummy",
        "score": score,
        "threshold": threshold,
        "rule": "score > threshold",
        "roc_auc": 0.5,
        "pr_auc": divide(positive, rows),
        "brier": brier,
        "log_loss": log_loss,
        **extended_confusion_metrics(tp, fp, tn, fn),
    }


def exact_score_bin(score_col, steps: int = THRESHOLD_STEPS):
    """Map score in [0, 1] to integer bin k in 0..steps so (bin > k) <=> (score > k / steps)."""
    approx = F.ceil(score_col * float(steps)).cast("int")
    lower = (approx - 1) / float(steps)
    upper = approx / float(steps)
    return (
        F.when(score_col <= 0.0, F.lit(0))
        .when((approx > 0) & (score_col <= lower), approx - 1)
        .when((approx < steps) & (score_col > upper), approx + 1)
        .otherwise(F.least(F.greatest(approx, F.lit(0)), F.lit(steps)))
    )


def score_histogram(scores, steps: int = THRESHOLD_STEPS) -> list[dict]:
    """Aggregate exact right-closed score histogram bins in a single Spark scan."""
    bin_col = exact_score_bin(F.col("score"), steps).alias("bin")
    rows = (
        scores.groupBy(bin_col)
        .agg(
            F.count_if(F.col("label") == 1).alias("positive"),
            F.count_if(F.col("label") == 0).alias("negative"),
        )
        .orderBy("bin")
        .collect()
    )
    return [{"bin": int(row.bin), "upper_score": row.bin / float(steps), "positive": int(row.positive),
             "negative": int(row.negative)} for row in rows]


def threshold_curve_from_histogram(histogram: list[dict], steps: int = THRESHOLD_STEPS) -> list[dict]:
    """Compute metrics for all thresholds k / steps (k = 0..steps) under strict score > threshold."""
    pos_bins = [0] * (steps + 1)
    neg_bins = [0] * (steps + 1)
    for item in histogram:
        idx = int(item["bin"]) if "bin" in item else round(float(item["upper_score"]) * steps)
        if not 0 <= idx <= steps:
            raise ValueError(f"Histogram bin index out of range [0, {steps}]: {idx}")
        pos_bins[idx] += int(item["positive"])
        neg_bins[idx] += int(item["negative"])

    total_pos = sum(pos_bins)
    total_neg = sum(neg_bins)
    if total_pos + total_neg == 0:
        raise ValueError("Histogram is empty")

    # Suffix sums over b > k correspond directly to strict condition score > k / steps.
    tp = 0
    fp = 0
    curve = [None] * (steps + 1)
    for k in range(steps, -1, -1):
        if k < steps:
            tp += pos_bins[k + 1]
            fp += neg_bins[k + 1]
        fn = total_pos - tp
        tn = total_neg - fp
        curve[k] = {"threshold": k / float(steps), **extended_confusion_metrics(tp, fp, tn, fn)}
    return curve


def verify_key_thresholds_on_scores(scores, thresholds: list[float] | tuple[float, ...]) -> list[dict]:
    """Verify confusion counts and metrics directly against continuous score > threshold."""
    unique = sorted({float(t) for t in thresholds})
    aggs = [
        F.count("*").alias("rows"),
        F.count_if(F.col("label") == 1).alias("total_pos"),
        F.count_if(F.col("label") == 0).alias("total_neg"),
    ]
    for index, threshold in enumerate(unique):
        pred = F.col("score") > F.lit(threshold)
        aggs.append(F.count_if((F.col("label") == 1) & pred).alias(f"tp_{index}"))
        aggs.append(F.count_if((F.col("label") == 0) & pred).alias(f"fp_{index}"))
    row = scores.agg(*aggs).first()
    total_pos = int(row.total_pos)
    total_neg = int(row.total_neg)
    if int(row.rows) != total_pos + total_neg:
        raise ValueError("Score frame contains non-binary labels")
    results = []
    for index, threshold in enumerate(unique):
        tp = int(row[f"tp_{index}"])
        fp = int(row[f"fp_{index}"])
        fn = total_pos - tp
        tn = total_neg - fp
        results.append({"threshold": threshold, **extended_confusion_metrics(tp, fp, tn, fn)})
    return results


def select_operating_threshold(threshold_rows: list[dict]) -> dict:
    """Select operating threshold maximizing positive F1, then precision, then threshold."""
    if not threshold_rows:
        raise ValueError("Threshold grid cannot be empty")
    return max(threshold_rows, key=lambda row: (row["f1"], row["precision"], row["threshold"]))


def analyze_threshold_options(threshold_rows: list[dict], positive: int, negative: int) -> dict:
    """Summarize primary operating threshold and alternative decision strategies."""
    by_threshold = {round(row["threshold"] * THRESHOLD_STEPS): row for row in threshold_rows}
    optimal_f1 = select_operating_threshold(threshold_rows)
    default_0_5 = by_threshold[500]
    max_bal_acc = max(
        threshold_rows,
        key=lambda row: (row["balanced_accuracy"], row["precision"], row["threshold"]),
    )
    recall_ge_half = [row for row in threshold_rows if row["recall"] >= 0.5]
    max_prec_recall_ge_0_5 = (
        max(recall_ge_half, key=lambda row: (row["precision"], row["f1"], row["threshold"]))
        if recall_ge_half else None
    )
    high_recall_rows = [row for row in threshold_rows if row["recall"] >= 0.75]
    high_recall = (
        max(high_recall_rows, key=lambda row: (row["precision"], row["f1"], row["threshold"]))
        if high_recall_rows else None
    )
    return {
        "selection_rule": "max f1 on 0.000..1.000 (step 0.001), tie-break max precision, then max threshold",
        "optimal_f1": optimal_f1,
        "alternatives": {
            "default_0_5": default_0_5,
            "max_balanced_accuracy": max_bal_acc,
            "max_precision_recall_ge_0_5": max_prec_recall_ge_0_5,
            "high_recall_ge_0_75": high_recall,
            "always_positive": always_positive_metrics(positive, negative),
            "always_negative": always_negative_metrics(positive, negative),
        },
    }


def compute_ece(calibration_bins: list[dict]) -> float:
    """Compute Expected Calibration Error skipping empty bins."""
    total_rows = sum(item["rows"] for item in calibration_bins)
    if total_rows <= 0:
        raise ValueError("Cannot compute ECE on zero total observations")
    return sum(
        (item["rows"] / total_rows) * item["abs_difference"]
        for item in calibration_bins
        if item["rows"] > 0
    )


def compute_calibration_and_logloss(
    scores,
    n_bins: int = CALIBRATION_BINS,
    eps: float = EPSILON,
) -> tuple[dict, list[dict]]:
    """Compute Brier score, clipped Log Loss, calibration bins, and ECE in a single Spark scan."""
    if n_bins < 1:
        raise ValueError("Calibration bin count must be positive")
    if not 0 < eps < 0.5:
        raise ValueError("Probability clipping epsilon must be in (0, 0.5)")
    score = F.col("score")
    label = F.col("label")
    clipped = F.least(F.greatest(score, F.lit(eps)), F.lit(1.0 - eps))
    log_loss_expr = -(label * F.log(clipped) + (1.0 - label) * F.log(1.0 - clipped))
    cal_bin_expr = F.least(F.floor(score * float(n_bins)).cast("int"), F.lit(n_bins - 1)).alias("cal_bin")

    invalid = scores.where(~finite(score) | (score < 0) | (score > 1) | ~label.isin(0, 1)).limit(1).count()
    if invalid:
        raise ValueError("Scores must be finite in [0, 1] with binary labels")

    rows = (
        scores.groupBy(cal_bin_expr)
        .agg(
            F.count("*").alias("rows"),
            F.count_if(label == 1).alias("positive"),
            F.sum(score).alias("sum_score"),
            F.sum(F.pow(score - label, 2)).alias("sum_brier"),
            F.sum(log_loss_expr).alias("sum_log_loss"),
        )
        .orderBy("cal_bin")
        .collect()
    )
    by_bin = {int(row.cal_bin): row for row in rows}
    total_rows = sum(int(row.rows) for row in rows)
    total_pos = sum(int(row.positive) for row in rows)
    total_score = sum(float(row.sum_score) for row in rows)
    total_brier = sum(float(row.sum_brier) for row in rows)
    total_log_loss = sum(float(row.sum_log_loss) for row in rows)
    if total_rows == 0:
        raise ValueError("Cannot evaluate calibration on an empty dataset")

    bins = []
    for idx in range(n_bins):
        lower = idx / float(n_bins)
        upper = (idx + 1) / float(n_bins)
        row = by_bin.get(idx)
        if row is None or int(row.rows) == 0:
            bins.append({
                "bin_index": idx,
                "bin_lower": lower,
                "bin_upper": upper,
                "rows": 0,
                "positive": 0,
                "mean_score": None,
                "observed_rate": None,
                "difference": None,
                "abs_difference": None,
            })
        else:
            count = int(row.rows)
            pos = int(row.positive)
            mean_score = float(row.sum_score) / count
            observed_rate = pos / count
            diff = mean_score - observed_rate
            bins.append({
                "bin_index": idx,
                "bin_lower": lower,
                "bin_upper": upper,
                "rows": count,
                "positive": pos,
                "mean_score": mean_score,
                "observed_rate": observed_rate,
                "difference": diff,
                "abs_difference": abs(diff),
            })

    summary = {
        "rows": total_rows,
        "positive": total_pos,
        "positive_share": total_pos / total_rows,
        "mean_score": total_score / total_rows,
        "brier": total_brier / total_rows,
        "log_loss": total_log_loss / total_rows,
        "log_loss_eps": eps,
        "ece": compute_ece(bins),
        "non_empty_bins": sum(1 for item in bins if item["rows"] > 0),
        "total_bins": n_bins,
    }
    return summary, bins


def curves_from_fine_histogram(histogram: list[dict], steps: int = CURVE_BINS) -> dict:
    """Compute ROC and PR curve points plus curve-integrated AUCs and Average Precision."""
    ordered = sorted(histogram, key=lambda item: int(item["bin"]), reverse=True)
    total_pos = sum(int(item["positive"]) for item in ordered)
    total_neg = sum(int(item["negative"]) for item in ordered)
    if total_pos == 0 or total_neg == 0:
        raise ValueError("Both positive and negative classes are required for ROC/PR curves")

    roc_points = [{"threshold": 1.0, "fpr": 0.0, "tpr": 0.0}]
    raw_pr = []
    tp = 0
    fp = 0
    prev_recall = 0.0
    average_precision = 0.0
    for item in ordered:
        pos = int(item["positive"])
        neg = int(item["negative"])
        if pos == 0 and neg == 0:
            continue
        tp += pos
        fp += neg
        fpr = fp / total_neg
        tpr = tp / total_pos
        precision = tp / (tp + fp)
        threshold = (int(item["bin"]) - 1) / float(steps) if int(item["bin"]) > 0 else 0.0
        roc_points.append({"threshold": max(0.0, threshold), "fpr": fpr, "tpr": tpr})
        raw_pr.append({"threshold": max(0.0, threshold), "recall": tpr, "precision": precision})
        average_precision += (tpr - prev_recall) * precision
        prev_recall = tpr

    pr_points = [{"threshold": 1.0, "recall": 0.0, "precision": raw_pr[0]["precision"]}, *raw_pr]
    roc_auc_curve = sum(
        (b["fpr"] - a["fpr"]) * (a["tpr"] + b["tpr"]) / 2
        for a, b in zip(roc_points, roc_points[1:])
    )
    pr_auc_curve = sum(
        (b["recall"] - a["recall"]) * (a["precision"] + b["precision"]) / 2
        for a, b in zip(pr_points, pr_points[1:])
    )
    return {
        "roc_points": roc_points,
        "pr_points": pr_points,
        "roc_auc_curve": roc_auc_curve,
        "pr_auc_curve": pr_auc_curve,
        "average_precision": average_precision,
    }


def compute_roc_pr_curves(scores, auc_bins: int = THRESHOLD_STEPS, curve_steps: int = CURVE_BINS) -> dict:
    """Compute Spark BinaryClassificationEvaluator AUCs and fine-grained ROC/PR curves."""
    evaluator = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="label", numBins=auc_bins)
    spark_roc_auc = float(evaluator.evaluate(scores, {evaluator.metricName: "areaUnderROC"}))
    spark_pr_auc = float(evaluator.evaluate(scores, {evaluator.metricName: "areaUnderPR"}))
    fine_hist = score_histogram(scores, steps=curve_steps)
    curves = curves_from_fine_histogram(fine_hist, steps=curve_steps)
    return {
        "spark_roc_auc": spark_roc_auc,
        "spark_pr_auc": spark_pr_auc,
        "auc_bins": auc_bins,
        "curve_steps": curve_steps,
        **curves,
    }


def full_binary_evaluation(
    scores,
    threshold: float,
    auc_bins: int = THRESHOLD_STEPS,
    n_cal_bins: int = CALIBRATION_BINS,
    eps: float = EPSILON,
) -> tuple[dict, list[dict]]:
    """Compute complete binary evaluation metrics on a scored Spark DataFrame at fixed threshold."""
    label = F.col("label")
    score = F.col("score")
    pred = (score > F.lit(threshold)).cast("double")
    counts = scores.agg(
        F.count("*").alias("rows"),
        F.count_if((label == 1) & (pred == 1)).alias("tp"),
        F.count_if((label == 0) & (pred == 1)).alias("fp"),
        F.count_if((label == 0) & (pred == 0)).alias("tn"),
        F.count_if((label == 1) & (pred == 0)).alias("fn"),
    ).first()
    confusion = extended_confusion_metrics(int(counts.tp), int(counts.fp), int(counts.tn), int(counts.fn))
    cal_summary, cal_bins = compute_calibration_and_logloss(scores, n_bins=n_cal_bins, eps=eps)
    evaluator = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="label", numBins=auc_bins)
    roc_auc = float(evaluator.evaluate(scores, {evaluator.metricName: "areaUnderROC"}))
    pr_auc = float(evaluator.evaluate(scores, {evaluator.metricName: "areaUnderPR"}))
    metrics = {
        "threshold": threshold,
        "auc_bins": auc_bins,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": cal_summary["brier"],
        "log_loss": cal_summary["log_loss"],
        "log_loss_eps": cal_summary["log_loss_eps"],
        "ece": cal_summary["ece"],
        "mean_score": cal_summary["mean_score"],
        **confusion,
    }
    return metrics, cal_bins
