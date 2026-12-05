"""Aggregated error analysis across scheduled flight dimensions on the fixed test set."""

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

from flight_predict.evaluation_metrics import extended_confusion_metrics

MIN_GROUP_ROWS = 1000
MIN_GROUP_POSITIVES = 100
DEPARTURE_MINUTES_IDX = 8
DISTANCE_MILES_IDX = 14


def enrich_error_dimensions(frame: DataFrame) -> DataFrame:
    """Attach scheduled-only grouping columns from Gold metadata and feature vector."""
    arr = vector_to_array("features")
    dep_hour = F.floor(arr[DEPARTURE_MINUTES_IDX] / 60.0).cast("int")
    dist = arr[DISTANCE_MILES_IDX]
    distance_band = (
        F.when(dist < 250.0, "<250")
        .when(dist < 500.0, "250-499")
        .when(dist < 1000.0, "500-999")
        .when(dist < 1500.0, "1000-1499")
        .otherwise("1500+")
    )
    return frame.withColumns({
        "flight_month": F.date_format("FlightDate", "yyyy-MM"),
        "day_of_week": (F.weekday("FlightDate") + 1).cast("int"),
        "scheduled_departure_hour": dep_hour,
        "distance_band": distance_band,
        "carrier_other_group": F.when(F.col("carrier_bucket") == "OTHER", "OTHER").otherwise("KNOWN"),
        "origin_other_group": F.when(F.col("origin_bucket") == "OTHER", "OTHER").otherwise("KNOWN"),
        "destination_other_group": F.when(F.col("destination_bucket") == "OTHER", "OTHER").otherwise("KNOWN"),
        "route_other_group": F.when(F.col("route_bucket") == "OTHER", "OTHER").otherwise("KNOWN"),
    })


def _aggregate_dimension(
    enriched: DataFrame,
    dimension: str,
    column_name: str,
    min_rows: int = MIN_GROUP_ROWS,
    min_positives: int = MIN_GROUP_POSITIVES,
) -> list[dict]:
    label = F.col("label")
    pred = F.col("prediction")
    score = F.col("score")
    rows = (
        enriched.groupBy(F.col(column_name).cast("string").alias("group_value"))
        .agg(
            F.count_if((label == 1) & (pred == 1)).alias("tp"),
            F.count_if((label == 0) & (pred == 1)).alias("fp"),
            F.count_if((label == 0) & (pred == 0)).alias("tn"),
            F.count_if((label == 1) & (pred == 0)).alias("fn"),
            F.avg(F.pow(score - label, 2)).alias("brier"),
        )
        .collect()
    )
    results = []
    for row in rows:
        metrics = extended_confusion_metrics(int(row.tp), int(row.fp), int(row.tn), int(row.fn))
        sufficient_rows = metrics["rows"] >= min_rows
        sufficient_positives = metrics["actual_positives"] >= min_positives
        results.append({
            "dimension": dimension,
            "group_value": row.group_value,
            "rows": metrics["rows"],
            "actual_delays": metrics["actual_positives"],
            "positive_rate": metrics["positive_share"],
            "predicted_alerts": metrics["predicted_positives"],
            "alert_rate": metrics["alert_rate"],
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "tn": metrics["tn"],
            "fn": metrics["fn"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "specificity": metrics["specificity"],
            "false_positive_rate": metrics["false_positive_rate"],
            "brier": float(row.brier) if sufficient_rows else None,
            "sufficient_rows": sufficient_rows,
            "sufficient_positives": sufficient_positives,
        })
    results.sort(key=lambda item: (-item["rows"], item["group_value"]))
    return results


def compute_error_analysis(
    scored_test: DataFrame,
    min_rows: int = MIN_GROUP_ROWS,
    min_positives: int = MIN_GROUP_POSITIVES,
) -> list[dict]:
    """Compute error analysis across all required dimensions on fixed test predictions."""
    enriched = enrich_error_dimensions(scored_test)
    dimensions = (
        ("month", "flight_month"),
        ("day_of_week", "day_of_week"),
        ("carrier", "Reporting_Airline"),
        ("origin", "Origin"),
        ("destination", "Dest"),
        ("scheduled_departure_hour", "scheduled_departure_hour"),
        ("distance_band", "distance_band"),
        ("carrier_other", "carrier_other_group"),
        ("origin_other", "origin_other_group"),
        ("destination_other", "destination_other_group"),
        ("route_other", "route_other_group"),
    )
    rows = []
    for dimension, column_name in dimensions:
        rows.extend(_aggregate_dimension(enriched, dimension, column_name, min_rows=min_rows, min_positives=min_positives))
    return rows


def compute_monthly_test_metrics(scored_test: DataFrame, auc_bins: int = 1000) -> list[dict]:
    """Compute full metrics including ROC-AUC and PR-AUC for each test month."""
    enriched = scored_test.withColumn("flight_month", F.date_format("FlightDate", "yyyy-MM"))
    agg_rows = _aggregate_dimension(enriched, "month", "flight_month")
    by_month = {row["group_value"]: row for row in agg_rows}
    evaluator = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="label", numBins=auc_bins)
    monthly = []
    for month in sorted(by_month):
        month_df = enriched.where(F.col("flight_month") == month).select("score", "label")
        roc_auc = float(evaluator.evaluate(month_df, {evaluator.metricName: "areaUnderROC"}))
        pr_auc = float(evaluator.evaluate(month_df, {evaluator.metricName: "areaUnderPR"}))
        row = by_month[month]
        monthly.append({
            "flight_month": month,
            "rows": row["rows"],
            "actual_delays": row["actual_delays"],
            "positive_rate": row["positive_rate"],
            "predicted_alerts": row["predicted_alerts"],
            "alert_rate": row["alert_rate"],
            "tp": row["tp"],
            "fp": row["fp"],
            "tn": row["tn"],
            "fn": row["fn"],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "accuracy": row["accuracy"],
            "balanced_accuracy": row["balanced_accuracy"],
            "specificity": row["specificity"],
            "false_positive_rate": row["false_positive_rate"],
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier": row["brier"],
        })
    return monthly
