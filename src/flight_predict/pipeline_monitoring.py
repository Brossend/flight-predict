"""Data quality and prediction score monitoring with engineering heuristic alerts."""

import csv
from pathlib import Path

from pyspark.sql import DataFrame, functions as F

from flight_predict.evaluation_metrics import full_binary_evaluation
from flight_predict.features import finite
from flight_predict.model_registry import read_json
from flight_predict.pipeline_config import ResolvedPipelineConfig

QUANTILE_PROBS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
DEFAULT_THRESHOLDS = {
    "max_imputed_share_warn": 0.005,
    "max_carrier_other_share_warn": 0.05,
    "max_airport_other_share_warn": 0.60,
    "max_route_other_share_warn": 0.98,
    "max_mean_score_shift_warn": 0.05,
    "max_alert_rate_shift_warn": 0.20,
    "max_ece_warn": 0.03,
    "min_roc_auc_warn": 0.60,
}


def _heuristic_alert(code: str, message: str, value: float, limit: float) -> dict:
    return {
        "code": code,
        "kind": "engineering_heuristic",
        "auto_retrain": False,
        "auto_adjust_threshold": False,
        "value": value,
        "threshold": limit,
        "message": message,
        "note": "Engineering heuristic threshold; not statistical proof of concept drift.",
    }


def monitor_gold_data(
    frame: DataFrame,
    *,
    expected_dim: int = 110,
    thresholds: dict | None = None,
    eligible_share: float | None = None,
) -> dict:
    """Monitor Gold features, missing/OTHER shares, NaN/Inf invariants, and imputation exposure."""
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    vector = F.unwrap_udt("features")
    sparse = vector["type"] == 0
    stored = vector["values"]
    invalid_expr = (
        vector.isNull()
        | ~vector["type"].isin(0, 1)
        | stored.isNull()
        | F.exists(stored, lambda x: ~finite(x))
        | F.when(
            sparse,
            (vector["size"] != F.lit(expected_dim))
            | vector["indices"].isNull()
            | (F.size(vector["indices"]) != F.size(stored)),
        ).otherwise(F.size(stored) != F.lit(expected_dim))
    )

    aggs = [
        F.count("*").alias("rows"),
        F.count_if(invalid_expr).alias("invalid_feature_rows"),
        F.count_if(F.col("scheduled_duration_imputed") == 1).alias("imputed_rows"),
        F.count_if(F.col("carrier_bucket") == "OTHER").alias("carrier_other"),
        F.count_if(F.col("carrier_bucket") == "MISSING").alias("carrier_missing"),
        F.count_if(F.col("origin_bucket") == "OTHER").alias("origin_other"),
        F.count_if(F.col("origin_bucket") == "MISSING").alias("origin_missing"),
        F.count_if(F.col("destination_bucket") == "OTHER").alias("destination_other"),
        F.count_if(F.col("destination_bucket") == "MISSING").alias("destination_missing"),
        F.count_if(F.col("route_bucket") == "OTHER").alias("route_other"),
        F.count_if(F.col("route_bucket") == "MISSING").alias("route_missing"),
    ]
    has_label = "label" in frame.columns
    if has_label:
        aggs.append(F.count_if(F.col("label") == 1).alias("positive_rows"))
    row = frame.agg(*aggs).first()
    rows = int(row.rows)
    if rows == 0:
        raise ValueError("Cannot monitor empty Gold DataFrame")

    imputed_share = int(row.imputed_rows) / rows
    carrier_other_share = int(row.carrier_other) / rows
    origin_other_share = int(row.origin_other) / rows
    dest_other_share = int(row.destination_other) / rows
    route_other_share = int(row.route_other) / rows

    alerts = [
        {
            "code": "IMPUTED_DURATION_UNDERREPRESENTED",
            "kind": "model_limitation_caution",
            "auto_retrain": False,
            "auto_adjust_threshold": False,
            "value": int(row.imputed_rows),
            "threshold": None,
            "message": (
                "В обучающей выборке признак scheduled_duration_imputed=1 встречался только 1 раз "
                "(коэффициент LR +4.3976); прогнозы при импутированной длительности требуют явного предупреждения."
            ),
            "note": "Logistic Regression v1 coefficients remain immutable.",
        }
    ]
    if int(row.invalid_feature_rows) > 0:
        alerts.append(_heuristic_alert(
            "INVALID_FEATURES_DETECTED",
            "Обнаружены NaN, Infinity или некорректная размерность в features.",
            float(row.invalid_feature_rows),
            0.0,
        ))
    if imputed_share > limits["max_imputed_share_warn"]:
        alerts.append(_heuristic_alert(
            "HIGH_IMPUTED_DURATION_SHARE",
            f"Доля импутированной длительности ({imputed_share:.4%}) превышает эвристический порог.",
            imputed_share,
            limits["max_imputed_share_warn"],
        ))
    if carrier_other_share > limits["max_carrier_other_share_warn"]:
        alerts.append(_heuristic_alert(
            "HIGH_CARRIER_OTHER_SHARE",
            f"Доля неизвестных перевозчиков ({carrier_other_share:.4%}) превышает эвристический порог.",
            carrier_other_share,
            limits["max_carrier_other_share_warn"],
        ))

    return {
        "rows": rows,
        "eligible_share": eligible_share,
        "positive_share": (int(row.positive_rows) / rows) if has_label else None,
        "feature_dimension": expected_dim,
        "invalid_feature_rows": int(row.invalid_feature_rows),
        "imputed_duration_count": int(row.imputed_rows),
        "imputed_duration_share": imputed_share,
        "missing_shares": {
            "carrier": int(row.carrier_missing) / rows,
            "origin": int(row.origin_missing) / rows,
            "destination": int(row.destination_missing) / rows,
            "route": int(row.route_missing) / rows,
        },
        "other_shares": {
            "carrier": carrier_other_share,
            "origin": origin_other_share,
            "destination": dest_other_share,
            "route": route_other_share,
        },
        "alerts": alerts,
    }


def monitor_predictions(
    scored: DataFrame,
    *,
    threshold: float = 0.225,
    baseline_metrics: dict | None = None,
    thresholds: dict | None = None,
) -> dict:
    """Monitor prediction score distribution and optional supervised metrics without requiring labels."""
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    cols = set(scored.columns)
    aggs = [
        F.count("*").alias("rows"),
        F.avg("score").alias("mean_score"),
        F.avg("prediction").alias("alert_rate"),
    ]
    for bucket in ("carrier", "origin", "destination", "route"):
        col_name = f"{bucket}_bucket"
        if col_name in cols:
            aggs.append(F.avg(F.when(F.col(col_name) == "OTHER", 1.0).otherwise(0.0)).alias(f"{bucket}_other_share"))
    if "scheduled_duration_imputed" in cols:
        aggs.append(F.avg("scheduled_duration_imputed").alias("imputed_duration_share"))

    row = scored.agg(*aggs).first()
    rows = int(row.rows)
    if rows == 0:
        raise ValueError("Cannot monitor empty predictions DataFrame")

    quantiles = scored.approxQuantile("score", list(QUANTILE_PROBS), 1e-4)
    score_quantiles = {f"p{int(p * 100):02d}": float(val) for p, val in zip(QUANTILE_PROBS, quantiles, strict=True)}
    unknown_shares = {
        bucket: float(row[f"{bucket}_other_share"])
        for bucket in ("carrier", "origin", "destination", "route")
        if f"{bucket}_other_share" in row.asDict()
    }
    imputed_share = float(row.imputed_duration_share) if "imputed_duration_share" in row.asDict() else None

    supervised = None
    if "label" in cols:
        label_check = scored.agg(
            F.count_if(F.col("label").isNull()).alias("nulls"),
            F.count_if(F.col("label") == 1).alias("pos"),
            F.count_if(F.col("label") == 0).alias("neg"),
        ).first()
        if int(label_check.nulls) == 0 and int(label_check.pos) > 0 and int(label_check.neg) > 0:
            supervised, _ = full_binary_evaluation(scored, threshold=threshold)

    alerts = []
    mean_score = float(row.mean_score)
    alert_rate = float(row.alert_rate)
    if baseline_metrics:
        if "mean_score" in baseline_metrics:
            shift = abs(mean_score - float(baseline_metrics["mean_score"]))
            if shift > limits["max_mean_score_shift_warn"]:
                alerts.append(_heuristic_alert(
                    "MEAN_SCORE_SHIFT",
                    f"Сдвиг среднего score ({shift:.4f}) относительно базового окна превышает порог.",
                    shift,
                    limits["max_mean_score_shift_warn"],
                ))
        if "alert_rate" in baseline_metrics:
            alert_shift = abs(alert_rate - float(baseline_metrics["alert_rate"]))
            if alert_shift > limits["max_alert_rate_shift_warn"]:
                alerts.append(_heuristic_alert(
                    "ALERT_RATE_SHIFT",
                    f"Сдвиг доли предупреждений ({alert_shift:.4f}) относительно базового окна превышает порог.",
                    alert_shift,
                    limits["max_alert_rate_shift_warn"],
                ))
    if imputed_share is not None and imputed_share > limits["max_imputed_share_warn"]:
        alerts.append(_heuristic_alert(
            "HIGH_IMPUTED_DURATION_SHARE",
            f"Доля запросов с импутированной длительностью ({imputed_share:.4%}) превышает порог.",
            imputed_share,
            limits["max_imputed_share_warn"],
        ))
    if supervised is not None:
        if supervised["ece"] > limits["max_ece_warn"]:
            alerts.append(_heuristic_alert(
                "HIGH_ECE",
                f"ECE ({supervised['ece']:.4f}) превышает эвристический порог.",
                supervised["ece"],
                limits["max_ece_warn"],
            ))
        if supervised["roc_auc"] < limits["min_roc_auc_warn"]:
            alerts.append(_heuristic_alert(
                "LOW_ROC_AUC",
                f"ROC-AUC ({supervised['roc_auc']:.4f}) ниже эвристического порога.",
                supervised["roc_auc"],
                limits["min_roc_auc_warn"],
            ))

    return {
        "rows": rows,
        "labels_available": supervised is not None,
        "mean_score": mean_score,
        "score_quantiles": score_quantiles,
        "alert_rate": alert_rate,
        "unknown_category_shares": unknown_shares,
        "imputed_duration_share": imputed_share,
        "supervised_metrics": supervised,
        "alerts": alerts,
        "threshold": threshold,
        "note": "Alerts are engineering heuristics only; automatic retraining and threshold tuning are disabled.",
    }


def build_historical_monitoring_report(cfg: ResolvedPipelineConfig) -> dict:
    """Compile data quality and prediction monitoring report from verified historical baselines."""
    gold_quality = read_json(cfg.path("gold_report") / "quality_report.json")
    silver_stats = gold_quality["silver"]
    eligible_share = silver_stats["eligible"] / silver_stats["rows"]

    cat_rows = list(csv.DictReader((cfg.path("gold_report") / "category_statistics.csv").open(encoding="utf-8")))
    train_cat_shares = {
        f"{r['group']}_{r['category']}": float(r["share"])
        for r in cat_rows
        if r["split"] == "train" and r["category"] in ("OTHER", "MISSING")
    }
    lr_coefs = list(csv.DictReader((cfg.path("training_report") / "logistic_coefficients.csv").open(encoding="utf-8")))
    imputed_coef = next(float(r["coefficient"]) for r in lr_coefs if r["component"] == "scheduled_duration_imputed")

    val_metrics = read_json(cfg.path("evaluation_report") / "validation_metrics.json")
    test_metrics = read_json(cfg.path("evaluation_report") / "test_metrics.json")
    limits = cfg.resolved["monitoring"]

    data_splits = {}
    for split_entry in gold_quality["splits"]:
        rows = int(split_entry["rows"])
        data_splits[split_entry["split"]] = {
            "rows": rows,
            "positive_share": float(split_entry["positive_share"]),
            "imputed_duration_count": int(split_entry["imputed"]),
            "imputed_duration_share": int(split_entry["imputed"]) / rows,
            "feature_dimension": int(split_entry["dimension"]),
            "null_labels": int(split_entry["null_labels"]),
            "invalid_labels": int(split_entry["invalid_labels"]),
            "invalid_features": int(split_entry["invalid_features"]),
            "sparse_share": float(split_entry["sparse_share"]),
        }

    alerts = [
        {
            "code": "IMPUTED_DURATION_UNDERREPRESENTED",
            "kind": "model_limitation_caution",
            "auto_retrain": False,
            "auto_adjust_threshold": False,
            "train_imputed_count": data_splits["train"]["imputed_duration_count"],
            "lr_coefficient": imputed_coef,
            "message": (
                f"В обучающей выборке установлен флаг scheduled_duration_imputed=1 только у "
                f"{data_splits['train']['imputed_duration_count']} записи при коэффициенте LR +{imputed_coef:.4f}. "
                "При инференсе пропуск длительности должен сопровождаться предупреждением."
            ),
        }
    ]
    score_shift = abs(test_metrics["mean_score"] - val_metrics["mean_score"])
    alert_shift = abs(test_metrics["alert_rate"] - val_metrics["alert_rate"])
    if score_shift > limits["max_mean_score_shift_warn"]:
        alerts.append(_heuristic_alert(
            "MEAN_SCORE_SHIFT", "Сдвиг mean_score между validation и test.", score_shift, limits["max_mean_score_shift_warn"]
        ))
    if alert_shift > limits["max_alert_rate_shift_warn"]:
        alerts.append(_heuristic_alert(
            "ALERT_RATE_SHIFT", "Сдвиг alert_rate между validation и test.", alert_shift, limits["max_alert_rate_shift_warn"]
        ))

    return {
        "baseline_sources": [
            "exploratory-analysis",
            "data-processing",
            "feature-engineering",
            "model-training",
            "model-evaluation",
        ],
        "silver_rows": int(silver_stats["rows"]),
        "silver_eligible_rows": int(silver_stats["eligible"]),
        "silver_eligible_share": eligible_share,
        "train_category_other_missing_shares": train_cat_shares,
        "data_splits": data_splits,
        "prediction_baselines": {
            "validation": {
                "rows": val_metrics["rows"],
                "mean_score": val_metrics["mean_score"],
                "alert_rate": val_metrics["alert_rate"],
                "roc_auc": val_metrics["roc_auc"],
                "pr_auc": val_metrics["pr_auc"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1": val_metrics["f1"],
                "brier": val_metrics["brier"],
                "ece": val_metrics["ece"],
            },
            "test": {
                "rows": test_metrics["rows"],
                "mean_score": test_metrics["mean_score"],
                "alert_rate": test_metrics["alert_rate"],
                "roc_auc": test_metrics["roc_auc"],
                "pr_auc": test_metrics["pr_auc"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "brier": test_metrics["brier"],
                "ece": test_metrics["ece"],
            },
        },
        "heuristic_thresholds": limits,
        "alerts": alerts,
    }
