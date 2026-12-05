"""Publish compact FP-006 results from completed local model releases."""

import csv

from flight_predict.ingestion import _write_json
from flight_predict.model_registry import read_json

ORDER = ("dummy", "lr", "gbt", "gbt_pilot")


def write_csv(path, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_reports(models, output, lineage_path):
    output.mkdir(parents=True, exist_ok=True)
    releases = {name: models / name for name in ORDER if (models / name / "experiment.json").is_file()}
    if not releases:
        return
    records = {name: read_json(path / "experiment.json") for name, path in releases.items()}
    evaluations = {name: read_json(path / "evaluation.json") for name, path in releases.items()}
    failures = [read_json(path) for path in sorted(models.glob("*-failure*.json"))]
    attempts = models / "training_manifest.json"
    main = [name for name in records if name != "gbt_pilot"]
    _write_json(output / "experiment_registry.json", {"experiments": list(records.values()), "failures": failures,
                                                       **(read_json(attempts) if attempts.exists() else {"attempts": []})})
    _write_json(output / "summary.json", {
        "required_models_saved": all(name in records for name in ("dummy", "lr", "gbt")),
        "comparison": main, "pilots": [name for name in records if name == "gbt_pilot"],
        "validation_rows": next(iter(records.values()))["metrics"]["rows"], "test_scored": False,
        "primary_metric": "pr_auc", "auc_method": "Spark trapezoidal AUC on positive-class scores",
    })
    _write_json(output / "training_parameters.json", {name: row["parameters"] for name, row in records.items()})
    _write_json(output / "resource_metrics.json", {name: row["resources"] for name, row in records.items()})
    _write_json(output / "model_manifest.json", {name: {key: row[key] for key in (
        "input", "files", "model_bytes", "reload", "spark_version")}
        for name, row in records.items()})
    _write_json(output / "inference_examples.json", [example for row in evaluations.values() for example in row["examples"]])
    _write_json(output / "threshold_histogram.json", {name: row["threshold_histogram"] for name, row in evaluations.items()})
    write_csv(output / "experiment_results.csv", [{"id": name, "algorithm": row["algorithm"],
              "role": "pilot" if name == "gbt_pilot" else "comparison", "train_rows": row["train"]["rows"],
              "train_positive": row["train"]["positive"], "model_bytes": row["model_bytes"], **row["timings"]}
              for name, row in records.items()])
    write_csv(output / "validation_metrics.csv", [{"id": name, "threshold": row["threshold"], **row["metrics"]}
              for name, row in records.items()])
    write_csv(output / "confusion_matrices.csv", [{"id": name, **{key: row["metrics"][key] for key in ("tp", "fp", "tn", "fn")}}
              for name, row in records.items()])
    if "lr" in evaluations:
        details = evaluations["lr"]["details"]
        with lineage_path.open(encoding="utf-8", newline="") as stream:
            write_csv(output / "logistic_coefficients.csv", [
                {**row, "coefficient": details["coefficients"][row["component"]]} for row in csv.DictReader(stream)])
        write_csv(output / "logistic_objective_history.csv", [{"step": step, "objective": objective}
                  for step, objective in enumerate(details["objective_history"])])
        _write_json(output / "logistic_convergence.json", {key: details[key] for key in (
            "iterations", "iteration_limit_reached", "intercept")})
    write_csv(output / "gbt_feature_importance.csv", [
        {"id": name, "component": component, "importance": value}
        for name, row in evaluations.items() for component, value in
        sorted(row["details"].get("feature_importance", {}).items(), key=lambda pair: (-pair[1], pair[0]))])
    lines = [f"PASS {name}: train={row['train']['rows']}, validation={row['metrics']['rows']}, "
             f"fit={row['timings']['fit_seconds']:.3f}s, elapsed={row['timings']['elapsed_seconds']:.3f}s, "
             f"ROC-AUC={row['metrics']['roc_auc']:.6f}, PR-AUC={row['metrics']['pr_auc']:.6f}"
             for name, row in records.items()]
    lines.extend(f"STOP {row['experiment']}: {row['error_type']}; "
                 f"{row['guard'] or row.get('reason') or 'see local Spark log'}"
                 for row in failures)
    (output / "execution-log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    from flight_predict.training_figures import render_figures
    render_figures(output / "figures", [records[name] for name in main], evaluations)
