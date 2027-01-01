"""Local MLflow recording for training reports."""

import json
import subprocess
from pathlib import Path


def log_report(output: Path, report: dict) -> None:
    """Record a completed training report inside the active MLflow run."""
    import mlflow

    for key in ("task", "device", "limit", "model_revision"):
        if report.get(key) is not None:
            mlflow.log_param(key, report[key])
    if report.get("dataset_metadata"):
        mlflow.log_text(json.dumps(report["dataset_metadata"], indent=2), "dataset_metadata.json")
    if report.get("config"):
        mlflow.log_params({f"config_{key}": value for key, value in report["config"].items()})
    mlflow.log_metric("duration_seconds", report["duration_seconds"])
    for epoch in report["history"]:
        mlflow.log_metric(
            "validation_macro_f1", epoch["validation"]["macro_f1"], step=epoch["epoch"]
        )
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    mlflow.log_param("git_commit", commit)
    mlflow.log_metric(
        "model_bytes", sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    )
    mlflow.log_artifact(str(output / "training_report.json"))
    mlflow.log_text(json.dumps(report["counts"]), "split_counts.json")
