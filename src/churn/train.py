import json
import logging
import pickle
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

logger = logging.getLogger(__name__)


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def _train_and_log(
    name: str,
    model: Any,
    log_params: dict,
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: Any = None,
) -> str:
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("model_type", name)
        mlflow.log_params(log_params)

        if sample_weight is not None:
            model.fit(X, y, sample_weight=sample_weight)
        else:
            model.fit(X, y)

        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        metrics = {
            "train_f1": f1_score(y, y_pred),
            "train_roc_auc": roc_auc_score(y, y_proba),
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=f"churn-{name}",
        )
        logger.info(
            "[%s] train_f1=%.4f  train_roc_auc=%.4f",
            name,
            metrics["train_f1"],
            metrics["train_roc_auc"],
        )
        return run.info.run_id


def _build_model(
    model_type: str, params: dict, y_train: pd.Series
) -> tuple[Any, dict, Any]:
    """Returns (model, log_params, sample_weight)."""
    if model_type == "gbm":
        p = {k: v for k, v in params["model"].items() if k != "type"}
        return (
            GradientBoostingClassifier(**p),
            p,
            compute_sample_weight("balanced", y_train),
        )
    if model_type == "logistic":
        p = params["logistic"]
        return LogisticRegression(**p, class_weight="balanced"), p, None
    if model_type == "rf":
        p = params["rf"]
        return RandomForestClassifier(**p), p, None
    raise ValueError(f"Unknown model type: {model_type!r}")


def train() -> None:
    params = load_params()
    model_type = params["model"]["type"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    X_train = pd.read_parquet("data/processed/train_features.parquet")
    y_train = X_train.pop("Churn")
    logger.info("Training on %d samples, %d features", len(X_train), X_train.shape[1])

    mlflow.set_experiment("churn-prediction")

    model, log_params, sample_weight = _build_model(model_type, params, y_train)
    run_id = _train_and_log(
        model_type, model, log_params, X_train, y_train, sample_weight
    )

    Path("models").mkdir(exist_ok=True)
    with open(f"models/model_{model_type}.pkl", "wb") as f:
        pickle.dump(model, f)
    # model.pkl kept for backward compatibility with evaluate.py fallback
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)

    Path("reports").mkdir(exist_ok=True)
    with open("reports/run_ids.json", "w") as f:
        json.dump({model_type: run_id, "primary": model_type}, f, indent=2)

    logger.info("Model: %s | run_id: %s", model_type, run_id)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    train()
