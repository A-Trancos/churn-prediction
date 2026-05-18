import logging
import pickle
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier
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


def train() -> None:
    params = load_params()
    model_type = params["model"]["type"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    X_train = pd.read_parquet("data/processed/train_features.parquet")
    y_train = X_train.pop("Churn")
    logger.info("Training on %d samples, %d features", len(X_train), X_train.shape[1])

    mlflow.set_experiment("churn-prediction")

    # GBM with balanced sample weights (GradientBoosting has no class_weight param)
    gbm_params = {k: v for k, v in params["model"].items() if k != "type"}
    gbm = GradientBoostingClassifier(**gbm_params)
    sample_weight = compute_sample_weight("balanced", y_train)
    gbm_run_id = _train_and_log("gbm", gbm, gbm_params, X_train, y_train, sample_weight)

    # Logistic Regression as baseline with class_weight='balanced'
    lr_params = params["logistic"]
    lr = LogisticRegression(**lr_params, class_weight="balanced")
    lr_run_id = _train_and_log("logistic", lr, lr_params, X_train, y_train)

    run_ids = {"gbm": gbm_run_id, "logistic": lr_run_id}
    primary = gbm if model_type == "gbm" else lr

    Path("models").mkdir(exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(primary, f)

    # Pass primary run_id to evaluate stage so it can resume and log test metrics
    Path("reports").mkdir(exist_ok=True)
    with open("reports/run_id.txt", "w") as f:
        f.write(run_ids[model_type])

    logger.info("Primary model: %s | run_id: %s", model_type, run_ids[model_type])


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    train()
