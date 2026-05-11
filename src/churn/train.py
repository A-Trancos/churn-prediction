import json
import logging
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

logger = logging.getLogger(__name__)


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def train() -> None:
    params = load_params()
    model_params = params["model"]

    X_train = pd.read_parquet("data/processed/train_features.parquet")
    y_train = X_train.pop("Churn")
    logger.info("Training on %d samples, %d features", len(X_train), X_train.shape[1])

    mlflow.set_experiment("churn-prediction")

    with mlflow.start_run():
        mlflow.log_params(model_params)
        mlflow.set_tag("stage", "train")

        model = GradientBoostingClassifier(**model_params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_train)
        y_proba = model.predict_proba(X_train)[:, 1]

        metrics = {
            "train_f1": f1_score(y_train, y_pred),
            "train_roc_auc": roc_auc_score(y_train, y_proba),
        }
        mlflow.log_metrics(metrics)
        logger.info(
            "train_f1=%.4f  train_roc_auc=%.4f",
            metrics["train_f1"],
            metrics["train_roc_auc"],
        )

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name="churn-gbm",
        )

    Path("models").mkdir(exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)

    Path("reports").mkdir(exist_ok=True)
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Model and metrics saved")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    train()
