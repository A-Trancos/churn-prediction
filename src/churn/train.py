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


def train() -> None:
    params = load_params()
    model_type = params["model"]["type"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    X_train = pd.read_parquet("data/processed/train_features.parquet")
    y_train = X_train.pop("Churn")
    logger.info("Training on %d samples, %d features", len(X_train), X_train.shape[1])

    mlflow.set_experiment("churn-prediction")

    # GBM — no class_weight param, use sample_weight in fit()
    gbm_params = {k: v for k, v in params["model"].items() if k != "type"}
    gbm = GradientBoostingClassifier(**gbm_params)
    sample_weight = compute_sample_weight("balanced", y_train)

    # LR — class_weight='balanced' hardcoded (not a tunable hyperparameter here)
    lr_params = params["logistic"]
    lr = LogisticRegression(**lr_params, class_weight="balanced")

    # RF — class_weight comes directly from params (supports it natively)
    rf_params = params["rf"]
    rf = RandomForestClassifier(**rf_params)

    models: dict[str, tuple[Any, dict, Any]] = {
        "gbm": (gbm, gbm_params, sample_weight),
        "logistic": (lr, lr_params, None),
        "rf": (rf, rf_params, None),
    }

    Path("models").mkdir(exist_ok=True)
    run_ids: dict[str, str] = {}

    for name, (model, log_params, sw) in models.items():
        run_ids[name] = _train_and_log(name, model, log_params, X_train, y_train, sw)
        with open(f"models/model_{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    # Save the primary model as model.pkl for backward compatibility
    primary_model = models[model_type][0]
    with open("models/model.pkl", "wb") as f:
        pickle.dump(primary_model, f)

    # Persist all run_ids + primary so evaluate.py can log test metrics for every model
    Path("reports").mkdir(exist_ok=True)
    run_ids["primary"] = model_type
    with open("reports/run_ids.json", "w") as f:
        json.dump(run_ids, f, indent=2)

    logger.info("Primary model: %s | run_id: %s", model_type, run_ids[model_type])


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    train()
