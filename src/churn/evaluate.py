import json
import logging
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def _test_metrics(model: ClassifierMixin, X: pd.DataFrame, y: pd.Series) -> dict:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]  # type: ignore[index]
    return {
        "test_f1": f1_score(y, y_pred),
        "test_recall": recall_score(y, y_pred),
        "test_roc_auc": roc_auc_score(y, y_proba),
        "test_pr_auc": average_precision_score(y, y_proba),
    }


def evaluate() -> None:
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )

    X_test = pd.read_parquet("data/processed/test_features.parquet")
    y_test = X_test.pop("Churn")
    logger.info("Evaluating on %d samples", len(X_test))

    run_ids = json.loads(Path("reports/run_ids.json").read_text())
    primary = run_ids["primary"]

    # Log test metrics for every trained model
    for name, run_id in run_ids.items():
        if name == "primary":
            continue
        with open(f"models/model_{name}.pkl", "rb") as f:
            model = pickle.load(f)
        metrics = _test_metrics(model, X_test, y_test)
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
        logger.info(
            "[%s] test_f1=%.4f  test_recall=%.4f  test_roc_auc=%.4f  test_pr_auc=%.4f",
            name,
            metrics["test_f1"],
            metrics["test_recall"],
            metrics["test_roc_auc"],
            metrics["test_pr_auc"],
        )

    # Reports and plots for the primary model
    with open(f"models/model_{primary}.pkl", "rb") as f:
        primary_model = pickle.load(f)

    primary_metrics = _test_metrics(primary_model, X_test, y_test)

    Path("reports").mkdir(exist_ok=True)
    with open("reports/metrics.json", "w") as f:
        json.dump(primary_metrics, f, indent=2)

    y_pred = primary_model.predict(X_test)
    y_proba = primary_model.predict_proba(X_test)[:, 1]

    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(confusion_matrix=cm).plot()
    plt.savefig("reports/figures/confusion_matrix.png", bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.savefig("reports/figures/roc_curve.png", bbox_inches="tight")
    plt.close()

    logger.info("Evaluation artefacts saved (primary: %s)", primary)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    evaluate()
