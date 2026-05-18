import json
import logging
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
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


def evaluate() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    X_test = pd.read_parquet("data/processed/test_features.parquet")
    y_test = X_test.pop("Churn")
    logger.info("Evaluating on %d samples", len(X_test))

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "test_f1": f1_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_proba),
        "test_pr_auc": average_precision_score(y_test, y_proba),
    }
    logger.info(
        "test_f1=%.4f  test_recall=%.4f  test_roc_auc=%.4f  test_pr_auc=%.4f",
        metrics["test_f1"],
        metrics["test_recall"],
        metrics["test_roc_auc"],
        metrics["test_pr_auc"],
    )

    # Resume the primary model's MLflow run to log test metrics alongside train metrics
    run_id = Path("reports/run_id.txt").read_text().strip()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)

    Path("reports").mkdir(exist_ok=True)
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.savefig("reports/figures/confusion_matrix.png", bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.savefig("reports/figures/roc_curve.png", bbox_inches="tight")
    plt.close()

    logger.info("Evaluation artefacts saved")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    evaluate()
