import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
)


def evaluate() -> None:
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    X_test = pd.read_parquet("data/processed/test_features.parquet")
    y_test = X_test.pop("Churn")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    Path("reports/figures").mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.savefig("reports/figures/confusion_matrix.png", bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.savefig("reports/figures/roc_curve.png", bbox_inches="tight")
    plt.close()

    print("Evaluation artefacts saved.")


if __name__ == "__main__":
    evaluate()
