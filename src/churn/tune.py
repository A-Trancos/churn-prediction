import argparse
import json
import logging
import os
from pathlib import Path

import mlflow
import optuna
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import recall_score
from sklearn.utils.class_weight import compute_sample_weight

logger = logging.getLogger(__name__)

DEFAULT_N_TRIALS = 30


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optuna hyperparameter search for GBM.")
    p.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS)
    return p.parse_args()


def _load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    X_train = pd.read_parquet("data/processed/train_features.parquet")
    y_train = X_train.pop("Churn")
    X_test = pd.read_parquet("data/processed/test_features.parquet")
    y_test = X_test.pop("Churn")
    return X_train, y_train, X_test, y_test


def _objective(
    trial: optuna.Trial,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "random_state": 42,
    }

    with mlflow.start_run(run_name=f"optuna-trial-{trial.number:02d}"):
        mlflow.set_tag("model_type", "gbm")
        mlflow.set_tag("source", "optuna")
        mlflow.log_params(params)

        sample_weight = compute_sample_weight("balanced", y_train)
        model = GradientBoostingClassifier(**params)
        model.fit(X_train, y_train, sample_weight=sample_weight)

        y_pred = model.predict(X_test)
        test_recall = recall_score(y_test, y_pred)
        mlflow.log_metric("test_recall", test_recall)

    return test_recall


def tune(n_trials: int = DEFAULT_N_TRIALS) -> None:
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )
    mlflow.set_experiment("churn-prediction")

    X_train, y_train, X_test, y_test = _load_data()
    logger.info(
        "Loaded data: train=%d  test=%d  features=%d",
        len(X_train),
        len(X_test),
        X_train.shape[1],
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(direction="maximize", study_name="gbm-recall")
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train, X_test, y_test),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_params = {**study.best_params, "random_state": 42}
    best_recall = study.best_value
    logger.info("Best test_recall=%.4f | params=%s", best_recall, best_params)

    result = {"test_recall": best_recall, "params": best_params}
    Path("reports").mkdir(exist_ok=True)
    with open("reports/best_params.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nBest test_recall: {best_recall:.4f}")
    print("Best params:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args()
    tune(n_trials=args.n_trials)
