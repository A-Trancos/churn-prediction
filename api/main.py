import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import CustomerFeatures, PredictionResponse

logger = logging.getLogger(__name__)

_MODEL_NAME = "churn-gbm"
_MODEL_URI = f"models:/{_MODEL_NAME}/Production"

# Loaded once at startup
_model: Any = None
_feature_cols: list[str] = []
_model_meta: dict[str, Any] = {}


def _get_tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def _load_model_meta(client: mlflow.MlflowClient) -> dict[str, Any]:
    """Fetch version info and run metrics from MLflow."""
    try:
        all_versions = client.search_model_versions(f"name='{_MODEL_NAME}'")
        versions = [v for v in all_versions if v.current_stage == "Production"]
        if not versions:
            return {"model_name": _MODEL_NAME, "model_version": None}
        mv = versions[0]
        run = client.get_run(mv.run_id)
        return {
            "model_name": _MODEL_NAME,
            "model_version": mv.version,
            "run_id": mv.run_id,
            "metrics": dict(run.data.metrics),
        }
    except Exception as exc:
        logger.warning("Could not fetch model metadata: %s", exc)
        return {"model_name": _MODEL_NAME, "model_version": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _feature_cols, _model_meta  # noqa: PLW0603

    tracking_uri = _get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)

    try:
        _model = mlflow.sklearn.load_model(_MODEL_URI)
        _feature_cols = list(_model.feature_names_in_)
        client = mlflow.MlflowClient()
        _model_meta = _load_model_meta(client)
        logger.info(
            "Model loaded: %s v%s (%d features)",
            _MODEL_NAME,
            _model_meta.get("model_version"),
            len(_feature_cols),
        )
    except Exception as exc:
        logger.warning("Model not loaded at startup: %s", exc)
        _model = None

    yield


app = FastAPI(
    title="Churn Prediction API",
    description="Predicts churn probability using a GBM trained on Telco data.",
    version="0.1.0",
    lifespan=lifespan,
)


def _preprocess(features: CustomerFeatures) -> pd.DataFrame:
    """Replicates src/churn/features.py: get_dummies + reindex to training columns."""
    df = pd.DataFrame([features.model_dump()])
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    df_enc = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df_enc.reindex(columns=_feature_cols, fill_value=0)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures) -> PredictionResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = _preprocess(features)
    churn_prob: float = float(_model.predict_proba(X)[0, 1])
    churn_pred: bool = bool(_model.predict(X)[0])

    return PredictionResponse(
        churn_probability=round(churn_prob, 4),
        churn_prediction=churn_pred,
        model_version=str(_model_meta.get("model_version", "unknown")),
        model_name=_MODEL_NAME,
    )


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _model_meta
