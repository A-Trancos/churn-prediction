# Churn Prediction

## Overview

End-to-end machine learning project that predicts which Telco customers are likely to churn using a Gradient Boosting classifier trained on the [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset. The pipeline is fully reproducible with DVC, all experiments are tracked in MLflow, and the trained model is served via a FastAPI REST API packaged in Docker.

## Architecture

```text
┌─────────────────────────────────────────────────────────────────┐
│                        docker-compose                           │
│                                                                 │
│  ┌──────────────┐     ┌──────────────┐     ┌───────────────┐   │
│  │   mlflow     │     │   pipeline   │     │     api       │   │
│  │              │     │              │     │               │   │
│  │  MLflow      │◄────│  dvc repro   │     │  FastAPI      │   │
│  │  Tracking    │     │  + model     │     │  /health      │   │
│  │  Server      │     │  promotion   │     │  /predict     │   │
│  │  :5000       │     │  to          │     │  /model-info  │   │
│  │              │     │  Production  │     │  :8000        │   │
│  └──────┬───────┘     └──────┬───────┘     └──────┬────────┘   │
│         │                    │                    │             │
│         └────────────────────┴────────────────────┘             │
│                         mlflow_data                             │
│                    (named Docker volume)                        │
└─────────────────────────────────────────────────────────────────┘

Data flow:
  data/raw/telco_churn.csv
          │
      [prepare]   →  train.parquet / test.parquet
          │
     [featurize]  →  train_features.parquet / test_features.parquet
          │
       [train]    →  MLflow run + registered model (churn-gbm)
          │
     [evaluate]   →  reports/metrics.json + figures/*.png
          │
   [promotion]    →  churn-gbm v{N} → Production stage
          │
        [api]     →  loads model from MLflow Registry → serves predictions
```

## Tech Stack

| Technology | Purpose |
| --- | --- |
| Python 3.10 | Core language |
| scikit-learn | GradientBoostingClassifier training and inference |
| Optuna | Hyperparameter tuning (maximises recall) |
| MLflow | Experiment tracking, model registry, artifact storage |
| DVC | Data versioning and reproducible pipeline |
| FastAPI | REST API serving predictions |
| Pydantic v2 | Request/response validation with typed schemas |
| Docker Compose | Multi-container orchestration (MLflow + pipeline + API) |
| GitHub Actions | CI: lint, type check, unit tests, integration tests |

## Model Performance

Final GBM model trained with Optuna-tuned hyperparameters (30 trials, objective: maximise recall to minimise missed churners):

| Metric | Value |
| --- | --- |
| test_recall | 0.829 |
| test_roc_auc | 0.833 |
| test_f1 | 0.609 |
| test_pr_auc | 0.624 |

Recall was chosen as the optimisation target because a false negative (predicting a customer stays when they actually churn) is more costly than a false positive in a retention campaign context.

## Project Structure

```text
churn-prediction/
├── api/
│   ├── main.py            # FastAPI app: lifespan model loading, /health, /predict, /model-info
│   └── schemas.py         # Pydantic v2 models: CustomerFeatures, PredictionResponse
├── data/
│   ├── raw/
│   │   └── telco_churn.csv
│   └── processed/         # Parquet files produced by the DVC pipeline (gitignored)
├── docker/
│   ├── Dockerfile.mlflow  # MLflow tracking server
│   ├── Dockerfile.pipeline# dvc repro + model promotion to Production
│   ├── Dockerfile.api     # FastAPI uvicorn server
│   └── entrypoint-pipeline.sh
├── models/                # Serialised .pkl files (gitignored)
├── notebooks/
│   └── 01_eda.ipynb       # Exploratory data analysis
├── reports/
│   ├── metrics.json       # Final model test metrics
│   ├── best_params.json   # Optuna best hyperparameters
│   └── figures/           # Confusion matrix and ROC curve plots
├── src/churn/
│   ├── data.py            # Load CSV, clean, train/test split
│   ├── features.py        # One-hot encoding of categorical columns
│   ├── train.py           # Train GBM, log to MLflow, save model
│   ├── tune.py            # Optuna hyperparameter search
│   └── evaluate.py        # Test metrics, confusion matrix, ROC curve
├── tests/
│   ├── integration/       # Pytest integration tests against live API
│   └── *.py               # Unit tests for data, features, train
├── docker-compose.yml
├── dvc.yaml               # Pipeline stages: prepare → featurize → train → evaluate
├── params.yaml            # Hyperparameters (decoupled from code for experiments)
├── pyproject.toml
└── .github/workflows/ci.yml
```

## Quick Start

**Prerequisites:** Docker and Docker Compose installed.

```bash
# 1. Clone the repository
git clone https://github.com/A-Trancos/churn-prediction.git
cd churn-prediction

# 2. Build Docker images
docker compose build

# 3. Start the full stack
#    MLflow starts first, then the pipeline runs dvc repro and promotes the model,
#    then the API comes up once the model is in the registry.
docker compose up
```

Once the stack is running, call the prediction endpoint:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "SeniorCitizen": 0, "tenure": 1, "MonthlyCharges": 80.0, "TotalCharges": 80.0,
    "gender": "Male", "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"
  }'
```

Expected response:

```json
{
  "churn_probability": 0.9341,
  "churn_prediction": true,
  "model_version": "1",
  "model_name": "churn-gbm"
}
```

MLflow UI is available at `http://localhost:5000`.

## API Endpoints

| Method | Endpoint | Description | Example response |
| --- | --- | --- | --- |
| `GET` | `/health` | Liveness check, reports whether the model is loaded | `{"status": "ok", "model_loaded": true}` |
| `POST` | `/predict` | Accepts raw Telco features, returns churn probability and binary prediction | `{"churn_probability": 0.93, "churn_prediction": true, "model_version": "1", "model_name": "churn-gbm"}` |
| `GET` | `/model-info` | Returns model version, run ID and test metrics from MLflow | `{"model_name": "churn-gbm", "model_version": "1", "run_id": "...", "metrics": {...}}` |

The `/predict` request body mirrors the raw Telco CSV columns (pre-encoding). Preprocessing (one-hot encoding, column alignment) is handled internally by the API.

## Development

```bash
# Create virtual environment and install all dependencies
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run unit tests
pytest tests/ --ignore=tests/integration --cov=churn --cov-report=term-missing

# Run integration tests (requires the Docker stack to be running)
docker compose up -d
pytest tests/integration/ -v

# Run the full DVC pipeline locally
dvc repro

# Explore experiments
mlflow ui
```

## CI/CD

GitHub Actions runs on every push and pull request to `main`:

**`test` job** — fast feedback on every commit:

1. Install dependencies (`pip install -e ".[dev]"`)
2. Lint with `ruff check src/ tests/`
3. Type check with `mypy src/`
4. Unit tests with `pytest --cov=churn`

**`integration` job** — runs after `test` passes:

1. Build all Docker images with `docker compose build`
2. Start the full stack with `docker compose up -d`
3. Wait for the API to be healthy (polls `/health` for up to 120 s)
4. Run `pytest tests/integration/ -v` against the live API
5. Tear down the stack (always runs, even on failure)
