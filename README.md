# Churn Prediction

ML pipeline para predicción de churn de clientes usando DVC + MLflow.

## Stack
- **DVC** — versionado de datos y pipeline reproducible
- **MLflow** — tracking de experimentos y registro de modelos
- **scikit-learn** — GradientBoostingClassifier
- **ruff + mypy** — calidad de código
- **pytest** — tests

## Inicio rápido

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# Añadir telco_churn.csv en data/raw/ y luego:
dvc repro
mlflow ui
```

## Pipeline

```
data/raw/telco_churn.csv
        │
    [prepare]  → train.parquet / test.parquet
        │
   [featurize] → train_features.parquet / test_features.parquet
        │
     [train]   → models/model.pkl + reports/metrics.json
        │
   [evaluate]  → reports/figures/*.png
```

## Experimentos

Cambiar hiperparámetros en `params.yaml` y ejecutar `dvc repro`. Comparar runs con `mlflow ui`.
