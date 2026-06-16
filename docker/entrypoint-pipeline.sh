#!/bin/bash
set -e

echo "==> Running dvc repro..."
dvc repro

echo "==> Promoting latest churn-gbm to Production..."
python - <<'PYEOF'
import os
import mlflow

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
client = mlflow.MlflowClient()
versions = client.search_model_versions("name='churn-gbm'")
if not versions:
    print("ERROR: no churn-gbm versions found in registry")
    raise SystemExit(1)
latest = max(versions, key=lambda v: int(v.version))
client.transition_model_version_stage(
    name="churn-gbm",
    version=str(latest.version),
    stage="Production",
    archive_existing_versions=True,
)
print(f"churn-gbm v{latest.version} promoted to Production")
PYEOF

echo "==> Pipeline complete."
