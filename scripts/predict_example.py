"""
Ejemplo de predicción contra el servidor mlflow models serve.

Arranca el servidor antes de ejecutar este script:

    mlflow models serve \
        -m "models:/churn-gbm/Production" \
        --port 5001 \
        --env-manager=local \
        --no-conda

Equivalente con alias (MLflow >= 2.9):

    mlflow models serve \
        -m "models:/churn-gbm@champion" \
        --port 5001 \
        --env-manager=local
"""

import json

import pandas as pd
import requests

SERVER = "http://127.0.0.1:5001/invocations"

# ── Construir payload con un cliente de ejemplo ────────────────────────────────
# Un cliente nuevo (tenure=2), con fibra óptica, contrato mensual, sin servicios
# adicionales → perfil de alto riesgo de churn según el EDA.
sample = {
    "SeniorCitizen": 0,
    "tenure": 2,
    "MonthlyCharges": 79.85,
    "TotalCharges": 159.70,
    "gender_Male": 1,
    "Partner_Yes": 0,
    "Dependents_Yes": 0,
    "PhoneService_Yes": 1,
    "MultipleLines_No phone service": 0,
    "MultipleLines_Yes": 0,
    "InternetService_Fiber optic": 1,
    "InternetService_No": 0,
    "OnlineSecurity_No internet service": 0,
    "OnlineSecurity_Yes": 0,
    "OnlineBackup_No internet service": 0,
    "OnlineBackup_Yes": 0,
    "DeviceProtection_No internet service": 0,
    "DeviceProtection_Yes": 0,
    "TechSupport_No internet service": 0,
    "TechSupport_Yes": 0,
    "StreamingTV_No internet service": 0,
    "StreamingTV_Yes": 0,
    "StreamingMovies_No internet service": 0,
    "StreamingMovies_Yes": 0,
    "Contract_One year": 0,
    "Contract_Two year": 0,
    "PaperlessBilling_Yes": 1,
    "PaymentMethod_Credit card (automatic)": 0,
    "PaymentMethod_Electronic check": 1,
    "PaymentMethod_Mailed check": 0,
}

df = pd.DataFrame([sample])

# MLflow acepta dos formatos JSON; usamos dataframe_split (más explícito)
payload = {
    "dataframe_split": {
        "columns": df.columns.tolist(),
        "data": df.values.tolist(),
    }
}

print("Enviando petición a", SERVER)
print("Features:", json.dumps(sample, indent=2))

response = requests.post(
    SERVER,
    headers={"Content-Type": "application/json"},
    data=json.dumps(payload),
    timeout=10,
)

response.raise_for_status()
result = response.json()

prediction = result["predictions"][0]
label = "CHURN" if prediction == 1 else "NO CHURN"
print(f"\nPredicción: {label} ({prediction})")
