# Churn Prediction — Contexto del proyecto

## Para qué sirve este proyecto
Proyecto de aprendizaje de ML. El objetivo es predecir qué clientes van a darse de baja (churn) usando el dataset Telco Customer Churn de Kaggle. Sirve para aprender y practicar:
- **DVC** — versionar datos y crear pipelines reproducibles
- **MLflow** — registrar experimentos, parámetros y métricas
- **scikit-learn** — entrenar un GradientBoostingClassifier
- **ruff + mypy** — calidad y tipado del código
- **pytest** — tests unitarios
- **pre-commit** — calidad automática en cada commit
- **GitHub Actions** — CI en cada push

## Stack y estructura clave

```
src/churn/
├── data.py       ← carga telco_churn.csv, limpia, split train/test
├── features.py   ← one-hot encoding de columnas categóricas
├── train.py      ← entrena GBM, loguea todo en MLflow, guarda model.pkl
└── evaluate.py   ← genera confusion matrix y ROC curve como imágenes
```

El pipeline está definido en `dvc.yaml` con 4 etapas encadenadas:
`prepare → featurize → train → evaluate`

Los hiperparámetros están en `params.yaml` (separados del código para poder hacer experimentos cambiando solo ese fichero).

## Estado actual
- Estructura y código creados. Dataset (`telco_churn.csv`) pendiente de añadir en `data/raw/`.
- Git y DVC aún no inicializados (pendiente ejecutar la secuencia de setup).

## Secuencia de setup (ejecutar en orden)

**1. Entorno y dependencias**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```
Crea entorno aislado e instala el paquete `churn` en modo editable más herramientas de desarrollo.

**2. Git + DVC**
```bash
git init && dvc init
git add . && git commit -m "chore: project scaffold"
```
Git versiona el código; DVC versiona datos y modelos sin meter ficheros grandes en Git.

**3. Registrar el dataset en DVC**
> Primero copiar `telco_churn.csv` a `data/raw/`
```bash
dvc add data/raw/telco_churn.csv
git add data/raw/telco_churn.csv.dvc data/.gitignore
git commit -m "feat: add raw churn dataset via dvc"
```
DVC guarda un hash del CSV; Git solo versiona ese hash (fichero `.dvc`).

**4. Pre-commit hooks**
```bash
pip install pre-commit && pre-commit install
```
Ruff y mypy se ejecutan automáticamente en cada `git commit`.

**5. Ejecutar pipeline completo**
```bash
dvc repro
```
Ejecuta solo las etapas cuyas dependencias cambiaron. Resultado: modelo entrenado + métricas + gráficas.

**6. Ver experimentos**
```bash
mlflow ui
```
Abre `localhost:5000` con comparativa visual de todos los runs.

## Preferencias del usuario
- Explicar brevemente qué hace cada grupo de comandos antes de ejecutarlo.
- Respuestas concisas. Español.