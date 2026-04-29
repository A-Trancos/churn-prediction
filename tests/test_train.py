import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier


def test_model_trains_and_predicts():
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [0.1, 0.2, 0.3, 0.4]})
    y = pd.Series([0, 1, 0, 1])

    model = GradientBoostingClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(y)
    assert set(preds).issubset({0, 1})
