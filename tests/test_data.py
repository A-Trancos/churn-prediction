import pandas as pd
import pytest


def test_target_encoding():
    df = pd.DataFrame({"Churn": ["Yes", "No", "Yes"], "tenure": [1, 2, 3]})
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    assert df["Churn"].tolist() == [1, 0, 1]


def test_total_charges_coercion():
    df = pd.DataFrame({"TotalCharges": ["100.5", " ", "200.0"]})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    assert df["TotalCharges"].isna().sum() == 1
