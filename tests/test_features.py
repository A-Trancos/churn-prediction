import pandas as pd

from churn.features import featurize


def test_featurize_encodes_categoricals():
    df = pd.DataFrame(
        {
            "Churn": [1, 0, 1],
            "Contract": ["Month-to-month", "One year", "Two year"],
            "tenure": [1, 24, 60],
        }
    )
    result = featurize(df, target_col="Churn")
    assert "Contract" not in result.columns
    assert result.shape[1] > df.shape[1] - 1  # original cols - Contract + dummies


def test_featurize_keeps_target():
    df = pd.DataFrame(
        {
            "Churn": [1, 0],
            "gender": ["Male", "Female"],
        }
    )
    result = featurize(df, target_col="Churn")
    assert "Churn" in result.columns
