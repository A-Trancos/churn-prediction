from pathlib import Path

import pandas as pd
import yaml


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def prepare() -> None:
    params = load_params()
    test_size = params["data"]["test_size"]
    target_col = params["data"]["target_col"]

    df = pd.read_csv("data/raw/telco_churn.csv")

    # Basic cleaning: drop customerID, encode target
    df = df.drop(columns=["customerID"], errors="ignore")
    df[target_col] = df[target_col].map({"Yes": 1, "No": 0})

    # TotalCharges can have spaces instead of NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()

    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    train_df.to_parquet("data/processed/train.parquet", index=False)
    test_df.to_parquet("data/processed/test.parquet", index=False)

    print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")


if __name__ == "__main__":
    prepare()
