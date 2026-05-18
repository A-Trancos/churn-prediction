import logging
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def prepare() -> None:
    params = load_params()
    test_size = params["data"]["test_size"]
    target_col = params["data"]["target_col"]
    random_state = params["data"]["random_state"]

    df = pd.read_csv("data/raw/telco_churn.csv")
    logger.info("Loaded %d rows from raw CSV", len(df))

    df = df.drop(columns=["customerID"], errors="ignore")
    df[target_col] = df[target_col].map({"Yes": 1, "No": 0})

    # TotalCharges can have spaces instead of NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    n_before = len(df)
    df = df.dropna()
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        logger.warning("Dropped %d rows with null values", n_dropped)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        shuffle=True,
        random_state=random_state,
        stratify=df[target_col],
    )

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    train_df.to_parquet("data/processed/train.parquet", index=False)
    test_df.to_parquet("data/processed/test.parquet", index=False)

    logger.info("Train: %d rows | Test: %d rows", len(train_df), len(test_df))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    prepare()
