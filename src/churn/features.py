import logging

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    return pd.get_dummies(df, columns=categorical_cols, drop_first=True)


def run() -> None:
    params = load_params()
    target_col = params["data"]["target_col"]

    # Fit encoding on train
    train_df = pd.read_parquet("data/processed/train.parquet")
    train_df = featurize(train_df)
    train_cols = train_df.columns.tolist()
    train_df.to_parquet("data/processed/train_features.parquet", index=False)
    logger.info("train: %d features", train_df.shape[1])

    # Apply to test and align to train columns
    test_df = featurize(pd.read_parquet("data/processed/test.parquet"))
    extra = set(test_df.columns) - set(train_cols)
    if extra:
        logger.warning(
            "Test has %d unseen dummy columns, dropped: %s", len(extra), extra
        )
    test_df = test_df.reindex(columns=train_cols, fill_value=0)

    test_df.to_parquet("data/processed/test_features.parquet", index=False)
    logger.info("test: %d features (aligned to train)", test_df.shape[1])

    # Verify target column survived
    if target_col not in train_cols:
        logger.warning("Target column '%s' not found in features", target_col)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    run()
