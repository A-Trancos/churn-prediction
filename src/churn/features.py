from pathlib import Path

import pandas as pd
import yaml


def load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def featurize(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df


def run() -> None:
    params = load_params()
    target_col = params["data"]["target_col"]

    for split in ("train", "test"):
        df = pd.read_parquet(f"data/processed/{split}.parquet")
        df = featurize(df, target_col)
        out = Path(f"data/processed/{split}_features.parquet")
        df.to_parquet(out, index=False)
        print(f"{split}: {df.shape[1]} features")


if __name__ == "__main__":
    run()
