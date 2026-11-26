import pandas as pd
from src.config import RAW, PROCESSED, ID_COL

def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes("int64").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df

def load_split(split: str = "train") -> pd.DataFrame:
    """split = 'train' or 'test'"""
    trans = pd.read_csv(RAW / f"{split}_transaction.csv")
    ident = pd.read_csv(RAW / f"{split}_identity.csv")
    df = trans.merge(ident, on=ID_COL, how="left")
    # test identity columns use id-01 style names in some versions
    df.columns = [c.replace("id-", "id_") for c in df.columns]
    return reduce_memory(df)

def save_parquet(df, name):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / f"{name}.parquet", index=False)

def load_parquet(name):
    return pd.read_parquet(PROCESSED / f"{name}.parquet")

if __name__ == "__main__":
    for s in ["train", "test"]:
        save_parquet(load_split(s), f"{s}_raw")