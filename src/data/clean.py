import pandas as pd
import numpy as np
from src.config import MISSING_THRESHOLD, TARGET, ID_COL

def drop_duplicates(df):
    return df.drop_duplicates(subset=ID_COL)

def find_columns_to_drop(train: pd.DataFrame) -> list:
    """Learn on train only."""
    miss = train.isnull().mean()
    high_missing = miss[miss > MISSING_THRESHOLD].index.tolist()
    one_value = [c for c in train.columns if train[c].nunique(dropna=False) <= 1]
    return list(set(high_missing + one_value) - {TARGET, ID_COL})

def drop_correlated_v(train: pd.DataFrame, threshold=0.95) -> list:
    v_cols = [c for c in train.columns if c.startswith("V")]
    corr = train[v_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [c for c in upper.columns if (upper[c] > threshold).any()]

def standardize_categories(df):
    for col in ["P_emaildomain", "R_emaildomain"]:
        df[col] = df[col].str.lower()
        df[col] = df[col].replace({"gmail": "gmail.com"})
    if "id_30" in df:  # OS, e.g. "Windows 10" -> "Windows"
        df["os_family"] = df["id_30"].str.split().str[0]
    if "id_31" in df:  # browser
        df["browser_family"] = df["id_31"].str.extract(r"^([A-Za-z ]+)")[0].str.strip()
    return df

def fix_types(df, cat_cols):
    for c in [c for c in cat_cols if c in df.columns]:
        df[c] = df[c].astype("category")
    return df

def clean(df, drop_cols=None):
    df = drop_duplicates(df)
    df = standardize_categories(df)
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df