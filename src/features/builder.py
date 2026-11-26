import numpy as np
import pandas as pd
from src.data.load import load_parquet
from src.data.clean import clean, find_columns_to_drop, drop_correlated_v

def time_features(df):
    df["day"] = df["TransactionDT"] // 86400
    df["hour"] = (df["TransactionDT"] // 3600) % 24
    df["weekday"] = df["day"] % 7
    return df

def amount_features(df):
    df["amt_log"] = np.log1p(df["TransactionAmt"])
    df["amt_cents"] = ((df["TransactionAmt"] % 1) * 1000).round()   # decimal part is predictive
    return df

def uid_features(df):
    df["uid"] = (df["card1"].astype(str) + "_" + df["addr1"].astype(str)
                 + "_" + np.floor(df["day"] - df["D1"]).astype(str))
    return df

def frequency_encode(train, test, cols):
    """Fit on train + test combined (no labels used, so no leakage)."""
    both = pd.concat([train[cols], test[cols]])
    for c in cols:
        freq = both[c].value_counts(normalize=True)
        train[f"{c}_freq"] = train[c].map(freq).astype("float32")
        test[f"{c}_freq"] = test[c].map(freq).astype("float32")
    return train, test

def aggregate_features(train, test):
    """Per-uid / per-card stats of TransactionAmt."""
    both = pd.concat([train, test], sort=False)
    for key in ["card1", "uid", "P_emaildomain"]:
        g = both.groupby(key)["TransactionAmt"].agg(["mean", "std"])
        for df in (train, test):
            df[f"amt_mean_{key}"] = df[key].map(g["mean"])
            df[f"amt_std_{key}"] = df[key].map(g["std"])
            df[f"amt_dev_{key}"] = df["TransactionAmt"] - df[f"amt_mean_{key}"]
    return train, test

def missing_flags(df, cols):
    for c in cols:
        df[f"{c}_isna"] = df[c].isnull().astype("int8")
    return df


def build_data():
    train = load_parquet("train_raw")
    test = load_parquet("test_raw")

    drop_cols = find_columns_to_drop(train) + drop_correlated_v(train)
    train, test = clean(train, drop_cols), clean(test, drop_cols)

    train, test = time_features(train), time_features(test)
    train, test = amount_features(train), amount_features(test)
    train, test = uid_features(train), uid_features(test)
    train, test = frequency_encode(train, test, ["card1", "addr1", "uid", "P_emaildomain"])
    train, test = aggregate_features(train, test)

    return train, test, drop_cols