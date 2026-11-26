import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


def split_cols(X, max_onehot=20):
    cat = X.select_dtypes(["object", "category"]).columns.tolist()
    low = [c for c in cat if X[c].nunique() <= max_onehot]
    num = [c for c in X.columns if c not in cat]
    return num, low, cat


def linear_prep(num, low):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", RobustScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               min_frequency=0.005))]), low),
    ], remainder="drop")        # high-cardinality raw cats dropped; their *_freq versions remain


def tree_prep(num, cat):
    return ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=np.nan), cat),
    ])


def get_models(X, pos_weight):
    num, low, cat = split_cols(X)

    return {
        "logreg": (
            Pipeline([("prep", linear_prep(num, low)),
                      ("clf", LogisticRegression(class_weight="balanced",
                                                 solver="liblinear", max_iter=1000))]),
            {"clf__C": [0.01, 0.1, 1.0],
             "clf__penalty": ["l1", "l2"]},
        ),
        "random_forest": (
            Pipeline([("prep", tree_prep(num, cat)),
                      ("fill", SimpleImputer(strategy="constant", fill_value=-1)),
                      ("clf", RandomForestClassifier(class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=42))]),
            {"clf__n_estimators": [200],
             "clf__max_depth": [12, 20],
             "clf__min_samples_leaf": [5, 20]},
        ),
        "lightgbm": (
            Pipeline([("prep", tree_prep(num, cat)),
                      ("clf", LGBMClassifier(scale_pos_weight=pos_weight, subsample=0.8,
                                             subsample_freq=1, random_state=42,
                                             n_jobs=-1, verbose=-1))]),
            {"clf__n_estimators": [300, 600],
             "clf__learning_rate": [0.05, 0.1],
             "clf__num_leaves": [31, 127],
             "clf__colsample_bytree": [0.5, 0.8]},
        ),
        "xgboost": (
            Pipeline([("prep", tree_prep(num, cat)),
                      ("clf", XGBClassifier(tree_method="hist", scale_pos_weight=pos_weight,
                                            subsample=0.8, eval_metric="aucpr",
                                            random_state=42, n_jobs=-1))]),
            {"clf__n_estimators": [300, 600],
             "clf__learning_rate": [0.05, 0.1],
             "clf__max_depth": [6, 10],
             "clf__colsample_bytree": [0.5, 0.8]},
        ),
    }