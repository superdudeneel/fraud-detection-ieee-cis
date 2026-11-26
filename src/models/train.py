import json, time, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve)
from src.config import TARGET, ID_COL, TIME_COL, MODEL_DIR, MODELS
from src.models.models import get_models
from src.features.builder import build_data

SEARCH_SAMPLE = 200_000      # rows used for grid search (speed)
N_SPLITS = 3


def load_features():
    from src.features.builder import build_data        # your build_data() from before
    train, test, drop_cols = build_data()
    return train.sort_values(TIME_COL).reset_index(drop=True)


def prepare_xy(df):
    drop = [TARGET, ID_COL, TIME_COL, "uid"]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    for c in X.select_dtypes("category").columns:   # sklearn imputers dislike category dtype
        X[c] = X[c].astype(object)
    return X, df[TARGET]


def recall_at_precision(y, p, min_precision=0.5):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return rec[ok].max() if ok.any() else 0.0


def main():
    df = load_features()

    # 1. Time-based holdout (last 20%) that no model ever sees during tuning
    cut = int(len(df) * 0.8)
    dev, hold = df.iloc[:cut], df.iloc[cut:]
    X_dev, y_dev = prepare_xy(dev)
    X_hold, y_hold = prepare_xy(hold)

    # 2. Sample dev data for grid search, keep time order
    sample_idx = np.sort(np.random.RandomState(42).choice(len(X_dev),
                         min(SEARCH_SAMPLE, len(X_dev)), replace=False))
    X_s, y_s = X_dev.iloc[sample_idx], y_dev.iloc[sample_idx]

    pos_weight = (y_dev == 0).sum() / (y_dev == 1).sum()
    models = get_models(X_dev, pos_weight)
    cv = TimeSeriesSplit(n_splits=N_SPLITS)

    results, fitted, best_params = [], {}, {}

    for name, (pipe, grid) in models.items():
        print(f"\n=== {name} ===")
        t0 = time.time()
        gs = GridSearchCV(
            pipe, grid, cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            refit="pr_auc", n_jobs=1, verbose=1, error_score="raise",
        )
        gs.fit(X_s, y_s)
        print("best params:", gs.best_params_)
        print(f"CV PR-AUC {gs.best_score_:.4f} | search time {time.time()-t0:.0f}s")

        # 3. Refit best config on the FULL dev set, then score on the holdout
        best = clone(gs.best_estimator_)
        t1 = time.time()
        best.fit(X_dev, y_dev)
        p = best.predict_proba(X_hold)[:, 1]

        results.append({
            "model": name,
            "cv_roc_auc": gs.cv_results_["mean_test_roc_auc"][gs.best_index_],
            "cv_pr_auc": gs.best_score_,
            "holdout_roc_auc": roc_auc_score(y_hold, p),
            "holdout_pr_auc": average_precision_score(y_hold, p),
            "recall@prec50": recall_at_precision(y_hold, p, 0.5),
            "fit_sec": time.time() - t1,
        })
        fitted[name] = (best, p)
        best_params[name] = gs.best_params_

    # 4. Comparison table
    res = pd.DataFrame(results).sort_values("holdout_pr_auc", ascending=False)
    print("\n", res.round(4).to_string(index=False))
    MODELS.mkdir(exist_ok=True)
    res.to_csv(MODELS / "model_comparison.csv", index=False)
    json.dump(best_params, open(MODELS / "best_params.json", "w"), indent=2, default=str)

    # 5. ROC and PR curves
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for name, (_, p) in fitted.items():
        fpr, tpr, _ = roc_curve(y_hold, p)
        pr, rc, _ = precision_recall_curve(y_hold, p)
        ax[0].plot(fpr, tpr, label=name)
        ax[1].plot(rc, pr, label=name)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("ROC"); ax[0].legend()
    ax[1].set_title("Precision-Recall"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].legend()
    plt.tight_layout(); plt.savefig(MODELS / "model_comparison.png", dpi=120)

    # 6. Save the winner
    winner = res.iloc[0]["model"]
    joblib.dump(fitted[winner][0], MODELS / f"best_{winner}.pkl")
    print("Saved best model:", winner)


if __name__ == "__main__":
    main()