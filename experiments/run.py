"""
Model-improvement experiments: one change at a time, scored on the validation winters.

Every experiment is a named feature set (FEATURE_SETS) fed to the same two
models as Steve's tuned versions: logistic regression (C=1, lags=1, median
impute + standardize) and random forest (500 trees, min_samples_leaf=20). The
heavy-rain cutoff is tuned on val CSI exactly as in train.py. All features
come from day D-1 only.

Scores (val): Brier, log-loss, ROC-AUC, PR-AUC, CSI at the tuned cutoff, and
hits split into storm first days (KSAC < 1 mm the day before) and continuing
storm days. The test winters are only scored with --split test (step 9).

Usage:
    python experiments/run.py base eod rf_moist
    python experiments/final.py              (final test scoring)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import HEAVY, contingency, csi, load_split  # noqa: E402
from models.features import lag_features  # noqa: E402
from train import tune_cutoff  # noqa: E402

EXTRA = pd.read_csv(ROOT / "data" / "extra_features.csv", parse_dates=["date"], index_col="date")
OUT_DIR = ROOT / "experiments" / "results"
SEED = 42

EOD = ["eod_pres_change", "eod_wind_u", "eod_wind_v", "eod_prcp", "eod_dwpt"]


def extra_lag1(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Extra hourly-derived features from day D-1."""
    return EXTRA[cols].reindex(df.index - pd.Timedelta(days=1)).set_axis(df.index).add_suffix("_lag1")


FEATURE_SETS = {
    # Steve's 20 inputs: 10 daily values for KSAC and KSFO
    "base": lambda df: lag_features(df, 1),
    # + 10 evening (last 6 h) inputs
    "eod": lambda df: pd.concat([lag_features(df, 1), extra_lag1(df, [f"{s}_{c}" for s in ["KSAC", "KSFO"] for c in EOD])], axis=1),
    # + 2 moisture-flow inputs (south-west wind x specific humidity, last 6 h): the final 32-input model
    "rf_moist": lambda df: pd.concat([FEATURE_SETS["eod"](df), extra_lag1(df, ["KSFO_eod_moist_flow", "KSAC_eod_moist_flow"])], axis=1),
}


def models():
    return {
        "LR": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    LogisticRegression(C=1.0, max_iter=1000)),
        "RF": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt",
                                             n_jobs=-1, random_state=SEED),
    }


class Fitted:
    """Adapter so train.tune_cutoff can call predict_proba(df)."""

    def __init__(self, est, build):
        self.est, self.build = est, build

    def predict_proba(self, df):
        return pd.Series(self.est.predict_proba(self.build(df))[:, 1], index=df.index)


def onset_mask(df: pd.DataFrame) -> pd.Series:
    prev = df["KSAC_prcp"].reindex(df.index - pd.Timedelta(days=1)).fillna(0).to_numpy()
    return pd.Series(prev < 1.0, index=df.index)


def score(df: pd.DataFrame, proba: pd.Series, cutoff: float) -> dict:
    y = df[HEAVY]
    flags = (proba >= cutoff).astype(int)
    hit = (flags == 1) & (y == 1)
    onset = onset_mask(df) & (y == 1)
    c = contingency(y, flags)
    return {
        "brier": brier_score_loss(y, proba), "log_loss": log_loss(y, proba.clip(1e-6, 1 - 1e-6)),
        "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
        "csi": csi(y, flags), **c,
        "onset_hits": int((hit & onset).sum()), "onset_days": int(onset.sum()),
        "cont_hits": int((hit & ~onset & (y == 1)).sum()), "cont_days": int(((y == 1) & ~onset).sum()),
    }


def run(name: str, split: str, model_names: list[str], factories=None, build=None) -> dict:
    build = build or FEATURE_SETS[name]
    train, val = load_split("train"), load_split("val")
    target = val if split == "val" else load_split(split)
    results = {}
    for m in model_names:
        start = time.perf_counter()
        est = (factories or models())[m]()
        est.fit(build(train), train[HEAVY])
        fitted = Fitted(est, build)
        cutoff = tune_cutoff(fitted, val)
        secs = time.perf_counter() - start
        r = score(target, fitted.predict_proba(target), cutoff)
        r.update(cutoff=cutoff, n_features=build(train).shape[1], seconds=round(secs, 2))
        results[m] = r
        print(f"{name:22s} {m}  n={r['n_features']:2d}  brier {r['brier']:.4f}  logloss {r['log_loss']:.4f}  "
              f"roc {r['roc_auc']:.3f}  pr {r['pr_auc']:.3f}  csi {r['csi']:.3f} "
              f"(H{r['hits']} M{r['misses']} F{r['false_alarms']})  first {r['onset_hits']}/{r['onset_days']}  "
              f"cont {r['cont_hits']}/{r['cont_days']}  {secs:.1f}s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{name}_{split}.json").write_text(json.dumps(results, indent=2, default=float))
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sets", nargs="+")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--models", nargs="+", default=["LR", "RF"])
    a = p.parse_args()
    for s in a.sets:
        run(s, a.split, a.models)


if __name__ == "__main__":
    main()
