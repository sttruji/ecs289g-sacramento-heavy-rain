"""
Steps 8-9: score the final candidate once on the test winters, next to Steve's models.

Models (all trained on train, cutoff tuned on val CSI):
    steve_lr       Steve's logistic_regression_tuned (C=1, lags=1, KSAC+KSFO daily)
    steve_rf       Steve's random_forest_tuned (min_samples_leaf=20, lags=1, KSAC+KSFO daily)
    improved_rf    steve_rf's settings + last-6-hour inputs + moisture flow (experiments/run.py "rf_moist")
plus persistence and (90th percentile only) HRRR.

Thresholds: p90 (the project's definition, 22.3 mm) and p75 (step 8 side check),
both from training wet days. CSI differences carry a 90% CI from Steve's
winter-block bootstrap (evaluate.csi_diff).

Usage:
    python experiments/final.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from evaluate import HEAVY, RAIN, csi_diff, load_split  # noqa: E402
from models import HRRR, Persistence  # noqa: E402
from models.features import lag_features  # noqa: E402
from run import FEATURE_SETS, OUT_DIR, SEED, Fitted, models, score  # noqa: E402
from scripts.data_preprocess import WET_DAY_MM  # noqa: E402
from train import tune_cutoff  # noqa: E402

CANDIDATES = {
    "steve_lr": ("LR", lambda df: lag_features(df, 1)),
    "steve_rf": ("RF", lambda df: lag_features(df, 1)),
    "improved_rf": ("RF", FEATURE_SETS["rf_moist"]),
}


def relabel(splits: dict, percentile: float) -> dict:
    rain = splits["train"][RAIN]
    threshold = rain[rain >= WET_DAY_MM].quantile(percentile / 100)
    return {k: v.assign(**{HEAVY: (v[RAIN] >= threshold).astype(int)}) for k, v in splits.items()}, threshold


def main() -> None:
    base = {s: load_split(s) for s in ["train", "val", "test"]}
    out = {}
    for pct in [90, 75]:
        splits, threshold = relabel(base, pct)
        train, val = splits["train"], splits["val"]
        print(f"\n=== heavy = KSAC >= {threshold:.1f} mm (train p{pct}); heavy days "
              + ", ".join(f"{k} {int(v[HEAVY].sum())}" for k, v in splits.items()))
        flags = {}
        for tag, (m, build) in CANDIDATES.items():
            est = models()[m]().fit(build(train), train[HEAVY])
            fitted = Fitted(est, build)
            cutoff = tune_cutoff(fitted, val)
            mae = {}
            if m == "RF":
                reg = RandomForestRegressor(n_estimators=500, min_samples_leaf=20, max_features="sqrt",
                                            n_jobs=-1, random_state=SEED).fit(build(train), train[RAIN])
                mae = {s: float((pd.Series(reg.predict(build(splits[s])), index=splits[s].index) - splits[s][RAIN]).abs().mean())
                       for s in ["val", "test"]}
            for split in ["val", "test"]:
                df = splits[split]
                proba = fitted.predict_proba(df)
                r = score(df, proba, cutoff)
                flag = (proba >= cutoff).astype("Int64")
                flags[(tag, split)] = flag
                d, lo, hi = csi_diff(df, flag, Persistence().predict_heavy(df))
                r.update(cutoff=cutoff, mae=mae.get(split), csi_vs_persistence=[d, lo, hi])
                out[f"p{pct}/{tag}/{split}"] = r
                print(f"  {split:4s} {tag:12s} brier {r['brier']:.4f}  roc {r['roc_auc']:.3f}  pr {r['pr_auc']:.3f}  "
                      f"csi {r['csi']:.3f} (H{r['hits']} M{r['misses']} F{r['false_alarms']})  "
                      f"first {r['onset_hits']}/{r['onset_days']}  cont {r['cont_hits']}/{r['cont_days']}  "
                      f"MAE {'-' if r['mae'] is None else f'{r[chr(109)+chr(97)+chr(101)]:.2f}'}  "
                      f"vs persistence {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        for split in ["val", "test"]:
            df = splits[split]
            d, lo, hi = csi_diff(df, flags[("improved_rf", split)], flags[("steve_lr", split)])
            out[f"p{pct}/improved_rf_minus_steve_lr/{split}"] = [d, lo, hi]
            print(f"  {split:4s} improved_rf - steve_lr CSI {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            d, lo, hi = csi_diff(df, flags[("improved_rf", split)], flags[("steve_rf", split)])
            out[f"p{pct}/improved_rf_minus_steve_rf/{split}"] = [d, lo, hi]
            print(f"  {split:4s} improved_rf - steve_rf CSI {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        if pct == 90:
            test = splits["test"]
            h = HRRR().fit(train).predict_heavy(test)
            from evaluate import evaluate
            e = evaluate(test, h)
            out["p90/hrrr/test"] = e
            print(f"  test hrrr         csi {e['csi']:.3f} (H{e['hits']} M{e['misses']} F{e['false_alarms']}) on {e['forecast_days']} days")
    (OUT_DIR / "final.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
