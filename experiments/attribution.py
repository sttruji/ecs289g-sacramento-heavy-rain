"""
Attribution for the main model (improved RF: Steve's RF + last-6-hour inputs + moisture flow).

Uses the 41 train + val winters only (the test winters stay untouched), with
7-fold cross-validation by blocks of whole winters, so every day gets an
out-of-fold forecast and the analysis sees 94 heavy days instead of 22.

Input groups (32 inputs, all from day D-1):
    process   pressure / moisture / wind / rain / temperature
    station   KSAC / KSFO
    timing    daily averages / evening (last 6 h)

1. Shuffle test (grouped permutation importance): shuffle a group's columns
   together on held-out days and measure the rise in Brier score.
2. Remove test (ablation): retrain without the group and measure the rise.
Both are reported as a share of the model's skill (climatology Brier minus
model Brier), with 90% CIs from bootstrapping whole winters.
3. Direction (SHAP, TreeExplainer): for each input, the Spearman correlation
between its value and its SHAP value (sign = direction of effect).

Usage:
    python experiments/attribution.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import FEATURE_SETS, OUT_DIR, SEED, models  # noqa: E402
from evaluate import HEAVY, load_split  # noqa: E402

BUILD = FEATURE_SETS["rf_moist"]
rf = models()["RF"]  # same settings as Steve's random_forest_tuned
N_FOLDS, N_REPEATS, N_BOOT = 7, 10, 1000


def process(col: str) -> str:
    v = col.split("_", 1)[1].removesuffix("_lag1").removeprefix("eod_")
    if v.startswith("pres"):
        return "pressure"
    if v in ("dwpt", "moist_flow"):
        return "moisture"
    if v.startswith("wind"):
        return "wind"
    if v == "prcp":
        return "rain"
    return "temperature"


def groups(cols) -> dict[str, dict[str, list[str]]]:
    g = {"process": {}, "station": {}, "timing": {}}
    for c in cols:
        g["process"].setdefault(process(c), []).append(c)
        g["station"].setdefault(c.split("_")[0], []).append(c)
        g["timing"].setdefault("evening (last 6 h)" if "_eod_" in c else "daily averages", []).append(c)
    return g


def folds(df):
    winters = sorted(df["winter"].unique())
    return [df["winter"].isin(f).to_numpy() for f in np.array_split(winters, N_FOLDS)]


def boot_ci(per_day: pd.Series, winters: pd.Series, skill: float):
    """Mean per-day Brier rise as a share of skill, with a 90% CI over winters."""
    by = per_day.groupby(winters)
    sums, counts = by.sum(), by.size()
    rng = np.random.default_rng(SEED)
    w = sums.index.to_numpy()
    boot = []
    for _ in range(N_BOOT):
        pick = rng.choice(w, len(w))
        boot.append(sums[pick].sum() / counts[pick].sum() / skill)
    lo, hi = np.percentile(boot, [5, 95])
    return per_day.mean() / skill, lo, hi


def main() -> None:
    df = pd.concat([load_split("train"), load_split("val")])
    X, y = BUILD(df), df[HEAVY]
    G = groups(X.columns)
    fold_masks = folds(df)
    rng = np.random.default_rng(SEED)

    # Out-of-fold forecasts: full model, shuffled groups, and models without a group
    oof = pd.Series(np.nan, index=df.index)
    perm = {(k, g): pd.Series(0.0, index=df.index) for k in G for g in G[k]}
    abl = {(k, g): pd.Series(np.nan, index=df.index) for k in G for g in G[k]}
    for i, held in enumerate(fold_masks):
        model = rf().fit(X[~held], y[~held])
        Xh = X[held]
        oof[held] = model.predict_proba(Xh)[:, 1]
        for k in G:
            for g, cols in G[k].items():
                acc = np.zeros(held.sum())
                for _ in range(N_REPEATS):
                    Xp = Xh.copy()
                    Xp[cols] = Xh[cols].to_numpy()[rng.permutation(len(Xh))]  # shuffle the group's columns together
                    acc += model.predict_proba(Xp)[:, 1]
                perm[(k, g)][held] = acc / N_REPEATS
                keep = [c for c in X.columns if c not in cols]
                abl[(k, g)][held] = rf().fit(X.loc[~held, keep], y[~held]).predict_proba(Xh[keep])[:, 1]
        print(f"fold {i + 1}/{N_FOLDS} done", flush=True)

    base_err = (oof - y) ** 2
    clim = ((y.mean() - y) ** 2).mean()
    skill = clim - base_err.mean()
    print(f"\nOut-of-fold Brier {base_err.mean():.4f}, climatology {clim:.4f}, skill {skill:.4f} "
          f"(heavy days {int(y.sum())}, winters {df['winter'].nunique()})")

    rows = []
    for (k, g), p in perm.items():
        s, lo, hi = boot_ci((p - y) ** 2 - base_err, df["winter"], skill)
        a, alo, ahi = boot_ci((abl[(k, g)] - y) ** 2 - base_err, df["winter"], skill)
        rows.append({"grouping": k, "group": g, "n_inputs": len(G[k][g]),
                     "shuffle_skill_lost": s, "shuffle_lo": lo, "shuffle_hi": hi,
                     "remove_skill_lost": a, "remove_lo": alo, "remove_hi": ahi})
    res = pd.DataFrame(rows).sort_values(["grouping", "shuffle_skill_lost"], ascending=[True, False])
    res.to_csv(OUT_DIR / "attribution_groups.csv", index=False)
    pd.set_option("display.width", 200)
    print((res.set_index(["grouping", "group"]).round(3)).to_string())

    # SHAP direction, on a model fit to all train + val days
    import shap
    model = rf().fit(X, y)
    sample = pd.concat([X[y == 1], X[y == 0].sample(1500, random_state=SEED)])
    sv = shap.TreeExplainer(model).shap_values(sample)
    sv = sv[:, :, 1] if np.ndim(sv) == 3 else sv[1]
    shap_df = pd.DataFrame(sv, columns=X.columns, index=sample.index)
    out = []
    for c in X.columns:
        ok = sample[c].notna()
        rho = spearmanr(sample.loc[ok, c], shap_df.loc[ok, c]).statistic
        out.append({"input": c, "group": process(c), "mean_abs_shap": shap_df[c].abs().mean(),
                    "direction_rho": rho, "mean_shap_on_heavy_days": shap_df.loc[y.loc[sample.index] == 1, c].mean()})
    sh = pd.DataFrame(out).sort_values("mean_abs_shap", ascending=False)
    sh.to_csv(OUT_DIR / "attribution_shap.csv", index=False)
    shap_df.to_csv(OUT_DIR / "attribution_shap_values.csv")
    print("\nSHAP (top 15): direction_rho > 0 means a higher value raises the heavy-rain chance")
    print(sh.head(15).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
