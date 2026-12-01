"""
Meteorological analysis, per-day test predictions, and model representation exports.

Generates:
    results/case_studies/test_predictions_daily.csv   per-day test predictions & precursors
    results/case_studies/lr_feature_weights.csv       standardized Logistic Regression (CV) weights
    results/case_studies/xgb_feature_importance.csv   XGBoost (CV) gain feature importances
    results/case_studies/gat_attention_weights.csv    GAT (tuned) station-to-KSAC attention weights
    results/case_studies/vae_latent_test.csv          VAE (tuned) latent embeddings (PCA 2D + 8D)
    results/case_studies/storm_events_test.csv        summary of all 20 heavy-rain test events

Does not overwrite existing weights/*/config.json or results/leaderboard.csv files.

Usage:
    .venv/bin/python scripts/meteorology_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import models  # noqa: E402  (must import xgboost before torch on macOS to avoid libomp clash)
import torch  # noqa: E402
from evaluate import HEAVY, RAIN, evaluate, load_split  # noqa: E402
from models import (  # noqa: E402
    GAT,
    GRU,
    HRRR,
    VAE,
    Climatology,
    LogisticRegression,
    Persistence,
    RandomForest,
    SeedAverage,
    XGBoost,
    neural,
)
from models.features import lag_features  # noqa: E402

OUT_DIR = ROOT / "results" / "case_studies"
SELECTED_PATH = ROOT / "results" / "cv" / "selected.json"
WEIGHTS_DIR = ROOT / "weights"


def load_cutoff(tag: str) -> float:
    cfg = json.loads((WEIGHTS_DIR / tag / "config.json").read_text())
    return float(cfg["cutoff"])


def fit_cv_models(train_val: pd.DataFrame) -> dict:
    selected = json.loads(SELECTED_PATH.read_text())
    fitted = {}

    lr_cfg = selected["logistic_regression"]
    lr = LogisticRegression(**lr_cfg["settings"]).fit(train_val)
    lr.cutoff = float(lr_cfg["cutoff"])
    fitted["lr_cv"] = lr

    xgb_cfg = selected["xgboost"]
    xgb = XGBoost(**xgb_cfg["settings"]).fit(train_val)
    xgb.cutoff = float(xgb_cfg["cutoff"])
    fitted["xgb_cv"] = xgb

    gru_cfg = selected["gru"]
    members = []
    orig_seed = neural.SEED
    try:
        for s in range(int(gru_cfg["seeds"])):
            neural.SEED = orig_seed + s
            m = GRU(**gru_cfg["settings"], epochs=int(gru_cfg["epochs"]), patience=None).fit(train_val)
            members.append(m)
    finally:
        neural.SEED = orig_seed
    gru_ens = SeedAverage(members)
    gru_ens.cutoff = float(gru_cfg["cutoff"])
    fitted["gru_cv"] = gru_ens

    return fitted


def fit_tuned_models(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    fitted = {}

    lr_t = LogisticRegression(C=1.0, lags=2).fit(train_df)
    lr_t.cutoff = load_cutoff("logistic_regression_tuned")
    fitted["lr_tuned"] = lr_t

    rf_t = RandomForest(min_samples_leaf=20, lags=3).fit(train_df)
    rf_t.cutoff = load_cutoff("random_forest_tuned")
    fitted["rf_tuned"] = rf_t

    gat_t = GAT(hidden_size=16, heads=1, lags=5)
    gat_t.fit(train_df, val_df)
    gat_t.cutoff = load_cutoff("gat_tuned")
    fitted["gat_tuned"] = gat_t

    vae_t = VAE(recon_weight=0.0, kl_weight=0.0, lags=5)
    vae_t.fit(train_df, val_df)
    vae_t.cutoff = load_cutoff("vae_tuned")
    fitted["vae_tuned"] = vae_t

    # Also fit generative VAE with active reconstruction + KL (vae default) for latent structure
    vae_gen = VAE(recon_weight=1.0, kl_weight=0.01, lags=5)
    vae_gen.fit(train_df, val_df)
    vae_gen.cutoff = load_cutoff("vae")
    fitted["vae_default"] = vae_gen

    return fitted


@torch.no_grad()
def extract_gat_attention(gat_model: GAT, df: pd.DataFrame) -> pd.DataFrame:
    """Extract day-by-day attention weights targeting KSAC in GAT."""
    gat_model.net.eval()
    x, present = gat_model._inputs(df)
    b, n, lags, v = x.shape
    _, h = gat_model.net.gru(x.reshape(b * n, lags, v))
    h = h[-1].reshape(b, n, -1) + gat_model.net.station.weight

    att = gat_model.net.attention
    z = att.project(h).view(b, n, att.heads, att.head_size)
    scores = (z * att.attend_to).sum(-1)[:, :, None] + (z * att.attend_from).sum(-1)[:, None, :]
    allowed = present[:, None, :] | torch.eye(n, dtype=torch.bool)
    scores = torch.nn.functional.leaky_relu(scores, 0.2).masked_fill(~allowed[..., None], float("-inf"))
    weights = scores.softmax(dim=2).mean(dim=-1)  # average over heads -> (batch, to_station, from_station)
    ksac_idx = gat_model.stations.index("KSAC")
    ksac_weights = weights[:, ksac_idx, :].cpu().numpy()

    cols = [f"attn_from_{s}" for s in gat_model.stations]
    out = pd.DataFrame(ksac_weights, index=df.index, columns=cols)
    out["KSAC_prcp"] = df[RAIN]
    out["heavy_rain"] = df[HEAVY]
    return out


@torch.no_grad()
def extract_vae_latents(vae_model: VAE, df: pd.DataFrame) -> pd.DataFrame:
    """Extract deterministic latent mean z (8D) and 2D PCA projection on df."""
    vae_model.net.eval()
    x, present = vae_model._inputs(df)
    heavy_logit, rain_pred, _, mean, _ = vae_model.net(x, present)
    z = mean.cpu().numpy()
    pca = PCA(n_components=2, random_state=42)
    z2 = pca.fit_transform(z)
    out = pd.DataFrame(index=df.index)
    out["pc1"] = z2[:, 0]
    out["pc2"] = z2[:, 1]
    out["pc1_var_ratio"] = pca.explained_variance_ratio_[0]
    out["pc2_var_ratio"] = pca.explained_variance_ratio_[1]
    out["vae_prob"] = torch.sigmoid(heavy_logit).cpu().numpy()
    out["vae_rain_pred"] = rain_pred.clamp(min=0).cpu().numpy()
    out["KSAC_prcp"] = df[RAIN]
    out["heavy_rain"] = df[HEAVY]
    for i in range(z.shape[1]):
        out[f"z{i}"] = z[:, i]
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_split("train")
    val_df = load_split("val")
    test_df = load_split("test")
    train_val = pd.concat([train_df, val_df]).sort_index()

    print("Fitting CV-selected models on train+val and tuned models on train...")
    cv_models = fit_cv_models(train_val)
    tuned_models = fit_tuned_models(train_df, val_df)

    persistence = Persistence()
    clim = Climatology().fit(train_df)
    clim.cutoff = load_cutoff("climatology")
    hrrr = HRRR()
    hrrr.cutoff = load_cutoff("hrrr")

    # Build lagged precursor columns for day D from D-1
    lags1 = lag_features(test_df, lags=1, stations=["KSAC", "KSFO", "KSCK", "KSJC", "KSMX"])
    precursor_cols = [
        "KSFO_prcp_lag1",
        "KSFO_pres_lag1",
        "KSFO_pres_change_lag1",
        "KSFO_pres_late_lag1",
        "KSFO_pres_late_change_lag1",
        "KSFO_dwpt_late_lag1",
        "KSFO_wind_u_late_lag1",
        "KSFO_wind_v_late_lag1",
        "KSAC_prcp_lag1",
        "KSAC_pres_lag1",
        "KSAC_pres_change_lag1",
        "KSAC_pres_late_lag1",
        "KSAC_pres_late_change_lag1",
        "KSAC_dwpt_late_lag1",
        "KSAC_wind_u_late_lag1",
        "KSAC_wind_v_late_lag1",
    ]

    daily = pd.DataFrame(index=test_df.index)
    daily["winter"] = test_df["winter"]
    daily["KSAC_prcp"] = test_df[RAIN]
    daily["heavy_rain_p90"] = test_df[HEAVY]
    daily["heavy_rain_p75"] = (test_df[RAIN] >= 14.2).astype(int)
    for col in precursor_cols:
        if col in lags1.columns:
            daily[col] = lags1[col]

    daily["persistence_heavy"] = persistence.predict_heavy(test_df)
    daily["climatology_prob"] = clim.predict_proba(test_df).round(4)
    daily["hrrr_prcp"] = hrrr.predict(test_df).round(2)
    daily["hrrr_heavy"] = hrrr.predict_heavy(test_df)

    all_eval = {**cv_models, **tuned_models}
    print("\nVerification against leaderboard test CSI:")
    print(f"  {'hrrr':16s} -> {evaluate(test_df, daily['hrrr_heavy'], daily['hrrr_prcp'])}")
    for name, m in all_eval.items():
        prob = m.predict_proba(test_df)
        heavy = (prob >= m.cutoff).astype(int)
        rain = m.predict(test_df) if hasattr(m, "predict") else None
        daily[f"{name}_prob"] = prob.round(4)
        daily[f"{name}_heavy"] = heavy
        if rain is not None:
            daily[f"{name}_rain"] = rain.round(2)
        sc = evaluate(test_df, heavy, rain)
        print(f"  {name:16s} -> CSI={sc['csi']:.4f} (H={sc['hits']}, M={sc['misses']}, FA={sc['false_alarms']})")

    daily.to_csv(OUT_DIR / "test_predictions_daily.csv")

    # 1. Logistic Regression standardized feature weights
    lr_cv = cv_models["lr_cv"]
    feat_names = list(lag_features(train_val, lr_cv.lags, lr_cv.stations).columns)
    coefs = lr_cv.pipeline.named_steps["logisticregression"].coef_[0]
    lr_weights = (
        pd.DataFrame({"feature": feat_names, "weight": coefs, "abs_weight": np.abs(coefs)})
        .sort_values("abs_weight", ascending=False)
        .reset_index(drop=True)
    )
    lr_weights.to_csv(OUT_DIR / "lr_feature_weights.csv", index=False)
    print("\nTop 10 Logistic Regression (CV) standardized weights:")
    print(lr_weights.head(10).to_string(index=False))

    # 2. XGBoost feature importances
    xgb_cv = cv_models["xgb_cv"]
    xgb_feats = list(lag_features(train_val, xgb_cv.lags, xgb_cv.stations).columns)
    xgb_imp = (
        pd.DataFrame({"feature": xgb_feats, "importance": xgb_cv.classifier.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    xgb_imp.to_csv(OUT_DIR / "xgb_feature_importance.csv", index=False)
    print("\nTop 10 XGBoost (CV) feature importances:")
    print(xgb_imp.head(10).to_string(index=False))

    # 3. GAT attention weights
    gat_attn = extract_gat_attention(tuned_models["gat_tuned"], test_df)
    gat_attn.to_csv(OUT_DIR / "gat_attention_weights.csv")
    print("\nGAT mean attention to KSAC (dry/light vs heavy rain days):")
    print(gat_attn.groupby("heavy_rain")[[c for c in gat_attn.columns if c.startswith("attn_")]].mean().round(4))

    # 4. VAE latent space (on vae_default which has reconstruction + KL active)
    vae_lat = extract_vae_latents(tuned_models["vae_default"], test_df)
    vae_lat.to_csv(OUT_DIR / "vae_latent_test.csv")
    print(f"\nVAE PCA explained variance: PC1={vae_lat['pc1_var_ratio'].iloc[0]:.3f}, PC2={vae_lat['pc2_var_ratio'].iloc[0]:.3f}")

    # 5. Summary of all 20 heavy-rain test events + top false alarms
    heavy_events = daily[daily["heavy_rain_p90"] == 1].copy()
    heavy_events.to_csv(OUT_DIR / "storm_events_test.csv")
    print("\nAll 20 Heavy-Rain Test Events (>= 23.4 mm):")
    cols_show = [
        "KSAC_prcp",
        "hrrr_prcp",
        "hrrr_heavy",
        "gru_cv_prob",
        "gru_cv_heavy",
        "lr_cv_prob",
        "lr_cv_heavy",
        "xgb_cv_prob",
        "xgb_cv_heavy",
        "KSFO_prcp_lag1",
        "KSFO_pres_late_change_lag1",
        "KSFO_wind_v_late_lag1",
        "KSFO_dwpt_late_lag1",
        "KSAC_prcp_lag1",
    ]
    print(heavy_events[cols_show].to_string())

    false_alarms = daily[(daily["heavy_rain_p90"] == 0) & (daily["gru_cv_heavy"] == 1)].sort_values(
        "gru_cv_prob", ascending=False
    )
    print("\nTop GRU_cv False Alarm Days (observed < 23.4 mm):")
    print(false_alarms[cols_show].head(12).to_string())


if __name__ == "__main__":
    main()
