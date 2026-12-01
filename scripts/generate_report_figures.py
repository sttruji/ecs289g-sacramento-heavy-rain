"""
Generate publication-grade figures for Sacramento heavy-rain analysis.

Details:
    - Pure white (#FFFFFF) backgrounds across all charts, panels, and figures.
    - Uses Natural Earth 1:10m CA/NV/OR polygons & hydrology in data/geo/
      and NASA Suomi-NPP VIIRS True-Color satellite imagery of the Dec 31, 2022
      New Year's Eve Sacramento Atmospheric River (53.8 mm at KSAC), downloaded
      via scripts/fetch_geo_assets.py.

Outputs (300 DPI PNGs):
    results/figures/fig1_station_map_climatology.png
    results/figures/fig2_model_benchmark_csi_ap.png
    results/figures/fig3_ablation_p75_sensitivity.png
    results/figures/fig4_storm_cases_model_internals.png

Usage:
    .venv/bin/python scripts/generate_report_figures.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/mplconfig"

import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
GEO_DIR = ROOT / "data" / "geo"
FIG_DIR = ROOT / "results" / "figures"
CASE_DIR = ROOT / "results" / "case_studies"

# Figure color palette (pure white backgrounds)
PAPER_BG = "#FFFFFF"
PANEL_BG = "#FFFFFF"
DARK_TEAL = "#063336"
LAND_FILL = "#F1F5F9"
LAND_OTHER = "#F8FAFC"
LAND_EDGE = "#334155"
OCEAN_FILL = "#E2E8F0"
CHILL_BROWN = "#847968"
GRID_COLOR = "#D5CFC4"
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#475569"

COL_TEAL = "#008B72"
COL_CYAN = "#65C8D0"
COL_BLUE = "#0072B2"
COL_PURPLE = "#6A51A3"
COL_AMBER = "#D97706"
COL_YELLOW = "#FFD35A"
COL_CORAL = "#C83E3B"
COL_SLATE = "#64748B"

plt.rcParams.update({
    "figure.facecolor": PAPER_BG,
    "axes.facecolor": PANEL_BG,
    "axes.edgecolor": CHILL_BROWN,
    "axes.linewidth": 1.0,
    "axes.labelcolor": TEXT_DARK,
    "xtick.color": TEXT_DARK,
    "ytick.color": TEXT_DARK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "text.color": TEXT_DARK,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Georgia", "Times New Roman"],
    "mathtext.fontset": "dejavuserif",
    "grid.color": GRID_COLOR,
    "grid.linestyle": ":",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.75,
})


def style_ax(ax, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, zorder=0)


def _plot_geojson_polygon(ax, geom: dict, **patch_kwargs) -> None:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        outer = np.asarray(poly[0], dtype=float)
        ax.add_patch(MplPolygon(outer, closed=True, **patch_kwargs))


def draw_california_map(
    ax,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    show_satellite: bool = True,
    land_alpha: float = 0.58,
    dark_mode: bool = False,
) -> None:
    """Render NASA VIIRS 2022-12-31 AR satellite layer + Natural Earth 1:10m state/river shapes."""
    ax.set_facecolor(DARK_TEAL if dark_mode else OCEAN_FILL)

    viirs_path = GEO_DIR / "viirs_ar_2022_12_31.jpg"
    if show_satellite and viirs_path.exists():
        img = Image.open(viirs_path).convert("RGB")
        ax.imshow(img, extent=[-145.0, -114.0, 24.0, 46.0], origin="upper", zorder=1, alpha=0.96)

    states_gj = json.loads((GEO_DIR / "western_states.geojson").read_text(encoding="utf-8"))
    for feat in states_gj["features"]:
        name = feat["properties"].get("name", "")
        is_ca = name == "California"
        if dark_mode:
            face = "#0B292C" if is_ca else "#082022"
            edge = COL_CYAN if is_ca else "#336B70"
            lw = 1.35 if is_ca else 0.75
        else:
            face = LAND_FILL if is_ca else LAND_OTHER
            edge = LAND_EDGE if is_ca else "#94A3B8"
            lw = 1.15 if is_ca else 0.75
        _plot_geojson_polygon(
            ax,
            feat["geometry"],
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            alpha=land_alpha if is_ca else min(0.82, land_alpha + 0.10),
            zorder=2 if not is_ca else 2.3,
        )

    hydro_gj = json.loads((GEO_DIR / "ca_hydrology.geojson").read_text(encoding="utf-8"))
    river_col = "#38BDF8" if dark_mode else "#2563EB"
    lake_col = "#0E7490" if dark_mode else "#BFDBFE"
    for feat in hydro_gj["features"]:
        geom = feat["geometry"]
        gtype = geom["type"]
        if gtype == "LineString":
            arr = np.asarray(geom["coordinates"], dtype=float)
            ax.plot(arr[:, 0], arr[:, 1], color=river_col, lw=0.9, alpha=0.72 if not dark_mode else 0.55, zorder=2.6)
        elif gtype == "MultiLineString":
            for part in geom["coordinates"]:
                arr = np.asarray(part, dtype=float)
                ax.plot(arr[:, 0], arr[:, 1], color=river_col, lw=0.9, alpha=0.72 if not dark_mode else 0.55, zorder=2.6)
        elif gtype in ("Polygon", "MultiPolygon"):
            _plot_geojson_polygon(
                ax,
                geom,
                facecolor=lake_col,
                edgecolor=river_col,
                linewidth=0.5,
                alpha=0.65,
                zorder=2.6,
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(np.mean(ylim))))


def make_fig1() -> Path:
    """Figure 1: Real Natural Earth + NASA VIIRS AR Map & Monthly Heavy-Rain Climatology."""
    fig = plt.figure(figsize=(10.5, 4.45), dpi=300)
    gs = GridSpec(1, 2, width_ratios=[1.10, 1.0], wspace=0.28, left=0.055, right=0.985, top=0.89, bottom=0.12)

    # --- Panel A: Real Map + NASA VIIRS Atmospheric River ---
    ax = fig.add_subplot(gs[0])
    draw_california_map(ax, xlim=(-136.5, -117.6), ylim=(29.5, 42.5), show_satellite=True, land_alpha=0.58)

    ax.annotate(
        "",
        xy=(-121.58, 38.48),
        xytext=(-134.5, 29.9),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.75,head_width=0.45",
            lw=2.8,
            color="#0284C7",
            alpha=0.95,
            connectionstyle="arc3,rad=-0.10",
        ),
        zorder=4.5,
    )
    halo = [pe.withStroke(linewidth=2.8, foreground="white")]

    ax.text(
        -135.9, 41.9,
        "NASA VIIRS (2022-12-31)\nNYE AR (53.8 mm KSAC)",
        fontsize=12.2, fontweight="bold", color=TEXT_DARK, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#0284C7", alpha=0.95, lw=0.9),
        zorder=6,
    )

    stations = [
        (-121.49, 38.51, "KSAC\n(Target)", COL_CORAL, "*", 210, 0.55, 0.30, "left"),
        (-122.38, 37.62, "KSFO\n(Coast)", COL_TEAL, "*", 185, -0.70, -0.80, "right"),
        (-121.24, 37.89, "KSCK", COL_AMBER, "o", 56, 0.72, -0.60, "left"),
        (-121.93, 37.36, "KSJC", COL_AMBER, "o", 56, 0.65, -1.55, "left"),
        (-120.46, 34.90, "KSMX", COL_AMBER, "o", 56, 0.55, -0.15, "left"),
        (-121.59, 38.70, "KSMF*", COL_SLATE, "^", 44, 0.45, 1.65, "left"),
        (-124.17, 40.80, "KEKA*", COL_SLATE, "^", 44, 0.48, 0.30, "left"),
    ]
    for lon, lat, lbl, col, mk, sz, dx, dy, ha in stations:
        face = col if mk != "^" else "white"
        ax.scatter([lon], [lat], s=sz, c=face, edgecolors=col if mk == "^" else "#0F172A",
                   marker=mk, linewidths=1.0, zorder=6)
        ax.plot([lon, lon + dx * 0.85], [lat, lat + dy * 0.85], color=TEXT_DARK, lw=0.75, zorder=5.5)
        ax.text(
            lon + dx, lat + dy, lbl, fontsize=12.2, ha=ha, va="center",
            fontweight="bold" if ("Target" in lbl or "Coast" in lbl) else "normal",
            color=TEXT_DARK if mk != "^" else TEXT_MUTED,
            path_effects=halo, zorder=7,
        )
    # KOAK excluded marker
    ax.scatter([-122.22], [37.72], s=40, c="white", edgecolors=COL_SLATE, marker="^", linewidths=0.9, zorder=6)

    ax.set_xticks([-135, -130, -125, -120])
    ax.set_xticklabels(["135°W", "130°W", "125°W", "120°W"], fontsize=12.2)
    ax.set_yticks([30, 34, 38, 42])
    ax.set_yticklabels(["30°N", "34°N", "38°N", "42°N"], fontsize=12.2)
    ax.grid(True, linestyle=":", linewidth=0.6, color="#FFFFFF", alpha=0.45, zorder=1.5)
    ax.set_title("(a) AR Plume & Upwind Stations (*Excl.)", fontsize=13.8, fontweight="bold", loc="left", pad=7)

    # --- Panel B: Monthly Climatology & Extended Nov-Mar Justification ---
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2, "y")
    months = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr*"]
    mean_rain = [38, 83, 69, 74, 56, 30]
    heavy_counts = [22, 46, 49, 53, 25, 0]
    x = np.arange(len(months))
    bars = ax2.bar(x, mean_rain, width=0.58,
                   color=[COL_TEAL, COL_BLUE, COL_BLUE, COL_BLUE, COL_TEAL, "#CBD5E1"],
                   edgecolor=TEXT_DARK, linewidth=0.8, zorder=3)
    for i, (b, mval) in enumerate(zip(bars, mean_rain)):
        txt = f"{mval}\n({heavy_counts[i]})" if i < 5 else f"{mval}\n(0)"
        ax2.text(b.get_x() + b.get_width() / 2, mval + 2.0, txt,
                 ha="center", va="bottom", fontsize=12.2,
                 color=TEXT_DARK if i < 5 else TEXT_MUTED,
                 fontweight="bold" if i in (0, 4) else "normal")

    ax2.axvspan(-0.45, 4.45, color=COL_TEAL, alpha=0.07, zorder=1)
    ax2.text(2.0, 151.0, "Nov–Mar · 53 Winters (1973–2026)\n195 Heavy Days (≥23.4 mm)",
             ha="center", va="top", fontsize=12.2, fontweight="bold", color=TEXT_DARK,
             bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=COL_TEAL, lw=1.0))

    ax2.set_xticks(x)
    ax2.set_xticklabels(months, fontsize=12.2)
    ax2.set_yticks([0, 30, 60, 90, 120, 150])
    ax2.set_yticklabels(["0", "30", "60", "90", "120", "150"], fontsize=12.2)
    ax2.set_ylim(0, 156)
    ax2.set_ylabel("KSAC Mean Rain (mm)", fontsize=12.5)
    ax2.set_title("(b) KSAC Monthly Rain & Event Count", fontsize=13.8, fontweight="bold", loc="left", pad=7)

    p_djf = mpatches.Patch(facecolor=COL_BLUE, edgecolor=TEXT_DARK, lw=0.7, label="DJF (148)")
    p_nm = mpatches.Patch(facecolor=COL_TEAL, edgecolor=TEXT_DARK, lw=0.7, label="Nov+Mar (+47)")
    ax2.legend(handles=[p_djf, p_nm], loc="upper center", bbox_to_anchor=(0.48, 0.80),
               ncol=2, columnspacing=0.9, fontsize=12.2, framealpha=0.96, edgecolor=CHILL_BROWN)

    out = FIG_DIR / "fig1_station_map_climatology.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2() -> Path:
    """Figure 2: Standardized Test CSI Forest Plot + CV vs Test Average Precision."""
    lb = pd.read_csv(ROOT / "results" / "leaderboard.csv").set_index("tag")

    fig = plt.figure(figsize=(10.5, 4.45), dpi=300)
    gs = GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.24, left=0.19, right=0.985, top=0.89, bottom=0.14)

    ax = fig.add_subplot(gs[0])
    style_ax(ax, "x")

    order = [
        ("hrrr", "NOAA HRRR", COL_AMBER),
        ("vae_tuned", "VAE (tuned)", COL_PURPLE),
        ("gat_tuned", "GAT (tuned)", COL_PURPLE),
        ("gru_cv", "GRU (CV)", COL_TEAL),
        ("logistic_regression_tuned", "LogReg (tuned)", COL_BLUE),
        ("logistic_regression_cv", "LogReg (CV)", COL_TEAL),
        ("random_forest_tuned", "RF (tuned)", COL_BLUE),
        ("xgboost_cv", "XGBoost (CV)", COL_TEAL),
        ("climatology", "Climatology", COL_SLATE),
    ]
    y_pos = np.arange(len(order))[::-1]
    ax.axvline(0.0, color=COL_CORAL, linestyle="--", linewidth=1.3, zorder=2)

    for y, (tag, _, col) in zip(y_pos, order):
        row = lb.loc[tag]
        est = float(row["test_csi_diff_vs_persistence"])
        lo = float(row["test_csi_diff_ci90_low"])
        hi = float(row["test_csi_diff_ci90_high"])
        raw_csi = float(row["test_csi"])
        ax.plot([lo, hi], [y, y], color=col, lw=2.6, solid_capstyle="round", zorder=3)
        ax.scatter([est], [y], s=68, facecolor="white", edgecolor=col, linewidth=2.2, zorder=4)
        ax.text(hi + 0.012, y, f"{raw_csi + 1e-9:.3f}", va="center", ha="left", fontsize=12.2, fontweight="bold", color=TEXT_DARK)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([o[1] for o in order], fontsize=12.2)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=12.2)
    ax.set_xlim(-0.04, 0.84)
    ax.set_xlabel("Test ΔCSI vs Persistence (90% CI)", fontsize=12.4)
    ax.set_title("(a) Test CSI Skill (n=20 Heavy)", fontsize=13.8, fontweight="bold", loc="left", pad=7)

    leg_items = [
        mpatches.Patch(color=COL_AMBER, label="HRRR NWP"),
        mpatches.Patch(color=COL_TEAL, label="CV Final"),
        mpatches.Patch(color=COL_PURPLE, label="Val Neural"),
    ]
    ax.legend(handles=leg_items, loc="lower right", bbox_to_anchor=(0.99, 0.02),
              fontsize=12.2, framealpha=0.96, edgecolor=CHILL_BROWN)

    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2, "y")

    models_ap = ["Clim.", "LR", "XGB", "GRU", "HRRR"]
    cv_ap = [0.029, 0.220, 0.231, 0.229, np.nan]
    cv_lo = [0.023, 0.176, 0.176, 0.180, np.nan]
    cv_hi = [0.036, 0.276, 0.292, 0.281, np.nan]

    test_ap = [0.031, 0.329, 0.380, 0.425, 0.539]
    test_lo = [0.018, 0.230, 0.233, 0.277, 0.400]
    test_hi = [0.052, 0.527, 0.644, 0.653, 0.716]

    x = np.arange(len(models_ap))
    w = 0.36
    cv_mask = ~np.isnan(cv_ap)
    cv_vals = np.array(cv_ap)[cv_mask]
    cv_err = [cv_vals - np.array(cv_lo)[cv_mask], np.array(cv_hi)[cv_mask] - cv_vals]
    ax2.bar(x[cv_mask] - w / 2, cv_vals, width=w, color=COL_BLUE, alpha=0.88, edgecolor=TEXT_DARK, lw=0.8,
            label="46-w CV", zorder=3)
    ax2.errorbar(x[cv_mask] - w / 2, cv_vals, yerr=cv_err, fmt="none", ecolor=TEXT_DARK, elinewidth=1.2, capsize=3.0, zorder=4)

    t_vals = np.array(test_ap)
    t_err = [t_vals - np.array(test_lo), np.array(test_hi) - t_vals]
    bar_cols = [COL_SLATE, COL_TEAL, COL_TEAL, COL_TEAL, COL_AMBER]
    ax2.bar(x + np.where(cv_mask, w / 2, 0.0), t_vals, width=w, color=bar_cols, edgecolor=TEXT_DARK, lw=0.8,
            label="Test (n=20)", zorder=3)
    ax2.errorbar(x + np.where(cv_mask, w / 2, 0.0), t_vals, yerr=t_err, fmt="none", ecolor=TEXT_DARK, elinewidth=1.2, capsize=3.0, zorder=4)

    for i, tv in enumerate(t_vals):
        xpos = x[i] + (w / 2 if cv_mask[i] else 0.0)
        ax2.text(xpos, test_hi[i] + 0.022, f"{tv:.2f}", ha="center", va="bottom", fontsize=12.2, fontweight="bold")

    ax2.annotate("CV Tie (~0.22–0.23)\nAll pick lag = 1d",
                 xy=(1.0 - w / 2, 0.29), xytext=(0.68, 0.80),
                 fontsize=12.2, fontweight="bold", color=COL_BLUE, ha="center",
                 bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=COL_BLUE, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=COL_BLUE, lw=1.2))

    ax2.set_xticks(x)
    ax2.set_xticklabels(models_ap, fontsize=12.2)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=12.2)
    ax2.set_ylim(0, 1.16)
    ax2.set_ylabel("Avg Precision (PR-AUC)", fontsize=12.4)
    ax2.set_title("(b) CV Tie vs HRRR Lead", fontsize=13.8, fontweight="bold", loc="left", pad=7)
    ax2.legend(loc="upper left", ncol=2, columnspacing=0.8, fontsize=12.2, framealpha=0.96, edgecolor=CHILL_BROWN)

    out = FIG_DIR / "fig2_model_benchmark_csi_ap.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3() -> Path:
    """Figure 3: Controlled Pipeline Ablation + 75th-Percentile Sensitivity Check."""
    abl = pd.read_csv(ROOT / "results" / "cv" / "ablation.csv")
    e1 = abl[abl["eval"].str.startswith("E1")]
    p75 = pd.read_csv(ROOT / "results" / "sensitivity_p75" / "test.csv").set_index("model")

    fig = plt.figure(figsize=(10.5, 4.45), dpi=300)
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.23, left=0.085, right=0.985, top=0.89, bottom=0.16)

    ax = fig.add_subplot(gs[0])
    style_ax(ax, "y")

    versions = ["A main", "B + Nov-Mar", "C + GHCN-Daily", "D + late-evening"]
    v_labels = ["A: v1\nDJF", "B: +Nov\n–Mar", "C: +GHCN\nDaily", "D: +Late\n18–24h"]
    xv = np.arange(len(versions))

    series_spec = [
        ("logistic_regression", "LR", COL_BLUE, "o", -0.006),
        ("xgboost", "XGB", COL_TEAL, "s", +0.007),
        ("gru", "GRU", COL_PURPLE, "^", -0.002),
    ]
    for mtag, mlabel, col, mk, dy_lbl in series_spec:
        sub = e1[e1["model"] == mtag].set_index("version").loc[versions]
        y = sub["ap"].values
        ax.plot(xv, y, marker=mk, markersize=7.2, lw=2.4, color=col, label=mlabel, zorder=4)
        ax.text(3.10, y[-1] + dy_lbl, f"{y[-1]:.3f}", va="center", ha="left", fontsize=12.2, fontweight="bold", color=col)

    ax.axvspan(2.55, 3.65, color=COL_TEAL, alpha=0.10, zorder=1)
    ax.annotate("18–24 PST signals\n+40% AP (CIs > 0)",
                xy=(2.96, 0.214), xytext=(1.08, 0.240),
                fontsize=12.2, fontweight="bold", color=COL_TEAL, ha="center",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=COL_TEAL, lw=0.95),
                arrowprops=dict(arrowstyle="->", color=COL_TEAL, lw=1.2))

    ax.set_xticks(xv)
    ax.set_xticklabels(v_labels, fontsize=12.2)
    ax.set_yticks([0.10, 0.14, 0.18, 0.22, 0.26])
    ax.set_yticklabels(["0.10", "0.14", "0.18", "0.22", "0.26"], fontsize=12.2)
    ax.set_xlim(-0.25, 3.82)
    ax.set_ylim(0.09, 0.285)
    ax.set_ylabel("CV AP (3,527 Common Days)", fontsize=12.4)
    ax.set_title("(a) Controlled Pipeline Ablation", fontsize=13.8, fontweight="bold", loc="left", pad=7)
    ax.legend(loc="lower right", fontsize=12.2, framealpha=0.96, edgecolor=CHILL_BROWN)

    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2, "y")

    m_order = ["Pers.", "LR", "GRU", "XGB", "HRRR"]
    csi_p90 = [0.000, 0.222, 0.273, 0.200, 0.324]
    csi_p75 = [
        float(p75.loc["persistence", "csi"]),
        float(p75.loc["logistic_regression", "csi"]),
        float(p75.loc["gru", "csi"]),
        float(p75.loc["xgboost", "csi"]),
        float(p75.loc["hrrr", "csi"]),
    ]

    xm = np.arange(len(m_order))
    w = 0.36
    b1 = ax2.bar(xm - w / 2 - 0.02, csi_p90, width=w, color=COL_CORAL, alpha=0.88, edgecolor=TEXT_DARK, lw=0.8,
                 label="p90 ≥23.4 mm", zorder=3)
    b2 = ax2.bar(xm + w / 2 + 0.02, csi_p75, width=w, color=COL_TEAL, edgecolor=TEXT_DARK, lw=0.8,
                 label="p75 ≥14.2 mm", zorder=3)

    for b in b1:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2 - 0.03, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=12.2, color=COL_CORAL, fontweight="bold")
    for b in b2:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2 + 0.03, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=12.2, color=COL_TEAL, fontweight="bold")

    ax2.annotate("p75: XGB ≈ HRRR\n(33/46 vs 32/46)",
                 xy=(3 + w / 2, 0.425), xytext=(1.12, 0.465),
                 fontsize=12.2, fontweight="bold", color=TEXT_DARK, ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=COL_AMBER, lw=1.0),
                 arrowprops=dict(arrowstyle="->", color=COL_AMBER, lw=1.2))

    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_order, fontsize=12.2)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax2.set_yticklabels(["0.0", "0.2", "0.4", "0.6"], fontsize=12.2)
    ax2.set_ylim(0, 0.71)
    ax2.set_ylabel("Test CSI", fontsize=12.4)
    ax2.set_title("(b) Moderate vs Extreme Threshold", fontsize=13.8, fontweight="bold", loc="left", pad=7)
    ax2.legend(loc="upper left", ncol=2, columnspacing=0.8, fontsize=12.2, framealpha=0.96, edgecolor=CHILL_BROWN)

    out = FIG_DIR / "fig3_ablation_p75_sensitivity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4() -> Path:
    """Figure 4: Meteorological Storm Case Studies + Model-Generated VAE & GAT Diagnostics."""
    daily = pd.read_csv(CASE_DIR / "test_predictions_daily.csv", parse_dates=["date"], index_col="date")
    vae_df = pd.read_csv(CASE_DIR / "vae_latent_test.csv", parse_dates=["date"], index_col="date")
    gat_df = pd.read_csv(CASE_DIR / "gat_attention_weights.csv", parse_dates=["date"], index_col="date")

    fig = plt.figure(figsize=(10.5, 4.95), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.04, 1.0],
                  hspace=0.56, wspace=0.25, left=0.075, right=0.985, top=0.92, bottom=0.10)

    ax_top = fig.add_subplot(gs[0, :])
    style_ax(ax_top, "y")

    cases = [
        ("2025-11-13", "11/13/25\nDry-Onset AR"),
        ("2021-01-27", "01/27/21\nBomb Cyclone"),
        ("2022-12-31", "12/31/22\nNYE Flood"),
        ("2022-12-03", "12/03/22\nLate Front"),
        ("2023-01-08", "01/08/23\nSplit Gale (FA)"),
    ]
    xc = np.arange(len(cases))
    w = 0.27

    obs_vals = [float(daily.loc[d, "KSAC_prcp"]) for d, _ in cases]
    hrrr_vals = [float(daily.loc[d, "hrrr_prcp"]) for d, _ in cases]
    prior_vals = [float(daily.loc[d, "KSAC_prcp_lag1"]) for d, _ in cases]

    ax_top.bar(xc - w, prior_vals, width=w, color=COL_SLATE, alpha=0.68, edgecolor=TEXT_DARK, lw=0.7,
               label="Prior Rain")
    ax_top.bar(xc, obs_vals, width=w, color=COL_CORAL, edgecolor=TEXT_DARK, lw=0.8,
               label="Observed")
    ax_top.bar(xc + w, hrrr_vals, width=w, color=COL_AMBER, edgecolor=TEXT_DARK, lw=0.8,
               label="HRRR")
    ax_top.axhline(23.4, color=TEXT_DARK, linestyle="--", lw=1.2, label="23.4 mm")

    for i, (dt, _) in enumerate(cases):
        r = daily.loc[dt]
        status = "HIT" if r["gru_cv_heavy"] and r["heavy_rain_p90"] else ("FA" if r["gru_cv_heavy"] else "MISS")
        p_str = f"GRU={r['gru_cv_prob']:.2f} {status}\nv={r['KSFO_wind_v_late_lag1']:+.0f}"
        ymax = max(obs_vals[i], hrrr_vals[i], prior_vals[i], 27.0)
        ax_top.text(xc[i], ymax + 6.0, p_str, ha="center", va="bottom", fontsize=12.2, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=CHILL_BROWN, lw=0.75, alpha=0.96))

    ax_top.set_xticks(xc)
    ax_top.set_xticklabels([c[1] for c in cases], fontsize=12.4)
    ax_top.set_yticks([0, 40, 80, 120])
    ax_top.set_yticklabels(["0", "40", "80", "120"], fontsize=12.4)
    ax_top.set_ylim(0, 154)
    ax_top.set_ylabel("Rain (mm)", fontsize=12.5)
    ax_top.set_title("(a) Five Test Storm Regimes vs Pre-Midnight KSFO Winds",
                     fontsize=13.8, fontweight="bold", loc="left", pad=6)
    ax_top.legend(loc="upper right", ncol=4, fontsize=12.4, framealpha=0.96, edgecolor=CHILL_BROWN)

    ax_bl = fig.add_subplot(gs[1, 0])
    style_ax(ax_bl, "both")

    dry = vae_df[vae_df["KSAC_prcp"] < 1.0]
    mod = vae_df[(vae_df["KSAC_prcp"] >= 1.0) & (vae_df["heavy_rain"] == 0)]
    hvy = vae_df[vae_df["heavy_rain"] == 1]

    ax_bl.scatter(dry["pc1"], dry["pc2"], s=14, c="#CBD5E1", alpha=0.55, label=f"Dry ({len(dry)})", zorder=2)
    ax_bl.scatter(mod["pc1"], mod["pc2"], s=24, c=COL_BLUE, alpha=0.68, label=f"Mod ({len(mod)})", zorder=3)
    ax_bl.scatter(hvy["pc1"], hvy["pc2"], s=72, c=COL_CORAL, edgecolors=TEXT_DARK, linewidths=0.8,
                  marker="*", label=f"Heavy ({len(hvy)})", zorder=4)

    ax_bl.set_xlim(-8.3, 3.2)
    ax_bl.set_ylim(-2.5, 3.6)
    ax_bl.set_xticks([-8, -4, 0, 2])
    ax_bl.set_xticklabels(["-8", "-4", "0", "2"], fontsize=12.4)
    ax_bl.set_yticks([-2, 0, 2])
    ax_bl.set_yticklabels(["-2", "0", "2"], fontsize=12.4)
    ax_bl.set_xlabel("Latent PC1 (75.6% Var.)", fontsize=12.5)
    ax_bl.set_ylabel("PC2 (12%)", fontsize=12.5)
    ax_bl.set_title("(b) VAE Latent Space (Test)", fontsize=13.8, fontweight="bold", loc="left", pad=6)
    ax_bl.legend(loc="upper left", ncol=3, columnspacing=0.6, handletextpad=0.25,
                 fontsize=12.4, framealpha=0.96, edgecolor=CHILL_BROWN)

    ax_br = fig.add_subplot(gs[1, 1])
    style_ax(ax_br, "x")

    st_cols = ["attn_from_KSFO", "attn_from_KSAC", "attn_from_KSCK", "attn_from_KSJC", "attn_from_KSMX"]
    st_lbls = ["KSFO", "KSAC", "KSCK", "KSJC", "KSMX"]
    means = gat_df.groupby("heavy_rain")[st_cols].mean()

    ys = np.arange(len(st_cols))[::-1] * 1.50
    h = 0.44
    ax_br.barh(ys + 0.26, means.loc[0].values * 100, height=h, color=COL_SLATE, alpha=0.82, edgecolor=TEXT_DARK, lw=0.7,
               label="Non-Heavy")
    ax_br.barh(ys - 0.26, means.loc[1].values * 100, height=h, color=COL_PURPLE, edgecolor=TEXT_DARK, lw=0.7,
               label="Heavy AR")

    for idx, y in enumerate(ys):
        v0 = means.loc[0].values[idx] * 100
        v1 = means.loc[1].values[idx] * 100
        ax_br.text(v0 + 1.5, y + 0.26, f"{v0:.1f}%", va="center", fontsize=12.2, color=TEXT_MUTED)
        ax_br.text(v1 + 1.5, y - 0.26, f"{v1:.1f}%", va="center", fontsize=12.2, color=COL_PURPLE, fontweight="bold")

    ax_br.set_ylim(-0.75, 6.75)
    ax_br.set_yticks(ys)
    ax_br.set_yticklabels(st_lbls, fontsize=12.4)
    ax_br.set_xticks([0, 25, 50, 75, 100])
    ax_br.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=12.4)
    ax_br.set_xlim(0, 106)
    ax_br.set_xlabel("GAT Attention to KSAC (%)", fontsize=12.5)
    ax_br.set_title("(c) GAT Spatial Routing", fontsize=13.8, fontweight="bold", loc="left", pad=6)
    ax_br.legend(loc="lower right", fontsize=12.4, framealpha=0.96, edgecolor=CHILL_BROWN)

    out = FIG_DIR / "fig4_storm_cases_model_internals.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (
        make_fig1,
        make_fig2,
        make_fig3,
        make_fig4,
    ):
        p = fn()
        print(f"Generated {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
