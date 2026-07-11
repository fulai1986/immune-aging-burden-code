#!/usr/bin/env python3
"""Figure 4: external validation of the immune-age model."""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess


AGING = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
TAB_DIR = AGING / "tables"
FIG_DIR = AGING / "figures"

ONEK1K = TAB_DIR / "donor_final_immune_aging_summary.tsv"
ALLEN = TAB_DIR / "part4c_allen_global_burden_model_predictions.tsv"
TRANSFER_PERF = TAB_DIR / "part4c_allen_model_transfer_performance.tsv"
PERF_BOOT = TAB_DIR / "part4f_rf_internal_external_performance_bootstrap.tsv"
PERF_DIFF = TAB_DIR / "part4f_rf_internal_external_performance_difference.tsv"
SHAP_IMPORTANCE = TAB_DIR / "part4d_random_forest_shap_feature_importance.tsv"
ALLEN_SHAP_VALUES = TAB_DIR / "part4d_allen_random_forest_shap_values.tsv"
ALLEN_GLOBAL_ASSOC = TAB_DIR / "part4c_allen_global_burden_age_association.tsv"

OUT_PNG = FIG_DIR / "figure4_external_validation_summary.png"
OUT_PDF = FIG_DIR / "figure4_external_validation_summary.pdf"
OUT_TABLE = TAB_DIR / "figure4_external_validation_summary_metrics.tsv"


FEATURE_LABELS = {
    "composition_core_naive_CD4_loss": "Naive CD4 loss",
    "composition_core_naive_CD8_loss": "Naive CD8 loss",
    "composition_core_NK_expansion": "NK expansion",
    "composition_core_B_loss": "B loss",
    "composition_core_Mono_expansion": "Mono expansion",
    "cytotoxic_CD8_burden": "CD8 cytotoxicity",
    "naive_CD8_loss_state": "Naive CD8 state loss",
    "cell_cycle_CD8": "CD8 cell cycle",
    "cytotoxic_NK_burden": "NK cytotoxicity",
    "senescence_SASP_CD8": "CD8 SASP",
    "B_aging_burden": "B aging",
}

GROUP_COLORS = {
    "OneK1K": "#4C78A8",
    "Allen": "#E0762F",
    "composition": "#2F6DB5",
    "state_pathway": "#C83E52",
    "low": "#2F6DB5",
    "middle": "#B8B8B8",
    "high": "#E0762F",
}


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-99:
        return "<1e-99"
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}".rstrip("0").rstrip(".")


def panel_label(ax: plt.Axes, label: str, x: float = -0.12) -> None:
    ax.text(x, 1.08, label, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top", ha="left")


def linear_fit_ci(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, fill: str, n_boot: int = 1000) -> None:
    slope, intercept, _, _, _ = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 180)
    rng = np.random.default_rng(20260607)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        b_slope, b_intercept, _, _, _ = stats.linregress(x[idx], y[idx])
        boot.append(b_intercept + b_slope * xs)
    ci = np.nanpercentile(np.vstack(boot), [2.5, 97.5], axis=0)
    ax.fill_between(xs, ci[0], ci[1], color=fill, alpha=0.32, linewidth=0)
    ax.plot(xs, intercept + slope * xs, color=color, lw=1.8)


def plot_external_global_burden_by_sex(ax: plt.Axes, allen: pd.DataFrame, assoc: pd.DataFrame) -> None:
    d = allen.dropna(subset=["age", "sex", "global_final_immune_aging_burden"]).copy()
    sex_colors = {"Female": "#DFA2A0", "Male": "#8EB6D8", "female": "#DFA2A0", "male": "#8EB6D8"}
    line_colors = {"Female": "#B94C45", "Male": "#2F6DB5", "female": "#B94C45", "male": "#2F6DB5"}
    for sex in ["Female", "Male", "female", "male"]:
        use = d[d["sex"] == sex].sort_values("age")
        if use.empty:
            continue
        ax.scatter(
            use["age"],
            use["global_final_immune_aging_burden"],
            s=12,
            alpha=0.26,
            color=sex_colors[sex],
            linewidths=0,
            rasterized=True,
            label=sex.capitalize(),
        )
        sm = lowess(
            use["global_final_immune_aging_burden"].to_numpy(float),
            use["age"].to_numpy(float),
            frac=0.48,
            it=1,
            return_sorted=True,
        )
        ax.plot(sm[:, 0], sm[:, 1], color=line_colors[sex], lw=1.8)
    row = assoc[assoc["feature"] == "global_final_immune_aging_burden"].iloc[0]
    rho = stats.spearmanr(d["age"], d["global_final_immune_aging_burden"], nan_policy="omit")
    ax.text(
        0.04,
        0.96,
        f"beta/10y = {row['age_beta_per_decade']:.3f}\nFDR = {fmt_p(row['age_fdr'])}\nSpearman rho = {rho.statistic:.2f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.7,
    )
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Global immune aging burden")
    ax.set_title("Allen global burden across age", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    handles, labels = ax.get_legend_handles_labels()
    keep = []
    seen = set()
    for handle, label in zip(handles, labels):
        if label not in seen:
            keep.append((handle, label))
            seen.add(label)
    ax.legend([h for h, _ in keep], [l for _, l in keep], frameon=False, fontsize=7.2, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)


def plot_external_prediction(ax: plt.Axes, allen: pd.DataFrame, perf: pd.DataFrame) -> None:
    d = allen.dropna(subset=["age", "predicted_immune_age_random_forest"]).copy()
    x = d["age"].to_numpy(float)
    y = d["predicted_immune_age_random_forest"].to_numpy(float)
    ax.scatter(x, y, s=18, alpha=0.62, color=GROUP_COLORS["Allen"], linewidths=0, rasterized=True)
    linear_fit_ci(ax, x, y, color="#9A3E00", fill="#F2B27B")
    row = perf.query("model == 'random_forest'").iloc[0]
    ax.text(
        0.04,
        0.96,
        f"r = {row['pearson_r']:.2f}\nR2 = {row['r2']:.2f}\nMAE = {row['mae']:.1f} y\nRMSE = {row['rmse']:.1f} y",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
    )
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Predicted immune age (years)")
    ax.set_title("RF prediction in Allen validation", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    ax.spines[["top", "right"]].set_visible(False)


def plot_performance_table(ax: plt.Axes, boot: pd.DataFrame, diff: pd.DataFrame) -> None:
    ax.axis("off")
    ax.set_title("Internal vs external RF performance", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    metrics = [("pearson_r", "r"), ("r2", "R2"), ("mae", "MAE"), ("rmse", "RMSE")]
    cohorts = [("OneK1K_all", "OneK1K\nall ages"), ("Allen_40_89", "Allen\nexternal")]
    left, top = 0.02, 0.78
    col_x = [left, 0.30, 0.55, 0.79]
    headers = ["Metric", cohorts[0][1], cohorts[1][1], "P diff."]
    for x, h in zip(col_x, headers):
        ax.text(x, top + 0.10, h, transform=ax.transAxes, fontsize=7.8, fontweight="bold", ha="left", va="center")
    row_h = 0.18
    for i, (metric, label) in enumerate(metrics):
        y = top - i * row_h
        ax.add_patch(
            FancyBboxPatch(
                (0.015, y - 0.065),
                0.95,
                0.105,
                boxstyle="round,pad=0.008,rounding_size=0.018",
                facecolor="#F7F7F7" if i % 2 else "#FFFFFF",
                edgecolor="none",
                transform=ax.transAxes,
            )
        )
        ax.text(col_x[0], y, label, transform=ax.transAxes, ha="left", va="center", fontsize=8.2, fontweight="bold")
        for cx, (cohort, _) in zip(col_x[1:3], cohorts):
            row = boot[(boot["cohort"] == cohort) & (boot["metric"] == metric)].iloc[0]
            decimals = 2 if metric in {"pearson_r", "r2"} else 1
            txt = f"{row['estimate']:.{decimals}f}\n[{row['ci_low']:.{decimals}f}, {row['ci_high']:.{decimals}f}]"
            ax.text(cx, y, txt, transform=ax.transAxes, ha="left", va="center", fontsize=7.6, linespacing=1.15)
        drow = diff[(diff["comparison"] == "Allen_40_89_minus_OneK1K_all") & (diff["metric"] == metric)]
        p_txt = fmt_p(float(drow["bootstrap_p"].iloc[0])) if len(drow) else "NA"
        ax.text(col_x[3], y, p_txt, transform=ax.transAxes, ha="left", va="center", fontsize=7.8)
    ax.text(0.02, 0.04, "Values show estimate [bootstrap 95% CI].", transform=ax.transAxes, fontsize=7.4, color="#555555")


def plot_acceleration_distribution(ax: plt.Axes, allen: pd.DataFrame) -> tuple[float, float]:
    vals = allen["immune_age_acceleration_random_forest"].dropna().to_numpy(float)
    q20, q80 = np.quantile(vals, [0.20, 0.80])
    low = vals <= q20
    high = vals >= q80
    middle = ~(low | high)
    bins = np.linspace(vals.min(), vals.max(), 30)
    ax.hist(vals[middle], bins=bins, color=GROUP_COLORS["middle"], edgecolor="white", linewidth=0.55, alpha=0.72, label="Middle 60%")
    ax.hist(vals[low], bins=bins, color=GROUP_COLORS["low"], edgecolor="white", linewidth=0.55, alpha=0.88, label="Low 20%")
    ax.hist(vals[high], bins=bins, color=GROUP_COLORS["high"], edgecolor="white", linewidth=0.55, alpha=0.88, label="High 20%")
    ax.axvline(0, color="#555555", lw=1.0, ls=(0, (4, 4)))
    ax.axvline(q20, color=GROUP_COLORS["low"], lw=1.1, ls=(0, (2, 3)))
    ax.axvline(q80, color=GROUP_COLORS["high"], lw=1.1, ls=(0, (2, 3)))
    ymax = ax.get_ylim()[1]
    ax.text(q20, ymax * 0.94, f"{q20:.1f} y", color=GROUP_COLORS["low"], ha="right", va="top", fontsize=7.2)
    ax.text(q80, ymax * 0.94, f"{q80:.1f} y", color=GROUP_COLORS["high"], ha="left", va="top", fontsize=7.2)
    ax.text(0.04, 0.96, f"Low n = {low.sum()}\nHigh n = {high.sum()}", transform=ax.transAxes, va="top", ha="left", fontsize=7.8)
    ax.set_xlabel("RF immune age acceleration (years)")
    ax.set_ylabel("Donors")
    ax.set_title("External immune age acceleration", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper right", fontsize=7.0, handlelength=1.0)
    ax.spines[["top", "right"]].set_visible(False)
    return float(q20), float(q80)


def plot_allen_shap(ax_bar: plt.Axes, ax_swarm: plt.Axes, shap: pd.DataFrame, allen: pd.DataFrame, shap_values: pd.DataFrame) -> None:
    d = shap[shap["cohort"] == "Allen"].copy()
    d["label"] = d["feature"].map(FEATURE_LABELS).fillna(d["label"])
    d = d.sort_values("mean_abs_shap_years", ascending=True)
    y = np.arange(len(d))
    colors = d["feature_group"].map({"composition": GROUP_COLORS["composition"], "state_pathway": GROUP_COLORS["state_pathway"]}).fillna("#777777")
    ax_bar.barh(y, d["mean_abs_shap_years"], color=colors, height=0.68)
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(d["label"], fontsize=7.0)
    ax_bar.set_xlabel("Mean |SHAP| (years)")
    ax_bar.set_title("Allen RF SHAP explanation", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=7, markerfacecolor=GROUP_COLORS["composition"], markeredgecolor="none", label="Composition"),
        plt.Line2D([0], [0], marker="s", linestyle="", markersize=7, markerfacecolor=GROUP_COLORS["state_pathway"], markeredgecolor="none", label="State/pathway"),
    ]
    ax_bar.legend(handles=handles, frameon=False, loc="lower right", fontsize=6.8)
    ax_bar.spines[["top", "right"]].set_visible(False)

    features = d["feature"].tolist()
    merged = allen[["sample_id"] + features].merge(shap_values[["sample_id"] + [f"shap_{f}" for f in features]], on="sample_id", how="inner")
    rng = np.random.default_rng(20260607)
    last_scatter = None
    for i, feature in enumerate(features):
        vals = merged[f"shap_{feature}"].to_numpy(float)
        feat = merged[feature].to_numpy(float)
        if np.nanmax(feat) > np.nanmin(feat):
            feat_color = (feat - np.nanmin(feat)) / (np.nanmax(feat) - np.nanmin(feat))
        else:
            feat_color = np.zeros_like(feat)
        jitter = rng.normal(0, 0.075, len(vals))
        last_scatter = ax_swarm.scatter(vals, np.full(len(vals), i) + jitter, c=feat_color, cmap="viridis", s=8.0, alpha=0.62, linewidths=0, rasterized=True)
    ax_swarm.axvline(0, color="#666666", lw=0.9, ls=(0, (3, 3)))
    ax_swarm.set_yticks(y)
    ax_swarm.set_yticklabels([])
    ax_swarm.tick_params(axis="y", length=0)
    ax_swarm.set_xlabel("SHAP value (years)")
    ax_swarm.spines[["top", "right"]].set_visible(False)
    if last_scatter is not None:
        cbar = plt.colorbar(last_scatter, ax=ax_swarm, fraction=0.045, pad=0.02)
        cbar.set_label("Feature value", fontsize=6.8)
        cbar.ax.tick_params(labelsize=6.5, length=2)


def plot_shap_concordance(ax: plt.Axes, shap: pd.DataFrame) -> None:
    wide = shap.pivot(index="feature", columns="cohort", values="mean_abs_shap_years").dropna().reset_index()
    meta = shap[["feature", "label", "feature_group"]].drop_duplicates("feature")
    wide = wide.merge(meta, on="feature", how="left")
    colors = wide["feature_group"].map({"composition": GROUP_COLORS["composition"], "state_pathway": GROUP_COLORS["state_pathway"]}).fillna("#777777")
    ax.scatter(wide["OneK1K"], wide["Allen"], s=42, color=colors, edgecolor="white", linewidth=0.7, alpha=0.92)
    x = wide["OneK1K"].to_numpy(float)
    y = wide["Allen"].to_numpy(float)
    linear_fit_ci(ax, x, y, color="#222222", fill="#D5D5D5", n_boot=1000)
    r, p = stats.pearsonr(x, y)
    rho, sp = stats.spearmanr(x, y)
    top = wide.sort_values("Allen", ascending=False).head(4)
    for _, row in top.iterrows():
        ax.text(row["OneK1K"] + 0.05, row["Allen"] + 0.05, FEATURE_LABELS.get(row["feature"], row["label"]), fontsize=6.7)
    ax.set_xlim(0, max(wide["OneK1K"].max() * 1.22, 4.0))
    ax.set_ylim(0, max(wide["Allen"].max() * 1.14, 5.2))
    ax.text(0.04, 0.96, f"r = {r:.2f}\nSpearman rho = {rho:.2f}", transform=ax.transAxes, va="top", ha="left", fontsize=7.8)
    ax.set_xlabel("OneK1K mean |SHAP| (years)")
    ax.set_ylabel("Allen mean |SHAP| (years)")
    ax.set_title("SHAP importance concordance", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    onek1k = pd.read_csv(ONEK1K, sep="\t")
    allen = pd.read_csv(ALLEN, sep="\t")
    transfer_perf = pd.read_csv(TRANSFER_PERF, sep="\t")
    perf_boot = pd.read_csv(PERF_BOOT, sep="\t")
    perf_diff = pd.read_csv(PERF_DIFF, sep="\t")
    shap = pd.read_csv(SHAP_IMPORTANCE, sep="\t")
    allen_shap_values = pd.read_csv(ALLEN_SHAP_VALUES, sep="\t")
    allen_global_assoc = pd.read_csv(ALLEN_GLOBAL_ASSOC, sep="\t")

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.3,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(13.8, 8.8))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=0.94, bottom=0.08, wspace=0.50, hspace=0.45)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])
    gs_e = gs[1, 1].subgridspec(1, 2, width_ratios=[0.92, 1.12], wspace=0.09)
    ax_e_bar = fig.add_subplot(gs_e[0, 0])
    ax_e_swarm = fig.add_subplot(gs_e[0, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    plot_external_global_burden_by_sex(ax_a, allen, allen_global_assoc)
    plot_external_prediction(ax_b, allen, transfer_perf)
    plot_performance_table(ax_c, perf_boot, perf_diff)
    q20, q80 = plot_acceleration_distribution(ax_d, allen)
    plot_allen_shap(ax_e_bar, ax_e_swarm, shap, allen, allen_shap_values)
    plot_shap_concordance(ax_f, shap)

    for label, ax in zip("ABCD", [ax_a, ax_b, ax_c, ax_d]):
        panel_label(ax, label)
    panel_label(ax_e_bar, "E", x=-0.23)
    panel_label(ax_f, "F")

    fig.savefig(OUT_PNG, dpi=450)
    fig.savefig(OUT_PDF)
    plt.close(fig)

    out = transfer_perf.copy()
    out["allen_acceleration_q20"] = q20
    out["allen_acceleration_q80"] = q80
    out.to_csv(OUT_TABLE, sep="\t", index=False)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_TABLE}")


if __name__ == "__main__":
    main()
