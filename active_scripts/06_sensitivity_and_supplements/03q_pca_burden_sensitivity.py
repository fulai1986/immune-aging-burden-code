#!/usr/bin/env python3
"""PCA burden sensitivity analysis for final immune-aging burden."""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


AGING = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
TAB_DIR = AGING / "tables"
FIG_DIR = AGING / "figures"
REPORT_DIR = AGING / "reports"

ONEK1K = TAB_DIR / "donor_global_final_immune_aging_burden.tsv"
ALLEN = TAB_DIR / "part4c_allen_global_burden_model_predictions.tsv"

OUT_TABLE = TAB_DIR / "pca_burden_sensitivity_summary.tsv"
OUT_DONOR = TAB_DIR / "pca_burden_sensitivity_donor_scores.tsv"
OUT_LOADINGS = TAB_DIR / "pca_burden_sensitivity_loadings.tsv"
OUT_FIG = FIG_DIR / "pca_burden_sensitivity.png"
OUT_FIG_PDF = FIG_DIR / "pca_burden_sensitivity.pdf"
OUT_REPORT = REPORT_DIR / "PART3Q_PCA_BURDEN_SENSITIVITY.md"


FINAL_FEATURES = [
    "composition_core_naive_CD4_loss",
    "composition_core_naive_CD8_loss",
    "composition_core_NK_expansion",
    "composition_core_B_loss",
    "composition_core_Mono_expansion",
    "cytotoxic_CD8_burden",
    "naive_CD8_loss_state",
    "cell_cycle_CD8",
    "cytotoxic_NK_burden",
    "senescence_SASP_CD8",
    "B_aging_burden",
]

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

FEATURE_GROUP = {
    **{f: "composition" for f in FINAL_FEATURES[:5]},
    **{f: "state_pathway" for f in FINAL_FEATURES[5:]},
}


def zscore_from_train(x: np.ndarray, mean: float, sd: float) -> np.ndarray:
    return (x - mean) / sd


def metrics(df: pd.DataFrame, score_col: str, mean_col: str) -> dict[str, float]:
    use = df[["age", mean_col, score_col]].dropna()
    age = use["age"].to_numpy(float)
    mean_burden = use[mean_col].to_numpy(float)
    score = use[score_col].to_numpy(float)
    slope, intercept, r_age, p_age, _ = stats.linregress(age, score)
    r_mean, p_mean = stats.pearsonr(mean_burden, score)
    rho_mean, sp_mean = stats.spearmanr(mean_burden, score)
    return {
        "n": len(use),
        "pc1_age_beta_per_decade": slope * 10,
        "pc1_age_p": p_age,
        "pc1_age_pearson_r": r_age,
        "mean_vs_pc1_pearson_r": r_mean,
        "mean_vs_pc1_pearson_p": p_mean,
        "mean_vs_pc1_spearman_rho": rho_mean,
        "mean_vs_pc1_spearman_p": sp_mean,
    }


def panel_label(ax: plt.Axes, label: str, x: float = -0.12) -> None:
    ax.text(x, 1.08, label, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top", ha="left")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    onek = pd.read_csv(ONEK1K, sep="\t")
    allen = pd.read_csv(ALLEN, sep="\t")

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=3, random_state=1)),
        ]
    )
    pipe.fit(onek[FINAL_FEATURES])
    pc_onek = pipe.transform(onek[FINAL_FEATURES])
    pc_allen = pipe.transform(allen[FINAL_FEATURES])

    # Align PC1 so higher values indicate older immune state.
    if stats.pearsonr(onek["age"].to_numpy(float), pc_onek[:, 0]).statistic < 0:
        pc_onek[:, 0] *= -1
        pc_allen[:, 0] *= -1
        sign = -1
    else:
        sign = 1

    pc1_mean = np.nanmean(pc_onek[:, 0])
    pc1_sd = np.nanstd(pc_onek[:, 0], ddof=0)
    onek["pca_burden_pc1"] = zscore_from_train(pc_onek[:, 0], pc1_mean, pc1_sd)
    allen["pca_burden_pc1"] = zscore_from_train(pc_allen[:, 0], pc1_mean, pc1_sd)

    summary = []
    for cohort, df in [("OneK1K", onek), ("Allen", allen)]:
        row = {"cohort": cohort, **metrics(df, "pca_burden_pc1", "global_final_immune_aging_burden")}
        summary.append(row)
    summary_df = pd.DataFrame(summary)
    summary_df["pc1_explained_variance_ratio_onek1k"] = pipe.named_steps["pca"].explained_variance_ratio_[0]
    summary_df.to_csv(OUT_TABLE, sep="\t", index=False)

    donor_scores = pd.concat(
        [
            onek[["donor_id", "age", "sex", "global_final_immune_aging_burden", "pca_burden_pc1"]].assign(cohort="OneK1K").rename(columns={"donor_id": "sample_or_donor_id"}),
            allen[["sample_id", "age", "sex", "global_final_immune_aging_burden", "pca_burden_pc1"]].assign(cohort="Allen").rename(columns={"sample_id": "sample_or_donor_id"}),
        ],
        ignore_index=True,
    )
    donor_scores.to_csv(OUT_DONOR, sep="\t", index=False)

    loadings = pd.DataFrame(
        {
            "feature": FINAL_FEATURES,
            "label": [FEATURE_LABELS[f] for f in FINAL_FEATURES],
            "feature_group": [FEATURE_GROUP[f] for f in FINAL_FEATURES],
            "pc1_loading": pipe.named_steps["pca"].components_[0] * sign,
            "pc2_loading": pipe.named_steps["pca"].components_[1],
            "pc3_loading": pipe.named_steps["pca"].components_[2],
        }
    ).sort_values("pc1_loading", ascending=True)
    loadings.to_csv(OUT_LOADINGS, sep="\t", index=False)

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
    fig = plt.figure(figsize=(11.8, 3.6))
    gs = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.86, bottom=0.20, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    colors = {"OneK1K": "#4C78A8", "Allen": "#E0762F"}
    for cohort, df in [("OneK1K", onek), ("Allen", allen)]:
        ax_a.scatter(df["global_final_immune_aging_burden"], df["pca_burden_pc1"], s=12 if cohort == "OneK1K" else 18, alpha=0.32 if cohort == "OneK1K" else 0.56, color=colors[cohort], linewidths=0, rasterized=True, label=cohort)
    row1 = summary_df[summary_df["cohort"] == "OneK1K"].iloc[0]
    row2 = summary_df[summary_df["cohort"] == "Allen"].iloc[0]
    ax_a.text(0.04, 0.96, f"OneK1K r={row1['mean_vs_pc1_pearson_r']:.2f}\nAllen r={row2['mean_vs_pc1_pearson_r']:.2f}", transform=ax_a.transAxes, va="top", fontsize=7.8)
    ax_a.set_xlabel("Mean global burden")
    ax_a.set_ylabel("PCA burden PC1")
    ax_a.set_title("Mean burden vs PCA burden", loc="left", fontsize=11.8, fontweight="bold")
    ax_a.legend(frameon=False, fontsize=7.0, loc="lower right")
    ax_a.spines[["top", "right"]].set_visible(False)

    for cohort, df in [("OneK1K", onek), ("Allen", allen)]:
        ax_b.scatter(df["age"], df["pca_burden_pc1"], s=12 if cohort == "OneK1K" else 18, alpha=0.28 if cohort == "OneK1K" else 0.56, color=colors[cohort], linewidths=0, rasterized=True, label=cohort)
        slope, intercept, *_ = stats.linregress(df["age"], df["pca_burden_pc1"])
        xs = np.linspace(df["age"].min(), df["age"].max(), 120)
        ax_b.plot(xs, intercept + slope * xs, color=colors[cohort], lw=1.5)
    ax_b.text(0.04, 0.96, f"OneK1K beta/10y={row1['pc1_age_beta_per_decade']:.2f}\nAllen beta/10y={row2['pc1_age_beta_per_decade']:.2f}", transform=ax_b.transAxes, va="top", fontsize=7.8)
    ax_b.set_xlabel("Chronological age")
    ax_b.set_ylabel("PCA burden PC1")
    ax_b.set_title("PCA burden increases with age", loc="left", fontsize=11.8, fontweight="bold")
    ax_b.spines[["top", "right"]].set_visible(False)

    y = np.arange(len(loadings))
    bar_colors = loadings["feature_group"].map({"composition": "#2F6DB5", "state_pathway": "#C83E52"})
    ax_c.barh(y, loadings["pc1_loading"], color=bar_colors, height=0.68)
    ax_c.axvline(0, color="#666666", lw=0.9)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(loadings["label"], fontsize=7.0)
    ax_c.set_xlabel("PC1 loading")
    ax_c.set_title(f"PC1 loadings ({pipe.named_steps['pca'].explained_variance_ratio_[0] * 100:.1f}% variance)", loc="left", fontsize=11.8, fontweight="bold")
    ax_c.spines[["top", "right"]].set_visible(False)

    for label, ax in zip("ABC", [ax_a, ax_b, ax_c]):
        panel_label(ax, label)
    fig.savefig(OUT_FIG, dpi=450)
    fig.savefig(OUT_FIG_PDF)
    plt.close(fig)

    report = f"""# PCA Burden Sensitivity

Date: 2026-06-08

PCA was fit on OneK1K final 11 direction-aligned burden features. PC1 was oriented so higher PC1 scores indicate older immune state, then the fixed OneK1K imputer/scaler/PCA transform was applied to Allen.

## Key Results

- PC1 explained variance in OneK1K: {pipe.named_steps['pca'].explained_variance_ratio_[0] * 100:.1f}%.
- OneK1K mean burden vs PCA burden correlation: r = {row1['mean_vs_pc1_pearson_r']:.3f}, Spearman rho = {row1['mean_vs_pc1_spearman_rho']:.3f}.
- Allen mean burden vs transferred PCA burden correlation: r = {row2['mean_vs_pc1_pearson_r']:.3f}, Spearman rho = {row2['mean_vs_pc1_spearman_rho']:.3f}.
- OneK1K PCA burden age effect: beta/10y = {row1['pc1_age_beta_per_decade']:.3f}, P = {row1['pc1_age_p']:.3g}.
- Allen PCA burden age effect: beta/10y = {row2['pc1_age_beta_per_decade']:.3f}, P = {row2['pc1_age_p']:.3g}.

## Interpretation

PCA burden is a sensitivity analysis for the unweighted mean global burden. High correlation between the two supports the robustness of the simpler interpretable mean-burden definition.

## Outputs

- `{OUT_TABLE}`
- `{OUT_DONOR}`
- `{OUT_LOADINGS}`
- `{OUT_FIG}`
"""
    OUT_REPORT.write_text(report)
    print(summary_df.to_string(index=False))
    print(f"Wrote {OUT_FIG}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
