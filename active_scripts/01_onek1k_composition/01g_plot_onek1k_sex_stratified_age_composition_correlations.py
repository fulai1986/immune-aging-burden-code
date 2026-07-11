#!/usr/bin/env python3
"""Supplementary Figure 1: sex-stratified age correlations in OneK1K composition."""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess


AGING = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
TAB_DIR = AGING / "tables"
FIG_DIR = AGING / "figures"
REPORT_DIR = AGING / "reports"

SOURCE = TAB_DIR / "composition_burden_raw_source_features.tsv"
LINEAGE = TAB_DIR / "donor_broad_lineage_fractions.tsv"
OUT_TABLE = TAB_DIR / "figureS1_onek1k_sex_stratified_age_composition_correlations.tsv"
OUT_PNG = FIG_DIR / "figureS1_onek1k_sex_stratified_age_composition_correlations.png"
OUT_PDF = FIG_DIR / "figureS1_onek1k_sex_stratified_age_composition_correlations.pdf"
OUT_REPORT = REPORT_DIR / "FIGURE1_SUPPLEMENT_SEX_STRATIFIED_AGE_CORRELATIONS.md"


FEATURES = [
    {"raw": "naive_CD4_within_CD4_T", "label": "Naive CD4 / CD4 T", "color": "#2F6DB5"},
    {"raw": "naive_CD8_within_CD8_T", "label": "Naive CD8 / CD8 T", "color": "#E0762F"},
    {"raw": "NK_fraction", "label": "NK / PBMC", "color": "#188A6A"},
    {"raw": "B_fraction", "label": "B cell / PBMC", "color": "#7A65B8"},
    {"raw": "Mono_fraction", "label": "Monocyte / PBMC", "color": "#C23C86"},
    {"raw": "other_cells_fraction", "label": "Other cells / PBMC", "color": "#8E8E8E"},
]

SEX_ORDER = ["female", "male"]
SEX_LABELS = {"female": "Female", "male": "Male"}
SEX_COLORS = {"female": "#C85B52", "male": "#2C6FBB"}


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-99:
        return "<1e-99"
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}".rstrip("0").rstrip(".")


def bh_fdr(pvalues: list[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return out
    pv = p[idx]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[idx[order]] = np.minimum(ranked, 1.0)
    return out


def blend_with_white(color: str, amount: float = 0.72) -> str:
    rgb = np.array(mcolors.to_rgb(color))
    mixed = rgb * (1 - amount) + np.ones(3) * amount
    return mcolors.to_hex(mixed)


def add_lowess_with_ci(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, seed: int) -> None:
    xs = np.linspace(np.nanmin(x), np.nanmax(x), 150)
    smoothed = lowess(y, x, frac=0.36, it=1, return_sorted=True)
    yhat = np.interp(xs, smoothed[:, 0], smoothed[:, 1])
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(140):
        idx = rng.integers(0, len(x), len(x))
        xb = x[idx]
        yb = y[idx]
        if len(np.unique(xb)) < 8:
            continue
        sm_b = lowess(yb, xb, frac=0.40, it=1, return_sorted=True)
        boot.append(np.interp(xs, sm_b[:, 0], sm_b[:, 1]))
    if boot:
        lo, hi = np.nanpercentile(np.vstack(boot), [2.5, 97.5], axis=0)
        ax.fill_between(xs, lo, hi, color=blend_with_white(color, 0.70), alpha=0.72, linewidth=0, zorder=1)
    ax.plot(xs, yhat, color=color, lw=2.2, zorder=3)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(SOURCE, sep="\t")
    lineage = pd.read_csv(LINEAGE, sep="\t")
    other = lineage[["donor_id", "DC_fraction", "Other_fraction"]].copy()
    other["other_cells_fraction"] = other["DC_fraction"] + other["Other_fraction"]
    df = df.merge(other[["donor_id", "other_cells_fraction"]], on="donor_id", how="left")
    df["sex"] = df["sex"].astype(str).str.lower()
    return df


def compute_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sex in SEX_ORDER:
        sub = df[df["sex"] == sex]
        pvals = []
        pending = []
        for cfg in FEATURES:
            d = sub[["age", cfg["raw"]]].dropna()
            rho, p = spearmanr(d["age"], d[cfg["raw"]])
            pending.append(
                {
                    "sex": sex,
                    "sex_label": SEX_LABELS[sex],
                    "feature": cfg["raw"],
                    "label": cfg["label"],
                    "n": len(d),
                    "spearman_r": rho,
                    "spearman_p": p,
                    "mean_percent": d[cfg["raw"]].mean() * 100.0,
                    "sd_percent": d[cfg["raw"]].std(ddof=1) * 100.0,
                }
            )
            pvals.append(p)
        fdr = bh_fdr(pvals)
        for row, q in zip(pending, fdr):
            row["spearman_fdr_within_sex"] = q
            rows.append(row)
    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame, stats_df: pd.DataFrame) -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(7.8, 5.95))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.99, top=0.83, bottom=0.10, wspace=0.38, hspace=0.52)
    rng = np.random.default_rng(20260605)
    for i, cfg in enumerate(FEATURES):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        text_lines = []
        for j, sex in enumerate(SEX_ORDER):
            d = df[df["sex"] == sex].dropna(subset=["age", cfg["raw"]])
            x = d["age"].to_numpy(float)
            y = d[cfg["raw"]].to_numpy(float) * 100.0
            ax.scatter(
                x + rng.normal(0, 0.18, len(x)),
                y,
                s=7,
                color=SEX_COLORS[sex],
                alpha=0.23,
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
            add_lowess_with_ci(ax, x, y, SEX_COLORS[sex], 20260605 + i * 10 + j)
            st = stats_df[(stats_df["sex"] == sex) & (stats_df["feature"] == cfg["raw"])].iloc[0]
            text_lines.append(
                f"{SEX_LABELS[sex]}: rho={st['spearman_r']:.2f}, FDR={fmt_p(st['spearman_fdr_within_sex'])}"
            )
        ax.text(
            0.03,
            0.94,
            "\n".join(text_lines),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            color="#303030",
        )
        ax.set_title(cfg["label"], loc="left", fontweight="bold", pad=4)
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Cell fraction (%)")
        ax.set_xlim(16, 100)
        ax.grid(axis="y", color="#E8E8E8", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)
    handles = [
        plt.Line2D([0], [0], color=SEX_COLORS["female"], lw=2.4, label="Female"),
        plt.Line2D([0], [0], color=SEX_COLORS["male"], lw=2.4, label="Male"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.925), frameon=False, ncol=2)
    fig.suptitle(
        "Sex-stratified age correlations in OneK1K",
        x=0.075,
        y=0.965,
        ha="left",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.text(
        0.075,
        0.888,
        "Each point represents one donor; curves show sex-specific LOWESS trends with bootstrap 95% confidence bands.",
        ha="left",
        fontsize=8.3,
        color="#4F4F4F",
    )
    fig.savefig(OUT_PNG, dpi=450, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame, stats_df: pd.DataFrame) -> None:
    n_by_sex = df["sex"].value_counts().to_dict()
    sig = stats_df[stats_df["spearman_fdr_within_sex"] < 0.05].copy()
    lines = [
        "# Figure 1 Supplement: Sex-Stratified Age Correlations",
        "",
        "This analysis does not test male-female differences. It asks whether the Figure 1 reclassified composition features remain age-correlated within each sex.",
        f"Sample size: female n={n_by_sex.get('female', 0)}, male n={n_by_sex.get('male', 0)}.",
        "",
        "FDR correction was performed across the six composition features separately within each sex.",
        "",
        "Age-correlated features at within-sex FDR < 0.05:",
        "",
    ]
    keep = sig[["sex_label", "label", "n", "spearman_r", "spearman_p", "spearman_fdr_within_sex"]].copy()
    keep["spearman_r"] = keep["spearman_r"].map(lambda x: f"{x:.2f}")
    keep["spearman_p"] = keep["spearman_p"].map(fmt_p)
    keep["spearman_fdr_within_sex"] = keep["spearman_fdr_within_sex"].map(fmt_p)
    header = "| " + " | ".join(keep.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(keep.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in keep.to_numpy()]
    lines.extend([header, sep] + rows)
    lines.extend(["", f"Figure: `{OUT_PNG}`", f"Statistics table: `{OUT_TABLE}`"])
    OUT_REPORT.write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    stats_df = compute_stats(df)
    stats_df.to_csv(OUT_TABLE, sep="\t", index=False)
    make_figure(df, stats_df)
    write_report(df, stats_df)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_TABLE}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
