#!/usr/bin/env python3
"""Plot age correlations for composition burden cell features in OneK1K."""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess


AGING = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
TAB_DIR = AGING / "tables"
FIG_DIR = AGING / "figures"

SOURCE = TAB_DIR / "composition_burden_raw_source_features.tsv"
STATS = TAB_DIR / "composition_burden_age_correlation.tsv"
OUT_PNG = FIG_DIR / "figure1C_onek1k_age_cell_composition_correlations_publication.png"
OUT_PDF = FIG_DIR / "figure1C_onek1k_age_cell_composition_correlations_publication.pdf"
OUT_TABLE = TAB_DIR / "figure1C_onek1k_age_cell_composition_correlations.tsv"


FEATURES = [
    {
        "feature": "composition_core_naive_CD4_loss",
        "raw": "naive_CD4_within_CD4_T",
        "label": "Naive CD4 / CD4 T",
        "direction": "declines with age",
        "color": "#2F6DB5",
    },
    {
        "feature": "composition_core_naive_CD8_loss",
        "raw": "naive_CD8_within_CD8_T",
        "label": "Naive CD8 / CD8 T",
        "direction": "declines with age",
        "color": "#E0762F",
    },
    {
        "feature": "composition_core_NK_expansion",
        "raw": "NK_fraction",
        "label": "NK / PBMC",
        "direction": "increases with age",
        "color": "#188A6A",
    },
    {
        "feature": "composition_core_B_loss",
        "raw": "B_fraction",
        "label": "B cell / PBMC",
        "direction": "declines with age",
        "color": "#7A65B8",
    },
    {
        "feature": "composition_core_Mono_expansion",
        "raw": "Mono_fraction",
        "label": "Monocyte / PBMC",
        "direction": "increases with age",
        "color": "#C23C86",
    },
    {
        "feature": "other_cells_fraction",
        "raw": "other_cells_fraction",
        "label": "Other cells / PBMC",
        "direction": "not included in burden",
        "color": "#8E8E8E",
    },
]


def fmt_p(p: float) -> str:
    if p < 1e-99:
        return "<1e-99"
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}".rstrip("0").rstrip(".")


def blend_with_white(color: str, amount: float = 0.72) -> str:
    rgb = np.array(mcolors.to_rgb(color))
    mixed = rgb * (1 - amount) + np.ones(3) * amount
    return mcolors.to_hex(mixed)


def bh_fdr(pvalues: list[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    n = len(p)
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.clip(adj, 0, 1)
    return out


def add_smooth_curve(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str) -> None:
    """Draw a LOWESS age trend with bootstrap CI."""
    xs = np.linspace(np.nanmin(x), np.nanmax(x), 160)
    smoothed = lowess(y, x, frac=0.32, it=1, return_sorted=True)
    yhat = np.interp(xs, smoothed[:, 0], smoothed[:, 1])

    rng = np.random.default_rng(20260604)
    boot = []
    for _ in range(180):
        idx = rng.integers(0, len(x), len(x))
        xb = x[idx]
        yb = y[idx]
        if len(np.unique(xb)) < 8:
            continue
        sm_b = lowess(yb, xb, frac=0.36, it=1, return_sorted=True)
        boot.append(np.interp(xs, sm_b[:, 0], sm_b[:, 1]))
    if boot:
        boot_arr = np.vstack(boot)
        lo, hi = np.nanpercentile(boot_arr, [2.5, 97.5], axis=0)
        ax.fill_between(
            xs,
            lo,
            hi,
            color=blend_with_white(color, 0.66),
            alpha=0.78,
            linewidth=0,
            zorder=1,
        )
    ax.plot(xs, yhat, color=color, linewidth=2.25, zorder=3)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SOURCE, sep="\t")
    lineage = pd.read_csv(TAB_DIR / "donor_broad_lineage_fractions.tsv", sep="\t")
    other = lineage[["donor_id", "DC_fraction", "Other_fraction"]].copy()
    other["other_cells_fraction"] = other["DC_fraction"] + other["Other_fraction"]
    df = df.merge(other[["donor_id", "other_cells_fraction"]], on="donor_id", how="left")
    stats = pd.read_csv(STATS, sep="\t").set_index("feature")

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

    fig = plt.figure(figsize=(7.2, 5.55))
    gs = fig.add_gridspec(2, 3, left=0.08, right=0.99, top=0.84, bottom=0.10, wspace=0.38, hspace=0.52)
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[1, 2]),
    ]

    summary_rows = []
    age = df["age"].to_numpy(dtype=float)
    rng = np.random.default_rng(20260604)
    spearman_values = []
    for cfg in FEATURES:
        y0 = df[cfg["raw"]].to_numpy(dtype=float)
        rho0, p0 = spearmanr(age, y0, nan_policy="omit")
        spearman_values.append((rho0, p0))
    fdr_values = bh_fdr([p for _, p in spearman_values])

    for ax, cfg, (rho_calc, p_calc), fdr_calc in zip(axes, FEATURES, spearman_values, fdr_values):
        y = df[cfg["raw"]].to_numpy(dtype=float) * 100
        x_jitter = age + rng.normal(0, 0.18, len(age))
        ax.scatter(
            x_jitter,
            y,
            s=8,
            color=cfg["color"],
            alpha=0.34,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        add_smooth_curve(ax, age, y, cfg["color"])

        if cfg["feature"] in stats.index:
            st = stats.loc[cfg["feature"]]
            rho = float(st["raw_spearman_r"])
            p_value = float(st["raw_spearman_p"])
            beta = float(st["age_beta_per_decade"])
        else:
            rho = float(rho_calc)
            p_value = float(p_calc)
            beta = np.nan
        fdr = float(fdr_calc)
        ax.text(
            0.03,
            0.94,
            f"Spearman rho = {rho:.2f}\nFDR = {fmt_p(fdr)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            color="#303030",
        )
        ax.set_title(cfg["label"], loc="left", fontweight="bold", pad=4)
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Cell fraction (%)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E8E8E8", linewidth=0.5)
        ax.set_xlim(16, 100)
        ax.tick_params(length=2.5, width=0.6)

        summary_rows.append(
            {
                "feature": cfg["feature"],
                "raw_feature": cfg["raw"],
                "label": cfg["label"],
                "n_donors": int(np.isfinite(y).sum()),
                "spearman_r": rho,
                "spearman_p": p_value,
                "spearman_fdr": fdr,
                "age_beta_per_decade_oriented_burden": beta,
            }
        )

    fig.suptitle(
        "Age-associated reclassified cell-composition features in OneK1K",
        x=0.08,
        y=0.97,
        ha="left",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.91,
        "Each point represents one donor; curves show smoothed age trends with bootstrap 95% confidence bands (n = 981 donors).",
        ha="left",
        fontsize=8.4,
        color="#4F4F4F",
    )

    pd.DataFrame(summary_rows).to_csv(OUT_TABLE, sep="\t", index=False)
    fig.savefig(OUT_PNG, dpi=450, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_TABLE}")


if __name__ == "__main__":
    main()
