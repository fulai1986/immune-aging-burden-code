#!/usr/bin/env python3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "tables/donor_metadata.tsv"
OUT_PNG = ROOT / "figures/figure1A_onek1k_age_group_bar_publication.png"
OUT_PDF = ROOT / "figures/figure1A_onek1k_age_group_bar_publication.pdf"
OUT_SUMMARY = ROOT / "tables/figure1A_onek1k_age_group_summary.tsv"


ORDER = ["young", "middle", "young-old", "old", "oldest-old"]
LABELS = {
    "young": "Young (19-39 y)",
    "middle": "Middle (40-59 y)",
    "young-old": "Young-old (60-74 y)",
    "old": "Old (75-84 y)",
    "oldest-old": "Oldest-old (85-97 y)",
}
COLORS = {
    "young": "#56B4E9",
    "middle": "#009E73",
    "young-old": "#E69F00",
    "old": "#D55E00",
    "oldest-old": "#CC79A7",
}


def main():
    df = pd.read_csv(TABLE, sep="\t")
    df = df[df["age_group"].isin(ORDER)].copy()
    df["age_group"] = pd.Categorical(df["age_group"], ORDER, ordered=True)

    summary = (
        df.groupby("age_group", observed=True)
        .agg(
            n_donors=("donor_id", "nunique"),
            age_min=("age", "min"),
            age_max=("age", "max"),
            age_median=("age", "median"),
            total_cells=("total_cells", "sum"),
            median_cells_per_donor=("total_cells", "median"),
        )
        .reset_index()
    )
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_SUMMARY, sep="\t", index=False)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )

    fig, ax = plt.subplots(figsize=(3.55, 2.55), constrained_layout=False)
    x = np.arange(len(ORDER))
    counts = [int(summary.loc[summary["age_group"].astype(str) == g, "n_donors"].iloc[0]) for g in ORDER]
    bars = ax.bar(
        x,
        counts,
        color=[COLORS[g] for g in ORDER],
        width=0.72,
        edgecolor="#ffffff",
        linewidth=0.8,
        zorder=3,
    )
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 12,
            f"n={count}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#2f2f2f",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[g].replace(" ", "\n", 1) for g in ORDER], rotation=0)
    ax.set_ylim(0, max(counts) * 1.22)
    ax.set_ylabel("Donors")
    ax.set_title("OneK1K age groups", loc="left", fontsize=9.0, fontweight="bold", pad=13)
    ax.text(
        0.0,
        1.025,
        "981 donors, ages 19-97 years",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        color="#555555",
    )

    ax.grid(axis="y", color="#d9d9d9", linewidth=0.55, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", length=3)

    fig.subplots_adjust(left=0.15, right=0.98, top=0.84, bottom=0.26)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=450, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(OUT_PNG)
    print(OUT_PDF)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
