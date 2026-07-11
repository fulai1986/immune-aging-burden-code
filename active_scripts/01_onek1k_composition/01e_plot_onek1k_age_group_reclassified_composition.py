#!/usr/bin/env python3
"""Plot reclassified immune-cell composition across OneK1K age groups."""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


AGING = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
TAB_DIR = AGING / "tables"
FIG_DIR = AGING / "figures"

SOURCE = TAB_DIR / "donor_broad_lineage_fractions.tsv"
OUT_PNG = FIG_DIR / "figure1D_onek1k_age_group_reclassified_cell_composition_publication.png"
OUT_PDF = FIG_DIR / "figure1D_onek1k_age_group_reclassified_cell_composition_publication.pdf"
OUT_TABLE = TAB_DIR / "figure1D_onek1k_age_group_reclassified_cell_composition.tsv"


AGE_GROUPS = [
    ("Young", 19, 39),
    ("Middle", 40, 59),
    ("Young-old", 60, 74),
    ("Old", 75, 84),
    ("Oldest-old", 85, 97),
]

FEATURES = [
    ("CD4 T", "CD4_T_fraction", "#2F6DB5"),
    ("CD8 T", "CD8_T_fraction", "#E0762F"),
    ("NK cell", "NK_fraction", "#188A6A"),
    ("B cell", "B_fraction", "#7A65B8"),
    ("Monocyte", "Mono_fraction", "#C23C86"),
    ("Other cells", "other_cells_fraction", "#D7D7D7"),
]


def assign_age_group(age: float) -> str:
    for label, lo, hi in AGE_GROUPS:
        if lo <= age <= hi:
            return label
    return "Outside"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SOURCE, sep="\t")
    df["age_group"] = df["age"].map(assign_age_group)
    df = df[df["age_group"] != "Outside"].copy()
    df["other_cells_fraction"] = df["DC_fraction"] + df["Other_fraction"]

    rows = []
    for group, _, _ in AGE_GROUPS:
        sub = df[df["age_group"] == group]
        for label, col, _ in FEATURES:
            vals = sub[col].to_numpy(dtype=float) * 100
            rows.append(
                {
                    "age_group": group,
                    "cell_class": label,
                    "n_donors": len(sub),
                    "mean_percent": float(np.mean(vals)),
                    "sem_percent": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
                    "median_percent": float(np.median(vals)),
                    "q25_percent": float(np.percentile(vals, 25)),
                    "q75_percent": float(np.percentile(vals, 75)),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_TABLE, sep="\t", index=False)

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(6.2, 3.95))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.76, bottom=0.27)

    x = np.arange(len(AGE_GROUPS))
    bottom = np.zeros(len(AGE_GROUPS))
    for label, _, color in FEATURES:
        vals = summary[summary["cell_class"] == label]["mean_percent"].to_numpy()
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.70,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            label=label,
        )
        bottom += vals

    n_donors = df.groupby("age_group").size().reindex([g[0] for g in AGE_GROUPS])
    xticks = [f"{label}\n({lo}-{hi} y)\nn={int(n_donors[label])}" for label, lo, hi in AGE_GROUPS]
    ax.set_xticks(x)
    ax.set_xticklabels(xticks)
    ax.set_ylabel("Mean cell fraction (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.set_axisbelow(True)

    ax.set_title(
        "Reclassified immune-cell composition across age groups",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        pad=18,
    )
    ax.text(
        0,
        1.055,
        "Stacked bars show donor-level mean percentages after L2-guided reclassification",
        transform=ax.transAxes,
        ha="left",
        fontsize=8.3,
        color="#555555",
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=6,
        frameon=False,
        fontsize=7.6,
        handlelength=1.2,
        columnspacing=1.0,
    )

    fig.savefig(OUT_PNG, dpi=450, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_TABLE}")


if __name__ == "__main__":
    main()
