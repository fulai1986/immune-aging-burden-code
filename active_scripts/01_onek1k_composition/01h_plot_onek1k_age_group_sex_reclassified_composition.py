#!/usr/bin/env python3
"""Supplementary Figure 1: reclassified composition by age group and sex."""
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
REPORT_DIR = AGING / "reports"

SOURCE = TAB_DIR / "donor_broad_lineage_fractions.tsv"
OUT_TABLE = TAB_DIR / "figureS1_onek1k_age_group_sex_reclassified_composition.tsv"
OUT_PNG = FIG_DIR / "figureS1_onek1k_age_group_sex_reclassified_composition.png"
OUT_PDF = FIG_DIR / "figureS1_onek1k_age_group_sex_reclassified_composition.pdf"
OUT_REPORT = REPORT_DIR / "FIGURE1_SUPPLEMENT_AGE_GROUP_SEX_COMPOSITION.md"


AGE_GROUPS = [
    ("Young", 19, 39),
    ("Middle", 40, 59),
    ("Young-old", 60, 74),
    ("Old", 75, 84),
    ("Oldest-old", 85, 97),
]

SEX_ORDER = ["female", "male"]
SEX_LABELS = {"female": "Female", "male": "Male"}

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


def load_data() -> pd.DataFrame:
    df = pd.read_csv(SOURCE, sep="\t")
    df["sex"] = df["sex"].astype(str).str.lower()
    df["age_group"] = df["age"].map(assign_age_group)
    df = df[(df["age_group"] != "Outside") & df["sex"].isin(SEX_ORDER)].copy()
    df["other_cells_fraction"] = df["DC_fraction"] + df["Other_fraction"]
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, lo, hi in AGE_GROUPS:
        for sex in SEX_ORDER:
            sub = df[(df["age_group"] == group) & (df["sex"] == sex)]
            for label, col, _ in FEATURES:
                vals = sub[col].to_numpy(dtype=float) * 100.0
                rows.append(
                    {
                        "age_group": group,
                        "age_range": f"{lo}-{hi}",
                        "sex": sex,
                        "sex_label": SEX_LABELS[sex],
                        "cell_class": label,
                        "n_donors": int(len(sub)),
                        "mean_percent": float(np.mean(vals)) if len(vals) else np.nan,
                        "sem_percent": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan,
                        "median_percent": float(np.median(vals)) if len(vals) else np.nan,
                        "q25_percent": float(np.percentile(vals, 25)) if len(vals) else np.nan,
                        "q75_percent": float(np.percentile(vals, 75)) if len(vals) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.6, 5.35))
    fig.subplots_adjust(left=0.20, right=0.985, top=0.80, bottom=0.20)

    y_positions = []
    group_centers = []
    group_labels = []
    n_lookup = df.groupby(["age_group", "sex"]).size()
    y = 0
    for group, lo, hi in AGE_GROUPS:
        group_start = y
        for sex in SEX_ORDER:
            y_positions.append(y)
            n = int(n_lookup.get((group, sex), 0))
            ax.text(
                -1.7,
                y,
                f"{SEX_LABELS[sex]}, n={n}",
                ha="right",
                va="center",
                fontsize=7.8,
                color="#202020",
                clip_on=False,
            )
            left = 0.0
            for cell_label, _, color in FEATURES:
                row = summary[
                    (summary["age_group"] == group)
                    & (summary["sex"] == sex)
                    & (summary["cell_class"] == cell_label)
                ]
                value = float(row["mean_percent"].iloc[0]) if len(row) else 0.0
                ax.barh(
                    y,
                    value,
                    left=left,
                    height=0.72,
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    label=cell_label if (group == AGE_GROUPS[0][0] and sex == "female") else None,
                )
                text_color = "white" if cell_label in {"CD4 T", "CD8 T", "NK cell", "B cell"} else "#303030"
                ax.text(
                    left + value / 2,
                    y,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.2 if value >= 5.0 else 6.2,
                    color=text_color,
                    fontweight="bold" if value >= 10 else "normal",
                )
                left += value
            y += 1
        group_centers.append((group_start + y - 1) / 2)
        group_labels.append(f"{group}\n({lo}-{hi} y)")
        if group != AGE_GROUPS[-1][0]:
            ax.axhline(y - 0.5, color="#E8E8E8", lw=0.8, zorder=0)
            y += 0.35

    ax.set_yticks(y_positions)
    ax.set_yticklabels([])
    for center, label in zip(group_centers, group_labels):
        ax.text(
            -15.8,
            center,
            label,
            ha="right",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#222222",
            clip_on=False,
        )
    ax.invert_yaxis()
    ax.set_xlabel("Mean cell fraction (%)")
    ax.set_xlim(-12, 100)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    ax.set_title(
        "Reclassified immune-cell composition by age group and sex",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        pad=18,
    )
    ax.text(
        0,
        1.055,
        "Paired stacked bars show female and male donor-level mean percentages within each age group.",
        transform=ax.transAxes,
        ha="left",
        fontsize=8.3,
        color="#555555",
    )

    cell_handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="white", label=label) for label, _, color in FEATURES]
    fig.legend(
        handles=cell_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.045),
        ncol=6,
        frameon=False,
        fontsize=7.6,
        handlelength=1.2,
        columnspacing=1.0,
    )

    fig.savefig(OUT_PNG, dpi=450, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    n_table = (
        df.groupby(["age_group", "sex"])
        .size()
        .unstack(fill_value=0)
        .reindex([x[0] for x in AGE_GROUPS])
        .reset_index()
    )
    header = "| " + " | ".join(n_table.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(n_table.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in n_table.to_numpy()]
    lines = [
        "# Figure 1 Supplement: Age Group And Sex Composition",
        "",
        "This is a descriptive composition plot. It does not test male-female differences.",
        "Age groups and reclassified cell classes follow Figure 1D.",
        "",
        "Donor counts by age group and sex:",
        "",
        header,
        sep,
        *rows,
        "",
        f"Figure: `{OUT_PNG}`",
        f"Statistics table: `{OUT_TABLE}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    summary = summarize(df)
    summary.to_csv(OUT_TABLE, sep="\t", index=False)
    make_figure(df, summary)
    write_report(df, summary)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_TABLE}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
