#!/usr/bin/env python3
"""Create simplified manuscript-facing ablation outputs.

Keeps only the comparisons needed for the manuscript:
1. Full 11 features vs naive CD8 loss alone.
2. Full 11 features vs composition-only features.
"""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(os.environ.get("INCREMENTAL_ANALYSIS_DIR", Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd())) / "incremental_value_analysis"))
TABLE_DIR = BASE / "tables"
FIG_DIR = BASE / "figures"

FEATURE_ORDER = ["naive_CD8_only", "composition_only", "full_11_features"]
FEATURE_LABELS = {
    "naive_CD8_only": "Naive CD8\nonly",
    "composition_only": "Composition\nonly",
    "full_11_features": "Full 11\nfeatures",
}
COHORT_LABELS = {
    "OneK1K_internal_cv": "OneK1K CV",
    "Allen_external_transfer": "Allen transfer",
}
COLORS = {
    "OneK1K CV": "#D55E00",
    "Allen transfer": "#0072B2",
}


def format_table(perf: pd.DataFrame) -> pd.DataFrame:
    keep = perf[
        (perf["model"] == "random_forest")
        & (perf["feature_set"].isin(FEATURE_ORDER))
    ].copy()
    keep["cohort_label"] = keep["cohort"].map(COHORT_LABELS)
    keep["feature_set_label"] = keep["feature_set"].map(
        {
            "naive_CD8_only": "Naive CD8 only",
            "composition_only": "Composition only",
            "full_11_features": "Full 11 features",
        }
    )
    keep = keep[
        [
            "cohort_label",
            "feature_set",
            "feature_set_label",
            "n_features",
            "pearson_r",
            "r2",
            "mae",
            "rmse",
            "calibration_slope",
        ]
    ].sort_values(["cohort_label", "feature_set"], key=lambda s: s.map({v: i for i, v in enumerate(["OneK1K CV", "Allen transfer", "naive_CD8_only", "composition_only", "full_11_features"])}).fillna(99))
    return keep


def key_comparison_table(perf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort in ["OneK1K_internal_cv", "Allen_external_transfer"]:
        d = perf[(perf["cohort"] == cohort) & (perf["model"] == "random_forest")].set_index("feature_set")
        full = d.loc["full_11_features"]
        for comp in ["naive_CD8_only", "composition_only"]:
            base = d.loc[comp]
            rows.append(
                {
                    "cohort": COHORT_LABELS[cohort],
                    "comparison": f"Full 11 features vs {base['feature_set_label']} within {COHORT_LABELS[cohort]}",
                    "full_11_r2": full["r2"],
                    "comparator_r2": base["r2"],
                    "delta_r2": full["r2"] - base["r2"],
                    "full_11_mae": full["mae"],
                    "comparator_mae": base["mae"],
                    "delta_mae_years": full["mae"] - base["mae"],
                    "full_11_pearson_r": full["pearson_r"],
                    "comparator_pearson_r": base["pearson_r"],
                }
            )
    return pd.DataFrame(rows)


def save_xlsx(performance: pd.DataFrame, comparisons: pd.DataFrame) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils.dataframe import dataframe_to_rows
    except Exception:
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "Core ablation"
    title_fill = PatternFill("solid", fgColor="D9EAF7")
    header_fill = PatternFill("solid", fgColor="EAF2F8")
    note_fill = PatternFill("solid", fgColor="F4F4F4")
    bold = Font(bold=True)

    ws.append(["Table. Core feature-set ablation sensitivity analysis"])
    ws["A1"].font = Font(bold=True, size=13)
    ws["A1"].fill = title_fill
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=10)
    ws.append([])
    ws.append(["Section A. Random Forest age-prediction performance"])
    ws["A3"].font = bold
    ws["A3"].fill = note_fill
    for row in dataframe_to_rows(performance, index=False, header=True):
        ws.append(row)
    start_b = ws.max_row + 2
    ws.cell(start_b, 1, "Section B. Incremental value of full 11 features").font = bold
    ws.cell(start_b, 1).fill = note_fill
    for row in dataframe_to_rows(comparisons, index=False, header=True):
        ws.append(row)
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for r in [4, start_b + 1]:
        for cell in ws[r]:
            cell.font = bold
            cell.fill = header_fill
    widths = [18, 24, 24, 12, 12, 12, 12, 12, 16, 16]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[chr(64 + i)].width = w
    wb.save(TABLE_DIR / "core_ablation_sensitivity_analysis.xlsx")


def make_figure(performance: pd.DataFrame, comparisons: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(8.6, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.05], height_ratios=[1, 1], wspace=0.35, hspace=0.48)
    axes = {
        "perf_one": fig.add_subplot(gs[0, 0]),
        "inc_one": fig.add_subplot(gs[0, 1]),
        "perf_allen": fig.add_subplot(gs[1, 0]),
        "inc_allen": fig.add_subplot(gs[1, 1]),
    }

    def draw_perf(ax, cohort_label, title):
        d = performance[performance["cohort_label"] == cohort_label].set_index("feature_set").loc[FEATURE_ORDER]
        x = np.arange(len(FEATURE_ORDER))
        bars = ax.bar(x, d["r2"], color=COLORS[cohort_label], width=0.62)
        for bar, (_, row) in zip(bars, d.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.013,
                f"r={row['pearson_r']:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([FEATURE_LABELS[k] for k in FEATURE_ORDER])
        ax.set_ylabel("R²")
        ax.set_title(title, loc="left", fontweight="bold", pad=7, color=COLORS[cohort_label])
        ax.set_ylim(0, 0.50)
        ax.grid(axis="y", color="#ECECEC", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)

    def draw_increment(ax, cohort_label, title):
        d = comparisons[comparisons["cohort"] == cohort_label].copy()
        d["comparison_short"] = (
            d["comparison"]
            .str.replace("Full 11 features vs ", "", regex=False)
            .str.replace(" within OneK1K CV", "", regex=False)
            .str.replace(" within Allen transfer", "", regex=False)
            .str.replace("Naive CD8 only", "Naive CD8 only", regex=False)
            .str.replace("Composition only", "Composition only", regex=False)
        )
        d = d.iloc[[0, 1]]
        y = np.arange(len(d))[::-1]
        color = COLORS[cohort_label]
        ax.axvline(0, color="#555555", lw=0.9, ls="--")
        for yi, (_, row) in zip(y, d.iterrows()):
            ax.plot([0, row["delta_r2"]], [yi, yi], color=color, lw=2.4)
            ax.scatter(row["delta_r2"], yi, color=color, s=42, zorder=3)
            xpos = 0.106 if row["delta_r2"] >= 0 else 0.012
            ax.text(xpos, yi, f"ΔMAE {row['delta_mae_years']:+.2f} y", va="center", ha="left", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels(d["comparison_short"], fontsize=8)
        ax.set_xlabel("ΔR² for full 11 features")
        ax.set_title(title, loc="left", fontweight="bold", pad=7, color=color)
        ax.set_xlim(-0.055, 0.145)
        ax.set_ylim(-0.55, 1.55)
        ax.grid(axis="x", color="#ECECEC", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)

    draw_perf(axes["perf_one"], "OneK1K CV", "OneK1K internal CV")
    draw_increment(axes["inc_one"], "OneK1K CV", "OneK1K: full 11 vs simpler sets")
    draw_perf(axes["perf_allen"], "Allen transfer", "Allen external transfer")
    draw_increment(axes["inc_allen"], "Allen transfer", "Allen: full 11 vs simpler sets")

    for label, ax in zip(["A", "B", "C", "D"], [axes["perf_one"], axes["inc_one"], axes["perf_allen"], axes["inc_allen"]]):
        ax.text(-0.17, 1.12, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    fig.savefig(FIG_DIR / "core_ablation_sensitivity_analysis.png", dpi=450, bbox_inches="tight")
    fig.savefig(FIG_DIR / "core_ablation_sensitivity_analysis.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    internal = pd.read_csv(TABLE_DIR / "incremental_internal_cv_performance.tsv", sep="\t")
    external = pd.read_csv(TABLE_DIR / "incremental_allen_external_transfer_performance.tsv", sep="\t")
    perf = pd.concat([internal, external], ignore_index=True)
    performance = format_table(perf)
    comparisons = key_comparison_table(perf)
    performance.to_csv(TABLE_DIR / "core_ablation_rf_performance.tsv", sep="\t", index=False)
    comparisons.to_csv(TABLE_DIR / "core_ablation_key_comparisons.tsv", sep="\t", index=False)
    save_xlsx(performance, comparisons)
    make_figure(performance, comparisons)
    print("Wrote core ablation outputs:")
    print(FIG_DIR / "core_ablation_sensitivity_analysis.png")
    print(TABLE_DIR / "core_ablation_rf_performance.tsv")
    print(TABLE_DIR / "core_ablation_key_comparisons.tsv")


if __name__ == "__main__":
    main()
