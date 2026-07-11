#!/usr/bin/env python3
"""Part 3f: intersect age-effect forest evidence with stability selection."""
from __future__ import annotations


import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_figures(result: pd.DataFrame, figures_dir: Path):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )

    plot = result.sort_values("age_beta_per_decade").copy()
    plot["label"] = plot["feature"].str.replace("_", " ", regex=False)
    plot["lower"] = plot["age_beta_per_decade"] - 1.96 * plot["age_se_per_decade"]
    plot["upper"] = plot["age_beta_per_decade"] + 1.96 * plot["age_se_per_decade"]
    y = np.arange(len(plot))
    colors = np.where(plot["selected_effect_stability_intersection"], "#D55E00", "#7A7A7A")
    alpha = np.where(plot["passes_age_effect"], 1.0, 0.45)

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    for i, (_, row) in enumerate(plot.iterrows()):
        ax.plot([row["lower"], row["upper"]], [i, i], color=colors[i], lw=2, alpha=alpha[i])
        ax.scatter(row["age_beta_per_decade"], i, color=colors[i], s=28, alpha=alpha[i], zorder=3)
    ax.axvline(0, color="#555555", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(plot["label"])
    ax.set_xlabel("Age coefficient per 10 years")
    ax.set_title("State/pathway burden age effects", loc="left", fontweight="bold")
    ax.text(
        0.02,
        0.98,
        "Orange: age FDR < 0.05 and stability >= 0.90",
        transform=ax.transAxes,
        va="top",
        ha="left",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", lw=0.6)
    fig.tight_layout()
    fig.savefig(figures_dir / "part3f_state_pathway_effect_stability_forest.png", dpi=450)
    fig.savefig(figures_dir / "part3f_state_pathway_effect_stability_forest.pdf")
    plt.close(fig)

    plot2 = result.sort_values("combined_selection_frequency").copy()
    y = np.arange(len(plot2))
    colors = np.where(plot2["selected_effect_stability_intersection"], "#D55E00", "#7A7A7A")
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.barh(y, plot2["combined_selection_frequency"], color=colors, alpha=0.92)
    ax.axvline(0.90, color="#111111", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(plot2["feature"].str.replace("_", " ", regex=False))
    ax.set_xlabel("Mean selection frequency: subsampling + bootstrap")
    ax.set_title("State/pathway stability selection", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "part3f_state_pathway_stability_threshold_0p9.png", dpi=450)
    fig.savefig(figures_dir / "part3f_state_pathway_stability_threshold_0p9.pdf")
    plt.close(fig)


def markdown_table(df: pd.DataFrame) -> str:
    text = df.astype(str)
    return "\n".join(
        ["| " + " | ".join(text.columns) + " |", "| " + " | ".join(["---"] * len(text.columns)) + " |"]
        + ["| " + " | ".join(row) + " |" for row in text.to_numpy()]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("aging"))
    parser.add_argument("--stability-threshold", type=float, default=0.90)
    parser.add_argument("--fdr-threshold", type=float, default=0.05)
    args = parser.parse_args()

    tables_dir = args.project_dir / "tables"
    figures_dir = args.project_dir / "figures"
    reports_dir = args.project_dir / "reports"
    for d in [tables_dir, figures_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    assoc = pd.read_csv(tables_dir / "burden_age_association.full_gene_default_AUCell.tsv", sep="\t")
    assoc = assoc[assoc["analysis_set"].eq("primary_min30")].copy()
    assoc["age_se_per_decade"] = assoc["age_se"] * 10
    stab = pd.read_csv(tables_dir / "state_pathway_stability_selection.tsv", sep="\t")

    result = assoc.merge(
        stab[
            [
                "feature",
                "gene_set",
                "subsample_selection_frequency",
                "bootstrap_selection_frequency",
                "combined_selection_frequency",
                "combined_positive_frequency",
                "combined_negative_frequency",
                "median_coefficient_mean",
                "genes",
            ]
        ],
        on="feature",
        how="left",
    )
    result["passes_age_effect"] = (result["age_fdr"] < args.fdr_threshold) & (result["age_beta_per_decade"] > 0)
    result["passes_stability_threshold_0p9"] = (
        (result["subsample_selection_frequency"] >= args.stability_threshold)
        & (result["bootstrap_selection_frequency"] >= args.stability_threshold)
        & (result["combined_positive_frequency"] >= args.stability_threshold)
    )
    result["selected_effect_stability_intersection"] = result["passes_age_effect"] & result["passes_stability_threshold_0p9"]
    result["rank_by_age_fdr"] = result["age_fdr"].rank(method="first", ascending=True).astype(int)
    result["rank_by_combined_selection"] = result["combined_selection_frequency"].rank(method="first", ascending=False).astype(int)
    result = result.sort_values(
        ["selected_effect_stability_intersection", "age_fdr", "combined_selection_frequency"],
        ascending=[False, True, False],
    )

    out_cols = [
        "feature",
        "lineage",
        "gene_set",
        "n_donors",
        "age_beta_per_decade",
        "age_se_per_decade",
        "age_p",
        "age_fdr",
        "subsample_selection_frequency",
        "bootstrap_selection_frequency",
        "combined_selection_frequency",
        "combined_positive_frequency",
        "median_coefficient_mean",
        "passes_age_effect",
        "passes_stability_threshold_0p9",
        "selected_effect_stability_intersection",
        "rank_by_age_fdr",
        "rank_by_combined_selection",
        "genes",
    ]
    result[out_cols].to_csv(tables_dir / "state_pathway_effect_stability_intersection_0p9.tsv", sep="\t", index=False)
    selected = result[result["selected_effect_stability_intersection"]].copy()
    selected[out_cols].to_csv(tables_dir / "state_pathway_effect_stability_selected_0p9.tsv", sep="\t", index=False)
    make_figures(result, figures_dir)

    show = result[out_cols[:-1]].copy()
    for col in [
        "age_beta_per_decade",
        "age_se_per_decade",
        "age_p",
        "age_fdr",
        "subsample_selection_frequency",
        "bootstrap_selection_frequency",
        "combined_selection_frequency",
        "combined_positive_frequency",
        "median_coefficient_mean",
    ]:
        show[col] = show[col].map(lambda x: f"{x:.3g}")
    selected_show = show[show["selected_effect_stability_intersection"].astype(str) == "True"]

    report = f"""# Part 3f State/Pathway Effect and Stability Intersection

This analysis selects state/pathway burden features by intersecting two evidence layers:

1. Age-effect evidence from the univariate forest analysis: age FDR < {args.fdr_threshold} and beta/10y > 0.
2. Repeated Elastic Net stability evidence: 80% subsampling frequency >= {args.stability_threshold}, bootstrap frequency >= {args.stability_threshold}, and positive coefficient frequency >= {args.stability_threshold}.

## Selected Intersection Features

{markdown_table(selected_show[["feature", "lineage", "gene_set", "age_beta_per_decade", "age_fdr", "subsample_selection_frequency", "bootstrap_selection_frequency", "combined_selection_frequency", "combined_positive_frequency"]])}

## Full Table

{markdown_table(show[["feature", "lineage", "gene_set", "age_beta_per_decade", "age_fdr", "subsample_selection_frequency", "bootstrap_selection_frequency", "combined_selection_frequency", "combined_positive_frequency", "passes_age_effect", "passes_stability_threshold_0p9", "selected_effect_stability_intersection"]])}

## Outputs

- `tables/state_pathway_effect_stability_intersection_0p9.tsv`
- `tables/state_pathway_effect_stability_selected_0p9.tsv`
- `figures/part3f_state_pathway_effect_stability_forest.png/.pdf`
- `figures/part3f_state_pathway_stability_threshold_0p9.png/.pdf`
"""
    (reports_dir / "PART3F_STATE_PATHWAY_EFFECT_STABILITY_INTERSECTION.md").write_text(report)
    print("Wrote state/pathway effect-stability intersection.")
    print(selected[out_cols[:-1]].to_string(index=False))


if __name__ == "__main__":
    main()
