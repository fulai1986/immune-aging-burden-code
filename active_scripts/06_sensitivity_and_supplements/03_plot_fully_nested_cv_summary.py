#!/usr/bin/env python3
"""Plot summary figure for fully nested CV sensitivity analysis."""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


BASE = Path(os.environ.get("FULLY_NESTED_CV_DIR", Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd())) / "fully_nested_cv"))
TABLES = BASE / "tables"
FIGURES = BASE / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


DISPLAY = {
    "composition_core_naive_CD4_loss": "Naive CD4 loss",
    "composition_core_naive_CD8_loss": "Naive CD8 loss",
    "composition_core_NK_expansion": "NK expansion",
    "composition_core_B_loss": "B-cell loss",
    "composition_core_Mono_expansion": "Mono expansion",
    "cytotoxic_CD8_burden": "CD8 cytotoxicity",
    "naive_CD8_loss_state": "CD8 naive-state loss",
    "cell_cycle_CD8": "CD8 cell cycle",
    "cytotoxic_NK_burden": "NK cytotoxicity",
    "senescence_SASP_CD8": "CD8 SASP",
    "B_aging_burden": "B-cell aging",
    "mitochondrial_OXPHOS_NK": "NK OXPHOS",
    "exhaustion_checkpoint_CD4": "CD4 exhaustion",
    "NLRP3_inflammasome_Mono": "Mono NLRP3",
    "cell_cycle_NK": "NK cell cycle",
    "mitochondrial_OXPHOS_CD4": "CD4 OXPHOS",
}

COMPOSITION = {
    "composition_core_naive_CD4_loss",
    "composition_core_naive_CD8_loss",
    "composition_core_NK_expansion",
    "composition_core_B_loss",
    "composition_core_Mono_expansion",
}

PRIMARY_PATHWAY = {
    "cytotoxic_CD8_burden",
    "naive_CD8_loss_state",
    "cell_cycle_CD8",
    "cytotoxic_NK_burden",
    "senescence_SASP_CD8",
    "B_aging_burden",
}


def clean_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)


def panel_label(ax, label, x=-0.16, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top", ha="left")


def add_workflow(ax):
    ax.axis("off")
    ax.set_title("Fully nested CV workflow", loc="left", fontweight="bold", pad=8)
    boxes = [
        (0.02, 0.52, 0.18, 0.27, "OneK1K donors\n981 samples", "#EAF1F7"),
        (0.25, 0.52, 0.19, 0.27, "Outer training fold\nfeature discovery", "#FFF4D6"),
        (0.49, 0.52, 0.18, 0.27, "Inner CV\nRF tuning", "#F6ECF8"),
        (0.72, 0.52, 0.16, 0.27, "Train final\nmodel", "#EAF7EF"),
        (0.91, 0.52, 0.08, 0.27, "Held-out\nprediction", "#FCE8E6"),
        (0.25, 0.18, 0.19, 0.20, "Composition + pathway\nselection", "#F7F7F7"),
    ]
    for x, y, w, h, text, color in boxes:
        rect = plt.Rectangle((x, y), w, h, transform=ax.transAxes, facecolor=color, edgecolor="#333333", lw=1)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, transform=ax.transAxes, ha="center", va="center", fontsize=8.8, fontweight="bold")
    arrows = [
        ((0.20, 0.655), (0.25, 0.655)),
        ((0.44, 0.655), (0.49, 0.655)),
        ((0.67, 0.655), (0.72, 0.655)),
        ((0.88, 0.655), (0.91, 0.655)),
        ((0.345, 0.52), (0.345, 0.38)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, xycoords=ax.transAxes, textcoords=ax.transAxes, arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#333333"))
    ax.text(
        0.02,
        0.02,
        "All age-informed feature selection and RF tuning were performed within outer training folds; test donors were used only for final prediction.",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
    )


def add_performance_table(ax, perf):
    ax.axis("off")
    ax.set_title("Fixed vs fully nested performance", loc="left", fontweight="bold")
    labels = {
        "fixed_11_features_outer_cv": "Fixed 11 features",
        "fully_nested_selected": "Fully nested",
    }
    rows = []
    for model in ["fixed_11_features_outer_cv", "fully_nested_selected"]:
        row = perf[perf["model"].eq(model)].iloc[0]
        rows.append([labels[model], f"{row['pearson_r']:.3f}", f"{row['r2']:.3f}", f"{row['mae']:.2f}", f"{row['rmse']:.2f}"])
    headers = ["Model", "Pearson\nr", "R2", "MAE", "RMSE"]
    x0, y0 = 0.02, 0.82
    col_w = [0.43, 0.16, 0.12, 0.14, 0.14]
    ax.text(x0, y0, headers[0], transform=ax.transAxes, fontweight="bold", ha="left")
    xpos = x0 + col_w[0]
    for h, w in zip(headers[1:], col_w[1:]):
        ax.text(xpos + w / 2, y0, h, transform=ax.transAxes, fontweight="bold", ha="center", va="center", fontsize=8.5)
        xpos += w
    ax.plot([0.02, 0.98], [0.75, 0.75], transform=ax.transAxes, color="#333333", lw=1)
    colors = ["#FFF0D0", "#E7F1FA"]
    y = 0.60
    for i, row in enumerate(rows):
        ax.add_patch(plt.Rectangle((0.02, y - 0.075), 0.96, 0.14, transform=ax.transAxes, facecolor=colors[i], edgecolor="none", alpha=0.9))
        ax.text(x0, y, row[0], transform=ax.transAxes, ha="left", va="center", fontsize=9)
        xpos = x0 + col_w[0]
        for val, w in zip(row[1:], col_w[1:]):
            ax.text(xpos + w / 2, y, val, transform=ax.transAxes, ha="center", va="center", fontsize=9)
            xpos += w
        y -= 0.22
    fixed = perf[perf["model"].eq("fixed_11_features_outer_cv")].iloc[0]
    nested = perf[perf["model"].eq("fully_nested_selected")].iloc[0]
    ax.text(
        0.02,
        0.12,
        f"Fully nested vs fixed: Δr = {nested['pearson_r'] - fixed['pearson_r']:+.3f}, ΔMAE = {nested['mae'] - fixed['mae']:+.2f} y",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
    )


def main():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    perf = pd.read_csv(TABLES / "fully_nested_performance.tsv", sep="\t")
    pred = pd.read_csv(TABLES / "fully_nested_predictions.tsv", sep="\t")
    feature_summary = pd.read_csv(TABLES / "fully_nested_feature_selection_summary.tsv", sep="\t")
    model_perf = pd.read_csv(TABLES / "fully_nested_model_comparison_performance.tsv", sep="\t")
    model_pred = pd.read_csv(TABLES / "fully_nested_model_comparison_predictions.tsv", sep="\t")

    fig = plt.figure(figsize=(16.2, 9.8))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.68, 1.08, 1.28], width_ratios=[1.16, 1.00, 1.32], hspace=0.46, wspace=0.40)
    fig.subplots_adjust(left=0.078, right=0.985, top=0.94, bottom=0.10)

    ax_a = fig.add_subplot(gs[0, :])
    add_workflow(ax_a)
    panel_label(ax_a, "A", x=-0.055)

    ax_b = fig.add_subplot(gs[1, 0])
    fs = feature_summary.copy()
    fs["display"] = fs["feature"].map(DISPLAY).fillna(fs["feature"].str.replace("_", " "))
    fs["class"] = np.where(fs["feature"].isin(COMPOSITION), "Composition", np.where(fs["feature"].isin(PRIMARY_PATHWAY), "Primary pathway", "Other candidate"))
    fs = fs.sort_values(["selection_frequency_outer_folds", "class", "display"], ascending=[True, True, True])
    y = np.arange(len(fs))
    colors = fs["class"].map({"Composition": "#2B67B1", "Primary pathway": "#C83E55", "Other candidate": "#8CA9C4"})
    ax_b.barh(y, fs["selection_frequency_outer_folds"], color=colors, height=0.62)
    ax_b.axvline(0.8, color="#555555", ls="--", lw=1)
    ax_b.axvline(1.0, color="#BBBBBB", ls=":", lw=1)
    ax_b.text(0.805, 0.98, "4/5 folds", transform=ax_b.get_xaxis_transform(), fontsize=8, color="#555555", ha="left", va="top")
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(fs["display"])
    ax_b.set_xlim(0, 1.05)
    ax_b.set_xlabel("Outer-fold selection frequency")
    ax_b.set_title("Training-fold feature recovery", loc="left", fontweight="bold")
    ax_b.legend(
        handles=[
            mpatches.Patch(color="#2B67B1", label="Composition"),
            mpatches.Patch(color="#C83E55", label="Primary pathway"),
            mpatches.Patch(color="#8CA9C4", label="Other candidate"),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(0.98, -0.02),
        fontsize=8,
        handlelength=1.1,
        borderaxespad=0.2,
    )
    clean_ax(ax_b)
    panel_label(ax_b, "B")

    ax_c = fig.add_subplot(gs[1, 1])
    add_performance_table(ax_c, perf)
    panel_label(ax_c, "C")

    ax_d = fig.add_subplot(gs[1, 2])
    nested = pred[pred["model"].eq("fully_nested_selected")]
    ax_d.scatter(nested["age"], nested["predicted_immune_age"], s=15, color="#0072B2", alpha=0.45, linewidths=0)
    slope, intercept, *_ = stats.linregress(nested["age"], nested["predicted_immune_age"])
    xx = np.linspace(nested["age"].min(), nested["age"].max(), 100)
    ax_d.plot(xx, intercept + slope * xx, color="#111111", lw=1.3)
    row = perf[perf["model"].eq("fully_nested_selected")].iloc[0]
    ax_d.text(0.04, 0.96, f"Pearson r = {row['pearson_r']:.2f}\nR2 = {row['r2']:.2f}\nMAE = {row['mae']:.1f} y", transform=ax_d.transAxes, va="top")
    ax_d.set_xlabel("Chronological age (years)")
    ax_d.set_ylabel("Predicted immune age")
    ax_d.set_title("Fully nested held-out prediction", loc="left", fontweight="bold")
    clean_ax(ax_d)
    panel_label(ax_d, "D")

    ax_e = fig.add_subplot(gs[2, 0])
    mp = model_perf.sort_values("mae", ascending=True)
    yy = np.arange(len(mp))
    color = ["#E69F00" if m == "Random Forest" else "#6AA6D8" for m in mp["model"]]
    ax_e.barh(yy, mp["mae"], color=color, height=0.62)
    ax_e.set_yticks(yy)
    ax_e.set_yticklabels(mp["model"])
    ax_e.invert_yaxis()
    ax_e.set_xlabel("Held-out MAE (years)")
    ax_e.set_title("Model comparison after nested selection", loc="left", fontweight="bold")
    for i, (_, r) in enumerate(mp.iterrows()):
        ax_e.text(r["mae"] + 0.06, i, f"r={r['pearson_r']:.2f}", va="center", fontsize=9)
    ax_e.set_xlim(0, max(mp["mae"]) + 0.75)
    clean_ax(ax_e)
    panel_label(ax_e, "E")

    ax_f = fig.add_subplot(gs[2, 1])
    fixed = pred[pred["model"].eq("fixed_11_features_outer_cv")][["donor_id", "predicted_immune_age"]].rename(columns={"predicted_immune_age": "fixed"})
    full = pred[pred["model"].eq("fully_nested_selected")][["donor_id", "predicted_immune_age"]].rename(columns={"predicted_immune_age": "nested"})
    merged = fixed.merge(full, on="donor_id")
    ax_f.scatter(merged["fixed"], merged["nested"], s=15, color="#6A4C93", alpha=0.45, linewidths=0)
    lims = [min(merged["fixed"].min(), merged["nested"].min()) - 1, max(merged["fixed"].max(), merged["nested"].max()) + 1]
    ax_f.plot(lims, lims, color="#555555", ls="--", lw=1)
    corr = stats.pearsonr(merged["fixed"], merged["nested"]).statistic
    ax_f.text(0.05, 0.95, f"Pearson r = {corr:.2f}", transform=ax_f.transAxes, va="top")
    ax_f.set_xlim(lims)
    ax_f.set_ylim(lims)
    ax_f.set_xlabel("Fixed 11-feature prediction")
    ax_f.set_ylabel("Fully nested prediction")
    ax_f.set_title("Prediction concordance", loc="left", fontweight="bold")
    clean_ax(ax_f)
    panel_label(ax_f, "F")

    gsg = gs[2, 2].subgridspec(1, 2, wspace=0.30)
    ax_g1 = fig.add_subplot(gsg[0, 0])
    ax_g2 = fig.add_subplot(gsg[0, 1])
    fold_metrics = pd.read_csv(TABLES / "fully_nested_model_comparison_fold_metrics.tsv", sep="\t")
    rf = model_pred[model_pred["model"].eq("Random Forest")][["donor_id", "predicted_immune_age"]].rename(columns={"predicted_immune_age": "rf"})
    ridge = model_pred[model_pred["model"].eq("Ridge")][["donor_id", "predicted_immune_age"]].rename(columns={"predicted_immune_age": "ridge"})
    en = model_pred[model_pred["model"].eq("Elastic Net")][["donor_id", "predicted_immune_age"]].rename(columns={"predicted_immune_age": "elastic_net"})
    concord = rf.merge(ridge, on="donor_id").merge(en, on="donor_id")
    lims = [min(concord[["rf", "ridge", "elastic_net"]].min()) - 1, max(concord[["rf", "ridge", "elastic_net"]].max()) + 1]
    for ax, ycol, title, color in [
        (ax_g1, "ridge", "RF vs Ridge", "#2B67B1"),
        (ax_g2, "elastic_net", "RF vs Elastic Net", "#C83E55"),
    ]:
        ax.scatter(concord["rf"], concord[ycol], s=13, color=color, alpha=0.42, linewidths=0)
        ax.plot(lims, lims, color="#555555", ls="--", lw=1)
        corr = stats.pearsonr(concord["rf"], concord[ycol]).statistic
        ax.text(0.06, 0.94, f"Pearson r = {corr:.2f}", transform=ax.transAxes, va="top", fontsize=9)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("RF prediction")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        clean_ax(ax)
    ax_g1.set_ylabel("Regularized linear-model prediction")
    ax_g2.set_ylabel("Regularized linear-model prediction")
    panel_label(ax_g1, "G")

    fig.savefig(FIGURES / "fully_nested_cv_summary.png", dpi=450, bbox_inches="tight")
    fig.savefig(FIGURES / "fully_nested_cv_summary.pdf", bbox_inches="tight")
    print(FIGURES / "fully_nested_cv_summary.png")


if __name__ == "__main__":
    main()
