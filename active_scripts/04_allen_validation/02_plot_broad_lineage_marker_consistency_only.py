#!/usr/bin/env python3
"""Plot broad-lineage marker consistency only.

This figure is designed to answer whether the same canonical marker panel
supports the mapped CD4 T, CD8 T, NK, B, and monocyte identities in OneK1K
and Allen after annotation harmonization.
"""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(os.environ.get("ANNOTATION_QC_DIR", Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd())) / "annotation_marker_qc"))
TAB = ROOT / "tables"
FIG = ROOT / "figures"
REPORT = ROOT / "reports"

MARKER_GENES = {
    "CD4_T": "CD3D, CD3E, TRAC, CD4",
    "CD8_T": "CD3D, CD3E, TRAC, CD8A",
    "NK": "NKG7, GNLY, PRF1, KLRD1",
    "B": "MS4A1, CD79A, CD79B, CD19",
    "Mono": "LYZ, LST1, S100A8, S100A9, CD14",
}

GROUPS = ["CD4_T", "CD8_T", "NK", "B", "Mono"]
GROUP_LABELS = ["CD4 T", "CD8 T", "NK", "B", "Mono"]


def main() -> None:
    scores = pd.read_csv(TAB / "mapped_broad_lineage_canonical_marker_scores.tsv", sep="\t")
    spec = pd.read_csv(TAB / "mapped_broad_lineage_expression_concordance.tsv", sep="\t")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(12.0, 6.35))
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[0.72, 2.25],
        width_ratios=[1.08, 1.08, 0.82],
        hspace=0.34,
        wspace=0.48,
    )
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])
    ax3 = fig.add_subplot(gs[1, 2])

    ax0.axis("off")
    colors = ["#2F6FB0", "#E07B39", "#1B8A68", "#7A63B8", "#C13B88"]
    ax0.set_title("Shared canonical marker panel used in both cohorts", loc="left", fontweight="bold", pad=4)
    table_data = [[label, MARKER_GENES[group]] for group, label in zip(GROUPS, GROUP_LABELS)]
    table = ax0.table(
        cellText=table_data,
        colLabels=["Mapped group", "Canonical markers"],
        colWidths=[0.16, 0.84],
        loc="center",
        cellLoc="left",
        bbox=[0.04, 0.00, 0.92, 0.70],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.3)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.35)
        cell.set_edgecolor("#d7d7d7")
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f2f2f2")
        elif col == 0:
            color = colors[row - 1]
            cell.set_text_props(weight="bold", color="#1f1f1f")
            cell.set_facecolor(color + "24")
        else:
            cell.set_facecolor("#ffffff")

    for ax, dataset, title in [(ax1, "OneK1K", "OneK1K mapped groups"), (ax2, "Allen", "Allen mapped groups")]:
        mat = (
            scores[scores["dataset"].eq(dataset)]
            .pivot(index="marker_set", columns="mapped_group", values="within_marker_z")
            .loc[GROUPS, GROUPS]
        )
        sns.heatmap(
            mat,
            ax=ax,
            cmap="RdBu_r",
            center=0,
            vmin=-1.8,
            vmax=1.8,
            cbar=False,
            linewidths=0.55,
            linecolor="white",
            square=True,
        )
        ax.set_title(title, loc="left", fontweight="bold", pad=8)
        ax.set_xlabel("Mapped cell group")
        ax.set_ylabel("Canonical marker set")
        ax.set_xticklabels(GROUP_LABELS, rotation=30, ha="right")
        ax.set_yticklabels(GROUP_LABELS, rotation=0)

    norm = mpl.colors.Normalize(vmin=-1.8, vmax=1.8)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap="RdBu_r")
    sm.set_array([])
    cax = ax2.inset_axes([1.08, 0.02, 0.045, 0.86])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Marker-set z score", fontsize=8)
    cbar.ax.tick_params(labelsize=8, length=2.5, width=0.7)

    sp = spec.set_index("mapped_group").loc[GROUPS]
    y_pos = range(len(GROUPS))
    ax3.barh(y_pos, sp["spearman_r_all_genes"], color=colors, height=0.62, alpha=0.86)
    ax3.set_yticks(range(len(GROUPS)))
    ax3.set_yticklabels(GROUP_LABELS)
    ax3.set_xlim(0, 1)
    ax3.set_xlabel("Spearman r")
    ax3.set_title("Canonical-marker profile\nconcordance", loc="left", fontweight="bold", pad=8)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.grid(axis="x", color="#e9e9e9", linewidth=0.7)
    ax3.set_axisbelow(True)
    ax3.invert_yaxis()
    for i, v in enumerate(sp["spearman_r_all_genes"]):
        ax3.text(min(v + 0.025, 0.96), i, f"{v:.2f}", va="center", fontsize=8.3)

    label_positions = {
        "A": (-0.05, 1.10),
        "B": (-0.10, 1.10),
        "C": (-0.10, 1.10),
        "D": (-0.16, 1.10),
    }
    for label, ax in zip(["A", "B", "C", "D"], [ax0, ax1, ax2, ax3]):
        x, y = label_positions[label]
        ax.text(x, y, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")

    fig.suptitle(
        "Shared canonical markers support OneK1K-Allen broad-lineage mapping",
        x=0.035,
        y=0.982,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.89)
    out_png = FIG / "onek1k_allen_shared_marker_broad_lineage_qc.png"
    out_pdf = FIG / "onek1k_allen_shared_marker_broad_lineage_qc.pdf"
    fig.savefig(out_png, dpi=450, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    expected = scores[scores["is_expected_group"]].pivot(index="marker_set", columns="dataset", values="within_marker_z")
    report = [
        "# Shared broad-lineage marker QC",
        "",
        "This QC uses the same canonical marker panel in OneK1K and Allen after mapping both annotation systems to CD4 T, CD8 T, NK, B, and monocyte compartments.",
        "",
        "The heatmaps show within-marker-set z scores across mapped groups. Strong diagonal signal indicates that the expected marker set is highest in the corresponding mapped group.",
        "",
        "## Expected diagonal marker scores",
        "",
        expected.reset_index().to_csv(sep="\t", index=False),
        "",
        "## OneK1K-Allen canonical-marker profile concordance",
        "",
        spec.to_csv(sep="\t", index=False),
        "",
        "Interpretation: this supports broad-lineage biological consistency after feature-level mapping. It does not mean that OneK1K predicted.celltype.l2 and Allen AIFI_L3 were produced by the same clustering algorithm.",
        "",
    ]
    (REPORT / "onek1k_allen_shared_marker_broad_lineage_qc.md").write_text("\n".join(report))
    print(out_png)


if __name__ == "__main__":
    main()
