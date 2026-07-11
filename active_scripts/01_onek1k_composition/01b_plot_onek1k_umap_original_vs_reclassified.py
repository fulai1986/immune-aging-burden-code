#!/usr/bin/env python3
"""Plot OneK1K UMAP with provided and analysis reclassified cell annotations."""
from __future__ import annotations

import os

import gzip
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(os.environ.get("PROJECT_ROOT", Path.cwd().parent))
AGING = PROJECT / "aging"
H5AD = PROJECT / "onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad"
FIG_DIR = AGING / "figures"
TAB_DIR = AGING / "tables"

OUT_PNG = FIG_DIR / "figure1B_onek1k_umap_original_vs_l2_guided_reclassification_publication.png"
OUT_PDF = FIG_DIR / "figure1B_onek1k_umap_original_vs_l2_guided_reclassification_publication.pdf"
OUT_TSV = TAB_DIR / "figure1B_onek1k_umap_original_vs_l2_guided_reclassification_plot_data.tsv.gz"
OUT_COUNTS = TAB_DIR / "figure1B_onek1k_umap_annotation_counts.tsv"

SEED = 20260604
MAX_PER_L2 = 4500


def read_obs_column(h5: h5py.File, col: str) -> np.ndarray:
    obj = h5["obs"][col]
    if isinstance(obj, h5py.Group):
        codes = obj["codes"][:]
        cats = [
            x.decode("utf-8") if isinstance(x, bytes) else str(x)
            for x in obj["categories"][:]
        ]
        return np.array([cats[int(i)] if i >= 0 else "NA" for i in codes], dtype=object)
    vals = obj[:]
    return np.array(
        [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in vals],
        dtype=object,
    )


def map_core_celltype(l2: str) -> str:
    cd4 = {
        "CD4 TCM",
        "CD4 Naive",
        "CD4 TEM",
        "Treg",
        "CD4 CTL",
        "CD4 Proliferating",
    }
    cd8 = {"CD8 TEM", "CD8 Naive", "CD8 TCM", "CD8 Proliferating"}
    b_cells = {"B naive", "B intermediate", "B memory", "Plasmablast"}
    nk = {"NK", "NK_CD56bright", "NK Proliferating", "ILC"}
    mono = {"CD14 Mono", "CD16 Mono"}
    if l2 in cd4:
        return "CD4 T"
    if l2 in cd8:
        return "CD8 T"
    if l2 in b_cells:
        return "B cell"
    if l2 in nk:
        return "NK cell"
    if l2 in mono:
        return "Monocyte"
    return "Other cells"


def stratified_sample(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    sampled = []
    for _, idx in df.groupby("provided_l2", sort=False).groups.items():
        idx = np.array(list(idx))
        n = min(len(idx), MAX_PER_L2)
        keep = rng.choice(idx, size=n, replace=False)
        sampled.append(df.loc[keep])
    out = pd.concat(sampled, axis=0)
    return out.sample(frac=1, random_state=SEED).reset_index(drop=True)


def lighten_other_cells(colors: dict[str, str]) -> dict[str, str]:
    out = dict(colors)
    out["Other cells"] = "#C8C8C8"
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(H5AD, "r") as h5:
        umap = h5["obsm"]["X_umap"][:]
        if umap.shape[0] == 2 and umap.shape[1] != 2:
            umap = umap.T
        l2 = read_obs_column(h5, "predicted.celltype.l2")
        cell_type = read_obs_column(h5, "cell_type")
        barcode = read_obs_column(h5, "barcode")

    df = pd.DataFrame(
        {
            "barcode": barcode,
            "UMAP_1": umap[:, 0],
            "UMAP_2": umap[:, 1],
            "provided_l2": l2,
            "provided_cell_type": cell_type,
        }
    )
    df["l2_guided_reclassification"] = [map_core_celltype(x) for x in df["provided_l2"]]

    counts = (
        df.groupby(["provided_l2", "l2_guided_reclassification"], observed=True)
        .size()
        .reset_index(name="n_cells")
        .sort_values("n_cells", ascending=False)
    )
    counts.to_csv(OUT_COUNTS, sep="\t", index=False)

    plot_df = stratified_sample(df)
    with gzip.open(OUT_TSV, "wt") as handle:
        plot_df.to_csv(handle, sep="\t", index=False)

    l2_order = counts.groupby("provided_l2")["n_cells"].sum().sort_values(ascending=False).index
    tab20 = list(mpl.colormaps["tab20"].colors)
    tab20b = list(mpl.colormaps["tab20b"].colors)
    tab20c = list(mpl.colormaps["tab20c"].colors)
    pool = [mpl.colors.to_hex(c) for c in tab20 + tab20b + tab20c]
    l2_palette = {name: pool[i % len(pool)] for i, name in enumerate(l2_order)}

    core_order = ["CD4 T", "CD8 T", "NK cell", "B cell", "Monocyte", "Other cells"]
    core_palette = lighten_other_cells(
        {
            "CD4 T": "#2F6DB5",
            "CD8 T": "#E0762F",
            "NK cell": "#188A6A",
            "B cell": "#7A65B8",
            "Monocyte": "#C23C86",
        }
    )

    plot_df["_l2_n"] = plot_df["provided_l2"].map(df["provided_l2"].value_counts())
    plot_df["_core_n"] = plot_df["l2_guided_reclassification"].map(
        df["l2_guided_reclassification"].value_counts()
    )
    l2_draw = plot_df.sort_values("_l2_n", ascending=False)
    core_draw = plot_df.sort_values("_core_n", ascending=False)

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 5.7), constrained_layout=False)
    fig.subplots_adjust(left=0.035, right=0.985, top=0.78, bottom=0.22, wspace=-0.04)

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    for label in reversed(l2_order):
        sub = l2_draw[l2_draw["provided_l2"] == label]
        axes[0].scatter(
            sub["UMAP_1"],
            sub["UMAP_2"],
            s=0.55,
            c=l2_palette[label],
            alpha=0.75,
            linewidths=0,
            rasterized=True,
            label=label,
        )

    for label in reversed(core_order):
        sub = core_draw[core_draw["l2_guided_reclassification"] == label]
        if sub.empty:
            continue
        alpha = 0.28 if label == "Other cells" else 0.78
        size = 0.42 if label == "Other cells" else 0.75
        axes[1].scatter(
            sub["UMAP_1"],
            sub["UMAP_2"],
            s=size,
            c=core_palette[label],
            alpha=alpha,
            linewidths=0,
            rasterized=True,
            label=label,
        )

    axes[0].set_title("Provided annotation", loc="left", fontsize=12.5, fontweight="bold", pad=12)
    axes[1].set_title("L2-guided reclassification", loc="left", fontsize=12.5, fontweight="bold", pad=12)
    axes[0].text(
        0,
        1.01,
        "OneK1K predicted.celltype.l2, 31 labels",
        transform=axes[0].transAxes,
        fontsize=8.6,
        color="#5B5B5B",
    )
    axes[1].text(
        0,
        1.01,
        "Core immune classes used for composition burden",
        transform=axes[1].transAxes,
        fontsize=8.6,
        color="#5B5B5B",
    )

    fig.suptitle(
        "OneK1K PBMC UMAP: original annotation versus L2-guided immune classes",
        x=0.035,
        y=0.985,
        ha="left",
        fontsize=14.5,
        fontweight="bold",
    )
    fig.text(
        0.035,
        0.94,
        f"Balanced display from 1,248,980 cells; max {MAX_PER_L2:,} cells per provided L2 label plotted",
        ha="left",
        va="top",
        fontsize=9.5,
        color="#4F4F4F",
    )

    left_handles, left_labels = axes[0].get_legend_handles_labels()
    order_lookup = {v: i for i, v in enumerate(l2_order)}
    left = sorted(zip(left_handles, left_labels), key=lambda x: order_lookup.get(x[1], 999))
    axes[0].legend(
        [h for h, _ in left],
        [l for _, l in left],
        loc="lower left",
        bbox_to_anchor=(0.0, -0.13),
        ncol=4,
        frameon=False,
        fontsize=5.9,
        handletextpad=0.25,
        columnspacing=0.8,
        markerscale=4.5,
    )
    axes[1].legend(
        loc="lower left",
        bbox_to_anchor=(0.0, -0.13),
        ncol=3,
        frameon=False,
        fontsize=7.4,
        handletextpad=0.3,
        columnspacing=1.0,
        markerscale=5.0,
    )

    for ext, out in [("png", OUT_PNG), ("pdf", OUT_PDF)]:
        fig.savefig(out, dpi=450 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_TSV}")
    print(f"Wrote {OUT_COUNTS}")
    print(f"Plotted cells: {len(plot_df):,} / source cells: {len(df):,}")


if __name__ == "__main__":
    main()
