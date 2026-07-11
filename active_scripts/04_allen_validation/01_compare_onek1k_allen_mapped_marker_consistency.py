#!/usr/bin/env python3
"""Compare marker consistency after mapping OneK1K and Allen to shared immune groups.

Outputs:
- broad-lineage marker score table for OneK1K and Allen
- naive CD4/CD8 marker score table when subtype-level inputs are available
- publication-style QC figure
"""
from __future__ import annotations

import os

import math
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse, stats
from scipy.io import mmread


ROOT = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
OUT = ROOT / "annotation_marker_qc"
TAB = OUT / "tables"
FIG = OUT / "figures"
REPORT = OUT / "reports"

ONEK_DIR = ROOT / "official_aucell_inputs"
ONEK_H5AD = Path(os.environ["ONEK1K_H5AD"])
ALLEN_BROAD = ROOT / "external_rf_highlow_pathway" / "allen_5lineage_pseudobulk"
ALLEN_L3_MAPPING = ALLEN_BROAD / "lineage_l3_mapping.tsv"
ALLEN_H5AD = Path(os.environ["ALLEN_PSEUDOBULK_H5AD"])


BROAD_MARKERS = {
    "CD4_T": ["CD3D", "CD3E", "TRAC", "CD4"],
    "CD8_T": ["CD3D", "CD3E", "TRAC", "CD8A"],
    "NK": ["NKG7", "GNLY", "PRF1", "KLRD1"],
    "B": ["MS4A1", "CD79A", "CD79B", "CD19"],
    "Mono": ["LYZ", "LST1", "S100A8", "S100A9", "CD14"],
}

ONEK_L2_TO_BROAD = {
    "CD4_T": ["CD4 CTL", "CD4 Naive", "CD4 Proliferating", "CD4 TCM", "CD4 TEM", "Treg"],
    "CD8_T": ["CD8 Naive", "CD8 Proliferating", "CD8 TCM", "CD8 TEM"],
    "NK": ["NK", "NK Proliferating", "NK_CD56bright"],
    "B": ["B intermediate", "B memory", "B naive", "Plasmablast"],
    "Mono": ["CD14 Mono", "CD16 Mono"],
}

NAIVE_MARKER_GENES = ["CCR7", "LEF1", "TCF7", "IL7R", "SELL", "LTB"]

ONEK_NAIVE_LABELS = {
    "naive_CD4": ("CD4_T", ["CD4 Naive"]),
    "naive_CD8": ("CD8_T", ["CD8 Naive"]),
}

ALLEN_NAIVE_L3 = {
    "naive_CD4": ["Core naive CD4 T cell", "ISG+ naive CD4 T cell", "SOX4+ naive CD4 T cell", "Naive CD4 Treg"],
    "naive_CD8": ["Core naive CD8 T cell", "ISG+ naive CD8 T cell", "SOX4+ naive CD8 T cell"],
}


def read_gene_expr_matrix(path: Path, matrix_name: str) -> tuple[pd.Index, sparse.spmatrix]:
    genes = pd.read_csv(path / "genes.tsv", sep="\t")["gene"].astype(str)
    mtx = mmread(path / matrix_name).tocsr().astype(np.float32)
    return pd.Index(genes), mtx


def mean_by_rows(matrix: sparse.spmatrix, rows: np.ndarray | None = None) -> np.ndarray:
    if rows is None:
        x = matrix
    else:
        x = matrix[:, rows]
    return np.asarray(x.mean(axis=1)).ravel()


def decode(node):
    if isinstance(node, h5py.Dataset):
        arr = node[:]
        if arr.dtype.kind in {"S", "O"}:
            return np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr], dtype=object)
        return arr
    codes = node["codes"][:].astype(np.int64)
    cats = node["categories"][:]
    cats = np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in cats], dtype=object)
    out = np.full(codes.shape, None, dtype=object)
    ok = codes >= 0
    out[ok] = cats[codes[ok]]
    return out


def read_sparse_group(group: h5py.Group) -> sparse.spmatrix:
    shape = tuple(group.attrs["shape"])
    data = group["data"][:]
    indices = group["indices"][:]
    indptr = group["indptr"][:]
    if len(indptr) == shape[0] + 1:
        return sparse.csr_matrix((data, indices, indptr), shape=shape)
    if len(indptr) == shape[1] + 1:
        return sparse.csc_matrix((data, indices, indptr), shape=shape)
    raise ValueError(f"Cannot infer sparse format for shape={shape} and indptr length={len(indptr)}")


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    vals = df.to_numpy(float)
    mu = np.nanmean(vals, axis=1, keepdims=True)
    sd = np.nanstd(vals, axis=1, keepdims=True)
    sd[sd == 0] = np.nan
    z = (vals - mu) / sd
    return pd.DataFrame(z, index=df.index, columns=df.columns)


def marker_score(expr: pd.Series, genes: list[str]) -> tuple[float, int, str]:
    present = [g for g in genes if g in expr.index]
    if not present:
        return np.nan, 0, ""
    return float(expr.loc[present].mean()), len(present), ",".join(present)


def load_onek_broad_means() -> pd.DataFrame:
    """Load OneK1K marker means from full cellxgene h5ad.

    The AUCell input matrices are intentionally gene-subsetted and therefore
    cannot support classic CD3/CD4/CD8 marker QC. This function streams the
    full h5ad CSR matrix and extracts only the canonical marker genes.
    """

    if not ONEK_H5AD.exists():
        raise FileNotFoundError(f"OneK1K h5ad not found: {ONEK_H5AD}")

    marker_genes = sorted({gene for genes in BROAD_MARKERS.values() for gene in genes})
    groups = ["CD4_T", "CD8_T", "NK", "B", "Mono"]
    with h5py.File(ONEK_H5AD, "r") as h5:
        gene_symbols = pd.Index(decode(h5["var"]["feature_name"]).astype(str))
        gene_to_idx = {g: i for i, g in enumerate(gene_symbols)}
        present = [g for g in marker_genes if g in gene_to_idx]
        marker_idx = np.asarray([gene_to_idx[g] for g in present], dtype=np.int64)

        l2 = pd.Series(decode(h5["obs"]["predicted.celltype.l2"]).astype(str))
        cell_group = pd.Series(pd.NA, index=l2.index, dtype="object")
        for broad, labels in ONEK_L2_TO_BROAD.items():
            cell_group.loc[l2.isin(labels)] = broad

        group_to_code = {g: i for i, g in enumerate(groups)}
        codes = cell_group.map(group_to_code).fillna(-1).astype(int).to_numpy()
        sums = np.zeros((len(groups), len(present)), dtype=np.float64)
        counts = np.zeros(len(groups), dtype=np.int64)

        x = h5["X"]
        shape = tuple(x.attrs["shape"])
        indptr = x["indptr"]
        chunk_size = 12000
        for start in range(0, shape[0], chunk_size):
            end = min(start + chunk_size, shape[0])
            d0 = int(indptr[start])
            d1 = int(indptr[end])
            local_indptr = indptr[start : end + 1] - d0
            chunk = sparse.csr_matrix(
                (x["data"][d0:d1], x["indices"][d0:d1], local_indptr),
                shape=(end - start, shape[1]),
            )
            marker_chunk = chunk[:, marker_idx]
            chunk_codes = codes[start:end]
            for group, code in group_to_code.items():
                mask = chunk_codes == code
                if not np.any(mask):
                    continue
                sums[code, :] += np.asarray(marker_chunk[mask, :].sum(axis=0)).ravel()
                counts[code] += int(mask.sum())

    means = sums / counts[:, None]
    return pd.DataFrame(means.T, index=present, columns=groups)


def load_allen_broad_means() -> pd.DataFrame:
    marker_genes = sorted({gene for genes in BROAD_MARKERS.values() for gene in genes})
    if ALLEN_H5AD.exists() and ALLEN_L3_MAPPING.exists():
        l3_map = pd.read_csv(ALLEN_L3_MAPPING, sep="\t")
        with h5py.File(ALLEN_H5AD, "r") as h5:
            genes = pd.Index(decode(h5["var"]["_index"]).astype(str))
            gene_to_idx = {g: i for i, g in enumerate(genes)}
            present = [g for g in marker_genes if g in gene_to_idx]
            marker_idx = np.asarray([gene_to_idx[g] for g in present], dtype=np.int64)
            obs = pd.DataFrame(
                {
                    "row": np.arange(h5["layers"]["means"].attrs["shape"][0]),
                    "AIFI_L3": decode(h5["obs"]["AIFI_L3"]).astype(str),
                    "n_cells": decode(h5["obs"]["n_cells"]).astype(float),
                }
            )
            means = read_sparse_group(h5["layers"]["means"])[:, marker_idx].astype(np.float32)
        rows = []
        for lineage in ["CD4_T", "CD8_T", "NK", "B", "Mono"]:
            labels = l3_map.loc[l3_map["lineage"].eq(lineage), "AIFI_L3"].astype(str).tolist()
            sdf = obs[obs["AIFI_L3"].isin(labels)].copy()
            weights = sdf["n_cells"].to_numpy(float)
            profile = (means[sdf["row"].to_numpy(int), :].multiply(weights[:, None]).sum(axis=0) / weights.sum()).A1
            rows.append(pd.Series(profile, index=present, name=lineage))
        return pd.DataFrame(rows).T

    genes, mat = read_gene_expr_matrix(ALLEN_BROAD, "expr_genes_by_profiles.mtx")
    profiles = pd.read_csv(ALLEN_BROAD / "profiles.tsv", sep="\t")
    rows = []
    for lineage in ["CD4_T", "CD8_T", "NK", "B", "Mono"]:
        idx = np.flatnonzero(profiles["lineage"].eq(lineage).to_numpy())
        rows.append(pd.Series(mean_by_rows(mat, idx), index=genes, name=lineage))
    return pd.DataFrame(rows).T


def load_onek_naive_contrast_means() -> pd.DataFrame:
    rows = []
    for group, (lineage, labels) in ONEK_NAIVE_LABELS.items():
        genes, mat = read_gene_expr_matrix(ONEK_DIR / lineage, "expr_genes_by_cells.mtx")
        cells = pd.read_csv(ONEK_DIR / lineage / "cells.tsv", sep="\t")
        naive_idx = np.flatnonzero(cells["predicted_celltype_l2"].isin(labels).to_numpy())
        non_idx = np.flatnonzero(~cells["predicted_celltype_l2"].isin(labels).to_numpy())
        rows.append(pd.Series(mean_by_rows(mat, naive_idx), index=genes, name=f"{group}_naive"))
        rows.append(pd.Series(mean_by_rows(mat, non_idx), index=genes, name=f"{group}_non_naive"))
    return pd.DataFrame(rows).T


def load_allen_l3_naive_contrast_means() -> pd.DataFrame | None:
    if not ALLEN_H5AD.exists():
        return None
    with h5py.File(ALLEN_H5AD, "r") as h5:
        genes = pd.Index(decode(h5["var"]["_index"]).astype(str))
        obs = pd.DataFrame(
            {
                "row": np.arange(h5["layers"]["means"].attrs["shape"][0]),
                "AIFI_L3": decode(h5["obs"]["AIFI_L3"]).astype(str),
                "n_cells": decode(h5["obs"]["n_cells"]).astype(float),
            }
        )
        means = read_sparse_group(h5["layers"]["means"])
    lineage_l3 = {
        "naive_CD4": [
            "CM CD4 T cell",
            "Core naive CD4 T cell",
            "GZMB- CD27+ EM CD4 T cell",
            "GZMB- CD27- EM CD4 T cell",
            "GZMK+ memory CD4 Treg",
            "ISG+ memory CD4 T cell",
            "ISG+ naive CD4 T cell",
            "KLRB1+ memory CD4 Treg",
            "KLRF1- GZMB+ CD27- memory CD4 T cell",
            "Memory CD4 Treg",
            "Naive CD4 Treg",
            "SOX4+ naive CD4 T cell",
        ],
        "naive_CD8": [
            "CM CD8 T cell",
            "Core naive CD8 T cell",
            "GZMK+ CD27+ EM CD8 T cell",
            "GZMK- CD27+ EM CD8 T cell",
            "ISG+ memory CD8 T cell",
            "ISG+ naive CD8 T cell",
            "KLRB1+ memory CD8 Treg",
            "KLRF1+ GZMB+ CD27- EM CD8 T cell",
            "KLRF1- GZMB+ CD27- EM CD8 T cell",
            "Memory CD8 Treg",
            "SOX4+ naive CD8 T cell",
        ],
    }
    rows = []
    for group, l3s in ALLEN_NAIVE_L3.items():
        lineage_rows = obs[obs["AIFI_L3"].isin(lineage_l3[group])].copy()
        naive_rows = lineage_rows[lineage_rows["AIFI_L3"].isin(l3s)].copy()
        non_rows = lineage_rows[~lineage_rows["AIFI_L3"].isin(l3s)].copy()
        if naive_rows.empty or non_rows.empty:
            continue
        for suffix, sdf in [("naive", naive_rows), ("non_naive", non_rows)]:
            weights = sdf["n_cells"].to_numpy(float)
            mat = means[sdf["row"].to_numpy(int), :].astype(np.float32)
            profile = (mat.multiply(weights[:, None]).sum(axis=0) / weights.sum()).A1
            rows.append(pd.Series(profile, index=genes, name=f"{group}_{suffix}"))
    if not rows:
        return None
    return pd.DataFrame(rows).T


def score_naive_contrast(dataset: str, expr_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lineage in ["naive_CD4", "naive_CD8"]:
        naive_col = f"{lineage}_naive"
        non_col = f"{lineage}_non_naive"
        if naive_col not in expr_df.columns or non_col not in expr_df.columns:
            continue
        naive_score, n1, matched1 = marker_score(expr_df[naive_col], NAIVE_MARKER_GENES)
        non_score, n2, matched2 = marker_score(expr_df[non_col], NAIVE_MARKER_GENES)
        rows.append(
            {
                "dataset": dataset,
                "lineage": lineage,
                "naive_marker_score_naive_subset": naive_score,
                "naive_marker_score_non_naive_subset": non_score,
                "delta_naive_minus_non_naive": naive_score - non_score,
                "log2_ratio_naive_vs_non_naive": math.log2((naive_score + 1e-6) / (non_score + 1e-6)),
                "n_marker_genes_matched": min(n1, n2),
                "matched_genes": matched1 if matched1 else matched2,
            }
        )
    return pd.DataFrame(rows)


def score_marker_panel(dataset: str, expr_df: pd.DataFrame, marker_sets: dict[str, list[str]], groups: list[str]) -> pd.DataFrame:
    rows = []
    for marker_set, genes in marker_sets.items():
        for group in groups:
            if group not in expr_df.columns:
                continue
            score, n, matched = marker_score(expr_df[group], genes)
            rows.append(
                {
                    "dataset": dataset,
                    "marker_set": marker_set,
                    "mapped_group": group,
                    "mean_expression": score,
                    "n_marker_genes_matched": n,
                    "matched_genes": matched,
                }
            )
    out = pd.DataFrame(rows)
    out["within_marker_z"] = out.groupby(["dataset", "marker_set"])["mean_expression"].transform(
        lambda x: (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) > 0 else np.nan)
    )
    out["is_expected_group"] = out["marker_set"].eq(out["mapped_group"])
    return out


def specificity_summary(one_z: pd.DataFrame, allen_z: pd.DataFrame) -> pd.DataFrame:
    common = one_z.index.intersection(allen_z.index)
    groups = [g for g in ["CD4_T", "CD8_T", "NK", "B", "Mono"] if g in one_z.columns and g in allen_z.columns]
    rows = []
    for g in groups:
        x = one_z.loc[common, g].to_numpy(float)
        y = allen_z.loc[common, g].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        rows.append(
            {
                "mapped_group": g,
                "n_common_genes": int(ok.sum()),
                "pearson_r_all_genes": float(stats.pearsonr(x[ok], y[ok]).statistic) if ok.sum() > 2 else np.nan,
                "spearman_r_all_genes": float(stats.spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 2 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    show = df.copy()
    for col in show.columns:
        if pd.api.types.is_numeric_dtype(show[col]):
            show[col] = show[col].map(lambda x: "" if pd.isna(x) else format(float(x), floatfmt))
        else:
            show[col] = show[col].astype(str)
    rows = ["| " + " | ".join(show.columns) + " |", "| " + " | ".join(["---"] * len(show.columns)) + " |"]
    rows.extend("| " + " | ".join(row) + " |" for row in show.to_numpy())
    return "\n".join(rows)


def plot_results(broad_scores: pd.DataFrame, naive_contrast: pd.DataFrame | None, spec: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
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
    fig = plt.figure(figsize=(10.8, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.25, 1.0], height_ratios=[1.0, 0.95], wspace=0.42, hspace=0.52)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    groups = ["CD4_T", "CD8_T", "NK", "B", "Mono"]
    labels = ["CD4 T", "CD8 T", "NK", "B", "Mono"]
    for ax, dataset, title in [(ax1, "OneK1K", "OneK1K mapped groups"), (ax2, "Allen", "Allen mapped groups")]:
        mat = (
            broad_scores[broad_scores["dataset"].eq(dataset)]
            .pivot(index="marker_set", columns="mapped_group", values="within_marker_z")
            .loc[groups, groups]
        )
        sns.heatmap(
            mat,
            ax=ax,
            cmap="RdBu_r",
            center=0,
            vmin=-1.8,
            vmax=1.8,
            cbar=dataset == "Allen",
            cbar_kws={"label": "Marker-set z score", "shrink": 0.75},
            linewidths=0.5,
            linecolor="white",
            square=True,
        )
        ax.set_title(title, loc="left", fontweight="bold", pad=8)
        ax.set_xlabel("Mapped group")
        ax.set_ylabel("Canonical marker set")
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticklabels(labels, rotation=0)

    sp = spec.set_index("mapped_group").loc[groups]
    ax3.barh(np.arange(len(groups)), sp["spearman_r_all_genes"], color="#4C78A8", height=0.62)
    ax3.set_yticks(np.arange(len(groups)))
    ax3.set_yticklabels(labels)
    ax3.set_xlim(0, 1)
    ax3.set_xlabel("Spearman r")
    ax3.set_title("Expression-profile\nconcordance", loc="left", fontweight="bold", pad=8)
    ax3.spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(sp["spearman_r_all_genes"]):
        ax3.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8)

    if naive_contrast is not None and not naive_contrast.empty:
        naive_groups = ["naive_CD4", "naive_CD8"]
        naive_labels = ["Naive CD4", "Naive CD8"]
        for ax, dataset, title in [(ax4, "OneK1K", "OneK1K naive subsets"), (ax5, "Allen", "Allen naive AIFI_L3 subsets")]:
            d = naive_contrast[naive_contrast["dataset"].eq(dataset)].set_index("lineage").reindex(naive_groups)
            mat = pd.DataFrame(
                {
                    "Naive subset": d["naive_marker_score_naive_subset"].to_numpy(float),
                    "Non-naive subset": d["naive_marker_score_non_naive_subset"].to_numpy(float),
                },
                index=naive_labels,
            )
            mat = (mat - mat.mean(axis=1).to_numpy()[:, None]) / mat.std(axis=1, ddof=0).replace(0, np.nan).to_numpy()[:, None]
            sns.heatmap(
                mat,
                ax=ax,
                cmap="RdBu_r",
                center=0,
                vmin=-1.2,
                vmax=1.2,
                cbar=dataset == "Allen",
                cbar_kws={"label": "Within-lineage z score", "shrink": 0.75},
                linewidths=0.5,
                linecolor="white",
                square=False,
            )
            ax.set_title(title, loc="left", fontweight="bold", pad=8)
            ax.set_xlabel("")
            ax.set_ylabel("Lineage")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
            ax.set_yticklabels(naive_labels, rotation=0)
        x = np.arange(len(naive_groups))
        width = 0.35
        for off, dataset, color in [(-width / 2, "OneK1K", "#4C78A8"), (width / 2, "Allen", "#E45756")]:
            vals = (
                naive_contrast[naive_contrast["dataset"].eq(dataset)]
                .set_index("lineage")
                .reindex(naive_groups)["log2_ratio_naive_vs_non_naive"]
            )
            ax6.bar(x + off, vals, width=width, color=color, label=dataset)
        ax6.set_xticks(x)
        ax6.set_xticklabels(naive_labels, rotation=30, ha="right")
        ax6.axhline(0, color="#555555", lw=0.8, ls="--")
        ax6.set_ylabel("log2 naive / non-naive")
        ax6.set_title("Naive-marker\nenrichment", loc="left", fontweight="bold", pad=8)
        ax6.legend(frameon=False, fontsize=8)
        ax6.spines[["top", "right"]].set_visible(False)
    else:
        for ax in [ax4, ax5, ax6]:
            ax.axis("off")
        ax4.text(0, 0.5, "Subtype-level naive expression was not available.", ha="left", va="center")

    for label, ax in zip(["A", "B", "C", "D", "E", "F"], [ax1, ax2, ax3, ax4, ax5, ax6]):
        ax.text(-0.18, 1.12, label, transform=ax.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")

    fig.suptitle("Marker consistency after OneK1K-Allen annotation mapping", x=0.02, y=0.995, ha="left", fontsize=14, fontweight="bold")
    fig.savefig(out_png, dpi=450, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    onek_broad = load_onek_broad_means()
    allen_broad = load_allen_broad_means()
    common_genes = onek_broad.index.intersection(allen_broad.index)
    onek_broad = onek_broad.loc[common_genes]
    allen_broad = allen_broad.loc[common_genes]

    onek_broad.to_csv(TAB / "onek1k_mapped_broad_lineage_mean_expression.tsv", sep="\t")
    allen_broad.to_csv(TAB / "allen_mapped_broad_lineage_mean_expression.tsv", sep="\t")

    broad_scores = pd.concat(
        [
            score_marker_panel("OneK1K", onek_broad, BROAD_MARKERS, ["CD4_T", "CD8_T", "NK", "B", "Mono"]),
            score_marker_panel("Allen", allen_broad, BROAD_MARKERS, ["CD4_T", "CD8_T", "NK", "B", "Mono"]),
        ],
        ignore_index=True,
    )
    broad_scores.to_csv(TAB / "mapped_broad_lineage_canonical_marker_scores.tsv", sep="\t", index=False)

    spec = specificity_summary(zscore_rows(onek_broad), zscore_rows(allen_broad))
    spec.to_csv(TAB / "mapped_broad_lineage_expression_concordance.tsv", sep="\t", index=False)

    naive_contrast = None
    try:
        onek_naive = load_onek_naive_contrast_means()
        allen_naive = load_allen_l3_naive_contrast_means()
        if allen_naive is not None:
            common_naive = onek_naive.index.intersection(allen_naive.index)
            onek_naive = onek_naive.loc[common_naive]
            allen_naive = allen_naive.loc[common_naive]
            onek_naive.to_csv(TAB / "onek1k_naive_subset_mean_expression.tsv", sep="\t")
            allen_naive.to_csv(TAB / "allen_naive_aifi_l3_subset_mean_expression.tsv", sep="\t")
            naive_contrast = pd.concat(
                [
                    score_naive_contrast("OneK1K", onek_naive),
                    score_naive_contrast("Allen", allen_naive),
                ],
                ignore_index=True,
            )
            naive_contrast.to_csv(TAB / "mapped_naive_cd4_cd8_canonical_marker_scores.tsv", sep="\t", index=False)
    except Exception as e:
        (REPORT / "naive_marker_qc_error.txt").write_text(str(e) + "\n")
        naive_contrast = None

    plot_results(
        broad_scores,
        naive_contrast,
        spec,
        FIG / "onek1k_allen_mapped_marker_consistency_qc.png",
        FIG / "onek1k_allen_mapped_marker_consistency_qc.pdf",
    )

    expected = broad_scores[broad_scores["is_expected_group"]].copy()
    expected_summary = expected.pivot(index="marker_set", columns="dataset", values="within_marker_z")
    report = [
        "# OneK1K-Allen mapped marker consistency QC",
        "",
        "This analysis compares marker consistency after mapping OneK1K predicted.celltype.l2 and Allen AIFI_L3 annotations to common analysis groups.",
        "",
        "## Broad-lineage canonical-marker profile concordance",
        "",
        markdown_table(spec, ".3f"),
        "",
        "## Expected broad-lineage canonical marker z scores",
        "",
        markdown_table(expected_summary.reset_index(), ".3f"),
        "",
    ]
    if naive_contrast is not None:
        report += [
            "## Naive CD4/CD8 marker enrichment",
            "",
            markdown_table(naive_contrast, ".3f"),
            "",
            "Naive enrichment is calculated within each lineage as naive-subset marker score relative to non-naive cells from the same lineage. Allen naive subsets were reconstructed from AIFI_L3 pseudobulk categories, not from a OneK1K-style reclustering.",
            "",
        ]
    report += [
        "## Interpretation",
        "",
        "High diagonal marker activity supports broad biological consistency after feature-level mapping. This does not imply identical clustering pipelines or one-to-one subtype equivalence.",
        "",
    ]
    (REPORT / "onek1k_allen_mapped_marker_consistency_qc.md").write_text("\n".join(report))
    print("Wrote marker consistency QC outputs to", OUT)

if __name__ == "__main__":
    main()
