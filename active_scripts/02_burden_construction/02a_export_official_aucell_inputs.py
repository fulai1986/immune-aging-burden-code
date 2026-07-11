#!/usr/bin/env python3
"""Export fresh single-cell matrices for official Bioconductor AUCell.

The exported matrices are built from the OneK1K h5ad, not from previous module
score outputs. Each analysis group contains one broad lineage, the relevant
module genes, and a fixed set of background genes chosen from h5ad variable-gene
statistics.
"""
from __future__ import annotations


import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite


L2_TO_LINEAGE = {
    "CD4 Naive": "CD4_T",
    "CD4 TCM": "CD4_T",
    "CD4 TEM": "CD4_T",
    "CD4 CTL": "CD4_T",
    "CD4 Proliferating": "CD4_T",
    "Treg": "CD4_T",
    "CD8 Naive": "CD8_T",
    "CD8 TCM": "CD8_T",
    "CD8 TEM": "CD8_T",
    "CD8 Proliferating": "CD8_T",
    "NK": "NK",
    "NK_CD56bright": "NK",
    "NK Proliferating": "NK",
    "ILC": "NK",
    "B naive": "B",
    "B memory": "B",
    "B intermediate": "B",
    "Plasmablast": "B",
    "CD14 Mono": "Mono",
    "CD16 Mono": "Mono",
    "cDC1": "DC",
    "cDC2": "DC",
    "pDC": "DC",
    "MAIT": "Other",
    "gdT": "Other",
    "dnT": "Other",
    "HSPC": "Other",
    "Platelet": "Other",
    "Eryth": "Other",
    "Doublet": "Other",
    "ASDC": "Other",
}

GENE_SETS = {
    "naive_lymphoid_quiescence": ["CCR7", "LEF1", "TCF7", "IL7R", "SELL", "LTB"],
    "cytotoxicity": ["NKG7", "GNLY", "PRF1", "GZMB", "GZMK", "CTSW"],
    "interferon_response": ["ISG15", "IFI6", "IFIT1", "IFIT3", "MX1", "OAS1", "STAT1", "IRF7"],
    "tnf_nfkb_inflammation": ["TNF", "NFKBIA", "NFKBIZ", "REL", "JUNB", "FOS", "CXCL8", "IL1B"],
    "B_aging_CD5_like": ["CD5", "ITGAX", "TBX21", "FCRL5", "FCRL4", "SIGLEC6", "LILRB1", "ZEB2"],
}

FEATURES = [
    ("naive_CD4_loss_state", "CD4_T", "naive_lymphoid_quiescence", -1),
    ("naive_CD8_loss_state", "CD8_T", "naive_lymphoid_quiescence", -1),
    ("cytotoxic_CD8_burden", "CD8_T", "cytotoxicity", 1),
    ("cytotoxic_NK_burden", "NK", "cytotoxicity", 1),
    ("ISG_mono_burden", "Mono", "interferon_response", 1),
    ("inflammatory_mono_burden", "Mono", "tnf_nfkb_inflammation", 1),
    ("B_aging_burden", "B", "B_aging_CD5_like", 1),
]


def decode(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in {"S", "O"}:
        return np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr], dtype=object)
    return arr


def read_encoded_column(group_or_dataset) -> np.ndarray:
    if isinstance(group_or_dataset, h5py.Dataset):
        return decode(group_or_dataset[:])
    codes = group_or_dataset["codes"][:].astype(np.int64)
    cats = decode(group_or_dataset["categories"][:])
    out = np.full(codes.shape, None, dtype=object)
    ok = codes >= 0
    out[ok] = cats[codes[ok]]
    return out


def read_var_names(h5: h5py.File) -> np.ndarray:
    names = read_encoded_column(h5["var"]["feature_name"]).astype(str)
    fallback = decode(h5["var"]["_index"][:]).astype(str)
    return np.where(pd.isna(names), fallback, names)


def read_var_numeric(h5: h5py.File, key: str, n: int) -> np.ndarray:
    if key not in h5["var"]:
        return np.zeros(n)
    node = h5["var"][key]
    if isinstance(node, h5py.Dataset):
        vals = node[:]
    else:
        vals = read_encoded_column(node)
    return pd.to_numeric(pd.Series(vals), errors="coerce").fillna(0).to_numpy(float)


def iter_csr_chunks(h5: h5py.File, chunk_size: int):
    x = h5["X"]
    n_obs, n_vars = tuple(x.attrs["shape"])
    indptr_ds = x["indptr"]
    indices_ds = x["indices"]
    data_ds = x["data"]
    for start in range(0, n_obs, chunk_size):
        end = min(start + chunk_size, n_obs)
        ptr_start = int(indptr_ds[start])
        ptr_end = int(indptr_ds[end])
        indptr = indptr_ds[start : end + 1] - ptr_start
        indices = indices_ds[ptr_start:ptr_end]
        data = data_ds[ptr_start:ptr_end]
        mat = sparse.csr_matrix((data, indices, indptr), shape=(end - start, n_vars))
        yield start, end, mat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", type=Path, default=Path("onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad"))
    parser.add_argument("--out-dir", type=Path, default=Path("aging/official_aucell_inputs"))
    parser.add_argument("--background-genes", type=int, default=1000)
    parser.add_argument("--chunk-size", type=int, default=25000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    features = pd.DataFrame(FEATURES, columns=["feature", "lineage", "gene_set", "older_direction"])
    features["genes_requested"] = features["gene_set"].map(lambda x: ",".join(GENE_SETS[x]))
    features.to_csv(args.out_dir / "feature_definitions.tsv", sep="\t", index=False)

    with h5py.File(args.h5ad, "r") as h5:
        donor = read_encoded_column(h5["obs"]["donor_id"]).astype(str)
        age = pd.to_numeric(read_encoded_column(h5["obs"]["age"])).astype(int)
        sex = read_encoded_column(h5["obs"]["sex"]).astype(str)
        l2 = read_encoded_column(h5["obs"]["predicted.celltype.l2"]).astype(str)
        lineage = np.asarray([L2_TO_LINEAGE.get(x, "Other") for x in l2], dtype=object)
        var_names = read_var_names(h5)
        gene_to_idx = {}
        for i, gene in enumerate(var_names):
            if gene not in gene_to_idx:
                gene_to_idx[gene] = i

        target_genes = sorted({g for genes in GENE_SETS.values() for g in genes if g in gene_to_idx})
        target_set = set(target_genes)
        variance = read_var_numeric(h5, "vst.variance.standardized", len(var_names))
        candidate_idx = [i for i, g in enumerate(var_names) if g not in target_set and not str(g).startswith("MT-")]
        candidate_idx = sorted(candidate_idx, key=lambda i: variance[i], reverse=True)
        background_genes = [var_names[i] for i in candidate_idx[: args.background_genes]]
        pd.DataFrame({"gene": background_genes}).to_csv(args.out_dir / "background_genes.tsv", sep="\t", index=False)

        groups = {
            lin: features.loc[features["lineage"] == lin, "feature"].tolist()
            for lin in sorted(features["lineage"].unique())
        }

        for lin, group_features in groups.items():
            out_group = args.out_dir / lin
            out_group.mkdir(parents=True, exist_ok=True)
            group_gene_sets = features[features["lineage"] == lin].copy()
            group_targets = sorted({g for gs in group_gene_sets["gene_set"] for g in GENE_SETS[gs] if g in gene_to_idx})
            selected_genes = group_targets + [g for g in background_genes if g not in set(group_targets)]
            selected_indices = [gene_to_idx[g] for g in selected_genes]
            selected_order = np.argsort(selected_indices)
            sorted_indices = [selected_indices[i] for i in selected_order]
            sorted_genes = [selected_genes[i] for i in selected_order]

            chunks = []
            cell_meta_rows = []
            for start, end, mat in iter_csr_chunks(h5, args.chunk_size):
                mask = lineage[start:end] == lin
                if not mask.any():
                    continue
                sub = mat[mask, :][:, sorted_indices].astype(np.float32)
                chunks.append(sub)
                idx = np.where(mask)[0] + start
                cell_meta_rows.append(
                    pd.DataFrame(
                        {
                            "cell_id": [f"cell_{i}" for i in idx],
                            "donor_id": donor[idx],
                            "age": age[idx],
                            "sex": sex[idx],
                            "lineage": lineage[idx],
                            "predicted_celltype_l2": l2[idx],
                        }
                    )
                )
                print(f"{lin}: exported chunk through {end:,} cells; kept {int(mask.sum()):,}")
            cells_by_genes = sparse.vstack(chunks, format="csr") if chunks else sparse.csr_matrix((0, len(sorted_genes)))
            genes_by_cells = cells_by_genes.T.tocoo()
            mmwrite(out_group / "expr_genes_by_cells.mtx", genes_by_cells)
            pd.DataFrame({"gene": sorted_genes}).to_csv(out_group / "genes.tsv", sep="\t", index=False)
            pd.concat(cell_meta_rows, ignore_index=True).to_csv(out_group / "cells.tsv", sep="\t", index=False)

            gene_set_rows = []
            for _, row in group_gene_sets.iterrows():
                genes = [g for g in GENE_SETS[row["gene_set"]] if g in sorted_genes]
                gene_set_rows.append(
                    {
                        "feature": row["feature"],
                        "lineage": row["lineage"],
                        "gene_set": row["gene_set"],
                        "older_direction": row["older_direction"],
                        "genes": ",".join(genes),
                        "n_genes": len(genes),
                    }
                )
            pd.DataFrame(gene_set_rows).to_csv(out_group / "gene_sets.tsv", sep="\t", index=False)
            print(f"Wrote {lin}: {genes_by_cells.shape[0]:,} genes x {genes_by_cells.shape[1]:,} cells, nnz={genes_by_cells.nnz:,}")


if __name__ == "__main__":
    main()
