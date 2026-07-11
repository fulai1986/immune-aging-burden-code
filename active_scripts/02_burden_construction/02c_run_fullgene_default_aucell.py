#!/usr/bin/env python3
"""Run official AUCell with the full OneK1K gene universe and default top 5%.

The full gene universe is too large to rank all cells at once in R, so this
script streams the h5ad into cell chunks, runs official Bioconductor AUCell for
each chunk, then aggregates raw AUC scores to donor-level burden features.
"""
from __future__ import annotations


import argparse
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.io import mmwrite


L2_TO_LINEAGE = {
    "CD4 Naive": "CD4_T", "CD4 TCM": "CD4_T", "CD4 TEM": "CD4_T", "CD4 CTL": "CD4_T", "CD4 Proliferating": "CD4_T", "Treg": "CD4_T",
    "CD8 Naive": "CD8_T", "CD8 TCM": "CD8_T", "CD8 TEM": "CD8_T", "CD8 Proliferating": "CD8_T",
    "NK": "NK", "NK_CD56bright": "NK", "NK Proliferating": "NK", "ILC": "NK",
    "B naive": "B", "B memory": "B", "B intermediate": "B", "Plasmablast": "B",
    "CD14 Mono": "Mono", "CD16 Mono": "Mono",
}

GENE_SETS = {
    "naive_lymphoid_quiescence": ["CCR7", "LEF1", "TCF7", "IL7R", "SELL", "LTB"],
    "cytotoxicity": ["NKG7", "GNLY", "PRF1", "GZMB", "GZMK", "CTSW"],
    "interferon_response": ["ISG15", "IFI6", "IFIT1", "IFIT3", "MX1", "OAS1", "STAT1", "IRF7"],
    "tnf_nfkb_inflammation": ["TNF", "NFKBIA", "NFKBIZ", "REL", "JUNB", "FOS", "CXCL8", "IL1B"],
    "B_aging_CD5_like": ["CD5", "ITGAX", "TBX21", "FCRL5", "FCRL4", "SIGLEC6", "LILRB1", "ZEB2"],
    "exhaustion_checkpoint": ["PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "TOX", "ENTPD1", "LAYN"],
    "senescence_SASP_like": ["CDKN1A", "CDKN2A", "SERPINE1", "GADD45A", "JUN", "FOS", "CXCL8", "IL32"],
    "mitochondrial_OXPHOS": ["NDUFB8", "NDUFA4", "SDHB", "UQCRC1", "UQCRH", "COX5A", "COX6C", "ATP5F1A", "ATP5F1B"],
    "antigen_presentation_MHCII": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1", "CD74", "CIITA"],
    "cell_cycle_proliferation": ["MKI67", "TOP2A", "STMN1", "TYMS", "UBE2C", "HMGB2", "PCNA", "MCM5"],
    "NLRP3_inflammasome": ["NLRP3", "PYCARD", "CASP1", "IL1B", "IL18", "NOD2", "GBP5", "MEFV"],
}

FEATURES = [
    ("naive_CD4_loss_state", "CD4_T", "naive_lymphoid_quiescence", -1),
    ("naive_CD8_loss_state", "CD8_T", "naive_lymphoid_quiescence", -1),
    ("cytotoxic_CD8_burden", "CD8_T", "cytotoxicity", 1),
    ("cytotoxic_NK_burden", "NK", "cytotoxicity", 1),
    ("ISG_mono_burden", "Mono", "interferon_response", 1),
    ("inflammatory_mono_burden", "Mono", "tnf_nfkb_inflammation", 1),
    ("B_aging_burden", "B", "B_aging_CD5_like", 1),
    ("exhaustion_checkpoint_CD8", "CD8_T", "exhaustion_checkpoint", 1),
    ("exhaustion_checkpoint_CD4", "CD4_T", "exhaustion_checkpoint", 1),
    ("senescence_SASP_CD8", "CD8_T", "senescence_SASP_like", 1),
    ("senescence_SASP_NK", "NK", "senescence_SASP_like", 1),
    ("senescence_SASP_Mono", "Mono", "senescence_SASP_like", 1),
    ("mitochondrial_OXPHOS_CD4", "CD4_T", "mitochondrial_OXPHOS", 1),
    ("mitochondrial_OXPHOS_CD8", "CD8_T", "mitochondrial_OXPHOS", 1),
    ("mitochondrial_OXPHOS_NK", "NK", "mitochondrial_OXPHOS", 1),
    ("antigen_presentation_Mono", "Mono", "antigen_presentation_MHCII", 1),
    ("antigen_presentation_B", "B", "antigen_presentation_MHCII", 1),
    ("cell_cycle_CD8", "CD8_T", "cell_cycle_proliferation", 1),
    ("cell_cycle_NK", "NK", "cell_cycle_proliferation", 1),
    ("NLRP3_inflammasome_Mono", "Mono", "NLRP3_inflammasome", 1),
]
FEATURE_ORDER = [x[0] for x in FEATURES]
FEATURE_LABELS = {
    "naive_CD4_loss_state": "Naive CD4 state loss",
    "naive_CD8_loss_state": "Naive CD8 state loss",
    "cytotoxic_CD8_burden": "CD8 cytotoxicity",
    "cytotoxic_NK_burden": "NK cytotoxicity",
    "ISG_mono_burden": "Mono ISG",
    "inflammatory_mono_burden": "Mono inflammation",
    "B_aging_burden": "B aging-like",
    "exhaustion_checkpoint_CD8": "CD8 exhaustion",
    "exhaustion_checkpoint_CD4": "CD4 exhaustion",
    "senescence_SASP_CD8": "CD8 SASP-like",
    "senescence_SASP_NK": "NK SASP-like",
    "senescence_SASP_Mono": "Mono SASP-like",
    "mitochondrial_OXPHOS_CD4": "CD4 OXPHOS",
    "mitochondrial_OXPHOS_CD8": "CD8 OXPHOS",
    "mitochondrial_OXPHOS_NK": "NK OXPHOS",
    "antigen_presentation_Mono": "Mono MHC-II",
    "antigen_presentation_B": "B MHC-II",
    "cell_cycle_CD8": "CD8 cell cycle",
    "cell_cycle_NK": "NK cell cycle",
    "NLRP3_inflammasome_Mono": "Mono inflammasome",
}
LINEAGE_COLORS = {"CD4_T": "#3B6FB6", "CD8_T": "#C94F5D", "NK": "#5D9651", "B": "#D59A2E", "Mono": "#7A5AA6"}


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


def read_var_names(h5):
    names = decode(h5["var"]["feature_name"]).astype(str)
    fallback = decode(h5["var"]["_index"]).astype(str)
    return np.where(pd.isna(names), fallback, names)


def iter_csr_chunks(h5, chunk_size):
    x = h5["X"]
    n_obs, n_vars = tuple(x.attrs["shape"])
    indptr_ds, indices_ds, data_ds = x["indptr"], x["indices"], x["data"]
    for start in range(0, n_obs, chunk_size):
        end = min(start + chunk_size, n_obs)
        ptr_start, ptr_end = int(indptr_ds[start]), int(indptr_ds[end])
        indptr = indptr_ds[start : end + 1] - ptr_start
        indices = indices_ds[ptr_start:ptr_end]
        data = data_ds[ptr_start:ptr_end]
        mat = sparse.csr_matrix((data, indices, indptr), shape=(end - start, n_vars))
        yield start, end, mat


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0]
    pv = p[idx]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[idx[order]] = np.minimum(ranked, 1.0)
    return out


def ols(df, y_col):
    use = df[[y_col, "age", "sex", "n_cells_total"]].dropna().copy()
    y = use[y_col].to_numpy(float)
    age = use["age"].to_numpy(float)
    male = (use["sex"].astype(str).to_numpy() == "male").astype(float)
    log_cells = np.log10(use["n_cells_total"].to_numpy(float))
    x = np.column_stack([np.ones(len(use)), age, male, log_cells])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    dof = max(x.shape[0] - x.shape[1], 1)
    sigma2 = float((resid @ resid) / dof)
    se = np.sqrt(np.diag(np.linalg.pinv(x.T @ x)) * sigma2)
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    return {"n_donors": len(use), "age_beta": beta[1], "age_se": se[1], "age_p": p[1]}


def write_chunk(chunk_dir, mat, meta, genes, gene_sets):
    chunk_dir.mkdir(parents=True, exist_ok=True)
    mmwrite(chunk_dir / "expr_genes_by_cells.mtx", mat.T.tocoo())
    pd.DataFrame({"gene": genes}).to_csv(chunk_dir / "genes.tsv", sep="\t", index=False)
    meta.to_csv(chunk_dir / "cells.tsv", sep="\t", index=False)
    gene_sets.to_csv(chunk_dir / "gene_sets.tsv", sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", type=Path, default=Path("onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad"))
    parser.add_argument("--out-dir", type=Path, default=Path("aging"))
    parser.add_argument("--chunk-cells", type=int, default=20000)
    parser.add_argument("--h5-chunk-size", type=int, default=25000)
    parser.add_argument("--tmp-dir", type=Path, default=Path("aging/tmp_fullgene_aucell"))
    parser.add_argument("--rscript", type=Path, default=Path("aging/scripts/02c_process_fullgene_aucell_chunk.R"))
    args = parser.parse_args()

    tables_dir = args.out_dir / "tables"
    figures_dir = args.out_dir / "figures"
    reports_dir = args.out_dir / "reports"
    chunks_out = args.out_dir / "fullgene_aucell_chunks"
    for d in [tables_dir, figures_dir, reports_dir, chunks_out, args.tmp_dir]:
        d.mkdir(parents=True, exist_ok=True)

    gene_set_rows = []
    for feature, lineage, gene_set, direction in FEATURES:
        gene_set_rows.append(
            {
                "feature": feature,
                "lineage": lineage,
                "gene_set": gene_set,
                "older_direction": direction,
                "genes": ",".join(GENE_SETS[gene_set]),
            }
        )
    gene_sets = pd.DataFrame(gene_set_rows)
    gene_sets.to_csv(tables_dir / "part2_fullgene_default_AUCell_gene_sets.tsv", sep="\t", index=False)

    score_files = []
    with h5py.File(args.h5ad, "r") as h5:
        donor = decode(h5["obs"]["donor_id"]).astype(str)
        age = pd.to_numeric(decode(h5["obs"]["age"])).astype(int)
        sex = decode(h5["obs"]["sex"]).astype(str)
        l2 = decode(h5["obs"]["predicted.celltype.l2"]).astype(str)
        lineage = np.asarray([L2_TO_LINEAGE.get(x, "Other") for x in l2], dtype=object)
        genes = read_var_names(h5).astype(str)
        auc_max_rank = int(np.ceil(0.05 * len(genes)))
        print(f"Full-gene AUCell default: {len(genes):,} genes, aucMaxRank={auc_max_rank:,}")

        buffer_mats, buffer_meta = [], []
        buffer_n = 0
        chunk_id = 0

        def flush(force=False):
            nonlocal buffer_mats, buffer_meta, buffer_n, chunk_id
            while buffer_n >= args.chunk_cells or (force and buffer_n > 0):
                take_n = min(args.chunk_cells, buffer_n)
                mat_all = sparse.vstack(buffer_mats, format="csr")
                meta_all = pd.concat(buffer_meta, ignore_index=True)
                mat_take = mat_all[:take_n, :]
                meta_take = meta_all.iloc[:take_n].copy()
                mat_left = mat_all[take_n:, :]
                meta_left = meta_all.iloc[take_n:].copy()

                chunk_id += 1
                chunk_dir = args.tmp_dir / f"chunk_{chunk_id:04d}"
                out_tsv = chunks_out / f"chunk_{chunk_id:04d}.scores.tsv"
                if out_tsv.exists():
                    print(f"Skipping existing {out_tsv}")
                else:
                    if chunk_dir.exists():
                        shutil.rmtree(chunk_dir)
                    write_chunk(chunk_dir, mat_take, meta_take, genes, gene_sets)
                    print(f"Running AUCell chunk {chunk_id:04d}: {mat_take.shape[0]:,} cells, nnz={mat_take.nnz:,}", flush=True)
                    subprocess.run(["Rscript", str(args.rscript), str(chunk_dir), str(out_tsv)], check=True)
                    shutil.rmtree(chunk_dir)
                score_files.append(out_tsv)

                buffer_mats = [mat_left] if mat_left.shape[0] > 0 else []
                buffer_meta = [meta_left] if len(meta_left) > 0 else []
                buffer_n = int(mat_left.shape[0])
                if not force:
                    break

        for start, end, mat in iter_csr_chunks(h5, args.h5_chunk_size):
            mask = np.isin(lineage[start:end], ["CD4_T", "CD8_T", "NK", "B", "Mono"])
            if mask.any():
                idx = np.where(mask)[0] + start
                sub = mat[mask, :].astype(np.float32)
                meta = pd.DataFrame(
                    {
                        "cell_id": [f"cell_{i}" for i in idx],
                        "donor_id": donor[idx],
                        "age": age[idx],
                        "sex": sex[idx],
                        "lineage": lineage[idx],
                    }
                )
                buffer_mats.append(sub)
                buffer_meta.append(meta)
                buffer_n += sub.shape[0]
                flush(force=False)
            print(f"Streamed h5ad rows {end:,}/{len(donor):,}; buffered {buffer_n:,} relevant cells", flush=True)
        flush(force=True)

    scores = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(set(score_files))], ignore_index=True)
    moments = scores.groupby("module")["AUCell_raw"].agg(["mean", "std"]).reset_index()
    moments = moments.rename(columns={"mean": "AUCell_raw_mean", "std": "AUCell_raw_sd"})
    scores = scores.merge(moments, on="module", how="left")
    scores["AUCell_z"] = scores["older_direction"] * ((scores["AUCell_raw"] - scores["AUCell_raw_mean"]) / scores["AUCell_raw_sd"])
    scores.to_csv(tables_dir / "part2_fullgene_default_AUCell_cell_scores.tsv.gz", sep="\t", index=False, compression="gzip")
    moments.to_csv(tables_dir / "part2_fullgene_default_AUCell_normalization_moments.tsv", sep="\t", index=False)

    long = (
        scores.groupby(["donor_id", "age", "sex", "lineage", "module"], as_index=False)
        .agg(
            n_cells_total=("AUCell_z", "size"),
            n_cells_high=("AUCell_z", lambda x: int((x > 1).sum())),
            mean_AUCell_z=("AUCell_z", "mean"),
            high_fraction_AUCell=("AUCell_z", lambda x: float((x > 1).mean())),
        )
    )
    long["primary_pass_min30"] = long["n_cells_total"] >= 30
    long["sensitivity_pass_min50"] = long["n_cells_total"] >= 50
    long.to_csv(tables_dir / "donor_lineage_aging_burden_long.full_gene_default_AUCell.tsv", sep="\t", index=False)
    wide = long.pivot_table(index=["donor_id", "age", "sex"], columns="module", values="mean_AUCell_z", aggfunc="first").reset_index()
    wide.to_csv(tables_dir / "donor_lineage_aging_burden_wide.full_gene_default_AUCell.tsv", sep="\t", index=False)

    assoc_rows = []
    for min_cells, label in [(30, "primary_min30"), (50, "sensitivity_min50")]:
        for feature in FEATURE_ORDER:
            df = long[(long["module"] == feature) & (long["n_cells_total"] >= min_cells)].copy()
            if len(df) < 30:
                continue
            fit = ols(df, "mean_AUCell_z")
            assoc_rows.append(
                {
                    "feature": feature,
                    "lineage": df["lineage"].iloc[0],
                    "analysis_set": label,
                    "min_cells": min_cells,
                    "n_donors": fit["n_donors"],
                    "age_beta_per_year": fit["age_beta"],
                    "age_beta_per_decade": fit["age_beta"] * 10,
                    "age_se": fit["age_se"],
                    "age_p": fit["age_p"],
                }
            )
    assoc = pd.DataFrame(assoc_rows)
    for label, idx in assoc.groupby("analysis_set").groups.items():
        assoc.loc[idx, "age_fdr"] = bh_fdr(assoc.loc[idx, "age_p"].to_numpy())
    assoc["direction"] = np.where(assoc["age_beta_per_decade"] > 0, "increases_with_age", "decreases_with_age")
    assoc.to_csv(tables_dir / "burden_age_association.full_gene_default_AUCell.tsv", sep="\t", index=False)

    make_figures(assoc, long, figures_dir)
    write_report(assoc, reports_dir, auc_max_rank, len(genes))
    print("Full-gene default AUCell complete.")


def fmt_p(p):
    if not np.isfinite(p):
        return "NA"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def make_figures(assoc, long, figures_dir):
    import matplotlib.pyplot as plt

    primary = assoc[assoc["analysis_set"] == "primary_min30"].copy()
    primary = primary.set_index("feature").loc[FEATURE_ORDER].reset_index()
    primary["label"] = primary["feature"].map(FEATURE_LABELS)
    primary["lower"] = primary["age_beta_per_decade"] - 1.96 * primary["age_se"] * 10
    primary["upper"] = primary["age_beta_per_decade"] + 1.96 * primary["age_se"] * 10
    fig, ax = plt.subplots(figsize=(6.7, 4.0))
    y = np.arange(len(primary))[::-1]
    for i, row in primary.iterrows():
        color = LINEAGE_COLORS[row["lineage"]]
        yy = y[i]
        ax.plot([row["lower"], row["upper"]], [yy, yy], color=color, lw=2)
        ax.scatter(row["age_beta_per_decade"], yy, color=color, s=30, zorder=3)
        ax.text(primary["upper"].max() + 0.04, yy, f"FDR {fmt_p(row['age_fdr'])}, n={int(row['n_donors'])}", va="center", fontsize=7)
    ax.axvline(0, ls="--", color="#666666")
    ax.set_yticks(y)
    ax.set_yticklabels(primary["label"])
    ax.set_xlabel("Age coefficient per 10 years")
    ax.set_title("Full-gene default AUCell state/pathway burden age effects", loc="left", pad=24)
    ax.text(0, 1.02, "OneK1K full gene universe; AUCell default top 5% genes.", transform=ax.transAxes, fontsize=8)
    ax.set_xlim(primary["lower"].min() - 0.05, primary["upper"].max() + 0.36)
    ax.grid(axis="y", color="#EAEAEA")
    fig.tight_layout()
    fig.savefig(figures_dir / "part2_fullgene_default_AUCell_age_effect_forest.png", dpi=450)
    fig.savefig(figures_dir / "part2_fullgene_default_AUCell_age_effect_forest.pdf")
    plt.close(fig)


def write_report(assoc, reports_dir, auc_max_rank, n_genes):
    primary = assoc[assoc["analysis_set"] == "primary_min30"].copy().sort_values("age_fdr")
    show = primary[["feature", "lineage", "n_donors", "age_beta_per_decade", "age_p", "age_fdr", "direction"]].copy()
    show["age_beta_per_decade"] = show["age_beta_per_decade"].round(3)
    show["age_p"] = show["age_p"].map(lambda x: f"{x:.3g}")
    show["age_fdr"] = show["age_fdr"].map(lambda x: f"{x:.3g}")
    def md(df):
        df = df.astype(str)
        return "\n".join(["| " + " | ".join(df.columns) + " |", "| " + " | ".join(["---"] * len(df.columns)) + " |"] + ["| " + " | ".join(r) + " |" for r in df.to_numpy()])
    report = [
        "# Part 2 Full-Gene Default AUCell",
        "",
        f"This run uses the OneK1K full gene universe ({n_genes:,} genes) and AUCell default `aucMaxRank = ceiling(0.05 * nrow(rankings)) = {auc_max_rank:,}`.",
        "",
        "AUCell was run by cell chunks with official Bioconductor AUCell, then cell scores were standardized and aggregated to donor-level burden features.",
        "",
        "## Primary Age Associations",
        "",
        md(show),
    ]
    (reports_dir / "PART2_FULL_GENE_DEFAULT_AUCELL.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
