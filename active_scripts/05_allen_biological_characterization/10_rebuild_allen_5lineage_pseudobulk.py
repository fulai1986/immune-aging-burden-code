#!/usr/bin/env python3
"""Rebuild Allen donor-lineage pseudobulk expression for Hallmark pathway analysis.

The earlier external AUCell export only included the lineages required by the six
final RF-input state/pathway features (CD8_T, NK, B). This script rebuilds a
broader donor-lineage pseudobulk matrix including CD4_T and Mono for downstream
model-independent Hallmark pathway characterization.
"""
from __future__ import annotations

import os

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite


ROOT = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
H5AD = Path(os.environ["ALLEN_PSEUDOBULK_H5AD"])
OUT = ROOT / "external_rf_highlow_pathway" / "allen_5lineage_pseudobulk"

LINEAGE_L3 = {
    "CD8_T": [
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
    "CD4_T": [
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
    "NK": [
        "Adaptive NK cell",
        "CD56bright NK cell",
        "GZMK+ CD56dim NK cell",
        "GZMK- CD56dim NK cell",
        "ISG+ CD56dim NK cell",
        "Proliferating NK cell",
    ],
    "B": [
        "Activated memory B cell",
        "CD27+ effector B cell",
        "CD27- effector B cell",
        "CD95 memory B cell",
        "Core memory B cell",
        "Core naive B cell",
        "Early memory B cell",
        "ISG+ naive B cell",
        "Plasma cell",
        "Transitional B cell",
        "Type 2 polarized memory B cell",
    ],
    "Mono": [
        "Core CD14 monocyte",
        "IL1B+ CD14 monocyte",
        "ISG+ CD14 monocyte",
        "Core CD16 monocyte",
        "C1Q+ CD16 monocyte",
        "ISG+ CD16 monocyte",
    ],
}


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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(H5AD, "r") as h5:
        genes = decode(h5["var"]["_index"]).astype(str)
        obs = pd.DataFrame(
            {
                "row": np.arange(h5["layers"]["means"].attrs["shape"][0]),
                "subject_id": decode(h5["obs"]["subject.subjectGuid"]).astype(str),
                "sample_id": decode(h5["obs"]["sample.sampleKitGuid"]).astype(str),
                "age": pd.Series(decode(h5["obs"]["sample.subjectAgeAtDraw"]).astype(str))
                .str.replace("+", "", regex=False)
                .astype(float),
                "sex": decode(h5["obs"]["subject.biologicalSex"]).astype(str),
                "cmv": decode(h5["obs"]["subject.cmv"]).astype(str),
                "AIFI_L3": decode(h5["obs"]["AIFI_L3"]).astype(str),
                "n_cells": decode(h5["obs"]["n_cells"]).astype(float),
            }
        )
        means = read_sparse_group(h5["layers"]["means"])

    profiles: list[dict] = []
    vectors: list[np.ndarray] = []
    missing_map = []
    for lineage, l3s in LINEAGE_L3.items():
        missing = sorted(set(l3s) - set(obs["AIFI_L3"]))
        for x in missing:
            missing_map.append({"lineage": lineage, "missing_AIFI_L3": x})

    for sample_id, sdf in obs.groupby("sample_id", sort=False):
        base = sdf.iloc[0]
        for lineage, l3s in LINEAGE_L3.items():
            rows = sdf[sdf["AIFI_L3"].isin(l3s)].copy()
            if rows.empty:
                continue
            weights = rows["n_cells"].to_numpy(float)
            total = float(weights.sum())
            if total <= 0:
                continue
            mat = means[rows["row"].to_numpy(int), :].astype(np.float32)
            profile = (mat.multiply(weights[:, None]).sum(axis=0) / total).A1
            profiles.append(
                {
                    "profile_id": f"{sample_id}_{lineage}",
                    "sample_id": sample_id,
                    "subject_id": base["subject_id"],
                    "age": base["age"],
                    "sex": base["sex"],
                    "cmv": base["cmv"],
                    "lineage": lineage,
                    "lineage_total_cells": total,
                    "n_AIFI_L3_profiles": int(len(rows)),
                    "AIFI_L3_included": ";".join(rows["AIFI_L3"].tolist()),
                }
            )
            vectors.append(profile)

    expr = sparse.csr_matrix(np.vstack(vectors), dtype=np.float32).T
    mmwrite(OUT / "expr_genes_by_profiles.mtx", expr)
    pd.DataFrame({"gene": genes}).to_csv(OUT / "genes.tsv", sep="\t", index=False)
    pd.DataFrame(profiles).to_csv(OUT / "profiles.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {"lineage": lineage, "AIFI_L3": l3}
            for lineage, l3s in LINEAGE_L3.items()
            for l3 in l3s
        ]
    ).to_csv(OUT / "lineage_l3_mapping.tsv", sep="\t", index=False)
    pd.DataFrame(missing_map).to_csv(OUT / "missing_l3_mapping.tsv", sep="\t", index=False)

    summary = (
        pd.DataFrame(profiles)
        .groupby("lineage")
        .agg(
            n_profiles=("profile_id", "size"),
            n_samples=("sample_id", "nunique"),
            median_lineage_cells=("lineage_total_cells", "median"),
            min_lineage_cells=("lineage_total_cells", "min"),
            max_lineage_cells=("lineage_total_cells", "max"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "profile_lineage_summary.tsv", sep="\t", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
