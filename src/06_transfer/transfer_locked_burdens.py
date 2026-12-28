#!/usr/bin/env python3
"""Transfer the locked 12+9 OneK1K burden features to Allen without refitting."""

import csv
import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
COMP = [
    "CD4_T_per_PBMC", "CD8_T_per_PBMC", "NK_per_PBMC",
    "B_lineage_per_PBMC", "Monocytes_per_PBMC",
    "CD4_Naive_within_CD4_T", "CD4_CTL_within_CD4_T",
    "Treg_within_CD4_T", "CD8_Naive_within_CD8_T",
    "NK_main_within_NK", "B_memory_within_B_lineage",
    "CD16_Mono_within_Monocytes",
]
COMP_DECREASE = {
    "CD4_T_per_PBMC", "CD8_T_per_PBMC", "B_lineage_per_PBMC",
    "CD4_Naive_within_CD4_T", "CD8_Naive_within_CD8_T",
    "B_memory_within_B_lineage",
}


def read_state_definition():
    d = pd.read_csv(BASE / "allen_state_9_locked_definition.tsv", sep="\t")
    assert len(d) == 9 and d.candidate_id.is_unique
    return d


def cell_reference_stats(feature_ids):
    """OneK1K cell-level mean/SD, pooled over all cells in each subtype."""
    count = np.zeros(len(feature_ids), dtype=np.int64)
    summ = np.zeros(len(feature_ids))
    sumsq = np.zeros(len(feature_ids))
    files = sorted((BASE / "onek_state_9_score_chunks").glob("scores_*.tsv.gz"))
    assert len(files) == 1249, len(files)
    for path in files:
        x = pd.read_csv(path, sep="\t", usecols=feature_ids)
        for i, feature in enumerate(feature_ids):
            vals = x[feature].dropna().to_numpy(dtype=float)
            count[i] += len(vals)
            summ[i] += vals.sum()
            sumsq[i] += np.square(vals).sum()
    mean = summ / count
    sd = np.sqrt(np.maximum(sumsq / count - mean * mean, 0))
    assert np.all(count >= 100) and np.all(sd > 0)
    out = pd.DataFrame({"feature": feature_ids, "n_cells": count,
                        "cell_mean_auc": mean, "cell_sd_auc": sd})
    out.to_csv(BASE / "onek_state_9_cell_reference_parameters.tsv", sep="\t", index=False)
    return out.set_index("feature")


def state_matrix(cohort, donors, features, cell_params, direction):
    raw = pd.read_csv(BASE / f"{cohort}_donor_state_9_raw_AUCell.tsv", sep="\t")
    raw = raw.loc[raw.n_cells >= 20].copy()
    raw["cell_oriented_z_mean"] = [
        (row.raw_auc_mean - cell_params.loc[row.feature, "cell_mean_auc"])
        / cell_params.loc[row.feature, "cell_sd_auc"] * direction[row.feature]
        for row in raw.itertuples(index=False)
    ]
    matrix = raw.pivot(index="donor_id", columns="feature", values="cell_oriented_z_mean")
    matrix = matrix.reindex(index=donors, columns=features)
    return matrix


def main():
    definition = read_state_definition()
    states = definition.candidate_id.tolist()
    state_direction = dict(zip(
        definition.candidate_id,
        definition.oneK1K_age_direction.map({"increase": 1, "decrease": -1}),
    ))
    comp_direction = {feature: -1 if feature in COMP_DECREASE else 1 for feature in COMP}
    if not (BASE / "allen_donor_state_9_raw_AUCell.tsv").exists():
        raise SystemExit("Allen AUCell scoring is still running; rerun after completion")

    one = pd.read_csv(BASE / "onek_composition_12_donor_reference.tsv", sep="\t").set_index("donor_id")
    allen = pd.read_csv(BASE / "allen_composition_12_donor.tsv", sep="\t").set_index("donor_id")
    one_comp = one[COMP].multiply(pd.Series(comp_direction))
    allen_comp = allen[COMP].multiply(pd.Series(comp_direction))
    cell_params = cell_reference_stats(states)
    one_state = state_matrix("onek", one.index, states, cell_params, state_direction)
    allen_state = state_matrix("allen", allen.index, states, cell_params, state_direction)
    assert one_state.notna().sum().min() >= 50
    assert allen_state.notna().sum().min() >= 50

    one_raw = pd.concat([one_comp, one_state], axis=1)
    allen_raw = pd.concat([allen_comp, allen_state], axis=1)
    means = one_raw.mean(skipna=True)
    sds = one_raw.std(skipna=True, ddof=0)
    assert (sds > 0).all()
    params = pd.DataFrame({"feature": means.index, "source": ["composition"] * 12 + ["state"] * 9,
                           "oneK1K_donor_mean": means.values, "oneK1K_donor_sd": sds.values,
                           "n_oneK1K_donors": one_raw.notna().sum().values,
                           "age_direction": [comp_direction[x] for x in COMP] + [state_direction[x] for x in states]})
    params.to_csv(BASE / "onek_locked_21_reference_parameters.tsv", sep="\t", index=False)

    for cohort, meta, raw in [("onek", one, one_raw), ("allen", allen, allen_raw)]:
        z = raw.sub(means).div(sds)
        z.to_csv(BASE / f"{cohort}_locked_21_oriented_z.tsv", sep="\t", na_rep="NA")
        out = meta[["age_years", "sex", "pool"]].copy()
        for name, columns in [("composition", COMP), ("state", states), ("global", COMP + states)]:
            out[f"{name}_burden"] = z[columns].mean(axis=1, skipna=True)
            out[f"n_{name}_features"] = z[columns].notna().sum(axis=1)
        out.to_csv(BASE / f"{cohort}_locked_12_9_21_burdens.tsv", sep="\t", na_rep="NA")
        print(cohort, "donors", len(out), "feature-counts", out[["n_composition_features", "n_state_features", "n_global_features"]].min().to_dict(), flush=True)


if __name__ == "__main__":
    main()
