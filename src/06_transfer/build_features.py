#!/usr/bin/env python3
"""Build donor-level Allen composition features from the audited L2 mapping."""

import csv
import gzip
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
MAP = BASE / "complete_per_cell_singleR_fine_v2.tsv.gz"
META = BASE / "01_burden_validation_readiness/donor_covariate_coverage.tsv"
STATE_IDS = [
    "CD4_Naive__naive_lymphoid_quiescence",
    "CD4_TCM__naive_lymphoid_quiescence",
    "Treg__exhaustion_checkpoint",
    "CD8_Naive__senescence_SASP_like",
    "CD8_TEM__naive_lymphoid_quiescence",
    "CD8_TEM__cytotoxicity",
    "CD8_TEM__cell_cycle_proliferation",
    "CD8_TEM__exhaustion_checkpoint",
    "NK__cell_cycle_proliferation",
]

LINEAGES = {
    "CD4+ T": ["CD4 Naive", "CD4 TCM", "CD4 TEM", "CD4 CTL", "CD4 Proliferating", "Treg"],
    "CD8+ T": ["CD8 Naive", "CD8 TCM", "CD8 TEM", "CD8 Proliferating"],
    "NK": ["NK", "NK_CD56bright", "NK Proliferating"],
    "B lineage": ["B naive", "B intermediate", "B memory", "Plasmablast"],
    "Monocytes": ["CD14 Mono", "CD16 Mono"],
}
LABEL_LINEAGE = {label: lineage for lineage, labels in LINEAGES.items() for label in labels}
FEATURES = [
    ("CD4_T_per_PBMC", "CD4+ T", None),
    ("CD8_T_per_PBMC", "CD8+ T", None),
    ("NK_per_PBMC", "NK", None),
    ("B_lineage_per_PBMC", "B lineage", None),
    ("Monocytes_per_PBMC", "Monocytes", None),
    ("CD4_Naive_within_CD4_T", "CD4+ T", "CD4 Naive"),
    ("CD4_CTL_within_CD4_T", "CD4+ T", "CD4 CTL"),
    ("Treg_within_CD4_T", "CD4+ T", "Treg"),
    ("CD8_Naive_within_CD8_T", "CD8+ T", "CD8 Naive"),
    ("NK_main_within_NK", "NK", "NK"),
    ("B_memory_within_B_lineage", "B lineage", "B memory"),
    ("CD16_Mono_within_Monocytes", "Monocytes", "CD16 Mono"),
]


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, fieldnames, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    meta = {r["donor_id"]: r for r in read_tsv(META)}
    counts = defaultdict(Counter)
    with gzip.open(MAP, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            label = row["singleR_fine_label"]
            if label not in LABEL_LINEAGE and label not in ("Other T", "Not_in_scope_Other"):
                raise ValueError(f"Unexpected fine label: {label}")
            target = row["target_19"].lower() == "true"
            if target != (label in LABEL_LINEAGE):
                raise ValueError(f"target_19 mismatch: {label}")
            counts[row["donor_id"]][label] += 1
    if set(counts) != set(meta):
        raise ValueError("Donor IDs differ from readiness audit")

    definition = []
    for name, lineage, subtype in FEATURES:
        definition.append({
            "feature_id": name,
            "level": "L1" if subtype is None else "L2",
            "numerator": "+".join(LINEAGES[lineage]) if subtype is None else subtype,
            "denominator": "all mapped PBMC cells" if subtype is None else "+".join(LINEAGES[lineage]),
            "unit": "percent",
        })
    write_tsv(OUT / "allen_composition_12_definition.tsv", list(definition[0]), definition)

    feature_rows, count_rows = [], []
    for donor in sorted(meta):
        c = counts[donor]
        total = sum(c.values())
        line_n = {lin: sum(c[x] for x in labels) for lin, labels in LINEAGES.items()}
        other_n = c["Other T"] + c["Not_in_scope_Other"]
        if sum(line_n.values()) + other_n != total:
            raise ValueError(f"Lineage totals fail for {donor}")
        if total != int(meta[donor]["n_all_mapped_cells"]):
            raise ValueError(f"Readiness cell count differs for {donor}")
        if sum(line_n.values()) != int(meta[donor]["n_target19_cells"]):
            raise ValueError(f"Target19 count differs for {donor}")
        f = {key: meta[donor][key] for key in ("donor_id", "sample_id", "age_label", "age_years", "sex", "pool")}
        f["n_all_mapped_cells"] = total
        for name, lin, subtype in FEATURES:
            den = total if subtype is None else line_n[lin]
            num = line_n[lin] if subtype is None else c[subtype]
            f[name] = f"{100 * num / den:.12g}" if den else ""
            if den and not 0 <= float(f[name]) <= 100:
                raise ValueError(f"Feature outside 0..100: {donor}, {name}")
        feature_rows.append(f)
        n = {"donor_id": donor, "n_all_mapped_cells": total,
             "n_other_T": c["Other T"], "n_other": c["Not_in_scope_Other"], "n_others_total": other_n}
        n.update({"n_" + lin.replace(" ", "_"): x for lin, x in line_n.items()})
        n.update({"n_" + label.replace(" ", "_"): c[label] for label in LABEL_LINEAGE})
        count_rows.append(n)
    write_tsv(OUT / "allen_composition_12_donor.tsv", list(feature_rows[0]), feature_rows)
    write_tsv(OUT / "allen_donor_lineage_l2_counts.tsv", list(count_rows[0]), count_rows)
    summary = []
    for name, _, _ in FEATURES:
        vals = sorted(float(r[name]) for r in feature_rows if r[name])
        summary.append({"feature_id": name, "n_donors": len(vals),
                        "min_percent": f"{vals[0]:.6g}",
                        "median_percent": f"{statistics.median(vals):.6g}",
                        "max_percent": f"{vals[-1]:.6g}"})
    write_tsv(OUT / "allen_composition_12_summary.tsv", list(summary[0]), summary)

    locked = read_tsv(OUT / "allen_state_9_locked_definition.tsv")
    if [row["candidate_id"] for row in locked] != STATE_IDS:
        raise ValueError("Locked state order mismatch")
    print("Built 12 composition features and checked nine locked definitions")


if __name__ == "__main__":
    main()
