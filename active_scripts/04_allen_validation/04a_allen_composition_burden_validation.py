#!/usr/bin/env python3
"""Part 4A: Allen external validation of composition burden.

This step uses Allen AIFI_L3 frequency annotations directly, without reclustering.
It compares Allen with OneK1K full and age-matched subsets.
"""
from __future__ import annotations


import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


NAIVE_CD4 = ["Core naive CD4 T cell", "ISG+ naive CD4 T cell", "SOX4+ naive CD4 T cell", "Naive CD4 Treg"]
CD4_TOTAL = [
    "CM CD4 T cell", "Core naive CD4 T cell", "GZMB- CD27+ EM CD4 T cell", "GZMB- CD27- EM CD4 T cell",
    "GZMK+ memory CD4 Treg", "ISG+ memory CD4 T cell", "ISG+ naive CD4 T cell",
    "KLRB1+ memory CD4 Treg", "KLRF1- GZMB+ CD27- memory CD4 T cell", "Memory CD4 Treg",
    "Naive CD4 Treg", "SOX4+ naive CD4 T cell",
]
NAIVE_CD8 = ["Core naive CD8 T cell", "ISG+ naive CD8 T cell", "SOX4+ naive CD8 T cell"]
CD8_TOTAL = [
    "CM CD8 T cell", "Core naive CD8 T cell", "GZMK+ CD27+ EM CD8 T cell", "GZMK- CD27+ EM CD8 T cell",
    "ISG+ memory CD8 T cell", "ISG+ naive CD8 T cell", "KLRB1+ memory CD8 Treg",
    "KLRF1+ GZMB+ CD27- EM CD8 T cell", "KLRF1- GZMB+ CD27- EM CD8 T cell",
    "Memory CD8 Treg", "SOX4+ naive CD8 T cell",
]
NK_TOTAL = ["Adaptive NK cell", "CD56bright NK cell", "GZMK+ CD56dim NK cell", "GZMK- CD56dim NK cell", "ISG+ CD56dim NK cell", "Proliferating NK cell"]
B_TOTAL = [
    "Activated memory B cell", "CD27+ effector B cell", "CD27- effector B cell", "CD95 memory B cell",
    "Core memory B cell", "Core naive B cell", "Early memory B cell", "ISG+ naive B cell",
    "Plasma cell", "Transitional B cell", "Type 2 polarized memory B cell",
]
MONO_TOTAL = ["Core CD14 monocyte", "IL1B+ CD14 monocyte", "ISG+ CD14 monocyte", "Intermediate monocyte", "Core CD16 monocyte", "C1Q+ CD16 monocyte", "ISG+ CD16 monocyte"]

COMPOSITION_FEATURES = {
    "composition_core_naive_CD4_loss": {"raw": "naive_CD4_within_CD4_T", "direction": -1, "label": "Naive CD4 loss"},
    "composition_core_naive_CD8_loss": {"raw": "naive_CD8_within_CD8_T", "direction": -1, "label": "Naive CD8 loss"},
    "composition_core_NK_expansion": {"raw": "NK_fraction", "direction": 1, "label": "NK expansion"},
    "composition_core_B_loss": {"raw": "B_fraction", "direction": -1, "label": "B loss"},
    "composition_core_Mono_expansion": {"raw": "Mono_fraction", "direction": 1, "label": "Mono expansion"},
}


def logit(x: pd.Series) -> pd.Series:
    eps = 1e-4
    x = x.clip(eps, 1 - eps)
    return np.log(x / (1 - x))


def zscore(x: pd.Series) -> pd.Series:
    return (x - x.mean(skipna=True)) / x.std(skipna=True, ddof=0)


def sum_cols(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    return df[present].sum(axis=1)


def bh_fdr(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return out
    pv = p[idx]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[idx[order]] = np.minimum(ranked, 1.0)
    return out


def ols_age(df: pd.DataFrame, y_col: str, cmv: bool = False) -> dict[str, float]:
    cols = [y_col, "age", "sex", "total_cells"]
    if cmv and "cmv" in df.columns:
        cols.append("cmv")
    use = df[cols].dropna().copy()
    y = use[y_col].to_numpy(float)
    age = use["age"].to_numpy(float)
    male = (use["sex"].astype(str).str.lower().to_numpy() == "male").astype(float)
    log_cells = np.log10(use["total_cells"].to_numpy(float))
    parts = [np.ones(len(use)), age, male, log_cells]
    if cmv and "cmv" in use.columns:
        parts.append((use["cmv"].astype(str).str.lower().to_numpy() == "positive").astype(float))
    x = np.column_stack(parts)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    dof = max(len(use) - x.shape[1], 1)
    sigma2 = float((resid @ resid) / dof)
    se = np.sqrt(np.diag(np.linalg.pinv(x.T @ x)) * sigma2)
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    return {"n": len(use), "age_beta_per_decade": beta[1] * 10, "age_se_per_decade": se[1] * 10, "age_p": p[1]}


def add_composition_burden(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    out = df.copy()
    for feat, spec in COMPOSITION_FEATURES.items():
        transformed = spec["direction"] * logit(out[spec["raw"]])
        if reference is None:
            out[feat] = zscore(transformed)
        else:
            ref_transformed = spec["direction"] * logit(reference[spec["raw"]])
            out[feat] = (transformed - ref_transformed.mean(skipna=True)) / ref_transformed.std(skipna=True, ddof=0)
    out["composition_final_burden"] = out[list(COMPOSITION_FEATURES)].mean(axis=1)
    return out


def build_allen(freq_path: Path) -> pd.DataFrame:
    freq = pd.read_csv(freq_path)
    meta = freq[
        [
            "subject.subjectGuid", "sample.sampleKitGuid", "subject.biologicalSex", "sample.subjectAgeAtDraw",
            "subject.race", "subject.ethnicity", "subject.cmv", "total_cells",
        ]
    ].drop_duplicates("sample.sampleKitGuid")
    meta = meta.rename(
        columns={
            "subject.subjectGuid": "subject_id",
            "sample.sampleKitGuid": "sample_id",
            "subject.biologicalSex": "sex",
            "sample.subjectAgeAtDraw": "age",
            "subject.race": "race",
            "subject.ethnicity": "ethnicity",
            "subject.cmv": "cmv",
        }
    )
    meta["age"] = meta["age"].astype(str).str.replace("+", "", regex=False).astype(float)
    counts = freq.pivot_table(index="sample.sampleKitGuid", columns="AIFI_L3", values="AIFI_L3_count", aggfunc="sum", fill_value=0)
    counts = counts.reset_index().rename(columns={"sample.sampleKitGuid": "sample_id"})
    out = meta.merge(counts, on="sample_id", how="left")
    out["CD4_T_count"] = sum_cols(out, CD4_TOTAL)
    out["CD8_T_count"] = sum_cols(out, CD8_TOTAL)
    out["NK_count"] = sum_cols(out, NK_TOTAL)
    out["B_count"] = sum_cols(out, B_TOTAL)
    out["Mono_count"] = sum_cols(out, MONO_TOTAL)
    out["naive_CD4_within_CD4_T"] = sum_cols(out, NAIVE_CD4) / out["CD4_T_count"].replace(0, np.nan)
    out["naive_CD8_within_CD8_T"] = sum_cols(out, NAIVE_CD8) / out["CD8_T_count"].replace(0, np.nan)
    out["NK_fraction"] = out["NK_count"] / out["total_cells"]
    out["B_fraction"] = out["B_count"] / out["total_cells"]
    out["Mono_fraction"] = out["Mono_count"] / out["total_cells"]
    keep = ["subject_id", "sample_id", "sex", "age", "race", "ethnicity", "cmv", "total_cells"] + [v["raw"] for v in COMPOSITION_FEATURES.values()]
    return out[keep]


def make_figures(combined: pd.DataFrame, assoc: pd.DataFrame, figures_dir: Path):
    plt.rcParams.update({"font.family": "Helvetica", "font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    colors = {"OneK1K_40_89": "#3E6C8D", "Allen_40_89": "#B4505A"}
    labels = {"OneK1K_40_89": "OneK1K 40-89", "Allen_40_89": "Allen 40-89"}
    ax = axes[0]
    bin_edges = [40, 50, 60, 70, 80, 90]
    bin_labels = ["40-49", "50-59", "60-69", "70-79", "80-89"]
    for cohort in ["OneK1K_40_89", "Allen_40_89"]:
        d = combined[combined["cohort"] == cohort]
        binned = d.copy()
        binned["age_bin"] = pd.cut(binned["age"], bins=bin_edges, labels=bin_labels, include_lowest=True, right=False)
        bins = (
            binned.groupby("age_bin", observed=False)
            .agg(
                age_mid=("age", "mean"),
                mean_burden=("composition_final_burden", "mean"),
                se_burden=("composition_final_burden", lambda x: x.std(ddof=1) / np.sqrt(x.notna().sum())),
                n=("composition_final_burden", "count"),
            )
            .dropna(subset=["age_mid"])
            .reset_index()
        )
        ax.errorbar(
            bins["age_mid"],
            bins["mean_burden"],
            yerr=bins["se_burden"],
            color=colors[cohort],
            marker="o",
            ms=4,
            lw=1.6,
            capsize=2.5,
            label=labels[cohort],
        )
        ok = d[["age", "composition_final_burden"]].dropna()
        slope, intercept = np.polyfit(ok["age"], ok["composition_final_burden"], 1)
        xs = np.linspace(ok["age"].min(), ok["age"].max(), 100)
        ax.plot(xs, intercept + slope * xs, color=colors[cohort], lw=1.0, alpha=0.35)
    ax.set_title("Composition burden age trend", loc="left", fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Mean composition burden z-score")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    forest = assoc[assoc["cohort"].isin(["OneK1K_40_89", "Allen_40_89"]) & assoc["feature"].isin(list(COMPOSITION_FEATURES) + ["composition_final_burden"])].copy()
    forest["label"] = forest["feature"].map({k: v["label"] for k, v in COMPOSITION_FEATURES.items()} | {"composition_final_burden": "Composition burden"})
    forest["lower"] = forest["age_beta_per_decade"] - 1.96 * forest["age_se_per_decade"]
    forest["upper"] = forest["age_beta_per_decade"] + 1.96 * forest["age_se_per_decade"]
    order = ["composition_final_burden", "composition_core_naive_CD8_loss", "composition_core_naive_CD4_loss", "composition_core_NK_expansion", "composition_core_B_loss", "composition_core_Mono_expansion"]
    ybase = {feat: i for i, feat in enumerate(order)}
    ax = axes[1]
    for _, row in forest.iterrows():
        offset = -0.14 if row["cohort"] == "OneK1K_40_89" else 0.14
        y = ybase[row["feature"]] + offset
        ax.plot([row["lower"], row["upper"]], [y, y], color=colors[row["cohort"]], lw=2)
        ax.scatter(row["age_beta_per_decade"], y, color=colors[row["cohort"]], s=22)
    ax.axvline(0, color="#666666", ls="--", lw=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["Composition burden" if f == "composition_final_burden" else COMPOSITION_FEATURES[f]["label"] for f in order])
    ax.set_xlabel("Age coefficient per 10 years")
    ax.set_title("Age effects in matched range", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "part4a_allen_composition_burden_validation.png", dpi=450)
    fig.savefig(figures_dir / "part4a_allen_composition_burden_validation.pdf")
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
    parser.add_argument("--allen-frequency", type=Path, default=Path("onek1k_vte_data/external_validation/allen_immunology_of_aging/imm-of-aging_AIFI_L3_frequencies.csv"))
    args = parser.parse_args()
    tables_dir = args.project_dir / "tables"
    figures_dir = args.project_dir / "figures"
    reports_dir = args.project_dir / "reports"

    onek = pd.read_csv(tables_dir / "composition_burden_raw_source_features.tsv", sep="\t")
    onek = add_composition_burden(onek, reference=None)
    onek["cohort"] = "OneK1K_all"
    onek_40_89 = onek[(onek["age"] >= 40) & (onek["age"] <= 89)].copy()
    onek_40_89["cohort"] = "OneK1K_40_89"

    allen_raw = build_allen(args.allen_frequency)
    allen = add_composition_burden(allen_raw, reference=onek_40_89)
    allen["cohort"] = "Allen_all"
    allen_40_89 = allen[(allen["age"] >= 40) & (allen["age"] <= 89)].copy()
    allen_40_89["cohort"] = "Allen_40_89"

    combined = pd.concat(
        [
            onek[["cohort", "donor_id", "age", "sex", "total_cells"] + [v["raw"] for v in COMPOSITION_FEATURES.values()] + list(COMPOSITION_FEATURES) + ["composition_final_burden"]].rename(columns={"donor_id": "sample_id"}),
            onek_40_89[["cohort", "donor_id", "age", "sex", "total_cells"] + [v["raw"] for v in COMPOSITION_FEATURES.values()] + list(COMPOSITION_FEATURES) + ["composition_final_burden"]].rename(columns={"donor_id": "sample_id"}),
            allen[["cohort", "sample_id", "age", "sex", "total_cells"] + [v["raw"] for v in COMPOSITION_FEATURES.values()] + list(COMPOSITION_FEATURES) + ["composition_final_burden"]],
            allen_40_89[["cohort", "sample_id", "age", "sex", "total_cells"] + [v["raw"] for v in COMPOSITION_FEATURES.values()] + list(COMPOSITION_FEATURES) + ["composition_final_burden"]],
        ],
        ignore_index=True,
    )
    combined.to_csv(tables_dir / "part4a_allen_onek1k_composition_burden_features.tsv", sep="\t", index=False)

    rows = []
    for cohort, df in combined.groupby("cohort"):
        for feat in list(COMPOSITION_FEATURES) + ["composition_final_burden"]:
            row = {"cohort": cohort, "feature": feat}
            row.update(ols_age(df, feat, cmv=False))
            if cohort.startswith("Allen"):
                cmv = ols_age(df.assign(cmv=allen.set_index("sample_id").reindex(df["sample_id"])["cmv"].to_numpy()) if "cmv" not in df else df, feat, cmv=True)
                row["age_beta_per_decade_cmv_adjusted"] = cmv["age_beta_per_decade"]
                row["age_p_cmv_adjusted"] = cmv["age_p"]
            rows.append(row)
    assoc = pd.DataFrame(rows)
    assoc["age_fdr_within_cohort"] = np.nan
    for cohort in assoc["cohort"].unique():
        idx = assoc["cohort"] == cohort
        assoc.loc[idx, "age_fdr_within_cohort"] = bh_fdr(assoc.loc[idx, "age_p"])
    assoc.to_csv(tables_dir / "part4a_allen_composition_burden_age_association.tsv", sep="\t", index=False)

    make_figures(combined, assoc, figures_dir)

    cohort_summary = combined.groupby("cohort").agg(n=("sample_id", "nunique"), age_min=("age", "min"), age_max=("age", "max"), age_mean=("age", "mean")).reset_index()
    show = assoc[assoc["cohort"].isin(["OneK1K_40_89", "Allen_40_89"])].copy()
    for c in ["age_beta_per_decade", "age_p", "age_fdr_within_cohort", "age_beta_per_decade_cmv_adjusted", "age_p_cmv_adjusted"]:
        if c in show.columns:
            show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.3g}")
    report = f"""# Part 4A Allen Composition Burden Validation

Allen composition burden was reconstructed directly from AIFI_L3 cell frequencies without reclustering. OneK1K was restricted to the Allen-compatible 40-89 age range for the primary comparison.

Allen burden features were scaled using the OneK1K 40-89 reference distribution, so the external values are on the OneK1K age-matched scale.

## Cohort Summary

{markdown_table(cohort_summary.round(2))}

## Age-Matched Age Associations

{markdown_table(show[["cohort", "feature", "n", "age_beta_per_decade", "age_p", "age_fdr_within_cohort", "age_beta_per_decade_cmv_adjusted", "age_p_cmv_adjusted"]])}

## Outputs

- `tables/part4a_allen_onek1k_composition_burden_features.tsv`
- `tables/part4a_allen_composition_burden_age_association.tsv`
- `figures/part4a_allen_composition_burden_validation.png/.pdf`
"""
    (reports_dir / "PART4A_ALLEN_COMPOSITION_BURDEN_VALIDATION.md").write_text(report)
    print("Wrote Part 4A Allen composition burden validation.")
    print(show[["cohort", "feature", "n", "age_beta_per_decade", "age_p", "age_fdr_within_cohort"]].to_string(index=False))


if __name__ == "__main__":
    main()
