#!/usr/bin/env python3
"""Build final global burden using composition plus effect-stability selected pathways."""
from __future__ import annotations


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


COMPOSITION_FEATURES = [
    "composition_core_naive_CD4_loss",
    "composition_core_naive_CD8_loss",
    "composition_core_NK_expansion",
    "composition_core_B_loss",
    "composition_core_Mono_expansion",
]

FINAL_STATE_FEATURES = [
    "cytotoxic_CD8_burden",
    "naive_CD8_loss_state",
    "cell_cycle_CD8",
    "cytotoxic_NK_burden",
    "senescence_SASP_CD8",
    "B_aging_burden",
]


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


def ols(df: pd.DataFrame, y_col: str):
    use = df[[y_col, "age", "sex", "total_cells"]].dropna().copy()
    y = use[y_col].to_numpy(float)
    age = use["age"].to_numpy(float)
    male = (use["sex"].astype(str).str.lower().to_numpy() == "male").astype(float)
    log_cells = np.log10(use["total_cells"].to_numpy(float))
    x = np.column_stack([np.ones(len(use)), age, male, log_cells])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    dof = max(x.shape[0] - x.shape[1], 1)
    sigma2 = float((resid @ resid) / dof)
    se = np.sqrt(np.diag(np.linalg.pinv(x.T @ x)) * sigma2)
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    return {"n_donors": len(use), "age_beta_per_decade": beta[1] * 10, "age_se_per_decade": se[1] * 10, "age_p": p[1]}


def residualize_age_sex(df: pd.DataFrame, y_col: str) -> pd.Series:
    use = df[[y_col, "age", "sex"]].copy()
    y = use[y_col].to_numpy(float)
    male = (use["sex"].astype(str).str.lower().to_numpy() == "male").astype(float)
    x = np.column_stack([np.ones(len(use)), use["age"].to_numpy(float), male])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return pd.Series(y - x @ beta, index=df.index)


def assign_group(x: pd.Series) -> pd.Series:
    low, high = x.quantile([0.20, 0.80])
    return pd.Series(np.where(x >= high, "high_residual_burden", np.where(x <= low, "low_residual_burden", "middle")), index=x.index)


def markdown_table(df: pd.DataFrame) -> str:
    text = df.astype(str)
    return "\n".join(
        ["| " + " | ".join(text.columns) + " |", "| " + " | ".join(["---"] * len(text.columns)) + " |"]
        + ["| " + " | ".join(row) + " |" for row in text.to_numpy()]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("aging"))
    args = parser.parse_args()
    tables_dir = args.project_dir / "tables"
    reports_dir = args.project_dir / "reports"
    for d in [tables_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    comp_source = pd.read_csv(tables_dir / "donor_global_core_immune_aging_burden.tsv", sep="\t")
    state_wide = pd.read_csv(tables_dir / "donor_lineage_aging_burden_wide.full_gene_default_AUCell.tsv", sep="\t")
    selected = pd.read_csv(tables_dir / "state_pathway_effect_stability_selected_0p9.tsv", sep="\t")

    final = comp_source[["donor_id", "age", "sex", "total_cells"] + COMPOSITION_FEATURES].merge(
        state_wide[["donor_id"] + FINAL_STATE_FEATURES], on="donor_id", how="left"
    )
    final["n_final_features_available"] = final[COMPOSITION_FEATURES + FINAL_STATE_FEATURES].notna().sum(axis=1)
    final["composition_final_burden"] = final[COMPOSITION_FEATURES].mean(axis=1)
    final["state_pathway_final_burden"] = final[FINAL_STATE_FEATURES].mean(axis=1)
    final["global_final_immune_aging_burden"] = final[COMPOSITION_FEATURES + FINAL_STATE_FEATURES].mean(axis=1)
    final["final_burden_residual_age_sex"] = residualize_age_sex(final, "global_final_immune_aging_burden")
    final["final_burden_residual_group"] = assign_group(final["final_burden_residual_age_sex"])
    final.to_csv(tables_dir / "donor_global_final_immune_aging_burden.tsv", sep="\t", index=False)

    feature_defs = []
    for f in COMPOSITION_FEATURES:
        feature_defs.append({"feature": f, "feature_type": "composition", "selection_basis": "predefined composition burden source", "direction": "higher = older immune state"})
    selected_map = selected.set_index("feature").to_dict("index")
    for f in FINAL_STATE_FEATURES:
        row = selected_map.get(f, {})
        feature_defs.append(
            {
                "feature": f,
                "feature_type": "state_pathway",
                "selection_basis": "age-effect forest intersected with 0.9 subsampling/bootstrap stability",
                "lineage": row.get("lineage", ""),
                "gene_set": row.get("gene_set", ""),
                "age_beta_per_decade": row.get("age_beta_per_decade", np.nan),
                "age_fdr": row.get("age_fdr", np.nan),
                "subsample_selection_frequency": row.get("subsample_selection_frequency", np.nan),
                "bootstrap_selection_frequency": row.get("bootstrap_selection_frequency", np.nan),
                "direction": "higher = older immune state",
            }
        )
    pd.DataFrame(feature_defs).to_csv(tables_dir / "global_final_burden_feature_definitions.tsv", sep="\t", index=False)

    features_to_test = COMPOSITION_FEATURES + FINAL_STATE_FEATURES + [
        "composition_final_burden",
        "state_pathway_final_burden",
        "global_final_immune_aging_burden",
    ]
    rows = []
    for f in features_to_test:
        row = {"feature": f, "feature_type": "summary" if f.endswith("_burden") and f.startswith(("composition_final", "state_pathway_final", "global_final")) else ("composition" if f in COMPOSITION_FEATURES else "state_pathway")}
        row.update(ols(final, f))
        rows.append(row)
    assoc = pd.DataFrame(rows)
    assoc["age_fdr"] = bh_fdr(assoc["age_p"])
    assoc.to_csv(tables_dir / "global_final_burden_age_association.tsv", sep="\t", index=False)

    show = assoc.sort_values("age_fdr").copy()
    for c in ["age_beta_per_decade", "age_p", "age_fdr"]:
        show[c] = show[c].map(lambda x: f"{x:.3g}")
    report = f"""# Final Global Immune-Aging Burden

Final global burden includes five composition burden features and six state/pathway burden features selected by the age-effect/stability intersection rule.

## Feature Set

{markdown_table(pd.DataFrame(feature_defs).fillna(""))}

## Age Associations

{markdown_table(show[["feature", "feature_type", "n_donors", "age_beta_per_decade", "age_p", "age_fdr"]])}

## Residual Burden Groups

{markdown_table(final["final_burden_residual_group"].value_counts().rename_axis("group").reset_index(name="n_donors"))}

## Outputs

- `tables/donor_global_final_immune_aging_burden.tsv`
- `tables/global_final_burden_feature_definitions.tsv`
- `tables/global_final_burden_age_association.tsv`
"""
    (reports_dir / "PART3G_FINAL_GLOBAL_IMMUNE_AGING_BURDEN.md").write_text(report)
    print("Wrote final global burden.")
    print(assoc.sort_values("age_fdr").to_string(index=False))
    print(final["final_burden_residual_group"].value_counts().to_string())


if __name__ == "__main__":
    main()
