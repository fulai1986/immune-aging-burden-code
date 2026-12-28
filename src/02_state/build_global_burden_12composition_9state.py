#!/usr/bin/env python3
"""Build the revised 12-composition + 9-state equal-feature global burden."""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent.parent
OUT = ROOT / "global_burden_12composition_9state"
OUT.mkdir(exist_ok=True)

input_data = pd.read_csv(ROOT / "age_prediction_12composition_9state/model_input.tsv", sep="\t")
manifest = pd.read_csv(ROOT / "age_prediction_12composition_9state/feature_manifest.tsv", sep="\t")
state_selection = pd.read_csv(ROOT / "l2_state_stability_age_intersection_9.tsv", sep="\t")
l1_age = pd.read_csv(WORKSPACE / "oneK1K_5_lineages_PBMC_age_associations.tsv", sep="\t").set_index("lineage")
l2_age = pd.read_csv(WORKSPACE / "oneK1K_19_subtypes_age_associations.tsv", sep="\t").set_index("subtype")
donor_meta = pd.read_csv(Path("__WORK__/project/aging/tables/donor_metadata.tsv"), sep="\t")

assert input_data.donor_id.is_unique and len(input_data) == 981
assert manifest.feature.is_unique and len(manifest) == 21
assert len(state_selection) == 9 and state_selection.candidate_id.is_unique
comp = manifest.loc[manifest.feature_type == "composition", "feature"].tolist()
state = manifest.loc[manifest.feature_type == "state", "feature"].tolist()
assert len(comp) == 12 and len(state) == 9
assert set(state) == {"state__" + x for x in state_selection.candidate_id}
assert set(comp + state) <= set(input_data.columns)

data = input_data.merge(donor_meta[["donor_id", "total_cells"]], on="donor_id", how="left", validate="one_to_one")
assert data[["age", "sex", "pool", "total_cells"]].notna().all().all()
assert (data.total_cells > 0).all()

definitions = []
for f in comp:
    if f.startswith("L1_"):
        row = l1_age.loc[{"L1_CD4": "CD4", "L1_CD8": "CD8", "L1_NK": "NK",
                          "L1_B": "B", "L1_Monocyte": "Monocyte"}[f]]
        denominator = "PBMCs"
    else:
        subtype = f.removeprefix("L2_")
        row = l2_age.loc[subtype]
        denominator = {"CD4": "CD4+ T cells", "CD8": "CD8+ T cells", "NK": "NK cells",
                       "B": "B lineage", "Monocyte": "monocytes"}[row.lineage]
    beta = float(row.adjusted_beta_logit_per_10y)
    fdr = float(row.adjusted_fdr_5 if f.startswith("L1_") else row.adjusted_fdr_19)
    assert np.isfinite(beta) and beta != 0 and fdr < 0.05, (f, beta, fdr)
    definitions.append({"feature": f, "layer": "composition", "denominator": denominator,
                        "direction_source": "sex/pool-adjusted age association", "age_beta_per_decade": beta,
                        "age_fdr": fdr, "direction_multiplier": int(np.sign(beta))})

state_map = state_selection.set_index("candidate_id")
for f in state:
    key = f.removeprefix("state__")
    row = state_map.loc[key]
    beta = float(row.age_beta_per_decade)
    fdr = float(row.age_fdr)
    assert np.isfinite(beta) and beta != 0 and fdr < 0.05, (f, beta, fdr)
    definitions.append({"feature": f, "layer": "state", "denominator": "parent L2 subtype",
                        "direction_source": "age/sex/pool/subtype-cell-count-adjusted age association",
                        "age_beta_per_decade": beta, "age_fdr": fdr,
                        "direction_multiplier": int(np.sign(beta))})

definition = pd.DataFrame(definitions)
assert (definition.direction_multiplier == -1).sum() >= 1
raw = data.set_index("donor_id")[comp + state].apply(pd.to_numeric, errors="coerce")
mean = raw.mean(axis=0, skipna=True)
sd = raw.std(axis=0, ddof=0, skipna=True)
assert (sd > 0).all()
definition["onek1k_raw_mean"] = definition.feature.map(mean)
definition["onek1k_raw_sd"] = definition.feature.map(sd)
definition["n_donors_available"] = definition.feature.map(raw.notna().sum(axis=0))
definition.to_csv(OUT / "feature_definitions_and_scaling.tsv", sep="\t", index=False)

# Orient after scaling; this is equivalent to scaling the oriented raw values.
z = (raw - mean) / sd
for row in definition.itertuples():
    z[row.feature] *= row.direction_multiplier

out = data[["donor_id", "age", "sex", "pool", "total_cells"]].set_index("donor_id").join(z.add_prefix("z__"))
out["n_composition_available"] = z[comp].notna().sum(axis=1)
out["n_state_available"] = z[state].notna().sum(axis=1)
out["n_global_available"] = z.notna().sum(axis=1)
out["composition_burden"] = z[comp].mean(axis=1, skipna=True)
out["state_burden"] = z[state].mean(axis=1, skipna=True)
out["global_burden"] = z[comp + state].mean(axis=1, skipna=True)
out["global_burden_complete_21"] = z[comp + state].mean(axis=1, skipna=False)
out["global_burden_equal_layers"] = (out.composition_burden + out.state_burden) / 2

def age_association(frame: pd.DataFrame, score: str, coverage=False) -> dict:
    use = frame.loc[frame[score].notna()].copy()
    x = pd.DataFrame({"age10": use.age / 10, "log10_total_cells": np.log10(use.total_cells),
                      "sex": use.sex.astype(str), "pool": use.pool.astype(str)}, index=use.index)
    if coverage:
        x["n_state_available"] = use.n_state_available
    x = pd.get_dummies(x, columns=["sex", "pool"], drop_first=True, dtype=float)
    x = sm.add_constant(x)
    fit = sm.OLS(use[score], x).fit(cov_type="HC3")
    ci = fit.conf_int().loc["age10"]
    return {"analysis": score + ("_plus_coverage" if coverage else ""), "n_donors": len(use),
            "age_beta_per_decade": fit.params["age10"], "age_ci_low": ci.iloc[0],
            "age_ci_high": ci.iloc[1], "age_p": fit.pvalues["age10"],
            "spearman_rho": spearmanr(use.age, use[score]).statistic}

rows = [age_association(out, name) for name in ["composition_burden", "state_burden", "global_burden",
                                                  "global_burden_complete_21", "global_burden_equal_layers"]]
rows.append(age_association(out, "global_burden", coverage=True))
pd.DataFrame(rows).to_csv(OUT / "burden_age_associations.tsv", sep="\t", index=False)

# Age-independent deviation is defined after burden construction, including
# the technical covariates used in the primary association model.
rx = pd.DataFrame({"age10": out.age / 10, "log10_total_cells": np.log10(out.total_cells),
                   "sex": out.sex.astype(str), "pool": out.pool.astype(str)}, index=out.index)
rx = sm.add_constant(pd.get_dummies(rx, columns=["sex", "pool"], drop_first=True, dtype=float))
resfit = sm.OLS(out.global_burden, rx).fit()
out["global_burden_residual"] = resfit.resid
out.to_csv(OUT / "donor_global_burden.tsv", sep="\t", index_label="donor_id")

coverage = out.n_state_available.value_counts().sort_index().rename_axis("n_state_available").reset_index(name="n_donors")
coverage.to_csv(OUT / "state_feature_coverage.tsv", sep="\t", index=False)
age_bins = [19, 40, 60, 75, 85, 98]
age_labels = ["19–39", "40–59", "60–74", "75–84", "85–97"]
age_group = pd.cut(out.age, bins=age_bins, labels=age_labels, right=False)
age_coverage = out.groupby(age_group, observed=True).agg(
    n_donors=("age", "size"),
    mean_state_features=("n_state_available", "mean"),
    n_complete_21=("n_global_available", lambda x: (x == 21).sum()),
).reset_index().rename(columns={"age": "age_group"})
age_coverage.to_csv(OUT / "feature_coverage_by_age_group.tsv", sep="\t", index=False)
with (OUT / "construction_report.md").open("w") as fh:
    fh.write("# Revised global immune aging burden\n\n")
    fh.write("OneK1K donors: 981. Features: 12 composition + 9 state. Each feature is standardized to its OneK1K donor mean and population SD, then multiplied by the sign of its adjusted age coefficient. The primary global burden is the mean of available oriented feature z scores, matching the original equal-feature rule.\n\n")
    fh.write("The state score has lineage-specific cell-count filtering (minimum 20 cells per donor-subtype); missing state features are not imputed. The complete-21 score and equal-layer score are sensitivity analyses.\n\n")
    fh.write("## Feature coverage\n\n" + coverage.to_markdown(index=False) + "\n\n")
    fh.write("## Coverage by age group\n\n" + age_coverage.to_markdown(index=False, floatfmt=".2f") + "\n\n")
    rho, p = spearmanr(out.age, out.n_state_available)
    fh.write(f"Available state-feature count decreases with age (Spearman rho = {rho:.3f}, p = {p:.2g}); complete-case analysis therefore represents a younger subset.\n\n")
    fh.write("## Age associations\n\n" + pd.DataFrame(rows).to_markdown(index=False, floatfmt=".5g") + "\n\n")
    fh.write("Age effects are from OLS adjusted for sex, pool, and log10(total PBMC count), with HC3 confidence intervals. Spearman rho is unadjusted. The coverage sensitivity additionally adjusts for the number of available state features.\n\n")
    fh.write("## Cross-score correlations\n\n")
    fh.write(f"Composition versus state burden: Pearson r = {pearsonr(out.composition_burden, out.state_burden).statistic:.3f}.\n\n")
    fh.write("The residual is from global burden ~ age + sex + pool + log10(total cells). It is for age-independent burden comparison; age is not removed from the primary burden.\n")
print("Direction flips:", definition.loc[definition.direction_multiplier == -1, "feature"].tolist())
print("Coverage:\n", coverage.to_string(index=False))
print("Associations:\n", pd.DataFrame(rows).to_string(index=False))
