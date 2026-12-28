#!/usr/bin/env python3
"""Age- and covariate-adjusted composition/state burden residuals for Figures 3 and 4."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "donor_global_burden.tsv"
OUT = ROOT / "composition_state_global_residual_quadrants"

donors = pd.read_csv(DATA, sep="\t")
required = ["donor_id", "age", "sex", "pool", "total_cells",
            "composition_burden", "state_burden", "global_burden"]
donors = donors.dropna(subset=required).copy()
assert donors.donor_id.is_unique and (donors.total_cells > 0).all()

# Match the previously specified primary association model for all three scores.
design = pd.DataFrame({"age10": donors.age / 10,
                       "log10_total_cells": np.log10(donors.total_cells),
                       "sex": donors.sex.astype(str),
                       "pool": donors.pool.astype(str)}, index=donors.index)
design = sm.add_constant(pd.get_dummies(design, columns=["sex", "pool"],
                                         drop_first=True, dtype=float))
old = donors.global_burden_residual.copy()
model_rows = []
for score in ("composition_burden", "state_burden", "global_burden"):
    fit = sm.OLS(donors[score], design).fit()
    donors[f"{score}_residual"] = fit.resid
    model_rows.append({"burden": score, "n_donors": len(donors),
                       "model": "burden ~ age + sex + pool + log10(total PBMC count)",
                       "r_squared": fit.rsquared,
                       "max_abs_residual_mean": abs(fit.resid.mean())})

diff = np.max(np.abs(donors.global_burden_residual - old))
assert diff < 1e-10, f"Global residual differs from existing calculation: {diff}"

donors[["donor_id", "age", "sex", "pool", "total_cells",
        "n_composition_available", "n_state_available",
        "composition_burden", "state_burden", "global_burden",
        "composition_burden_residual", "state_burden_residual",
        "global_burden_residual"]].to_csv(
            OUT.with_suffix(".tsv"), sep="\t", index=False)
pd.DataFrame(model_rows).to_csv(ROOT / "burden_residual_model_summary.tsv",
                                sep="\t", index=False)
