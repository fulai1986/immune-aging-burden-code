#!/usr/bin/env python3
"""Summarize age association of transferred, frozen burden scores."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parent


def main():
    rows = []
    for cohort in ("onek", "allen"):
        data = pd.read_csv(BASE / f"{cohort}_locked_12_9_21_burdens.tsv", sep="\t")
        data["age_years"] = pd.to_numeric(data.age_years, errors="coerce")
        for burden in ("composition", "state", "global"):
            y = f"{burden}_burden"
            rank_dat = data[["age_years", y]].dropna().copy()
            dat = data[["age_years", "sex", "pool", y]].dropna().copy()
            rho, p = spearmanr(rank_dat.age_years, rank_dat[y])
            fit = smf.ols(f"{y} ~ age_years + C(sex) + C(pool)", data=dat).fit(cov_type="HC3")
            beta = fit.params["age_years"] * 10
            ci = fit.conf_int().loc["age_years"] * 10
            rows.append({"cohort": cohort, "burden": burden,
                         "n_spearman": len(rank_dat), "n_adjusted": len(dat),
                         "rho_age": rho, "spearman_p": p,
                         "adjusted_beta_per_10y": beta,
                         "adjusted_ci_low": ci.iloc[0], "adjusted_ci_high": ci.iloc[1],
                         "adjusted_p": fit.pvalues["age_years"],
                         "r_squared": fit.rsquared})
    out = pd.DataFrame(rows)
    out.to_csv(BASE / "locked_burden_age_validation.tsv", sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
