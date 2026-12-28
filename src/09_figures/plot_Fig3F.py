#!/usr/bin/env python3
"""Plot the primary global immune aging burden against age by sex."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parent
SOURCE = Path('__WORK__/onek/results/aucell_l2/global_burden_12composition_9state')
DATA = SOURCE / "donor_global_burden.tsv"
ASSOCIATIONS = ROOT.parents[3] / "supplementary_data/S_BURDEN/C_age_associations.tsv"
OUT = ROOT / "Fig3F"

donors = pd.read_csv(DATA, sep="\t")
donors = donors.loc[donors["global_burden"].notna()].copy()
assert len(donors) == 981 and set(donors.sex) == {"female", "male"}
association = pd.read_csv(ASSOCIATIONS, sep="\t").set_index("analysis").loc["global_burden"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.labelsize": 15,
    "axes.labelweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

fig, ax = plt.subplots(figsize=(8.3, 5.8))
colors = {"female": "#D9516B", "male": "#0873AE"}
summary_rows = []
for sex in ("female", "male"):
    group = donors.loc[donors.sex == sex].sort_values("age")
    color = colors[sex]
    ax.scatter(group.age, group.global_burden, s=23, alpha=0.23,
               color=color, edgecolors="none", rasterized=False, zorder=2)

    # Separate descriptive linear trends; ribbons are 95% confidence intervals
    # for the mean trend, not prediction intervals.
    fit = sm.OLS(group.global_burden, sm.add_constant(group.age)).fit(cov_type="HC3")
    ages = np.linspace(group.age.min(), group.age.max(), 250)
    prediction = fit.get_prediction(sm.add_constant(ages)).summary_frame(alpha=0.05)
    ax.fill_between(ages, prediction.mean_ci_lower.to_numpy(),
                    prediction.mean_ci_upper.to_numpy(), color=color,
                    alpha=0.14, linewidth=0, zorder=1)
    ax.plot(ages, prediction["mean"], color=color, linewidth=3.2,
            label=f"{sex.capitalize()} (n = {len(group)})", zorder=3)
    ci = fit.conf_int().loc["age"].to_numpy() * 10
    summary_rows.append({"sex": sex, "n_donors": len(group),
                         "unadjusted_slope_per_10_years": fit.params["age"] * 10,
                         "unadjusted_slope_ci_low": ci[0],
                         "unadjusted_slope_ci_high": ci[1]})

ax.set_xlim(17, 99)
ax.set_ylim(-1.15, 1.16)
ax.set_xticks(np.arange(20, 101, 10))
ax.set_yticks(np.arange(-1.0, 1.01, 0.5))
ax.set_xlabel("Age (years)", labelpad=10)
ax.set_ylabel("Global immune aging burden", labelpad=10)
ax.grid(True, color="#E5E9EC", linewidth=0.9, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#63727E")
ax.tick_params(width=1.2, length=5, colors="#26323C")

mantissa, exponent = f"{association.age_p:.1e}".split("e")
power = str(int(exponent)).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
annotation = (f"Adjusted β / 10 years = {association.age_beta_per_decade:.3f} "
              f"(95% CI {association.age_ci_low:.3f}–{association.age_ci_high:.3f})\n"
              f"P = {mantissa} × 10{power}   ·   Spearman ρ = {association.spearman_rho:.2f}")
ax.text(0.035, 0.965, annotation, transform=ax.transAxes, ha="left", va="top",
        fontsize=12.2, fontweight="bold", color="#26323C",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 4.5},
        zorder=5)
ax.legend(loc="lower right", frameon=False, fontsize=12.2, labelspacing=0.55,
          handlelength=2.3)

fig.subplots_adjust(left=0.15, right=0.975, bottom=0.15, top=0.97)
for extension in ("png", "pdf", "svg"):
    fig.savefig(OUT.with_suffix(f".{extension}"), dpi=600,
                facecolor="white", bbox_inches="tight", pad_inches=0.1)
plt.close(fig)
assert donors.sex.value_counts().to_dict()=={"female":565,"male":416}
print(annotation)
fig.savefig(ROOT / "preview.png",dpi=110,facecolor="white",bbox_inches="tight",pad_inches=0.1)
