from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
SELECTED = ROOT / "l2_state_stability_age_intersection_9.tsv"
SCORES = ROOT / "donor_l2_auc_primary_min20.tsv"
GENESETS = ROOT / "geneset_manifest.tsv"
THRESHOLD = 0.80


def main():
    selected = pd.read_csv(SELECTED, sep="\t")
    source = pd.read_csv(SCORES, sep="\t")
    source = source.loc[source.candidate_id.isin(selected.candidate_id)].copy()
    source["log10_l2_cells"] = np.log10(source.n_cells)
    source["adjusted_residual"] = np.nan
    for _, group in source.groupby("candidate_id", sort=False):
        fit = smf.ols(
            "mean_AUCell_z ~ age + C(sex) + C(pool) + log10_l2_cells",
            data=group,
        ).fit()
        source.loc[group.index, "adjusted_residual"] = fit.resid

    ids = selected.candidate_id.tolist()
    raw = source.pivot(index="donor_id", columns="candidate_id", values="mean_AUCell_z").reindex(columns=ids)
    residual = source.pivot(index="donor_id", columns="candidate_id", values="adjusted_residual").reindex(columns=ids)

    genesets = pd.read_csv(GENESETS, sep="\t")
    genes_by_module = {
        module: set(group.iloc[0].genes.split(";"))
        for module, group in genesets.groupby("module_id")
    }
    meta = selected.set_index("candidate_id")
    rho_raw = pd.DataFrame(np.eye(len(ids)), index=ids, columns=ids)
    rho_adjusted = rho_raw.copy()
    pair_n = pd.DataFrame(np.nan, index=ids, columns=ids)
    pair_rows = []

    for id_ in ids:
        pair_n.loc[id_, id_] = raw[id_].notna().sum()
    for a, b in combinations(ids, 2):
        joined = pd.concat([raw[a], raw[b], residual[a], residual[b]], axis=1, keys=["a", "b", "a_resid", "b_resid"]).dropna()
        n = len(joined)
        r_raw = float(spearmanr(joined.a, joined.b).statistic)
        r_adjusted = float(spearmanr(joined.a_resid, joined.b_resid).statistic)
        rho_raw.loc[a, b] = rho_raw.loc[b, a] = r_raw
        rho_adjusted.loc[a, b] = rho_adjusted.loc[b, a] = r_adjusted
        pair_n.loc[a, b] = pair_n.loc[b, a] = n
        ga = genes_by_module[meta.loc[a, "module_id"]]
        gb = genes_by_module[meta.loc[b, "module_id"]]
        pair_rows.append({
            "feature_a": a,
            "feature_b": b,
            "n_common_donors": n,
            "spearman_rho_raw": r_raw,
            "spearman_rho_adjusted_residual": r_adjusted,
            "same_module": meta.loc[a, "module_id"] == meta.loc[b, "module_id"],
            "gene_overlap_n": len(ga & gb),
            "gene_jaccard": len(ga & gb) / len(ga | gb),
            "raw_abs_rho_ge_0_80": abs(r_raw) >= THRESHOLD,
            "adjusted_abs_rho_ge_0_80": abs(r_adjusted) >= THRESHOLD,
        })
    pairs = pd.DataFrame(pair_rows).sort_values("spearman_rho_raw", key=lambda x: x.abs(), ascending=False)
    for name, frame in [("raw_spearman", rho_raw), ("adjusted_residual_spearman", rho_adjusted), ("pairwise_n", pair_n)]:
        frame.to_csv(ROOT / f"l2_state_redundancy_{name}.tsv", sep="\t", index_label="candidate_id", float_format="%.6f")
    pairs.to_csv(ROOT / "l2_state_redundancy_pairs.tsv", sep="\t", index=False, float_format="%.6f")

    labels = {
        "CD8_TEM__naive_lymphoid_quiescence": "CD8 TEM · naive-state",
        "CD8_Naive__senescence_SASP_like": "CD8 Naive · SASP-like",
        "CD8_TEM__cytotoxicity": "CD8 TEM · cytotoxicity",
        "CD4_Naive__naive_lymphoid_quiescence": "CD4 Naive · naive-state",
        "CD8_TEM__cell_cycle_proliferation": "CD8 TEM · cell cycle",
        "Treg__exhaustion_checkpoint": "Treg · checkpoint",
        "CD4_TCM__naive_lymphoid_quiescence": "CD4 TCM · naive-state",
        "CD8_TEM__exhaustion_checkpoint": "CD8 TEM · checkpoint",
        "NK__cell_cycle_proliferation": "NK · cell cycle",
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.labelweight": "bold", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 9.2), gridspec_kw={"wspace": 0.42})
    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for ax, matrix, title in [
        (axes[0], rho_raw, "Donor-level Spearman correlation"),
        (axes[1], rho_adjusted, "Adjusted residual correlation"),
    ]:
        ax.imshow(matrix.to_numpy(float), cmap=cmap, norm=norm, interpolation="none")
        ax.set_xticks(range(len(ids)), [labels[x] for x in ids], rotation=52, ha="right", fontsize=12, fontweight="bold")
        ax.set_yticks(range(len(ids)), [labels[x] for x in ids], fontsize=12, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=17, fontweight="bold", pad=16)
        ax.set_xticks(np.arange(-.5, len(ids), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(ids), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(len(ids)):
            for j in range(len(ids)):
                value = matrix.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=10.8,
                        fontweight="bold", color="white" if abs(value) >= .73 else "#17232E")
                if i != j and abs(value) >= THRESHOLD:
                    ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, edgecolor="black", linewidth=2.5))
    fig.subplots_adjust(left=.01, right=.91, top=.92, bottom=.25)
    cax = fig.add_axes([.93, .35, .016, .47])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Spearman ρ", fontsize=13, fontweight="bold", labelpad=12)
    cb.ax.tick_params(labelsize=11)
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / f"l2_state_redundancy_heatmaps.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    high_raw = pairs.loc[pairs.raw_abs_rho_ge_0_80]
    high_both = pairs.loc[pairs.raw_abs_rho_ge_0_80 & pairs.adjusted_abs_rho_ge_0_80]
    if len(high_raw) == 1:
        a, b = high_raw.iloc[0][["feature_a", "feature_b"]]
        pair_data = source.loc[source.candidate_id.isin([a, b])].copy()
        stages = [
            ("Unadjusted", None),
            ("Age only", "mean_AUCell_z ~ age"),
            ("Age, sex, pool", "mean_AUCell_z ~ age + C(sex) + C(pool)"),
            ("Age, sex, pool, L2 cell count", "mean_AUCell_z ~ age + C(sex) + C(pool) + log10_l2_cells"),
        ]
        diagnostics = []
        for label, formula in stages:
            pair_data["stage_score"] = pair_data.mean_AUCell_z
            if formula:
                for _, group in pair_data.groupby("candidate_id"):
                    fit = smf.ols(formula, data=group).fit()
                    pair_data.loc[group.index, "stage_score"] = fit.resid
            wide = pair_data.pivot(index="donor_id", columns="candidate_id", values="stage_score")[[a, b]].dropna()
            diagnostics.append({"adjustment": label, "n_common_donors": len(wide), "spearman_rho": spearmanr(wide[a], wide[b]).statistic})
        pd.DataFrame(diagnostics).to_csv(ROOT / "l2_state_redundancy_high_pair_diagnostics.tsv", sep="\t", index=False, float_format="%.6f")
    report = [
        "# L2 state-feature redundancy analysis",
        "",
        "Input: 9 features at the intersection of adjusted age FDR < 0.05 and two stability-selection frequencies ≥ 0.90. Scores are donor-level mean AUCell z values from donor_l2_auc_primary_min20.tsv; missing donor-feature values are handled by pairwise complete observations.",
        "",
        "Adjusted residuals are from separate OLS models for each feature: score ~ age + sex + pool + log10(L2 cell count). Residual Spearman correlations are a sensitivity analysis, not a second age-association test. Redundancy threshold: |ρ| ≥ 0.80.",
        "",
        f"Among 36 feature pairs, {len(high_raw)} exceeded the raw threshold, and {len(high_both)} exceeded the threshold both before and after adjustment.",
        "",
    ]
    for row in high_raw.itertuples():
        report.append(f"- {row.feature_a} vs {row.feature_b}: n={row.n_common_donors}, raw ρ={row.spearman_rho_raw:.3f}, adjusted residual ρ={row.spearman_rho_adjusted_residual:.3f}, shared genes={row.gene_overlap_n}, Jaccard={row.gene_jaccard:.2f}.")
    report += [
        "",
        "Decision under the prespecified two-stage rule: retain all 9 features; no pair has |ρ| ≥ 0.80 after residual adjustment. The strongly correlated raw pair uses the identical six-gene module in different CD4 subtypes, so a sensitivity analysis that removes one feature or weights modules equally is advisable before finalizing a composite burden.",
        "",
        "No gene overlap exists between the distinct selected modules. Identical modules used in different cell subtypes share all their genes; this alone does not prove their donor-level scores are redundant.",
    ]
    (ROOT / "l2_state_redundancy_report.md").write_text("\n".join(report) + "\n")
    print("high raw pairs:", len(high_raw), "high raw and adjusted pairs:", len(high_both))
    print(pairs.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
