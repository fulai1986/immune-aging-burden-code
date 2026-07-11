#!/usr/bin/env python3
"""Part 3e: data-driven state/pathway burden feature selection.

Combines univariate age association p-values with repeated Elastic Net
stability selection under both 80% subsampling and bootstrap resampling.
"""
from __future__ import annotations


import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def fit_elasticnet(x_train: pd.DataFrame, y_train: np.ndarray, seed: int) -> np.ndarray:
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                ElasticNetCV(
                    l1_ratio=[0.25, 0.5, 0.75, 0.9, 0.95, 1.0],
                    alphas=np.logspace(-3, 2, 80),
                    cv=5,
                    max_iter=20000,
                    random_state=seed,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model.named_steps["model"].coef_


def summarize_coefficients(coef_mat: np.ndarray, features: list[str], prefix: str) -> pd.DataFrame:
    selected = np.abs(coef_mat) > 1e-8
    positive = coef_mat > 1e-8
    negative = coef_mat < -1e-8
    rows = []
    for i, feature in enumerate(features):
        coefs = coef_mat[:, i]
        nz = coefs[selected[:, i]]
        rows.append(
            {
                "feature": feature,
                f"{prefix}_selection_frequency": selected[:, i].mean(),
                f"{prefix}_positive_frequency": positive[:, i].mean(),
                f"{prefix}_negative_frequency": negative[:, i].mean(),
                f"{prefix}_median_coefficient": np.median(coefs),
                f"{prefix}_median_nonzero_coefficient": np.median(nz) if len(nz) else 0.0,
                f"{prefix}_mean_abs_coefficient": np.mean(np.abs(coefs)),
            }
        )
    return pd.DataFrame(rows)


def make_figures(result: pd.DataFrame, figures_dir: Path):
    plt.rcParams.update({"font.family": "Helvetica", "font.size": 8})
    plot = result.sort_values("combined_selection_frequency")
    y = np.arange(len(plot))

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.barh(y - 0.18, plot["subsample_selection_frequency"], height=0.34, color="#3E6C8D", label="80% subsampling")
    ax.barh(y + 0.18, plot["bootstrap_selection_frequency"], height=0.34, color="#B4505A", label="Bootstrap")
    ax.axvline(0.60, color="#111111", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(plot["feature"].str.replace("_", " ", regex=False))
    ax.set_xlabel("Selection frequency")
    ax.set_title("State/pathway Elastic Net stability selection", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "part3e_state_pathway_stability_selection.png", dpi=450)
    fig.savefig(figures_dir / "part3e_state_pathway_stability_selection.pdf")
    plt.close(fig)

    sig = result.copy()
    sig["minus_log10_fdr"] = -np.log10(sig["age_fdr"].clip(1e-300, 1))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    colors = np.where(sig["selected_by_prespecified_rule"], "#D55E00", "#7A7A7A")
    ax.scatter(sig["combined_selection_frequency"], sig["minus_log10_fdr"], s=34, c=colors, alpha=0.85, linewidths=0)
    label_features = set(
        sig.sort_values("age_fdr").head(4)["feature"].tolist()
        + sig.sort_values("combined_selection_frequency", ascending=False).head(4)["feature"].tolist()
    )
    offsets = {
        "cytotoxic_CD8_burden": (0.01, 0),
        "naive_CD8_loss_state": (0.01, 0),
        "exhaustion_checkpoint_CD8": (0.01, 0),
        "cell_cycle_CD8": (0.01, 0),
        "naive_CD4_loss_state": (0.01, 2.0),
        "senescence_SASP_CD8": (0.01, -1.5),
        "B_aging_burden": (0.01, -2.5),
    }
    for _, row in sig.iterrows():
        if row["feature"] in label_features:
            dx, dy = offsets.get(row["feature"], (0.01, 0))
            ax.text(row["combined_selection_frequency"] + dx, row["minus_log10_fdr"] + dy, row["feature"].replace("_", " "), fontsize=6, va="center")
    ax.axvline(0.60, color="#111111", lw=1, ls="--")
    ax.axhline(-np.log10(0.05), color="#111111", lw=1, ls=":")
    ax.set_xlabel("Combined selection frequency")
    ax.set_ylabel("-log10 age FDR")
    ax.set_title("Stability and univariate significance", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "part3e_state_pathway_selection_fdr_scatter.png", dpi=450)
    fig.savefig(figures_dir / "part3e_state_pathway_selection_fdr_scatter.pdf")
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
    parser.add_argument("--n-repeats", type=int, default=200)
    parser.add_argument("--subsample-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=20260602)
    args = parser.parse_args()

    tables_dir = args.project_dir / "tables"
    figures_dir = args.project_dir / "figures"
    reports_dir = args.project_dir / "reports"
    for d in [tables_dir, figures_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    wide = pd.read_csv(tables_dir / "donor_lineage_aging_burden_wide.full_gene_default_AUCell.tsv", sep="\t")
    gene_sets = pd.read_csv(tables_dir / "part2_fullgene_default_AUCell_gene_sets.tsv", sep="\t")
    assoc = pd.read_csv(tables_dir / "burden_age_association.full_gene_default_AUCell.tsv", sep="\t")
    assoc = assoc[assoc["analysis_set"].eq("primary_min30")].copy()
    features = [f for f in gene_sets["feature"].tolist() if f in wide.columns]

    model_df = wide[["donor_id", "age", "sex"] + features].copy()
    x = model_df[features]
    y = model_df["age"].to_numpy(float)
    rng = np.random.default_rng(args.seed)
    n = len(model_df)
    subsample_n = int(np.floor(args.subsample_fraction * n))

    subsample_rows = []
    bootstrap_rows = []
    for i in range(args.n_repeats):
        idx = rng.choice(n, size=subsample_n, replace=False)
        subsample_rows.append(fit_elasticnet(x.iloc[idx], y[idx], args.seed + i))
        bidx = rng.choice(n, size=n, replace=True)
        bootstrap_rows.append(fit_elasticnet(x.iloc[bidx], y[bidx], args.seed + 100000 + i))
    subsample_coef = np.vstack(subsample_rows)
    bootstrap_coef = np.vstack(bootstrap_rows)

    pd.DataFrame(subsample_coef, columns=features).to_csv(tables_dir / "state_pathway_stability_selection_subsample_coefficients.tsv", sep="\t", index=False)
    pd.DataFrame(bootstrap_coef, columns=features).to_csv(tables_dir / "state_pathway_stability_selection_bootstrap_coefficients.tsv", sep="\t", index=False)

    subsample_summary = summarize_coefficients(subsample_coef, features, "subsample")
    bootstrap_summary = summarize_coefficients(bootstrap_coef, features, "bootstrap")
    result = subsample_summary.merge(bootstrap_summary, on="feature")
    result = result.merge(
        gene_sets[["feature", "lineage", "gene_set", "genes"]],
        on="feature",
        how="left",
    )
    result = result.merge(
        assoc[["feature", "n_donors", "age_beta_per_decade", "age_p", "age_fdr", "direction"]],
        on="feature",
        how="left",
    )
    result["combined_selection_frequency"] = (
        result["subsample_selection_frequency"] + result["bootstrap_selection_frequency"]
    ) / 2
    result["combined_positive_frequency"] = (
        result["subsample_positive_frequency"] + result["bootstrap_positive_frequency"]
    ) / 2
    result["combined_negative_frequency"] = (
        result["subsample_negative_frequency"] + result["bootstrap_negative_frequency"]
    ) / 2
    result["median_coefficient_mean"] = (
        result["subsample_median_coefficient"] + result["bootstrap_median_coefficient"]
    ) / 2
    result["age_fdr_lt_0_05"] = result["age_fdr"] < 0.05
    result["positive_univariate_age_effect"] = result["age_beta_per_decade"] > 0
    result["coefficient_sign_stable_positive"] = result["combined_positive_frequency"] >= 0.60
    result["selected_by_prespecified_rule"] = (
        (result["age_fdr"] < 0.05)
        & (result["subsample_selection_frequency"] >= 0.60)
        & (result["bootstrap_selection_frequency"] >= 0.60)
        & (result["combined_positive_frequency"] >= 0.60)
        & (result["age_beta_per_decade"] > 0)
    )
    result["rank_by_combined_selection"] = result["combined_selection_frequency"].rank(method="first", ascending=False).astype(int)
    result["rank_by_age_fdr"] = result["age_fdr"].rank(method="first", ascending=True).astype(int)
    result = result.sort_values(["selected_by_prespecified_rule", "combined_selection_frequency", "age_fdr"], ascending=[False, False, True])

    out_cols = [
        "feature",
        "lineage",
        "gene_set",
        "n_donors",
        "age_beta_per_decade",
        "age_p",
        "age_fdr",
        "subsample_selection_frequency",
        "bootstrap_selection_frequency",
        "combined_selection_frequency",
        "combined_positive_frequency",
        "combined_negative_frequency",
        "median_coefficient_mean",
        "subsample_median_nonzero_coefficient",
        "bootstrap_median_nonzero_coefficient",
        "rank_by_combined_selection",
        "rank_by_age_fdr",
        "selected_by_prespecified_rule",
        "genes",
    ]
    result[out_cols].to_csv(tables_dir / "state_pathway_stability_selection.tsv", sep="\t", index=False)

    selected = result[result["selected_by_prespecified_rule"]].copy()
    selected[out_cols].to_csv(tables_dir / "state_pathway_stability_selected_core.tsv", sep="\t", index=False)
    make_figures(result, figures_dir)

    show = result[out_cols[:-1]].copy()
    for col in [
        "age_beta_per_decade",
        "age_p",
        "age_fdr",
        "subsample_selection_frequency",
        "bootstrap_selection_frequency",
        "combined_selection_frequency",
        "combined_positive_frequency",
        "combined_negative_frequency",
        "median_coefficient_mean",
        "subsample_median_nonzero_coefficient",
        "bootstrap_median_nonzero_coefficient",
    ]:
        show[col] = show[col].map(lambda x: f"{x:.3g}")
    report = f"""# Part 3e State/Pathway Stability Selection

This analysis combines two evidence layers for selecting state/pathway burden features:

1. Univariate age association p-values/FDR from the full-gene default official AUCell donor-level burden analysis.
2. Repeated Elastic Net stability selection using both 80% subsampling and bootstrap resampling.

Elastic Net was run {args.n_repeats} times for 80% subsampling and {args.n_repeats} times for bootstrap resampling. Features were considered selected by the prespecified rule when:

- age FDR < 0.05
- subsampling selection frequency >= 0.60
- bootstrap selection frequency >= 0.60
- combined positive coefficient frequency >= 0.60
- univariate age beta > 0

## Selected Features

{markdown_table(show[show["selected_by_prespecified_rule"].astype(str) == "True"][["feature", "lineage", "gene_set", "age_beta_per_decade", "age_fdr", "subsample_selection_frequency", "bootstrap_selection_frequency", "combined_selection_frequency", "combined_positive_frequency", "selected_by_prespecified_rule"]])}

## Full Ranking

{markdown_table(show[["feature", "lineage", "gene_set", "age_beta_per_decade", "age_fdr", "subsample_selection_frequency", "bootstrap_selection_frequency", "combined_selection_frequency", "combined_positive_frequency", "rank_by_combined_selection", "rank_by_age_fdr", "selected_by_prespecified_rule"]])}

## Outputs

- `tables/state_pathway_stability_selection.tsv`
- `tables/state_pathway_stability_selected_core.tsv`
- `tables/state_pathway_stability_selection_subsample_coefficients.tsv`
- `tables/state_pathway_stability_selection_bootstrap_coefficients.tsv`
- `figures/part3e_state_pathway_stability_selection.png/.pdf`
- `figures/part3e_state_pathway_selection_fdr_scatter.png/.pdf`
"""
    (reports_dir / "PART3E_STATE_PATHWAY_STABILITY_SELECTION.md").write_text(report)
    print("Wrote state/pathway stability selection.")
    print(result[out_cols[:-1]].to_string(index=False))


if __name__ == "__main__":
    main()
