#!/usr/bin/env python3
"""Random Forest immune-age SHAP explanation in OneK1K and Allen."""
from __future__ import annotations


import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


FEATURE_LABELS = {
    "composition_core_naive_CD4_loss": "Naive CD4 loss",
    "composition_core_naive_CD8_loss": "Naive CD8 loss",
    "composition_core_NK_expansion": "NK expansion",
    "composition_core_B_loss": "B loss",
    "composition_core_Mono_expansion": "Mono expansion",
    "cytotoxic_CD8_burden": "CD8 cytotoxicity",
    "naive_CD8_loss_state": "Naive CD8 state loss",
    "cell_cycle_CD8": "CD8 cell cycle",
    "cytotoxic_NK_burden": "NK cytotoxicity",
    "senescence_SASP_CD8": "CD8 SASP-like",
    "B_aging_burden": "B aging-like",
}

FEATURE_GROUP = {
    "composition_core_naive_CD4_loss": "composition",
    "composition_core_naive_CD8_loss": "composition",
    "composition_core_NK_expansion": "composition",
    "composition_core_B_loss": "composition",
    "composition_core_Mono_expansion": "composition",
    "cytotoxic_CD8_burden": "state_pathway",
    "naive_CD8_loss_state": "state_pathway",
    "cell_cycle_CD8": "state_pathway",
    "cytotoxic_NK_burden": "state_pathway",
    "senescence_SASP_CD8": "state_pathway",
    "B_aging_burden": "state_pathway",
}


def explain_dataset(model, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    imputer = model.named_steps["imputer"]
    rf = model.named_steps["model"]
    x_imp = imputer.transform(x)
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(x_imp)
    expected = np.asarray(explainer.expected_value).ravel()[0]
    return np.asarray(shap_values), x_imp, float(expected)


def summarize_shap(shap_values: np.ndarray, x: pd.DataFrame, cohort: str) -> pd.DataFrame:
    rows = []
    for i, feature in enumerate(x.columns):
        vals = shap_values[:, i]
        feature_values = x[feature].to_numpy(float)
        corr = np.nan
        if np.nanstd(feature_values) > 0 and np.nanstd(vals) > 0:
            corr = float(np.corrcoef(feature_values, vals)[0, 1])
        rows.append(
            {
                "cohort": cohort,
                "feature": feature,
                "label": FEATURE_LABELS[feature],
                "feature_group": FEATURE_GROUP[feature],
                "mean_abs_shap_years": float(np.mean(np.abs(vals))),
                "mean_shap_years": float(np.mean(vals)),
                "sd_shap_years": float(np.std(vals, ddof=0)),
                "feature_value_shap_correlation": corr,
            }
        )
    out = pd.DataFrame(rows).sort_values("mean_abs_shap_years", ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def make_figures(summary: pd.DataFrame, shap_data: dict[str, dict], figures_dir: Path):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )
    order = (
        summary[summary["cohort"] == "OneK1K"]
        .sort_values("mean_abs_shap_years", ascending=True)["feature"]
        .tolist()
    )
    labels = [FEATURE_LABELS[f] for f in order]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), gridspec_kw={"width_ratios": [1.0, 1.1]})
    ax = axes[0]
    y = np.arange(len(order))
    d = summary[summary["cohort"] == "OneK1K"].set_index("feature").loc[order]
    ax.barh(y, d["mean_abs_shap_years"], height=0.62, color="#0072B2")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean |SHAP|, years")
    ax.set_title("OneK1K RF feature contribution", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    features_desc = summary[summary["cohort"] == "OneK1K"].sort_values("mean_abs_shap_years", ascending=False)["feature"].tolist()
    for j, feature in enumerate(features_desc[::-1]):
        idx = shap_data["OneK1K"]["features"].index(feature)
        vals = shap_data["OneK1K"]["shap_values"][:, idx]
        feat = shap_data["OneK1K"]["x_values"][:, idx]
        rng = np.random.default_rng(20260602 + j)
        yj = np.full(len(vals), j) + rng.normal(0, 0.055, len(vals))
        sc = ax.scatter(vals, yj, c=feat, cmap="viridis", s=7, alpha=0.45, linewidths=0)
    ax.axvline(0, color="#666666", lw=1, ls="--")
    ax.set_yticks(range(len(features_desc)))
    ax.set_yticklabels([FEATURE_LABELS[f] for f in features_desc[::-1]])
    ax.set_xlabel("SHAP value, years")
    ax.set_title("OneK1K RF SHAP distributions", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.04)
    cbar.set_label("Feature value")

    for label, ax_i in zip(["A", "B"], axes):
        ax_i.text(-0.12, 1.06, label, transform=ax_i.transAxes, fontsize=10, fontweight="bold", va="top")
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "part4d_random_forest_shap_summary.png", dpi=450)
    fig.savefig(figures_dir / "part4d_random_forest_shap_summary.pdf")
    plt.close(fig)

    colors = {"OneK1K": "#0072B2", "Allen": "#D55E00"}
    order = (
        summary[summary["cohort"] == "OneK1K"]
        .sort_values("mean_abs_shap_years", ascending=True)["feature"]
        .tolist()
    )
    labels = [FEATURE_LABELS[f] for f in order]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9), gridspec_kw={"width_ratios": [1.05, 1.1]})
    ax = axes[0]
    y = np.arange(len(order))
    width = 0.36
    for offset, cohort in [(-width / 2, "OneK1K"), (width / 2, "Allen")]:
        d = summary[summary["cohort"] == cohort].set_index("feature").loc[order]
        ax.barh(y + offset, d["mean_abs_shap_years"], height=width, color=colors[cohort], label=cohort)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean |SHAP|, years")
    ax.set_title("RF SHAP contribution", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    features_desc = summary[summary["cohort"] == "Allen"].sort_values("mean_abs_shap_years", ascending=False)["feature"].tolist()
    for j, feature in enumerate(features_desc[::-1]):
        idx = shap_data["Allen"]["features"].index(feature)
        vals = shap_data["Allen"]["shap_values"][:, idx]
        feat = shap_data["Allen"]["x_values"][:, idx]
        rng = np.random.default_rng(20260620 + j)
        yj = np.full(len(vals), j) + rng.normal(0, 0.055, len(vals))
        sc = ax.scatter(vals, yj, c=feat, cmap="viridis", s=12, alpha=0.62, linewidths=0)
    ax.axvline(0, color="#666666", lw=1, ls="--")
    ax.set_yticks(range(len(features_desc)))
    ax.set_yticklabels([FEATURE_LABELS[f] for f in features_desc[::-1]])
    ax.set_xlabel("SHAP value, years")
    ax.set_title("Allen RF SHAP distributions", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.04)
    cbar.set_label("Feature value")

    for label, ax_i in zip(["A", "B"], axes):
        ax_i.text(-0.12, 1.06, label, transform=ax_i.transAxes, fontsize=10, fontweight="bold", va="top")
    fig.tight_layout()
    fig.savefig(figures_dir / "part4e_allen_rf_shap_external_validation.png", dpi=450)
    fig.savefig(figures_dir / "part4e_allen_rf_shap_external_validation.pdf")
    plt.close(fig)


def markdown_table(df: pd.DataFrame) -> str:
    text = df.astype(str)
    return "\n".join(
        ["| " + " | ".join(text.columns) + " |", "| " + " | ".join(["---"] * len(text.columns)) + " |"]
        + ["| " + " | ".join(row) + " |" for row in text.to_numpy()]
    )


def write_report(summary: pd.DataFrame, reports_dir: Path):
    top = summary.sort_values(["cohort", "rank"]).groupby("cohort").head(6)
    show = top[["cohort", "rank", "label", "feature_group", "mean_abs_shap_years", "feature_value_shap_correlation"]].copy()
    for col in ["mean_abs_shap_years", "feature_value_shap_correlation"]:
        show[col] = show[col].map(lambda x: f"{x:.3g}")
    text = [
        "# Part 4D: Random Forest SHAP Explanation",
        "",
        "Random Forest is treated as the primary immune-age prediction model because it performed best in both OneK1K cross-validation and Allen external transfer. SHAP values are reported in predicted-age years.",
        "",
        "The OneK1K-only SHAP figure reports all final global-burden features. The external-validation SHAP figure compares OneK1K and Allen mean absolute SHAP values and shows Allen SHAP distributions.",
        "",
        "## Top SHAP Features",
        "",
        markdown_table(show),
        "",
        "Positive SHAP values increase predicted immune age; negative SHAP values decrease predicted immune age.",
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "PART4D_RANDOM_FOREST_SHAP_EXPLANATION.md").write_text("\n".join(text))


def main():
    project_dir = Path("aging")
    tables_dir = project_dir / "tables"
    figures_dir = project_dir / "figures"
    reports_dir = project_dir / "reports"
    models_dir = project_dir / "models"

    metadata = json.loads((models_dir / "final_immune_age_model_metadata.json").read_text())
    features = metadata["features"]
    rf = joblib.load(models_dir / "final_immune_age_random_forest_model.joblib")

    onek = pd.read_csv(tables_dir / "donor_global_final_immune_aging_burden.tsv", sep="\t")
    allen = pd.read_csv(tables_dir / "part4c_allen_global_burden_model_predictions.tsv", sep="\t")
    datasets = {"OneK1K": onek, "Allen": allen}

    all_summary = []
    shap_data = {}
    for cohort, df in datasets.items():
        x = df[features].copy()
        shap_values, x_imp, expected = explain_dataset(rf, x)
        all_summary.append(summarize_shap(shap_values, x, cohort))
        shap_data[cohort] = {
            "shap_values": shap_values,
            "x_values": x_imp,
            "features": features,
            "expected_value": expected,
        }
        shap_long = pd.DataFrame(shap_values, columns=features)
        id_cols = ["donor_id", "age", "sex"] if cohort == "OneK1K" else ["sample_id", "subject_id", "age", "sex", "cmv"]
        pd.concat([df[id_cols].reset_index(drop=True), shap_long.add_prefix("shap_")], axis=1).to_csv(
            tables_dir / f"part4d_{cohort.lower()}_random_forest_shap_values.tsv",
            sep="\t",
            index=False,
        )

    summary = pd.concat(all_summary, ignore_index=True)
    summary.to_csv(tables_dir / "part4d_random_forest_shap_feature_importance.tsv", sep="\t", index=False)
    make_figures(summary, shap_data, figures_dir)
    write_report(summary, reports_dir)
    print("Part 4D Random Forest SHAP explanation complete.")
    print(summary.sort_values(["cohort", "rank"]).to_string(index=False))


if __name__ == "__main__":
    main()
