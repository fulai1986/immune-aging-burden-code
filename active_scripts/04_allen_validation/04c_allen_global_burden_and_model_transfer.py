#!/usr/bin/env python3
"""Part 4C: Allen global burden and OneK1K immune-age model transfer."""
from __future__ import annotations


import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


COMPOSITION_FEATURES = [
    "composition_core_naive_CD4_loss",
    "composition_core_naive_CD8_loss",
    "composition_core_NK_expansion",
    "composition_core_B_loss",
    "composition_core_Mono_expansion",
]

STATE_FEATURES = [
    "cytotoxic_CD8_burden",
    "naive_CD8_loss_state",
    "cell_cycle_CD8",
    "cytotoxic_NK_burden",
    "senescence_SASP_CD8",
    "B_aging_burden",
]

FINAL_FEATURES = COMPOSITION_FEATURES + STATE_FEATURES

FEATURE_LABELS = {
    "composition_final_burden": "Composition burden",
    "state_pathway_final_burden": "State/pathway burden",
    "global_final_immune_aging_burden": "Global burden",
}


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
    if cmv:
        cols.append("cmv")
    use = df[cols].dropna().copy()
    y = use[y_col].to_numpy(float)
    age = use["age"].to_numpy(float)
    male = (use["sex"].astype(str).str.lower().to_numpy() == "male").astype(float)
    log_cells = np.log10(use["total_cells"].to_numpy(float).clip(min=1))
    parts = [np.ones(len(use)), age, male, log_cells]
    if cmv:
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


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    accel = residualize_age(y_pred, y_true)
    return {
        "pearson_r": stats.pearsonr(y_true, y_pred).statistic,
        "spearman_r": stats.spearmanr(y_true, y_pred).statistic,
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
        "mean_predicted_age": float(np.mean(y_pred)),
        "mean_chronological_age": float(np.mean(y_true)),
        "mean_age_acceleration": float(np.mean(accel)),
    }


def residualize_age_sex(y: np.ndarray, age: np.ndarray, sex: pd.Series) -> np.ndarray:
    male = (sex.astype(str).str.lower().to_numpy() == "male").astype(float)
    x = np.column_stack([np.ones(len(y)), age, male])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return y - x @ beta


def residualize_age(y: np.ndarray, age: np.ndarray) -> np.ndarray:
    x = np.column_stack([np.ones(len(y)), age])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return y - x @ beta


def make_figures(df: pd.DataFrame, perf: pd.DataFrame, assoc: pd.DataFrame, figures_dir: Path):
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
    colors = {"elasticnet": "#0072B2", "ridge": "#009E73", "random_forest": "#D55E00"}
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})

    ax = axes[0]
    pred_col = "predicted_immune_age_random_forest"
    ax.scatter(df["age"], df[pred_col], s=18, alpha=0.65, color=colors["random_forest"], linewidths=0)
    lims = [
        min(df["age"].min(), df[pred_col].min()) - 2,
        max(df["age"].max(), df[pred_col].max()) + 2,
    ]
    ax.plot(lims, lims, color="#222222", lw=1, ls="--")
    fit = np.polyfit(df["age"], df[pred_col], 1)
    xs = np.linspace(df["age"].min(), df["age"].max(), 100)
    ax.plot(xs, fit[1] + fit[0] * xs, color=colors["random_forest"], lw=1.3)
    row = perf[perf["model"] == "random_forest"].iloc[0]
    ax.text(0.04, 0.96, f"r={row.pearson_r:.2f}\nMAE={row.mae:.1f} y", transform=ax.transAxes, va="top")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Chronological age")
    ax.set_ylabel("Predicted immune age")
    ax.set_title("Random Forest transfer", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    bins = [40, 50, 60, 70, 80, 90]
    labels = ["40-49", "50-59", "60-69", "70-79", "80-89"]
    binned = df.copy()
    binned["age_bin"] = pd.cut(binned["age"], bins=bins, labels=labels, include_lowest=True, right=False)
    for col, label, color in [
        ("composition_final_burden", "Composition", "#3E6C8D"),
        ("state_pathway_final_burden", "State/pathway", "#D55E00"),
        ("global_final_immune_aging_burden", "Global", "#111111"),
    ]:
        d = (
            binned.groupby("age_bin", observed=False)
            .agg(age_mid=("age", "mean"), mean_y=(col, "mean"), se_y=(col, lambda x: x.std(ddof=1) / np.sqrt(x.notna().sum())))
            .dropna(subset=["age_mid"])
            .reset_index()
        )
        ax.errorbar(d["age_mid"], d["mean_y"], yerr=d["se_y"], marker="o", ms=3.8, lw=1.4, capsize=2, color=color, label=label)
    ax.set_xlabel("Age")
    ax.set_ylabel("Burden z-score")
    ax.set_title("Allen burden trends", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    order = ["global_final_immune_aging_burden", "state_pathway_final_burden", "composition_final_burden"]
    forest = assoc.set_index("feature").loc[order].reset_index()
    forest["lower"] = forest["age_beta_per_decade"] - 1.96 * forest["age_se_per_decade"]
    forest["upper"] = forest["age_beta_per_decade"] + 1.96 * forest["age_se_per_decade"]
    ybase = np.arange(len(forest))
    for y, row in zip(ybase, forest.itertuples(index=False)):
        ax.plot([row.lower, row.upper], [y, y], color="#4A4A4A", lw=2)
        ax.scatter(row.age_beta_per_decade, y, color="#111111", s=24, zorder=3)
        ptxt = f"p={row.age_p:.1e}" if row.age_p < 0.001 else f"p={row.age_p:.3f}"
        ax.text(row.upper + 0.012, y, ptxt, va="center", fontsize=7)
    ax.axvline(0, color="#666666", ls="--", lw=1)
    ax.set_yticks(ybase)
    ax.set_yticklabels([FEATURE_LABELS[f] for f in order])
    ax.set_xlabel("Age coefficient per 10 years")
    ax.set_title("Global burden age effects", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(forest["lower"].min() - 0.04, forest["upper"].max() + 0.12)

    for label, ax_i in zip(["A", "B", "C"], axes):
        ax_i.text(-0.13, 1.06, label, transform=ax_i.transAxes, fontsize=10, fontweight="bold", va="top")
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "part4c_allen_global_burden_model_transfer.png", dpi=450)
    fig.savefig(figures_dir / "part4c_allen_global_burden_model_transfer.pdf")
    plt.close(fig)


def markdown_table(df: pd.DataFrame) -> str:
    text = df.astype(str)
    return "\n".join(
        ["| " + " | ".join(text.columns) + " |", "| " + " | ".join(["---"] * len(text.columns)) + " |"]
        + ["| " + " | ".join(row) + " |" for row in text.to_numpy()]
    )


def write_report(perf: pd.DataFrame, assoc: pd.DataFrame, reports_dir: Path):
    perf_show = perf[["model", "pearson_r", "spearman_r", "mae", "rmse", "r2", "mean_age_acceleration"]].copy()
    for col in perf_show.columns:
        if col != "model":
            perf_show[col] = perf_show[col].map(lambda x: f"{x:.3g}")
    assoc_show = assoc[["feature", "n", "age_beta_per_decade", "age_p", "age_fdr", "cmv_adjusted_age_beta_per_decade", "cmv_adjusted_age_p"]].copy()
    assoc_show["feature"] = assoc_show["feature"].map(FEATURE_LABELS)
    for col in assoc_show.columns:
        if col != "feature":
            assoc_show[col] = assoc_show[col].map(lambda x: f"{x:.3g}")
    text = [
        "# Part 4C: Allen Global Burden and Model Transfer",
        "",
        "Allen global burden was computed from the 5 composition burden features and 6 final state/pathway AUCell burden features. The saved OneK1K immune-age models were then applied without refitting. Random Forest is treated as the primary transfer model because it performed best in OneK1K cross-validation and Allen external validation.",
        "",
        "## External Prediction Performance",
        "",
        markdown_table(perf_show),
        "",
        "## Allen Global Burden Age Association",
        "",
        markdown_table(assoc_show),
        "",
        "## Note",
        "",
        "Composition features use the OneK1K age-matched reference scaling from Part 4A. State/pathway AUCell features are direction-oriented and z-scored within Allen pseudobulk profiles, so immune-age transfer should be interpreted as an external harmonized prediction rather than a perfectly calibrated single-cell AUCell transfer.",
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "PART4C_ALLEN_GLOBAL_BURDEN_MODEL_TRANSFER.md").write_text("\n".join(text))


def main():
    project_dir = Path("aging")
    tables_dir = project_dir / "tables"
    figures_dir = project_dir / "figures"
    reports_dir = project_dir / "reports"
    models_dir = project_dir / "models"

    metadata = json.loads((models_dir / "final_immune_age_model_metadata.json").read_text())
    if metadata["features"] != FINAL_FEATURES:
        raise ValueError("Feature order mismatch with saved model metadata")

    comp = pd.read_csv(tables_dir / "part4a_allen_onek1k_composition_burden_features.tsv", sep="\t")
    comp = comp[comp["cohort"] == "Allen_40_89"].copy()
    state = pd.read_csv(tables_dir / "part4b_allen_state_pathway_burden_wide.tsv", sep="\t")

    allen = comp[
        ["sample_id", "age", "sex", "total_cells", "composition_final_burden"] + COMPOSITION_FEATURES
    ].merge(
        state[["sample_id", "subject_id", "cmv", "state_pathway_final_burden"] + STATE_FEATURES],
        on="sample_id",
        how="inner",
    )
    allen["global_final_immune_aging_burden"] = allen[FINAL_FEATURES].mean(axis=1)
    allen["global_burden_residual_age_sex"] = residualize_age_sex(
        allen["global_final_immune_aging_burden"].to_numpy(float),
        allen["age"].to_numpy(float),
        allen["sex"],
    )

    x = allen[FINAL_FEATURES]
    predictions = allen[["sample_id", "subject_id", "age", "sex", "cmv", "total_cells", "composition_final_burden", "state_pathway_final_burden", "global_final_immune_aging_burden", "global_burden_residual_age_sex"] + FINAL_FEATURES].copy()
    perf_rows = []
    for model_name in ["random_forest"]:
        model = joblib.load(models_dir / f"final_immune_age_{model_name}_model.joblib")
        y_pred = model.predict(x)
        predictions[f"predicted_immune_age_{model_name}"] = y_pred
        predictions[f"immune_age_acceleration_{model_name}"] = residualize_age(
            y_pred, predictions["age"].to_numpy(float)
        )
        perf_rows.append({"model": model_name, **metrics(predictions["age"].to_numpy(float), y_pred)})
    perf = pd.DataFrame(perf_rows)

    assoc_rows = []
    for feature in ["composition_final_burden", "state_pathway_final_burden", "global_final_immune_aging_burden"]:
        fit = ols_age(allen, feature, cmv=False)
        fit_cmv = ols_age(allen, feature, cmv=True)
        assoc_rows.append(
            {
                "feature": feature,
                **fit,
                "cmv_adjusted_age_beta_per_decade": fit_cmv["age_beta_per_decade"],
                "cmv_adjusted_age_p": fit_cmv["age_p"],
            }
        )
    assoc = pd.DataFrame(assoc_rows)
    assoc["age_fdr"] = bh_fdr(assoc["age_p"])
    assoc["cmv_adjusted_age_fdr"] = bh_fdr(assoc["cmv_adjusted_age_p"])

    predictions.to_csv(tables_dir / "part4c_allen_global_burden_model_predictions.tsv", sep="\t", index=False)
    perf.to_csv(tables_dir / "part4c_allen_model_transfer_performance.tsv", sep="\t", index=False)
    assoc.to_csv(tables_dir / "part4c_allen_global_burden_age_association.tsv", sep="\t", index=False)
    make_figures(predictions, perf, assoc, figures_dir)
    write_report(perf, assoc, reports_dir)
    print("Part 4C Allen global burden and model transfer complete.")
    print(perf.to_string(index=False))
    print(assoc.to_string(index=False))


if __name__ == "__main__":
    main()
