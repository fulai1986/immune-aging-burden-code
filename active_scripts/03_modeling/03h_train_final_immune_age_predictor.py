#!/usr/bin/env python3
"""Part 3b: train immune-age predictors from the fresh final burden features."""
from __future__ import annotations


import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FINAL_FEATURES = [
    "composition_core_naive_CD4_loss",
    "composition_core_naive_CD8_loss",
    "composition_core_NK_expansion",
    "composition_core_B_loss",
    "composition_core_Mono_expansion",
    "cytotoxic_CD8_burden",
    "naive_CD8_loss_state",
    "cell_cycle_CD8",
    "cytotoxic_NK_burden",
    "senescence_SASP_CD8",
    "B_aging_burden",
]


def make_strata(df: pd.DataFrame) -> pd.Series:
    age_bins = pd.cut(
        df["age"],
        bins=[0, 30, 40, 50, 60, 70, 80, 120],
        labels=["<30", "30s", "40s", "50s", "60s", "70s", "80+"],
        include_lowest=True,
    ).astype(str)
    strata = age_bins + "_" + df["sex"].astype(str)
    counts = strata.value_counts()
    return strata.where(strata.map(counts) >= 10, age_bins)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    pearson = stats.pearsonr(y_true, y_pred).statistic
    spearman = stats.spearmanr(y_true, y_pred).statistic
    return {
        "pearson_r": pearson,
        "spearman_r": spearman,
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }


def residualize(y: np.ndarray, age: np.ndarray) -> np.ndarray:
    x = np.column_stack([np.ones(len(age)), age])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return y - x @ beta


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


def final_burden_residual_group(x: pd.Series) -> pd.Series:
    low, high = x.quantile([0.20, 0.80])
    return pd.Series(
        np.where(x >= high, "high_residual_burden", np.where(x <= low, "low_residual_burden", "middle")),
        index=x.index,
    )


def plot_outputs(summary: pd.DataFrame, coef: pd.DataFrame, perf_summary: pd.DataFrame, figures_dir: Path):
    plt.rcParams.update({"font.family": "Helvetica", "font.size": 8})

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    ax = axes[0]
    ax.scatter(summary["age"], summary["predicted_immune_age_random_forest"], s=12, alpha=0.45, color="#D55E00", linewidths=0)
    lims = [
        min(summary["age"].min(), summary["predicted_immune_age_random_forest"].min()) - 2,
        max(summary["age"].max(), summary["predicted_immune_age_random_forest"].max()) + 2,
    ]
    ax.plot(lims, lims, color="#111111", lw=1, ls="--")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Chronological age")
    ax.set_ylabel("Predicted immune age")
    ax.set_title("Random Forest immune-age prediction", loc="left", fontweight="bold")
    text = perf_summary.query("model == 'random_forest'").iloc[0]
    ax.text(
        0.04,
        0.96,
        f"r={text['pearson_r']:.2f}\nMAE={text['mae']:.1f} y",
        transform=ax.transAxes,
        va="top",
        ha="left",
    )

    ax = axes[1]
    order = ["low_residual_burden", "middle", "high_residual_burden"]
    colors = {"low_residual_burden": "#4B78A8", "middle": "#B8B8B8", "high_residual_burden": "#B4505A"}
    for i, group in enumerate(order):
        vals = summary.loc[summary["final_burden_residual_group"] == group, "immune_age_acceleration_random_forest"].dropna()
        jitter = np.random.default_rng(7).normal(0, 0.06, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=9, alpha=0.35, color=colors[group], linewidths=0)
        ax.boxplot(
            vals,
            positions=[i],
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": "none", "edgecolor": "#333333", "linewidth": 1},
            medianprops={"color": "#111111", "linewidth": 1.2},
            whiskerprops={"color": "#333333", "linewidth": 1},
            capprops={"color": "#333333", "linewidth": 1},
        )
    ax.axhline(0, color="#666666", lw=1, ls="--")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Low", "Middle", "High"])
    ax.set_xlabel("Age/sex-adjusted burden group")
    ax.set_ylabel("Immune age acceleration")
    ax.set_title("RF acceleration by residual burden", loc="left", fontweight="bold")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "part3h_final_immune_age_prediction.png", dpi=450)
    fig.savefig(figures_dir / "part3h_final_immune_age_prediction.pdf")
    plt.close(fig)

    coef_plot = coef.sort_values("elasticnet_coefficient")
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    colors = np.where(coef_plot["feature_type"] == "composition", "#627D3A", "#B4505A")
    y = np.arange(len(coef_plot))
    ax.barh(y, coef_plot["elasticnet_coefficient"], color=colors)
    ax.axvline(0, color="#666666", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(coef_plot["feature"].str.replace("_", " ", regex=False))
    ax.set_xlabel("Final Elastic Net coefficient")
    ax.set_title("final burden feature weights", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "part3h_final_immune_age_feature_weights.png", dpi=450)
    fig.savefig(figures_dir / "part3h_final_immune_age_feature_weights.pdf")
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
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()

    tables_dir = args.project_dir / "tables"
    figures_dir = args.project_dir / "figures"
    reports_dir = args.project_dir / "reports"
    for d in [tables_dir, figures_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    donor = pd.read_csv(tables_dir / "donor_global_final_immune_aging_burden.tsv", sep="\t")
    donor["final_burden_residual_group"] = final_burden_residual_group(donor["final_burden_residual_age_sex"])
    model_df = donor[["donor_id", "age", "sex", "total_cells", "final_burden_residual_group"] + FINAL_FEATURES].copy()
    x = model_df[FINAL_FEATURES]
    y = model_df["age"].to_numpy(float)
    strata = make_strata(model_df)

    base_models = {
        "elasticnet": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    ElasticNetCV(
                        l1_ratio=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0],
                        alphas=np.logspace(-3, 2, 80),
                        cv=5,
                        max_iter=20000,
                        random_state=1,
                    ),
                ),
            ]
        ),
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-3, 4, 100), cv=5)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=600,
                        min_samples_leaf=8,
                        max_features="sqrt",
                        random_state=1,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    prediction_rows = []
    fold_metric_rows = []
    for repeat in range(args.repeats):
        cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=1000 + repeat)
        for fold, (train_idx, test_idx) in enumerate(cv.split(x, strata), start=1):
            x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            test_ids = model_df.iloc[test_idx]["donor_id"].to_numpy()
            for model_name, base_model in base_models.items():
                model = clone(base_model)
                if model_name == "random_forest":
                    model.set_params(model__random_state=5000 + repeat * 100 + fold)
                model.fit(x_train, y_train)
                pred = model.predict(x_test)
                for donor_id, yt, yp in zip(test_ids, y_test, pred):
                    prediction_rows.append(
                        {
                            "donor_id": donor_id,
                            "model": model_name,
                            "repeat": repeat + 1,
                            "fold": fold,
                            "age": yt,
                            "predicted_immune_age": yp,
                        }
                    )
                row = {"model": model_name, "repeat": repeat + 1, "fold": fold}
                row.update(metrics(y_test, pred))
                fold_metric_rows.append(row)

    pred_long = pd.DataFrame(prediction_rows)
    pred_long.to_csv(tables_dir / "final_immune_age_cv_predictions_long.tsv", sep="\t", index=False)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    fold_metrics.to_csv(tables_dir / "final_immune_age_cv_fold_metrics.tsv", sep="\t", index=False)

    pred_wide = (
        pred_long.groupby(["donor_id", "model"])
        .agg(
            predicted_immune_age=("predicted_immune_age", "mean"),
            predicted_immune_age_sd=("predicted_immune_age", "std"),
        )
        .reset_index()
        .pivot(index="donor_id", columns="model")
    )
    pred_wide.columns = [f"{val}_{model}" for val, model in pred_wide.columns]
    pred_wide = pred_wide.reset_index()

    summary = donor.merge(pred_wide, on="donor_id", how="left")
    for model_name in base_models:
        col = f"predicted_immune_age_{model_name}"
        summary[f"immune_age_acceleration_{model_name}"] = residualize(summary[col].to_numpy(float), summary["age"].to_numpy(float))

    perf_rows = []
    for model_name in base_models:
        m = metrics(summary["age"].to_numpy(float), summary[f"predicted_immune_age_{model_name}"].to_numpy(float))
        m.update({"model": model_name, "evaluation": "mean_repeated_out_of_fold_predictions"})
        perf_rows.append(m)
    perf_summary = pd.DataFrame(perf_rows)[["model", "evaluation", "pearson_r", "spearman_r", "mae", "rmse", "r2"]]
    perf_summary.to_csv(tables_dir / "final_immune_age_model_performance.tsv", sep="\t", index=False)

    final_model = clone(base_models["elasticnet"])
    final_model.fit(x, y)
    coefs = final_model.named_steps["model"].coef_
    coef = pd.DataFrame({"feature": FINAL_FEATURES, "elasticnet_coefficient": coefs})
    coef["abs_coefficient"] = coef["elasticnet_coefficient"].abs()
    coef["feature_type"] = np.where(coef["feature"].str.startswith("composition_core"), "composition", "state_pathway")
    coef = coef.sort_values("abs_coefficient", ascending=False)
    coef.to_csv(tables_dir / "final_immune_age_elasticnet_feature_weights.tsv", sep="\t", index=False)

    assoc_rows = []
    for feature in ["global_final_immune_aging_burden", "composition_final_burden", "state_pathway_final_burden"] + FINAL_FEATURES:
        use = summary[[feature, "immune_age_acceleration_random_forest"]].dropna()
        r = stats.pearsonr(use[feature], use["immune_age_acceleration_random_forest"])
        assoc_rows.append(
            {
                "feature": feature,
                "n_donors": len(use),
                "pearson_r_with_random_forest_acceleration": r.statistic,
                "p_value": r.pvalue,
            }
        )
    accel_assoc = pd.DataFrame(assoc_rows)
    accel_assoc["fdr"] = bh_fdr(accel_assoc["p_value"])
    accel_assoc.to_csv(tables_dir / "final_burden_vs_immune_age_acceleration.tsv", sep="\t", index=False)

    keep = [
        "donor_id",
        "age",
        "sex",
        "total_cells",
        "global_final_immune_aging_burden",
        "composition_final_burden",
        "state_pathway_final_burden",
        "final_burden_residual_age_sex",
        "final_burden_residual_group",
        "predicted_immune_age_elasticnet",
        "immune_age_acceleration_elasticnet",
        "predicted_immune_age_ridge",
        "immune_age_acceleration_ridge",
        "predicted_immune_age_random_forest",
        "immune_age_acceleration_random_forest",
    ] + FINAL_FEATURES
    summary[keep].to_csv(tables_dir / "donor_final_immune_aging_summary.tsv", sep="\t", index=False)

    plot_outputs(summary, coef, perf_summary, figures_dir)

    perf_print = perf_summary.copy()
    for col in ["pearson_r", "spearman_r", "mae", "rmse", "r2"]:
        perf_print[col] = perf_print[col].map(lambda x: f"{x:.3f}")
    coef_print = coef.head(10).copy()
    coef_print["elasticnet_coefficient"] = coef_print["elasticnet_coefficient"].map(lambda x: f"{x:.3f}")
    coef_print["abs_coefficient"] = coef_print["abs_coefficient"].map(lambda x: f"{x:.3f}")

    report = f"""# Part 3b Final Immune-Age Predictor

This fresh run trains donor-level immune-age predictors using the 11 selected final burden features: five composition burden features and six state/pathway burden features.

Repeated stratified 10-fold cross-validation was used ({args.repeats} repeats x {args.folds} folds). Reported donor-level predictions are the mean of repeated out-of-fold predictions.

Random Forest is treated as the primary prediction model because it has the best cross-validated performance. Elastic Net and Ridge are retained as auxiliary comparator models.

## Model Performance

{markdown_table(perf_print)}

## Elastic Net Feature Weights as Linear Comparator

{markdown_table(coef_print[["feature", "feature_type", "elasticnet_coefficient", "abs_coefficient"]])}

## Residual Burden Groups

High/low burden groups for biological comparison are based on the age/sex-adjusted global burden residual:

{markdown_table(summary["final_burden_residual_group"].value_counts().rename_axis("group").reset_index(name="n_donors"))}

## Outputs

- `tables/donor_final_immune_aging_summary.tsv`
- `tables/final_immune_age_model_performance.tsv`
- `tables/final_immune_age_cv_predictions_long.tsv`
- `tables/final_immune_age_cv_fold_metrics.tsv`
- `tables/final_immune_age_elasticnet_feature_weights.tsv`
- `tables/final_burden_vs_immune_age_acceleration.tsv`
- `figures/part3h_final_immune_age_prediction.png/.pdf`
- `figures/part3h_final_immune_age_feature_weights.png/.pdf`
"""
    (reports_dir / "PART3H_FINAL_IMMUNE_AGE_PREDICTOR.md").write_text(report)

    print("Wrote Part 3b immune-age predictor outputs.")
    print(perf_summary.to_string(index=False))


if __name__ == "__main__":
    main()
