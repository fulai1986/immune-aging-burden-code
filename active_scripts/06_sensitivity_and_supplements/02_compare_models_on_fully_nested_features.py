#!/usr/bin/env python3
"""Compare models using the fully nested selected feature sets.

The outer test folds and selected feature sets come from the fully nested CV
analysis. For each outer fold, all candidate models are trained only on the
outer training donors using that fold's selected features, then evaluated on
the held-out donors.
"""
from __future__ import annotations

import os

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore", category=RuntimeWarning)


def model_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "pearson_r": float(stats.pearsonr(y_true, y_pred).statistic),
        "spearman_r": float(stats.spearmanr(y_true, y_pred).statistic),
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def markdown_table(df: pd.DataFrame, floatfmt: str | None = None) -> str:
    show = df.copy()
    if floatfmt is not None:
        for col in show.columns:
            if pd.api.types.is_numeric_dtype(show[col]):
                show[col] = show[col].map(lambda x: "" if pd.isna(x) else format(float(x), floatfmt))
    show = show.astype(str)
    header = "| " + " | ".join(show.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(show.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in show.to_numpy()]
    return "\n".join([header, sep] + rows)


def make_models(seed: int, rf_params: dict, inner_folds: int) -> dict[str, Pipeline]:
    inner = KFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    max_features = rf_params["best_max_features"]
    if isinstance(max_features, str) and max_features not in {"sqrt", "log2"}:
        try:
            max_features = float(max_features)
        except ValueError:
            pass
    return {
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=int(rf_params["best_n_estimators"]),
                        min_samples_leaf=int(rf_params["best_min_samples_leaf"]),
                        max_features=max_features,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-3, 4, 120), cv=inner)),
            ]
        ),
        "Elastic Net": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0],
                        alphas=np.logspace(-3, 3, 100),
                        cv=inner,
                        max_iter=30000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd())))
    parser.add_argument("--analysis-dir", type=Path, default=Path(os.environ.get("FULLY_NESTED_CV_DIR", Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd())) / "fully_nested_cv")))
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260615)
    args = parser.parse_args()

    tables = args.analysis_dir / "tables"
    figures = args.analysis_dir / "figures"
    reports = args.analysis_dir / "reports"
    for directory in [tables, figures, reports]:
        directory.mkdir(parents=True, exist_ok=True)

    source = args.project_dir / "tables"
    meta = pd.read_csv(source / "donor_metadata.tsv", sep="\t")
    state = pd.read_csv(source / "donor_lineage_aging_burden_wide.full_gene_default_AUCell.tsv", sep="\t")
    final = pd.read_csv(source / "donor_global_final_immune_aging_burden.tsv", sep="\t")
    gene_sets = pd.read_csv(source / "all_state_pathway_candidate_gene_sets.tsv", sep="\t")
    state_features = [f for f in gene_sets["feature"].tolist() if f in state.columns]
    composition_features = [
        "composition_core_naive_CD4_loss",
        "composition_core_naive_CD8_loss",
        "composition_core_NK_expansion",
        "composition_core_B_loss",
        "composition_core_Mono_expansion",
    ]
    all_features = sorted(set(state_features + composition_features))
    df = (
        meta[["donor_id", "age", "sex", "total_cells"]]
        .merge(state[["donor_id"] + state_features], on="donor_id", how="inner")
        .merge(final[["donor_id"] + composition_features], on="donor_id", how="inner")
        .dropna(subset=["age"])
        .reset_index(drop=True)
    )
    keep_cols = ["donor_id", "age"] + all_features
    df = df[keep_cols]

    outer_pred = pd.read_csv(tables / "fully_nested_predictions.tsv", sep="\t")
    fold_metrics = pd.read_csv(tables / "fully_nested_fold_metrics.tsv", sep="\t")
    fold_metrics = fold_metrics[fold_metrics["model"].eq("fully_nested_selected")].copy()

    prediction_rows = []
    fold_rows = []
    tuning_rows = []

    for _, fold_row in fold_metrics.iterrows():
        fold = int(fold_row["outer_fold"])
        features = [f for f in str(fold_row["features"]).split(",") if f]
        test_ids = outer_pred.loc[
            outer_pred["model"].eq("fully_nested_selected") & outer_pred["outer_fold"].eq(fold),
            "donor_id",
        ].astype(str)
        test_mask = df["donor_id"].astype(str).isin(set(test_ids))
        train = df.loc[~test_mask].reset_index(drop=True)
        test = df.loc[test_mask].reset_index(drop=True)

        rf_params = {
            "best_n_estimators": fold_row["best_n_estimators"],
            "best_min_samples_leaf": fold_row["best_min_samples_leaf"],
            "best_max_features": fold_row["best_max_features"],
        }
        models = make_models(args.seed + fold * 1000, rf_params, args.inner_folds)
        for model_name, model in models.items():
            model.fit(train[features], train["age"].to_numpy(float))
            pred = model.predict(test[features])
            metrics = model_metrics(test["age"].to_numpy(float), pred)
            fold_rows.append(
                {
                    "outer_fold": fold,
                    "model": model_name,
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_features": len(features),
                    "features": ",".join(features),
                    **metrics,
                }
            )
            if model_name == "Ridge":
                tuning_rows.append({"outer_fold": fold, "model": model_name, "alpha": float(model.named_steps["model"].alpha_)})
            elif model_name == "Elastic Net":
                en = model.named_steps["model"]
                tuning_rows.append(
                    {
                        "outer_fold": fold,
                        "model": model_name,
                        "alpha": float(en.alpha_),
                        "l1_ratio": float(en.l1_ratio_),
                    }
                )
            elif model_name == "Random Forest":
                tuning_rows.append({"outer_fold": fold, "model": model_name, **rf_params})
            for donor_id, age, yhat in zip(test["donor_id"], test["age"], pred):
                prediction_rows.append(
                    {
                        "donor_id": donor_id,
                        "outer_fold": fold,
                        "model": model_name,
                        "age": float(age),
                        "predicted_immune_age": float(yhat),
                        "n_features": len(features),
                        "features": ",".join(features),
                    }
                )

    pred_df = pd.DataFrame(prediction_rows)
    fold_df = pd.DataFrame(fold_rows)
    tuning_df = pd.DataFrame(tuning_rows)
    perf_rows = []
    for model_name, group in pred_df.groupby("model"):
        perf_rows.append(
            {
                "model": model_name,
                "n_donors": len(group),
                **model_metrics(group["age"].to_numpy(float), group["predicted_immune_age"].to_numpy(float)),
            }
        )
    perf_df = pd.DataFrame(perf_rows).sort_values(["mae", "rmse"], ascending=[True, True])

    pred_df.to_csv(tables / "fully_nested_model_comparison_predictions.tsv", sep="\t", index=False)
    fold_df.to_csv(tables / "fully_nested_model_comparison_fold_metrics.tsv", sep="\t", index=False)
    tuning_df.to_csv(tables / "fully_nested_model_comparison_tuning.tsv", sep="\t", index=False)
    perf_df.to_csv(tables / "fully_nested_model_comparison_performance.tsv", sep="\t", index=False)

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    plot = perf_df.sort_values("mae", ascending=True)
    colors = ["#E69F00" if m == "Random Forest" else "#6AA6D8" for m in plot["model"]]
    y = np.arange(len(plot))
    ax.barh(y, plot["mae"], color=colors, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(plot["model"])
    ax.invert_yaxis()
    ax.set_xlabel("Held-out MAE (years)")
    ax.set_title("Fully nested model comparison", loc="left", fontweight="bold")
    for i, (_, row) in enumerate(plot.iterrows()):
        ax.text(row["mae"] + 0.08, i, f"r={row['pearson_r']:.2f}", va="center", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    best_name = perf_df.iloc[0]["model"]
    best = pred_df[pred_df["model"].eq(best_name)]
    ax.scatter(best["age"], best["predicted_immune_age"], s=14, alpha=0.45, color="#E69F00" if best_name == "Random Forest" else "#0072B2", linewidths=0)
    slope, intercept, *_ = stats.linregress(best["age"], best["predicted_immune_age"])
    xx = np.linspace(best["age"].min(), best["age"].max(), 100)
    ax.plot(xx, intercept + slope * xx, color="#111111", lw=1.2)
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Predicted immune age")
    ax.set_title(f"Best model: {best_name}", loc="left", fontweight="bold")
    row = perf_df.iloc[0]
    ax.text(0.04, 0.96, f"Pearson r = {row['pearson_r']:.2f}\nR2 = {row['r2']:.2f}\nMAE = {row['mae']:.1f} y", transform=ax.transAxes, va="top")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "fully_nested_model_comparison.png", dpi=450, bbox_inches="tight")
    fig.savefig(figures / "fully_nested_model_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    report = [
        "# Fully nested model comparison",
        "",
        "All models used the same feature set selected within each outer training fold by the fully nested feature-selection pipeline. Outer test donors were used only for final held-out prediction.",
        "",
        markdown_table(perf_df, ".3g"),
    ]
    (reports / "FULLY_NESTED_MODEL_COMPARISON.md").write_text("\n".join(report) + "\n")

    print(perf_df.to_string(index=False))
    print(figures / "fully_nested_model_comparison.png")


if __name__ == "__main__":
    main()
