#!/usr/bin/env python3
"""Fully nested cross-validation for the interpretable immune-age framework.

All age-informed steps are repeated inside each outer training fold:
composition screening, state/pathway screening, stability selection, feature
scaling through the model pipeline, RF hyperparameter tuning, and final model
training. Outer test donors are used only for final held-out prediction.
"""
from __future__ import annotations

import os

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


COMPOSITION_FEATURES = [
    "composition_core_naive_CD4_loss",
    "composition_core_naive_CD8_loss",
    "composition_core_NK_expansion",
    "composition_core_B_loss",
    "composition_core_Mono_expansion",
]

FINAL_STATE_FEATURES = [
    "cytotoxic_CD8_burden",
    "naive_CD8_loss_state",
    "cell_cycle_CD8",
    "cytotoxic_NK_burden",
    "senescence_SASP_CD8",
    "B_aging_burden",
]

FIXED_FEATURES = COMPOSITION_FEATURES + FINAL_STATE_FEATURES


def bh_fdr(pvalues: np.ndarray | list[float]) -> np.ndarray:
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


def make_strata(df: pd.DataFrame) -> pd.Series:
    age_bins = pd.cut(
        df["age"],
        bins=[0, 30, 40, 50, 60, 70, 80, 120],
        labels=["<30", "30s", "40s", "50s", "60s", "70s", "80+"],
        include_lowest=True,
    ).astype(str)
    strata = age_bins + "_" + df["sex"].astype(str)
    counts = strata.value_counts()
    return strata.where(strata.map(counts) >= 8, age_bins)


def age_effect_one_feature(df: pd.DataFrame, feature: str) -> dict[str, float]:
    use = df[[feature, "age", "sex", "total_cells"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < 30:
        return {"n_donors": len(use), "age_beta_per_decade": np.nan, "age_se_per_decade": np.nan, "age_p": np.nan}
    y = use[feature].to_numpy(float)
    age_decade = use["age"].to_numpy(float) / 10.0
    male = (use["sex"].astype(str).str.lower().to_numpy() == "male").astype(float)
    log_cells = np.log10(use["total_cells"].to_numpy(float))
    # Center continuous covariates to improve numerical stability in repeated
    # subsampling/bootstrap folds; this does not change the age slope.
    x = np.column_stack(
        [
            np.ones(len(use)),
            age_decade - np.nanmean(age_decade),
            male,
            log_cells - np.nanmean(log_cells),
        ]
    )
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            beta, *_ = np.linalg.lstsq(x, y, rcond=None)
            resid = y - x @ beta
        dof = max(x.shape[0] - x.shape[1], 1)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sigma2 = float((resid @ resid) / dof)
            se = np.sqrt(np.diag(np.linalg.pinv(x.T @ x)) * sigma2)
            t = beta / se
            p = 2 * stats.t.sf(np.abs(t), dof)
        return {
            "n_donors": len(use),
            "age_beta_per_decade": float(beta[1]),
            "age_se_per_decade": float(se[1]),
            "age_p": float(p[1]),
        }
    except Exception:
        return {"n_donors": len(use), "age_beta_per_decade": np.nan, "age_se_per_decade": np.nan, "age_p": np.nan}


def age_effect_table(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        row = {"feature": feature}
        row.update(age_effect_one_feature(df, feature))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["age_fdr"] = bh_fdr(out["age_p"].to_numpy(float))
    out["positive_age_beta"] = out["age_beta_per_decade"] > 0
    out["fdr_positive"] = (out["age_fdr"] < 0.05) & out["positive_age_beta"]
    return out


def age_effect_bootstrap(
    train_df: pd.DataFrame,
    features: list[str],
    *,
    n_repeats: int,
    fraction: float,
    replace: bool,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(train_df)
    sample_n = int(np.floor(n * fraction))
    counts = {f: {"tested": 0, "positive_beta": 0, "fdr_positive": 0} for f in features}
    for _ in range(n_repeats):
        idx = rng.choice(n, size=sample_n, replace=replace)
        tab = age_effect_table(train_df.iloc[idx], features)
        for _, row in tab.iterrows():
            feature = row["feature"]
            if np.isfinite(row["age_p"]):
                counts[feature]["tested"] += 1
                counts[feature]["positive_beta"] += int(row["age_beta_per_decade"] > 0)
                counts[feature]["fdr_positive"] += int(row["fdr_positive"])
    rows = []
    for feature in features:
        denom = counts[feature]["tested"] if counts[feature]["tested"] else np.nan
        rows.append(
            {
                "feature": feature,
                "resample_tested_n": counts[feature]["tested"],
                "resample_positive_beta_frequency": counts[feature]["positive_beta"] / denom,
                "resample_fdr_positive_frequency": counts[feature]["fdr_positive"] / denom,
            }
        )
    return pd.DataFrame(rows)


def fit_elasticnet_coefficients(x_train: pd.DataFrame, y_train: np.ndarray, seed: int) -> np.ndarray:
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


def elasticnet_stability(
    train_df: pd.DataFrame,
    features: list[str],
    *,
    n_repeats: int,
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(train_df)
    sample_n = int(np.floor(n * fraction))
    counts = {f: {"tested": 0, "selected": 0, "positive_coef": 0, "negative_coef": 0} for f in features}
    for repeat in range(1, n_repeats + 1):
        idx = rng.choice(n, size=sample_n, replace=False)
        sub = train_df.iloc[idx]
        coef = fit_elasticnet_coefficients(sub[features], sub["age"].to_numpy(float), seed + repeat)
        for feature, value in zip(features, coef):
            counts[feature]["tested"] += 1
            counts[feature]["selected"] += int(abs(value) > 1e-8)
            counts[feature]["positive_coef"] += int(value > 1e-8)
            counts[feature]["negative_coef"] += int(value < -1e-8)
    rows = []
    for feature in features:
        denom = counts[feature]["tested"] if counts[feature]["tested"] else np.nan
        rows.append(
            {
                "feature": feature,
                "elasticnet_tested_n": counts[feature]["tested"],
                "elasticnet_selection_frequency": counts[feature]["selected"] / denom,
                "elasticnet_positive_coefficient_frequency": counts[feature]["positive_coef"] / denom,
                "elasticnet_negative_coefficient_frequency": counts[feature]["negative_coef"] / denom,
            }
        )
    return pd.DataFrame(rows)


def model_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "pearson_r": float(stats.pearsonr(y_true, y_pred).statistic),
        "spearman_r": float(stats.spearmanr(y_true, y_pred).statistic),
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def make_rf(seed: int, *, n_estimators: int, min_samples_leaf: int, max_features) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def tune_rf_inner_cv(train: pd.DataFrame, features: list[str], seed: int, inner_folds: int) -> tuple[dict, pd.DataFrame]:
    grid = {
        "n_estimators": [400],
        "min_samples_leaf": [5, 8, 12],
        "max_features": ["sqrt", 0.7, 1.0],
    }
    rows = []
    inner = KFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    y_all = train["age"].to_numpy(float)
    for n_estimators, min_samples_leaf, max_features in product(grid["n_estimators"], grid["min_samples_leaf"], grid["max_features"]):
        preds = np.full(len(train), np.nan)
        for inner_fold, (idx_tr, idx_val) in enumerate(inner.split(train), start=1):
            tr = train.iloc[idx_tr]
            val = train.iloc[idx_val]
            rf = make_rf(
                seed + inner_fold,
                n_estimators=n_estimators,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
            )
            rf.fit(tr[features], tr["age"].to_numpy(float))
            preds[idx_val] = rf.predict(val[features])
        m = model_metrics(y_all, preds)
        rows.append(
            {
                "n_estimators": n_estimators,
                "min_samples_leaf": min_samples_leaf,
                "max_features": max_features,
                **m,
            }
        )
    result = pd.DataFrame(rows).sort_values(["mae", "rmse", "r2"], ascending=[True, True, False]).reset_index(drop=True)
    best = result.iloc[0][["n_estimators", "min_samples_leaf", "max_features"]].to_dict()
    best["n_estimators"] = int(best["n_estimators"])
    best["min_samples_leaf"] = int(best["min_samples_leaf"])
    return best, result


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd())))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("FULLY_NESTED_CV_DIR", Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd())) / "fully_nested_cv")))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--subsampling-repeats", type=int, default=100)
    parser.add_argument("--bootstrap-repeats", type=int, default=100)
    parser.add_argument("--resample-fraction", type=float, default=0.8)
    parser.add_argument("--state-stable-threshold", type=float, default=0.90)
    parser.add_argument("--composition-stable-threshold", type=float, default=0.90)
    parser.add_argument("--positive-threshold", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=20260615)
    args = parser.parse_args()

    tables_dir = args.out_dir / "tables"
    reports_dir = args.out_dir / "reports"
    logs_dir = args.out_dir / "logs"
    for directory in [tables_dir, reports_dir, logs_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    source = args.project_dir / "tables"
    meta = pd.read_csv(source / "donor_metadata.tsv", sep="\t")
    state = pd.read_csv(source / "donor_lineage_aging_burden_wide.full_gene_default_AUCell.tsv", sep="\t")
    final = pd.read_csv(source / "donor_global_final_immune_aging_burden.tsv", sep="\t")
    gene_sets = pd.read_csv(source / "all_state_pathway_candidate_gene_sets.tsv", sep="\t")
    state_candidates = [f for f in gene_sets["feature"].tolist() if f in state.columns]
    composition_candidates = [f for f in COMPOSITION_FEATURES if f in final.columns]

    df = (
        meta[["donor_id", "age", "sex", "total_cells"]]
        .merge(state[["donor_id"] + state_candidates], on="donor_id", how="inner")
        .merge(final[["donor_id"] + composition_candidates], on="donor_id", how="inner")
        .dropna(subset=["age", "sex", "total_cells"])
        .reset_index(drop=True)
    )

    audit = pd.DataFrame(
        [
            {"item": "donors_available", "value": len(df)},
            {"item": "outer_folds", "value": args.outer_folds},
            {"item": "inner_folds", "value": args.inner_folds},
            {"item": "composition_candidate_features", "value": len(composition_candidates)},
            {"item": "state_pathway_candidate_features", "value": len(state_candidates)},
            {"item": "subsampling_repeats", "value": args.subsampling_repeats},
            {"item": "bootstrap_repeats", "value": args.bootstrap_repeats},
            {"item": "state_stable_threshold", "value": args.state_stable_threshold},
            {"item": "composition_stable_threshold", "value": args.composition_stable_threshold},
            {"item": "positive_threshold", "value": args.positive_threshold},
        ]
    )
    audit.to_csv(tables_dir / "fully_nested_input_audit.tsv", sep="\t", index=False)

    strata = make_strata(df)
    outer = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed)

    prediction_rows = []
    fold_metric_rows = []
    fold_feature_rows = []
    composition_screen_rows = []
    state_screen_rows = []
    inner_tuning_rows = []

    for fold, (train_idx, test_idx) in enumerate(outer.split(df, strata), start=1):
        train = df.iloc[train_idx].reset_index(drop=True)
        test = df.iloc[test_idx].reset_index(drop=True)

        comp_age = age_effect_table(train, composition_candidates)
        comp_sub = age_effect_bootstrap(
            train,
            composition_candidates,
            n_repeats=args.subsampling_repeats,
            fraction=args.resample_fraction,
            replace=False,
            seed=args.seed + fold * 1000 + 11,
        ).rename(
            columns={
                "resample_tested_n": "subsample_tested_n",
                "resample_positive_beta_frequency": "subsample_positive_beta_frequency",
                "resample_fdr_positive_frequency": "subsample_fdr_positive_frequency",
            }
        )
        comp_boot = age_effect_bootstrap(
            train,
            composition_candidates,
            n_repeats=args.bootstrap_repeats,
            fraction=1.0,
            replace=True,
            seed=args.seed + fold * 1000 + 12,
        ).rename(
            columns={
                "resample_tested_n": "bootstrap_tested_n",
                "resample_positive_beta_frequency": "bootstrap_positive_beta_frequency",
                "resample_fdr_positive_frequency": "bootstrap_fdr_positive_frequency",
            }
        )
        comp_screen = comp_age.merge(comp_sub, on="feature", how="left").merge(comp_boot, on="feature", how="left")
        comp_screen["outer_fold"] = fold
        comp_screen["selected_in_outer_training_fold"] = (
            (comp_screen["age_fdr"] < 0.05)
            & (comp_screen["age_beta_per_decade"] > 0)
            & (comp_screen["subsample_fdr_positive_frequency"] >= args.composition_stable_threshold)
            & (comp_screen["bootstrap_fdr_positive_frequency"] >= args.composition_stable_threshold)
            & (comp_screen["subsample_positive_beta_frequency"] >= args.positive_threshold)
            & (comp_screen["bootstrap_positive_beta_frequency"] >= args.positive_threshold)
        )

        state_age = age_effect_table(train, state_candidates)
        state_elastic = elasticnet_stability(
            train,
            state_candidates,
            n_repeats=args.subsampling_repeats,
            fraction=args.resample_fraction,
            seed=args.seed + fold * 1000 + 21,
        )
        state_boot = age_effect_bootstrap(
            train,
            state_candidates,
            n_repeats=args.bootstrap_repeats,
            fraction=1.0,
            replace=True,
            seed=args.seed + fold * 1000 + 22,
        ).rename(
            columns={
                "resample_tested_n": "bootstrap_tested_n",
                "resample_positive_beta_frequency": "bootstrap_positive_beta_frequency",
                "resample_fdr_positive_frequency": "bootstrap_fdr_positive_frequency",
            }
        )
        state_screen = state_age.merge(state_elastic, on="feature", how="left").merge(state_boot, on="feature", how="left")
        state_screen["outer_fold"] = fold
        state_screen["selected_in_outer_training_fold"] = (
            (state_screen["age_fdr"] < 0.05)
            & (state_screen["age_beta_per_decade"] > 0)
            & (state_screen["elasticnet_selection_frequency"] >= args.state_stable_threshold)
            & (state_screen["elasticnet_positive_coefficient_frequency"] >= args.positive_threshold)
            & (state_screen["bootstrap_fdr_positive_frequency"] >= args.state_stable_threshold)
            & (state_screen["bootstrap_positive_beta_frequency"] >= args.positive_threshold)
        )

        selected_comp = comp_screen.loc[comp_screen["selected_in_outer_training_fold"], "feature"].tolist()
        selected_state = state_screen.loc[state_screen["selected_in_outer_training_fold"], "feature"].tolist()
        selected_features = selected_comp + selected_state
        fallback_used = False
        if not selected_features:
            fallback_used = True
            top_comp = comp_screen.sort_values(["age_fdr", "age_p"], ascending=True).head(1)["feature"].tolist()
            top_state = state_screen.sort_values(["age_fdr", "age_p"], ascending=True).head(1)["feature"].tolist()
            selected_comp = top_comp
            selected_state = top_state
            selected_features = selected_comp + selected_state

        comp_screen["fallback_used_for_fold"] = fallback_used
        state_screen["fallback_used_for_fold"] = fallback_used
        composition_screen_rows.extend(comp_screen.to_dict("records"))
        state_screen_rows.extend(state_screen.to_dict("records"))
        for feature in selected_comp:
            fold_feature_rows.append(
                {
                    "outer_fold": fold,
                    "feature": feature,
                    "feature_layer": "composition",
                    "model": "fully_nested_selected",
                    "selected_by_fallback": fallback_used,
                }
            )
        for feature in selected_state:
            fold_feature_rows.append(
                {
                    "outer_fold": fold,
                    "feature": feature,
                    "feature_layer": "state_pathway",
                    "model": "fully_nested_selected",
                    "selected_by_fallback": fallback_used,
                }
            )

        best_params, tuning = tune_rf_inner_cv(
            train,
            selected_features,
            seed=args.seed + fold * 2000,
            inner_folds=args.inner_folds,
        )
        tuning["outer_fold"] = fold
        tuning["model"] = "fully_nested_selected"
        tuning["selected_features"] = ",".join(selected_features)
        inner_tuning_rows.extend(tuning.to_dict("records"))

        model_specs = {
            "fully_nested_selected": (selected_features, best_params),
            "fixed_11_features_outer_cv": (
                FIXED_FEATURES,
                {"n_estimators": 400, "min_samples_leaf": 8, "max_features": "sqrt"},
            ),
        }
        for model_name, (features, params) in model_specs.items():
            rf = make_rf(args.seed + fold * 3000 + (1 if model_name.startswith("fully") else 2), **params)
            rf.fit(train[features], train["age"].to_numpy(float))
            y_test = test["age"].to_numpy(float)
            pred = rf.predict(test[features])
            metrics = model_metrics(y_test, pred)
            fold_metric_rows.append(
                {
                    "outer_fold": fold,
                    "model": model_name,
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_features": len(features),
                    "n_composition_features": sum(f in composition_candidates for f in features),
                    "n_state_pathway_features": sum(f in state_candidates for f in features),
                    "features": ",".join(features),
                    "best_n_estimators": params["n_estimators"],
                    "best_min_samples_leaf": params["min_samples_leaf"],
                    "best_max_features": params["max_features"],
                    **metrics,
                }
            )
            for donor_id, age, yhat in zip(test["donor_id"], y_test, pred):
                prediction_rows.append(
                    {
                        "donor_id": donor_id,
                        "outer_fold": fold,
                        "model": model_name,
                        "age": age,
                        "predicted_immune_age": yhat,
                        "n_features": len(features),
                        "features": ",".join(features),
                    }
                )

    pred_df = pd.DataFrame(prediction_rows)
    perf_rows = []
    for model_name, group in pred_df.groupby("model"):
        perf_rows.append(
            {
                "model": model_name,
                "n_donors": len(group),
                **model_metrics(group["age"].to_numpy(float), group["predicted_immune_age"].to_numpy(float)),
            }
        )
    perf_df = pd.DataFrame(perf_rows)
    fold_metric_df = pd.DataFrame(fold_metric_rows)
    feature_df = pd.DataFrame(fold_feature_rows)
    comp_df = pd.DataFrame(composition_screen_rows)
    state_df = pd.DataFrame(state_screen_rows)
    tuning_df = pd.DataFrame(inner_tuning_rows)

    if feature_df.empty:
        feature_summary = pd.DataFrame(columns=["feature_layer", "feature", "selected_outer_folds", "selection_frequency_outer_folds"])
    else:
        feature_summary = (
            feature_df.groupby(["feature_layer", "feature"], as_index=False)
            .agg(selected_outer_folds=("outer_fold", "nunique"))
            .sort_values(["feature_layer", "selected_outer_folds", "feature"], ascending=[True, False, True])
        )
        feature_summary["selection_frequency_outer_folds"] = feature_summary["selected_outer_folds"] / args.outer_folds

    pred_df.to_csv(tables_dir / "fully_nested_predictions.tsv", sep="\t", index=False)
    perf_df.to_csv(tables_dir / "fully_nested_performance.tsv", sep="\t", index=False)
    fold_metric_df.to_csv(tables_dir / "fully_nested_fold_metrics.tsv", sep="\t", index=False)
    feature_df.to_csv(tables_dir / "fully_nested_fold_selected_features.tsv", sep="\t", index=False)
    feature_summary.to_csv(tables_dir / "fully_nested_feature_selection_summary.tsv", sep="\t", index=False)
    comp_df.to_csv(tables_dir / "fully_nested_composition_screening.tsv", sep="\t", index=False)
    state_df.to_csv(tables_dir / "fully_nested_state_pathway_screening.tsv", sep="\t", index=False)
    tuning_df.to_csv(tables_dir / "fully_nested_inner_rf_tuning.tsv", sep="\t", index=False)

    report = [
        "# Fully nested CV sensitivity analysis",
        "",
        "All age-informed feature selection and RF hyperparameter tuning steps were restricted to the outer training folds. Outer test donors were used only for final held-out prediction.",
        "",
        "## Input audit",
        "",
        markdown_table(audit),
        "",
        "## Overall held-out performance",
        "",
        markdown_table(perf_df, ".3g"),
        "",
        "## Feature selection summary",
        "",
        markdown_table(feature_summary, ".3g"),
        "",
        "## Fold-level metrics",
        "",
        markdown_table(fold_metric_df[["outer_fold", "model", "n_features", "pearson_r", "r2", "mae", "rmse", "features"]], ".3g"),
    ]
    (reports_dir / "FULLY_NESTED_CV_RESULTS.md").write_text("\n".join(report) + "\n")

    print("Wrote fully nested CV outputs to", args.out_dir)
    print(perf_df.to_string(index=False))
    print(feature_summary.to_string(index=False))


if __name__ == "__main__":
    main()
