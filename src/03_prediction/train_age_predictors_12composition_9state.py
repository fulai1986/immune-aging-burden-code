#!/usr/bin/env python3
"""Exploratory age prediction using the fixed 12 composition + 9 state features.

Feature screening occurred on all OneK1K donors before this script. Accordingly,
the cross-validation estimates are conditional on this fixed feature set and are
not unbiased estimates of the complete feature-selection pipeline.
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent.parent
OUT = ROOT / "age_prediction_12composition_9state"
OUT.mkdir(exist_ok=True)
RNG_SEED = 20261118


def load_data():
    comp = pd.read_csv(WORKSPACE / "oneK1K_12_selected_composition_features.tsv", sep="\t")
    selected = pd.read_csv(ROOT / "l2_state_stability_age_intersection_9.tsv", sep="\t")
    scores = pd.read_csv(ROOT / "donor_l2_auc_primary_min20.tsv", sep="\t")
    score_ids = selected.candidate_id.tolist()
    scores = scores.loc[scores.candidate_id.isin(score_ids)].copy()
    meta = scores[["donor_id", "age", "sex", "pool"]].drop_duplicates()
    assert meta.donor_id.is_unique
    state_wide = scores.pivot(index="donor_id", columns="candidate_id", values="mean_AUCell_z")
    state_wide = state_wide.reindex(columns=score_ids).add_prefix("state__").reset_index()
    data = comp.merge(meta, on="donor_id", validate="one_to_one").merge(state_wide, on="donor_id", validate="one_to_one")
    comp_features = [c for c in comp if c != "donor_id"]
    state_features = ["state__" + c for c in score_ids]
    features = comp_features + state_features
    assert len(comp_features) == 12 and len(state_features) == 9 and len(data) == 981
    assert data.age.notna().all() and data.sex.notna().all() and data.pool.notna().all()
    return data, features, comp_features, state_features


def metric_row(y, pred):
    varying = np.std(pred) > 1e-12
    return {
        "n": len(y),
        "mae": mean_absolute_error(y, pred),
        "rmse": np.sqrt(mean_squared_error(y, pred)),
        "r2": r2_score(y, pred),
        "pearson_r": pearsonr(y, pred).statistic if varying else np.nan,
        "spearman_rho": spearmanr(y, pred).statistic if varying else np.nan,
        "bias_mean_pred_minus_true": float(np.mean(pred - y)),
    }


def models():
    linear = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    tree = [("imputer", SimpleImputer(strategy="median"))]
    return {
        "Ridge": (Pipeline(linear + [("model", Ridge())]), {"model__alpha": [0.1, 1, 10, 100, 1000]}),
        "Elastic Net": (Pipeline(linear + [("model", ElasticNet(max_iter=20000, random_state=RNG_SEED))]), {
            "model__alpha": [0.01, 0.05, 0.2, 1.0], "model__l1_ratio": [0.25, 0.5, 0.8, 1.0]
        }),
        "SVR (RBF)": (Pipeline(linear + [("model", SVR(kernel="rbf"))]), {
            "model__C": [1, 10, 100], "model__epsilon": [2, 5], "model__gamma": ["scale", 0.02]
        }),
        "Random forest": (Pipeline(tree + [("model", RandomForestRegressor(n_estimators=160, random_state=RNG_SEED, n_jobs=1))]), {
            "model__max_features": [0.5, 1.0], "model__min_samples_leaf": [3, 8, 15]
        }),
        "Gradient boosting": (Pipeline(tree + [("model", HistGradientBoostingRegressor(random_state=RNG_SEED, early_stopping=False))]), {
            "model__learning_rate": [0.03, 0.1], "model__max_leaf_nodes": [7, 15], "model__l2_regularization": [0, 1]
        }),
    }


def make_strata(data):
    age_bin = pd.cut(data.age, bins=[0, 40, 60, 75, 120], labels=False, include_lowest=True).astype(str)
    strata = age_bin + "_" + data.sex.astype(str)
    assert strata.value_counts().min() >= 5
    return strata


def evaluate(data, features, model_specs, split_type="age_sex_stratified"):
    X = data[features]
    y = data.age.to_numpy(float)
    strata = make_strata(data)
    if split_type == "age_sex_stratified":
        outer = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG_SEED).split(X, strata))
    else:
        outer = list(GroupKFold(n_splits=5).split(X, y, groups=data.pool))
    predictions, tuning, fold_metrics = [], [], []
    for fold, (train, test) in enumerate(outer, 1):
        Xtr, Xte, ytr, yte = X.iloc[train], X.iloc[test], y[train], y[test]
        if split_type == "age_sex_stratified":
            inner_cv = KFold(n_splits=3, shuffle=True, random_state=RNG_SEED + fold)
            inner_groups = None
        else:
            inner_cv = GroupKFold(n_splits=3)
            inner_groups = data.pool.iloc[train]
        baseline_pred = np.repeat(np.mean(ytr), len(test))
        for model_name, pred in [("Mean age baseline", baseline_pred)]:
            predictions.extend({"donor_id": data.donor_id.iloc[idx], "fold": fold, "model": model_name,
                                "age": y[idx], "predicted_age": yp, "split_type": split_type}
                               for idx, yp in zip(test, pred))
            fold_metrics.append({"fold": fold, "model": model_name, "split_type": split_type, **metric_row(yte, pred)})
        for model_name, (pipeline, params) in model_specs.items():
            search = GridSearchCV(
                clone(pipeline), params, scoring="neg_mean_absolute_error", cv=inner_cv,
                n_jobs=4, refit=True, error_score="raise"
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                search.fit(Xtr, ytr, groups=inner_groups)
            pred = search.predict(Xte)
            predictions.extend({"donor_id": data.donor_id.iloc[idx], "fold": fold, "model": model_name,
                                "age": y[idx], "predicted_age": yp, "split_type": split_type}
                               for idx, yp in zip(test, pred))
            fold_metrics.append({"fold": fold, "model": model_name, "split_type": split_type, **metric_row(yte, pred)})
            tuning.append({"fold": fold, "model": model_name, "split_type": split_type,
                           "best_inner_mae": -search.best_score_, "best_params": json.dumps(search.best_params_)})
        print(split_type, "fold", fold, "complete", flush=True)
    pred_frame = pd.DataFrame(predictions)
    fold_frame = pd.DataFrame(fold_metrics)
    summary = pd.DataFrame([{"model": name, "split_type": split_type,
                             **metric_row(z.age.to_numpy(), z.predicted_age.to_numpy())}
                            for name, z in pred_frame.groupby("model", sort=False)])
    return pred_frame, fold_frame, summary, pd.DataFrame(tuning)


def main():
    data, features, comp_features, state_features = load_data()
    missing = pd.DataFrame({"feature": features, "missing_n": data[features].isna().sum().to_numpy(),
                            "missing_pct": data[features].isna().mean().to_numpy() * 100})
    missing.to_csv(OUT / "feature_missingness.tsv", sep="\t", index=False)
    pd.DataFrame({"feature": features, "feature_type": ["composition"]*12 + ["state"]*9}).to_csv(
        OUT / "feature_manifest.tsv", sep="\t", index=False
    )
    # Keep a read-only input snapshot for reproducibility; no age-derived orientation
    # is fitted before cross-validation.
    data[["donor_id", "age", "sex", "pool"] + features].to_csv(OUT / "model_input.tsv", sep="\t", index=False)
    specs = models()
    all_outputs = []
    for split_type in ("age_sex_stratified", "pool_grouped"):
        result = evaluate(data, features, specs, split_type)
        all_outputs.append(result)
    names = ["oof_predictions", "fold_metrics", "model_summary", "inner_tuning"]
    for i, name in enumerate(names):
        pd.concat([o[i] for o in all_outputs], ignore_index=True).to_csv(OUT / f"{name}.tsv", sep="\t", index=False)
    summary = pd.concat([o[2] for o in all_outputs], ignore_index=True)
    print(summary[["split_type", "model", "n", "mae", "rmse", "r2", "pearson_r"]].to_string(index=False), flush=True)
    result_table = summary[["split_type", "model", "n", "mae", "rmse", "r2", "pearson_r", "spearman_rho"]].round(3)
    report = [
        "# Age prediction from 12 composition + 9 L2 state features", "",
        "The 12 composition inputs are the previously saved 5 L1 and 7 L2 post-redundancy features. The nine L2 AUCell state inputs are the age-FDR/stability intersection. OneK1K donor count: 981.", "",
        "Five models (Ridge, Elastic Net, RBF-SVR, random forest, and histogram gradient boosting) and a mean-age baseline were compared with identical outer folds. Hyperparameters and median imputation were fitted inside each outer training fold; tuning used 3-fold inner CV and MAE. Age and sex were used only to balance the random split, while pool was used only to group donors in the pool-held-out sensitivity; sex and pool were not prediction features.", "",
        "IMPORTANT: The feature sets were selected using age outcomes from all OneK1K donors before cross-validation. Thus even out-of-fold results are conditional on a globally screened feature set and may be optimistic for the complete feature-selection pipeline. This is an internal model comparison, not an unbiased estimate of external predictive performance. Recompute feature selection inside outer training folds or use an external cohort for a definitive performance claim.", "",
        "All 981 donors were included; state-feature missing values were median-imputed within each training fold. See feature_missingness.tsv, since CD8 Naive SASP and Treg checkpoint are missing for many donors under the 20-cell eligibility threshold.", "",
        "## Overall out-of-fold metrics", "",
        "| " + " | ".join(result_table.columns) + " |",
        "| " + " | ".join(["---"] * len(result_table.columns)) + " |",
        *["| " + " | ".join(str(x) for x in row) + " |" for row in result_table.itertuples(index=False, name=None)],
        "",
    ]
    (OUT / "model_report.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
