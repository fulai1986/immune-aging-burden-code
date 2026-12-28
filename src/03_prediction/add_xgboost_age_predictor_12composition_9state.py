#!/usr/bin/env python3
"""Compare XGBoost on the identical fixed features and outer CV splits."""
import json
import warnings

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from train_age_predictors_12composition_9state import (
    OUT, RNG_SEED, evaluate, load_data, metric_row,
)


def specification():
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBRegressor(
            objective="reg:squarederror", n_estimators=300,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=RNG_SEED, n_jobs=1, tree_method="hist",
        )),
    ])
    grid = {
        "model__max_depth": [2, 4],
        "model__learning_rate": [0.03, 0.1],
        "model__min_child_weight": [3, 10],
    }
    return pipeline, grid


def main():
    data, features, _, _ = load_data()
    spec = {"XGBoost": specification()}
    outputs = []
    for split_type in ("age_sex_stratified", "pool_grouped"):
        predictions, folds, summary, tuning = evaluate(data, features, spec, split_type)
        outputs.append((
            predictions[predictions.model == "XGBoost"],
            folds[folds.model == "XGBoost"],
            summary[summary.model == "XGBoost"],
            tuning,
        ))
    for i, filename in enumerate(("xgboost_oof_predictions.tsv", "xgboost_fold_metrics.tsv",
                                  "xgboost_model_summary.tsv", "xgboost_inner_tuning.tsv")):
        pd.concat([x[i] for x in outputs], ignore_index=True).to_csv(OUT / filename, sep="\t", index=False)

    pipeline, grid = specification()
    search = GridSearchCV(pipeline, grid, scoring="neg_mean_absolute_error",
                          cv=GroupKFold(n_splits=5), n_jobs=4, refit=True, error_score="raise")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        search.fit(data[features], data.age.to_numpy(float), groups=data.pool)
    joblib.dump({"model": search.best_estimator_, "features": features,
                 "input_scale": "composition fractions 0-1 and donor mean AUCell z scores",
                 "training_n": len(data), "tuning": "pool GroupKFold(5); MAE",
                 "best_params": search.best_params_}, OUT / "xgboost.joblib")
    (OUT / "xgboost_final_tuning.json").write_text(json.dumps({
        "best_params": search.best_params_, "best_group_cv_mae": -search.best_score_,
        "xgboost_version": __import__("xgboost").__version__,
    }, indent=2))
    print(pd.concat([x[2] for x in outputs])["split_type model n mae rmse r2 pearson_r".split()].to_string(index=False))


if __name__ == "__main__":
    main()
    summaries = [pd.read_table(OUT / f) for f in ("model_summary.tsv", "xgboost_model_summary.tsv")]
    pd.concat(summaries, ignore_index=True).to_csv(OUT / "model_summary_all_six.tsv", sep="\t", index=False)
