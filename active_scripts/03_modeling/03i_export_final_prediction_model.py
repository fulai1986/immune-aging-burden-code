#!/usr/bin/env python3
"""Export the final immune-age prediction model and metadata."""
from __future__ import annotations


import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("aging"))
    args = parser.parse_args()

    tables_dir = args.project_dir / "tables"
    models_dir = args.project_dir / "models"
    reports_dir = args.project_dir / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    donor = pd.read_csv(tables_dir / "donor_global_final_immune_aging_burden.tsv", sep="\t")
    perf = pd.read_csv(tables_dir / "final_immune_age_model_performance.tsv", sep="\t")
    weights = pd.read_csv(tables_dir / "final_immune_age_elasticnet_feature_weights.tsv", sep="\t")

    x = donor[FINAL_FEATURES]
    y = donor["age"].to_numpy(float)

    elasticnet = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                ElasticNetCV(
                    l1_ratio=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0],
                    alphas=np.logspace(-3, 2, 80),
                    cv=10,
                    max_iter=20000,
                    random_state=20260602,
                ),
            ),
        ]
    )
    ridge = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RidgeCV(alphas=np.logspace(-3, 4, 100), cv=10)),
        ]
    )
    random_forest = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=600,
                    min_samples_leaf=8,
                    max_features="sqrt",
                    random_state=20260602,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    models = {"elasticnet": elasticnet, "ridge": ridge, "random_forest": random_forest}
    predictions = donor[["donor_id", "age", "sex", "total_cells", "global_final_immune_aging_burden", "final_burden_residual_age_sex", "final_burden_residual_group"]].copy()
    for name, model in models.items():
        model.fit(x, y)
        joblib.dump(model, models_dir / f"final_immune_age_{name}_model.joblib")
        predictions[f"fitted_predicted_immune_age_{name}"] = model.predict(x)

    elastic_model = elasticnet.named_steps["model"]
    final_coef = pd.DataFrame(
        {
            "feature": FINAL_FEATURES,
            "final_model_coefficient": elastic_model.coef_,
            "abs_final_model_coefficient": np.abs(elastic_model.coef_),
        }
    ).sort_values("abs_final_model_coefficient", ascending=False)
    final_coef.to_csv(tables_dir / "final_immune_age_elasticnet_final_model_coefficients.tsv", sep="\t", index=False)
    predictions.to_csv(tables_dir / "final_immune_age_fitted_model_predictions.tsv", sep="\t", index=False)

    metadata = {
        "model_name": "final_immune_age_random_forest",
        "primary_model": "RandomForestRegressor",
        "comparison_models": ["ElasticNetCV", "RidgeCV"],
        "training_dataset": "OneK1K healthy PBMC donor-level final burden features",
        "n_donors": int(len(donor)),
        "target": "chronological age",
        "features": FINAL_FEATURES,
        "feature_units": "direction-aligned z-score burden features",
        "cross_validation_summary_file": "tables/final_immune_age_model_performance.tsv",
        "primary_cv_performance": perf[perf["model"].eq("random_forest")].iloc[0].to_dict(),
        "model_files": {
            "elasticnet": "models/final_immune_age_elasticnet_model.joblib",
            "ridge": "models/final_immune_age_ridge_model.joblib",
            "random_forest": "models/final_immune_age_random_forest_model.joblib",
        },
        "notes": [
            "Use cross-validated predictions for performance reporting.",
            "Use the saved Random Forest model as the primary transfer predictor on external datasets with matched feature construction.",
            "Use SHAP values for Random Forest model interpretation.",
            "Fitted predictions are provided for inspection but are not cross-validated performance estimates.",
        ],
    }
    (models_dir / "final_immune_age_model_metadata.json").write_text(json.dumps(metadata, indent=2))

    perf_show = perf.copy()
    for c in ["pearson_r", "spearman_r", "mae", "rmse", "r2"]:
        perf_show[c] = perf_show[c].map(lambda v: f"{v:.3f}")
    coef_show = final_coef.copy()
    for c in ["final_model_coefficient", "abs_final_model_coefficient"]:
        coef_show[c] = coef_show[c].map(lambda v: f"{v:.3f}")

    report = f"""# Final Immune-Age Prediction Model

The final prediction model was trained using the 11 final global-burden features. Random Forest is the primary model because it has the best cross-validated performance; Elastic Net and Ridge are retained as comparison models.

## Cross-Validated Performance

| model | Pearson r | Spearman r | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join([f"| {r.model} | {r.pearson_r} | {r.spearman_r} | {r.mae} | {r.rmse} | {r.r2} |" for r in perf_show.itertuples(index=False)])}

## Elastic Net Coefficients as Linear Comparator

| feature | coefficient | abs coefficient |
| --- | ---: | ---: |
{chr(10).join([f"| {r.feature} | {r.final_model_coefficient} | {r.abs_final_model_coefficient} |" for r in coef_show.itertuples(index=False)])}

## Saved Model Artifacts

- `models/final_immune_age_elasticnet_model.joblib`
- `models/final_immune_age_ridge_model.joblib`
- `models/final_immune_age_random_forest_model.joblib`
- `models/final_immune_age_model_metadata.json`
- `tables/final_immune_age_fitted_model_predictions.tsv`
- `tables/final_immune_age_elasticnet_final_model_coefficients.tsv`
"""
    (reports_dir / "PART3I_FINAL_IMMUNE_AGE_MODEL_EXPORT.md").write_text(report)

    print("Exported final immune-age prediction models.")
    print(perf.to_string(index=False))
    print(final_coef.to_string(index=False))


if __name__ == "__main__":
    main()
