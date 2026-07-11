#!/usr/bin/env python3
"""Incremental value analysis for the immune-aging burden framework.

This analysis asks whether the final 11-feature donor-level burden framework
adds information beyond single known immune-aging markers, composition-only
features, state/pathway-only features, and a direct global burden score.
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
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
    "composition_core_naive_CD4_loss": "Naive CD4 loss",
    "composition_core_naive_CD8_loss": "Naive CD8 loss",
    "composition_core_NK_expansion": "NK expansion",
    "composition_core_B_loss": "B-cell loss",
    "composition_core_Mono_expansion": "Monocyte expansion",
    "cytotoxic_CD8_burden": "CD8 cytotoxicity",
    "naive_CD8_loss_state": "Naive CD8 state loss",
    "cell_cycle_CD8": "CD8 cell cycle",
    "cytotoxic_NK_burden": "NK cytotoxicity",
    "senescence_SASP_CD8": "CD8 SASP",
    "B_aging_burden": "B-cell aging",
    "global_final_immune_aging_burden": "Global burden",
}

FEATURE_SETS = {
    "naive_CD8_only": {
        "label": "Naive CD8 only",
        "features": ["composition_core_naive_CD8_loss"],
        "category": "single_feature",
    },
    "global_burden_only": {
        "label": "Global burden only",
        "features": ["global_final_immune_aging_burden"],
        "category": "score_only",
    },
    "composition_only": {
        "label": "Composition only",
        "features": COMPOSITION_FEATURES,
        "category": "layer",
    },
    "state_pathway_only": {
        "label": "State/pathway only",
        "features": STATE_FEATURES,
        "category": "layer",
    },
    "full_11_features": {
        "label": "Full 11 features",
        "features": FINAL_FEATURES,
        "category": "integrated",
    },
}


def make_models(seed: int) -> dict[str, Pipeline]:
    return {
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "elastic_net": Pipeline(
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
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=500,
                        min_samples_leaf=8,
                        max_features="sqrt",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def make_strata(df: pd.DataFrame) -> pd.Series:
    age_bins = pd.cut(
        df["age"],
        bins=[0, 30, 40, 50, 60, 70, 80, 120],
        labels=["<30", "30s", "40s", "50s", "60s", "70s", "80+"],
        include_lowest=True,
    ).astype(str)
    strata = age_bins + "_" + df["sex"].astype(str).str.lower()
    counts = strata.value_counts()
    return strata.where(strata.map(counts) >= 10, age_bins)


def residualize_on_age(y: np.ndarray, age: np.ndarray) -> np.ndarray:
    x = np.column_stack([np.ones(len(age)), age])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return y - x @ beta


def residualize_on_age_sex(y: np.ndarray, age: np.ndarray, sex: pd.Series) -> np.ndarray:
    male = (sex.astype(str).str.lower().to_numpy() == "male").astype(float)
    x = np.column_stack([np.ones(len(age)), age, male])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return y - x @ beta


def metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if not np.all(np.isfinite(y_pred)):
        raise ValueError("Non-finite model predictions detected")
    slope, intercept = np.polyfit(y_true, y_pred, 1)
    return {
        "n": int(len(y_true)),
        "pearson_r": float(stats.pearsonr(y_true, y_pred).statistic),
        "spearman_r": float(stats.spearmanr(y_true, y_pred).statistic),
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "calibration_slope": float(slope),
        "mean_predicted_age": float(np.mean(y_pred)),
        "mean_age": float(np.mean(y_true)),
    }


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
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


def run_internal_cv(
    one: pd.DataFrame,
    repeats: int,
    folds: int,
    outdir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = one["age"].to_numpy(float)
    strata = make_strata(one)
    prediction_rows = []
    fold_metric_rows = []

    for repeat in range(1, repeats + 1):
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=7000 + repeat)
        for fold, (train_idx, test_idx) in enumerate(cv.split(one, strata), start=1):
            train = one.iloc[train_idx].copy()
            test = one.iloc[test_idx].copy()
            y_train = train["age"].to_numpy(float)
            y_test = test["age"].to_numpy(float)
            models = make_models(seed=9000 + repeat * 100 + fold)

            for fs_key, fs in FEATURE_SETS.items():
                x_train = train[fs["features"]]
                x_test = test[fs["features"]]
                for model_key, model_base in models.items():
                    model = clone(model_base)
                    model.fit(x_train, y_train)
                    pred = model.predict(x_test)
                    row = {
                        "feature_set": fs_key,
                        "feature_set_label": fs["label"],
                        "feature_category": fs["category"],
                        "model": model_key,
                        "repeat": repeat,
                        "fold": fold,
                    }
                    row.update(metric_row(y_test, pred))
                    fold_metric_rows.append(row)
                    for donor_id, age, pred_age in zip(test["donor_id"], y_test, pred):
                        prediction_rows.append(
                            {
                                "donor_id": donor_id,
                                "age": age,
                                "feature_set": fs_key,
                                "feature_set_label": fs["label"],
                                "model": model_key,
                                "repeat": repeat,
                                "fold": fold,
                                "predicted_age": pred_age,
                            }
                        )

    pred = pd.DataFrame(prediction_rows)
    fold_metrics = pd.DataFrame(fold_metric_rows)

    summary_rows = []
    for (fs_key, model_key), d in pred.groupby(["feature_set", "model"]):
        dd = d.groupby("donor_id").agg(age=("age", "first"), predicted_age=("predicted_age", "mean")).reset_index()
        fs = FEATURE_SETS[fs_key]
        row = {
            "cohort": "OneK1K_internal_cv",
            "feature_set": fs_key,
            "feature_set_label": fs["label"],
            "feature_category": fs["category"],
            "n_features": len(fs["features"]),
            "model": model_key,
        }
        row.update(metric_row(dd["age"].to_numpy(float), dd["predicted_age"].to_numpy(float)))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    pred.to_csv(outdir / "incremental_internal_cv_predictions_long.tsv", sep="\t", index=False)
    fold_metrics.to_csv(outdir / "incremental_internal_cv_fold_metrics.tsv", sep="\t", index=False)
    summary.to_csv(outdir / "incremental_internal_cv_performance.tsv", sep="\t", index=False)
    return pred, fold_metrics, summary


def run_external_transfer(one: pd.DataFrame, allen: pd.DataFrame, outdir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    y_train = one["age"].to_numpy(float)
    y_external = allen["age"].to_numpy(float)
    rows = []
    pred_rows = []

    for fs_key, fs in FEATURE_SETS.items():
        x_train = one[fs["features"]]
        x_external = allen[fs["features"]]
        models = make_models(seed=11000)
        for model_key, model in models.items():
            model.fit(x_train, y_train)
            pred = model.predict(x_external)
            row = {
                "cohort": "Allen_external_transfer",
                "feature_set": fs_key,
                "feature_set_label": fs["label"],
                "feature_category": fs["category"],
                "n_features": len(fs["features"]),
                "model": model_key,
            }
            row.update(metric_row(y_external, pred))
            rows.append(row)
            accel = residualize_on_age(pred, y_external)
            for idx, pred_age, acc in zip(allen.index, pred, accel):
                pred_rows.append(
                    {
                        "sample_id": allen.loc[idx, "sample_id"],
                        "subject_id": allen.loc[idx, "subject_id"],
                        "age": allen.loc[idx, "age"],
                        "sex": allen.loc[idx, "sex"],
                        "cmv": allen.loc[idx, "cmv"],
                        "feature_set": fs_key,
                        "feature_set_label": fs["label"],
                        "model": model_key,
                        "predicted_age": pred_age,
                        "immune_age_acceleration": acc,
                    }
                )

    perf = pd.DataFrame(rows)
    pred_df = pd.DataFrame(pred_rows)
    perf.to_csv(outdir / "incremental_allen_external_transfer_performance.tsv", sep="\t", index=False)
    pred_df.to_csv(outdir / "incremental_allen_external_transfer_predictions.tsv", sep="\t", index=False)
    return perf, pred_df


def compare_acceleration_vs_burden(one: pd.DataFrame, allen: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    rows = []
    for cohort, df, burden_resid_col, acc_col in [
        ("OneK1K", one, "final_burden_residual_age_sex", "immune_age_acceleration_random_forest"),
        ("Allen", allen, "global_burden_residual_age_sex", "immune_age_acceleration_random_forest"),
    ]:
        if acc_col not in df:
            continue
        d = df[[burden_resid_col, acc_col, "age", "sex"]].dropna().copy()
        burden = d[burden_resid_col].to_numpy(float)
        acc = d[acc_col].to_numpy(float)
        burden_sd = np.std(burden, ddof=0)
        x = np.column_stack([np.ones(len(d)), burden / burden_sd])
        beta, *_ = np.linalg.lstsq(x, acc, rcond=None)
        resid = acc - x @ beta
        dof = len(d) - x.shape[1]
        sigma2 = float((resid @ resid) / dof)
        se = np.sqrt(np.diag(np.linalg.pinv(x.T @ x)) * sigma2)
        t = beta / se
        p = 2 * stats.t.sf(np.abs(t), dof)
        rows.append(
            {
                "cohort": cohort,
                "n": len(d),
                "burden_residual_col": burden_resid_col,
                "acceleration_col": acc_col,
                "pearson_r": stats.pearsonr(burden, acc).statistic,
                "spearman_r": stats.spearmanr(burden, acc).statistic,
                "beta_acceleration_years_per_1sd_burden_residual": beta[1],
                "se": se[1],
                "p": p[1],
                "burden_residual_sd": burden_sd,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "incremental_acceleration_vs_global_burden_residual.tsv", sep="\t", index=False)
    return out


def hallmark_predictor_comparison(allen: pd.DataFrame, outdir: Path, project_dir: Path) -> pd.DataFrame | None:
    score_path = project_dir / "external_rf_highlow_pathway" / "tables" / "allen_hallmark_aging_pathway_scores.tsv"
    if not score_path.exists():
        return None
    scores = pd.read_csv(score_path, sep="\t")
    pred_cols = ["sample_id", "global_burden_residual_age_sex"]
    meta = allen[pred_cols].copy()
    d = scores.merge(meta, on="sample_id", how="left")
    rows = []

    for (lineage, pathway), sub in d.groupby(["lineage", "hallmark_pathway"]):
        sub = sub.dropna(
            subset=[
                "z_hallmark_score",
                "age",
                "sex",
                "cmv",
                "lineage_total_cells",
                "global_burden_residual_age_sex",
                "immune_age_acceleration_random_forest",
            ]
        ).copy()
        if len(sub) < 40:
            continue
        y = sub["z_hallmark_score"].to_numpy(float)
        male = (sub["sex"].astype(str).str.lower().to_numpy() == "male").astype(float)
        cmv_pos = (sub["cmv"].astype(str).str.lower().to_numpy() == "positive").astype(float)
        log_cells = np.log10(sub["lineage_total_cells"].to_numpy(float).clip(min=1))
        covars = np.column_stack([sub["age"].to_numpy(float), male, cmv_pos, log_cells])
        predictors = {
            "global_burden_residual": sub["global_burden_residual_age_sex"].to_numpy(float),
            "rf_acceleration": sub["immune_age_acceleration_random_forest"].to_numpy(float),
        }
        for mode in ["single_predictor", "mutual_model"]:
            if mode == "single_predictor":
                for pred_name, pred_values in predictors.items():
                    x = np.column_stack([np.ones(len(sub)), pred_values, covars])
                    add_rows = [(pred_name, 1)]
                    rows.extend(_ols_rows(y, x, add_rows, lineage, pathway, mode, len(sub)))
            else:
                x = np.column_stack(
                    [
                        np.ones(len(sub)),
                        predictors["global_burden_residual"],
                        predictors["rf_acceleration"],
                        covars,
                    ]
                )
                add_rows = [("global_burden_residual", 1), ("rf_acceleration", 2)]
                rows.extend(_ols_rows(y, x, add_rows, lineage, pathway, mode, len(sub)))

    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["fdr"] = res.groupby(["model_mode", "predictor"])["p"].transform(lambda x: bh_fdr(x.to_numpy(float)))
    res.to_csv(outdir / "incremental_allen_hallmark_predictor_comparison.tsv", sep="\t", index=False)

    summary = (
        res.assign(significant=lambda x: x["fdr"] < 0.05, positive=lambda x: x["beta"] > 0)
        .groupby(["model_mode", "predictor"])
        .agg(
            n_tests=("p", "size"),
            n_fdr_lt_0p05=("significant", "sum"),
            n_positive=("positive", "sum"),
            median_abs_t=("t", lambda x: float(np.median(np.abs(x)))),
            min_fdr=("fdr", "min"),
        )
        .reset_index()
    )
    summary.to_csv(outdir / "incremental_allen_hallmark_predictor_summary.tsv", sep="\t", index=False)
    return res


def _ols_rows(y, x, targets, lineage, pathway, mode, n):
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    dof = max(len(y) - x.shape[1], 1)
    sigma2 = float((resid @ resid) / dof)
    se = np.sqrt(np.diag(np.linalg.pinv(x.T @ x)) * sigma2)
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    out = []
    for name, idx in targets:
        out.append(
            {
                "lineage": lineage,
                "hallmark_pathway": pathway,
                "model_mode": mode,
                "predictor": name,
                "n": n,
                "beta": beta[idx],
                "se": se[idx],
                "t": t[idx],
                "p": p[idx],
            }
        )
    return out


def make_figures(
    internal_perf: pd.DataFrame,
    external_perf: pd.DataFrame,
    acc_vs_burden: pd.DataFrame,
    hallmark_summary: pd.DataFrame | None,
    outdir: Path,
) -> None:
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
    order = ["naive_CD8_only", "global_burden_only", "composition_only", "state_pathway_only", "full_11_features"]
    labels = [FEATURE_SETS[k]["label"] for k in order]
    colors = {
        "naive_CD8_only": "#7A7A7A",
        "global_burden_only": "#9B7BBE",
        "composition_only": "#2F6DB3",
        "state_pathway_only": "#C83F5B",
        "full_11_features": "#1E1E1E",
    }

    fig = plt.figure(figsize=(12.0, 8.2))
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    def perf_bar(ax, df, title):
        d = df.query("model == 'random_forest'").set_index("feature_set").loc[order].reset_index()
        x = np.arange(len(d))
        ax.bar(x, d["r2"], color=[colors[k] for k in d["feature_set"]], width=0.68)
        for i, row in d.iterrows():
            ax.text(i, row["r2"] + 0.015, f"r={row['pearson_r']:.2f}\nMAE={row['mae']:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("R2")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylim(0, max(0.48, d["r2"].max() + 0.12))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ECECEC", lw=0.7)

    perf_bar(ax_a, internal_perf, "OneK1K internal CV: feature-set ablation")
    perf_bar(ax_b, external_perf, "Allen transfer: feature-set ablation")

    d = pd.concat(
        [
            internal_perf.assign(cohort="OneK1K CV"),
            external_perf.assign(cohort="Allen transfer"),
        ],
        ignore_index=True,
    )
    d = d.query("feature_set == 'full_11_features' and model in ['ridge','elastic_net','random_forest']").copy()
    model_order = ["ridge", "elastic_net", "random_forest"]
    label_map = {"ridge": "Ridge", "elastic_net": "Elastic Net", "random_forest": "Random Forest"}
    x = np.arange(len(model_order))
    width = 0.36
    for off, cohort, color in [(-width / 2, "OneK1K CV", "#E68632"), (width / 2, "Allen transfer", "#4C92C3")]:
        sub = d[d["cohort"] == cohort].set_index("model").loc[model_order]
        ax_c.bar(x + off, sub["r2"], width=width, color=color, label=cohort)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([label_map[m] for m in model_order], rotation=25, ha="right")
    ax_c.set_ylabel("R2")
    ax_c.set_title("Full 11 features: algorithm comparison", loc="left", fontweight="bold")
    ax_c.legend(frameon=False)
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.grid(axis="y", color="#ECECEC", lw=0.7)

    if hallmark_summary is not None and not hallmark_summary.empty:
        sub = hallmark_summary[hallmark_summary["model_mode"] == "mutual_model"].copy()
        sub["label"] = sub["predictor"].map(
            {"global_burden_residual": "Global burden residual", "rf_acceleration": "RF acceleration"}
        )
        x = np.arange(len(sub))
        ax_d.bar(x, sub["n_fdr_lt_0p05"], color=["#9B7BBE" if "Global" in v else "#1E1E1E" for v in sub["label"]], width=0.6)
        for i, row in sub.iterrows():
            ax_d.text(i, row["n_fdr_lt_0p05"] + 0.4, f"{int(row['n_fdr_lt_0p05'])}/{int(row['n_tests'])}", ha="center", fontsize=8)
        ax_d.set_xticks(x)
        ax_d.set_xticklabels(sub["label"], rotation=20, ha="right")
        ax_d.set_ylabel("FDR-significant Hallmark tests")
        ax_d.set_title("Allen Hallmark readout in mutual models", loc="left", fontweight="bold")
        ax_d.spines[["top", "right"]].set_visible(False)
        ax_d.grid(axis="y", color="#ECECEC", lw=0.7)
    else:
        sub = acc_vs_burden.copy()
        x = np.arange(len(sub))
        ax_d.bar(x, sub["pearson_r"], color="#9B7BBE", width=0.6)
        ax_d.set_xticks(x)
        ax_d.set_xticklabels(sub["cohort"])
        ax_d.set_ylabel("Pearson r")
        ax_d.set_title("RF acceleration vs global burden residual", loc="left", fontweight="bold")
        ax_d.spines[["top", "right"]].set_visible(False)

    for label, ax in zip(["A", "B", "C", "D"], [ax_a, ax_b, ax_c, ax_d]):
        ax.text(-0.14, 1.08, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    fig.savefig(outdir / "incremental_value_analysis_summary.png", dpi=450, bbox_inches="tight")
    fig.savefig(outdir / "incremental_value_analysis_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(internal, external, acc_vs_burden, hallmark_summary, outdir):
    def md_table(df: pd.DataFrame) -> str:
        tmp = df.astype(str)
        header = "| " + " | ".join(tmp.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(tmp.columns)) + " |"
        rows = ["| " + " | ".join(row) + " |" for row in tmp.to_numpy()]
        return "\n".join([header, sep] + rows)

    def fmt_perf(df, cohort):
        sub = df.query("model == 'random_forest'").copy()
        sub = sub[
            [
                "feature_set_label",
                "n_features",
                "pearson_r",
                "r2",
                "mae",
                "rmse",
                "calibration_slope",
            ]
        ].copy()
        for c in ["pearson_r", "r2", "mae", "rmse", "calibration_slope"]:
            sub[c] = sub[c].map(lambda x: f"{x:.3f}")
        sub.insert(0, "cohort", cohort)
        return sub

    perf_show = pd.concat([fmt_perf(internal, "OneK1K CV"), fmt_perf(external, "Allen transfer")], ignore_index=True)
    lines = [
        "# Incremental Value Analysis",
        "",
        "This analysis evaluates whether the 11-feature burden framework adds information beyond individual known immune-aging markers, composition-only features, state/pathway-only features, and the unweighted global burden score.",
        "",
        "## Random Forest Feature-Set Ablation",
        "",
        md_table(perf_show),
        "",
        "## RF Acceleration vs Global Burden Residual",
        "",
        md_table(acc_vs_burden),
        "",
    ]
    if hallmark_summary is not None and not hallmark_summary.empty:
        lines += [
            "## Allen Hallmark Predictor Comparison",
            "",
            md_table(hallmark_summary),
            "",
        ]
    lines += [
        "## Interpretation",
        "",
        "- If the full 11-feature model outperforms naive CD8 alone, the framework is not reducible to the strongest known composition marker.",
        "- If full 11 features outperform composition-only and state/pathway-only models, the two burden layers provide complementary information.",
        "- If linear models approach Random Forest performance, RF should be presented as the empirically best primary model, not as a uniquely necessary algorithm.",
        "- RF acceleration and global burden residual should be interpreted as related donor-level summaries of the same burden structure; Hallmark analyses provide a non-input expression-level readout rather than independent clinical validation.",
        "",
    ]
    (outdir / "INCREMENTAL_VALUE_ANALYSIS_REPORT.md").write_text("\n".join(lines))


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd())))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()

    project_dir = args.project_dir
    outdir = project_dir / "incremental_value_analysis"
    tables_out = outdir / "tables"
    figures_out = outdir / "figures"
    reports_out = outdir / "reports"
    for d in [tables_out, figures_out, reports_out]:
        d.mkdir(parents=True, exist_ok=True)

    one = pd.read_csv(project_dir / "tables" / "donor_global_final_immune_aging_burden.tsv", sep="\t")
    allen = pd.read_csv(project_dir / "tables" / "part4c_allen_global_burden_model_predictions.tsv", sep="\t")

    # Align active OneK1K acceleration from the current final model summary.
    pred = pd.read_csv(project_dir / "tables" / "final_immune_age_fitted_model_predictions.tsv", sep="\t")
    pred_cols = [c for c in pred.columns if "immune_age_acceleration_random_forest" in c or c == "donor_id"]
    if len(pred_cols) >= 2 and "immune_age_acceleration_random_forest" not in one:
        one = one.merge(pred[pred_cols].drop_duplicates("donor_id"), on="donor_id", how="left")

    required_one = sorted(set(sum([v["features"] for v in FEATURE_SETS.values()], [])))
    missing_one = [c for c in required_one if c not in one.columns]
    missing_allen = [c for c in required_one if c not in allen.columns]
    if missing_one or missing_allen:
        raise SystemExit(f"Missing features. OneK1K: {missing_one}; Allen: {missing_allen}")

    input_audit = pd.DataFrame(
        [
            {
                "cohort": "OneK1K",
                "n": len(one),
                "age_min": one["age"].min(),
                "age_max": one["age"].max(),
                "n_features_available": len(required_one),
            },
            {
                "cohort": "Allen",
                "n": len(allen),
                "age_min": allen["age"].min(),
                "age_max": allen["age"].max(),
                "n_features_available": len(required_one),
            },
        ]
    )
    input_audit.to_csv(tables_out / "incremental_input_audit.tsv", sep="\t", index=False)

    _, _, internal_perf = run_internal_cv(one, repeats=args.repeats, folds=args.folds, outdir=tables_out)
    external_perf, external_pred = run_external_transfer(one, allen, outdir=tables_out)
    acc_vs_burden = compare_acceleration_vs_burden(one, allen, outdir=tables_out)
    hallmark_res = hallmark_predictor_comparison(allen, tables_out, project_dir)
    hallmark_summary = None
    summary_path = tables_out / "incremental_allen_hallmark_predictor_summary.tsv"
    if summary_path.exists():
        hallmark_summary = pd.read_csv(summary_path, sep="\t")

    combined = pd.concat([internal_perf, external_perf], ignore_index=True)
    combined.to_csv(tables_out / "incremental_combined_model_performance.tsv", sep="\t", index=False)
    make_figures(internal_perf, external_perf, acc_vs_burden, hallmark_summary, figures_out)
    write_report(internal_perf, external_perf, acc_vs_burden, hallmark_summary, reports_out)

    print("Wrote incremental value analysis to", outdir)
    print(internal_perf.query("model == 'random_forest'")[["feature_set_label", "pearson_r", "r2", "mae", "rmse"]].to_string(index=False))
    print(external_perf.query("model == 'random_forest'")[["feature_set_label", "pearson_r", "r2", "mae", "rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()
