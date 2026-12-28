#!/usr/bin/env python3
"""Explain the final, full-data XGBoost age models using native TreeSHAP.

These are descriptive explanations of fitted models, not held-out causal effects.
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parent / "age_prediction_12composition_9state"
OUT = ROOT / "shap_explanation"
OUT.mkdir(exist_ok=True)
DATA = pd.read_csv(ROOT / "model_input.tsv", sep="\t")
MANIFEST = pd.read_csv(ROOT / "feature_manifest.tsv", sep="\t")
TYPE = dict(zip(MANIFEST.feature, MANIFEST.feature_type))
MODELS = {
    "combined": ROOT / "xgboost.joblib",
    "composition": ROOT / "separate_xgboost" / "composition_xgboost.joblib",
    "state": ROOT / "separate_xgboost" / "state_xgboost.joblib",
}


def label(key):
    comp = {
        "L1_CD4": "CD4+ T / PBMCs", "L1_CD8": "CD8+ T / PBMCs",
        "L1_NK": "NK / PBMCs", "L1_B": "B lineage / PBMCs",
        "L1_Monocyte": "Monocytes / PBMCs",
        "L2_CD8 Naive": "CD8 Naive / CD8+ T", "L2_CD4 CTL": "CD4 CTL / CD4+ T",
        "L2_NK": "NK main / NK", "L2_CD4 Naive": "CD4 Naive / CD4+ T",
        "L2_CD16 Mono": "CD16+ / monocytes", "L2_Treg": "Treg / CD4+ T",
        "L2_B memory": "B memory / B lineage",
    }
    if key in comp:
        return comp[key]
    state = {
        "state__CD8_TEM__naive_lymphoid_quiescence": "CD8 TEM · Naive-state loss",
        "state__CD8_Naive__senescence_SASP_like": "CD8 Naive · SASP-like",
        "state__CD8_TEM__cytotoxicity": "CD8 TEM · Cytotoxicity",
        "state__CD4_Naive__naive_lymphoid_quiescence": "CD4 Naive · Naive-state loss",
        "state__CD8_TEM__cell_cycle_proliferation": "CD8 TEM · Cell cycle",
        "state__Treg__exhaustion_checkpoint": "Treg · Checkpoint",
        "state__CD4_TCM__naive_lymphoid_quiescence": "CD4 TCM · Naive-state loss",
        "state__CD8_TEM__exhaustion_checkpoint": "CD8 TEM · Checkpoint",
        "state__NK__cell_cycle_proliferation": "NK · Cell cycle",
    }
    return state[key]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.labelsize": 13, "axes.labelweight": "bold",
        "xtick.labelsize": 11, "ytick.labelsize": 11,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def bar_plot(importance, name):
    z = importance.sort_values("mean_abs_shap").copy()
    colors = ["#4e83ad" if t == "composition" else "#c85868" for t in z.feature_type]
    fig, ax = plt.subplots(figsize=(8.3, max(5.1, 0.35 * len(z) + 1.15)))
    y = np.arange(len(z))
    ax.barh(y, z.mean_abs_shap, color=colors, height=0.72)
    ax.set_yticks(y, labels=z.display_label, fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", width=1.2)
    ax.set_xlabel("Mean |SHAP value| (years)", labelpad=8)
    ax.set_xlim(0, float(z.mean_abs_shap.max()) * 1.12)
    ax.grid(axis="x", color="#e2e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.40, right=0.97, bottom=0.10, top=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}_shap_importance.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def beeswarm_plot(shap_values, imputed, raw, features, importance):
    top = importance.sort_values("mean_abs_shap", ascending=False).feature.head(15).tolist()
    positions = {f: i for i, f in enumerate(features)}
    rng = np.random.default_rng(20261120)
    fig, ax = plt.subplots(figsize=(9.2, 8.5))
    cmap = plt.get_cmap("coolwarm")
    for j, feature in enumerate(top):
        k = positions[feature]
        x = shap_values[:, k]
        v = imputed[:, k]
        observed = ~np.isnan(raw[:, k])
        lo, hi = np.nanpercentile(v, [5, 95])
        scaled = np.clip((v - lo) / max(hi - lo, 1e-12), 0, 1)
        # Jitter separates donors while retaining every point and each SHAP sign.
        jitter = rng.uniform(-0.32, 0.32, len(x))
        ax.scatter(x[observed], (j + jitter)[observed], c=cmap(scaled[observed]), s=10, alpha=0.50,
                   linewidths=0, rasterized=True)
        if (~observed).any():
            ax.scatter(x[~observed], (j + jitter)[~observed], color="#a8afb5", s=10,
                       alpha=0.48, linewidths=0, rasterized=True)
    ax.axvline(0, color="#53616b", linestyle="--", linewidth=1.2)
    ax.set_yticks(range(len(top)), labels=[label(f) for f in top], fontweight="bold")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel("SHAP contribution to predicted age (years)", labelpad=8)
    ax.grid(axis="x", color="#e2e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.39, right=0.89, bottom=0.11, top=0.98)
    cax = fig.add_axes([0.92, 0.29, 0.022, 0.43])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax)
    cb.set_ticks([0, 1], labels=["Low", "High"])
    cb.set_label("Feature value", rotation=90, labelpad=7, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"combined_shap_distribution.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    style()
    report = []
    all_importance = []
    for name, path in MODELS.items():
        artifact = joblib.load(path)
        pipeline = artifact["model"]
        features = artifact["features"]
        imputed = pipeline.named_steps["imputer"].transform(DATA[features])
        model = pipeline.named_steps["model"]
        contributions = model.get_booster().predict(xgb.DMatrix(imputed), pred_contribs=True)
        shap_values, base = contributions[:, :-1], contributions[:, -1]
        prediction = pipeline.predict(DATA[features])
        max_error = float(np.max(np.abs(contributions.sum(axis=1) - prediction)))
        assert max_error < 0.001, (name, max_error)
        imp = pd.DataFrame({
            "feature": features,
            "display_label": [label(f) for f in features],
            "feature_type": [TYPE[f] for f in features],
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            "mean_shap": shap_values.mean(axis=0),
            "median_abs_shap": np.median(np.abs(shap_values), axis=0),
            "missing_pct": DATA[features].isna().mean().to_numpy() * 100,
        }).sort_values("mean_abs_shap", ascending=False)
        imp.insert(0, "rank", np.arange(1, len(imp) + 1))
        imp.to_csv(OUT / f"{name}_shap_importance.tsv", sep="\t", index=False)
        all_importance.append(imp.assign(model=name))
        donor = pd.DataFrame(shap_values, columns=features)
        donor.insert(0, "donor_id", DATA.donor_id)
        donor.insert(1, "age", DATA.age)
        donor.insert(2, "predicted_age", prediction)
        donor.insert(3, "base_value", base)
        donor.to_csv(OUT / f"{name}_donor_shap.tsv.gz", sep="\t", index=False, compression="gzip")
        bar_plot(imp, name)
        raw = DATA[features].to_numpy(dtype=float)
        direction = []
        for k, feature in enumerate(features):
            values = raw[:, k]
            q1, q3 = np.nanpercentile(values, [25, 75])
            direction.append({
                "feature": feature,
                "display_label": label(feature),
                "value_q1": q1,
                "value_q3": q3,
                "mean_shap_low_quartile": shap_values[values <= q1, k].mean(),
                "mean_shap_high_quartile": shap_values[values >= q3, k].mean(),
                "mean_shap_missing": shap_values[np.isnan(values), k].mean() if np.isnan(values).any() else np.nan,
                "missing_pct": np.isnan(values).mean() * 100,
            })
        pd.DataFrame(direction).to_csv(OUT / f"{name}_shap_direction.tsv", sep="\t", index=False)
        if name == "combined":
            beeswarm_plot(shap_values, imputed, raw, features, imp)
        report.append({
            "model": name, "n_donors": len(DATA), "n_features": len(features),
            "mean_base_value": float(base.mean()), "mean_predicted_age": float(np.mean(prediction)),
            "max_shap_additivity_error": max_error,
            "composition_total_mean_abs_shap": float(imp.loc[imp.feature_type == "composition", "mean_abs_shap"].sum()),
            "state_total_mean_abs_shap": float(imp.loc[imp.feature_type == "state", "mean_abs_shap"].sum()),
        })
    pd.concat(all_importance).to_csv(OUT / "all_models_shap_importance.tsv", sep="\t", index=False)
    (OUT / "shap_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    for name in MODELS:
        z = pd.read_csv(OUT / f"{name}_shap_importance.tsv", sep="\t")
        print("\n" + name + " top features")
        print(z[["display_label", "mean_abs_shap", "missing_pct"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
