#!/usr/bin/env python3
"""Supplementary Figure S6: CMV-adjusted Allen external validation."""
from __future__ import annotations


import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


AGING = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
TAB_DIR = AGING / "tables"
FIG_DIR = AGING / "figures"

ALLEN = TAB_DIR / "part4c_allen_global_burden_model_predictions.tsv"
OUT_PNG = FIG_DIR / "figureS6_allen_cmv_adjusted_external_validation.png"
OUT_PDF = FIG_DIR / "figureS6_allen_cmv_adjusted_external_validation.pdf"
OUT_TABLE = TAB_DIR / "figureS6_allen_cmv_adjusted_external_validation.tsv"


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

FEATURE_LABELS = {
    "composition_final_burden": "Composition burden",
    "state_pathway_final_burden": "State/pathway burden",
    "global_final_immune_aging_burden": "Global burden",
    "composition_core_naive_CD4_loss": "Naive CD4 loss",
    "composition_core_naive_CD8_loss": "Naive CD8 loss",
    "composition_core_NK_expansion": "NK expansion",
    "composition_core_B_loss": "B loss",
    "composition_core_Mono_expansion": "Mono expansion",
    "cytotoxic_CD8_burden": "CD8 cytotoxicity",
    "naive_CD8_loss_state": "Naive CD8 state loss",
    "cell_cycle_CD8": "CD8 cell cycle",
    "cytotoxic_NK_burden": "NK cytotoxicity",
    "senescence_SASP_CD8": "CD8 SASP",
    "B_aging_burden": "B aging",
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

COLORS = {
    "unadjusted": "#8A8A8A",
    "cmv_adjusted": "#6C4AA0",
    "composition": "#2F6DB5",
    "state_pathway": "#C83E52",
    "Positive": "#D55E00",
    "Negative": "#0072B2",
}


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-99:
        return "<1e-99"
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}".rstrip("0").rstrip(".")


def bh_fdr(pvalues: list[float] | np.ndarray) -> np.ndarray:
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


def design_matrix(df: pd.DataFrame, cmv: bool) -> tuple[np.ndarray, pd.DataFrame]:
    cols = ["age", "sex"]
    if cmv:
        cols.append("cmv")
    use = df.dropna(subset=cols).copy()
    use = use[use["cmv"].isin(["Positive", "Negative"])].copy() if cmv else use
    parts = [
        np.ones(len(use)),
        (use["age"].to_numpy(float) / 10.0),
        (use["sex"].astype(str).str.lower().to_numpy() == "male").astype(float),
    ]
    if cmv:
        parts.append((use["cmv"].astype(str).to_numpy() == "Positive").astype(float))
    return np.column_stack(parts), use


def ols_age_effect(df: pd.DataFrame, y_col: str, cmv: bool = False) -> dict[str, float]:
    x, use = design_matrix(df.dropna(subset=[y_col]), cmv=cmv)
    y = use[y_col].to_numpy(float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    dof = len(y) - x.shape[1]
    sigma2 = float((resid @ resid) / dof)
    cov = sigma2 * np.linalg.inv(x.T @ x)
    se = float(np.sqrt(cov[1, 1]))
    t = float(beta[1] / se)
    p = float(2 * stats.t.sf(abs(t), dof))
    return {
        "n": int(len(y)),
        "age_beta_per_decade": float(beta[1]),
        "age_se_per_decade": se,
        "age_ci_low": float(beta[1] - 1.96 * se),
        "age_ci_high": float(beta[1] + 1.96 * se),
        "age_p": p,
    }


def residualize(df: pd.DataFrame, y_col: str, cmv: bool = True) -> pd.Series:
    x, use = design_matrix(df.dropna(subset=[y_col]), cmv=cmv)
    y = use[y_col].to_numpy(float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out.loc[use.index] = y - x @ beta
    return out


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "pearson_r": stats.pearsonr(y_true, y_pred).statistic,
        "spearman_r": stats.spearmanr(y_true, y_pred).statistic,
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
    }


def linear_fit_ci(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, fill: str, n_boot: int = 1000) -> None:
    slope, intercept, *_ = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 160)
    rng = np.random.default_rng(20260608)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        b_slope, b_intercept, *_ = stats.linregress(x[idx], y[idx])
        boot.append(b_intercept + b_slope * xs)
    ci = np.nanpercentile(np.vstack(boot), [2.5, 97.5], axis=0)
    ax.fill_between(xs, ci[0], ci[1], color=fill, alpha=0.30, linewidth=0)
    ax.plot(xs, intercept + slope * xs, color=color, lw=1.6)


def panel_label(ax: plt.Axes, label: str, x: float = -0.12) -> None:
    ax.text(x, 1.08, label, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top", ha="left")


def plot_aggregate_forest(ax: plt.Axes, effects: pd.DataFrame) -> None:
    features = ["composition_final_burden", "state_pathway_final_burden", "global_final_immune_aging_burden"]
    plot = effects[effects["feature"].isin(features)].copy()
    plot["label"] = plot["feature"].map(FEATURE_LABELS)
    plot["y"] = plot["feature"].map({f: i for i, f in enumerate(features[::-1])})
    offsets = {"unadjusted": -0.10, "cmv_adjusted": 0.10}
    labels = {"unadjusted": "Age/sex adjusted", "cmv_adjusted": "Age/sex/CMV adjusted"}
    for model, sub in plot.groupby("model"):
        y = sub["y"].to_numpy(float) + offsets[model]
        color = COLORS[model]
        ax.hlines(y, sub["age_ci_low"], sub["age_ci_high"], color=color, lw=2.0)
        ax.scatter(sub["age_beta_per_decade"], y, color=color, s=42, zorder=3, label=labels[model])
    ax.axvline(0, color="#555555", lw=0.9, ls=(0, (4, 4)))
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([FEATURE_LABELS[f] for f in features[::-1]])
    ax.set_xlabel("Age coefficient per 10 years")
    ax.set_title("Allen burden age effects after CMV adjustment", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=7.0, loc="lower left", bbox_to_anchor=(0.04, 0.02), handlelength=1.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#E8E8E8", lw=0.55)


def plot_feature_forest(ax: plt.Axes, effects: pd.DataFrame) -> None:
    plot = effects[(effects["feature"].isin(FINAL_FEATURES)) & (effects["model"] == "cmv_adjusted")].copy()
    plot["label"] = plot["feature"].map(FEATURE_LABELS)
    plot["group"] = plot["feature"].map(FEATURE_GROUP)
    plot = plot.sort_values("age_beta_per_decade")
    y = np.arange(len(plot))
    colors = plot["group"].map({"composition": COLORS["composition"], "state_pathway": COLORS["state_pathway"]})
    ax.hlines(y, plot["age_ci_low"], plot["age_ci_high"], color=colors, lw=2.0)
    ax.scatter(plot["age_beta_per_decade"], y, color=colors, s=34, zorder=3)
    ax.axvline(0, color="#555555", lw=0.9, ls=(0, (4, 4)))
    x_right = max(plot["age_ci_high"].max(), 0) + 0.18
    for yi, row in zip(y, plot.itertuples(index=False)):
        ax.text(x_right, yi, fmt_p(row.age_fdr), va="center", ha="left", fontsize=6.8)
    ax.text(x_right, len(plot) - 0.15, "FDR", va="bottom", ha="left", fontsize=7.3, fontweight="bold")
    ax.set_xlim(min(plot["age_ci_low"].min() - 0.05, -0.08), x_right + 0.14)
    ax.set_yticks(y)
    ax.set_yticklabels(plot["label"], fontsize=7.0)
    ax.set_xlabel("CMV-adjusted age coefficient per 10 years")
    ax.set_title("Final features remain age-associated", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=COLORS["composition"], label="Composition"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=COLORS["state_pathway"], label="State/pathway"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.56, -0.20), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#E8E8E8", lw=0.55)


def plot_cmv_stratified_prediction(ax: plt.Axes, df: pd.DataFrame) -> None:
    use = df[df["cmv"].isin(["Positive", "Negative"])].copy()
    for cmv in ["Negative", "Positive"]:
        sub = use[use["cmv"] == cmv]
        ax.scatter(sub["age"], sub["predicted_immune_age_random_forest"], s=18, alpha=0.46, color=COLORS[cmv], linewidths=0, rasterized=True, label=f"{cmv} (n={len(sub)})")
        x = sub["age"].to_numpy(float)
        y = sub["predicted_immune_age_random_forest"].to_numpy(float)
        slope, intercept, *_ = stats.linregress(x, y)
        xs = np.linspace(x.min(), x.max(), 120)
        ax.plot(xs, intercept + slope * xs, color=COLORS[cmv], lw=1.5)
    m_pos = metrics(
        use.loc[use["cmv"] == "Positive", "age"].to_numpy(float),
        use.loc[use["cmv"] == "Positive", "predicted_immune_age_random_forest"].to_numpy(float),
    )
    m_neg = metrics(
        use.loc[use["cmv"] == "Negative", "age"].to_numpy(float),
        use.loc[use["cmv"] == "Negative", "predicted_immune_age_random_forest"].to_numpy(float),
    )
    ax.text(0.04, 0.96, f"CMV- r={m_neg['pearson_r']:.2f}, MAE={m_neg['mae']:.1f} y\nCMV+ r={m_pos['pearson_r']:.2f}, MAE={m_pos['mae']:.1f} y", transform=ax.transAxes, va="top", fontsize=7.6)
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Predicted immune age (years)")
    ax.set_title("RF transfer within CMV strata", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=7.0, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)


def plot_adjusted_residual_association(ax: plt.Axes, df: pd.DataFrame) -> dict[str, float]:
    use = df.dropna(subset=["cmv_adjusted_global_burden_residual", "cmv_adjusted_immune_age_acceleration"]).copy()
    x = use["cmv_adjusted_global_burden_residual"].to_numpy(float)
    y = use["cmv_adjusted_immune_age_acceleration"].to_numpy(float)
    ax.scatter(x, y, s=18, alpha=0.42, color="#6C4AA0", linewidths=0, rasterized=True)
    linear_fit_ci(ax, x, y, color="#111111", fill="#B9A3D6")
    r, p = stats.pearsonr(x, y)
    slope, intercept, *_ = stats.linregress(x, y)
    ax.text(0.04, 0.96, f"r = {r:.2f}\nP = {fmt_p(p)}\nbeta = {slope:.1f} y", transform=ax.transAxes, va="top", fontsize=7.8)
    ax.set_xlabel("Age/sex/CMV-adjusted global burden residual")
    ax.set_ylabel("CMV-adjusted immune age acceleration")
    ax.set_title("CMV-adjusted acceleration tracks burden", loc="left", fontsize=12.2, fontweight="bold", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    return {"adjusted_residual_r": float(r), "adjusted_residual_p": float(p), "adjusted_residual_beta": float(slope)}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ALLEN, sep="\t")
    df = df[df["cmv"].isin(["Positive", "Negative"])].copy()

    effect_features = ["composition_final_burden", "state_pathway_final_burden", "global_final_immune_aging_burden"] + FINAL_FEATURES
    rows = []
    for feature in effect_features:
        for model, cmv in [("unadjusted", False), ("cmv_adjusted", True)]:
            row = {"feature": feature, "model": model, **ols_age_effect(df, feature, cmv=cmv)}
            rows.append(row)
    effects = pd.DataFrame(rows)
    effects["age_fdr"] = np.nan
    for model, idx in effects.groupby("model").groups.items():
        effects.loc[idx, "age_fdr"] = bh_fdr(effects.loc[idx, "age_p"])

    df["cmv_adjusted_global_burden_residual"] = residualize(df, "global_final_immune_aging_burden", cmv=True)
    df["cmv_adjusted_immune_age_acceleration"] = residualize(df, "predicted_immune_age_random_forest", cmv=True)

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.3,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(14.6, 3.65))
    gs = fig.add_gridspec(1, 3, left=0.095, right=0.990, top=0.86, bottom=0.22, wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    plot_aggregate_forest(ax_a, effects)
    plot_cmv_stratified_prediction(ax_b, df)
    assoc_stats = plot_adjusted_residual_association(ax_c, df)
    for label, ax in zip("ABC", [ax_a, ax_b, ax_c]):
        panel_label(ax, label)

    fig.savefig(OUT_PNG, dpi=450)
    fig.savefig(OUT_PDF)
    plt.close(fig)

    df[["sample_id", "subject_id", "age", "sex", "cmv", "global_final_immune_aging_burden", "predicted_immune_age_random_forest", "cmv_adjusted_global_burden_residual", "cmv_adjusted_immune_age_acceleration"]].to_csv(
        OUT_TABLE.with_name("figureS6_allen_cmv_adjusted_residuals.tsv"), sep="\t", index=False
    )
    summary_rows = effects.copy()
    for key, value in assoc_stats.items():
        summary_rows.loc[len(summary_rows)] = {
            "feature": key,
            "model": "cmv_adjusted_residual_association",
            "n": len(df),
            "age_beta_per_decade": value,
            "age_se_per_decade": np.nan,
            "age_ci_low": np.nan,
            "age_ci_high": np.nan,
            "age_p": np.nan,
            "age_fdr": np.nan,
        }
    summary_rows.to_csv(OUT_TABLE, sep="\t", index=False)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_TABLE}")


if __name__ == "__main__":
    main()
