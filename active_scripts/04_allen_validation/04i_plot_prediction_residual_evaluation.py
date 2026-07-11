#!/usr/bin/env python3
"""Prediction calibration and raw-error diagnostics for RF immune-age models."""
from __future__ import annotations

import os

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess


ROOT = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
TAB_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"

ONEK = TAB_DIR / "final_immune_age_cv_predictions_long.tsv"
ALLEN = TAB_DIR / "part4c_allen_global_burden_model_predictions.tsv"

OUT_PNG = FIG_DIR / "figure_prediction_residual_evaluation_onek1k_allen.png"
OUT_PDF = FIG_DIR / "figure_prediction_residual_evaluation_onek1k_allen.pdf"
OUT_TABLE = TAB_DIR / "prediction_residual_evaluation_onek1k_allen.tsv"


COLORS = {
    "OneK1K": "#D55E00",
    "Allen": "#0072B2",
}


def load_data() -> pd.DataFrame:
    onek_long = pd.read_csv(ONEK, sep="\t")
    onek = (
        onek_long[onek_long["model"] == "random_forest"]
        .groupby("donor_id", as_index=False)
        .agg(age=("age", "first"), predicted_age=("predicted_immune_age", "mean"))
    )
    onek["cohort"] = "OneK1K"
    onek["prediction_type"] = "Repeated out-of-fold"
    onek = onek[["cohort", "prediction_type", "donor_id", "age", "predicted_age"]].copy()

    allen = pd.read_csv(ALLEN, sep="\t")
    allen = allen.rename(columns={"sample_id": "donor_id", "predicted_immune_age_random_forest": "predicted_age"})
    allen["cohort"] = "Allen"
    allen["prediction_type"] = "External transfer"
    allen = allen[["cohort", "prediction_type", "donor_id", "age", "predicted_age"]].copy()

    df = pd.concat([onek, allen], ignore_index=True)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["predicted_age"] = pd.to_numeric(df["predicted_age"], errors="coerce")
    df = df.dropna(subset=["age", "predicted_age"]).copy()
    df["raw_error"] = df["predicted_age"] - df["age"]
    df["abs_error"] = df["raw_error"].abs()
    return df


def metrics(sub: pd.DataFrame) -> dict[str, float]:
    y = sub["age"].to_numpy(float)
    p = sub["predicted_age"].to_numpy(float)
    r = sub["raw_error"].to_numpy(float)
    pearson = stats.pearsonr(y, p).statistic
    spearman = stats.spearmanr(y, p).statistic
    mae = np.mean(np.abs(r))
    rmse = np.sqrt(np.mean(r**2))
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot
    raw_error_slope, raw_error_intercept, raw_error_rval, raw_error_pval, raw_error_se = stats.linregress(y, r)
    calibration_slope, calibration_intercept, calibration_rval, calibration_pval, calibration_se = stats.linregress(y, p)
    raw_error_age_r = stats.pearsonr(y, r)
    return {
        "n": len(sub),
        "pearson_r": pearson,
        "spearman_r": spearman,
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "bias_mean": np.mean(r),
        "bias_sd": np.std(r, ddof=1),
        "calibration_slope": calibration_slope,
        "calibration_intercept": calibration_intercept,
        "calibration_slope_p": calibration_pval,
        "raw_error_age_pearson_r": raw_error_age_r.statistic,
        "raw_error_age_pearson_p": raw_error_age_r.pvalue,
        "raw_error_age_slope_per_year": raw_error_slope,
        "raw_error_age_slope_p": raw_error_pval,
    }


def bootstrap_metric_ci(sub: pd.DataFrame, fn, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(sub)
    arr = sub.reset_index(drop=True)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(fn(arr.iloc[idx]))
    vals = np.asarray(vals, float)
    est = fn(sub)
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.14,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        zorder=20,
    )


def fit_line_ci(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str) -> None:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    xs = np.linspace(x.min(), x.max(), 200)
    Xs = np.column_stack([np.ones_like(xs), xs])
    pred = Xs @ beta
    resid = y - X @ beta
    dof = max(len(x) - 2, 1)
    s2 = np.sum(resid**2) / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.sum((Xs @ cov) * Xs, axis=1))
    ax.plot(xs, pred, color=color, lw=2.1)
    ax.fill_between(xs, pred - 1.96 * se, pred + 1.96 * se, color=color, alpha=0.16, linewidth=0)


def plot_prediction(ax: plt.Axes, sub: pd.DataFrame, cohort: str, m: dict[str, float]) -> None:
    color = COLORS[cohort]
    ax.scatter(sub["age"], sub["predicted_age"], s=15, alpha=0.42, color=color, linewidths=0, rasterized=True)
    lim_min = min(sub["age"].min(), sub["predicted_age"].min()) - 3
    lim_max = max(sub["age"].max(), sub["predicted_age"].max()) + 3
    ax.plot([lim_min, lim_max], [lim_min, lim_max], color="#555555", lw=1.0, ls=(0, (4, 3)))
    fit_line_ci(ax, sub["age"].to_numpy(), sub["predicted_age"].to_numpy(), color)
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Predicted immune age (years)")
    ax.set_title(f"{cohort} prediction", loc="left", fontsize=12.2, fontweight="bold", pad=9)
    txt = (
        f"n = {int(m['n'])}\n"
        f"r = {m['pearson_r']:.2f}\n"
        f"R2 = {m['r2']:.2f}\n"
        f"Calibration slope = {m['calibration_slope']:.2f}\n"
        f"MAE = {m['mae']:.1f} y\n"
        f"RMSE = {m['rmse']:.1f} y"
    )
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, ha="left", va="top", fontsize=8.4)


def plot_raw_error_age(ax: plt.Axes, sub: pd.DataFrame, cohort: str, m: dict[str, float]) -> None:
    color = COLORS[cohort]
    ax.scatter(sub["age"], sub["raw_error"], s=14, alpha=0.34, color=color, linewidths=0, rasterized=True)
    sm = lowess(sub["raw_error"], sub["age"], frac=0.35, return_sorted=True)
    ax.plot(sm[:, 0], sm[:, 1], color=color, lw=2.1)
    ax.axhline(0, color="#333333", lw=0.9, ls=(0, (4, 3)))
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Raw prediction error (years)")
    ax.set_title(f"{cohort} raw error vs age", loc="left", fontsize=12.2, fontweight="bold", pad=9)
    ax.text(
        0.04,
        0.96,
        f"Mean raw error = {m['bias_mean']:.1f} y\nRaw error-age r = {m['raw_error_age_pearson_r']:.2f}\nSlope/year = {m['raw_error_age_slope_per_year']:.2f}\nP = {m['raw_error_age_slope_p']:.1e}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
    )


def plot_metric_bars(ax: plt.Axes, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort, sub in df.groupby("cohort", sort=False):
        for metric, fn in [
            ("MAE", lambda d: float(np.mean(np.abs(d["raw_error"])))),
            ("RMSE", lambda d: float(np.sqrt(np.mean(d["raw_error"] ** 2)))),
            ("Mean raw error", lambda d: float(np.mean(d["raw_error"]))),
        ]:
            est, lo, hi = bootstrap_metric_ci(sub, fn, seed=123 + len(rows))
            rows.append({"cohort": cohort, "metric": metric, "estimate": est, "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    x = np.arange(3)
    width = 0.34
    for i, cohort in enumerate(["OneK1K", "Allen"]):
        sub = out[out["cohort"] == cohort].set_index("metric").loc[["MAE", "RMSE", "Mean raw error"]].reset_index()
        xpos = x + (-width / 2 if i == 0 else width / 2)
        yerr = np.vstack([sub["estimate"] - sub["ci_low"], sub["ci_high"] - sub["estimate"]])
        ax.bar(xpos, sub["estimate"], width=width, color=COLORS[cohort], alpha=0.85, label=cohort)
        ax.errorbar(xpos, sub["estimate"], yerr=yerr, fmt="none", ecolor="#333333", elinewidth=1.0, capsize=2.5)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["MAE", "RMSE", "Mean\nraw error"])
    ax.set_ylabel("Years")
    ax.set_title("Error metrics with bootstrap 95% CI", loc="left", fontsize=12.2, fontweight="bold", pad=9)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    return out


def plot_metric_summary(ax: plt.Axes, metric_df: pd.DataFrame) -> None:
    ax.axis("off")
    display_rows = [
        ("n", "n", "{:.0f}"),
        ("MAE, years", "mae", "{:.1f}"),
        ("RMSE, years", "rmse", "{:.1f}"),
        ("R2", "r2", "{:.2f}"),
        ("Calibration slope", "calibration_slope", "{:.2f}"),
        ("Mean raw error, years", "bias_mean", "{:.1f}"),
        ("Raw error-age r", "raw_error_age_pearson_r", "{:.2f}"),
    ]
    cohorts = ["OneK1K", "Allen"]
    y0 = 0.90
    dy = 0.105
    ax.text(0.00, 0.995, "Metric", transform=ax.transAxes, ha="left", va="top",
            fontsize=9.2, fontweight="bold")
    ax.text(0.58, 0.995, "OneK1K", transform=ax.transAxes, ha="center", va="top",
            fontsize=9.2, fontweight="bold", color=COLORS["OneK1K"])
    ax.text(0.84, 0.995, "Allen", transform=ax.transAxes, ha="center", va="top",
            fontsize=9.2, fontweight="bold", color=COLORS["Allen"])
    ax.plot([0, 0.98], [0.94, 0.94], transform=ax.transAxes, color="#333333", lw=0.8)
    for i, (label, key, fmt) in enumerate(display_rows):
        y = y0 - i * dy
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - 0.052), 0.98, 0.075,
                                       transform=ax.transAxes, color="#f2f2f2", zorder=0))
        ax.text(0.00, y, label, transform=ax.transAxes, ha="left", va="center", fontsize=8.7)
        for x, cohort in zip([0.58, 0.84], cohorts):
            val = metric_df.loc[metric_df["cohort"] == cohort, key].iloc[0]
            ax.text(x, y, fmt.format(float(val)), transform=ax.transAxes,
                    ha="center", va="center", fontsize=8.7)
    ax.text(
        0.00, 0.06,
        "Raw prediction error = predicted immune age - chronological age.\n"
        "This diagnostic is not the immune age acceleration phenotype.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        color="#444444",
    )
    ax.set_title("Prediction calibration metrics", loc="left", fontsize=12.2, fontweight="bold", pad=9)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    metric_rows = []
    for cohort, sub in df.groupby("cohort", sort=False):
        row = metrics(sub)
        row["cohort"] = cohort
        row["prediction_type"] = sub["prediction_type"].iloc[0]
        metric_rows.append(row)
    metric_df = pd.DataFrame(metric_rows)
    metric_map = {row["cohort"]: row for _, row in metric_df.iterrows()}

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
            "savefig.dpi": 450,
        }
    )
    sns.set_theme(style="ticks", context="paper")

    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.44, wspace=0.34)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]

    plot_prediction(axes[0], df[df["cohort"] == "OneK1K"], "OneK1K", metric_map["OneK1K"])
    plot_prediction(axes[1], df[df["cohort"] == "Allen"], "Allen", metric_map["Allen"])
    metric_ci = plot_metric_bars(axes[2], df)
    axes[2].cla()
    plot_metric_summary(axes[2], metric_df)

    plot_raw_error_age(axes[3], df[df["cohort"] == "OneK1K"], "OneK1K", metric_map["OneK1K"])
    plot_raw_error_age(axes[4], df[df["cohort"] == "Allen"], "Allen", metric_map["Allen"])

    ax = axes[5]
    for cohort in ["OneK1K", "Allen"]:
        sub = df[df["cohort"] == cohort]
        sns.kdeplot(data=sub, x="raw_error", ax=ax, color=COLORS[cohort], lw=2.2, fill=True, alpha=0.14, label=cohort)
        q20, q80 = np.percentile(sub["raw_error"], [20, 80])
        ax.axvline(q20, color=COLORS[cohort], lw=1.0, ls=(0, (2, 2)), alpha=0.9)
        ax.axvline(q80, color=COLORS[cohort], lw=1.0, ls=(0, (2, 2)), alpha=0.9)
    ax.axvline(0, color="#333333", lw=0.9, ls=(0, (4, 3)))
    ax.set_xlabel("Raw prediction error (years)")
    ax.set_ylabel("Density")
    ax.set_title("Raw prediction-error distribution", loc="left", fontsize=12.2, fontweight="bold", pad=9)
    ax.legend(frameon=False, loc="upper left", fontsize=8)

    for label, ax in zip(list("ABCDEF"), axes):
        add_panel_label(ax, label)

    fig.suptitle(
        "Random Forest immune-age prediction calibration diagnostics",
        x=0.5,
        y=0.995,
        fontsize=14.5,
        fontweight="bold",
    )
    fig.savefig(OUT_PNG, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    metric_ci["table"] = "bootstrap_error_metrics"
    metric_df["table"] = "prediction_and_raw_error_metrics"
    pd.concat([metric_df, metric_ci], ignore_index=True, sort=False).to_csv(OUT_TABLE, sep="\t", index=False)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_TABLE}")


if __name__ == "__main__":
    main()
