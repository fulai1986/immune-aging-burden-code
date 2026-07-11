#!/usr/bin/env python3
"""Compare Random Forest immune-age performance between OneK1K and Allen."""
from __future__ import annotations


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(df: pd.DataFrame, pred_col: str) -> dict[str, float]:
    y = df["age"].to_numpy(float)
    pred = df[pred_col].to_numpy(float)
    return {
        "pearson_r": stats.pearsonr(y, pred).statistic,
        "spearman_r": stats.spearmanr(y, pred).statistic,
        "mae": mean_absolute_error(y, pred),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": r2_score(y, pred),
    }


def bootstrap_metrics(df: pd.DataFrame, pred_col: str, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    n = len(df)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rows.append(metrics(df.iloc[idx], pred_col))
    return pd.DataFrame(rows)


def ci(x: pd.Series) -> tuple[float, float]:
    return tuple(np.quantile(x.dropna(), [0.025, 0.975]))


def diff_p(diff: pd.Series) -> float:
    vals = diff.dropna().to_numpy(float)
    if len(vals) == 0:
        return np.nan
    p_lower = np.mean(vals <= 0)
    p_upper = np.mean(vals >= 0)
    return float(min(1.0, 2 * min(p_lower, p_upper)))


def make_figure(perf: pd.DataFrame, figures_dir: Path):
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
    show_metrics = ["pearson_r", "mae", "rmse", "r2"]
    labels = {"pearson_r": "Pearson r", "mae": "MAE", "rmse": "RMSE", "r2": "R2"}
    cohorts = ["OneK1K_40_89", "Allen_40_89"]
    colors = {"OneK1K_40_89": "#0072B2", "Allen_40_89": "#D55E00"}

    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.8))
    for ax, metric in zip(axes, show_metrics):
        d = perf[perf["metric"] == metric].set_index("cohort").loc[cohorts].reset_index()
        x = np.arange(len(d))
        yerr = np.vstack([d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]])
        ax.bar(x, d["estimate"], color=[colors[c] for c in d["cohort"]], width=0.62)
        ax.errorbar(x, d["estimate"], yerr=yerr, fmt="none", ecolor="#222222", lw=1, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(["OneK1K\n40-89", "Allen\n40-89"], rotation=0)
        ax.set_title(labels[metric], loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        if metric in {"mae", "rmse"}:
            ax.set_ylabel("Years")
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "part4f_rf_internal_external_performance_comparison.png", dpi=450)
    fig.savefig(figures_dir / "part4f_rf_internal_external_performance_comparison.pdf")
    plt.close(fig)


def markdown_table(df: pd.DataFrame) -> str:
    text = df.astype(str)
    return "\n".join(
        ["| " + " | ".join(text.columns) + " |", "| " + " | ".join(["---"] * len(text.columns)) + " |"]
        + ["| " + " | ".join(row) + " |" for row in text.to_numpy()]
    )


def main():
    project_dir = Path("aging")
    tables_dir = project_dir / "tables"
    figures_dir = project_dir / "figures"
    reports_dir = project_dir / "reports"
    n_boot = 5000

    onek = pd.read_csv(tables_dir / "donor_final_immune_aging_summary.tsv", sep="\t")
    allen = pd.read_csv(tables_dir / "part4c_allen_global_burden_model_predictions.tsv", sep="\t")
    pred_col = "predicted_immune_age_random_forest"
    cohorts = {
        "OneK1K_all": onek,
        "OneK1K_40_89": onek[(onek["age"] >= 40) & (onek["age"] <= 89)].copy(),
        "Allen_40_89": allen[(allen["age"] >= 40) & (allen["age"] <= 89)].copy(),
    }

    perf_rows = []
    boot = {}
    for i, (name, df) in enumerate(cohorts.items()):
        est = metrics(df, pred_col)
        boot[name] = bootstrap_metrics(df, pred_col, n_boot=n_boot, seed=20260602 + i)
        for metric, value in est.items():
            low, high = ci(boot[name][metric])
            perf_rows.append(
                {
                    "cohort": name,
                    "n": len(df),
                    "metric": metric,
                    "estimate": value,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    perf = pd.DataFrame(perf_rows)

    comp_rows = []
    for ref in ["OneK1K_all", "OneK1K_40_89"]:
        for metric in ["pearson_r", "spearman_r", "mae", "rmse", "r2"]:
            diff = boot["Allen_40_89"][metric] - boot[ref][metric]
            low, high = ci(diff)
            comp_rows.append(
                {
                    "comparison": f"Allen_40_89_minus_{ref}",
                    "metric": metric,
                    "difference": metrics(cohorts["Allen_40_89"], pred_col)[metric] - metrics(cohorts[ref], pred_col)[metric],
                    "ci_low": low,
                    "ci_high": high,
                    "bootstrap_p": diff_p(diff),
                }
            )
    comp = pd.DataFrame(comp_rows)

    perf.to_csv(tables_dir / "part4f_rf_internal_external_performance_bootstrap.tsv", sep="\t", index=False)
    comp.to_csv(tables_dir / "part4f_rf_internal_external_performance_difference.tsv", sep="\t", index=False)
    make_figure(perf, figures_dir)

    perf_show = perf.copy()
    for col in ["estimate", "ci_low", "ci_high"]:
        perf_show[col] = perf_show[col].map(lambda x: f"{x:.3g}")
    comp_show = comp.copy()
    for col in ["difference", "ci_low", "ci_high", "bootstrap_p"]:
        comp_show[col] = comp_show[col].map(lambda x: f"{x:.3g}")

    text = [
        "# Part 4F: RF Internal vs External Performance Comparison",
        "",
        "Random Forest performance was compared between OneK1K out-of-fold predictions and Allen external predictions using nonparametric bootstrap confidence intervals.",
        "",
        "Because correlation and R2 depend on chronological-age variance, the main comparison uses the age-matched OneK1K 40-89 subset versus Allen 40-89. OneK1K all-donor results are retained as context.",
        "",
        "## Performance Estimates",
        "",
        markdown_table(perf_show),
        "",
        "## Bootstrap Differences",
        "",
        markdown_table(comp_show),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "PART4F_RF_INTERNAL_EXTERNAL_PERFORMANCE_COMPARISON.md").write_text("\n".join(text))

    print("RF internal/external performance comparison complete.")
    print(perf.to_string(index=False))
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
