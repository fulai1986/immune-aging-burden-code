#!/usr/bin/env python3
"""Repeated Elastic Net stability selection for the 53 testable L2 AUCell features."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
L1_RATIOS = (0.1, 0.5, 0.9, 1.0)


def fit_once(x: np.ndarray, age: np.ndarray, seed: int) -> tuple[np.ndarray, float, float]:
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        ElasticNetCV(
            l1_ratio=L1_RATIOS,
            alphas=None,  # Adaptive path derived from each resample; no fixed alpha range.
            n_alphas=50,
            cv=5,
            max_iter=20000,
            n_jobs=1,
            random_state=seed,
        ),
    )
    model.fit(x, age)
    fitted = model[-1]
    return fitted.coef_.copy(), float(fitted.alpha_), float(fitted.l1_ratio_)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--output-dir", type=Path, default=ROOT)
    ap.add_argument("--reuse-coefficients", action="store_true",
                    help="Recompute selection from saved 200-repeat coefficients without refitting")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    assoc = pd.read_csv(ROOT / "l2_age_associations.tsv", sep="\t")
    tested = assoc.loc[assoc.status.eq("tested")].copy()
    assert len(tested) == 53 and tested.candidate_id.is_unique
    features = tested.candidate_id.tolist()
    long = pd.read_csv(ROOT / "donor_l2_auc_primary_min20.tsv", sep="\t")
    donor = long[["donor_id", "age"]].drop_duplicates()
    assert donor.donor_id.is_unique and len(donor) == 981
    wide = long.loc[long.candidate_id.isin(features)].pivot(
        index="donor_id", columns="candidate_id", values="mean_AUCell_z"
    )
    wide = wide.reindex(index=donor.donor_id, columns=features)
    assert not wide.isna().all(axis=0).any()
    x = wide.to_numpy(float)
    age = donor.age.to_numpy(float)
    n = len(age)
    if args.reuse_coefficients:
        coefs = {}
        for mode in ("subsample", "bootstrap"):
            saved = pd.read_csv(args.output_dir / f"l2_stability_{mode}_coefficients.tsv", sep="\t")
            assert len(saved) == args.repeats and list(saved.columns) == features
            coefs[mode] = saved.to_numpy(float)
    else:
        rng = np.random.default_rng(args.seed)
        k = int(np.floor(0.8 * n))
        coefs = {"subsample": [], "bootstrap": []}
        tuning = []
        for i in range(args.repeats):
            for mode in ("subsample", "bootstrap"):
                idx = rng.choice(n, size=k if mode == "subsample" else n, replace=mode == "bootstrap")
                coef, alpha, ratio = fit_once(x[idx], age[idx], args.seed + 2 * i + (mode == "bootstrap"))
                coefs[mode].append(coef)
                tuning.append({"iteration": i + 1, "mode": mode, "alpha": alpha, "l1_ratio": ratio,
                               "n_nonzero": int(np.count_nonzero(np.abs(coef) > 1e-8))})
            if (i + 1) % 10 == 0 or i + 1 == args.repeats:
                print(f"completed {i + 1}/{args.repeats}", flush=True)
        pd.DataFrame(tuning).to_csv(args.output_dir / "l2_stability_tuning.tsv", sep="\t", index=False)

    result = tested.copy()
    for mode in ("subsample", "bootstrap"):
        mat = np.vstack(coefs[mode])
        if not args.reuse_coefficients:
            pd.DataFrame(mat, columns=features).to_csv(
                args.output_dir / f"l2_stability_{mode}_coefficients.tsv", sep="\t", index=False
            )
        result[f"{mode}_selection_frequency"] = (np.abs(mat) > 1e-8).mean(axis=0)
        result[f"{mode}_positive_frequency"] = (mat > 1e-8).mean(axis=0)
        result[f"{mode}_negative_frequency"] = (mat < -1e-8).mean(axis=0)
        result[f"{mode}_median_coefficient"] = np.median(mat, axis=0)
    result["combined_positive_frequency"] = (
        result.subsample_positive_frequency + result.bootstrap_positive_frequency
    ) / 2
    result["stable_0p9"] = (
        (result.subsample_selection_frequency >= 0.90)
        & (result.bootstrap_selection_frequency >= 0.90)
    )
    result["passes_age_fdr"] = result.age_fdr.lt(0.05)
    result["selected_final"] = result.stable_0p9 & result.passes_age_fdr
    result["min_selection_frequency"] = result[["subsample_selection_frequency",
                                                "bootstrap_selection_frequency"]].min(axis=1)
    result = result.sort_values(["selected_final", "min_selection_frequency", "age_fdr"],
                                ascending=[False, False, True])
    locked = pd.read_table(ROOT / "l2_state_stability_age_intersection_9.tsv")
    if set(result.loc[result.selected_final, "candidate_id"]) != set(locked.candidate_id):
        raise ValueError("New selection differs from the frozen nine. Check environment and inputs.")
    result.to_csv(args.output_dir / "l2_state_stability_intersection.tsv", sep="\t", index=False)
    result.loc[result.selected_final].to_csv(
        args.output_dir / "l2_state_selected_features.tsv", sep="\t", index=False
    )
    summary = {
        "n_donors": n,
        "n_testable_features": len(features),
        "n_age_fdr_features_any_direction": int(result.passes_age_fdr.sum()),
        "n_stable_features": int(result.stable_0p9.sum()),
        "n_final_features": int(result.selected_final.sum()),
        "direction_alignment": "deferred until global burden construction",
        "n_repeats_each_mode": args.repeats,
        "subsample_fraction": 0.8,
        "l1_ratios": L1_RATIOS,
        "alpha_path": "50 data-adaptive alphas per resample",
        "cv_folds": 5,
        "seed": args.seed,
    }
    (args.output_dir / "l2_state_stability_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
