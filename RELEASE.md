# V4 release guide

This snapshot accompanies “A single-cell immune aging burden framework integrating PBMC composition and cell-state remodeling”. The GitHub source folder and the code folder of the companion archive contain the same files. The deposit includes aggregate results under aggregate/. It can be used offline after installing the plotting dependencies.

## Route 1 — Aggregate data only

From the extracted immune-aging-burden-code directory, use Python 3.12 for staging. Create a fresh environment, then run the following commands. The example assumes the companion archive has been extracted and aggregate/ is next to the code directory. Each staging run needs a new work path.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-figures.txt
python tools/check.py
WORK="$PWD/../aggregate-run"
python tools/aggregate.py ../aggregate "$WORK"
python tools/plot_aggregate.py "$WORK"
find "$WORK" -name '*.pdf'
```

The loader verifies 52 table checksums, dimensions and catalog entries. The plotting command runs nine calls for Fig. 2D, 5A–C, 6E–G, S4A, S6A–B and S7A–B. The combined Fig. 6 renderer accepts --aggregate-only to skip the donor scatterplots in Fig. 6A. For one panel use, for example, `python tools/run.py "$WORK" plot_Fig6FG.py`. The printed source names map to staged paths via sources.tsv. Some scripts use Arial and may substitute fonts. The data represent statistical results, not digitized image coordinates.

## Route 2 — Manuscript supplements

Use the README workflow with the nine original V4 workbooks in a separate folder. This includes S6K and S8F, which contain donor records and are omitted from the aggregate archive. Use a separate workspace for this route. The full 54-sheet workspace check in tools/check.py is specific to this route. S6K provides paired predictions and IAA, but does not contain the complete OneK1K predictor matrix. S8F includes 234 records, with 225 in the shared age range and 223 of those with known CMV status.

## Route 3 — Rebuilding from upstream inputs

See WORKFLOW.md for required checkpoints, directories, exclusions, and sequencing. Data sources are [OneK1K](https://cellxgene.cziscience.com/collections/dde06e0f-ab3b-46be-96a2-a8082383c4a1) and [Allen](https://cellxgene.cziscience.com/collections/60a2676d-9f37-46cc-9b02-c7370a53be9c). Use the versions in Supplementary Methods. Use the original providers’ access and sharing terms. The full pipeline assumes additional files, including annotations, donor covariates, and gene sets. No claims of a complete raw-data rerun are made.

| Needed output | Required upstream files or steps |
|---|---|
| OneK1K donor matrix | train_age_predictors_12composition_9state.py writes model_input.tsv under onek/results/aucell_l2/age_prediction_12composition_9state/. It contains donor_id, age, sex, pool and 21 predictors. |
| Fig. 3G–H | OneK1K steps 1–4, including the burden and residual files, then analyze_burden_correlations.py and the two renderers. See WORKFLOW.md for the exact paths. |
| Fig. 5D | Continuous pseudobulk counts, sample manifest, gene annotation and both tested gene lists feed plot_ID2_continuous_IAA.R. Use its two plot tables with S7F and plot_Fig5D.py. |
| Fig. 6B | Use the 859-person onek_5fold_oof_predictions.tsv from run_external_validation.py with S8E and S8F. The full-age S6K predictions cannot replace these. |
| Fig. S5 | Stage S6K and other published sheets via Route 2. |

## Verification and interpretation

The analysis scripts retain the original seed settings. See seeds.tsv for source line references. The R inventory lists the local verification environment, not a historical lockfile. Python version constraints for the analyses are in requirements.txt. The original AUCell build was not recorded. Model artifacts named in S6D are generated outputs. No fitted models, participant-level files or raw matrices are included. Cell-level sampling for marker visualization does not replace donor-level inference. The 17-feature sensitivity analysis still includes naive CD8 T-cell abundance.

The workbook and aggregate staging checks use Python 3.12. Plot tests used Python 3.9.6 with numpy 2.0.2, pandas 2.3.3, scipy 1.13.1, matplotlib 3.9.4, Pillow 11.3.0 and statsmodels 0.14.6. R parsing checks syntax, not analytical execution. Supplemental workbooks, upstream checkpoints and manuscript images are outside this code snapshot.

SingleR 2.12.0 was loaded from a separate R library during verification. Make the package visible to Rscript (for example, via R_LIBS) before running annotation.
