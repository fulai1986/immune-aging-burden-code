# V4 workflow

Use the filenames in the first column of [sources.tsv](sources.tsv) with the launcher. For example, after staging, define the following shell function.

```bash
run_aging_script() { python tools/run.py "$WORK" "$@"; }
```

The launcher sets the working directory to the staged script's parent and sets RETICULATE_PYTHON to the active interpreter unless supplied. Use a Unix-like environment. Keep assertions enabled. R 4.5.3, muscat 1.24, edgeR 4.8.2 and fgsea 1.36.2 are recorded for the expression workflow. Use the package inventory from `tools/check_r.R --packages` to check your installation. The original AUCell build and a complete environment lock are unavailable. The Python pins are required for train17.py. Other dependency versions and fonts can affect output.

## Inputs

All paths below refer to the newly staged workspace. The workbook route is described in the README. Do not add donor inputs to this repository.

| Input | Location or schema |
|---|---|
| OneK1K | project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad. Preserve the original X, obs, var and embedding order. |
| Donor metadata | project/onek1k_vte_data/immune_aging/donor_metadata.tsv with donor_id, age, age_group and n_cells. Also project/aging/tables/donor_metadata.tsv with donor_id and total_cells. Use the original denominators. |
| Allen | project/aging/revision_2026-10-14/02_analysis/scphase_immune_aging_2026-10-26/CD8_T/allen_external/raw/cellxgene_mirror/imm-of-aging_all_cells.cellxgene.h5ad. Preserve raw counts and row order. |
| Allen annotations | See the mapping section below. inputs/allen_age.tsv needs donor_id, sample_id, age_label, age and sex. inputs/allen_pool.tsv needs donor_id and pool. |
| Gene sets | Provide MSigDB_Hallmark_2020.enrichr.gmt under onek/results/muscat_state_vs_composition/step04_cd4_naive_hallmark/. Other frozen gene definitions and column mappings are staged from src. |
| Published tables | Staged under project/aging/supplementary_data. These support plotting, CMV metadata, comparison checks and sensitivity analyses. |

## OneK1K

1. Run analyze_19_subtypes.py, analyze_19_subtypes.R, analyze_5_lineages.R and select_composition_features.R in order. The 24 screened features yield 12 retained composition features. Module 01 contains age, UMAP, redundancy and individual feature renderers. Fig. 2D uses S2.
2. Run run_full_l2_aucell.py with its default 20,000-cell chunks. It calls the R helper. Then run aggregate_full_l2_aucell.py, fit_l2_age_associations.py and step04_l2_stability_selection.py. The 72 candidate definitions and eligibility metadata are fixed inputs. Eligibility requires 20 cells per donor and subtype and 50 eligible donors per subtype. The 53 tested pairs use donor-level models with age per decade, sex, pool and log10 cell count. Both selection frequencies must reach 0.90 and age FDR must be below 0.05. A disagreement with the frozen nine stops the selection script. Run analyze_l2_state_redundancy.py for the correlation diagnostics.
3. Run train_age_predictors_12composition_9state.py before build_global_burden_12composition_9state.py because training exports model_input.tsv and feature_manifest.tsv. Run add_xgboost_age_predictor_12composition_9state.py after the first training script. Missing predictors use training-fold medians. Burden averaging uses available direction-aligned scores. S4 module signs and S5A burden directions serve different purposes. For transfer, use S8G directions and the frozen gene order.
4. Run explain_age_xgboost_treeshap.py and plot_xgboost_immune_age_acceleration.py. The primary comparison uses five age- and sex-stratified folds in 981 donors. Pool-held-out results are a sensitivity check. Feature screening preceded cross-validation, so the performance estimates are conditional on the selected features. Run prepare_burden_residuals.py, plot_iaa_stratified_burden_residual_quadrants.py, plot_iaa_high_low_composition_state_residual_quadrants_combined.py and iaa_demographics.py in this order. plot_Fig3F.py needs donor_global_burden.tsv and S5C. plot_FigS3C.py needs the demographic exports.
5. For extreme IAA groups run step02_build_pseudobulk.py, step02_export_sce.R, step03_muscat_pbds.R and recompute_fdr.R. The manifest adapter joins counts to the two extreme groups and requires at least 20 cells and 30 eligible donors per group for a subtype. It checks 3,712 donor-subtype samples across 14 subtypes. Use the globin-excluded global correction for downstream reporting. The 36 state genes are separately marked for reporting. Run run_hallmark_gsea.R and extract_leading_edge.py for enrichment. For continuous IAA run build_pseudobulk.py, run_edger_ql_continuous_iaa.R and summarize_continuous.py. Both expression models adjust for age, sex and pool. Keep the continuous workflow's own gene filtering and correction order.

See [Figure 5D](#figure-5d) for the adjusted ID2 plot.

## Allen

```bash
MAP="$WORK/project/aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09"
FINE="$MAP/singler_after_seurat_broad_l2_19_2026-11-12"
FEATURES="$FINE/02_allen_feature_construction"
```

1. The practical entry point is the audited per-cell mapping at `$FINE/complete_per_cell_singleR_fine_v2.tsv.gz`. For fine mapping from upstream broad annotations, supply `$MAP/complete_per_cell_mapping.tsv.gz` with row_index, donor_id, broad_label, broad_score and fine_label. Stage 01_stage_reference.py, 04_stage_allen.py and 01_prepare.py in that order using the launcher. Run 02_train_lineage.R once per T, B, NK and Monocyte label. Then run `run_aging_script 03_map_fine.R 0 1` and 04_audit_full_v2.py. The upstream Seurat script run_full_broad.R takes the absolute MAP directory and additionally requires reference_cells.tsv and reference_cells_by_genes.npz under broad_pilot_cap10. Its chunk outputs require upstream consolidation into the mapping checkpoint. This preprocessing is not automated. Run 05_compare_onek1k_consistency.py and 08_marker_dotplots.py for mapping diagnostics. Marker samples are descriptive only.
2. Run build_readiness_audit.py, build_features.py, build_onek_composition_12_reference.py and prepare_state_9_transfer.py. The external feature definitions directly use the frozen nine, shared gene maps and depth targets. Run the following calls before transfer_locked_burdens.py. The 17,613-gene shared rank universe is specific to transfer.
   
```bash
run_aging_script score_state_9_AUCell.R onek "$FEATURES"
run_aging_script score_state_9_AUCell.R allen "$FEATURES"
```

3. Run run_external_validation.py to fit the age-matched OneK1K models and save imputation parameters and out-of-fold predictions. Its original-depth predictions are intermediate controls. Next run extract_matched.py, score_matched.R, analyze_matched.py and predict_frozen.py. Use the depth-matched combined predictions for Fig. 6B. The age range is 40–89 years with 859 OneK1K donors and 225 Allen donors. One Allen donor lacks pool information, leaving 224 for adjusted age associations and 223 with known CMV and complete covariates. Use build_onek_donor_counts.py and analyze_composition_age.R for composition age effects.
4. Run analyze_CMV.py, state_age_and_CMV.py and composition_adjusted_CMV.py. The state-effect adapter uses S8C for the OneK1K effects and S9B for unchanged composition coefficients, then models the matched Allen state inputs. Age and CMV have separate 21-feature BH families. Use plot_Fig6C.py, plot_Fig6D.py and plot_FigS7C.py after analyze_CMV.py. The table-only renderer for 6A, 6E and S7A–B uses published estimates. S7A is a new layout using S8C.
5. For Allen CD8 TEM pseudobulk run prepare.py, fit_edgeR.R and fit.R. The last script adds the cell-count sensitivity analysis. Run run_dual_cohort_gsea.R after both cohorts' expression results exist. Fig. 6F–G uses S9G and S9I.

## Reduced-model sensitivity

Run train17.py after the main models, then compute.R after the continuous pseudobulk counts, then compare.py. The reduced model reuses the same folds and removes the four CD8 TEM states. The two model fits share donors. Use S6J–L and S7I–L for paired results and S9L–M for the fixed-gene comparison. plot_FigS5.py reads the published paired results without refitting.

The archived sensitivity calculation used a local optimized edgeR 4.8.2 build. The optional fast_build.py recipe expects the matching upstream source tarball in its staged directory and a working R build toolchain. It checks the archive hash and installs under local_lib. Set R_LIBS to that directory for the optimized run. validate.R takes a run label and compares through separately saved outputs on a 123-gene subset only. Do not reuse checkpoints between environments. Numerical equivalence of the complete optimized and standard runs has not been established.

## Burden correlations

After step 4 of the OneK1K workflow, use these two files under `$WORK/onek/results/aucell_l2/global_burden_12composition_9state/`.

- `donor_global_burden.tsv` from `build_global_burden_12composition_9state.py` supplies feature scores, covariates and global residuals.
- `iaa_stratified_composition_state_residual_quadrants_donors.tsv` from `plot_iaa_stratified_burden_residual_quadrants.py` supplies both residuals for all 981 donors. The analysis matches donor IDs and uses all IAA groups.

Run the three commands in the README. The first script estimates Pearson correlations for unadjusted scores, age-adjusted residuals and fully adjusted residuals. The full model includes an intercept, age, sex, categorical pool and log10 total PBMC count. The 435 complete donors have all 21 features measured. Models are refitted in this subset. The primary scores average available direction-aligned features without imputation.

Outputs are relative to `$WORK/project/aging/revision_2026-12-22/`. The analysis writes `results.tsv` and `D_burden_correlations.tsv` under `02_analysis/OneK1K_burden_correlation/`. The plotting scripts read the first file and save Fig3G and Fig3H under `03_figures/burden_panels/`. Existing matching results.tsv can be used directly with the two donor files to render the panels.

S5D has three rows and eight columns. The first two rows report the unadjusted and fully adjusted correlations for all 981 donors. The third reports the fully adjusted partial correlation for 435 donors with all 21 features measured. Both residual models are refitted within this subset without imputation (design rank 74, residual correlation df 360). Figure 3G–H uses only the full cohort. The workbook reader excludes footnotes. The analysis export uses the same headings and order. Additional sensitivity checks remain in results.tsv. Figure 3H shows the partial regression line with a pointwise 95% confidence band for the fitted mean (902 residual degrees of freedom). Color indicates the global burden residual. Dashed lines mark zero. Figure 4E–F reports profiles within the extreme IAA groups.

## Figure 5D

Stage the workbooks as shown in the README. Place the two intermediate files generated by `plot_ID2_continuous_IAA.R` under `$WORK/project/aging/revision_2026-11-30/02_analysis/continuous_iaa_all_donors/continuous_IAA_concordance/ID2_case_study/`.

- `ID2_donor_level_plot_data.tsv` contains the adjusted donor responses.
- `ID2_model_prediction_data.tsv` contains the adjusted fitted curves and approximate 95% confidence bands.

Run `python tools/run.py "$WORK" plot_Fig5D.py`. The renderer checks donor counts and slopes against S7F. The upstream R scripts also support older checkpoint files with reference covariates. These fields are internal to that workflow and are excluded from S7F.

## Validation cohorts

The combined 21-feature XGBoost model uses 981 donors for the full OneK1K internal assessment. For the age-restricted comparison, five-fold predictions in 859 OneK1K donors and frozen predictions in 225 Allen donors are reported separately in S8E. Pearson r and predictive R² are distinct metrics. The Allen burden regressions use 224 donors with complete covariates. CMV comparisons use 223 donors with known serostatus.
