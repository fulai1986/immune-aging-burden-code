# Code release for the immune-aging burden manuscript

This folder contains the curated manuscript-facing code set for the active OneK1K discovery and Allen validation analysis. The code in `active_scripts/` is grouped by manuscript workflow and supports the analyses, source tables, and data-driven figure panels described in the manuscript. Large input data, intermediate matrices, virtual environments, and temporary analysis outputs are not included.

## Scope

Included:

- OneK1K composition analysis and Figure 2 source workflows.
- AUCell state/pathway burden construction and global burden assembly.
- OneK1K immune-age modeling, Random Forest SHAP interpretation, and model export.
- Allen annotation harmonization, feature reconstruction, RF transfer, SHAP comparison, CMV sensitivity, and prediction diagnostics.
- Allen RF-acceleration high/low biological characterization using final burden-feature traceability and Hallmark pseudobulk pathway readouts.
- Fully nested feature-selection sensitivity analysis, PCA burden sensitivity, and feature-set ablation.

Not included in this draft:

- Raw large data files, downloaded archives, virtual environments, and temporary AUCell chunk outputs.
- Iterative figure-preview scripts that were superseded by final manuscript panels.

## Directory layout

- `active_scripts/01_onek1k_composition/`: OneK1K age distribution, reclassification, composition summaries, and composition-age analyses.
- `active_scripts/02_burden_construction/`: AUCell input export, official AUCell scoring, state/pathway stability selection, and final burden construction.
- `active_scripts/03_modeling/`: final immune-age model training, model export, RF SHAP interpretation, and internal/external performance comparison.
- `active_scripts/04_allen_validation/`: Allen annotation harmonization, burden reconstruction, RF transfer, SHAP comparison, CMV sensitivity, and calibration diagnostics.
- `active_scripts/05_allen_biological_characterization/`: Allen RF-defined acceleration groups, final burden-feature traceability, Hallmark pseudobulk pathway analysis, and Figure 6 source workflows.
- `active_scripts/06_sensitivity_and_supplements/`: fully nested sensitivity analysis, PCA burden sensitivity, and feature-set ablation.

## Expected execution context

Most scripts were developed to run from the project root:

```bash
cd /path/to/aging_project
export AGING_PROJECT_DIR=/path/to/aging_project
```

Additional paths can be supplied by exporting the variables listed in `config.example.env`. Scripts that require original h5ad files read `ONEK1K_H5AD` and `ALLEN_PSEUDOBULK_H5AD`; scripts that only consume staged project tables generally require only `AGING_PROJECT_DIR`.

The present folder is a curated code archive and reproducibility scaffold. Some final manuscript schematics and compound-layout artwork, including the Figure 1 overview workflow and schematic panels within Figures 4 and 6, were finalized as manuscript artwork; the analytical code supports the underlying data analyses and plotted data panels. A formal public release should still pin exact package versions and provide a top-level workflow runner if full re-execution is required.

## Active manuscript outputs

The curated code corresponds to the active manuscript sequence:

- Main figures: Figure 1 through Figure 6.
- Supplementary figures: Figure S1 through Figure S7.
- Supplementary tables: Table S1 through Table S13.

The active manuscript code set is limited to the analyses supporting the current main and supplementary figure/table sequence. Conceptual workflow graphics are documented in the manuscript but are not treated as computational analyses.

## Remaining cleanup before archival deposition

1. Replace hard-coded local paths with a project configuration file.
2. Add a small `config.example.yml` describing input/output locations.
3. Add exact package versions from the final analysis environment.
4. Add checksum or accession documentation for externally downloaded data.
5. Add a top-level run script or Snakemake/Makefile workflow if full re-execution is required by the target journal.
