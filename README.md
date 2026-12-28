# Immune aging burden and immune age acceleration

Analysis and figure code for the immune aging study (V4). OneK1K is the discovery and internal prediction cohort. Allen is the external validation cohort. All primary inferential units are donors.

The primary model contains **12 composition features and 9 cell-state features**. The reduced model excludes the four CD8 TEM state features and is used only for sensitivity analysis. The external combined-model result uses a single depth-matched Allen input and frozen OneK1K parameters.

[Workflow and required inputs](WORKFLOW.md) · [Table and panel index](tables.tsv) · [Source inventory](sources.tsv)

## Start here

See [Release guide](RELEASE.md) for the companion aggregate archive, figure-only installation, donor-input requirements and test scope. [Seed references](seeds.tsv) and [R environment inventory](R-versions.txt) document the available settings. The commands below use the separate supplementary workbooks.

Use Python 3.12 in a virtual environment. Run commands from the repository root. Use a fresh working directory outside the repository. The source templates are staged automatically so that relative imports and input paths resolve.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/check.py
Rscript --vanilla tools/check_r.R --packages
```

For the following figures, only the Python plotting dependencies and the nine manuscript workbooks are needed. Place the original files named `Table S1.xlsx` through `Table S9.xlsx` in a separate directory. Set the paths below to your local directories.

```bash
WORK="$PWD/../immune-aging-work"
BOOKS="$PWD/../supplementary-tables"
python tools/workspace.py "$WORK" --tables "$BOOKS"
python tools/check.py "$WORK"
python tools/run.py "$WORK" plot_Fig2D.py
python tools/run.py "$WORK" plot_upset.py
python tools/run.py "$WORK" shared_nonstate_22genes_plot.py --panel 5B
python tools/run.py "$WORK" shared_nonstate_22genes_plot.py --panel S4A
python tools/run.py "$WORK" plot_Fig5C.py
python tools/run.py "$WORK" plot_Fig6A_6E_S7AB.py
python tools/run.py "$WORK" plot_Fig6FG.py
python tools/run.py "$WORK" plot_FigS5.py
python tools/run.py "$WORK" plot_FigS6A.py
python tools/run.py "$WORK" plot_FigS6B.py
```

Find outputs under the staged script directories listed in `sources.tsv`. For S5 look in `project/aging/revision_2026-12-17/03_figures/FigS5`. To list all exported graphics run `find "$WORK" -name '*.pdf'`. Staging without `--tables` prepares code only. The extractor reads 54 data sheets, omits workbook indexes, preserves sheet order and writes tabular values. Excel formatting and the original compressed file bytes are not reconstructed.

## Figure 5 and Figure S4A

Table S7D supplies the 352 significant gene–subtype pairs for Figure 5A. The shared-gene panels show 13 selected genes in Figure 5B and all 22 shared genes in Figure S4A. Figure 5C uses Table S7C. Figure 5D requires two additional donor and prediction files described in [the workflow](WORKFLOW.md#figure-5d). The 23 columns in Table S7F provide the summary estimates.

## Figure 3G–H and Table S5D

S5D reports unadjusted and fully adjusted correlations for 981 donors and a fully adjusted sensitivity analysis for the 435 donors with all 21 features measured. Figure 3H shows adjusted residuals with a linear fit and a 95% confidence band. Individual points require the two donor files described in [the workflow](WORKFLOW.md#burden-correlations). After staging and obtaining these inputs, run the following commands.

```bash
python tools/run.py "$WORK" analyze_burden_correlations.py
python tools/run.py "$WORK" plot_Fig3G.py
python tools/run.py "$WORK" plot_Fig3H.py
```

## Guide to the code

| Module | Scope | Tables |
|---|---|---|
| 01_composition | Cohort summaries, lineage and subtype proportions, selection | S1–S3 |
| 02_state | AUCell, donor aggregation, age models, stability and burden | S3–S5 |
| 03_prediction | Internal model comparison, XGBoost, TreeSHAP, IAA and residuals | S6A–I |
| 04_expression | Pseudobulk, high versus low IAA, continuous IAA and Hallmark analysis | S7A–H |
| 05_mapping | Allen annotation, marker profiles and cross-cohort comparison | S8A–B |
| 06_transfer | Reference transformations, age-matched training, depth matching and frozen prediction | S8C–G |
| 07_CMV | CMV models, CD8 TEM expression and enrichment | S9A–K |
| 08_sensitivity | Reduced 17-feature model and paired comparisons | S6J–L, S7I–L, S9L–M |
| 09_figures | Revised panel renderers, including Fig. 2D and Fig. 3F–H | See tables.tsv |

## Reproduction scope

This release contains scripts and non-individual reference definitions. Obtain workbooks, raw inputs and restricted metadata separately. Keep generated workspaces private. No raw cells, donor tables, fitted models, supplementary workbooks or manuscript files are distributed here.

The table-only examples and additional renderers using existing checkpoints were tested locally. The complete raw-data workflow has not been rerun for this distribution. Some stages require upstream annotations, checkpoints or published tables. Final page assembly, schematic artwork and spreadsheet styling are outside the scope of the scripts. See [workflow notes](WORKFLOW.md) before interpreting a regenerated panel.

The dated paths in the staged workspace preserve dependencies between scripts. The upload contains a single selected set of sources. The upstream hashes in `sources.tsv` identify the source files before path changes, extraction of individual panels and input adaptations. `SHA256SUMS` covers the distributed files.
