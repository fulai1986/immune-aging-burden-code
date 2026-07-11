import os
from pathlib import Path
import shutil

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


ROOT = Path(os.environ.get("AGING_PROJECT_DIR", Path.cwd()))
ANALYSIS = ROOT / "incremental_value_analysis"
MANUSCRIPT = ROOT / "manuscript"

FIG_SRC_PNG = ANALYSIS / "figures" / "core_ablation_sensitivity_analysis.png"
FIG_SRC_PDF = ANALYSIS / "figures" / "core_ablation_sensitivity_analysis.pdf"
FIG_DST_PNG = MANUSCRIPT / "figures" / "Figure_S7.png"
FIG_DST_PDF = MANUSCRIPT / "figures" / "Figure_S7.pdf"

TABLE_DIR = MANUSCRIPT / "tables" / "Table_S12"
PERF_SRC = ANALYSIS / "tables" / "core_ablation_rf_performance.tsv"
COMP_SRC = ANALYSIS / "tables" / "core_ablation_key_comparisons.tsv"

TABLE_TSV = TABLE_DIR / "Table_S12_combined_single_sheet.tsv"
TABLE_XLSX = TABLE_DIR / "Table_S12_combined_single_sheet.xlsx"


def fmt_float(value, digits=3):
    if pd.isna(value):
        return ""
    return round(float(value), digits)


def build_table_rows():
    perf = pd.read_csv(PERF_SRC, sep="\t")
    comp = pd.read_csv(COMP_SRC, sep="\t")

    section_a = perf.copy()
    section_a = section_a[
        [
            "cohort_label",
            "feature_set_label",
            "n_features",
            "pearson_r",
            "r2",
            "mae",
            "rmse",
            "calibration_slope",
        ]
    ]
    section_a.columns = [
        "Cohort",
        "Feature set",
        "Features, n",
        "Pearson r",
        "R2",
        "MAE, years",
        "RMSE, years",
        "Calibration slope",
    ]
    for col in ["Pearson r", "R2", "Calibration slope"]:
        section_a[col] = section_a[col].map(lambda x: fmt_float(x, 3))
    for col in ["MAE, years", "RMSE, years"]:
        section_a[col] = section_a[col].map(lambda x: fmt_float(x, 2))

    section_b = comp.copy()
    section_b = section_b[
        [
            "cohort",
            "comparison",
            "full_11_r2",
            "comparator_r2",
            "delta_r2",
            "full_11_mae",
            "comparator_mae",
            "delta_mae_years",
            "full_11_pearson_r",
            "comparator_pearson_r",
        ]
    ]
    section_b.columns = [
        "Cohort",
        "Comparison",
        "Full 11 R2",
        "Comparator R2",
        "Delta R2",
        "Full 11 MAE, years",
        "Comparator MAE, years",
        "Delta MAE, years",
        "Full 11 Pearson r",
        "Comparator Pearson r",
    ]
    for col in [
        "Full 11 R2",
        "Comparator R2",
        "Delta R2",
        "Full 11 Pearson r",
        "Comparator Pearson r",
    ]:
        section_b[col] = section_b[col].map(lambda x: fmt_float(x, 3))
    for col in ["Full 11 MAE, years", "Comparator MAE, years", "Delta MAE, years"]:
        section_b[col] = section_b[col].map(lambda x: fmt_float(x, 2))

    rows = []
    rows.append(["Table S12. Feature-set ablation analysis of RF immune-age prediction"])
    rows.append([])
    rows.append(["A. Random Forest performance by feature set"])
    rows.append(section_a.columns.tolist())
    rows.extend(section_a.values.tolist())
    rows.append([])
    rows.append([])
    rows.append(["B. Incremental performance of the full 11-feature framework"])
    rows.append(section_b.columns.tolist())
    rows.extend(section_b.values.tolist())
    rows.append([])
    rows.append(["Notes"])
    rows.append(
        [
            "The ablation analysis compares RF immune-age prediction using naive CD8 loss alone, the five composition features, and the full 11-feature framework."
        ]
    )
    rows.append(
        [
            "OneK1K values are based on internal repeated cross-validation; Allen values are based on external transfer of models trained in OneK1K without refitting in Allen."
        ]
    )
    rows.append(
        [
            "Delta R2 and Delta MAE are calculated as full 11 features minus comparator. Negative Delta MAE indicates lower prediction error for the full 11-feature framework."
        ]
    )
    rows.append(
        [
            "In Allen, composition-only features slightly outperformed the full 11-feature model for chronological-age prediction, indicating that composition remodeling carried much of the most transferable age-prediction signal."
        ]
    )
    return rows


def write_tsv(rows):
    max_cols = max(len(row) for row in rows)
    padded = [row + [""] * (max_cols - len(row)) for row in rows]
    pd.DataFrame(padded).to_csv(TABLE_TSV, sep="\t", index=False, header=False)


def write_xlsx(rows):
    wb = Workbook()
    ws = wb.active
    ws.title = "Table S12"

    for r_idx, row in enumerate(rows, 1):
        for c_idx, value in enumerate(row, 1):
            ws.cell(r_idx, c_idx, value)

    title_fill = PatternFill("solid", fgColor="FFFFFF")
    section_fill = PatternFill("solid", fgColor="1F4E78")
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    note_fill = PatternFill("solid", fgColor="EAF2F8")
    thin = Side(style="thin", color="D9E2F3")
    border = Border(top=thin, bottom=thin, left=thin, right=thin)

    for row in ws.iter_rows():
        for cell in row:
            cell.font = Font(name="宋体", size=11, color="000000")
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            cell.border = border

    max_col = max(len(row) for row in rows)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
    ws["A1"].font = Font(name="宋体", size=14, bold=True, color="000000")
    ws["A1"].fill = title_fill
    ws["A1"].alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 28

    section_rows = []
    header_rows = []
    note_rows = []
    for idx, row in enumerate(rows, 1):
        if row and isinstance(row[0], str) and row[0].startswith(("A. ", "B. ")):
            section_rows.append(idx)
        if row and row[0] == "Notes":
            note_rows.append(idx)

    for sr in section_rows:
        ws.merge_cells(start_row=sr, start_column=1, end_row=sr, end_column=max_col)
        cell = ws.cell(sr, 1)
        cell.fill = section_fill
        cell.font = Font(name="宋体", size=11, bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.row_dimensions[sr].height = 24
        header_rows.append(sr + 1)

    for hr in header_rows:
        for col in range(1, max_col + 1):
            cell = ws.cell(hr, col)
            cell.fill = header_fill
            cell.font = Font(name="宋体", size=11, bold=True, color="000000")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[hr].height = 30

    for nr in note_rows:
        ws.merge_cells(start_row=nr, start_column=1, end_row=nr, end_column=max_col)
        cell = ws.cell(nr, 1)
        cell.fill = section_fill
        cell.font = Font(name="宋体", size=11, bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.row_dimensions[nr].height = 24

    for r_idx in range(1, ws.max_row + 1):
        first = ws.cell(r_idx, 1).value
        if isinstance(first, str) and r_idx not in section_rows and r_idx not in note_rows and first:
            if r_idx > 1 and not any(r_idx == hr for hr in header_rows):
                if first.startswith(("The ablation", "OneK1K values", "Delta R2", "In Allen")):
                    ws.merge_cells(start_row=r_idx, start_column=1, end_row=r_idx, end_column=max_col)
                    ws.cell(r_idx, 1).fill = note_fill
                    ws.row_dimensions[r_idx].height = 42

    widths = {
        1: 20,
        2: 46,
        3: 14,
        4: 14,
        5: 14,
        6: 16,
        7: 16,
        8: 18,
        9: 18,
        10: 20,
    }
    for col in range(1, max_col + 1):
        ws.column_dimensions[get_column_letter(col)].width = widths.get(col, 14)

    ws.freeze_panes = "A4"
    ws.sheet_view.showGridLines = False
    wb.save(TABLE_XLSX)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIG_SRC_PNG, FIG_DST_PNG)
    shutil.copy2(FIG_SRC_PDF, FIG_DST_PDF)

    rows = build_table_rows()
    write_tsv(rows)
    write_xlsx(rows)

    print(f"Wrote {FIG_DST_PNG}")
    print(f"Wrote {FIG_DST_PDF}")
    print(f"Wrote {TABLE_TSV}")
    print(f"Wrote {TABLE_XLSX}")


if __name__ == "__main__":
    main()
