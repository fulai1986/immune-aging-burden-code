"""Extract the three published S5D correlations, excluding worksheet notes."""
HEADER = ("Donors", "Adjustment", "N", "df", "Pearson r", "95% CI low", "95% CI high", "Two-sided P")


def extract(sheet):
    rows = iter(sheet.values)
    if next(rows, None) != HEADER:
        raise ValueError("Expected the eight-column S5D correlation table")
    yield HEADER
    for label in (("All donors", "None"), ("All donors", "Full"), ("All 21 measured", "Full")):
        row = next(rows, ())
        if row[:2] != label or len(row) != len(HEADER):
            raise ValueError("Unexpected S5D record")
        yield row
    for row in rows:
        if any(v is not None for v in row[1:]) or (row and row[0] is not None and not isinstance(row[0], str)):
            raise ValueError("Unexpected data below S5D correlations")
