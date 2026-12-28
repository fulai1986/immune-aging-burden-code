"""Verify the release and optional staged V4 supplementary inputs."""
from pathlib import Path
import csv
import hashlib
import re
import sys

root = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


sources = read(root / "sources.tsv")
tables = read(root / "tables.tsv")
check(len(tables) == len({r["code"] for r in tables}) == 54, "table catalog")
for field in ("source", "workspace_path"):
    check(len({r[field] for r in sources}) == len(sources), field)
check(len({Path(r["source"]).name for r in sources}) == len(sources), "ambiguous filename")
for row in sources:
    path = root / row["source"]
    text = path.read_text(encoding="utf8")
    check(not re.search(r"/Users/|/home/|/var/folders/|\.codex/|PRIVATE KEY-----", text), path)
    if path.suffix == ".py":
        compile(text, str(path), "exec")
checksums = root / "SHA256SUMS"
if checksums.exists():
    for line in checksums.read_text().splitlines():
        digest, filename = line.split("  ", 1)
        check(hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest, filename)
print("Source catalog and integrity checks passed")
if len(sys.argv) == 1:
    sys.exit()
aging = Path(sys.argv[1]) / "project/aging"
files = {r["code"]: aging / r["file"] for r in tables}
hashes = read(aging / "TABLE_MANIFEST.tsv")
check(len(hashes) == 54, "expected 54 data sheets")
check({r["file"] for r in hashes} == {r["file"] for r in tables}, "manifest coverage")
for r in hashes:
    check(hashlib.sha256((aging / r["file"]).read_bytes()).hexdigest() == r["sha256"], r["file"])
id2 = read(files["S7F"])
check(len(id2) == 2 and len(id2[0]) == 23 and not {"age_reference", "sex_reference", "pool_reference"}.intersection(id2[0]), "S7F schema")
s4 = {r["candidate_id"]: r for r in read(files["S4"])}
refs = {r["feature"]: int(r["age_direction"]) for r in read(files["S8G"])}
locked = read(root / "src/06_transfer/allen_state_9_locked_definition.tsv")
members = read(root / "src/06_transfer/state_9_gene_membership.tsv")
check(len(s4) == 72 and len(refs) == 21 and len(locked) == 9, "feature counts")
check({r["candidate_id"] for r in locked} == {k for k,v in s4.items() if v["retained_final"].lower()=="true"}, "state selection")
for row in locked:
    k = row["candidate_id"]
    check(refs[k] == {"increase": 1, "decrease": -1}[row["oneK1K_age_direction"]], k)
    check({r["gene_symbol"] for r in members if r["feature"] == k} ==
          set(re.split("[;, ]+", s4[k]["genes"])), k)
check(len(read(files["S6K"])) == 981, "paired predictions")
check({int(r["features"]) for r in read(files["S6J"])} == {17,21}, "sensitivity")
profiles = read(files["S8F"])
check(len(profiles) == len({r["donor_id"] for r in profiles}) == 234, "Allen donors")
eligible = [r for r in profiles if r["included_age_40_89"].lower() == "true"]
check(len(eligible) == 225 and all(r["depthmatched_Combined_predicted_age"] for r in eligible), "Allen predictions")
check([sum(r["cmv"] == group for r in eligible) for group in ("Negative", "Positive")] == [96, 127], "Allen CMV status")
prediction = read(files["S8E"])
check(len(prediction) == 2 and all(r["model"] == "Combined" for r in prediction), "S8E combined model")
for r, cohort, n, metrics in zip(prediction, ["OneK1K", "Allen"], [859, 225],
        [(.579, .331, 7.40, 9.42), (.587, .324, 9.32, 10.93)], strict=True):
    check(r["dataset"].startswith(cohort) and int(r["n"]) == n, cohort)
    check(tuple(round(float(r[k]), d) for k, d in
                [("pearson_r", 3), ("r2", 3), ("mae", 2), ("rmse", 2)]) == metrics,
          cohort + " prediction metrics")
hits = read(files["S7D"])
check(len(hits) == 352 and len({r["gene_id"] for r in hits}) == 326, "Figure 5A")
for flag, count in [("shown_in_Fig5B", 13), ("shown_in_FigS4A", 22)]:
    check(len({r["gene_id"] for r in hits if r[flag].lower() == "true"}) == count, flag)
print("54 extracted tables, state genes, directions and model identities checked")
from math import isclose
from s5d import HEADER
rows = read(files["S5D"])
expected = [
    ("All donors", "None", 981, 979, .296, .238, .352, 2.54e-21),
    ("All donors", "Full", 981, 902, .177, .113, .240, 7.97e-8),
    ("All 21 measured", "Full", 435, 360, .112, .009, .213, .032716152390503704),
]
check(len(rows) == len(expected) and tuple(rows[0]) == HEADER, "S5D schema")
for r, (group, label, n, df, corr, lo, hi, p) in zip(rows, expected):
    check((r["Donors"], r["Adjustment"]) == (group, label), "S5D label")
    check(int(r["N"]) == n and int(r["df"]) == df, "S5D design")
    check(tuple(round(float(r[k]), 3) for k in HEADER[4:7]) == (corr, lo, hi), "S5D r and CI")
    check(isclose(float(r["Two-sided P"]), p, rel_tol=.002), "S5D P")
print("S5D correlations checked")
