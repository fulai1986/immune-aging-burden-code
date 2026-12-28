"""Stage and validate aggregate results from the companion archive."""
import argparse
import csv
import gzip
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path, help="directory containing INDEX.tsv")
parser.add_argument("work", type=Path, help="new directory outside the repository")
args = parser.parse_args()
def rows(file):
    with file.open(encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))
catalog = {r["code"]: r for r in rows(root / "tables.tsv") if r["code"] not in {"S6K", "S8F"}}
index = rows(args.archive / "INDEX.tsv")
if len(index) != 52 or [r["code"] for r in index] != list(catalog):
    sys.exit("Expected the 52 aggregate tables in release order.")
verified = []
for row in index:
    entry = catalog[row["code"]]
    if any(row[k] != v for k,v in entry.items()):
        sys.exit("Catalog mismatch for " + row["code"])
    file = args.archive / entry["file"]
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != row["sha256"]:
        sys.exit("Checksum mismatch for " + row["code"])
    with (gzip.open if file.suffix == ".gz" else open)(file, "rt", encoding="utf8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        if "donor_id" in header or len(header) != int(entry["columns"]) or sum(1 for _ in reader) != int(entry["rows"]):
            sys.exit("Unexpected data shape for " + row["code"])
    verified.append((file,entry["file"],digest))
subprocess.run([sys.executable,str(root/"tools/workspace.py"),str(args.work)],check=True)
aging = args.work/"project/aging"
with (aging/"TABLE_MANIFEST.tsv").open("x",newline="") as f:
    writer = csv.writer(f,delimiter="\t")
    writer.writerow(["file","sha256"])
    for src,name,digest in verified:
        (aging/name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src,aging/name)
        writer.writerow([name,digest])
print("52 aggregate tables verified and staged. Individual-level runs require separate inputs.")
