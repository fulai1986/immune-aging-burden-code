"""Stage source templates in a fresh workspace and optionally unpack Table S1-S9."""
import argparse
from s5d import extract
import csv
import gzip
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    with (ROOT / name).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def unpack(folder, aging):
    from openpyxl import load_workbook

    catalog = records("tables.tsv")
    hashes = []
    for number in range(1, 10):
        prefix = f"S{number}"
        book = load_workbook(folder / f"Table {prefix}.xlsx", read_only=True, data_only=True)
        entries = [row for row in catalog if row["code"].startswith(prefix)]
        if book.sheetnames != ["Index"] + [row["name"] for row in entries]:
            raise ValueError(f"Unexpected worksheets in {prefix}")
        for row in entries:
            dest = aging / row["file"]
            dest.parent.mkdir(exist_ok=True, parents=True)
            opener = gzip.open if dest.suffix == ".gz" else open
            sheet = book[row["name"]]
            sheet.reset_dimensions()
            width = int(row["columns"])
            count = 0
            with opener(dest, "xt", encoding="utf8", newline="") as out:
                writer = csv.writer(out, delimiter="\t", lineterminator="\n")
                for values in (extract(sheet) if row["code"] == "S5D" else sheet.values):
                    if len(values) > width or (not count and len(values) != width):
                        raise ValueError(row["code"] + " column mismatch")
                    writer.writerow(list(values) + [None] * (width - len(values)))
                    count += 1
            if count != int(row["rows"]) + 1:
                raise ValueError(row["code"] + " row mismatch")
            hashes.append((row["file"], hashlib.sha256(dest.read_bytes()).hexdigest()))
        book.close()
        print(prefix, len(entries), "sheets", flush=True)
    with (aging / "TABLE_MANIFEST.tsv").open("x") as out:
        csv.writer(out, delimiter="\t").writerows([("file", "sha256")] + hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--tables", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if work.is_relative_to(ROOT) or re.search(r"""['"\\$\x00-\x1f]""", str(work)):
        parser.error("Use a new directory outside this repository with a simple path.")
    work.mkdir(parents=True, exist_ok=False)
    for entry in records("sources.tsv"):
        dest = work / entry["workspace_path"]
        dest.parent.mkdir(exist_ok=True, parents=True)
        text = (ROOT / entry["source"]).read_text(encoding="utf8")
        text = text.replace("__WORK__", str(work))
        if dest.suffix == ".py":
            compile(text, str(dest), "exec")
        with dest.open("x", encoding="utf8") as out:
            out.write(text)
    if args.tables:
        unpack(args.tables, work / "project/aging")
    print("Workspace ready", work)


if __name__ == "__main__":
    main()
