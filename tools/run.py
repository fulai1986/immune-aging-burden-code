"""Run a single staged source in its expected working directory."""
import csv
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
if len(sys.argv) < 3:
    sys.exit("Usage: python tools/run.py WORK SCRIPT_NAME [arguments...]")
with (root / "sources.tsv").open() as fh:
    scripts = {Path(r["source"]).name: r["workspace_path"] for r in csv.DictReader(fh, delimiter="\t")}
name = sys.argv[2]
if name not in scripts or not name.endswith((".R", ".py")):
    sys.exit("Choose a source filename from sources.tsv")
path = Path(sys.argv[1]).resolve() / scripts[name]
if not path.is_file():
    sys.exit("Stage this release first")
exe = sys.executable if path.suffix == ".py" else "Rscript"
os.environ.setdefault("RETICULATE_PYTHON", sys.executable)
os.environ.setdefault("MPLBACKEND", "Agg")
sys.exit(subprocess.call([exe, str(path), *sys.argv[3:]], cwd=path.parent))
