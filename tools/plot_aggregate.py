"""Render panels using only summary statistics. No training or donor files."""
from pathlib import Path
import subprocess
import sys
if len(sys.argv)!=2:
    sys.exit("Usage: python tools/plot_aggregate.py WORK")
for command in ["plot_Fig2D.py","plot_upset.py","shared_nonstate_22genes_plot.py --panel 5B",
                "shared_nonstate_22genes_plot.py --panel S4A","plot_Fig5C.py",
                "plot_Fig6A_6E_S7AB.py --aggregate-only","plot_Fig6FG.py","plot_FigS6A.py","plot_FigS6B.py"]:
    print(command,flush=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name("run.py")),sys.argv[1],*command.split()],check=True)
