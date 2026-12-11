"""

Reproduce the whole project (run from final_project/).

  python run_pipeline.py                 # uses cached BART scores in results/ if present
  python run_pipeline.py --fresh-bart    # recompute BART scores (~2.5 h on a 2-core CPU)

Steps: prepare, BART on the 300 labelled reviews (2 wordings), development selection, held-out
test, repeat-label agreement, BART on the stratified corpus sample, regressions and error
analysis, diagnostics, figures, LaTeX values and unit tests. The raw CSV is downloaded from the
public mirror if it is missing.

"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

OUT = Path("results")

def run(*args):
    print("\n$ python", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cap", type=int, default=1500, help="BART corpus sample size per park")
    p.add_argument("--fresh-bart", action="store_true", help="delete cached BART scores first")
    p.add_argument("--latex", action="store_true", help="also compile report/summary.pdf with pdflatex")
    a = p.parse_args()
    run("-m", "src.prepare")
    if a.fresh_bart:
        for f in OUT.glob("bart_*.csv"):
            f.unlink()
    for w in (0, 1):
        run("-m", "src.infer", "--annotation", "all", "--wording", str(w), "--batch", "4",
            "--output", str(OUT / f"bart_annotation_w{w}.csv"))
    run("-m", "src.evaluate", "freeze")
    run("-m", "src.evaluate", "test")
    run("-m", "src.evaluate", "repeat")
    w = int(json.loads((OUT / "frozen_settings.json").read_text())["best_by_family"]["bart"]["wording"])
    run("-m", "src.infer", "--cap", str(a.cap), "--wording", str(w), "--batch", "4",
        "--output", str(OUT / f"bart_corpus_w{w}.csv"))
    run("-m", "src.rating_baseline")
    run("-m", "src.analysis")
    if a.fresh_bart or not (OUT / "diagnostics" / "sanity_check.csv").exists():
        run("-m", "src.diagnostics", "sanity")   
        # bf16 check loads BART; skipped when cached
    for what in ("simulate", "rulefp", "labelcheck"):
        run("-m", "src.diagnostics", what)
    run("-m", "src.figures")
    run("-m", "src.report_values")
    run("-m", "unittest", "discover", "-s", "tests")
    if a.latex:
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "summary.tex"], cwd="report", check=True,
                           stdout=subprocess.DEVNULL)
        print("report/summary.pdf rebuilt")

if __name__ == "__main__":
    main()
