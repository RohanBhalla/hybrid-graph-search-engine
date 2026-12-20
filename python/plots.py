# This file plots recall against query time with one line for each family of methods
# A point that is higher and further left is better
#
# A run's family is the first part of its name after the prefix, so final_hybrid_t3_s10 belongs to hybrid
# Each family is drawn as its Pareto front, which is the fastest run for every recall level
# Dashed lines mark the 90% and 95% recall targets
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import files

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


# Keep only the points that no other point beats on both speed and recall
# The points come back sorted from fastest to slowest
def pareto(points):
    front, best = [], -1.0
    for ms, rec in sorted(points):
        if rec > best:
            front.append((ms, rec))
            best = rec
    return front


def main():
    # Pick the query set and an optional name prefix so we only plot some of the runs
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev")
    ap.add_argument("--prefix", default="", help="only runs whose name starts with this")
    ap.add_argument("--csv", default=str(RESULTS / "metrics.csv"))
    a = ap.parse_args()

    # Collect the time and recall of every matching run under its family name
    fams = defaultdict(list)
    for r in csv.DictReader(open(a.csv)):
        if r["set"] != a.set or not r["name"].startswith(a.prefix) or not r["ms_mean"]:
            continue
        fam = r["name"][len(a.prefix):].split("_")[0]
        fams[fam].append((float(r["ms_mean"]), float(r["recall10_exact"])))

    # Draw one line per family and add the target lines
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for fam, pts in sorted(fams.items()):
        front = pareto(pts)
        ax.plot([p[0] for p in front], [p[1] for p in front], marker="o", ms=4, label=fam)
    for t in (0.90, 0.95):
        ax.axhline(t, ls="--", lw=0.8, color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("ms / query (log scale, 1 thread)")
    ax.set_ylabel("recall@10 vs exact SPLADE")
    coll = files(a.set)["collection"]
    ax.set_title(f"Speed vs recall, {'MS MARCO 1M' if coll == 'msmarco' else 'BEIR ' + coll}, {a.set}")
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    ax.legend(fontsize=8)
    # Save the chart into results/plots with a name built from the prefix and the query set
    out_dir = RESULTS / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"recall_vs_ms_{a.prefix.rstrip('_') or 'all'}_{a.set}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
