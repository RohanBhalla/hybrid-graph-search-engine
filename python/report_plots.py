"""Figures for the report: one speed-vs-recall panel per collection, same 5 method groups and colours.

    python python/report_plots.py   # results/final_*.csv -> results/plots/report_*.png

Fig 1 report_pareto.png   recall@10 vs ms/query (log), Pareto front per group, one panel per collection
Fig 2 report_targets.png  fastest ms/query to reach 95% and 99% recall, per group and collection
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plots import pareto  # noqa: E402
from summary import GROUPS, group_of  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "plots"
PANELS = [("MS MARCO 1M, dev (1,000 q)", "final_msmarco.csv", "dev"),
          ("FiQA (648 q)", "final_fiqa.csv", "fiqa"),
          ("TREC-COVID (50 q)", "final_trec-covid.csv", "trec-covid")]
# grey first: the two baselines grey, the three seeded / fast groups in the first three palette hues
STYLE = {
    "MaxScore": dict(color="#9c9c9c", ls="--", marker="s"),
    "HNSW": dict(color="#666666", ls="-", marker="^"),
    "MaxScore seeds + graph": dict(color="#00b894", ls="-", marker="o"),
    "Seismic": dict(color="#f47230", ls="-", marker="D"),
    "Seismic seeds + graph": dict(color="#257de0", ls="-", marker="o", lw=2.4),
}
INK, QUIET, GRID = "#191919", "#666666", "#e5e5e5"


def rows(csv_name, qset):
    p = RESULTS / csv_name
    return [r for r in csv.DictReader(open(p)) if r["set"] == qset and r["ms_mean"]] if p.exists() else []


def style_axis(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=QUIET, labelsize=9)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_pareto():
    panels = [(t, rows(c, s)) for t, c, s in PANELS]
    panels = [(t, r) for t, r in panels if r]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), sharey=True)
    axes = axes if len(panels) > 1 else [axes]
    for ax, (title, rs) in zip(axes, panels):
        for g, _ in GROUPS:
            pts = [(float(r["ms_mean"]), float(r["recall10_exact"])) for r in rs if group_of(r["name"])[0] == g]
            front = [p for p in pareto(pts) if p[1] >= 0.80]
            if front:
                st = STYLE[g]
                ax.plot([p[0] for p in front], [p[1] for p in front], color=st["color"], ls=st["ls"], marker=st["marker"],
                        ms=4.5, lw=st.get("lw", 1.6), label=g)
        for t in (0.90, 0.95, 0.99):
            ax.axhline(t, color="#999999", lw=0.8, ls=":")
            ax.text(0.01, t, f"{t:.0%}", fontsize=8, color=QUIET, va="bottom",
                    transform=ax.get_yaxis_transform())
        ax.set_xscale("log")
        ax.set_ylim(0.80, 1.005)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("ms per query (log scale, 1 thread)", fontsize=9, color=QUIET)
        style_axis(ax)
    axes[0].set_ylabel("recall@10 vs exact SPLADE", fontsize=9, color=QUIET)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Seeded graph search is the fastest way to 99% recall on every collection",
                 x=0.01, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    out = OUT / "report_pareto.png"
    fig.savefig(out, dpi=170)
    print(f"wrote {out}")


def fastest(rs, group, target):
    c = [float(r["ms_mean"]) for r in rs if group_of(r["name"])[0] == group and float(r["recall10_exact"]) >= target]
    return min(c) if c else None


def fig_targets():
    panels = [(t, rows(c, s)) for t, c, s in PANELS]
    panels = [(t, r) for t, r in panels if r]
    fig, axes = plt.subplots(2, len(panels), figsize=(4.2 * len(panels), 5.6), sharex=True)
    names = [g for g, _ in GROUPS]
    for row, target in enumerate((0.95, 0.99)):
        for col, (title, rs) in enumerate(panels):
            ax = axes[row][col] if len(panels) > 1 else axes[row]
            vals = [fastest(rs, g, target) for g in names]
            for i, (g, v) in enumerate(zip(names, vals)):
                y = len(names) - 1 - i
                if v is None:
                    ax.text(0.012, y, "not reached (tested settings)", va="center", fontsize=8, color=QUIET)
                    continue
                ax.barh(y, v, color=STYLE[g]["color"], height=0.62)
                ax.text(v * 1.08, y, f"{v:.2f} ms" if v < 10 else f"{v:.1f} ms", va="center", fontsize=8, color=INK)
            ax.set_xscale("log")
            ax.set_xlim(0.01, 60)
            ax.set_ylim(-0.6, len(names) - 0.4)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(list(reversed(names)) if col == 0 else [], fontsize=9, color=INK)
            ax.set_title(f"{title}: {target:.0%} recall" if row == 0 else f"{target:.0%} recall", fontsize=10,
                         color=INK, loc="left")
            style_axis(ax)
            ax.grid(False, axis="y")
            if row == 1:
                ax.set_xlabel("fastest ms per query (log scale)", fontsize=9, color=QUIET)
    fig.suptitle("Time to reach 95% and 99% of the exact top 10", x=0.01, ha="left", fontsize=13, color=INK,
                 weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / "report_targets.png"
    fig.savefig(out, dpi=170)
    print(f"wrote {out}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_pareto()
    fig_targets()
