# This file tests whether each method's quality is really different from exact SPLADE
# It uses a paired t test over the queries and saves the results as results/significance csv
# Give it the first repeat of each run you want to test
#
# We use nDCG at 10 on TREC DL and BEIR since they have graded labels, and MRR at 10 on the MS MARCO dev set
# Quality is the same in every timing repeat, so one repeat per setting is enough
import csv
import re
import sys
from pathlib import Path

import ir_measures as M
from ir_measures import RR, nDCG
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import NAME, RUNS, RESULTS
from paths import files


# Score every query of a run on one measure and give back a score for each query id
def per_query(measure, qrels, run_path) -> dict:
    return {m.query_id: m.value for m in M.iter_calc([measure], qrels, M.read_trec_run(str(run_path)))}


def main(paths):
    rows, cache = [], {}
    for p in sorted(paths):
        m = NAME.match(p.name[: -len(".trec")])
        if not m:
            continue
        qset = m["set"]
        measure = (RR(rel=1) @ 10) if qset == "dev" else nDCG @ 10
        # Load the labels and the exact scores once per query set and reuse them
        if qset not in cache:
            qrels = list(M.read_trec_qrels(str(files(qset)["qrels"])))
            cache[qset] = (qrels, per_query(measure, qrels, RUNS / f"exact_{qset}.trec"))
        qrels, ex = cache[qset]
        got = per_query(measure, qrels, p)
        # Line the queries up so each exact score is paired with the method's score for the same query
        # A query the method returned nothing for counts as zero
        qs = sorted(ex)
        a, b = [ex[q] for q in qs], [got.get(q, 0.0) for q in qs]
        t = ttest_rel(b, a)
        diff = sum(b) / len(b) - sum(a) / len(a)
        # When both lists are exactly the same the test gives no p value, so we write it as 1
        rows.append({"name": m["name"], "set": qset, "measure": str(measure), "queries": len(qs),
                     "exact": f"{sum(a) / len(a):.4f}", "method": f"{sum(b) / len(b):.4f}", "diff": f"{diff:+.4f}",
                     "p": "1.0000" if t.pvalue != t.pvalue else f"{t.pvalue:.4f}"})
    out = RESULTS / "significance.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Print the tests where the difference was significant
    sig = [r for r in rows if float(r["p"]) < 0.05]
    print(f"wrote {out}: {len(rows)} tests, {len(sig)} with p < 0.05")
    for r in sig:
        print(f"  {r['name']} {r['set']}: {r['diff']} (p {r['p']})")


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]])
