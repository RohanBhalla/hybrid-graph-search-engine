"""Run a list of named settings N times on each query set, for the final timing tables.

    python python/sweep.py configs/final.toml            # then: python python/evaluate.py runs/final_*.trec
    python python/sweep.py configs/final.toml --only hybrid --sets dev --repeats 1

Python only starts the programs; all timing happens inside them (Rust `search`, or seismic_run.py
on one thread). Output per repeat i: runs/<prefix><name>_r<i>_k<k>_<set>.trec + .stats.jsonl.
Repeats are interleaved (all runs once, then all again, ...) so slow drift in machine speed
spreads over every method instead of hitting one.

Config (see configs/final.toml):
  [common]  prefix, k, repeats, sets, args (passed to every Rust run)
  [[run]]   name, and either
              args = [...]                       a Rust `search` run, or
              seismic = {np, qc, hf}             Seismic alone (seismic_run.py search)
            optionally seeds = {np, qc, hf, s}   Seismic seeds, regenerated every repeat,
                                                 passed to the Rust run as --seed-file
"""
import argparse
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import files  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "search"
PY = sys.executable
SEISMIC = [PY, str(ROOT / "python" / "seismic_run.py")]


def run(cmd: list[str], log: Path):
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {' '.join(cmd)}\n  see {log}")


def set_args(qset: str) -> list[str]:
    f = files(qset)
    return ["--queries", str(f["queries"]), "--query-ids", str(f["qids"])]


def one(cfg: dict, common: dict, qset: str, rep: int):
    k = common.get("k", 10)
    out = f"runs/{common['prefix']}{cfg['name']}_r{rep}_k{k}_{qset}"
    log = ROOT / "runs" / "logs" / f"{common['prefix']}{cfg['name']}_r{rep}_{qset}.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    if "seismic" in cfg:
        s = cfg["seismic"]
        run(SEISMIC + ["search", "--n-postings", str(s["np"]), "--set", qset, "--query-cut", str(s["qc"]),
                       "--heap-factor", str(s["hf"])], log)
        src = f"runs/seismic_np{s['np']}_qc{s['qc']}_hf{s['hf']}_k10_{qset}"
        for ext in (".trec", ".stats.jsonl"):
            shutil.move(ROOT / (src + ext), ROOT / (out + ext))
        return

    extra = []
    if "seeds" in cfg:
        s = cfg["seeds"]
        run(SEISMIC + ["seeds", "--n-postings", str(s["np"]), "--set", qset, "--query-cut", str(s["qc"]),
                       "--heap-factor", str(s["hf"]), "--seeds", str(s["s"])], log.with_suffix(".seeds.log"))
        extra = ["--seed-file", f"runs/seeds/seismic_np{s['np']}_qc{s['qc']}_hf{s['hf']}_s{s['s']}_{qset}.tsv"]
    run([str(BIN), *common.get("args", []), *set_args(qset), "--k", str(k), *cfg["args"], *extra,
         "--out", out + ".trec", "--stats", out + ".stats.jsonl"], log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--only", default="", help="only runs whose name contains this")
    ap.add_argument("--sets", default="", help="comma list, overrides the config")
    ap.add_argument("--repeats", type=int, default=0, help="overrides the config")
    a = ap.parse_args()
    conf = tomllib.loads(Path(a.config).read_text())
    common = conf["common"]
    sets = a.sets.split(",") if a.sets else common["sets"]
    repeats = a.repeats or common.get("repeats", 1)
    runs = [r for r in conf["run"] if a.only in r["name"]]
    if not BIN.exists():
        raise SystemExit("build first: cargo build --release")
    for rep in range(1, repeats + 1):
        for qset in sets:
            for cfg in runs:
                one(cfg, common, qset, rep)
                print(f"repeat {rep}/{repeats} {qset} {cfg['name']}", flush=True)


if __name__ == "__main__":
    main()
