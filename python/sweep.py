# This file runs a list of named settings several times on each query set to make the final timing tables
# Give it a config file such as configs/final toml and then score the runs with evaluate py
# You can also limit it to some settings, some query sets or fewer repeats
#
# Python only starts the programs and all the timing happens inside them
# That means either the Rust search program or seismic_run py, both on one thread
# Each repeat writes a run file and a stats file into the runs folder
# The repeats are interleaved, so every setting runs once and then they all run again
# This way any slow change in the laptop's speed is spread over every method instead of hitting only one
#
# The config has a common part and a list of runs
# The common part has the name prefix, k, the number of repeats, the query sets and the arguments for every Rust run
# Each run has a name and then either Rust search arguments or a seismic part for Seismic on its own
# A run can also have a seeds part, which makes fresh Seismic seeds every repeat and passes them to the Rust run
import argparse
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import files

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "search"
PY = sys.executable
SEISMIC = [PY, str(ROOT / "python" / "seismic_run.py")]


# Run a command, save its output to a log file and stop everything if it fails
def run(cmd: list[str], log: Path):
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"FAILED ({r.returncode}): {' '.join(cmd)}\n  see {log}")


# The arguments that point the search program at a query set
def set_args(qset: str) -> list[str]:
    f = files(qset)
    return ["--queries", str(f["queries"]), "--query-ids", str(f["qids"])]


# Run one setting once on one query set
def one(cfg: dict, common: dict, qset: str, rep: int):
    k = common.get("k", 10)
    out = f"runs/{common['prefix']}{cfg['name']}_r{rep}_k{k}_{qset}"
    log = ROOT / "runs" / "logs" / f"{common['prefix']}{cfg['name']}_r{rep}_{qset}.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    # Seismic on its own runs through the Python script and then we rename its files
    if "seismic" in cfg:
        s = cfg["seismic"]
        run(SEISMIC + ["search", "--n-postings", str(s["np"]), "--set", qset, "--query-cut", str(s["qc"]),
                       "--heap-factor", str(s["hf"])], log)
        src = f"runs/seismic_np{s['np']}_qc{s['qc']}_hf{s['hf']}_k10_{qset}"
        for ext in (".trec", ".stats.jsonl"):
            shutil.move(ROOT / (src + ext), ROOT / (out + ext))
        return

    # When the setting uses Seismic seeds we make them first and pass the file to the Rust run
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
    # Run every setting once per repeat so the repeats are interleaved
    for rep in range(1, repeats + 1):
        for qset in sets:
            for cfg in runs:
                one(cfg, common, qset, rep)
                print(f"repeat {rep}/{repeats} {qset} {cfg['name']}", flush=True)


if __name__ == "__main__":
    main()
