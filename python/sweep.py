"""Run the Rust search programs over the settings in configs/sweeps.toml.

Python only starts the programs. All timing happens inside Rust.
Each run writes runs/<name>.trec and runs/<name>.stats.jsonl.
"""
import subprocess
import tomllib
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release"


def runs(config: dict):
    """Yield (name, args) for every setting combination of every method."""
    for method, grid in config["methods"].items():
        keys = list(grid)
        for values in product(*(grid[k] for k in keys)):
            params = dict(zip(keys, values))
            name = method + "_" + "_".join(f"{k}{v}" for k, v in params.items())
            args = ["--method", method] + [x for k, v in params.items() for x in (f"--{k}", str(v))]
            yield name, args


def main():
    config = tomllib.loads((ROOT / "configs" / "sweeps.toml").read_text())
    for name, args in runs(config):
        out = ROOT / "runs" / name
        cmd = [str(BIN / "search"), *args, "--out", f"{out}.trec", "--stats", f"{out}.stats.jsonl"]
        print(" ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
