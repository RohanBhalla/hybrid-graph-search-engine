"""Write configs/beir_<name>.toml: the MS MARCO final grid (configs/final.toml) on a BEIR collection,
widened a little, since good settings can shift with the collection. 3 repeats (D10 timing rules).

    python python/make_beir_config.py fiqa 50 150      # name, Seismic n_postings small and large
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name, small, large = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = f"data/beir/{name}"
runs = []
add = lambda n, *a: runs.append(f'[[run]]\nname = "{n}"\nargs = [{", ".join(chr(34) + x + chr(34) for x in a)}]\n')
add("maxscore_full", "--method", "maxscore")
for t in (30, 20, 10):
    add(f"maxscore_t{t}", "--method", "maxscore", "--query-terms", str(t))
for ef in (20, 40, 80, 160, 320, 640):
    add(f"hnsw_ef{ef}", "--method", "hnsw", "--ef", str(ef))
for t, s, ef in [(3, 10, 20), (3, 100, 10), (5, 100, 20), (5, 100, 40), (5, 100, 80)]:
    add(f"mshybrid_t{t}_s{s}_ef{ef}", "--method", "hybrid", "--seed-terms", str(t), "--seeds", str(s), "--ef", str(ef))
for t, s, c in [(3, 100, 10), (5, 100, 20), (5, 200, 40)]:
    add(f"msladr_t{t}_s{s}_c{c}", "--method", "ladr-ada", "--seed-terms", str(t), "--seeds", str(s), "--depth", str(c))
add("msrerank_t5_s100", "--method", "rerank", "--seed-terms", "5", "--seeds", "100")
add("randhybrid_s100_ef160", "--method", "hybrid", "--seed-mode", "random", "--seeds", "100", "--ef", "160")
for np_, qc, hf in [(small, 3, 1.0), (small, 6, 0.9), (small, 10, 0.8), (large, 4, 0.9), (large, 6, 0.8), (large, 10, 0.7), (large, 15, 0.6), (large, 20, 0.5)]:
    runs.append(f'[[run]]\nname = "seismic_np{np_}_qc{qc}_hf{hf}"\nseismic = {{ np = {np_}, qc = {qc}, hf = {hf} }}\n')
for meth, extra, np_, qc, hf, s in [("szladr", ("--method", "ladr-ada", "--depth", "10"), small, 3, 1.0, 10),
                               ("szladr", ("--method", "ladr-ada", "--depth", "10"), small, 4, 1.0, 30),
                               ("szladr", ("--method", "ladr-ada", "--depth", "20"), small, 6, 0.9, 30),
                               ("szladr", ("--method", "ladr-ada", "--depth", "20"), large, 6, 0.8, 30),
                               ("szladr", ("--method", "ladr-ada", "--depth", "40"), large, 10, 0.7, 30),
                               ("szhybrid", ("--method", "hybrid", "--ef", "10"), small, 3, 1.0, 10),
                               ("szhybrid", ("--method", "hybrid", "--ef", "20"), small, 6, 0.9, 30),
                               ("szhybrid", ("--method", "hybrid", "--ef", "20"), large, 6, 0.8, 30),
                               ("szrerank", ("--method", "rerank"), small, 6, 0.9, 30)]:
    tail = extra[-1] if meth != "szrerank" else ""
    nm = f"{meth}_np{np_}_q{qc}_s{s}" + (f"_{'c' if 'ladr' in meth else 'ef'}{tail}" if tail else "")
    args = ", ".join(f'"{x}"' for x in extra)
    runs.append(f'[[run]]\nname = "{nm}"\nargs = [{args}]\nseeds = {{ np = {np_}, qc = {qc}, hf = {hf}, s = {s} }}\n')

head = f'''# BEIR {name} (RQ4), written by python/make_beir_config.py. See python/sweep.py.
#   python python/sweep.py configs/beir_{name}.toml && python python/evaluate.py runs/b_*_{name}.trec
[common]
prefix = "b_"
k = 10
repeats = 3
sets = ["{name}"]
args = ["--docs", "{d}/docs.csr", "--graph-dir", "index/{name}", "--graph", "hnsw_m16_efc100",
        "--index", "index/{name}/invidx.bin", "--doc-ids", "{d}/doc_ids.txt",
        "--scorer", "dense", "--visited", "stamp"]

'''
out = ROOT / "configs" / f"beir_{name}.toml"
out.write_text(head + "\n".join(runs))
print(f"wrote {out}: {len(runs)} settings")
