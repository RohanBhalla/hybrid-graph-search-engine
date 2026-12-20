# This file writes the experiment config for one BEIR collection into the configs folder
# It uses the same settings as the final MS MARCO config but tries a few more of them
# We do this because the best settings can shift from one collection to another
# Every setting is run 3 times for timing
#
# Run it with the collection name and then the small and large Seismic n_postings values
# For example the FiQA config was made with fiqa 50 150
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name, small, large = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = f"data/beir/{name}"
runs = []
# Add one Rust search setting with its name and the arguments to pass to the search program
add = lambda n, *a: runs.append(f'[[run]]\nname = "{n}"\nargs = [{", ".join(chr(34) + x + chr(34) for x in a)}]\n')

# MaxScore with all query words and then with only the top 30, 20 and 10 words
add("maxscore_full", "--method", "maxscore")
for t in (30, 20, 10):
    add(f"maxscore_t{t}", "--method", "maxscore", "--query-terms", str(t))
# Plain HNSW with a range of search widths
for ef in (20, 40, 80, 160, 320, 640):
    add(f"hnsw_ef{ef}", "--method", "hnsw", "--ef", str(ef))
# The hybrid with MaxScore seeds and an HNSW walk
for t, s, ef in [(3, 10, 20), (3, 100, 10), (5, 100, 20), (5, 100, 40), (5, 100, 80)]:
    add(f"mshybrid_t{t}_s{s}_ef{ef}", "--method", "hybrid", "--seed-terms", str(t), "--seeds", str(s), "--ef", str(ef))
# The hybrid with MaxScore seeds and the adaptive LADR walk
for t, s, c in [(3, 100, 10), (5, 100, 20), (5, 200, 40)]:
    add(f"msladr_t{t}_s{s}_c{c}", "--method", "ladr-ada", "--seed-terms", str(t), "--seeds", str(s), "--depth", str(c))
# The two control tests which are seeds with no graph and a graph walk with random seeds
add("msrerank_t5_s100", "--method", "rerank", "--seed-terms", "5", "--seeds", "100")
add("randhybrid_s100_ef160", "--method", "hybrid", "--seed-mode", "random", "--seeds", "100", "--ef", "160")
# Seismic on its own with the small and large index
for np_, qc, hf in [(small, 3, 1.0), (small, 6, 0.9), (small, 10, 0.8), (large, 4, 0.9), (large, 6, 0.8), (large, 10, 0.7), (large, 15, 0.6), (large, 20, 0.5)]:
    runs.append(f'[[run]]\nname = "seismic_np{np_}_qc{qc}_hf{hf}"\nseismic = {{ np = {np_}, qc = {qc}, hf = {hf} }}\n')
# The hybrid with Seismic seeds, using either the LADR walk, the HNSW walk or no graph at all
for meth, extra, np_, qc, hf, s in [("szladr", ("--method", "ladr-ada", "--depth", "10"), small, 3, 1.0, 10),
                               ("szladr", ("--method", "ladr-ada", "--depth", "10"), small, 4, 1.0, 30),
                               ("szladr", ("--method", "ladr-ada", "--depth", "20"), small, 6, 0.9, 30),
                               ("szladr", ("--method", "ladr-ada", "--depth", "20"), large, 6, 0.8, 30),
                               ("szladr", ("--method", "ladr-ada", "--depth", "40"), large, 10, 0.7, 30),
                               ("szhybrid", ("--method", "hybrid", "--ef", "10"), small, 3, 1.0, 10),
                               ("szhybrid", ("--method", "hybrid", "--ef", "20"), small, 6, 0.9, 30),
                               ("szhybrid", ("--method", "hybrid", "--ef", "20"), large, 6, 0.8, 30),
                               ("szrerank", ("--method", "rerank"), small, 6, 0.9, 30)]:
    # The last argument is the depth for LADR or the width for HNSW and it goes at the end of the name
    tail = extra[-1] if meth != "szrerank" else ""
    nm = f"{meth}_np{np_}_q{qc}_s{s}" + (f"_{'c' if 'ladr' in meth else 'ef'}{tail}" if tail else "")
    args = ", ".join(f'"{x}"' for x in extra)
    runs.append(f'[[run]]\nname = "{nm}"\nargs = [{args}]\nseeds = {{ np = {np_}, qc = {qc}, hf = {hf}, s = {s} }}\n')

# The common part at the top of the config that every setting shares
head = f'''# The BEIR {name.replace("-", " ")} experiments for RQ4, written by make_beir_config py
# Run it with sweep py and then score the runs with evaluate py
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
