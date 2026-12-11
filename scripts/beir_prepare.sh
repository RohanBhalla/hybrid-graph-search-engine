#!/bin/zsh
# Build everything one BEIR collection needs for the sweep (RQ4), one step at a time.
#   scripts/beir_prepare.sh fiqa 50 150        # name, Seismic n_postings small / large
#   scripts/beir_prepare.sh trec-covid 100 300
set -e
cd "$(dirname "$0")/.."
N=$1; SMALL=$2; LARGE=$3; B=data/beir/$N; PY=.venv/bin/python
mkdir -p index/$N runs/logs
./target/release/exact --docs $B/docs.csr --doc-ids $B/doc_ids.txt --queries $B/queries_test.csr \
  --query-ids $B/qids_test.txt --k 1000 --out runs/exact_$N.trec
$PY -c "
import ir_measures as M; from ir_measures import nDCG, RR, R
print('exact $N:', M.calc_aggregate([nDCG@10, RR@10, R@100, R@1000], list(M.read_trec_qrels('$B/qrels.test.tsv')), list(M.read_trec_run('runs/exact_$N.trec'))))"
./target/release/build_index --docs $B/docs.csr --out index/$N/invidx.bin
./target/release/build_hnsw --docs $B/docs.csr --dist dot --m 16 --efc 100 --queries $B/queries_test.csr \
  --dir index/$N --name hnsw_m16_efc100
$PY python/seismic_run.py export --set $N
for np in $SMALL $LARGE; do $PY python/seismic_run.py build --set $N --n-postings $np; done
rm -f data/seismic_docs_$N.jsonl   # temporary export, rebuilt by `export` if needed
$PY python/make_beir_config.py $N $SMALL $LARGE
