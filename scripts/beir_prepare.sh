#!/bin/zsh
# This script builds everything one BEIR collection needs before we can run its experiments for RQ4
# Give it the collection name and then the small and large Seismic n_postings values
# For example we ran it with fiqa 50 150 and with trec covid 100 300
set -e
cd "$(dirname "$0")/.."
N=$1; SMALL=$2; LARGE=$3; B=data/beir/$N; PY=.venv/bin/python
# Make the folders and work out the exact top 1000 for every test query
mkdir -p index/$N runs/logs
./target/release/exact --docs $B/docs.csr --doc-ids $B/doc_ids.txt --queries $B/queries_test.csr \
  --query-ids $B/qids_test.txt --k 1000 --out runs/exact_$N.trec
# Print the exact search quality as a quick check that the encoding is right
$PY -c "
import ir_measures as M; from ir_measures import nDCG, RR, R
print('exact $N:', M.calc_aggregate([nDCG@10, RR@10, R@100, R@1000], list(M.read_trec_qrels('$B/qrels.test.tsv')), list(M.read_trec_run('runs/exact_$N.trec'))))"
# Build the inverted index and the HNSW graph
./target/release/build_index --docs $B/docs.csr --out index/$N/invidx.bin
./target/release/build_hnsw --docs $B/docs.csr --dist dot --m 16 --efc 100 --queries $B/queries_test.csr \
  --dir index/$N --name hnsw_m16_efc100
# Export the documents for Seismic and build both Seismic indexes
$PY python/seismic_run.py export --set $N
for np in $SMALL $LARGE; do $PY python/seismic_run.py build --set $N --n-postings $np; done
# Delete the temporary export since the export command can make it again if we need it
rm -f data/seismic_docs_$N.jsonl
# Write the experiment config for this collection
$PY python/make_beir_config.py $N $SMALL $LARGE
