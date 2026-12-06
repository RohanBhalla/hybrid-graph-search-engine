"""Encode queries (and BEIR passages) with the same SPLADE model as Big-ANN.

TODO
- confirm which SPLADE checkpoint and vocabulary Big-ANN used
- encode TREC DL 2019/2020 + dev queries -> data/queries_<set>.csr + data/qids_<set>.txt
- encode BEIR TREC-COVID and FiQA corpora (needs a GPU)
"""
