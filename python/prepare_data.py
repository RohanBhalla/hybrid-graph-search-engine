"""Build the 1M MS MARCO subset from the Big-ANN vectors.

TODO
- download Big-ANN 2023 sparse-track base vectors (8.8M SPLADE docs)
- pick 1M rows that include every judged passage for TREC DL 2019/2020 + dev
- write data/docs_1m.csr and data/doc_ids_1m.txt (one MS MARCO passage id per line)
"""
