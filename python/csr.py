# This file reads and writes the sparse vector files from the Big ANN 2023 competition
# Each file starts with three numbers for the rows, the columns and the count of non zero values
# After that it stores the row offsets, then the word ids, then the word weights
import numpy as np
from scipy.sparse import csr_matrix


# Read a sparse vector file into a scipy matrix with one row per document or query
def read_csr(path: str) -> csr_matrix:
    with open(path, "rb") as f:
        nrow, ncol, nnz = np.fromfile(f, dtype="<i8", count=3)
        indptr = np.fromfile(f, dtype="<i8", count=nrow + 1)
        indices = np.fromfile(f, dtype="<i4", count=nnz)
        data = np.fromfile(f, dtype="<f4", count=nnz)
    return csr_matrix((data, indices, indptr), shape=(nrow, ncol))


# Write a scipy matrix back out in the same file layout
def write_csr(path: str, m: csr_matrix) -> None:
    m = m.tocsr()
    m.sort_indices()
    with open(path, "wb") as f:
        np.array([m.shape[0], m.shape[1], m.nnz], dtype="<i8").tofile(f)
        m.indptr.astype("<i8").tofile(f)
        m.indices.astype("<i4").tofile(f)
        m.data.astype("<f4").tofile(f)


# Keep only the rows we ask for and keep them in the order we asked
def subset_rows(m: csr_matrix, rows) -> csr_matrix:
    return m[np.asarray(rows)]
