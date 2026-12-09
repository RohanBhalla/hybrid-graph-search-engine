"""Tests for the streaming subset extraction. Run: .venv/bin/python -m unittest discover python/tests"""
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import random as sprand

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csr import read_csr, write_csr  # noqa: E402
from prepare_data import kept_positions, prepare_docs  # noqa: E402


class KeptPositions(unittest.TestCase):
    def test_ranges_across_chunk(self):
        starts, ends = np.array([2, 6, 9]), np.array([4, 8, 12])
        # chunk [3, 10) keeps 3 (from [2,4)), 6, 7, 9 -> offsets from 3
        self.assertEqual(kept_positions(starts, ends, 3, 10).tolist(), [0, 3, 4, 6])

    def test_no_overlap(self):
        self.assertEqual(len(kept_positions(np.array([5]), np.array([8]), 0, 5)), 0)


class PrepareDocs(unittest.TestCase):
    def test_subset_matches_source(self):
        rng = np.random.default_rng(0)
        full = sprand(200, 30109, density=0.004, format="csr", random_state=1, dtype=np.float32)
        full.data += 0.1
        ids = sorted(rng.choice(200, 37, replace=False))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_csr(d / "full.csr", full)
            (d / "full.csr.gz").write_bytes(gzip.compress((d / "full.csr").read_bytes()))
            (d / "ids.tsv").write_text("\n".join(map(str, ids[::-1])))  # unsorted on purpose
            for chunk in (7, 1000, 1 << 24):  # tiny chunks hit every range/chunk edge case
                prepare_docs(str(d / "full.csr.gz"), d / "ids.tsv", "t", d, chunk_size=chunk, quiet=True)
                sub = read_csr(d / "docs_t.csr")
                got = [int(x) for x in (d / "doc_ids_t.txt").read_text().split()]
                self.assertEqual(got, list(ids))
                ref = full[ids]
                ref.sort_indices()
                self.assertEqual((ref != sub[:, :30109]).nnz, 0, f"chunk={chunk}")


if __name__ == "__main__":
    unittest.main()
