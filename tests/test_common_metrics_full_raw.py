from __future__ import annotations

import unittest

import numpy as np
from sklearn.manifold import trustworthiness

from common_metrics import _chunked_kruskal_stress, _chunked_trustworthiness, kruskal_stress


class FullRawMetricTests(unittest.TestCase):
    def test_chunked_trustworthiness_matches_sklearn(self):
        rng = np.random.default_rng(10)
        reference = rng.normal(size=(80, 2))
        embedding = rng.normal(size=(80, 2))
        expected = trustworthiness(reference, embedding, n_neighbors=4)
        observed = _chunked_trustworthiness(
            reference, embedding, n_neighbors=4, chunk_size=17
        )
        self.assertAlmostEqual(observed, expected, places=12)

    def test_chunked_kruskal_matches_dense(self):
        rng = np.random.default_rng(11)
        reference = rng.normal(size=(60, 2))
        embedding = rng.normal(size=(60, 2))
        expected = kruskal_stress(reference, embedding)
        observed = _chunked_kruskal_stress(reference, embedding, chunk_size=13)
        self.assertAlmostEqual(observed, expected, places=12)


if __name__ == "__main__":
    unittest.main()
