from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import NearestNeighbors

import run_adp_fused


def naive_gamma(adp: np.ndarray, timestamps: np.ndarray, threshold: float = 2.0) -> float:
    dt = np.abs(np.subtract.outer(timestamps, timestamps)).astype(np.float32)
    mask = (dt < threshold) & (dt > 0)
    ratios = adp[mask] / dt[mask]
    occurrences, edges = np.histogram(ratios, range=(0, 50), bins=1500)
    centers = edges[:-1] + np.diff(edges) / 2.0
    nonzero = np.flatnonzero(occurrences)
    first = int(nonzero[0])
    max_bin = int(np.argmax(occurrences))
    left = occurrences[first:max_bin]
    min_threshold = np.quantile(left, 0.5) if len(left) else 0
    threshold_bin = first
    for candidate in range(max_bin - 1, first - 1, -1):
        threshold_bin = candidate
        if occurrences[candidate] < min_threshold:
            break
    return float(centers[threshold_bin])


class MemorySafeDistanceTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(10)
        x = rng.uniform(0.01, 1.0, size=(8, 8)).astype(np.float32)
        self.adp = ((x + x.T) * 0.5).astype(np.float32)
        np.fill_diagonal(self.adp, 0.0)
        self.timestamps = np.arange(8, dtype=np.float32) * 0.1

    def test_blocked_gamma_matches_original(self) -> None:
        expected = naive_gamma(self.adp, self.timestamps)
        actual = run_adp_fused.scaling_factor_from_time(
            self.adp, self.timestamps, block_size=3
        )
        self.assertAlmostEqual(actual, expected, places=6)

    def test_blocked_fused_and_geodesic_match_original(self) -> None:
        gamma = 1.5
        dt = np.abs(np.subtract.outer(self.timestamps, self.timestamps)).astype(np.float32)
        expected_fused = np.minimum(self.adp, dt * gamma).astype(np.float32)
        nbrs = NearestNeighbors(n_neighbors=3, metric="precomputed").fit(expected_fused)
        graph = __import__("sklearn.neighbors", fromlist=["kneighbors_graph"]).kneighbors_graph(
            nbrs, 3, metric="precomputed", mode="distance"
        )
        expected_geo = shortest_path(graph, method="auto", directed=False).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            fused_path = Path(tmp) / "fused.npy"
            geo_path = Path(tmp) / "geodesic.npy"
            fused, geo, used = run_adp_fused.fused_geodesic(
                self.adp,
                self.timestamps,
                gamma,
                3,
                fused_path=fused_path,
                geodesic_path=geo_path,
                time_block_size=3,
                shortest_path_block_size=2,
            )
            self.assertEqual(used, 3)
            np.testing.assert_array_equal(np.asarray(fused), expected_fused)
            np.testing.assert_allclose(np.asarray(geo), expected_geo, rtol=0, atol=1e-6)
            self.assertEqual(np.load(fused_path, mmap_mode="r").dtype, np.float32)
            self.assertEqual(np.load(geo_path, mmap_mode="r").dtype, np.float32)
            del fused, geo


if __name__ == "__main__":
    unittest.main()
