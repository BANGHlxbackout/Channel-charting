from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from common_metrics import (
    empirical_cdf,
    localization_error_summary,
    localization_errors,
    plot_localization_error_cdf,
)


class CommonMetricsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.4, 0.7]],
            dtype=np.float64,
        )
        self.embedding = np.array(
            [[0.0, 0.0], [1.2, 0.1], [-0.1, 0.9], [1.0, 1.3], [0.5, 0.6]],
            dtype=np.float64,
        )

    def test_localization_summary_includes_drms(self) -> None:
        errors = localization_errors(self.reference, self.embedding)
        summary = localization_error_summary(self.reference, self.embedding)
        self.assertEqual(
            list(summary),
            ["mean_m", "drms_m", "median_m", "p90_m", "p95_m", "max_m"],
        )
        self.assertAlmostEqual(summary["drms_m"], float(np.sqrt(np.mean(errors ** 2))))

    def test_empirical_cdf_is_exact_and_monotonic(self) -> None:
        values, probabilities = empirical_cdf(np.array([2.0, 1.0, 3.0, 2.0]))
        np.testing.assert_array_equal(values, [1.0, 2.0, 2.0, 3.0])
        np.testing.assert_allclose(probabilities, [0.25, 0.5, 0.75, 1.0])

    def test_plot_localization_error_cdf_compares_methods(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cdf.png"
            errors = plot_localization_error_cdf(
                path,
                self.reference,
                {"method-a": self.embedding, "method-b": self.reference.copy()},
            )
            self.assertEqual(list(errors), ["method-a", "method-b"])
            self.assertEqual(errors["method-a"].shape, (len(self.reference),))
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)

    def test_empirical_cdf_rejects_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            empirical_cdf(np.array([]))


if __name__ == "__main__":
    unittest.main()
