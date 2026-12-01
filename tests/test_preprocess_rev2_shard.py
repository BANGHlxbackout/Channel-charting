from __future__ import annotations

import unittest

import numpy as np

from preprocess_rev2_shard import normalize_global_sto, process_csi_rev2


class PreprocessRev2ShardTests(unittest.TestCase):
    def test_normalize_global_sto_removes_linear_phase_slope(self) -> None:
        rng = np.random.default_rng(42)
        n_ant, n_sub = 32, 1024
        base = (rng.standard_normal((n_ant, n_sub)) + 1j * rng.standard_normal((n_ant, n_sub))).astype(np.complex64)
        # Make base zero-mean phase slope by centering its delay
        slope = np.float32(0.37)
        shifted = base * np.exp(1j * slope * np.arange(n_sub, dtype=np.float32))[None, :]
        recovered = normalize_global_sto(shifted)
        residual_angle = np.angle(np.sum(recovered[:, 1:] * np.conj(recovered[:, :-1])))
        self.assertAlmostEqual(float(residual_angle), 0.0, places=4)

    def test_process_csi_rev2_output_shape_and_dtype(self) -> None:
        rng = np.random.default_rng(7)
        csi_float = rng.standard_normal((32, 1024, 2)).astype(np.float32)
        offsets = {"sto": np.zeros(32, dtype=np.float32).tolist(), "cpo": np.zeros(32, dtype=np.float32).tolist()}
        out = process_csi_rev2(csi_float, offsets)
        self.assertEqual(out.shape, (4, 8, 13))
        self.assertEqual(out.dtype, np.complex64)


if __name__ == "__main__":
    unittest.main()
