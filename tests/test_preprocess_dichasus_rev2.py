from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from preprocess_dichasus_rev2 import (
    count_tfrecord_records,
    normalize_global_sto,
    process_csi,
    table3_indices,
)


class Rev2PreprocessingTests(unittest.TestCase):
    def test_normalize_global_sto_removes_common_phase_slope(self) -> None:
        rng = np.random.default_rng(10)
        antenna_values = (
            rng.normal(size=(32, 1)) + 1j * rng.normal(size=(32, 1))
        ).astype(np.complex64)
        base = np.repeat(antenna_values, 64, axis=1)
        increment = np.float32(0.27)
        shifted = base * np.exp(
            1j * increment * np.arange(base.shape[1], dtype=np.float32)
        )[None, :]
        corrected, observed = normalize_global_sto(shifted)
        before = np.angle(np.sum(shifted[:, 1:] * np.conj(shifted[:, :-1])))
        after = np.angle(np.sum(corrected[:, 1:] * np.conj(corrected[:, :-1])))
        self.assertAlmostEqual(observed, float(before), places=6)
        self.assertLess(abs(float(after)), 1e-5)

    def test_count_tfrecord_records_uses_framing_without_loading_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.tfrecords"
            with path.open("wb") as handle:
                for payload in (b"abc", b"12345", b""):
                    handle.write(struct.pack("<Q", len(payload)))
                    handle.write(b"\0" * 4)
                    handle.write(payload)
                    handle.write(b"\0" * 4)
            self.assertEqual(count_tfrecord_records(path), 3)

    def test_process_csi_writes_expected_rev2_chart_input_shape(self) -> None:
        rng = np.random.default_rng(11)
        csi = rng.normal(size=(32, 1024, 2)).astype(np.float32)
        assignments = [
            [[6, 2, 16, 18], [28, 5, 10, 14]],
            [[24, 8, 22, 15], [30, 26, 21, 25]],
            [[3, 7, 1, 12], [0, 13, 31, 29]],
            [[20, 11, 9, 27], [19, 4, 23, 17]],
        ]
        offsets = {"sto": [0.0] * 32, "cpo": [0.0] * 32}
        taps, increment = process_csi(csi, offsets, assignments)
        self.assertEqual(taps.shape, (32, 13))
        self.assertEqual(taps.dtype, np.complex64)
        self.assertTrue(np.all(np.isfinite(taps)))
        self.assertTrue(np.isfinite(increment))

    def test_table3_indices_select_20851_nodes_without_train_test_split(self) -> None:
        indices = table3_indices(83_403)
        self.assertEqual(len(indices), 20_851)
        np.testing.assert_array_equal(indices[:4], np.asarray([0, 4, 8, 12]))
        self.assertEqual(int(indices[-1]), 83_400)


if __name__ == "__main__":
    unittest.main()
