from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from common_dichasus import load_rev2_dataset
from common_metrics import (
    METRIC_COLUMNS,
    evaluate_and_save,
    load_or_create_metric_subset,
)
from scripts.prepare_dichasus_rev2 import normalize_global_sto, process_csi_rev2


class Rev2PipelineTests(unittest.TestCase):
    def test_normalize_global_sto_removes_linear_phase_slope(self) -> None:
        rng = np.random.default_rng(42)
        n_ant, n_sub = 32, 1024
        base = (rng.standard_normal((n_ant, n_sub)) + 1j * rng.standard_normal((n_ant, n_sub))).astype(np.complex64)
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
        self.assertEqual(out.shape, (4, 2, 4, 13))
        self.assertEqual(out.dtype, np.complex64)
    def test_metric_subset_with_replacement_and_104_neighbors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            subset_path = Path(tmp) / "metric_subset_seed10.npy"
            s1 = load_or_create_metric_subset(20851, seed=10, path=subset_path)
            s2 = load_or_create_metric_subset(20851, seed=10, path=subset_path)
            self.assertEqual(s1.shape, (2085,))
            self.assertEqual(s1.dtype, np.int64)
            np.testing.assert_array_equal(s1, s2)
            # With-replacement sampling over N=20851 has birthday collisions
            self.assertLess(len(np.unique(s1)), len(s1))
            self.assertEqual(int(len(s1) * 0.05), 104)

    def test_global_sto_removal_centers_impulse_in_taps_window(self) -> None:
        # Construct an impulse at zero-delay center tap 512 (index 5 in 507:520),
        # then shift it away via a large global STO phase slope as in rev2.
        n_ant, n_sub = 32, 1024
        td = np.zeros((n_ant, n_sub), dtype=np.complex64)
        td[:, 512] = 1.0 + 0.0j
        fd = np.fft.fftshift(np.fft.fft(np.fft.fftshift(td, axes=1), axis=1), axes=1)
        slope = np.float32(0.45)
        fd_rev2 = fd * np.exp(1j * slope * np.arange(n_sub, dtype=np.float32))[None, :]
        # Undo fftshift before passing into process_csi_rev2 (which applies fftshift)
        raw_fd = np.fft.fftshift(fd_rev2, axes=1)
        csi_float = np.stack([raw_fd.real, raw_fd.imag], axis=-1).astype(np.float32)
        offsets = {"sto": [0.0] * n_ant, "cpo": [0.0] * n_ant}
        taps = process_csi_rev2(csi_float, offsets)
        self.assertEqual(taps.shape, (4, 2, 4, 13))
        power_by_tap = np.mean(np.abs(taps) ** 2, axis=(0, 1, 2))
        # Tap index 5 corresponds to absolute zero-delay tap 507 + 5 = 512
        self.assertEqual(int(np.argmax(power_by_tap)), 5)
        self.assertGreater(float(power_by_tap[5]), 0.9)

    def test_load_rev2_dataset_and_evaluate_and_save(self) -> None:
        rng = np.random.default_rng(10)
        n = 100
        h_flat = (rng.standard_normal((n, 32, 13)) + 1j * rng.standard_normal((n, 32, 13))).astype(np.complex64)
        ue_pos = rng.uniform(-5.0, 5.0, size=(n, 2)).astype(np.float64)
        timestamps = np.linspace(0.0, 4.8, n, dtype=np.float32)
        snr = rng.uniform(5.0, 20.0, size=(n, 4, 8)).astype(np.float32)
        indices = np.arange(0, n * 4, 4, dtype=np.int64)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "cache"
            cache_dir.mkdir()
            np.save(cache_dir / "H.npy", h_flat)
            np.save(cache_dir / "UE_pos.npy", ue_pos)
            np.save(cache_dir / "timestamps.npy", timestamps)
            np.save(cache_dir / "snr.npy", snr)
            np.save(cache_dir / "indices.npy", indices)

            loaded = load_rev2_dataset(cache_dir, expected_samples=n)
            self.assertEqual(loaded.h_by_array.shape, (n, 4, 8, 13))
            self.assertEqual(loaded.h_by_array_2d.shape, (n, 4, 2, 4, 13))
            np.testing.assert_array_equal(loaded.indices, indices)
            self.assertIsNotNone(loaded.snr)

            embedding = ue_pos @ np.array([[0.8, 0.2], [-0.2, 0.9]]) + np.array([1.0, -2.0])
            out_dir = tmp_path / "out"
            subset_path = tmp_path / "subset.npy"
            res = evaluate_and_save(
                method="完整测地损失",
                reference=loaded.ue_pos,
                embedding=embedding,
                out_dir=out_dir,
                seed=10,
                subset_path=subset_path,
                indices=loaded.indices,
            )

            for fname in ("embedding.npz", "result.json", "metrics.csv", "chart_raw.png", "chart_affine.png", "error_cdf.png"):
                self.assertTrue((out_dir / fname).exists(), f"missing {fname}")
                self.assertGreater((out_dir / fname).stat().st_size, 0)

            npz = np.load(out_dir / "embedding.npz")
            np.testing.assert_array_equal(npz["indices"], indices)
            self.assertEqual(npz["embedding"].shape, (n, 2))

            result_json = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
            with (out_dir / "metrics.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(tuple(rows[0].keys()), METRIC_COLUMNS)
            self.assertEqual(rows[0]["method"], "完整测地损失")
            self.assertAlmostEqual(float(rows[0]["ct"]), float(result_json["ct"]), places=10)
            self.assertAlmostEqual(float(rows[0]["p95_m"]), float(result_json["p95_m"]), places=10)

    def test_cli_scripts_compile_cleanly(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        for script in (
            "scripts/prepare_dichasus_rev2.py",
            "common_metrics.py",
            "common_dichasus.py",
            "methods/geodesic_uncertainty_loss/run_geodesic.py",
            "methods/chronochart/run_chronochart.py",
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(repo_root / script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)


@unittest.skipUnless(importlib.util.find_spec("tensorflow") is not None, "requires tensorflow")
class GeodesicAdaptiveMemoryTests(unittest.TestCase):
    @staticmethod
    def _import_geodesic_modules():
        repo_root = Path(__file__).resolve().parents[1]
        method_dir = str(repo_root / "methods" / "geodesic_uncertainty_loss")
        if method_dir not in sys.path:
            sys.path.insert(0, method_dir)
        import ChannelChartingCore  # type: ignore
        import DissimilarityMetrics  # type: ignore
        import run_geodesic  # type: ignore

        return DissimilarityMetrics, ChannelChartingCore, run_geodesic

    def test_memory_profile_adapts_to_device_ram(self) -> None:
        dm, _, _ = self._import_geodesic_modules()
        with mock.patch.object(dm, "detect_available_ram_bytes", return_value=11 * (1024**3)):
            p_large = dm.resolve_memory_profile("auto", datapoint_count=20851, total_path_count=40000)
            p_small = dm.resolve_memory_profile("auto", datapoint_count=64, total_path_count=100)
        self.assertEqual(p_large["resolved_mode"], "low_mem")
        self.assertTrue(p_large["use_memmap"])
        self.assertEqual(p_small["resolved_mode"], "full")
        self.assertFalse(p_small["use_memmap"])

        with mock.patch.object(dm, "detect_available_ram_bytes", return_value=48 * (1024**3)):
            p_workstation = dm.resolve_memory_profile("auto", datapoint_count=20851, total_path_count=40000)
        self.assertEqual(p_workstation["resolved_mode"], "full")
        self.assertFalse(p_workstation["use_memmap"])

    def test_full_and_low_mem_produce_equivalent_paths_and_train_cleanly(self) -> None:
        import tensorflow as tf

        dm, cc_core, rg = self._import_geodesic_modules()
        rng = np.random.default_rng(7)
        n = 36
        csi = (rng.standard_normal((n, 4, 2, 4, 13)) + 1j * rng.standard_normal((n, 4, 2, 4, 13))).astype(np.complex64)
        timestamps = np.arange(n, dtype=np.float64) * 0.192

        results = {}
        for mode in ("full", "low_mem"):
            np.random.seed(10)
            tf.random.set_seed(10)
            profile = dm.resolve_memory_profile(mode, datapoint_count=n, total_path_count=32, training_batches=3)
            adp_m = dm.ADPDissimilarityMetric(
                csi,
                lambda d, dt=profile["matrix_dtype"]: rg.mean_variance_from_delta_adp(d, dtype=dt),
                memory_mode=mode,
            )
            vel_m = dm.VelocityDissimilarityMetric(0.235, 0.010, True, timestamps)
            gdm = cc_core.GaussianDissimilarityModel([adp_m, vel_m], memory_mode=mode)
            gdm.generate_short_paths(total_path_count=32, realization_count=2)
            results[mode] = (adp_m, gdm)

        adp_full, gdm_full = results["full"]
        adp_low, gdm_low = results["low_mem"]
        self.assertIsInstance(adp_low.adp_distance_mean, np.memmap)
        self.assertIsInstance(gdm_low.predecessor_matrix, np.memmap)
        self.assertEqual(adp_full.adp_distance_mean.dtype, np.float64)
        self.assertEqual(adp_low.adp_distance_mean.dtype, np.float32)
        np.testing.assert_array_equal(gdm_low.predecessor_matrix, gdm_full.predecessor_matrix)
        np.testing.assert_array_equal(gdm_low.dissimilarity_matrix_choices, gdm_full.dissimilarity_matrix_choices)
        self.assertEqual(gdm_low.get_longest_shortest_path(), gdm_full.get_longest_shortest_path())

        cc = cc_core.ChannelChart(
            gdm_low,
            csi,
            timestamps,
            min_batch_size=16,
            max_batch_size=16,
            training_batches=3,
            acceleration_mean=0.0,
            acceleration_variance=0.5,
            max_pathhops=10,
            memory_mode="low_mem",
        )
        preds = cc.predict(csi)
        self.assertEqual(preds.shape, (n, 2))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all(np.isfinite(cc.history.history["loss"])))


if __name__ == "__main__":
    unittest.main()
