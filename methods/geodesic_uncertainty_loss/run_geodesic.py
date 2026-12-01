"""Headless CLI runner for Uncertainty-Aware Geodesic Loss Channel Charting (Asilomar 2024).

Replaces manual Jupyter notebook execution (`1_AllAntennas.ipynb` and `ablation-study`
variants) with reproducible seeding, Drive/disk artifact saving, and unified
`common_metrics` benchmark evaluation.
"""
from __future__ import annotations

import argparse
import gc
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
METHOD_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(METHOD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_dichasus import load_rev2_dataset  # noqa: E402
from common_metrics import evaluate_and_save, write_json  # noqa: E402

VARIANT_SPECS = {
    "full": {
        "method_name": "完整测地损失",
        "uncertainty": True,
        "acceleration_weight": 1e-4,
        "realization_count": 8,
        "max_hoplength": 20.0,
        "min_hoplength": 0.1,
        "max_pathhops": 100,
    },
    "geodesic_only": {
        "method_name": "仅测地损失",
        "uncertainty": False,
        "acceleration_weight": 0.0,
        "realization_count": 1,
        "max_hoplength": 1500.0,
        "min_hoplength": 7.0,
        "max_pathhops": 50,
    },
    "geodesic_acc": {
        "method_name": "测地＋加速度",
        "uncertainty": False,
        "acceleration_weight": 1e-4,
        "realization_count": 1,
        "max_hoplength": 1500.0,
        "min_hoplength": 7.0,
        "max_pathhops": 100,
    },
    "geodesic_unc": {
        "method_name": "测地＋不确定性",
        "uncertainty": True,
        "acceleration_weight": 0.0,
        "realization_count": 8,
        "max_hoplength": 20.0,
        "min_hoplength": 0.1,
        "max_pathhops": 100,
    },
}


def mean_variance_from_delta_adp(
    delta_adp: np.ndarray,
    *,
    dtype: np.dtype = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw ADP dissimilarity to calibrated meter-scale mean and variance."""
    np_dtype = np.dtype(dtype).type
    delta = np.asarray(delta_adp, dtype=np_dtype)
    inf_val = np_dtype(np.inf)
    zero_val = np_dtype(0.0)
    mean = np.where(
        delta == zero_val,
        zero_val,
        np.where(delta > np_dtype(18.0), inf_val, delta * np_dtype(0.0028) + np_dtype(0.0024)),
    ).astype(np_dtype, copy=False)
    variance = np.where(
        delta == zero_val,
        zero_val,
        np.where(delta > np_dtype(18.0), inf_val, np_dtype(0.015) * mean),
    ).astype(np_dtype, copy=False)
    return mean, variance


def build_gdm(
    csi_time_domain: np.ndarray,
    timestamps: np.ndarray,
    *,
    uncertainty: bool,
    total_path_count: int,
    realization_count: int,
    memory_mode: str = "auto",
    velocity_mean: float = 0.235,
    velocity_variance: float = 0.010,
):
    """Build the GaussianDissimilarityModel matching upstream main / ablation-study notebooks."""
    import ChannelChartingCore  # type: ignore
    import DissimilarityMetrics  # type: ignore

    profile = DissimilarityMetrics.resolve_memory_profile(
        memory_mode,
        datapoint_count=int(csi_time_domain.shape[0]),
        total_path_count=total_path_count,
    )
    matrix_dtype = profile["matrix_dtype"]

    if uncertainty:
        adp_metric = DissimilarityMetrics.ADPDissimilarityMetric(
            csi_time_domain,
            lambda d: mean_variance_from_delta_adp(d, dtype=matrix_dtype),
            memory_mode=memory_mode,
        )
        velocity_metric = DissimilarityMetrics.VelocityDissimilarityMetric(
            velocity_mean, velocity_variance, True, timestamps
        )
        gdm = ChannelChartingCore.GaussianDissimilarityModel(
            [adp_metric, velocity_metric],
            memory_mode=memory_mode,
        )
    else:
        from run_adp_fused import scaling_factor_from_time

        adp_matrix = DissimilarityMetrics.compute_adp_dissimilarity_matrix(csi_time_domain).numpy()
        gamma = scaling_factor_from_time(adp_matrix, timestamps, exact_notebook=True)
        ts_work = timestamps.astype(matrix_dtype, copy=False)
        dt = np.abs(np.subtract.outer(ts_work, ts_work)).astype(matrix_dtype, copy=False)
        fused = np.minimum(adp_matrix.astype(matrix_dtype, copy=False), dt * np.dtype(matrix_dtype).type(gamma))
        del adp_matrix, dt
        beta = float(np.quantile(fused, 0.01))

        class DeterministicDissimilarityMetric(DissimilarityMetrics.GaussianDissimilarityMetric):
            def __init__(self, dissimilarity_matrix: np.ndarray, beta_val: float) -> None:
                self.dissimilarity_matrix = dissimilarity_matrix
                self.beta = beta_val

            def get_realization(self, output_matrix: np.ndarray, variance_scale: float) -> None:
                output_matrix[:] = self.dissimilarity_matrix

            def mean_variance_along_path(self, paths: np.ndarray, mask: np.ndarray):
                dissim = self.dissimilarity_matrix[paths[:, :-1], paths[:, 1:]]
                dissim_sum = np.sum(np.where(mask, dissim, 0), axis=1, dtype=np.float64)
                return dissim_sum, (dissim_sum + self.beta) / 2.0

            def get_datapoint_count(self) -> int:
                return int(self.dissimilarity_matrix.shape[0])

            def is_contractable(self) -> bool:
                return False

        gdm = ChannelChartingCore.GaussianDissimilarityModel(
            [DeterministicDissimilarityMetric(fused, beta)],
            memory_mode=memory_mode,
        )

    gdm.generate_short_paths(total_path_count=total_path_count, realization_count=realization_count)
    return gdm, profile


def set_global_seeds(seed: int) -> None:
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Geodesic Uncertainty Loss Channel Charting on rev2.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Shared rev2 cache directory.")
    parser.add_argument("--expect-samples", type=int, default=20851)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for local smoke testing.")
    parser.add_argument("--variant", choices=sorted(VARIANT_SPECS), default="full")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--subset-path", type=Path, default=None)
    parser.add_argument("--training-batches", type=int, default=3000)
    parser.add_argument("--total-path-count", type=int, default=40000)
    parser.add_argument("--min-batch-size", type=int, default=500)
    parser.add_argument("--max-batch-size", type=int, default=4000)
    parser.add_argument("--lr-initial", type=float, default=1.5e-2)
    parser.add_argument("--lr-final", type=float, default=1e-2)
    parser.add_argument("--measurement-interval", type=float, default=0.048)
    parser.add_argument(
        "--memory-mode",
        choices=("auto", "full", "low_mem"),
        default="auto",
        help="Adapt N×N and path-table buffers to device RAM ('auto', 'full', or 'low_mem').",
    )
    args = parser.parse_args()

    import tensorflow as tf
    import keras
    import ChannelChartingCore  # type: ignore

    spec = VARIANT_SPECS[args.variant]
    set_global_seeds(args.seed)
    t0 = time.time()

    expected = args.expect_samples if (args.expect_samples > 0 and args.max_samples is None) else None
    data = load_rev2_dataset(args.data_dir, expected_samples=expected)
    n = len(data.h_by_array_2d) if args.max_samples is None else min(len(data.h_by_array_2d), args.max_samples)
    csi_time_domain = data.h_by_array_2d[:n]
    groundtruth_positions = data.ue_pos[:n]
    timestamps = data.timestamps[:n].astype(np.float64, copy=True)
    timestamps = timestamps - timestamps[0]
    if args.measurement_interval > 0:
        timestamps = np.round(timestamps / args.measurement_interval) * args.measurement_interval
    node_indices = data.indices[:n]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    batch_losses: list[dict[str, float | int]] = []

    class LossHistoryCallback(keras.callbacks.Callback):
        """Record training batch losses without accessing ground-truth positions."""

        def metric(self, y_true, y_pred):
            return tf.constant(0.0, dtype=tf.float32)

        def on_train_batch_end(self, batch: int, logs=None) -> None:
            if logs and "loss" in logs and (batch % 50 == 0 or batch == args.training_batches - 1):
                batch_losses.append({"batch": int(batch), "loss": float(logs["loss"])})

    gdm, mem_profile = build_gdm(
        csi_time_domain,
        timestamps,
        uncertainty=bool(spec["uncertainty"]),
        total_path_count=args.total_path_count,
        realization_count=int(spec["realization_count"]),
        memory_mode=args.memory_mode,
    )
    gc.collect()

    loss_callback = LossHistoryCallback()
    cc = ChannelChartingCore.ChannelChart(
        gdm,
        csi_time_domain,
        timestamps,
        min_batch_size=args.min_batch_size,
        max_batch_size=args.max_batch_size,
        learning_rate_initial=args.lr_initial,
        learning_rate_final=args.lr_final,
        max_hoplength=float(spec["max_hoplength"]),
        min_hoplength=float(spec["min_hoplength"]),
        randomize_pathhops=False,
        training_batches=args.training_batches,
        plot_callback=loss_callback,
        acceleration_mean=0.0,
        acceleration_variance=0.5,
        acceleration_weight=float(spec["acceleration_weight"]),
        max_pathhops=int(spec["max_pathhops"]),
        memory_mode=args.memory_mode,
    )

    # Predict on all samples in batches to avoid huge single-call GPU spikes
    preds = []
    for start in range(0, len(csi_time_domain), 1024):
        preds.append(cc.predict(csi_time_domain[start : start + 1024]))
    embedding = np.concatenate(preds, axis=0)

    model_path = args.out_dir / "fcf_model.keras"
    cc.fcf.save(model_path)

    epoch_losses = [float(x) for x in cc.history.history.get("loss", [])]
    final_loss = epoch_losses[-1] if epoch_losses else None
    converged = bool(
        final_loss is not None
        and np.isfinite(final_loss)
        and np.all(np.isfinite(embedding))
    )

    peak_gpu_mb = None
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            info = tf.config.experimental.get_memory_info("GPU:0")
            peak_gpu_mb = float(info["peak"] / (1024 * 1024))
    except Exception:
        peak_gpu_mb = None

    serializable_profile = {
        k: (np.dtype(v).name if isinstance(v, type) else v) for k, v in mem_profile.items()
    }
    history_payload = {
        "variant": args.variant,
        "method": spec["method_name"],
        "seed": int(args.seed),
        "memory_profile": serializable_profile,
        "training_batches": int(args.training_batches),
        "epoch_history": cc.history.history,
        "batch_losses": batch_losses,
        "final_loss": final_loss,
        "converged": converged,
        "longest_shortest_path_hops": int(gdm.get_longest_shortest_path()),
        "elapsed_s": float(time.time() - t0),
        "peak_gpu_mb": peak_gpu_mb,
    }
    write_json(args.out_dir / "history.json", history_payload)

    result = evaluate_and_save(
        method=str(spec["method_name"]),
        reference=groundtruth_positions,
        embedding=embedding,
        out_dir=args.out_dir,
        seed=args.seed,
        subset_path=args.subset_path,
        indices=node_indices,
        extra_metadata={
            "paper": "Uncertainty-Aware Dimensionality Reduction for Channel Charting with Geodesic Loss",
            "variant": args.variant,
            "variant_spec": spec,
            "training_batches": int(args.training_batches),
            "total_path_count": int(args.total_path_count),
            "final_loss": final_loss,
            "converged": converged,
            "longest_shortest_path_hops": int(gdm.get_longest_shortest_path()),
            "memory_profile": serializable_profile,
            "checkpoint": str(model_path),
            "peak_gpu_mb": peak_gpu_mb,
            "elapsed_s": float(time.time() - t0),
        },
    )
    print(f"[done] {spec['method_name']} ({args.variant}) seed={args.seed}: "
          f"CT={result['ct']:.4f}, TW={result['tw']:.4f}, KS={result['ks']:.4f}, "
          f"Mean={result['mean_m']:.4f}m, P95={result['p95_m']:.4f}m", flush=True)


if __name__ == "__main__":
    main()
