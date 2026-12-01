# coding: utf-8
"""
评测指标代码文件
"""
from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import distance_matrix
from scipy.spatial.distance import cdist


def continuity(reference: np.ndarray, embedding: np.ndarray, n_neighbors: int) -> float:
    from sklearn.manifold import trustworthiness

    return float(trustworthiness(embedding, reference, n_neighbors=n_neighbors))


def kruskal_stress(reference: np.ndarray, embedding: np.ndarray) -> float:
    if len(reference) > 5_000:
        return _chunked_kruskal_stress(reference, embedding)
    dist_ref = distance_matrix(reference, reference)
    dist_emb = distance_matrix(embedding, embedding)
    beta = np.sum(dist_ref * dist_emb) / np.sum(dist_emb * dist_emb)
    return float(np.sqrt(np.sum((dist_ref - beta * dist_emb) ** 2) / np.sum(dist_ref * dist_ref)))


def _chunked_kruskal_stress(
        reference: np.ndarray,
        embedding: np.ndarray,
        chunk_size: int = 256) -> float:
    reference = np.asarray(reference, dtype=np.float64)
    embedding = np.asarray(embedding, dtype=np.float64)
    cross = 0.0
    embedding_sq = 0.0
    reference_sq = 0.0
    for start in range(0, len(reference), chunk_size):
        stop = min(start + chunk_size, len(reference))
        dist_ref = cdist(reference[start:stop], reference)
        dist_emb = cdist(embedding[start:stop], embedding)
        cross += float(np.sum(dist_ref * dist_emb, dtype=np.float64))
        embedding_sq += float(np.sum(dist_emb * dist_emb, dtype=np.float64))
        reference_sq += float(np.sum(dist_ref * dist_ref, dtype=np.float64))
    beta = cross / embedding_sq
    residual_sq = 0.0
    for start in range(0, len(reference), chunk_size):
        stop = min(start + chunk_size, len(reference))
        dist_ref = cdist(reference[start:stop], reference)
        dist_emb = cdist(embedding[start:stop], embedding)
        residual_sq += float(
            np.sum((dist_ref - beta * dist_emb) ** 2, dtype=np.float64)
        )
    return float(np.sqrt(residual_sq / reference_sq))


def _chunked_trustworthiness(
        source: np.ndarray,
        target: np.ndarray,
        n_neighbors: int,
        chunk_size: int = 256) -> float:
    from sklearn.neighbors import NearestNeighbors

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    n_samples = len(source)
    target_neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(target)
    target_neighbors = target_neighbors.kneighbors(return_distance=False)
    rank_axis = np.arange(1, n_samples + 1, dtype=np.int32)
    penalty = 0.0
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        distances = cdist(source[start:stop], source, metric="sqeuclidean")
        local_rows = np.arange(stop - start)
        distances[local_rows, np.arange(start, stop)] = np.inf
        order = np.argsort(distances, axis=1)
        ranks = np.empty(order.shape, dtype=np.int32)
        ranks[local_rows[:, None], order] = rank_axis
        neighbor_ranks = ranks[
            local_rows[:, None], target_neighbors[start:stop]
        ]
        excess = neighbor_ranks - n_neighbors
        penalty += float(np.sum(excess[excess > 0], dtype=np.float64))
    normalizer = n_samples * n_neighbors * (2 * n_samples - 3 * n_neighbors - 1)
    return float(1.0 - (2.0 / normalizer) * penalty)


def affine_transform(reference: np.ndarray, embedding: np.ndarray) -> np.ndarray:
    pad = lambda x: np.hstack([x, np.ones((x.shape[0], 1), dtype=x.dtype)])
    unpad = lambda x: x[:, :-1]
    transform, *_ = np.linalg.lstsq(pad(embedding), pad(reference), rcond=None)
    return unpad(pad(embedding) @ transform)


def localization_errors(reference: np.ndarray, embedding: np.ndarray) -> np.ndarray:
    aligned = affine_transform(reference, embedding)
    return np.linalg.norm(aligned - reference, axis=1)


def localization_error_summary(reference: np.ndarray, embedding: np.ndarray) -> dict[str, float]:
    errors = localization_errors(reference, embedding)
    return {
        "mean_m": float(np.mean(errors)),
        "drms_m": float(np.sqrt(np.mean(errors ** 2))),
        "median_m": float(np.median(errors)),
        "p90_m": float(np.percentile(errors, 90)),
        "p95_m": float(np.percentile(errors, 95)),
        "max_m": float(np.max(errors)),
    }


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sorted_values = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    if len(sorted_values) == 0:
        raise ValueError("cannot compute an empirical CDF of an empty array")
    if not np.all(np.isfinite(sorted_values)):
        raise ValueError("empirical CDF values must be finite")
    probabilities = np.arange(1, len(sorted_values) + 1, dtype=np.float64) / len(sorted_values)
    return sorted_values, probabilities


def _configure_cjk_fonts() -> None:
    """Configure Matplotlib sans-serif fallback fonts so Chinese titles render cleanly."""
    import matplotlib.pyplot as plt

    preferred = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Hiragino Sans GB",
        "Arial Unicode MS",
        "Heiti TC",
        "PingFang SC",
        "DejaVu Sans",
    ]
    current = list(plt.rcParams.get("font.sans-serif", []))
    plt.rcParams["font.sans-serif"] = preferred + [f for f in current if f not in preferred]
    plt.rcParams["axes.unicode_minus"] = False


def plot_localization_error_cdf(
        path: str | Path,
        reference: np.ndarray,
        embeddings: Mapping[str, np.ndarray],
        *,
        title: str = "CDF of Localization Error",
        xlim_m: tuple[float, float] | None = None,
        dpi: int = 180) -> dict[str, np.ndarray]:
    if not embeddings:
        raise ValueError("at least one embedding is required")

    import matplotlib.pyplot as plt

    _configure_cjk_fonts()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    errors_by_method = {}
    for method, embedding in embeddings.items():
        errors = localization_errors(reference, embedding)
        sorted_errors, probabilities = empirical_cdf(errors)
        x = np.concatenate(([0.0], sorted_errors))
        y = np.concatenate(([0.0], probabilities))
        ax.step(x, y, where="post", linewidth=2, label=method)
        errors_by_method[method] = errors

    if xlim_m is not None:
        ax.set_xlim(xlim_m)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Affine-aligned localization error (m)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return errors_by_method


def chart_metrics(reference: np.ndarray, embedding: np.ndarray, neighbor_fraction: float = 0.05) -> dict[str, float]:
    from sklearn.manifold import trustworthiness

    n_neighbors = max(1, int(len(reference) * neighbor_fraction))
    if len(reference) > 5_000:
        ct = _chunked_trustworthiness(embedding, reference, n_neighbors)
        tw = _chunked_trustworthiness(reference, embedding, n_neighbors)
    else:
        ct = continuity(reference, embedding, n_neighbors=n_neighbors)
        tw = float(trustworthiness(reference, embedding, n_neighbors=n_neighbors))
    return {
        "ct": ct,
        "tw": tw,
        "ks": kruskal_stress(reference, embedding),
        "n_neighbors": n_neighbors,
    }


METRIC_COLUMNS = (
    "method",
    "ct",
    "tw",
    "ks",
    "mean_m",
    "drms_m",
    "median_m",
    "p90_m",
    "p95_m",
    "max_m",
    "source_json",
)


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def write_metrics_csv(path: str | Path, row: Mapping[str, Any]) -> None:
    """Write a single benchmark metrics row using the fixed table schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(METRIC_COLUMNS))
        writer.writeheader()
        writer.writerow({col: row[col] for col in METRIC_COLUMNS})


def load_or_create_metric_subset(
    n_samples: int,
    seed: int = 10,
    path: str | Path | None = None,
) -> np.ndarray:
    """Generate or load the shared with-replacement 1/10 evaluation subset."""
    if n_samples < 10:
        raise ValueError(f"n_samples must be at least 10, got {n_samples}")
    expected_size = n_samples // 10
    if path is not None:
        subset_file = Path(path)
        if subset_file.exists():
            subset = np.asarray(np.load(subset_file), dtype=np.int64)
            if subset.shape != (expected_size,):
                raise ValueError(
                    f"expected subset shape ({expected_size},) in {subset_file}, got {subset.shape}"
                )
            if np.any(subset < 0) or np.any(subset >= n_samples):
                raise ValueError(f"subset indices in {subset_file} out of range [0, {n_samples})")
            return subset
    rng = np.random.default_rng(seed)
    subset = rng.integers(0, n_samples, size=expected_size, dtype=np.int64)
    if path is not None:
        subset_file = Path(path)
        subset_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(subset_file, subset)
    return subset


def plot_chart(
    path: Path | None,
    reference: np.ndarray,
    embedding: np.ndarray,
    title: str,
    *,
    axes=None,
    align: bool = True,
    include_reference: bool = True,
) -> None:
    """Plot ground truth alongside raw or affine-aligned channel chart coordinates."""
    import matplotlib.pyplot as plt

    _configure_cjk_fonts()

    aligned = affine_transform(reference, embedding) if align else embedding
    colors = np.zeros((len(reference), 3), dtype=np.float32)
    x_span = np.ptp(reference[:, 0])
    y_span = np.ptp(reference[:, 1])
    colors[:, 0] = (reference[:, 0] - reference[:, 0].min()) / (x_span if x_span > 0 else 1.0)
    colors[:, 1] = (reference[:, 1] - reference[:, 1].min()) / (y_span if y_span > 0 else 1.0)
    colors[:, 2] = 0.25

    standalone = axes is None
    if standalone:
        if include_reference:
            fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        else:
            fig, chart_axis = plt.subplots(1, 1, figsize=(4.5, 4))
            axes = (None, chart_axis)
    if axes[0] is not None:
        axes[0].scatter(reference[:, 0], reference[:, 1], c=colors, s=5, linewidths=0)
        axes[0].set_title("Ground Truth")
        axes[0].axis("equal")
        axes[0].grid(True, alpha=0.25)
    axes[1].scatter(aligned[:, 0], aligned[:, 1], c=colors, s=5, linewidths=0)
    axes[1].set_title(title)
    axes[1].axis("equal")
    axes[1].grid(True, alpha=0.25)
    if standalone:
        if path is None:
            raise ValueError("path must be provided when axes is None")
        path = Path(path)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def evaluate_and_save(
    *,
    method: str,
    reference: np.ndarray,
    embedding: np.ndarray,
    out_dir: str | Path,
    seed: int = 10,
    subset_path: str | Path | None = None,
    indices: np.ndarray | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    save_plots: bool = True,
    save_cdf: bool = True,
) -> dict[str, Any]:
    """Evaluate raw topology and full-set affine distance, then save standard artifacts."""
    reference = np.asarray(reference, dtype=np.float64)
    embedding = np.asarray(embedding, dtype=np.float64)
    if reference.ndim != 2 or reference.shape[1] != 2:
        raise ValueError(f"reference must have shape (N, 2), got {reference.shape}")
    if embedding.shape != reference.shape:
        raise ValueError(f"embedding shape {embedding.shape} does not match reference {reference.shape}")
    if not (np.all(np.isfinite(reference)) and np.all(np.isfinite(embedding))):
        raise ValueError("reference and embedding must contain only finite values")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_subset_path = Path(subset_path) if subset_path is not None else out_path / f"metric_subset_seed{seed}.npy"
    subset = load_or_create_metric_subset(len(reference), seed=seed, path=resolved_subset_path)

    metrics = chart_metrics(reference[subset], embedding[subset], neighbor_fraction=0.05)
    if len(reference) == 20851 and int(metrics["n_neighbors"]) != 104:
        raise RuntimeError(f"expected 104 neighbors for N=20851, got {metrics['n_neighbors']}")

    errors = localization_error_summary(reference, embedding)
    for val in (*metrics.values(), *errors.values()):
        if not np.isfinite(val):
            raise ValueError("computed benchmark metrics contain non-finite values")

    saved_indices = np.arange(len(reference), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    if saved_indices.shape != (len(reference),):
        raise ValueError(f"indices shape {saved_indices.shape} does not match N={len(reference)}")
    np.savez(
        out_path / "embedding.npz",
        indices=saved_indices,
        positions=reference,
        embedding=embedding,
    )

    result_path = out_path / "result.json"
    result: dict[str, Any] = {
        "method": method,
        "seed": int(seed),
        "num_samples": int(len(reference)),
        "metric_subset_size": int(len(subset)),
        "metric_subset_path": str(resolved_subset_path),
        "metrics": metrics,
        "localization_errors_after_affine": errors,
        "ct": float(metrics["ct"]),
        "tw": float(metrics["tw"]),
        "ks": float(metrics["ks"]),
        "n_neighbors": int(metrics["n_neighbors"]),
        **errors,
        "source_json": str(result_path),
    }
    if extra_metadata:
        result["extra"] = dict(extra_metadata)

    write_json(result_path, result)
    write_metrics_csv(out_path / "metrics.csv", result)

    if save_plots:
        raw_title = f"{method} (Raw)\nCT={metrics['ct']:.4f}, TW={metrics['tw']:.4f}, KS={metrics['ks']:.4f}"
        affine_title = f"{method} (Affine)\nMean={errors['mean_m']:.3f}m, P95={errors['p95_m']:.3f}m"
        plot_chart(out_path / "chart_raw.png", reference, embedding, raw_title, align=False)
        plot_chart(out_path / "chart_affine.png", reference, embedding, affine_title, align=True)
        if save_cdf:
            plot_localization_error_cdf(
                out_path / "error_cdf.png",
                reference,
                {method: embedding},
                title=f"{method} Affine Localization Error CDF",
                xlim_m=(0.0, max(2.0, float(errors["p95_m"]) * 1.25)),
            )

    return result
