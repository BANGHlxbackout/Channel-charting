# coding: utf-8
"""
评测指标代码文件
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy.spatial import distance_matrix
from scipy.spatial.distance import cdist
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors


def continuity(reference: np.ndarray, embedding: np.ndarray, n_neighbors: int) -> float:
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


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
