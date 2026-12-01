from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_REV2 = _REPO_ROOT / "datasets" / "dichasus_rev2_shard4"
_DEFAULT_REV1 = _REPO_ROOT / "datasets" / "adp_old_shard4"
DEFAULT_DATA1 = Path(
    os.environ.get(
        "DICHASUS_NPY_DIR",
        str(_DEFAULT_REV2 if _DEFAULT_REV2.exists() else _DEFAULT_REV1),
    )
)


@dataclass(frozen=True)
class DichasusData:
    h_flat: np.ndarray
    h_by_array: np.ndarray
    ue_pos: np.ndarray
    timestamps: np.ndarray
    ap_pos: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray


@dataclass(frozen=True)
class DichasusRev2Data:
    """Chronologically ordered DICHASUS rev2 1-in-4 dataset without train/test leakage."""

    h_flat: np.ndarray
    h_by_array: np.ndarray
    h_by_array_2d: np.ndarray
    ue_pos: np.ndarray
    timestamps: np.ndarray
    snr: np.ndarray | None
    indices: np.ndarray
    data_dir: Path


def resolve_rev2_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the shared DICHASUS rev2 processed cache directory."""
    if data_dir is not None:
        return Path(data_dir)
    for env_name in ("DICHASUS_REV2_DIR", "DICHASUS_NPY_DIR"):
        value = os.environ.get(env_name)
        if value:
            return Path(value)
    return _DEFAULT_REV2


def load_rev2_dataset(
    data_dir: str | Path | None = None,
    *,
    expected_samples: int | None = 20851,
) -> DichasusRev2Data:
    """Load the shared rev2 cf02->cf03->cf04 shard(4,0) cache."""
    resolved = resolve_rev2_dir(data_dir)
    h_flat = np.load(resolved / "H.npy").astype(np.complex64, copy=False)
    ue_pos = np.load(resolved / "UE_pos.npy")[:, :2].astype(np.float64, copy=False)
    timestamps = np.load(resolved / "timestamps.npy").reshape(-1).astype(np.float32, copy=False)

    if h_flat.ndim != 3 or h_flat.shape[1:] != (32, 13):
        raise ValueError(f"expected rev2 H shape (N, 32, 13), got {h_flat.shape}")
    n_samples = len(h_flat)
    if expected_samples is not None and n_samples != expected_samples:
        raise ValueError(f"expected {expected_samples} rev2 samples, got {n_samples}")
    if ue_pos.shape != (n_samples, 2):
        raise ValueError(f"expected UE_pos shape ({n_samples}, 2), got {ue_pos.shape}")
    if timestamps.shape != (n_samples,):
        raise ValueError(f"expected timestamps shape ({n_samples},), got {timestamps.shape}")
    if not (
        np.all(np.isfinite(h_flat.real))
        and np.all(np.isfinite(h_flat.imag))
        and np.all(np.isfinite(ue_pos))
        and np.all(np.isfinite(timestamps))
    ):
        raise ValueError(f"non-finite values found in rev2 dataset under {resolved}")

    snr_path = resolved / "snr.npy"
    snr = np.load(snr_path).astype(np.float32, copy=False) if snr_path.exists() else None
    indices_path = resolved / "indices.npy"
    indices = (
        np.load(indices_path).astype(np.int64, copy=False)
        if indices_path.exists()
        else np.arange(n_samples, dtype=np.int64)
    )
    if indices.shape != (n_samples,):
        raise ValueError(f"expected indices shape ({n_samples},), got {indices.shape}")

    h_by_array = h_flat.reshape(n_samples, 4, 8, 13)
    h_by_array_2d = h_flat.reshape(n_samples, 4, 2, 4, 13)
    return DichasusRev2Data(
        h_flat=h_flat,
        h_by_array=h_by_array,
        h_by_array_2d=h_by_array_2d,
        ue_pos=ue_pos,
        timestamps=timestamps,
        snr=snr,
        indices=indices,
        data_dir=resolved,
    )


def p2_split_indices(n_samples: int, seed: int = 10, test_ratio: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Match the measured-indoor P2 split protocol used by the local reproduction."""
    rng = np.random.RandomState(seed)
    n_test = round(n_samples * test_ratio)
    test_idx = rng.choice(n_samples, n_test, replace=False)
    all_idx = np.arange(n_samples)
    train_idx = all_idx[np.isin(all_idx, test_idx, invert=True)]
    return train_idx.astype(np.int64), test_idx.astype(np.int64)


def load_data1(data_path: str | Path = DEFAULT_DATA1, seed: int = 10, test_ratio: float = 0.2) -> DichasusData:
    data_path = Path(data_path)
    h_flat = np.load(data_path / "H.npy").astype(np.complex64)
    ue_pos = np.load(data_path / "UE_pos.npy")[:, :2].astype(np.float32)
    timestamps = np.load(data_path / "timestamps.npy").astype(np.float32)
    ap_pos = np.load(data_path / "AP_pos.npy")[:, :2].astype(np.float32)

    if h_flat.ndim != 3 or h_flat.shape[1:] not in ((32, 13), (16, 13)):
        raise ValueError(f"expected H shape (N, 32, 13) or (N, 16, 13), got {h_flat.shape}")

    array_count = h_flat.shape[1] // 8
    h_by_array = h_flat.reshape(h_flat.shape[0], array_count, 8, 13)
    train_idx, test_idx = p2_split_indices(len(h_flat), seed=seed, test_ratio=test_ratio)

    return DichasusData(
        h_flat=h_flat,
        h_by_array=h_by_array,
        ue_pos=ue_pos,
        timestamps=timestamps,
        ap_pos=ap_pos,
        train_idx=train_idx,
        test_idx=test_idx,
    )

def main() -> None:
    data = load_data1()
    print("H flat:", data.h_flat.shape, data.h_flat.dtype)
    print("H by array:", data.h_by_array.shape, data.h_by_array.dtype)
    print("UE positions:", data.ue_pos.shape, data.ue_pos.dtype)
    print("timestamps:", data.timestamps.shape, data.timestamps.dtype)
    print("AP positions:", data.ap_pos.shape, data.ap_pos.dtype)
    print("train/test:", len(data.train_idx), len(data.test_idx))


if __name__ == "__main__":
    main()
