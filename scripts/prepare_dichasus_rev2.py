from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = Path(r"D:\Download\dichasus_rev2")
sys.path.insert(0, str(REPO_ROOT))


PATHS = [
    ("dichasus-cf02.tfrecords", "reftx-offsets-dichasus-cf02.json"),
    ("dichasus-cf03.tfrecords", "reftx-offsets-dichasus-cf03.json"),
    ("dichasus-cf04.tfrecords", "reftx-offsets-dichasus-cf04.json"),
]

# Official DaRUS version 3.0 (rev2) file metadata & URLs (doi:10.18419/darus-2854)
REV2_EXPECTED_SIZES = {
    "dichasus-cf02.tfrecords": 4_885_294_444,
    "dichasus-cf03.tfrecords": 5_946_549_946,
    "dichasus-cf04.tfrecords": 11_071_618_276,
    "spec.json": 4_231,
}

REV2_DOWNLOAD_URLS = {
    "dichasus-cf02.tfrecords": [
        "https://darus.uni-stuttgart.de/api/access/datafile/:persistentId?persistentId=doi:10.18419/darus-2854/14"
    ],
    "dichasus-cf03.tfrecords": [
        "https://darus.uni-stuttgart.de/api/access/datafile/:persistentId?persistentId=doi:10.18419/darus-2854/15"
    ],
    "dichasus-cf04.tfrecords": [
        "https://darus.uni-stuttgart.de/api/access/datafile/:persistentId?persistentId=doi:10.18419/darus-2854/16"
    ],
    "spec.json": [
        "https://darus.uni-stuttgart.de/api/access/datafile/:persistentId?persistentId=doi:10.18419/darus-2854/19"
    ],
    "reftx-offsets-dichasus-cf02.json": [
        "https://dichasus.github.io/datasets/data/dichasus-cf0x/reftx-offsets-dichasus-cf02.json",
        "https://dichasus.inue.uni-stuttgart.de/datasets/data/dichasus-cf0x/reftx-offsets-dichasus-cf02.json",
    ],
    "reftx-offsets-dichasus-cf03.json": [
        "https://dichasus.github.io/datasets/data/dichasus-cf0x/reftx-offsets-dichasus-cf03.json",
        "https://dichasus.inue.uni-stuttgart.de/datasets/data/dichasus-cf0x/reftx-offsets-dichasus-cf03.json",
    ],
    "reftx-offsets-dichasus-cf04.json": [
        "https://dichasus.github.io/datasets/data/dichasus-cf0x/reftx-offsets-dichasus-cf04.json",
        "https://dichasus.inue.uni-stuttgart.de/datasets/data/dichasus-cf0x/reftx-offsets-dichasus-cf04.json",
    ],
}

DEFAULT_ASSIGNMENTS = [
    [[6, 2, 16, 18], [28, 5, 10, 14]],
    [[24, 8, 22, 15], [30, 26, 21, 25]],
    [[3, 7, 1, 12], [0, 13, 31, 29]],
    [[20, 11, 9, 27], [19, 4, 23, 17]],
]


def _download_file(urls: list[str], dest: Path, expected_size: int | None = None) -> None:
    """Download a file using curl/wget or urllib with optional expected byte-size verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_size is None or dest.stat().st_size == expected_size:
            print(f"[skip] {dest.name} already exists ({dest.stat().st_size} bytes)", flush=True)
            return
        print(
            f"[re-download] {dest.name} size {dest.stat().st_size} != expected {expected_size}",
            flush=True,
        )

    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"[download] {dest.name} <- {url}", flush=True)
            if shutil.which("wget"):
                subprocess.run(["wget", "-nv", "-c", "-O", str(dest), url], check=True)
            elif shutil.which("curl"):
                subprocess.run(["curl", "-fL", "-sS", "-C", "-", "-o", str(dest), url], check=True)
            else:
                with urllib.request.urlopen(url) as resp, dest.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)
            if expected_size is not None and dest.stat().st_size != expected_size:
                raise RuntimeError(
                    f"downloaded {dest.name} has {dest.stat().st_size} bytes, expected {expected_size}"
                )
            return
        except Exception as exc:
            last_err = exc
            print(f"[warn] failed downloading {url}: {exc}", flush=True)
    raise RuntimeError(f"failed to download {dest.name}: {last_err}")


def download_rev2_raw(raw_dir: Path) -> None:
    """Download all DICHASUS rev2 cf02-cf04 TFRecords, offsets, and spec.json."""
    for filename, urls in REV2_DOWNLOAD_URLS.items():
        _download_file(urls, raw_dir / filename, REV2_EXPECTED_SIZES.get(filename))


def verify_rev2_raw_sizes(raw_dir: Path) -> None:
    """Ensure local raw files match DaRUS 3.0 (rev2) exact byte sizes rather than rev1."""
    for filename, expected_size in REV2_EXPECTED_SIZES.items():
        target = raw_dir / filename
        if not target.exists():
            raise FileNotFoundError(f"missing required rev2 file: {target}")
        actual = target.stat().st_size
        if actual != expected_size:
            raise ValueError(
                f"file size mismatch for {target}: got {actual} bytes, expected {expected_size} "
                "(check whether rev1 DaRUS 2.0 files were provided by mistake)"
            )


def load_assignments(raw_dir: Path) -> list[list[int]]:
    for spec_name in ("spec.json", "specv2.0.json"):
        spec_path = raw_dir / spec_name
        if spec_path.exists():
            with spec_path.open("r", encoding="utf-8") as f:
                spec = json.load(f)
            return [ant["assignments"] for ant in spec["antennas"]]
    return DEFAULT_ASSIGNMENTS


def parse_example(record: memoryview) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None]:
    from preprocess_dichasus_numpy import decode_tensor  # type: ignore
    from tfrecord import example_pb2

    example = example_pb2.Example()
    example.ParseFromString(bytes(record))
    features = example.features.feature
    csi = decode_tensor(features["csi"].bytes_list.value[0])
    pos = decode_tensor(features["pos-tachy"].bytes_list.value[0])
    timestamp = float(features["time"].float_list.value[0])
    snr = None
    if "snr" in features and len(features["snr"].bytes_list.value) > 0:
        snr = decode_tensor(features["snr"].bytes_list.value[0]).astype(np.float32)
    return csi, pos, timestamp, snr


def normalize_global_sto(csi: np.ndarray) -> np.ndarray:
    """Convert rev2 frequency-domain CSI back to rev1 STO format by removing global phase slope."""
    incr = np.float32(np.angle(np.sum(csi[:, 1:] * np.conj(csi[:, :-1]))))
    subcarrier_idx = np.arange(csi.shape[1], dtype=np.float32)
    phase_comp = np.exp(-1j * incr * subcarrier_idx).astype(np.complex64)
    return (csi * phase_comp[None, :]).astype(np.complex64)


def process_csi_rev2(
    csi_float: np.ndarray,
    offsets: dict,
    assignments: list[list[int]] = DEFAULT_ASSIGNMENTS,
) -> np.ndarray:
    csi = csi_float[..., 0].astype(np.float32) + 1j * csi_float[..., 1].astype(np.float32)
    csi = np.fft.fftshift(csi, axes=1)

    # rev2 retains global STO/CFO across datapoints; remove global subcarrier phase slope first
    csi = normalize_global_sto(csi)

    n_subcarriers = csi.shape[1]
    sto = np.asarray(offsets["sto"], dtype=np.float32)[:, None]
    cpo = np.asarray(offsets["cpo"], dtype=np.float32)[:, None]
    phase = sto * (2 * np.pi * np.arange(n_subcarriers, dtype=np.float32) / np.float32(n_subcarriers)) + cpo
    csi = csi * np.exp(1j * phase)

    time_domain = np.fft.fftshift(np.fft.ifft(np.fft.fftshift(csi, axes=1), axis=1), axes=1)
    taps = time_domain[:, 507:520]
    ordered = np.stack([taps[np.asarray(assignment, dtype=np.int64)] for assignment in assignments])
    return ordered.astype(np.complex64)


def verify_against_tensorflow(
    raw_dir: Path,
    h_by_array: np.ndarray,
    ue_pos: np.ndarray,
    timestamps: np.ndarray,
    count: int = 100,
) -> float:
    """Cross-check NumPy preprocessing output against official TF dichasus_cf0x pipeline."""
    import os

    os.environ["DICHASUS_DATASET_DIR"] = str(raw_dir)
    geo_dir = str(REPO_ROOT / "methods" / "geodesic_uncertainty_loss")
    if geo_dir not in sys.path:
        sys.path.insert(0, geo_dir)
    import dichasus_cf0x  # type: ignore

    tf_csi, tf_pos, tf_time = [], [], []
    collected = 0
    for csi_b, pos_b, time_b in dichasus_cf0x.trainingset.take(count).batch(count):
        tf_csi.append(csi_b.numpy())
        tf_pos.append(pos_b.numpy())
        tf_time.append(time_b.numpy())
        collected += len(csi_b)

    ref_csi = np.concatenate(tf_csi, axis=0)[:count]
    ref_pos = np.concatenate(tf_pos, axis=0)[:count]
    ref_time = np.concatenate(tf_time, axis=0)[:count]

    cmp_csi = h_by_array[:count].reshape(ref_csi.shape)
    diff = np.abs(cmp_csi - ref_csi)
    max_csi_diff = float(np.max(diff))
    rel_csi_diff = max_csi_diff / max(float(np.max(np.abs(ref_csi))), 1e-12)
    rms_rel_diff = float(np.sqrt(np.mean(diff ** 2)) / max(float(np.sqrt(np.mean(np.abs(ref_csi) ** 2))), 1e-12))
    max_pos_diff = float(np.max(np.abs(ue_pos[:count, :2] - ref_pos)))
    max_time_diff = float(np.max(np.abs(timestamps[:count] - ref_time)))
    print(
        f"[verify-tf] n={collected}, max_csi_diff={max_csi_diff:.3e} "
        f"(rel={rel_csi_diff:.3e}, rms_rel={rms_rel_diff:.3e}), "
        f"max_pos_diff={max_pos_diff:.3e}, max_time_diff={max_time_diff:.3e}",
        flush=True,
    )
    if rel_csi_diff > 1e-3 or rms_rel_diff > 5e-4 or max_pos_diff > 1e-5 or max_time_diff > 1e-4:
        raise RuntimeError(
            f"TF cross-check failed: csi={max_csi_diff} (rel={rel_csi_diff}, rms_rel={rms_rel_diff}), "
            f"pos={max_pos_diff}, time={max_time_diff}"
        )
    return max_csi_diff


def main() -> None:
    from tfrecord.reader import tfrecord_iterator
    from common_metrics import load_or_create_metric_subset, write_json

    parser = argparse.ArgumentParser(description="Preprocess DICHASUS cf02-04 rev2 shard(4,0) TFRecords.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "datasets" / "dichasus_rev2_shard4")
    parser.add_argument("--download", action="store_true", help="Download rev2 files from DaRUS 3.0 if missing.")
    parser.add_argument("--skip-size-check", action="store_true", help="Skip strict DaRUS 3.0 byte-size check.")
    parser.add_argument(
        "--expect-samples",
        type=int,
        default=20851,
        help="Expected sample count for rev2 1-in-4 subsampling (20851). Set 0 to skip check.",
    )
    parser.add_argument("--subset-seed", type=int, default=10, help="Generate shared metric_subset_seed<seed>.npy.")
    parser.add_argument(
        "--verify-tf",
        type=int,
        default=0,
        help="If > 0, verify first N samples against TensorFlow dichasus_cf0x.trainingset.",
    )
    args = parser.parse_args()

    if args.download:
        download_rev2_raw(args.raw_dir)
    if not args.skip_size_check:
        verify_rev2_raw_sizes(args.raw_dir)

    assignments = load_assignments(args.raw_dir)
    ap_pos = np.zeros((4, 3), dtype=np.float32)
    spec_path = args.raw_dir / "spec.json"
    if spec_path.exists():
        with spec_path.open("r", encoding="utf-8") as f:
            spec = json.load(f)
        if "antennas" in spec and all("location" in a for a in spec["antennas"]):
            ap_pos = np.asarray([a["location"] for a in spec["antennas"]], dtype=np.float32)

    h_rows: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    timestamps: list[float] = []
    snr_rows: list[np.ndarray] = []
    indices: list[int] = []
    per_file_counts: dict[str, int] = {}
    start = time.time()

    global_idx = 0
    for tfrecord_name, offsets_name in PATHS:
        path = args.raw_dir / tfrecord_name
        if not path.exists():
            raise FileNotFoundError(path)
        with (args.raw_dir / offsets_name).open("r", encoding="utf-8") as f:
            offsets = json.load(f)
        print(f"processing rev2 {path}", flush=True)
        file_count = 0
        for record in tfrecord_iterator(str(path), None):
            if global_idx % 4 == 0:
                csi_float, pos, timestamp, snr = parse_example(record)
                h_rows.append(process_csi_rev2(csi_float, offsets, assignments).reshape(32, 13))
                positions.append(pos[:2].astype(np.float64))
                timestamps.append(timestamp)
                indices.append(global_idx)
                if snr is not None:
                    ordered_snr = np.stack([snr[np.asarray(a, dtype=np.int64)] for a in assignments])
                    snr_rows.append(ordered_snr.astype(np.float32))
                if len(h_rows) % 1000 == 0:
                    print(f"  processed {len(h_rows)} samples in {(time.time() - start) / 60:.1f} min", flush=True)
            global_idx += 1
            file_count += 1
        per_file_counts[tfrecord_name] = file_count

    H = np.stack(h_rows).astype(np.complex64)
    UE_pos = np.stack(positions).astype(np.float64)
    timestamps_arr = np.asarray(timestamps, dtype=np.float32)
    indices_arr = np.asarray(indices, dtype=np.int64)

    if args.expect_samples and H.shape[0] != args.expect_samples:
        raise RuntimeError(f"expected {args.expect_samples} samples, got {H.shape[0]}")

    monotonic_timestamps = bool(np.all(np.diff(timestamps_arr) >= 0))
    tap_power = np.mean(np.abs(H) ** 2, axis=(0, 1))
    peak_tap_offset = int(np.argmax(tap_power))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "H.npy", H)
    np.save(args.out_dir / "UE_pos.npy", UE_pos)
    np.save(args.out_dir / "timestamps.npy", timestamps_arr)
    np.save(args.out_dir / "AP_pos.npy", ap_pos)
    np.save(args.out_dir / "indices.npy", indices_arr)
    if len(snr_rows) == len(H):
        np.save(args.out_dir / "snr.npy", np.stack(snr_rows).astype(np.float32))

    subset_path = args.out_dir / f"metric_subset_seed{args.subset_seed}.npy"
    load_or_create_metric_subset(len(H), seed=args.subset_seed, path=subset_path)

    tf_diff = None
    if args.verify_tf > 0:
        tf_diff = verify_against_tensorflow(
            args.raw_dir,
            H.reshape(-1, 4, 8, 13),
            UE_pos,
            timestamps_arr,
            count=args.verify_tf,
        )

    metadata = {
        "dataset_version": "rev2 (DaRUS 3.0)",
        "total_raw_records": int(global_idx),
        "per_file_raw_records": per_file_counts,
        "num_samples": int(H.shape[0]),
        "shard": [4, 0],
        "monotonic_timestamps": monotonic_timestamps,
        "peak_tap_index_in_507_520": peak_tap_offset,
        "peak_tap_absolute": 507 + peak_tap_offset,
        "has_snr": len(snr_rows) == len(H),
        "subset_seed": int(args.subset_seed),
        "subset_file": str(subset_path),
        "tf_verify_max_csi_diff": tf_diff,
    }
    write_json(args.out_dir / "metadata.json", metadata)

    print(f"total raw records scanned: {global_idx} ({per_file_counts})")
    print("H", H.shape, H.dtype, "UE_pos", UE_pos.shape, UE_pos.dtype)
    print(f"monotonic_timestamps={monotonic_timestamps}, peak_tap={507 + peak_tap_offset}")


if __name__ == "__main__":
    main()
