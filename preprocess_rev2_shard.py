from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = Path(r"D:\Download\dichasus_rev2")
sys.path.insert(0, str(REPO_ROOT))


PATHS = [
    ("dichasus-cf02.tfrecords", "reftx-offsets-dichasus-cf02.json"),
    ("dichasus-cf03.tfrecords", "reftx-offsets-dichasus-cf03.json"),
    ("dichasus-cf04.tfrecords", "reftx-offsets-dichasus-cf04.json"),
]

DEFAULT_ASSIGNMENTS = [
    [0, 13, 31, 29, 3, 7, 1, 12],
    [30, 26, 21, 25, 24, 8, 22, 15],
    [28, 5, 10, 14, 6, 2, 16, 18],
    [19, 4, 23, 17, 20, 11, 9, 27],
]


def load_assignments(raw_dir: Path) -> list[list[int]]:
    for spec_name in ("spec.json", "specv2.0.json"):
        spec_path = raw_dir / spec_name
        if spec_path.exists():
            with spec_path.open("r", encoding="utf-8") as f:
                spec = json.load(f)
            return [ant["assignments"] for ant in spec["antennas"]]
    return DEFAULT_ASSIGNMENTS


def parse_example(record: memoryview) -> tuple[np.ndarray, np.ndarray, float]:
    from preprocess_dichasus_numpy import decode_tensor  # type: ignore
    from tfrecord import example_pb2

    example = example_pb2.Example()
    example.ParseFromString(bytes(record))
    features = example.features.feature
    csi = decode_tensor(features["csi"].bytes_list.value[0])
    pos = decode_tensor(features["pos-tachy"].bytes_list.value[0])
    timestamp = float(features["time"].float_list.value[0])
    return csi, pos, timestamp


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


def main() -> None:
    from tfrecord.reader import tfrecord_iterator

    parser = argparse.ArgumentParser(description="Preprocess DICHASUS cf02-04 rev2 shard(4,0) TFRecords.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "datasets" / "dichasus_rev2_shard4")
    parser.add_argument(
        "--expect-samples",
        type=int,
        default=20851,
        help="Expected sample count for rev2 1-in-4 subsampling (20851). Set 0 to skip check.",
    )
    args = parser.parse_args()

    assignments = load_assignments(args.raw_dir)
    h_rows: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    timestamps: list[float] = []
    start = time.time()

    global_idx = 0
    for tfrecord_name, offsets_name in PATHS:
        path = args.raw_dir / tfrecord_name
        if not path.exists():
            raise FileNotFoundError(path)
        with (args.raw_dir / offsets_name).open("r", encoding="utf-8") as f:
            offsets = json.load(f)
        print(f"processing rev2 {path}", flush=True)
        for record in tfrecord_iterator(str(path), None):
            if global_idx % 4 == 0:
                csi_float, pos, timestamp = parse_example(record)
                h_rows.append(process_csi_rev2(csi_float, offsets, assignments).reshape(32, 13))
                positions.append(pos.astype(np.float64))
                timestamps.append(timestamp)
                if len(h_rows) % 1000 == 0:
                    print(f"  processed {len(h_rows)} samples in {(time.time() - start) / 60:.1f} min", flush=True)
            global_idx += 1

    H = np.stack(h_rows).astype(np.complex64)
    UE_pos = np.stack(positions).astype(np.float64)
    timestamps_arr = np.asarray(timestamps, dtype=np.float32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "H.npy", H)
    np.save(args.out_dir / "UE_pos.npy", UE_pos)
    np.save(args.out_dir / "timestamps.npy", timestamps_arr)
    np.save(args.out_dir / "AP_pos.npy", np.zeros((4, 3), dtype=np.float32))

    print(f"total raw records scanned: {global_idx}")
    print("H", H.shape, H.dtype)
    print("UE_pos", UE_pos.shape, UE_pos.dtype)
    print("timestamps", timestamps_arr.shape, timestamps_arr.dtype)
    if args.expect_samples and H.shape[0] != args.expect_samples:
        raise RuntimeError(f"expected {args.expect_samples} samples, got {H.shape[0]}")


if __name__ == "__main__":
    main()
