from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
from tfrecord import example_pb2
from tfrecord.reader import tfrecord_iterator

from preprocess_dichasus_numpy import decode_tensor


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = Path(r"D:\Download\dichasus-rev2")
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "dichasus_rev2_all"

TFRECORDS = (
    (2, "dichasus-cf02.tfrecords", "reftx-offsets-dichasus-cf02.json"),
    (3, "dichasus-cf03.tfrecords", "reftx-offsets-dichasus-cf03.json"),
    (4, "dichasus-cf04.tfrecords", "reftx-offsets-dichasus-cf04.json"),
)

REV2_MD5 = {
    "dichasus-cf02.tfrecords": "916e6a8a7358fdf8e17e50e9e923d1da",
    "dichasus-cf03.tfrecords": "fc78ef39b0626071b1740c325536ac6e",
    "dichasus-cf04.tfrecords": "834ba2b6dbb1bae5c60f4bb7d1fd3a2a",
    "spec.json": "6dbfe1a5f81e7db4742d7455ebecee37",
}

EXPECTED_RECORD_COUNTS = {"2": 18_602, "3": 22_643, "4": 42_158}
EXPECTED_TOTAL_RECORDS = 83_403
EXPECTED_TABLE3_RECORDS = 20_851


def file_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def count_tfrecord_records(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        while True:
            length_bytes = handle.read(8)
            if not length_bytes:
                return count
            if len(length_bytes) != 8:
                raise ValueError(f"truncated TFRecord length in {path}")
            length = struct.unpack("<Q", length_bytes)[0]
            if len(handle.read(4)) != 4:
                raise ValueError(f"truncated TFRecord length CRC in {path}")
            handle.seek(length, 1)
            if len(handle.read(4)) != 4:
                raise ValueError(f"truncated TFRecord data CRC in {path}")
            count += 1


def table3_indices(total_records: int) -> np.ndarray:
    indices = np.arange(0, total_records, 4, dtype=np.int64)
    if total_records == EXPECTED_TOTAL_RECORDS and len(indices) != EXPECTED_TABLE3_RECORDS:
        raise RuntimeError(
            f"unexpected Table 3 index count: {len(indices)} != {EXPECTED_TABLE3_RECORDS}"
        )
    return indices


def parse_example(record: memoryview) -> tuple[np.ndarray, np.ndarray, float, float]:
    example = example_pb2.Example()
    example.ParseFromString(bytes(record))
    features = example.features.feature
    csi = decode_tensor(features["csi"].bytes_list.value[0])
    position = decode_tensor(features["pos-tachy"].bytes_list.value[0])
    timestamp = float(features["time"].float_list.value[0])
    age_feature = features.get("gt-interp-age-tachy")
    interpolation_age = (
        float(age_feature.float_list.value[0])
        if age_feature is not None and age_feature.float_list.value
        else 0.0
    )
    return csi, position, timestamp, interpolation_age


def normalize_global_sto(csi: np.ndarray) -> tuple[np.ndarray, float]:
    increment = np.float32(
        np.angle(np.sum(csi[:, 1:] * np.conj(csi[:, :-1]), dtype=np.complex64))
    )
    correction = np.exp(
        -1j * increment * np.arange(csi.shape[-1], dtype=np.float32)
    )[None, :]
    return (csi * correction).astype(np.complex64), float(increment)


def process_csi(
    csi_float: np.ndarray,
    offsets: dict,
    assignments: list[list[list[int]]],
) -> tuple[np.ndarray, float]:
    csi = csi_float[..., 0].astype(np.float32) + 1j * csi_float[..., 1].astype(np.float32)
    csi = np.fft.fftshift(csi, axes=1).astype(np.complex64)
    csi, global_sto_increment = normalize_global_sto(csi)

    n_subcarriers = csi.shape[1]
    sto = np.asarray(offsets["sto"], dtype=np.float32)[:, None]
    cpo = np.asarray(offsets["cpo"], dtype=np.float32)[:, None]
    phase = sto * (
        2 * np.pi * np.arange(n_subcarriers, dtype=np.float32) / np.float32(n_subcarriers)
    ) + cpo
    csi = (csi * np.exp(1j * phase)).astype(np.complex64)

    ordered = np.asarray(
        [[csi[np.asarray(row, dtype=np.int64)] for row in array] for array in assignments],
        dtype=np.complex64,
    )
    time_domain = np.fft.fftshift(
        np.fft.ifft(np.fft.fftshift(ordered, axes=-1), axis=-1),
        axes=-1,
    ).astype(np.complex64)
    taps = time_domain[..., 507:520].reshape(32, 13)
    return taps, global_sto_increment


def load_spec(raw_dir: Path) -> tuple[list[list[list[int]]], np.ndarray]:
    spec_path = raw_dir / "spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assignments = [antenna["assignments"] for antenna in spec["antennas"]]
    if len(assignments) != 4:
        raise ValueError(f"expected 4 arrays in spec.json, got {len(assignments)}")
    antenna_count = sum(len(row) for array in assignments for row in array)
    if antenna_count != 32:
        raise ValueError(f"expected 32 antennas in spec.json, got {antenna_count}")
    ap_positions = np.asarray(
        [antenna["location"] for antenna in spec["antennas"]], dtype=np.float64
    )
    return assignments, ap_positions


def preprocess(raw_dir: Path, out_dir: Path, *, verify_md5: bool, progress_every: int) -> dict:
    required = [raw_dir / name for _, name, _ in TFRECORDS]
    required += [raw_dir / offsets for _, _, offsets in TFRECORDS]
    required += [raw_dir / "spec.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing rev2 input files:\n" + "\n".join(missing))
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out_dir}")

    input_md5 = {}
    if verify_md5:
        for name, expected in REV2_MD5.items():
            observed = file_md5(raw_dir / name)
            input_md5[name] = observed
            if observed != expected:
                raise ValueError(f"MD5 mismatch for {name}: {observed} != {expected}")

    counts = {}
    for source_id, tfrecord_name, _ in TFRECORDS:
        counts[str(source_id)] = count_tfrecord_records(raw_dir / tfrecord_name)
    total = sum(counts.values())
    if counts != EXPECTED_RECORD_COUNTS or total != EXPECTED_TOTAL_RECORDS:
        raise ValueError(
            "unexpected rev2 record counts: "
            f"{counts}, total={total}; expected {EXPECTED_RECORD_COUNTS}, "
            f"total={EXPECTED_TOTAL_RECORDS}"
        )

    assignments, ap_positions = load_spec(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_out = np.lib.format.open_memmap(
        out_dir / "H.npy", mode="w+", dtype=np.complex64, shape=(total, 32, 13)
    )
    pos_out = np.lib.format.open_memmap(
        out_dir / "UE_pos.npy", mode="w+", dtype=np.float64, shape=(total, 3)
    )
    time_out = np.lib.format.open_memmap(
        out_dir / "timestamps.npy", mode="w+", dtype=np.float32, shape=(total,)
    )
    age_out = np.lib.format.open_memmap(
        out_dir / "gt_interp_age_tachy.npy", mode="w+", dtype=np.float32, shape=(total,)
    )
    raw_index_out = np.lib.format.open_memmap(
        out_dir / "raw_global_indices.npy", mode="w+", dtype=np.int64, shape=(total,)
    )
    source_out = np.lib.format.open_memmap(
        out_dir / "source_file.npy", mode="w+", dtype=np.uint8, shape=(total,)
    )
    source_index_out = np.lib.format.open_memmap(
        out_dir / "source_local_indices.npy", mode="w+", dtype=np.int64, shape=(total,)
    )
    sto_out = np.lib.format.open_memmap(
        out_dir / "global_sto_increment.npy", mode="w+", dtype=np.float32, shape=(total,)
    )

    started = time.monotonic()
    global_index = 0
    previous_timestamp: float | None = None
    for source_id, tfrecord_name, offsets_name in TFRECORDS:
        offsets = json.loads((raw_dir / offsets_name).read_text(encoding="utf-8"))
        local_index = 0
        for record in tfrecord_iterator(str(raw_dir / tfrecord_name), None):
            csi_float, position, timestamp, interpolation_age = parse_example(record)
            taps, global_sto_increment = process_csi(csi_float, offsets, assignments)
            if not (
                np.all(np.isfinite(taps))
                and np.all(np.isfinite(position))
                and np.isfinite(timestamp)
                and np.isfinite(interpolation_age)
                and np.isfinite(global_sto_increment)
            ):
                raise ValueError(
                    f"non-finite value in cf0{source_id} record {local_index}"
                )
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError(
                    "rev2 timestamps are not non-decreasing at global index "
                    f"{global_index}: {timestamp} < {previous_timestamp}"
                )
            h_out[global_index] = taps
            pos_out[global_index] = position
            time_out[global_index] = timestamp
            age_out[global_index] = interpolation_age
            raw_index_out[global_index] = global_index
            source_out[global_index] = source_id
            source_index_out[global_index] = local_index
            sto_out[global_index] = global_sto_increment
            previous_timestamp = timestamp
            global_index += 1
            local_index += 1
            if progress_every > 0 and global_index % progress_every == 0:
                elapsed = (time.monotonic() - started) / 60
                print(f"processed {global_index}/{total} records in {elapsed:.1f} min", flush=True)
        if local_index != counts[str(source_id)]:
            raise RuntimeError(
                f"record count changed while processing cf0{source_id}: "
                f"{local_index} != {counts[str(source_id)]}"
            )

    if global_index != total:
        raise RuntimeError(f"processed {global_index} records, expected {total}")

    for array in (h_out, pos_out, time_out, age_out, raw_index_out, source_out, source_index_out, sto_out):
        array.flush()
    np.save(out_dir / "AP_pos.npy", ap_positions)
    selected_indices = table3_indices(total)
    np.save(out_dir / "table3_indices.npy", selected_indices)

    manifest = {
        "dataset": "DICHASUS dichasus-cf0x cf02-cf04",
        "version": "rev2 / DaRUS version 3.0",
        "source_order": [2, 3, 4],
        "record_counts": counts,
        "total_records": total,
        "full_dataset_sampling": "none",
        "split": "none",
        "global_sto_normalization": "official rev2 tutorial phase-slope compensation",
        "reference_channel_compensation": True,
        "tap_slice": [507, 520],
        "negative_timestamp_differences": 0,
        "table3_selection": {
            "rule": "full concatenated stream indices 0, 4, 8, ...; same 20,851 nodes for method input and offline evaluation",
            "count": len(selected_indices),
            "train_test_split": False,
        },
        "input_md5": input_md5,
        "outputs": {
            "H.npy": [total, 32, 13],
            "UE_pos.npy": [total, 3],
            "timestamps.npy": [total],
            "gt_interp_age_tachy.npy": [total],
            "raw_global_indices.npy": [total],
            "source_file.npy": [total],
            "source_local_indices.npy": [total],
            "global_sto_increment.npy": [total],
            "AP_pos.npy": list(ap_positions.shape),
            "table3_indices.npy": [len(selected_indices)],
        },
        "elapsed_s": time.monotonic() - started,
    }
    (out_dir / "preprocess_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Memory-safe DICHASUS cf02-cf04 rev2 preprocessing using the official global-STO compensation."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-md5", action="store_true")
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()
    manifest = preprocess(
        args.raw_dir,
        args.out_dir,
        verify_md5=not args.skip_md5,
        progress_every=args.progress_every,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
