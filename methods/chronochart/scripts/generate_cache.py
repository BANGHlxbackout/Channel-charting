"""
Generate ChronoChart cache files (csi.npy, timestamps.pt, reference.pt)
from raw DICHASUS TFRecords WITHOUT requiring TensorFlow.
Uses the tfrecord + protobuf packages instead.

Usage:
    conda run -n diffusion_charting python scripts/generate_cache.py
"""
import json
import numpy as np
import torch
from pathlib import Path
from google.protobuf.descriptor_pb2 import FieldDescriptorProto
from google.protobuf import descriptor_pool, descriptor_pb2
from tfrecord.reader import tfrecord_loader

ASSIGNMENTS = [
    [0, 13, 31, 29, 3, 7, 1, 12],
    [30, 26, 21, 25, 24, 8, 22, 15],
    [28, 5, 10, 14, 6, 2, 16, 18],
    [19, 4, 23, 17, 20, 11, 9, 27],
]
ANTENNACOUNT = sum(len(a) for a in ASSIGNMENTS)
TAP_START, TAP_STOP = 507, 520

INPUT_PATHS = [
    {"tfrecords": "dichasus-cf02.tfrecords", "offsets": "reftx-offsets-dichasus-cf02.json"},
    {"tfrecords": "dichasus-cf03.tfrecords", "offsets": "reftx-offsets-dichasus-cf03.json"},
    {"tfrecords": "dichasus-cf04.tfrecords", "offsets": "reftx-offsets-dichasus-cf04.json"},
]


def decode_tf_tensor(raw_bytes, dtype, shape):
    """Decode raw bytes from a serialized TF TensorProto.

    TensorProto stores bulk data in field 4 (tensor_content) as raw bytes.
    We parse just that field using minimal protobuf wire-format decoding.
    """
    tensor_content = None
    pos = 0
    while pos < len(raw_bytes):
        # Parse varint tag
        tag = 0
        shift = 0
        while True:
            b = raw_bytes[pos]
            pos += 1
            tag |= (b & 0x7F) << shift
            shift += 7
            if not (b & 0x80):
                break
        field_number = tag >> 3
        wire_type = tag & 0x07

        if wire_type == 0:  # varint
            while raw_bytes[pos] & 0x80:
                pos += 1
            pos += 1
        elif wire_type == 2:  # length-delimited
            length = 0
            shift = 0
            while True:
                b = raw_bytes[pos]
                pos += 1
                length |= (b & 0x7F) << shift
                shift += 7
                if not (b & 0x80):
                    break
            data = raw_bytes[pos:pos + length]
            pos += length
            if field_number == 4:  # tensor_content
                tensor_content = data
        else:
            raise ValueError(f"Unexpected wire type {wire_type}")

    if tensor_content is None:
        raise ValueError("No tensor_content found in TensorProto")

    return np.frombuffer(tensor_content, dtype=dtype).reshape(shape)

def process_file(tfrecords_path, offsets_path):
    """Load one TFRecords file, calibrate, convert to time domain, extract taps."""
    with open(offsets_path, "r") as f:
        offsets = json.load(f)

    sto = np.array(offsets["sto"], dtype=np.float32)  # (32,)
    cpo = np.array(offsets["cpo"], dtype=np.float32)  # (32,)

    description = {"csi": "byte", "pos-tachy": "byte", "time": "float"}
    loader = tfrecord_loader(str(tfrecords_path), None, description)

    csi_list = []
    pos_list = []
    time_list = []

    for record in loader:
        csi_raw = record["csi"]
        pos_raw = record["pos-tachy"]
        time_val = record["time"]

        csi = decode_tf_tensor(csi_raw, np.float32, (ANTENNACOUNT, 1024, 2))
        csi = csi[:, :, 0] + 1j * csi[:, :, 1]  # (32, 1024) complex64
        csi = np.fft.fftshift(csi, axes=1)

        # Calibration: apply STO + CPO phase correction
        n_sub = csi.shape[1]
        freq_axis = np.arange(n_sub, dtype=np.float32) / n_sub
        sto_offset = np.outer(sto, 2 * np.pi * freq_axis)  # (32, 1024)
        cpo_offset = np.outer(cpo, np.ones(n_sub, dtype=np.float32))  # (32, 1024)
        csi = csi * np.exp(1j * (sto_offset + cpo_offset))

        # IFFT: frequency domain -> time domain
        csi = np.fft.fftshift(np.fft.ifft(np.fft.fftshift(csi, axes=1), axis=1), axes=1)

        # Extract relevant taps
        csi = csi[:, TAP_START:TAP_STOP]  # (32, 13)

        # Reorder by antenna assignments -> (4, 8, 13)
        csi = np.stack([csi[indices] for indices in ASSIGNMENTS])

        pos = decode_tf_tensor(pos_raw, np.float64, (3,))

        csi_list.append(csi)
        pos_list.append(pos[:2])
        time_list.append(time_val)

    return np.array(csi_list), np.array(pos_list), np.array(time_list, dtype=np.float32)


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.localization.config.paths import PathConfig
    pc = PathConfig()
    dichasus_dir = pc.dichasus
    pt_dir = pc.pt_dir
    pt_dir.mkdir(parents=True, exist_ok=True)

    all_csi = []
    all_pos = []
    all_time = []

    for entry in INPUT_PATHS:
        tfr_path = dichasus_dir / entry["tfrecords"]
        off_path = dichasus_dir / entry["offsets"]
        print(f"Processing {entry['tfrecords']}...")
        csi, pos, times = process_file(tfr_path, off_path)
        print(f"  -> {len(csi)} samples")
        all_csi.append(csi)
        all_pos.append(pos)
        all_time.append(times)

    csi_all = np.concatenate(all_csi)       # (N, 4, 8, 13) complex
    pos_all = np.concatenate(all_pos)        # (N, 2) float64
    time_all = np.concatenate(all_time).ravel()  # (N,) float32

    print(f"\nTotal: {len(csi_all)} samples")
    print(f"CSI shape: {csi_all.shape}")
    print(f"Pos shape: {pos_all.shape}")
    print(f"Time shape: {time_all.shape}")

    np.save(pt_dir / "csi.npy", csi_all)
    torch.save(torch.from_numpy(time_all).float(), pt_dir / "timestamps.pt")
    torch.save(torch.from_numpy(pos_all).float(), pt_dir / "reference.pt")
    print(f"\nCache saved to {pt_dir}")


if __name__ == "__main__":
    main()
