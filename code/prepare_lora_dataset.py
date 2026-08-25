"""Convert the supplied 25-Tx x 2-Rx LoRa SigMF corpus to compact format.

The raw recordings live under ``Dataset/Diff_Receivers_Setup``. GaugeRF's
canonical conversion is already present on this machine, so this script only
reads its dependency-free ``index.npz`` and NPY shards; no parquet reader is
needed. The final TIM LoRa protocol uses the full 8192-point packet.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def build_lora_compact(canonical_root: str | Path, output_path: str | Path, target_length: int = 256) -> dict:
    root = Path(canonical_root)
    index = np.load(root / "index.npz")
    maps = json.loads((root / "label_maps.json").read_text(encoding="utf-8"))
    tx_names = [str(v) for v in maps["tx_id_raw"]]
    rx_names = [str(v) for v in maps["rx_id_raw"]]
    day_names = [str(v) for v in maps["day_id"]]
    variant_names = [str(v) for v in maps["variant"]]
    if len(day_names) != 1 or len(variant_names) != 1:
        raise ValueError("Expected one LoRa capture day and one packet variant")

    shards = {}
    tx_codes = index["tx_id_raw"].astype(np.int64)
    rx_codes = index["rx_id_raw"].astype(np.int64)
    shard_ids = index["shard_id"].astype(np.int64)
    offsets = index["offset"].astype(np.int64)
    groups: dict[tuple[int, int], list[np.ndarray]] = {}
    for tx_code, rx_code, shard_id, offset in zip(tx_codes, rx_codes, shard_ids, offsets):
        if int(shard_id) not in shards:
            shards[int(shard_id)] = np.load(
                root / "shards" / f"shard_{int(shard_id):05d}.npy", mmap_mode="r", allow_pickle=False
            )
        signal = np.asarray(shards[int(shard_id)][int(offset)], dtype=np.float32)
        if signal.ndim != 2 or signal.shape[0] != 2:
            raise ValueError(f"Unexpected packet shape: {signal.shape}")
        length = signal.shape[1]
        if length % target_length:
            raise ValueError(f"Packet length {length} is not divisible by target length {target_length}")
        block = length // target_length
        signal = signal.reshape(2, target_length, block).mean(axis=-1, dtype=np.float32)
        groups.setdefault((int(tx_code), int(rx_code)), []).append(signal)

    data = []
    for tx_code, _tx_name in enumerate(tx_names):
        tx_row = []
        for rx_code, _rx_name in enumerate(rx_names):
            packets = groups.get((tx_code, rx_code), [])
            arr = np.stack(packets, axis=0).astype(np.float32, copy=False) if packets else np.zeros((0, 2, target_length), dtype=np.float32)
            # Compact WiSig stores samples as [N, length, channels]; the
            # experiment loader transposes this to the model's [N, 2, L].
            arr = np.transpose(arr, (0, 2, 1))
            # Compact WiSig-compatible layout: [Tx][Rx][day][equalization].
            tx_row.append([[arr]])
        data.append(tx_row)

    payload = {
        "tx_list": tx_names,
        "rx_list": rx_names,
        "capture_date_list": day_names,
        "equalized_list": [0],
        "max_sig": None,
        "data": data,
        "source_format": "GaugeRF canonical LoRa SigMF",
        "source_root": str(root),
        "signal_length": int(target_length),
        "downsample_factor": int(block),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return {
        "output": str(output),
        "tx_count": len(tx_names),
        "rx_count": len(rx_names),
        "day_count": len(day_names),
        "packets": int(sum(len(v) for v in groups.values())),
        "target_length": int(target_length),
        "downsample_factor": int(block),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-root", default="data/canonical/lora_sigmf_25x2")
    parser.add_argument("--output", default="data/lora8192.pkl")
    parser.add_argument("--target-length", type=int, default=8192)
    args = parser.parse_args()
    print(build_lora_compact(args.canonical_root, args.output, args.target_length))


if __name__ == "__main__":
    main()
