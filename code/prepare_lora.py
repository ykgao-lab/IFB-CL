"""Prepare full-length I/Q packets for the RFFP LoRa experiments."""

from __future__ import annotations
import argparse
import json
import pickle
from pathlib import Path
import numpy as np

DAYS = ["Day1", "Day2", "Day3", "Day4", "Day5", "DiffRx"]


def normalize_complex(x: np.ndarray, remove_mean: bool = True):
    if remove_mean:
        x = x - x.mean()
    rms = float(np.sqrt(np.mean(np.abs(x) ** 2)))
    return (x / (rms + 1e-8)).astype(np.complex64), rms


def estimate_cfo(x: np.ndarray, fs: float, chirp_len: int) -> float:
    n_full = len(x) - (len(x) % chirp_len)
    if n_full < chirp_len:
        n_full = len(x) - 1
    z = x[1:n_full] * np.conj(x[: n_full - 1])
    return float(np.angle(z.mean()) / (2.0 * np.pi) * fs)


def correct_cfo(x: np.ndarray, fs: float, chirp_len: int = 1024, passes: int = 2) -> np.ndarray:
    y = x.astype(np.complex128)
    n = np.arange(len(y))
    for _ in range(passes):
        est = estimate_cfo(y, fs, chirp_len)
        y = y * np.exp(-1j * 2.0 * np.pi * est / fs * n)
    return y.astype(np.complex64)


def build_days(
    root: str | Path,
    output: str | Path,
    output_cfo: str | Path | None = None,
    exclude_devices: set[int] | None = None,
) -> dict:
    try:
        from gaugerf.signal.lora_detection import LoraPreambleDetector
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "GaugeRF is required for raw LoRa conversion. Clone GaugeRF and set "
            "PYTHONPATH=<GaugeRF>/src before converting the raw recordings."
        ) from exc
    root = Path(root)
    exclude_devices = set(exclude_devices or ())
    expected_bytes = 160_000_000
    detector = LoraPreambleDetector(
        fs_hz=1e6, bw_hz=125e3, sf=7, preamble_symbols=8, score_threshold=0.5, phase_step=64
    )
    days = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("Day"))
    devices = sorted(
        d
        for d in (root / "Day1").iterdir()
        if d.is_dir()
        and d.name.startswith("Device")
        and int(d.name.replace("Device", "")) not in exclude_devices
    )
    tx_names = [d.name.replace("Device", "") for d in devices]
    day_names = [d.name for d in days]
    n_tx, n_days = len(tx_names), len(days)
    if day_names != DAYS[:5] or set(tx_names) != {str(n) for n in range(1, 26) if n != 9}:
        raise ValueError("Expected Days 1-5 and the 24 common transmitter IDs (1-25 excluding 9)")

    # Canonical layout is [transmitter][receiver][capture-day][equalized].
    # There is one receiver in Diff_Days_Indoor; keep that axis explicit so
    # the loader can use the same schema as the two-receiver corpus.
    data = [
        [[[[] for _ in range(1)] for _ in range(n_days)] for _ in range(1)] for _ in range(n_tx)
    ]
    data_cfo = (
        [[[[[] for _ in range(1)] for _ in range(n_days)] for _ in range(1)] for _ in range(n_tx)]
        if output_cfo
        else None
    )
    stats = []
    for di, day in enumerate(days):
        for ti, dev in enumerate(devices):
            f = day / dev.name / "IQ_1.dat"
            if not f.exists() or f.stat().st_size < expected_bytes:
                raise RuntimeError(f"missing/incomplete file: {f}")
            samples = np.memmap(str(f), dtype=np.complex64, mode="r")
            detections = detector.detect(samples)
            packets, packets_cfo = [], []
            for det in detections:
                raw = np.asarray(samples[det.sample_start : det.sample_start + det.sample_count])
                if len(raw) != det.sample_count or not np.isfinite(raw).all():
                    continue
                normed, _ = normalize_complex(raw)
                packets.append(np.stack([normed.real, normed.imag], axis=1).astype(np.float32))
                if output_cfo:
                    y = correct_cfo(raw.astype(np.complex64), 1e6)
                    yn, _ = normalize_complex(y)
                    packets_cfo.append(np.stack([yn.real, yn.imag], axis=1).astype(np.float32))
            arr = np.stack(packets, axis=0) if packets else np.zeros((0, 8192, 2), dtype=np.float32)
            data[ti][0][di][0] = arr
            if output_cfo:
                arr_c = (
                    np.stack(packets_cfo, axis=0)
                    if packets_cfo
                    else np.zeros((0, 8192, 2), dtype=np.float32)
                )
                data_cfo[ti][0][di][0] = arr_c
            stats.append((day.name, dev.name, len(packets)))
            print(f"{day.name}/{dev.name}: {len(packets)} packets", flush=True)

    base = {
        "tx_list": tx_names,
        "rx_list": ["Recv1"],
        "capture_date_list": day_names,
        "equalized_list": [0],
        "max_sig": None,
        "source_format": "RFFP LoRa Diff_Days_Indoor (GaugeRF preamble detector)",
        "excluded_devices": sorted(exclude_devices),
        "signal_length": 8192,
        "detector": {"fs_hz": 1e6, "bw_hz": 125e3, "sf": 7, "preamble_symbols": 8},
        "detection_stats": [
            {"day": day, "device": device, "packets": int(count)} for day, device, count in stats
        ],
    }
    payload = dict(base, data=data)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if output_cfo:
        payload_cfo = dict(base, data=data_cfo)
        payload_cfo["source_format"] += " (blind per-packet CFO corrected)"
        output_cfo = Path(output_cfo)
        output_cfo.parent.mkdir(parents=True, exist_ok=True)
        with output_cfo.open("wb") as handle:
            pickle.dump(payload_cfo, handle, protocol=pickle.HIGHEST_PROTOCOL)
    counts = np.asarray([s[2] for s in stats])
    return {
        "output": str(output),
        "output_cfo": str(output_cfo) if output_cfo else None,
        "packets": int(counts.sum()),
        "files": len(stats),
        "per_file_min_mean_max": (int(counts.min()), float(counts.mean()), int(counts.max())),
    }


def build_lora_compact(
    canonical_root: str | Path, output_path: str | Path, target_length: int = 8192
) -> dict:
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
                root / "shards" / f"shard_{int(shard_id):05d}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
        signal = np.asarray(shards[int(shard_id)][int(offset)], dtype=np.float32)
        if signal.ndim != 2 or signal.shape[0] != 2:
            raise ValueError(f"Unexpected packet shape: {signal.shape}")
        length = signal.shape[1]
        if length % target_length:
            raise ValueError(
                f"Packet length {length} is not divisible by target length {target_length}"
            )
        block = length // target_length
        signal = signal.reshape(2, target_length, block).mean(axis=-1, dtype=np.float32)
        groups.setdefault((int(tx_code), int(rx_code)), []).append(signal)

    data = []
    for tx_code, _tx_name in enumerate(tx_names):
        tx_row = []
        for rx_code, _rx_name in enumerate(rx_names):
            packets = groups.get((tx_code, rx_code), [])
            arr = (
                np.stack(packets, axis=0).astype(np.float32, copy=False)
                if packets
                else np.zeros((0, 2, target_length), dtype=np.float32)
            )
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


def merge(days_pkl: str, rx_pkl: str, out: str) -> dict:
    dd = pickle.loads(Path(days_pkl).read_bytes())
    dr = pickle.loads(Path(rx_pkl).read_bytes())
    tx_names = dd["tx_list"]
    n_tx = len(tx_names)

    def assemble(days_src, rx_src):
        data = [
            [[[[] for _ in range(1)] for _ in range(len(DAYS))] for _ in range(2)]
            for _ in range(n_tx)
        ]
        for t, tx in enumerate(tx_names):
            ti = days_src["tx_list"].index(tx)
            for di, day in enumerate(DAYS[:5]):
                source_day = days_src["capture_date_list"].index(day)
                data[t][0][di][0] = np.asarray(
                    days_src["data"][ti][0][source_day][0], dtype=np.float32
                )
            ri = rx_src["tx_list"].index(tx)
            ri1 = rx_src["rx_list"].index("Recv1")
            ri2 = rx_src["rx_list"].index("Recv2")
            data[t][0][5][0] = np.asarray(rx_src["data"][ri][ri1][0][0], dtype=np.float32)
            data[t][1][5][0] = np.asarray(rx_src["data"][ri][ri2][0][0], dtype=np.float32)
        return data

    base = {
        "tx_list": tx_names,
        "rx_list": ["Recv1", "Recv2"],
        "capture_date_list": DAYS,
        "equalized_list": [0],
        "max_sig": None,
        "source_format": "RFFP LoRa merged cross-receiver (Diff_Days Recv1 x5 + Diff_Receivers)",
        "signal_length": 8192,
    }
    data = assemble(dd, dr)
    payload = dict(base, data=data)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as h:
        pickle.dump(payload, h, protocol=pickle.HIGHEST_PROTOCOL)
    counts = np.asarray(
        [[len(data[t][r][di][0]) for r in range(2) for di in range(6)] for t in range(n_tx)]
    )
    return {
        "output": str(out),
        "tx": n_tx,
        "recv1_pkts": int(counts[:, :6].sum()),
        "recv2_pkts": int(counts[:, 6:].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    days = tasks.add_parser("days", help="Extract raw and CFO-corrected five-day packets")
    days.add_argument("--root", required=True)
    days.add_argument("--output", required=True)
    days.add_argument("--output-cfo", required=True)
    receivers = tasks.add_parser(
        "receivers", help="Read two-receiver packets from canonical I/Q shards"
    )
    receivers.add_argument("--canonical-root", required=True)
    receivers.add_argument("--output", required=True)
    join = tasks.add_parser("merge", help="Combine the two collections by transmitter ID")
    join.add_argument("--days", required=True)
    join.add_argument("--receivers", required=True)
    join.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.task == "days":
        result = build_days(args.root, args.output, args.output_cfo, {9})
    elif args.task == "receivers":
        result = build_lora_compact(args.canonical_root, args.output)
    else:
        result = merge(args.days, args.receivers, args.output)
    print(result)


if __name__ == "__main__":
    main()
