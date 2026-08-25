"""Convert downloaded RFFP LoRa Diff_Days_Indoor captures to compact format.

Uses the GaugeRF SF7 preamble detector (identical settings to the canonical
lora_sigmf_25x2 conversion) to extract 8192-sample preamble packets from each
raw 20 s recording, then stores a WiSig-compatible compact pkl:
  data[tx=25][rx=1][day=5][eq=1] -> [N, 8192, 2]

Usage:
  PYTHONPATH=<GaugeRF>/src python prepare_lora_days.py
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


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


def build(root: str | Path, output: str | Path, output_cfo: str | Path | None = None,
          exclude_devices: set[int] | None = None) -> dict:
    try:
        from gaugerf.signal.lora_detection import LoraPreambleDetector
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "GaugeRF is required for raw LoRa conversion. Clone GaugeRF and set "
            "PYTHONPATH=<GaugeRF>/src before running prepare_lora_days.py."
        ) from exc
    root = Path(root)
    exclude_devices = set(exclude_devices or ())
    expected_bytes = 160_000_000
    detector = LoraPreambleDetector(fs_hz=1e6, bw_hz=125e3, sf=7, preamble_symbols=8,
                                    score_threshold=0.5, phase_step=64)
    days = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("Day"))
    devices = sorted(
        d for d in (root / "Day1").iterdir()
        if d.is_dir() and d.name.startswith("Device")
        and int(d.name.replace("Device", "")) not in exclude_devices
    )
    tx_names = [d.name.replace("Device", "") for d in devices]
    day_names = [d.name for d in days]
    n_tx, n_days = len(tx_names), len(days)

    # Canonical layout is [transmitter][receiver][capture-day][equalized].
    # There is one receiver in Diff_Days_Indoor; keep that axis explicit so
    # the loader can use the same schema as the two-receiver corpus.
    data = [[[[[] for _ in range(1)] for _ in range(n_days)] for _ in range(1)] for _ in range(n_tx)]
    data_cfo = [[[[[] for _ in range(1)] for _ in range(n_days)] for _ in range(1)]
                for _ in range(n_tx)] if output_cfo else None
    stats = []
    for di, day in enumerate(days):
        for ti, dev in enumerate(devices):
            f = day / dev.name / "IQ_1.dat"
            if not f.exists() or f.stat().st_size < expected_bytes:
                raise RuntimeError(
                    f"missing/incomplete file: {f}; run audit_lora_days.py after the resumable download completes"
                )
            samples = np.memmap(str(f), dtype=np.complex64, mode="r")
            detections = detector.detect(samples)
            packets, packets_cfo = [], []
            for det in detections:
                raw = np.asarray(samples[det.sample_start: det.sample_start + det.sample_count])
                if len(raw) != det.sample_count or not np.isfinite(raw).all():
                    continue
                normed, rms = normalize_complex(raw)
                packets.append(np.stack([normed.real, normed.imag], axis=1).astype(np.float32))
                if output_cfo:
                    y = correct_cfo(raw.astype(np.complex64), 1e6)
                    yn, _ = normalize_complex(y)
                    packets_cfo.append(np.stack([yn.real, yn.imag], axis=1).astype(np.float32))
            arr = np.stack(packets, axis=0) if packets else np.zeros((0, 8192, 2), dtype=np.float32)
            data[ti][0][di][0] = arr
            if output_cfo:
                arr_c = np.stack(packets_cfo, axis=0) if packets_cfo else np.zeros((0, 8192, 2), dtype=np.float32)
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
        "source_root": str(root),
        "excluded_devices": sorted(exclude_devices),
        "signal_length": 8192,
        "detector": {"fs_hz": 1e6, "bw_hz": 125e3, "sf": 7, "preamble_symbols": 8},
        "detection_stats": [
            {"day": day, "device": device, "packets": int(count)}
            for day, device, count in stats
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
        with output_cfo.open("wb") as handle:
            pickle.dump(payload_cfo, handle, protocol=pickle.HIGHEST_PROTOCOL)
    counts = np.asarray([s[2] for s in stats])
    return {"output": str(output), "output_cfo": str(output_cfo) if output_cfo else None,
            "packets": int(counts.sum()), "files": len(stats),
            "per_file_min_mean_max": (int(counts.min()), float(counts.mean()), int(counts.max()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/RFFP_Diff_Days")
    parser.add_argument("--output", default="data/lora_days.pkl")
    parser.add_argument("--output-cfo", default="data/lora_days_cfo.pkl")
    parser.add_argument("--exclude-devices", type=int, nargs="*", default=[9],
                        help="device numbers excluded before constructing the common 24-Tx split")
    args = parser.parse_args()
    print(build(args.root, args.output, args.output_cfo, set(args.exclude_devices)))


if __name__ == "__main__":
    main()
