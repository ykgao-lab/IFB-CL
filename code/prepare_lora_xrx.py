"""Merge RFFP LoRa subsets into a cross-receiver compact dataset.

Recv1: Diff_Days_Indoor Days 1-5 + Diff_Receivers capture day (6 source days).
Recv2: Diff_Receivers capture day only (held-out target).
Layout: [tx=24][rx=2][day=6][eq=1]; missing rx-day cells are empty arrays.

Protocol: fold A = train Recv1 (6 days) -> test Recv2 (cross-receiver with
multi-day source); fold B = train Recv2 -> test Recv1 (reverse direction).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

DAYS = ["Day1", "Day2", "Day3", "Day4", "Day5", "DiffRx"]


def merge(days_pkl: str, rx_pkl: str, out: str, out_cfo: str | None = None) -> dict:
    dd = pickle.loads(Path(days_pkl).read_bytes())
    dr = pickle.loads(Path(rx_pkl).read_bytes())
    tx_names = dd["tx_list"]  # common 24-transmitter split from preprocessing
    n_tx = len(tx_names)
    # days pkl: rx_list=['Recv1'], days=Day1..5
    # rx pkl (lora8192/lora8192_cfo): rx_list=['Recv1','Recv2'], days=[diff day]
    def assemble(days_src, rx_src):
        data = [[[[[] for _ in range(1)] for _ in range(len(DAYS))] for _ in range(2)] for _ in range(n_tx)]
        for t, tx in enumerate(tx_names):
            ti = days_src["tx_list"].index(tx)
            for di in range(5):
                data[t][0][di][0] = np.asarray(days_src["data"][ti][0][di][0], dtype=np.float32)
            ri1 = rx_src["rx_list"].index("Recv1")
            ri2 = rx_src["rx_list"].index("Recv2")
            data[t][0][5][0] = np.asarray(rx_src["data"][ti][ri1][0][0], dtype=np.float32)
            data[t][1][5][0] = np.asarray(rx_src["data"][ti][ri2][0][0], dtype=np.float32)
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
    if out_cfo:
        payload_cfo = dict(base, data=assemble(
            pickle.loads(Path(days_pkl.replace(".pkl", "_cfo.pkl")).read_bytes()),
            pickle.loads(Path(rx_pkl.replace(".pkl", "_cfo.pkl")).read_bytes()),
        ))
        payload_cfo["source_format"] += " (CFO corrected)"
        Path(out_cfo).write_bytes(pickle.dumps(payload_cfo, protocol=pickle.HIGHEST_PROTOCOL))
    counts = np.asarray([[len(data[t][r][di][0]) for r in range(2) for di in range(6)] for t in range(n_tx)])
    return {"output": str(out), "tx": n_tx, "recv1_pkts": int(counts[:, :6].sum()), "recv2_pkts": int(counts[:, 6:].sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days-pkl", default="data/lora_days.pkl")
    parser.add_argument("--rx-pkl", default="data/lora8192.pkl")
    parser.add_argument("--out", default="data/lora_xrx.pkl")
    parser.add_argument("--out-cfo", default=None)
    args = parser.parse_args()
    print(merge(args.days_pkl, args.rx_pkl, args.out, args.out_cfo))


if __name__ == "__main__":
    main()
