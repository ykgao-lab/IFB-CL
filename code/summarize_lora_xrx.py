"""Aggregate the multi-day-source LoRa cross-receiver JSON results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METHODS = {
    "ce": "CE-only",
    "ifbcl": "IFB-CL",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for tag, label in METHODS.items():
        values = {"A": [], "B": [], "all": []}
        for path in sorted(args.results.glob(f"xrx_{tag}_s*.json")):
            if "cfo" in path.name:
                continue
            payload = json.loads(path.read_text())
            for summary in payload["summaries"]:
                fold = "A" if summary["fold"].startswith("A_") else "B"
                value = float(summary["test_acc"])
                values[fold].append(value)
                values["all"].append(value)
        if not values["all"]:
            continue
        row = [label]
        for key in ("A", "B", "all"):
            arr = np.asarray(values[key], dtype=float)
            row.append(f"{arr.mean():.4f} +/- {arr.std(ddof=1):.4f}")
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "# Multi-Day Source Cross-Receiver Ablation\n\n"
        "Mean +/- standard deviation over three seeds; final column pools both directions.\n\n"
        "| Method | Recv1 -> Recv2 | Recv2 -> Recv1 | Both directions |\n"
        "|---|---:|---:|---:|\n"
        + "\n".join("| " + " | ".join(row) + " |" for row in rows)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
