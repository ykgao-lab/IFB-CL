"""Aggregate RFFP LoRa cross-day results into a paper-style table."""
from __future__ import annotations

import json
import os
import sys
import csv
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("IFB_RESULTS_DIR", Path(__file__).parent / "results"))
OUT.mkdir(parents=True, exist_ok=True)
METRICS = ["test_acc", "test_macro_f1", "test_nll", "test_brier", "test_aurc",
           "test_sel_acc@90", "test_coverage@risk10"]
LABELS = {
    "ce": "CE-only", "sigmix": "SigMix", "vfb": "VFB-only",
    "ifbcl": "IFB-CL",
}
SEEDS = [42, 142, 242]


def main():
    rows = []
    for tag, label in LABELS.items():
        files = [OUT / f"days_{tag}_s{s}.json" for s in SEEDS]
        files = [f for f in files if f.exists()]
        if not files:
            print(f"[missing] {tag}")
            continue
        summaries = []
        for f in files:
            summaries.extend(json.load(open(f))["summaries"])
        row = {"Method": label, "n": len(summaries)}
        for m in METRICS:
            vals = np.asarray([s[m] for s in summaries], dtype=float)
            row[m] = f"{vals.mean():.4f} +/- {vals.std(ddof=1):.4f}"
        rows.append(row)
        print(f"{label:<16} n={len(summaries):>3}  acc={rows[-1]['test_acc']}  nll={rows[-1]['test_nll']}")
    # Persist machine-readable summaries so the manuscript table is generated
    # from the exact JSON files rather than copied from terminal output.
    if rows:
        fields = ["Method", "n"] + METRICS
        with (OUT / "days_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with (OUT / "days_summary.md").open("w", encoding="utf-8") as handle:
            handle.write("# LoRa cross-day holdout summary\n\n")
            handle.write("24 available transmitters after dataset preprocessing (15 day--seed units).\n\n")
            handle.write("| Method | Acc. | F1 | NLL | Brier | AURC | SA@90 | Cov@R10 |\n")
            handle.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
            for row in rows:
                handle.write("| " + " | ".join(str(row[k]) for k in ["Method"] + METRICS) + " |\n")

    print("\nPer-fold test_acc (fold = held-out day):")
    for tag, label in LABELS.items():
        files = [f for f in [OUT / f"days_{tag}_s{s}.json" for s in SEEDS] if f.exists()]
        if not files:
            continue
        per_fold = {}
        for f in files:
            for s in json.load(open(f))["summaries"]:
                per_fold.setdefault(s["fold"], []).append(s["test_acc"])
        cells = "  ".join(f"{k.replace('test_','')}={np.mean(v):.3f}" for k, v in sorted(per_fold.items()))
        print(f"  {label:<16} {cells}")


if __name__ == "__main__":
    main()
