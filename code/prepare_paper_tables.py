from __future__ import annotations

import os
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = Path(os.environ.get("IFB_WISIG_RESULTS_DIR", ROOT / "results" / "wisig"))
OUTPUT_DIR = Path(os.environ.get("IFB_TABLES_DIR", ROOT / "results" / "tables"))
METHOD_FILES = {
    "ce_only": "wisig_ce_only.json",
    "sigmix_style": "wisig_sigmix.json",
    "cib_only": "wisig_cib_only.json",
    "ours_cib_cf_nce": "wisig_ours_cib_cf_nce.json",
}

METHOD_LABELS = {
    "ce_only": "CE-only",
    "sigmix_style": "SigMix",
    "cib_only": "VFB-only",
    "ours_cib_cf_nce": "IFB-CL",
}

MAIN_METHODS = ["ce_only", "sigmix_style", "ours_cib_cf_nce"]
ABLATION_METHODS = ["ce_only", "cib_only", "ours_cib_cf_nce"]

MAIN_METRICS = [
    "test_acc",
    "test_macro_f1",
    "test_nll",
    "test_brier",
    "test_aurc",
    "test_sel_acc@90",
    "test_coverage@risk10",
]

ABLATION_METRICS = [
    "test_acc",
    "test_macro_f1",
    "test_nll",
    "test_brier",
    "test_aurc",
]

METRIC_LABELS = {
    "test_acc": "Acc.",
    "test_macro_f1": "F1",
    "test_nll": "NLL",
    "test_brier": "Brier",
    "test_aurc": "AURC",
    "test_sel_acc@90": "SA@90",
    "test_coverage@risk10": "Cov@R10",
}


def format_cell(mean: float, std: float) -> str:
    return f"{mean:.4f} +/- {std:.4f}"


def aggregate_table(df: pd.DataFrame, methods: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for method in methods:
        sub = df[df["method_key"] == method]
        if sub.empty:
            raise ValueError(f"Missing method in {RESULT_DIR}: {method}")
        row = {"Method": METHOD_LABELS.get(method, method), "num_folds": len(sub)}
        for metric in metrics:
            values = sub[metric].astype(float)
            row[METRIC_LABELS[metric]] = format_cell(values.mean(), values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def load_summaries() -> pd.DataFrame:
    frames = []
    for method_key, filename in METHOD_FILES.items():
        path = RESULT_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing WiSig result JSON: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        frame = pd.DataFrame(payload["summaries"])
        frame["method_key"] = method_key
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_summaries()
    df.to_csv(OUTPUT_DIR / "all_fold_summaries.csv", index=False)

    main_table = aggregate_table(df, MAIN_METHODS, MAIN_METRICS)
    ablation_table = aggregate_table(df, ABLATION_METHODS, ABLATION_METRICS)

    main_table.to_csv(OUTPUT_DIR / "paper_table_main.csv", index=False, encoding="utf-8")
    ablation_table.to_csv(OUTPUT_DIR / "paper_table_ablation.csv", index=False, encoding="utf-8")

    with (OUTPUT_DIR / "paper_tables_plain.txt").open("w", encoding="utf-8") as f:
        f.write("MAIN COMPARISON\n")
        f.write(main_table.to_string(index=False))
        f.write("\n\nABLATION ANALYSIS\n")
        f.write(ablation_table.to_string(index=False))
        f.write("\n")

    print(f"Wrote tables to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
