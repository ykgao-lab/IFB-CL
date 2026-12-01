"""Train and evaluate WiSig receiver holdouts."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
from data import inspect_compact_dataset, make_receiver_folds
from model import DeployedClassifier
from ifbcl import BASE_SETTINGS, VARIANT_SETTINGS, run_fold as run_decoupled
from probes import held_out_pair_probe, probe_scores, source_probes
from train import make_config, run_one_fold

METHODS = {
    "ifbcl": BASE_SETTINGS,
    **VARIANT_SETTINGS,
    "ce": {},
    "sigmix": {"use_sigmix": True, "sigmix_mix_prob": 0.25},
    "supcon": {"lambda_supcon": 0.05},
    "ifbcl_shared": {"lambda_nce": 0.05, "lambda_cib_target": 0.001},
    "vfb": {"lambda_cib_target": 0.001},
    "vfb_supcon": {"lambda_supcon": 0.05, "lambda_cib_target": 0.001},
    "resupcon": {"lambda_nce": 0.05},
    "dann": {"lambda_env_adv_target": 0.05},
    "coral": {"lambda_coral_target": 1.0},
    "ifbcl_shared_crossrx": {
        "lambda_nce": 0.05,
        "lambda_cib_target": 0.001,
        "exchange_mode": "cross_receiver",
    },
}
PROBE_METHODS = {"ce", "vfb", "ifbcl_shared", "ifbcl"}
EXCHANGE_CONTROLS = VARIANT_SETTINGS.keys() | {"ifbcl_shared_crossrx"}
SEEDS = (42, 142, 242)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=["ifbcl"],
        help="Select one or more WiSig methods.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Export the selected inference model for each fold.",
    )
    parser.add_argument("--receivers", nargs="+", help="Evaluate only these held-out receiver IDs.")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or (args.epochs != 50 and not args.smoke):
        parser.error("Use --smoke for a shortened run")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    data_root = str(args.data.resolve().parent) + os.sep
    data = inspect_compact_dataset(data_root, args.data.stem, verbose=False)
    folds = make_receiver_folds(data, make_config(), args.receivers)
    if args.smoke:
        folds = folds[:1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Fit each method across the same split and repeat with three seeds.
    for method in args.methods:
        for seed in args.seeds:
            settings = {"lambda_nce": 0.0, "lambda_cib_target": 0.0, **METHODS[method]}
            cfg = make_config(
                data_root=data_root,
                dataset_name=args.data.stem,
                method_name=method,
                seed=seed,
                epochs=args.epochs,
                early_stop_patience=0,
                selection_min_delta=0.0,
                source_probe=method in PROBE_METHODS and not args.smoke,
                logit_cache_dir=str(out / "logits"),
                **settings,
            )
            public_cfg = {
                k: v
                for k, v in cfg.items()
                if k not in {"data_root", "logit_cache_dir", "checkpoint_dir"}
            }
            for fold in folds:
                name = f"{method}_s{seed}_{fold['name']}"
                path = out / f"{name}.json"
                if path.exists():
                    saved = json.loads(path.read_text(encoding="utf-8"))
                    if (
                        saved.get("method") != method
                        or saved["config"] != public_cfg
                        or saved["smoke"] != args.smoke
                    ):
                        raise ValueError(
                            f"Existing result has a different configuration or naming scheme: {path}"
                        )
                    required = (
                        ("exchange_cross_rx_fraction", "kl_f_nats")
                        if method in EXCHANGE_CONTROLS
                        else ()
                    )
                    if required and any(key not in saved["summary"] for key in required):
                        print(f"RE-RUN {name}: missing registered diagnostics", flush=True)
                    elif not (out / "logits" / f"{name}.npz").is_file():
                        raise FileNotFoundError(f"Result missing its logits cache: {path}")
                    elif not args.save_model or (out / "models" / (name + ".pt")).is_file():
                        continue
                print(f"RUN {name}", flush=True)
                fold_runner = (
                    run_decoupled
                    if method == "ifbcl" or method in VARIANT_SETTINGS
                    else run_one_fold
                )
                result = fold_runner(data, fold, cfg, device=device, verbose=True)
                summary = result["summary"]
                if cfg["source_probe"]:
                    probe_fn = source_probes if method == "ifbcl" else probe_scores
                    summary.update(
                        probe_fn(result["model"], result["loaders"]["probe"], cfg, device, seed)
                    )
                    summary.update(
                        held_out_pair_probe(result["val_cache"], result["test_cache"], seed)
                    )
                elif method == "resupcon":
                    logvar = result["test_cache"]["logvar_f"].float()
                    mu = result["test_cache"]["mu_f"].float()
                    summary["kl_f_nats"] = float(
                        0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1).mean()
                    )
                if method in EXCHANGE_CONTROLS:
                    history = result["history"]
                    summary["exchange_cross_rx_fraction"] = float(
                        np.mean([row["exchange_cross_rx_fraction"] for row in history])
                    )
                if method in EXCHANGE_CONTROLS:
                    cache = result["test_cache"]
                    for branch in ("f", "c"):
                        mu = cache[f"mu_{branch}"].float()
                        logvar = cache[f"logvar_{branch}"].float()
                        summary[f"kl_{branch}_nats"] = float(
                            0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1).mean()
                        )
                if any(
                    not math.isfinite(value)
                    for value in summary.values()
                    if isinstance(value, float)
                ):
                    raise ValueError(f"Non-finite metric in {name}")
                if args.save_model:
                    model_dir = out / "models"
                    model_dir.mkdir(exist_ok=True)
                    deployed = DeployedClassifier(result["model"].encoder).eval().cpu()
                    torch.jit.script(deployed).save(str(model_dir / (name + ".pt")))
                payload = {
                    "method": method,
                    "config": public_cfg,
                    "smoke": args.smoke,
                    "summary": summary,
                    "history": result["history"],
                }
                temporary = path.with_suffix(".tmp")
                temporary.write_text(
                    json.dumps(payload, allow_nan=False, indent=2), encoding="utf-8"
                )
                temporary.replace(path)
                print(f"DONE {name} epochs={len(result['history'])}", flush=True)
                del result


if __name__ == "__main__":
    run()
