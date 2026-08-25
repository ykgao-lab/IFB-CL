from __future__ import annotations

import argparse
import os
from pathlib import Path


# Result names match the final TIM tables.
METHOD_PRESETS = {
    "ce_only": {
        "output_name": "wisig_ce_only.json",
        "config": {
            "method_name": "ce_only",
            "use_sigmix": False,
            "lambda_nce": 0.0,
            "lambda_cib_target": 0.0,
            "lambda_align_target": 0.0,
            "lambda_env_adv_target": 0.0,
            "lambda_env_cls": 0.0,
            "lambda_orth": 0.0,
        },
    },
    "sigmix": {
        "output_name": "wisig_sigmix.json",
        "config": {
            "method_name": "sigmix_style",
            "use_sigmix": True,
            "sigmix_alpha": 0.4,
            "sigmix_cross_env": True,
            "sigmix_pair_mode": "same_label_cross_env",
            "sigmix_mix_prob": 0.25,
            "sigmix_renormalize": False,
            "lambda_nce": 0.0,
            "lambda_cib_target": 0.0,
            "lambda_align_target": 0.0,
            "lambda_env_adv_target": 0.0,
            "lambda_env_cls": 0.0,
            "lambda_orth": 0.0,
        },
    },
    "vfb_only": {
        "output_name": "wisig_cib_only.json",
        "config": {
            "method_name": "cib_only",
            "use_sigmix": False,
            "lambda_nce": 0.0,
            "lambda_cib_target": 0.001,
            "lambda_align_target": 0.0,
            "lambda_env_adv_target": 0.0,
            "lambda_env_cls": 0.0,
            "lambda_orth": 0.0,
        },
    },
    "ifb_cl": {
        "output_name": "wisig_ours_cib_cf_nce.json",
        "config": {
            "method_name": "ours_cib_cf_nce",
            "use_sigmix": False,
            "lambda_nce": 0.05,
            "lambda_cib_target": 0.001,
            "lambda_align_target": 0.0,
            "lambda_env_adv_target": 0.0,
            "lambda_env_cls": 0.0,
            "lambda_orth": 0.0,
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WiSig receiver-held-out IFB-CL experiments.")
    parser.add_argument("--method", choices=["all", *METHOD_PRESETS.keys()], default="ifb_cl")
    parser.add_argument("--data-root", default=os.environ.get("WISIG_DATA_ROOT", "data/wisig"))
    parser.add_argument("--dataset-name", default=os.environ.get("WISIG_DATASET_NAME", "ManySig"))
    parser.add_argument("--output-dir", default="results/wisig")
    parser.add_argument("--test-rxs", nargs="*", default=None, help="Optional subset of held-out receivers.")
    parser.add_argument("--max-folds", type=int, default=None, help="Optional fold limit for smoke tests.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--train-max-sig-per-rx-day", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--signal-length", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--disable-main-transforms", action="store_true")
    parser.add_argument("--sigmix-alpha", type=float, default=None)
    parser.add_argument("--sigmix-mix-prob", type=float, default=None)
    parser.add_argument("--sigmix-pair-mode", choices=["random", "same_label_cross_env"], default=None)
    parser.add_argument("--sigmix-renormalize", action="store_true")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing result JSON.")
    return parser.parse_args()


def build_base_config(args: argparse.Namespace) -> dict:
    from wisig_ifb_cl_experiment import make_config

    return make_config(
        seed=args.seed,
        data_root=args.data_root,
        dataset_name=args.dataset_name,
        max_sig_per_combo=None,
        train_max_sig_per_rx_day=args.train_max_sig_per_rx_day,
        epochs=args.epochs,
        early_stop_patience=args.early_stop_patience,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        signal_length=args.signal_length,
        use_main_transforms=not args.disable_main_transforms,
        eval_test_every=0,
        eval_train_every=0,
        use_amp=not args.disable_amp,
        compile_model=False,
        num_workers=args.num_workers,
        save_checkpoints=False,
    )


def run_method(method_key: str, base_cfg: dict, args: argparse.Namespace) -> None:
    from wisig_ifb_cl_experiment import run_multi_fold

    preset = METHOD_PRESETS[method_key]
    cfg = dict(base_cfg)
    cfg.update(preset["config"])
    if method_key == "sigmix":
        if args.sigmix_alpha is not None:
            cfg["sigmix_alpha"] = args.sigmix_alpha
        if args.sigmix_mix_prob is not None:
            cfg["sigmix_mix_prob"] = args.sigmix_mix_prob
        if args.sigmix_pair_mode is not None:
            cfg["sigmix_pair_mode"] = args.sigmix_pair_mode
        if args.sigmix_renormalize:
            cfg["sigmix_renormalize"] = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / preset["output_name"]

    if output_json.exists() and not args.force:
        print(f"[skip] {method_key}: {output_json} already exists. Use --force to rerun.")
        return

    print(f"[run] {method_key} -> {output_json}")
    run_multi_fold(
        cfg,
        test_rxs=args.test_rxs,
        max_folds=args.max_folds,
        output_json=str(output_json),
        verbose=True,
    )


def main() -> None:
    args = parse_args()
    methods = list(METHOD_PRESETS) if args.method == "all" else [args.method]
    base_cfg = build_base_config(args)
    for method_key in methods:
        run_method(method_key, base_cfg, args)


if __name__ == "__main__":
    main()
