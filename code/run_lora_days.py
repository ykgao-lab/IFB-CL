"""RFFP LoRa cross-day benchmark: leave-one-day-out, 24 available Tx x 5 days.

Methods: ce / sigmix / vfb / ifbcl, matching the final TIM table.
Protocol: for each held-out day, train on the other four days (val = 20%
per-Tx split of the training days), test on the held-out day. Same pipeline
as the WiSig runs (ResNet10, Adam, up to 50 epochs, patience 8, batch 128).

Usage: python code/run_lora_days.py <gpu> <start> <end> [dataset]
Tasks are indexed by method x seed; see METHODS/SEEDS.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))

import augmentations  # noqa: E402
from wisig_ifb_cl_experiment import (  # noqa: E402
    CrossReceiverDataset,
    MixedEnvironmentBatchSampler,
    build_manysig_cross_receiver_arrays,
    build_model,
    evaluate_closed_set,
    get_device,
    make_config,
    remap_env_ids_for_split,
    set_seed,
    subsample_train_per_rx_day,
    train_one_epoch,
)

DATA = os.environ.get("IFB_DATA_ROOT", ".")
DS = "lora_days"
OUT = Path(os.environ.get("IFB_RESULTS_DIR", Path(__file__).parent / "results"))
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    ("ce", "ce", {"lambda_nce": 0.0, "lambda_cib_target": 0.0}),
    ("sigmix", "sigmix", {"use_sigmix": True, "sigmix_alpha": 0.4, "sigmix_mix_prob": 0.25,
                          "sigmix_pair_mode": "same_label_cross_env", "sigmix_renormalize": False,
                          "lambda_nce": 0.0, "lambda_cib_target": 0.0}),
    ("vfb", "vfb", {"lambda_nce": 0.0, "lambda_cib_target": 0.001}),
    ("ifbcl", "ifbcl", {"lambda_nce": 0.05, "lambda_cib_target": 0.001}),
]
SEEDS = [42, 142, 242]


def build_loaders_days(dataset_meta, test_day, cfg, device):
    days = dataset_meta["capture_date_list"]
    train_days = [d for d in days if d != test_day]
    train_arrays = build_manysig_cross_receiver_arrays(
        dataset_meta, cfg["known_tx"], dataset_meta["rx_list"], train_days, cfg["equalized"], cfg["max_sig_per_combo"])
    # 20% per-Tx validation split of the training days
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    n_source = len(train_arrays["labels"])
    val_idx, train_idx = [], []
    for cls in np.unique(train_arrays["labels"]):
        cls_idx = np.where(train_arrays["labels"] == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * 0.2)))
        val_idx.extend(cls_idx[:n_val].tolist())
        train_idx.extend(cls_idx[n_val:].tolist())

    def take_rows(source, indices):
        out = {}
        index = np.asarray(indices, dtype=np.int64)
        for key, value in source.items():
            out[key] = value[index] if isinstance(value, np.ndarray) and len(value) == n_source else value
        return out

    val_arrays = take_rows(train_arrays, val_idx)
    train_arrays = take_rows(train_arrays, train_idx)
    test_arrays = build_manysig_cross_receiver_arrays(
        dataset_meta, cfg["known_tx"], dataset_meta["rx_list"], [test_day], cfg["equalized"], cfg["max_sig_per_combo"])
    train_arrays = remap_env_ids_for_split(train_arrays)
    val_arrays = remap_env_ids_for_split(val_arrays)
    test_arrays = remap_env_ids_for_split(test_arrays)
    train_arrays = subsample_train_per_rx_day(train_arrays, cfg.get("train_max_sig_per_rx_day"), seed=int(cfg.get("seed", 42)))
    cfg["num_train_env_classes"] = int(np.max(train_arrays["env_ids"]) + 1)

    train_transform = transforms.Compose([augmentations.Normalize()])
    test_transform = transforms.Compose([augmentations.Normalize()])
    train_ds = CrossReceiverDataset(train_arrays, transform=train_transform)
    val_ds = CrossReceiverDataset(val_arrays, transform=test_transform)
    test_ds = CrossReceiverDataset(test_arrays, transform=test_transform)
    sampler = MixedEnvironmentBatchSampler(train_arrays["env_ids"], cfg["batch_size"], seed=cfg["seed"])
    lk = {"num_workers": cfg["num_workers"], "pin_memory": bool(cfg.get("pin_memory", False) and device.type == "cuda")}
    loaders = {
        "train": DataLoader(train_ds, batch_sampler=sampler, **lk),
        "val": DataLoader(val_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **lk),
        "test": DataLoader(test_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **lk),
    }
    return loaders


def run_fold(dataset_meta, test_day, cfg, device):
    from wisig_ifb_cl_experiment import configure_torch_runtime
    cfg = copy.deepcopy(cfg)
    configure_torch_runtime(device, cfg)
    set_seed(cfg["seed"])
    loaders = build_loaders_days(dataset_meta, test_day, cfg, device)
    model = build_model(len(dataset_meta["tx_list"]), cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.get("use_amp", False) and device.type == "cuda"))
    best_state, best_score, best_epoch, bad_epochs = None, float("inf"), -1, 0
    patience = int(cfg.get("early_stop_patience", 0))
    for epoch in range(cfg["epochs"]):
        train_one_epoch(model, loaders["train"], optimizer, epoch, cfg, device, scaler)
        scheduler.step()
        val_stats = evaluate_closed_set(model, loaders["val"], cfg, device)
        score = val_stats["loss"] + 0.5 * val_stats["ece"] + cfg["selection_disent_penalty"] * (val_stats["disent_corr"] + max(0.0, val_stats["zf_env_probe_acc"]))
        is_better = score < best_score - 1e-4
        if is_better:
            best_score, best_epoch, best_state = score, epoch + 1, copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if patience > 0 and bad_epochs >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate_closed_set(model, loaders["test"], cfg, device)
    val_metrics = evaluate_closed_set(model, loaders["val"], cfg, device)
    return {
        "fold": f"test_{test_day}", "best_epoch": best_epoch,
        **{f"val_{k}": v for k, v in val_metrics.items() if k != "cache"},
        **{f"test_{k}": v for k, v in test_metrics.items() if k != "cache"},
    }


def main():
    import os
    gpu = sys.argv[1] if len(sys.argv) > 1 else "0"
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    end = int(sys.argv[3]) if len(sys.argv) > 3 else len(METHODS) * len(SEEDS)
    ds_name = sys.argv[4] if len(sys.argv) > 4 else DS
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from wisig_ifb_cl_experiment import inspect_compact_dataset

    dataset_meta = inspect_compact_dataset(DATA, ds_name, verbose=False)
    device = get_device()
    tasks = [(mi, si) for mi in range(len(METHODS)) for si in range(len(SEEDS))]
    for idx in range(start, min(end, len(tasks))):
        mi, si = tasks[idx]
        name, tag, overrides = METHODS[mi]
        seed = SEEDS[si]
        suffix = "" if ds_name == DS else f"_{ds_name}"
        out_json = OUT / f"days_{tag}_s{seed}{suffix}.json"
        if out_json.exists():
            print(f"[skip] {tag} s{seed}")
            continue
        cfg = make_config(method_name=f"days_{tag}", seed=seed, data_root=DATA, dataset_name=ds_name,
                          signal_length=8192, batch_size=128, eval_batch_size=1024, epochs=50,
                          train_max_sig_per_rx_day=0, **overrides)
        summaries = []
        for test_day in dataset_meta["capture_date_list"]:
            fold_cfg = copy.deepcopy(cfg)
            fold_cfg["seed"] = seed + dataset_meta["capture_date_list"].index(test_day)
            r = run_fold(dataset_meta, test_day, fold_cfg, device)
            summaries.append(r)
            print(f"  [{tag} s{seed}] {r['fold']}: test_acc={r['test_acc']:.4f} val_acc={r['val_acc']:.4f}", flush=True)
        out_json.write_text(json.dumps({"cfg": cfg, "summaries": summaries}, indent=2), encoding="utf-8")
        print(f"[done] {tag} s{seed} -> {out_json}", flush=True)
    print("ALL_DAYS_DONE", flush=True)


if __name__ == "__main__":
    main()
