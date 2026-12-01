from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from torch.utils.data import DataLoader
from torchvision import transforms

from data import (
    Normalize,
    load_compact_pkl_dataset,
    CrossReceiverDataset,
    MixedEnvironmentBatchSampler,
    add_source_receiver_ids,
    build_manysig_cross_receiver_arrays,
    remap_env_ids_for_split,
)
from train import (
    build_model,
    configure_torch_runtime,
    evaluate_closed_set,
    get_device,
    make_config,
    set_seed,
    train_one_epoch,
    validation_loss,
)
from ifbcl import Decoupled
from objectives import (
    supervised_contrastive_loss,
    cross_receiver_donor,
    cross_receiver_supcon,
    cross_covariance_penalty,
    grad_reverse,
    kl_to_standard_normal,
    ramp_weight,
)

METHODS = [
    ("ce", {"lambda_nce": 0.0, "lambda_cib_target": 0.0}),
    (
        "sigmix",
        {
            "use_sigmix": True,
            "sigmix_alpha": 0.4,
            "sigmix_mix_prob": 0.25,
            "sigmix_pair_mode": "same_label_cross_env",
            "sigmix_renormalize": False,
            "lambda_nce": 0.0,
            "lambda_cib_target": 0.0,
        },
    ),
    ("vfb", {"lambda_nce": 0.0, "lambda_cib_target": 0.001}),
    ("supcon", {"lambda_nce": 0.0, "lambda_supcon": 0.05, "lambda_cib_target": 0.0}),
    ("resupcon", {"lambda_nce": 0.05, "lambda_cib_target": 0.0}),
    ("ifbcl_shared", {"lambda_nce": 0.05, "lambda_cib_target": 0.001}),
    (
        "dann",
        {
            "lambda_nce": 0.0,
            "lambda_cib_target": 0.0,
            "lambda_env_adv_target": 0.05,
            "dg_domain": "day",
        },
    ),
    (
        "coral",
        {
            "lambda_nce": 0.0,
            "lambda_cib_target": 0.0,
            "lambda_coral_target": 1.0,
            "dg_domain": "day",
        },
    ),
    (
        "ifbcl",
        {
            "lambda_consistency": 0.0,
            "lambda_rx": 0.05,
            "lambda_stage_orth": 0.05,
            "lambda_tx_adv": 0.05,
            "donor_alpha": 0.5,
            "lambda_contrast": 0.05,
            "temperature": 0.1,
            "lambda_cib_target": 0.001,
            "warmup_epochs": 5,
            "detach_exchanged_nuisance": True,
            "exchange_mode": "strict_cross_receiver",
            "auxiliary_pool": "AvgPool1d(pool_stride,pool_stride)",
        },
    ),
]
SEEDS = [42, 142, 242]
# Frozen from the compact-release inventory, in the dataset Tx order.
MATCHED_DIFFRX_QUOTAS = (
    46,
    45,
    44,
    45,
    44,
    46,
    44,
    46,
    44,
    45,
    45,
    45,
    46,
    45,
    45,
    46,
    46,
    45,
    46,
    43,
    46,
    46,
    45,
    47,
)


def take_rows(source: dict, indices: np.ndarray, n_source: int) -> dict:
    out = {}
    for key, value in source.items():
        out[key] = (
            value[indices] if isinstance(value, np.ndarray) and len(value) == n_source else value
        )
    return out


def limit_per_class(arrays: dict, quotas: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    labels = arrays["labels"]
    selected = []
    for cls, quota in enumerate(quotas):
        idx = np.where(labels == cls)[0]
        if len(idx) < quota:
            raise ValueError(f"Class {cls} has {len(idx)} packets for quota {quota}")
        selected.extend(rng.choice(idx, size=quota, replace=False).tolist())
    selected = np.asarray(selected, dtype=np.int64)
    rng.shuffle(selected)
    return take_rows(arrays, selected, len(labels))


def add_nuisance_labels(
    train_arrays: dict, val_arrays: dict, test_arrays: dict | None, train_rx: list, all_rx: list
) -> int:
    if len(train_rx) > 1:
        values = np.unique(train_arrays["rx_ids"])
        lookup = {int(value): i for i, value in enumerate(values.tolist())}
        train_arrays["nuisance_local"] = np.asarray(
            [lookup[int(v)] for v in train_arrays["rx_ids"]], dtype=np.int64
        )
        n_classes = len(values)
    else:
        values = np.unique(train_arrays["day_ids"])
        lookup = {int(value): i for i, value in enumerate(values.tolist())}
        train_arrays["nuisance_local"] = np.asarray(
            [lookup[int(v)] for v in train_arrays["day_ids"]], dtype=np.int64
        )
        n_classes = len(values)
    val_arrays["nuisance_local"] = np.full(len(val_arrays["labels"]), -1, dtype=np.int64)
    if test_arrays is not None:
        test_arrays["nuisance_local"] = np.full(len(test_arrays["labels"]), -1, dtype=np.int64)
    return n_classes


def split_source(source: dict, seed: int, fraction: float = 0.2) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    n_source = len(source["labels"])
    val_idx, train_idx = [], []
    for cls in np.unique(source["labels"]):
        idx = np.where(source["labels"] == cls)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * fraction)))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return take_rows(source, np.asarray(train_idx, dtype=np.int64), n_source), take_rows(
        source, np.asarray(val_idx, dtype=np.int64), n_source
    )


def build_xrx_loaders(dataset, train_rx, test_rx, cfg, device, days=None, matched=False):
    days = list(days) if days is not None else list(dataset["capture_date_list"])
    all_rx = dataset["rx_list"]
    source = build_manysig_cross_receiver_arrays(
        dataset, cfg["known_tx"], train_rx, days, cfg["equalized"], None
    )
    if matched:
        source = limit_per_class(source, np.asarray(MATCHED_DIFFRX_QUOTAS), cfg["seed"])
    train_arrays, val_arrays = split_source(source, cfg["seed"])
    eval_days = ["DiffRx"] if matched else days
    test_arrays = build_manysig_cross_receiver_arrays(
        dataset, cfg["known_tx"], test_rx, eval_days, cfg["equalized"], None
    )
    train_arrays = remap_env_ids_for_split(train_arrays)
    val_arrays = remap_env_ids_for_split(val_arrays)
    test_arrays = remap_env_ids_for_split(test_arrays)
    train_arrays = add_source_receiver_ids(train_arrays, train_rx, all_rx)
    val_arrays = add_source_receiver_ids(val_arrays, train_rx, all_rx)
    test_arrays = add_source_receiver_ids(test_arrays, train_rx, all_rx)
    cfg["num_receiver_classes"] = max(1, len(train_rx))
    cfg["num_nuisance_classes"] = add_nuisance_labels(
        train_arrays, val_arrays, test_arrays, train_rx, all_rx
    )

    train_transform = transforms.Compose([Normalize()])
    eval_transform = transforms.Compose([Normalize()])
    train_ds = CrossReceiverDataset(train_arrays, transform=train_transform)
    val_ds = CrossReceiverDataset(val_arrays, transform=eval_transform)
    test_ds = CrossReceiverDataset(test_arrays, transform=eval_transform)
    sampler = MixedEnvironmentBatchSampler(
        train_arrays["env_ids"], cfg["batch_size"], seed=cfg["seed"], drop_last=False
    )
    kwargs = {"num_workers": 0, "pin_memory": device.type == "cuda"}
    loaders = {
        "train": DataLoader(train_ds, batch_sampler=sampler, **kwargs),
        "val": DataLoader(val_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **kwargs),
        "test": DataLoader(test_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **kwargs),
    }
    return loaders


def build_days_loaders(dataset, test_day, cfg, device):
    train_days = [day for day in dataset["capture_date_list"] if day != test_day]
    all_rx = dataset["rx_list"]
    source = build_manysig_cross_receiver_arrays(
        dataset, cfg["known_tx"], all_rx, train_days, cfg["equalized"], None
    )
    train_arrays, val_arrays = split_source(source, cfg["seed"])
    test_arrays = build_manysig_cross_receiver_arrays(
        dataset, cfg["known_tx"], all_rx, [test_day], cfg["equalized"], None
    )
    train_arrays = remap_env_ids_for_split(train_arrays)
    val_arrays = remap_env_ids_for_split(val_arrays)
    test_arrays = remap_env_ids_for_split(test_arrays)
    train_arrays = add_source_receiver_ids(train_arrays, all_rx, all_rx)
    val_arrays = add_source_receiver_ids(val_arrays, all_rx, all_rx)
    test_arrays = add_source_receiver_ids(test_arrays, all_rx, all_rx)
    cfg["num_receiver_classes"] = 1
    cfg["num_nuisance_classes"] = add_nuisance_labels(
        train_arrays, val_arrays, test_arrays, all_rx, all_rx
    )
    train_ds = CrossReceiverDataset(train_arrays, transform=transforms.Compose([Normalize()]))
    val_ds = CrossReceiverDataset(val_arrays, transform=transforms.Compose([Normalize()]))
    test_ds = CrossReceiverDataset(test_arrays, transform=transforms.Compose([Normalize()]))
    sampler = MixedEnvironmentBatchSampler(
        train_arrays["env_ids"], cfg["batch_size"], seed=cfg["seed"], drop_last=False
    )
    kwargs = {"num_workers": 0, "pin_memory": device.type == "cuda"}
    return {
        "train": DataLoader(train_ds, batch_sampler=sampler, **kwargs),
        "val": DataLoader(val_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **kwargs),
        "test": DataLoader(test_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **kwargs),
    }


def force_day_domain_labels(loaders, cfg):
    """Use the source capture day as the auxiliary domain for IFB-CL."""
    train_ds = loaders["train"].dataset
    source_days = np.asarray(train_ds.day, dtype=np.int64)
    unique_days = np.unique(source_days)
    day_map = {int(day): i for i, day in enumerate(unique_days.tolist())}
    domain = np.asarray([day_map[int(day)] for day in source_days], dtype=np.int64)
    train_ds.rx_local = domain
    train_ds.nuisance_local = domain.copy()
    cfg["num_receiver_classes"] = len(unique_days)
    cfg["num_nuisance_classes"] = len(unique_days)
    return len(unique_days)


def domain_batch_mode(domain, single_domain=False):
    if single_domain:
        return False, False
    _, counts = torch.unique(domain, return_counts=True)
    has_multiple = counts.numel() >= 2
    cross_receiver_feasible = has_multiple and 2 * int(counts.max()) <= len(domain)
    return True, cross_receiver_feasible


def build_decoupled_lora_loaders(
    dataset, cfg, device, task, train_rx=None, test_rx=None, test_day=None, days=None, matched=False
):
    if task == "xrx":
        loaders = build_xrx_loaders(
            dataset, train_rx, test_rx, cfg, device, days=days, matched=matched
        )
    else:
        loaders = build_days_loaders(dataset, test_day, cfg, device)
    domain_count = force_day_domain_labels(loaders, cfg)
    cfg["single_domain_fallback"] = domain_count < 2
    if cfg["single_domain_fallback"]:
        cfg["lambda_rx"] = 0.0
        cfg["exchange_mode"] = "uniform"
    return loaders


def decoupled_lora_objective(model, x, y, domain, cfg, epoch):
    out = model(x)
    z_f = out["z_f"]
    classifier = model.encoder.cls_head
    ce = torch.nn.functional.cross_entropy(
        classifier(out["mu_f"]), y, label_smoothing=cfg["label_smoothing"]
    )
    kl = kl_to_standard_normal(out["mu_f"], out["logvar_f"])
    kl = kl + kl_to_standard_normal(out["mu_c"], out["logvar_c"])
    has_domain_supervision, can_exchange = domain_batch_mode(
        domain, cfg.get("single_domain_fallback", False)
    )
    if not has_domain_supervision:
        rx_ce = z_f.new_zeros(())
        donor = torch.randperm(len(domain), device=domain.device)
    else:
        rx_ce = torch.nn.functional.cross_entropy(model.receiver_head(out["z_c"]), domain)
        if can_exchange:
            donor = cross_receiver_donor(domain)
        else:
            donor = torch.randperm(len(domain), device=domain.device)
    orth = cross_covariance_penalty(out["mu_f"].detach().float(), out["mu_c"].float())
    tx_adv = z_f.new_zeros(())
    if epoch >= cfg["warmup_epochs"]:
        tx_adv = torch.nn.functional.cross_entropy(
            model.emitter_adversary(
                grad_reverse(torch.nn.functional.normalize(out["mu_c"].float()), 1.0)
            ),
            y,
        )
    mixed = model.interact(z_f, out["z_c"][donor])
    projected = model.proj(mixed)
    if not can_exchange:
        contrast = supervised_contrastive_loss(projected, y, temperature=cfg["temperature"])
    else:
        contrast = cross_receiver_supcon(projected, y, domain, cfg["temperature"])
    loss = (
        ce
        + ramp_weight(epoch, cfg["lambda_cib_target"], cfg) * kl
        + cfg["lambda_contrast"] * contrast
        + cfg["lambda_rx"] * rx_ce
        + cfg["lambda_stage_orth"] * orth
        + cfg["lambda_tx_adv"] * tx_adv
    )
    return loss, float((domain[donor] != domain).float().mean().item())


def train_decoupled_lora_epoch(model, loader, optimizer, epoch, cfg, device, scaler):
    model.train()
    loss_sum = 0.0
    cross_sum = 0.0
    n = 0
    for batch in loader:
        x = batch["x"].float().to(device, non_blocking=True)
        y = batch["y"].long().to(device, non_blocking=True)
        domain = batch["rx_local"].long().to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=cfg["use_amp"] and device.type == "cuda"):
            loss, cross_fraction = decoupled_lora_objective(model, x, y, domain, cfg, epoch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        bs = len(y)
        loss_sum += float(loss.detach().item()) * bs
        cross_sum += cross_fraction * bs
        n += bs
    return {"loss": loss_sum / max(1, n), "exchange_cross_rx_fraction": cross_sum / max(1, n)}


def run_decoupled_lora_fold(
    dataset, cfg, device, task, train_rx=None, test_rx=None, test_day=None, days=None, matched=False
):
    cfg = copy.deepcopy(cfg)
    configure_torch_runtime(device, cfg)
    set_seed(cfg["seed"])
    loaders = build_decoupled_lora_loaders(
        dataset,
        cfg,
        device,
        task,
        train_rx=train_rx,
        test_rx=test_rx,
        test_day=test_day,
        days=days,
        matched=matched,
    )
    if task == "xrx":
        fold_name = f"train_{'-'.join(train_rx)}_test_{'-'.join(test_rx)}"
    else:
        fold_name = f"test_{test_day}"
    sizes = {f"n_{split}": len(loader.dataset) for split, loader in loaders.items()}
    model = Decoupled(len(dataset["tx_list"]), cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["use_amp"] and device.type == "cuda"))
    best_state, best_loss, best_epoch, bad = None, float("inf"), -1, 0
    train_history = []
    started = time.perf_counter()
    for epoch in range(cfg["epochs"]):
        train_history.append(
            train_decoupled_lora_epoch(
                model, loaders["train"], optimizer, epoch, cfg, device, scaler
            )
        )
        scheduler.step()
        val = validation_loss(model, loaders["val"], cfg, device)
        if val["loss"] < best_loss - 1e-4:
            best_loss, best_epoch, best_state, bad = (
                val["loss"],
                epoch + 1,
                copy.deepcopy(model.state_dict()),
                0,
            )
        else:
            bad += 1
        if cfg["early_stop_patience"] > 0 and bad >= cfg["early_stop_patience"]:
            break
    if best_state is None:
        raise RuntimeError(f"No finite validation loss for {fold_name}")
    model.load_state_dict(best_state)
    val = evaluate_closed_set(model, loaders["val"], cfg, device)
    test = evaluate_closed_set(model, loaders["test"], cfg, device)
    model_pool_stride = model.nuisance_encoder[6].stride[0]
    return {
        "fold": fold_name,
        "status": "complete",
        **sizes,
        "epochs_run": epoch + 1,
        "best_epoch": best_epoch,
        "domain_label": "capture_day",
        "num_source_domains": cfg["num_nuisance_classes"],
        "single_domain_fallback": bool(cfg.get("single_domain_fallback", False)),
        "pool_stride": int(model_pool_stride),
        "elapsed_seconds": time.perf_counter() - started,
        "exchange_cross_rx_fraction": float(
            np.mean([row["exchange_cross_rx_fraction"] for row in train_history])
        ),
        **{f"val_{k}": v for k, v in val.items() if k != "cache"},
        **{f"test_{k}": v for k, v in test.items() if k != "cache"},
        **calibration_metrics(val, test),
    }


def calibration_metrics(val, test):
    def part(cache):
        return cache["logits"].detach().double().cpu().numpy(), cache["labels"].cpu().numpy()

    def nll(logits, labels):
        return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]))

    val_x, val_y = part(val["cache"])
    fit = minimize_scalar(
        lambda log_t: nll(val_x / np.exp(log_t), val_y),
        bounds=(-4.0, 4.0),
        method="bounded",
    )
    if not fit.success:
        raise RuntimeError(f"Temperature optimization failed: {fit.message}")
    temperature = float(np.exp(fit.x))
    test_x, test_y = part(test["cache"])
    test_x /= temperature
    probs = softmax(test_x, axis=1)
    probs[np.arange(len(test_y)), test_y] -= 1
    return {
        "val_temperature": temperature,
        "test_calibrated_nll": nll(test_x, test_y),
        "test_calibrated_brier": float(np.square(probs).sum(axis=1).mean()),
    }


def run_fold(
    dataset, cfg, device, task, train_rx=None, test_rx=None, test_day=None, days=None, matched=False
):
    configure_torch_runtime(device, cfg)
    set_seed(cfg["seed"])
    if task == "xrx":
        loaders = build_xrx_loaders(
            dataset, train_rx, test_rx, cfg, device, days=days, matched=matched
        )
        fold_name = f"train_{'-'.join(train_rx)}_test_{'-'.join(test_rx)}"
    else:
        loaders = build_days_loaders(dataset, test_day, cfg, device)
        fold_name = f"test_{test_day}"
    sizes = {f"n_{split}": len(loader.dataset) for split, loader in loaders.items()}
    domain_count = cfg["num_nuisance_classes"]
    if cfg.get("dg_domain") == "day" and domain_count < 2:
        return {"fold": fold_name, "status": "not_applicable_single_day", **sizes}
    started = time.perf_counter()
    model = build_model(len(dataset["tx_list"]), cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(cfg.get("use_amp", False) and device.type == "cuda")
    )
    best_state, best_loss, best_epoch, bad = None, float("inf"), -1, 0
    for epoch in range(cfg["epochs"]):
        train_one_epoch(model, loaders["train"], optimizer, epoch, cfg, device, scaler)
        scheduler.step()
        val = evaluate_closed_set(model, loaders["val"], cfg, device)
        if val["loss"] < best_loss - 1e-4:
            best_loss, best_epoch, best_state, bad = (
                val["loss"],
                epoch + 1,
                copy.deepcopy(model.state_dict()),
                0,
            )
        else:
            bad += 1
        if bad >= cfg["early_stop_patience"]:
            break
    if best_state is None:
        raise RuntimeError(f"No finite validation loss for {fold_name}")
    model.load_state_dict(best_state)
    val = evaluate_closed_set(model, loaders["val"], cfg, device)
    test = evaluate_closed_set(model, loaders["test"], cfg, device)
    return {
        "fold": fold_name,
        "status": "complete",
        **sizes,
        "epochs_run": epoch + 1,
        "elapsed_seconds": time.perf_counter() - started,
        "best_epoch": best_epoch,
        **{f"val_{k}": v for k, v in val.items() if k != "cache"},
        **{f"test_{k}": v for k, v in test.items() if k != "cache"},
        **calibration_metrics(val, test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate LoRa transfer experiments.")
    parser.add_argument("--task", choices=["xrx", "days"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=[name for name, _ in METHODS], default="ifbcl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--regime", choices=["full", "same-day", "matched-day", "matched-multiday"], default="full"
    )
    parser.add_argument("--direction", choices=["both", "forward", "reverse"], default="both")
    parser.add_argument("--test-day")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.epochs != 50 and not args.smoke:
        parser.error("Use --smoke for a shortened run")
    if args.task == "days" and (args.regime != "full" or args.direction != "both"):
        parser.error("Receiver options apply only to --task xrx")
    if args.task == "xrx" and args.test_day:
        parser.error("--test-day applies only to --task days")
    dataset_name = Path(args.data).stem
    root = str(Path(args.data).parent) + os.sep
    dataset = load_compact_pkl_dataset(root, dataset_name)
    method_cfg = dict(dict(METHODS)[args.method])
    cfg = make_config(
        method_name=f"lora_{args.task}_{args.method}",
        seed=args.seed,
        data_root=root,
        dataset_name=dataset_name,
        signal_length=int(dataset.get("signal_length", 8192)),
        batch_size=128,
        eval_batch_size=512,
        epochs=args.epochs,
        early_stop_patience=8,
        train_max_sig_per_rx_day=0,
        selection_disent_penalty=0.0,
        allow_tf32=False,
        deterministic=True,
        **method_cfg,
    )
    device = get_device()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "xrx":
        folds = {"forward": ("Recv1", "Recv2"), "reverse": ("Recv2", "Recv1")}
        if args.regime == "matched-multiday" and args.direction != "forward":
            raise ValueError("Only Recv1 has recordings on multiple days")
        selected = folds if args.direction == "both" else [args.direction]
        days = ["DiffRx"] if args.regime in {"same-day", "matched-day"} else None
        tasks = [
            (
                name,
                {
                    "train_rx": [folds[name][0]],
                    "test_rx": [folds[name][1]],
                    "days": days,
                    "matched": args.regime.startswith("matched-"),
                },
            )
            for name in selected
        ]
    else:
        days = [args.test_day] if args.test_day else dataset["capture_date_list"]
        tasks = [(day, {"test_day": day}) for day in days]

    public_cfg = {k: v for k, v in cfg.items() if k not in {"data_root", "checkpoint_dir"}}
    for name, kwargs in tasks:
        path = out_dir / f"{dataset_name}_{args.regime}_{args.method}_s{args.seed}_{name}.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if (
                previous.get("method") != args.method
                or previous["cfg"] != public_cfg
                or previous["smoke"] != args.smoke
            ):
                raise ValueError(
                    f"Existing result has a different configuration or naming scheme: {path}"
                )
            print(f"SKIP {path.name}", flush=True)
            continue
        print(f"RUN {path.name}", flush=True)
        if args.method == "ifbcl":
            summary = run_decoupled_lora_fold(
                dataset, copy.deepcopy(cfg), device, args.task, **kwargs
            )
        else:
            summary = run_fold(dataset, copy.deepcopy(cfg), device, args.task, **kwargs)
        payload = {
            "method": args.method,
            "cfg": public_cfg,
            "regime": args.regime,
            "smoke": args.smoke,
            "summaries": [summary],
        }
        pending = path.with_suffix(".tmp")
        for key, value in summary.items():
            if isinstance(value, float) and not math.isfinite(value):
                if key.endswith("_env_probe_acc"):
                    summary[key] = None
                else:
                    raise ValueError(f"Non-finite {key} in {path.name}")
        pending.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        pending.replace(path)
        print(
            f"DONE {path.name} {summary['status']} {summary.get('elapsed_seconds', 0):.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
