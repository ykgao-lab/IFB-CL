"""Shared training, validation and selective identification metrics."""

from __future__ import annotations

import copy
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from data import build_loaders
from model import CE_SEI_Model
from objectives import (
    ProjectionHead,
    supervised_contrastive_loss,
    ramp_weight,
    exchange_indices,
    kl_to_standard_normal,
    grad_reverse,
    deep_coral_by_receiver,
    make_sigmix_batch,
    soft_mixup_cross_entropy,
)


DEFAULT_CFG: Dict = {
    "seed": 42,
    "data_root": os.environ.get("WISIG_DATA_ROOT", "data/"),
    "dataset_name": os.environ.get("WISIG_DATASET_NAME", "ManySig"),
    "test_rx": None,
    "val_rx": None,
    "source_rx": None,
    "known_tx": None,
    "equalized": 0,
    "max_sig_per_combo": None,
    "train_max_sig_per_rx_day": 1000,
    "val_split_mode": "holdout_receiver",
    "val_fraction": 0.2,
    "batch_size": 512,
    "eval_batch_size": 1024,
    "num_workers": 0,
    "pin_memory": True,
    "epochs": 50,
    "early_stop_patience": 8,
    "warmup_epochs": 5,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "backbone": "resnet10",
    "signal_length": 256,
    "feature_dim": 256,
    "latent_dim": 128,
    "resnet_dropout": 0.20,
    "train_noise_std": 0.0,
    "use_main_transforms": True,
    "proj_dim": 128,
    "temperature": 0.1,
    "method_name": "ifb_cl",
    "use_sigmix": False,
    "sigmix_alpha": 0.4,
    "sigmix_cross_env": True,
    "sigmix_renormalize": False,
    "sigmix_mix_prob": 1.0,
    "sigmix_pair_candidates": 32,
    "sigmix_pair_mode": "same_label_cross_env",
    "lambda_cls": 1.0,
    "lambda_nce": 0.05,
    "lambda_cib_target": 0.001,
    "lambda_env_adv_target": 0.0,
    "lambda_orth": 0.0,
    "lambda_nuisance": 0.0,
    "lambda_tx_adv": 0.0,
    "detach_exchanged_nuisance": False,
    "exchange_mode": "uniform",
    "lambda_coral_target": 0.0,
    "lambda_supcon": 0.0,
    "label_smoothing": 0.05,
    "selection_disent_penalty": 0.05,
    "anneal_mode": "linear",
    "anneal_sharpness": 10.0,
    "ece_bins": 15,
    "use_amp": True,
    "allow_tf32": False,
    "deterministic": True,
    "compile_model": False,
    "eval_train_every": 0,
    "eval_test_every": 0,
    "save_checkpoints": False,
    "checkpoint_dir": "results/checkpoints",
}


def make_config(**overrides) -> Dict:
    cfg = copy.deepcopy(DEFAULT_CFG)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def _safe_name(value) -> str:
    text = str(value)
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in text)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return device


def configure_torch_runtime(device: torch.device, cfg: Dict) -> None:
    if device.type != "cuda":
        return
    allow_tf32 = bool(cfg.get("allow_tf32", True))
    deterministic = bool(cfg.get("deterministic", False))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


class CrossReceiverSEI(nn.Module):
    def __init__(self, class_num: int, cfg: Dict):
        super().__init__()
        self.encoder = CE_SEI_Model(
            class_num=class_num,
            backbone=cfg["backbone"],
            signal_length=cfg["signal_length"],
            feature_dim=cfg["feature_dim"],
            latent_dim=cfg["latent_dim"],
            resnet_dropout=cfg.get("resnet_dropout", 0.0),
        )
        self.proj = ProjectionHead(cfg["latent_dim"] * 2, out_dim=cfg["proj_dim"])
        self.proj_f = ProjectionHead(cfg["latent_dim"], out_dim=cfg["proj_dim"])
        num_rx = int(cfg.get("num_receiver_classes", 0))
        num_nuisance = int(cfg.get("num_nuisance_classes", num_rx))
        num_domains = num_nuisance if cfg.get("dg_domain") == "day" else num_rx
        self.env_adv_head = (
            nn.Sequential(
                nn.Linear(cfg["latent_dim"], cfg["latent_dim"]),
                nn.ReLU(inplace=True),
                nn.Linear(cfg["latent_dim"], num_domains),
            )
            if num_domains > 1 and cfg.get("lambda_env_adv_target", 0.0) > 0.0
            else None
        )
        self.tx_adv_head = nn.Linear(cfg["latent_dim"], class_num)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.encoder(x)
        out["z_c"] = out["z_u"]
        out["mu_c"] = out["mu_u"]
        out["logvar_c"] = out["logvar_u"]
        out["logits_mu"] = self.encoder.cls_head(out["mu_f"])
        return out


@torch.no_grad()
def compute_ece_from_logits(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    acc = pred.eq(labels)
    edges = torch.linspace(0, 1, n_bins + 1, device=logits.device)
    ece = torch.zeros((), device=logits.device)
    for i in range(n_bins):
        mask = (
            (conf > edges[i]) & (conf <= edges[i + 1])
            if i > 0
            else (conf >= edges[i]) & (conf <= edges[i + 1])
        )
        if mask.any():
            ece = ece + mask.float().mean() * torch.abs(
                acc[mask].float().mean() - conf[mask].mean()
            )
    return float(ece.item())


@torch.no_grad()
def mean_abs_cross_corr(z_f: torch.Tensor, z_c: torch.Tensor) -> float:
    if z_f.size(0) < 2:
        return float("nan")
    zf = (z_f - z_f.mean(dim=0, keepdim=True)) / z_f.std(dim=0, keepdim=True).clamp_min(1e-6)
    zc = (z_c - z_c.mean(dim=0, keepdim=True)) / z_c.std(dim=0, keepdim=True).clamp_min(1e-6)
    return float(((zf.t() @ zc) / max(1, zf.size(0) - 1)).abs().mean().item())


@torch.no_grad()
def centroid_probe_accuracy(features: torch.Tensor, labels: torch.Tensor) -> float:
    classes = labels.unique(sorted=True)
    if classes.numel() < 2:
        return float("nan")
    centers = torch.stack([features[labels == c].mean(dim=0) for c in classes], dim=0)
    # The small-matrix distance kernel requires float32 for half-precision inputs.
    if features.dtype in (torch.float16, torch.bfloat16) and max(len(features), len(centers)) <= 25:
        features, centers = features.float(), centers.float()
    pred = classes[torch.cdist(features, centers).argmin(dim=1)]
    return float((pred == labels).float().mean().item())


@torch.no_grad()
def brier_score_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    probs = F.softmax(logits, dim=1)
    target = F.one_hot(labels.long(), num_classes=probs.size(1)).float()
    return float((probs - target).pow(2).sum(dim=1).mean().item())


@torch.no_grad()
def selective_prediction_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    correct = pred.eq(labels).float()
    correct_sorted = correct[torch.argsort(conf, descending=True)]
    n = max(1, int(labels.numel()))
    counts = torch.arange(1, n + 1, device=logits.device, dtype=torch.float32)
    cumulative_acc = torch.cumsum(correct_sorted, dim=0) / counts
    risks = 1.0 - cumulative_acc
    coverages = counts / float(n)
    out = {"aurc": float(torch.trapezoid(risks, coverages).item())}
    for cov in (0.95, 0.90, 0.80, 0.70):
        k = max(1, int(round(cov * n)))
        out[f"sel_acc@{int(cov * 100)}"] = float(cumulative_acc[k - 1].item())
    for target_risk in (0.05, 0.10):
        feasible = coverages[risks <= target_risk]
        out[f"coverage@risk{int(target_risk * 100)}"] = (
            float(feasible.max().item()) if feasible.numel() else 0.0
        )
    out["mean_conf"] = float(conf.mean().item())
    return out


@torch.no_grad()
def collect_outputs(
    model: nn.Module, loader: DataLoader, cfg: Dict, device: torch.device
) -> Dict[str, torch.Tensor]:
    model.eval()
    all_logits, all_labels, all_zf, all_zc = [], [], [], []
    all_logvar_f, all_logvar_c = [], []
    all_rx, all_day, all_env, all_rx_local = [], [], [], []
    amp_enabled = bool(cfg.get("use_amp", False) and device.type == "cuda")
    for batch in loader:
        x = batch["x"].float().to(device, non_blocking=True)
        y = batch["y"].long().to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            out = model(x)
        all_logits.append(out.get("logits_mu", out["logits"]))
        all_labels.append(y)
        all_zf.append(out["mu_f"])
        all_zc.append(out["mu_c"])
        all_logvar_f.append(out["logvar_f"])
        all_logvar_c.append(out["logvar_c"])
        all_rx.append(batch["rx"].to(device, non_blocking=True))
        all_day.append(batch["day"].to(device, non_blocking=True))
        all_env.append(batch["env"].to(device, non_blocking=True))
        all_rx_local.append(batch["rx_local"].to(device, non_blocking=True))
    return {
        "logits": torch.cat(all_logits, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "z_f": torch.cat(all_zf, dim=0),
        "z_c": torch.cat(all_zc, dim=0),
        "mu_f": torch.cat(all_zf, dim=0),
        "logvar_f": torch.cat(all_logvar_f, dim=0),
        "mu_c": torch.cat(all_zc, dim=0),
        "logvar_c": torch.cat(all_logvar_c, dim=0),
        "rx": torch.cat(all_rx, dim=0),
        "day": torch.cat(all_day, dim=0),
        "env": torch.cat(all_env, dim=0),
        "rx_local": torch.cat(all_rx_local, dim=0),
    }


@torch.no_grad()
def evaluate_closed_set(model: nn.Module, loader: DataLoader, cfg: Dict, device: torch.device):
    cache = collect_outputs(model, loader, cfg, device)
    logits, labels = cache["logits"].float(), cache["labels"]
    probs = F.softmax(logits, dim=1)
    preds = probs.argmax(dim=1)
    selective = selective_prediction_metrics(logits, labels)
    return {
        "acc": float(accuracy_score(labels.cpu().numpy(), preds.cpu().numpy())),
        "macro_f1": float(f1_score(labels.cpu().numpy(), preds.cpu().numpy(), average="macro")),
        "ece": compute_ece_from_logits(logits, labels, cfg["ece_bins"]),
        "nll": float(F.cross_entropy(logits, labels).item()),
        "loss": float(F.cross_entropy(logits, labels).item()),
        "brier": brier_score_from_logits(logits, labels),
        "aurc": selective["aurc"],
        "sel_acc@95": selective["sel_acc@95"],
        "sel_acc@90": selective["sel_acc@90"],
        "sel_acc@80": selective["sel_acc@80"],
        "coverage@risk5": selective["coverage@risk5"],
        "coverage@risk10": selective["coverage@risk10"],
        "mean_conf": selective["mean_conf"],
        "disent_corr": mean_abs_cross_corr(cache["z_f"], cache["z_c"]),
        "zf_env_probe_acc": centroid_probe_accuracy(cache["z_f"], cache["env"]),
        "zc_env_probe_acc": centroid_probe_accuracy(cache["z_c"], cache["env"]),
        "cache": cache,
    }


@torch.no_grad()
def validation_loss(model, loader, cfg, device):
    model.eval()
    losses = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    n = 0
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=cfg["use_amp"] and device.type == "cuda"):
            predictor = getattr(model, "predict", None)
            logits = predictor(x) if callable(predictor) else model(x)["logits_mu"]
        losses += F.cross_entropy(logits.float(), y, reduction="sum")
        correct += logits.argmax(dim=1).eq(y).sum()
        n += y.numel()
    return {"loss": float(losses.item() / n), "acc": float(correct.item() / n)}


def build_model(class_num: int, cfg: Dict, device: torch.device) -> nn.Module:
    cfg["num_env_classes"] = int(cfg.get("num_train_env_classes", 0))
    model = CrossReceiverSEI(class_num=class_num, cfg=cfg).to(device)
    if cfg.get("compile_model", False) and hasattr(torch, "compile"):
        model = torch.compile(model, mode="reduce-overhead")
    return model


def train_one_epoch(
    model, loader, optimizer, epoch: int, cfg: Dict, device: torch.device, scaler=None
):
    model.train()
    meters = {
        k: 0.0
        for k in [
            "loss",
            "cls",
            "nce",
            "cib",
            "env_adv",
            "coral",
            "supcon",
            "sigmix_mixed_fraction",
            "sigmix_cross_env_fraction",
            "sigmix_same_label_fraction",
            "exchange_cross_rx_fraction",
        ]
    }
    meters["n"] = 0
    lambda_cib = ramp_weight(epoch, cfg["lambda_cib_target"], cfg)
    lambda_env_adv = ramp_weight(epoch, cfg["lambda_env_adv_target"], cfg)
    lambda_coral = ramp_weight(epoch, cfg.get("lambda_coral_target", 0.0), cfg)
    grl_progress = float(np.clip(epoch / max(1, cfg["epochs"] - 1), 0.0, 1.0))
    grl_scale = 2.0 / (1.0 + math.exp(-10.0 * grl_progress)) - 1.0
    amp_enabled = bool(cfg.get("use_amp", False) and device.type == "cuda")
    for batch in loader:
        x = batch["x"].float().to(device, non_blocking=True)
        y = batch["y"].long().to(device, non_blocking=True)
        env = batch["env"].long().to(device, non_blocking=True)
        rx_local = batch["rx_local"].long().to(device, non_blocking=True)
        nuisance_local = batch["nuisance_local"].long().to(device, non_blocking=True)
        dg_domain = nuisance_local if cfg.get("dg_domain") == "day" else rx_local
        if cfg.get("train_noise_std", 0.0) > 0:
            x = x + cfg["train_noise_std"] * torch.randn_like(x)
        if cfg.get("use_sigmix", False):
            x, y_a, y_b, lam_mix, sigmix_info = make_sigmix_batch(x, y, env, cfg, return_info=True)
        else:
            y_a, y_b, lam_mix = y, y, None
            sigmix_info = {
                "mixed_fraction": 0.0,
                "cross_env_fraction": 0.0,
                "same_label_fraction": 1.0,
            }

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            out = model(x)
            z_f, z_c = out["z_f"], out["z_c"]
            logits = out.get("logits_mu", out["logits"])
            if cfg.get("use_sigmix", False):
                l_cls = soft_mixup_cross_entropy(
                    logits, y_a, y_b, lam_mix, label_smoothing=cfg.get("label_smoothing", 0.0)
                )
            else:
                l_cls = F.cross_entropy(logits, y, label_smoothing=cfg.get("label_smoothing", 0.0))
            l_cib = (
                kl_to_standard_normal(out["mu_f"], out["logvar_f"])
                + kl_to_standard_normal(out["mu_c"], out["logvar_c"])
                if cfg.get("lambda_cib_target", 0.0) > 0.0
                else z_f.new_zeros(())
            )
            exchange_cross_rx = z_f.new_zeros(())
            l_nce = z_f.new_zeros(())
            if cfg.get("lambda_nce", 0.0) > 0.0:
                perm = exchange_indices(rx_local, cfg.get("exchange_mode", "uniform"))
                zc_exchange = z_c[perm]
                exchange_cross_rx = (rx_local[perm] != rx_local).float().mean()
                if cfg.get("detach_exchanged_nuisance", False):
                    zc_exchange = zc_exchange.detach()
                l_nce = supervised_contrastive_loss(
                    model.proj(torch.cat([z_f, zc_exchange], dim=1)),
                    y,
                    temperature=cfg["temperature"],
                )
            l_supcon = (
                supervised_contrastive_loss(model.proj_f(z_f), y, temperature=cfg["temperature"])
                if cfg.get("lambda_supcon", 0.0) > 0.0
                else z_f.new_zeros(())
            )
            l_coral = (
                deep_coral_by_receiver(z_f.float(), dg_domain)
                if lambda_coral > 0.0
                else z_f.new_zeros(())
            )
            l_env_adv = (
                F.cross_entropy(
                    model.env_adv_head(grad_reverse(z_f, grl_scale * lambda_env_adv)), dg_domain
                )
                if model.env_adv_head is not None and lambda_env_adv > 0.0
                else z_f.new_zeros(())
            )
            loss = (
                cfg["lambda_cls"] * l_cls
                + cfg["lambda_nce"] * l_nce
                + lambda_cib * l_cib
                + l_env_adv
                + lambda_coral * l_coral
                + cfg.get("lambda_supcon", 0.0) * l_supcon
            )

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        bs = x.size(0)
        for k, v in [
            ("loss", loss),
            ("cls", l_cls),
            ("nce", l_nce),
            ("cib", l_cib),
            ("env_adv", l_env_adv),
            ("coral", l_coral),
            ("supcon", l_supcon),
        ]:
            meters[k] += float(v.item()) * bs
        meters["sigmix_mixed_fraction"] += sigmix_info["mixed_fraction"] * bs
        meters["sigmix_cross_env_fraction"] += sigmix_info["cross_env_fraction"] * bs
        meters["sigmix_same_label_fraction"] += sigmix_info["same_label_fraction"] * bs
        meters["exchange_cross_rx_fraction"] += float(exchange_cross_rx.item()) * bs
        meters["n"] += bs
    for k in [
        "loss",
        "cls",
        "nce",
        "cib",
        "env_adv",
        "coral",
        "supcon",
        "sigmix_mixed_fraction",
        "sigmix_cross_env_fraction",
        "sigmix_same_label_fraction",
        "exchange_cross_rx_fraction",
    ]:
        meters[k] /= max(1, meters["n"])
    meters["lambda_cib"] = lambda_cib
    meters["lambda_env_adv"] = lambda_env_adv
    meters["lambda_coral"] = lambda_coral
    return meters


def run_one_fold(
    dataset_meta: Dict,
    fold: Dict,
    cfg: Dict,
    device: Optional[torch.device] = None,
    verbose: bool = True,
):
    cfg = copy.deepcopy(cfg)
    device = device or get_device()
    configure_torch_runtime(device, cfg)
    set_seed(cfg["seed"])
    loaders, arrays = build_loaders(dataset_meta, fold, cfg, device)
    if verbose:
        print(f"\n[fold] {fold['name']}")
        print(f"train_rx={fold['train_rx']} val_rx={fold['val_rx']} test_rx={fold['test_rx']}")
        sizes = f"sizes train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)}"
        if "test" in loaders:
            sizes += f" test={len(loaders['test'].dataset)}"
        print(sizes)
        if "subsample_info" in arrays["train"]:
            print(f"train subsample: {arrays['train']['subsample_info']}")

    model = build_model(len(dataset_meta["tx_list"]), cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler(
            "cuda", enabled=bool(cfg.get("use_amp", False) and device.type == "cuda")
        )
    else:
        # torch < 2.3: GradScaler lives under torch.cuda.amp without a device argument.
        scaler = torch.cuda.amp.GradScaler(
            enabled=bool(cfg.get("use_amp", False) and device.type == "cuda")
        )

    history, best_state, best_score, best_epoch, bad_epochs = [], None, float("inf"), -1, 0
    patience = int(cfg.get("early_stop_patience", 0))
    if cfg.get("eval_test_every", 0):
        raise ValueError("The test split is reserved for final evaluation")
    for epoch in range(cfg["epochs"]):
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        train_stats = train_one_epoch(
            model, loaders["train"], optimizer, epoch, cfg, device, scaler
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
            train_stats["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        train_stats["train_seconds"] = time.perf_counter() - started
        scheduler.step()
        val_stats = validation_loss(model, loaders["val"], cfg, device)
        score = val_stats["loss"]
        improved = score < best_score - cfg.get("selection_min_delta", 1e-4)
        if improved:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        row = {
            "epoch": epoch + 1,
            **train_stats,
            **{f"val_{k}": v for k, v in val_stats.items() if k != "cache"},
        }
        history.append(row)
        if verbose:
            print(
                f"epoch={epoch+1:03d} train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} val_acc={val_stats['acc']:.4f} best={best_epoch}",
                flush=True,
            )
        if patience > 0 and bad_epochs >= patience:
            if verbose:
                print(f"early stop at epoch={epoch+1}, best_epoch={best_epoch}")
            break

    if best_state is None:
        raise RuntimeError(f"No finite validation checkpoint for {fold['name']}")
    model.load_state_dict(best_state)
    val_metrics = evaluate_closed_set(model, loaders["val"], cfg, device)
    test_metrics = (
        evaluate_closed_set(model, loaders["test"], cfg, device) if "test" in loaders else None
    )
    cache_dir = cfg.get("logit_cache_dir")
    if cache_dir and test_metrics is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        name = f"{_safe_name(cfg['method_name'])}_s{cfg['seed']}_{_safe_name(fold['name'])}.npz"
        np.savez_compressed(
            cache_path / name,
            val_logits=val_metrics["cache"]["logits"].detach().cpu().numpy(),
            val_labels=val_metrics["cache"]["labels"].detach().cpu().numpy(),
            test_logits=test_metrics["cache"]["logits"].detach().cpu().numpy(),
            test_labels=test_metrics["cache"]["labels"].detach().cpu().numpy(),
        )
    summary = {
        "method_name": cfg["method_name"],
        "fold": fold["name"],
        "train_rx": fold["train_rx"],
        "val_rx": fold["val_rx"],
        "test_rx": fold["test_rx"],
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        **{f"val_{k}": v for k, v in val_metrics.items() if k != "cache"},
        **(
            {f"test_{k}": v for k, v in test_metrics.items() if k != "cache"}
            if test_metrics is not None
            else {}
        ),
    }
    if cfg.get("save_checkpoints", False):
        ckpt_dir = Path(cfg.get("checkpoint_dir", "results/checkpoints"))
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_name = f"{_safe_name(cfg['method_name'])}__{_safe_name(fold['name'])}.pt"
        ckpt_path = ckpt_dir / ckpt_name
        summary["checkpoint_path"] = str(ckpt_path)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "cfg": cfg,
                "fold": fold,
                "summary": summary,
                "best_epoch": best_epoch,
                "history": history,
            },
            ckpt_path,
        )
        if verbose:
            print(f"saved checkpoint: {ckpt_path}")
    return {
        "summary": summary,
        "history": history,
        "model": model,
        "loaders": loaders,
        "arrays": arrays,
        "cfg": cfg,
        "val_cache": val_metrics["cache"],
        "test_cache": test_metrics["cache"] if test_metrics is not None else None,
    }
