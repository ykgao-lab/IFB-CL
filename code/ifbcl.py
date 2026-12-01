"""Decoupled invariant feature bottleneck with cross-receiver donors."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from data import build_loaders
from model import CE_SEI_Model, reparameterize
from objectives import (
    ProjectionHead,
    cross_receiver_donor,
    cross_receiver_supcon,
    cross_covariance_penalty,
    grad_reverse,
    kl_to_standard_normal,
    ramp_weight,
)
from train import configure_torch_runtime, evaluate_closed_set, set_seed, validation_loss

BASE_SETTINGS = {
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
    "auxiliary_pool": "AvgPool1d(8,8)",
    "deterministic": True,
    "allow_tf32": False,
}


VARIANT_SETTINGS = {
    "ifbcl_uniform": {**BASE_SETTINGS, "exchange_mode": "uniform"},
    "ifbcl_no_vfb": {**BASE_SETTINGS, "lambda_cib_target": 0.0},
    "ifbcl_vfb_0.0001": {**BASE_SETTINGS, "lambda_cib_target": 0.0001},
    "ifbcl_vfb_0.0005": {**BASE_SETTINGS, "lambda_cib_target": 0.0005},
    "ifbcl_vfb_0.005": {**BASE_SETTINGS, "lambda_cib_target": 0.005},
    "ifbcl_vfb_0.01": {**BASE_SETTINGS, "lambda_cib_target": 0.01},
}


class Decoupled(nn.Module):
    """Train two encoders and classify with the fingerprint mean."""

    def __init__(self, classes, cfg):
        super().__init__()
        d = cfg["latent_dim"]
        self.encoder = CE_SEI_Model(
            classes,
            backbone=cfg["backbone"],
            feature_dim=cfg["feature_dim"],
            latent_dim=d,
            resnet_dropout=cfg["resnet_dropout"],
        )
        del self.encoder.head_u
        self.alpha = cfg["donor_alpha"]
        self.proj = ProjectionHead(d, cfg["proj_dim"])
        self.receiver_head = nn.Linear(d, cfg["num_receiver_classes"])
        self.emitter_adversary = nn.Linear(d, classes)
        length = cfg.get("signal_length", 256)
        if length % 32:
            raise ValueError("Expected an input length divisible by 32")
        width = length // 32
        self.nuisance_encoder = nn.Sequential(
            nn.Conv1d(2, 16, 9, stride=2, padding=4),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AvgPool1d(width, width),
            nn.Flatten(),
            nn.Linear(32 * 8, 2 * d),
        )

    def predict(self, x):
        mu = self.encoder.head_f(self.encoder.backbone(x)).chunk(2, dim=1)[0]
        return self.encoder.cls_head(mu)

    def forward(self, x):
        params = {"f": self.encoder.head_f(self.encoder.backbone(x)), "c": self.nuisance_encoder(x)}
        out = {}
        for key, vector in params.items():
            mu, logvar = vector.chunk(2, dim=1)
            logvar = logvar.clamp(-10, 10)
            out["mu_" + key], out["logvar_" + key] = mu, logvar
            out["z_" + key] = reparameterize(mu, logvar) if self.training else mu
        if not self.training:
            out["logits"] = out["logits_mu"] = self.encoder.cls_head(out["mu_f"])
        return out

    def interact(self, fingerprint, donor):
        return fingerprint + self.alpha * donor.detach()


def _donor(rx, cfg):
    if cfg["exchange_mode"] == "uniform":
        return torch.randperm(len(rx), device=rx.device)
    if cfg["exchange_mode"] == "strict_cross_receiver":
        return cross_receiver_donor(rx)
    raise ValueError(f"Unknown decoupled donor mode: {cfg['exchange_mode']}")


def objective(model, x, y, rx, cfg, epoch):
    out = model(x)
    z = out["z_f"]
    classifier = model.encoder.cls_head
    ce = F.cross_entropy(classifier(out["mu_f"]), y, label_smoothing=cfg["label_smoothing"])
    kl = kl_to_standard_normal(out["mu_f"], out["logvar_f"])
    kl = kl + kl_to_standard_normal(out["mu_c"], out["logvar_c"])
    rx_ce = F.cross_entropy(model.receiver_head(out["z_c"]), rx)
    orth = cross_covariance_penalty(out["mu_f"].detach().float(), out["mu_c"].float())
    tx_adv = z.new_zeros(())
    if epoch >= cfg["warmup_epochs"]:
        tx_adv = F.cross_entropy(
            model.emitter_adversary(grad_reverse(F.normalize(out["mu_c"].float()), 1.0)), y
        )
    donor = _donor(rx, cfg)
    mixed = model.interact(z, out["z_c"][donor])
    projected = model.proj(mixed)
    contrast = cross_receiver_supcon(projected, y, rx, cfg["temperature"])
    consistency = (
        F.cross_entropy(classifier(mixed), y, label_smoothing=cfg["label_smoothing"])
        if cfg["method_name"] == "ifbcl"
        else z.new_zeros(())
    )
    loss = (
        ce
        + ramp_weight(epoch, cfg["lambda_cib_target"], cfg) * kl
        + cfg["lambda_contrast"] * contrast
        + cfg["lambda_rx"] * rx_ce
        + cfg["lambda_stage_orth"] * orth
        + cfg["lambda_tx_adv"] * tx_adv
        + cfg["lambda_consistency"] * consistency
    )
    cross_fraction = float((rx[donor] != rx).float().mean().item())
    return loss, (ce, kl, contrast, rx_ce, orth, tx_adv, consistency), cross_fraction


def train_epoch(model, loader, optimizer, epoch, cfg, device, scaler):
    model.train()
    sums = torch.zeros(8, device=device)
    n = 0
    fractions = []
    for batch in loader:
        x, y, rx = (batch[key].to(device, non_blocking=True) for key in ("x", "y", "rx_local"))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=cfg["use_amp"] and device.type == "cuda"):
            loss, parts, cross_fraction = objective(model, x, y, rx, cfg, epoch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        sums += torch.stack([loss.detach().float(), *[p.detach().float() for p in parts]]) * len(y)
        n += len(y)
        fractions.append(cross_fraction)
    keys = ("loss", "cls", "kl", "contrast", "rx_ce", "orth", "tx_adv", "consistency")
    out = dict(zip(keys, (sums / n).tolist()))
    out["exchange_cross_rx_fraction"] = float(np.mean(fractions)) if fractions else 0.0
    return out


def run_fold(data, fold, config, device, verbose=True):
    cfg = copy.deepcopy(config)
    expected = VARIANT_SETTINGS.get(cfg["method_name"], BASE_SETTINGS)
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError("Inconsistent IFB-CL configuration")
    if cfg["early_stop_patience"] or cfg["selection_min_delta"] or cfg["eval_test_every"]:
        raise ValueError("Fixed-50 validation-only selection is required")
    configure_torch_runtime(device, cfg)
    torch.use_deterministic_algorithms(True)
    set_seed(cfg["seed"])
    loaders, arrays = build_loaders(data, fold, cfg, device)
    model = Decoupled(len(data["tx_list"]), cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["use_amp"] and device.type == "cuda"))
    history, best, best_epoch, state = [], math.inf, None, -1
    for epoch in range(1, cfg["epochs"] + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        train = train_epoch(model, loaders["train"], optimizer, epoch - 1, cfg, device, scaler)
        if device.type == "cuda":
            torch.cuda.synchronize()
            train["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        train["train_seconds"] = time.perf_counter() - started
        scheduler.step()
        val = validation_loss(model, loaders["val"], cfg, device)
        if not all(math.isfinite(value) for value in (*train.values(), *val.values())):
            raise ArithmeticError("Non-finite IFB-CL metric")
        history.append({"epoch": epoch, **train, "val_loss": val["loss"], "val_acc": val["acc"]})
        if val["loss"] < best:
            best, best_epoch, state = val["loss"], epoch, copy.deepcopy(model.state_dict())
        if verbose:
            print(f"epoch={epoch:03d} val_loss={val['loss']:.4f} best={best_epoch}", flush=True)
    model.load_state_dict(state)
    val = evaluate_closed_set(model, loaders["val"], cfg, device)
    test = evaluate_closed_set(model, loaders["test"], cfg, device)
    summary = {
        "method_name": cfg["method_name"],
        "fold": fold["name"],
        "best_epoch": best_epoch,
        "best_selection_score": best,
        "train_rx": fold["train_rx"],
        "val_rx": fold["val_rx"],
        "test_rx": fold["test_rx"],
        "exchange_cross_rx_fraction": float(
            np.mean([row["exchange_cross_rx_fraction"] for row in history])
        ),
        **{f"val_{key}": value for key, value in val.items() if key != "cache"},
        **{f"test_{key}": value for key, value in test.items() if key != "cache"},
    }
    cache_dir = Path(cfg["logit_cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = f"{cfg['method_name']}_s{cfg['seed']}_{fold['name']}.npz"
    pending = (cache_dir / name).with_suffix(".tmp")
    with pending.open("wb") as handle:
        np.savez_compressed(
            handle,
            val_logits=val["cache"]["logits"].detach().cpu().numpy(),
            val_labels=val["cache"]["labels"].detach().cpu().numpy(),
            test_logits=test["cache"]["logits"].detach().cpu().numpy(),
            test_labels=test["cache"]["labels"].detach().cpu().numpy(),
        )
    pending.replace(cache_dir / name)
    return {
        "summary": summary,
        "model": model,
        "loaders": loaders,
        "history": history,
        "val_cache": val["cache"],
        "test_cache": test["cache"],
    }
