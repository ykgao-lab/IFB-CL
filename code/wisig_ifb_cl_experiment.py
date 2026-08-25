from __future__ import annotations

import copy
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

import augmentations
from data_utilities import load_compact_pkl_dataset
from losses import ProjectionHead, supervised_contrastive_loss
from model_CE_SEI import CE_SEI_Model


DEFAULT_CFG: Dict = {
    "seed": 42,
    "data_root": os.environ.get("WISIG_DATA_ROOT", "data/wisig"),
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
    "lambda_env_cls": 0.0,
    "lambda_orth": 0.0,
    "lambda_align_target": 0.0,
    "lambda_mmd_target": 0.0,
    "lambda_coral_target": 0.0,
    "lambda_supcon": 0.0,
    "lambda_simclr_target": 0.0,
    "simclr_noise_std": 0.02,
    "label_smoothing": 0.05,
    "selection_disent_penalty": 0.05,
    "anneal_mode": "linear",
    "anneal_sharpness": 10.0,
    "ece_bins": 15,
    "use_temperature_scaling": False,
    "calibration_lr": 1e-2,
    "calibration_steps": 100,
    "use_amp": True,
    "allow_tf32": True,
    "deterministic": False,
    "compile_model": False,
    "eval_train_every": 0,
    "eval_test_every": 0,
    "save_checkpoints": False,
    "checkpoint_dir": "results/checkpoints",
    "tsne_max_points": 2000,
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


def inspect_compact_dataset(data_root: str, dataset_name: str, verbose: bool = True):
    dataset = load_compact_pkl_dataset(data_root, dataset_name)
    if verbose:
        print("tx_list[:10]=", dataset["tx_list"][:10])
        print("rx_list=", dataset["rx_list"])
        print("capture_date_list=", dataset["capture_date_list"])
        print("equalized_list=", dataset["equalized_list"])
    return dataset


def resolve_items(items, available: Sequence):
    if items is None:
        return list(available)
    resolved = []
    for item in items:
        if isinstance(item, int):
            resolved.append(available[item])
        else:
            if item not in available:
                raise ValueError(f"{item!r} not found in available list: {available}")
            resolved.append(item)
    return resolved


def normalize_iq(signals: np.ndarray) -> np.ndarray:
    power = np.sqrt(np.mean(np.sum(signals ** 2, axis=-1), axis=-1))
    return signals / np.clip(power[:, None, None], 1e-8, None)


def build_manysig_cross_receiver_arrays(
    dataset: Dict,
    tx_items: Sequence,
    rx_items: Sequence,
    capture_days: Optional[Sequence] = None,
    equalized: int = 0,
    max_sig_per_combo: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    tx_available = dataset["tx_list"]
    rx_available = dataset["rx_list"]
    day_available = dataset["capture_date_list"]
    eq_available = dataset["equalized_list"]

    tx_names = resolve_items(tx_items, tx_available)
    rx_names = resolve_items(rx_items, rx_available)
    days = resolve_items(capture_days, day_available) if capture_days is not None else list(day_available)
    eq_idx = eq_available.index(equalized)

    sigs, labels, rx_ids, day_ids, env_ids = [], [], [], [], []
    env_lookup = {}
    for y, tx_name in enumerate(tx_names):
        tx_i = tx_available.index(tx_name)
        for rx_name in rx_names:
            rx_i = rx_available.index(rx_name)
            for day_name in days:
                day_i = day_available.index(day_name)
                arr = dataset["data"][tx_i][rx_i][day_i][eq_idx]
                if arr is None or len(arr) == 0:
                    continue
                if max_sig_per_combo is not None:
                    arr = arr[:max_sig_per_combo]

                env_key = (rx_name, day_name)
                env_lookup.setdefault(env_key, len(env_lookup))
                env_id = env_lookup[env_key]
                sigs.append(arr.astype(np.float32, copy=False))
                labels.append(np.full((len(arr),), y, dtype=np.int64))
                rx_ids.append(np.full((len(arr),), rx_i, dtype=np.int64))
                day_ids.append(np.full((len(arr),), day_i, dtype=np.int64))
                env_ids.append(np.full((len(arr),), env_id, dtype=np.int64))

    if not sigs:
        raise RuntimeError("No samples collected. Check tx/rx/day/equalized config.")

    signals = normalize_iq(np.concatenate(sigs, axis=0))
    return {
        "signals": np.transpose(signals, (0, 2, 1)).astype(np.float32, copy=False),
        "labels": np.concatenate(labels, axis=0),
        "rx_ids": np.concatenate(rx_ids, axis=0),
        "day_ids": np.concatenate(day_ids, axis=0),
        "env_ids": np.concatenate(env_ids, axis=0),
        "tx_names": tx_names,
        "rx_names": rx_names,
        "day_names": days,
        "env_lookup": env_lookup,
    }


def remap_env_ids_for_split(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    arrays = dict(arrays)
    unique_env = np.unique(arrays["env_ids"])
    env_map = {int(old): new for new, old in enumerate(unique_env.tolist())}
    arrays["env_ids"] = np.asarray([env_map[int(e)] for e in arrays["env_ids"]], dtype=np.int64)
    arrays["env_remap"] = env_map
    return arrays


def subsample_train_per_rx_day(arrays: Dict[str, np.ndarray], max_per_rx_day: Optional[int], seed: int = 42) -> Dict[str, np.ndarray]:
    """Randomly keep up to max_per_rx_day samples for each receiver-day pair.

    The quota is split as evenly as possible across transmitter labels inside
    each receiver-day group. Validation and test sets should stay full-sized;
    this function is intended for the training split only.
    """
    if max_per_rx_day is None:
        return arrays
    max_per_rx_day = int(max_per_rx_day)
    if max_per_rx_day <= 0:
        return arrays

    rng = np.random.default_rng(seed)
    keep = []
    rx_day_keys = sorted(set(zip(arrays["rx_ids"].tolist(), arrays["day_ids"].tolist())))
    for rx_id, day_id in rx_day_keys:
        group = np.where((arrays["rx_ids"] == rx_id) & (arrays["day_ids"] == day_id))[0]
        if len(group) <= max_per_rx_day:
            keep.extend(group.tolist())
            continue

        labels = arrays["labels"][group]
        classes = np.unique(labels)
        base = max_per_rx_day // len(classes)
        remainder = max_per_rx_day % len(classes)
        selected = []
        for j, cls in enumerate(classes):
            cls_idx = group[labels == cls]
            quota = base + (1 if j < remainder else 0)
            quota = min(quota, len(cls_idx))
            selected.extend(rng.choice(cls_idx, size=quota, replace=False).tolist())

        if len(selected) < max_per_rx_day:
            selected_set = set(selected)
            rest = np.asarray([idx for idx in group.tolist() if idx not in selected_set], dtype=np.int64)
            if len(rest) > 0:
                add_n = min(max_per_rx_day - len(selected), len(rest))
                selected.extend(rng.choice(rest, size=add_n, replace=False).tolist())
        keep.extend(selected)

    keep = np.asarray(keep, dtype=np.int64)
    rng.shuffle(keep)

    out = {}
    n = len(arrays["labels"])
    for k, v in arrays.items():
        out[k] = v[keep] if isinstance(v, np.ndarray) and len(v) == n else v
    out["subsample_info"] = {
        "train_max_sig_per_rx_day": max_per_rx_day,
        "original_size": int(n),
        "subsampled_size": int(len(keep)),
    }
    return out


def make_receiver_folds(dataset: Dict, cfg: Dict, test_rxs: Optional[Sequence] = None) -> List[Dict]:
    all_rx = list(dataset["rx_list"])
    rx_pool = resolve_items(cfg.get("source_rx"), all_rx) if cfg.get("source_rx") is not None else all_rx
    test_names = resolve_items(test_rxs, all_rx) if test_rxs is not None else rx_pool
    days = list(dataset["capture_date_list"])
    folds = []
    for test_rx in test_names:
        candidates = [rx for rx in rx_pool if rx != test_rx]
        if cfg.get("val_rx") is not None:
            val_rx = resolve_items(cfg["val_rx"], all_rx)[0]
            if val_rx == test_rx:
                raise ValueError("val_rx and test_rx must be different.")
        else:
            if len(candidates) >= 2:
                val_rx = candidates[0]
            elif len(rx_pool) == 2:
                # Two-receiver datasets (such as the supplied LoRa corpus)
                # use a temporal/within-source validation split; the target
                # receiver remains completely held out for testing.
                val_rx = []
            else:
                raise ValueError("Need at least two receivers for val/test split.")
        excluded = {test_rx}
        if val_rx:
            excluded.add(val_rx)
        train_rx = [rx for rx in rx_pool if rx not in excluded]
        if not val_rx:
            train_rx = candidates
        if not train_rx:
            raise ValueError(f"No train receivers left for test_rx={test_rx}, val_rx={val_rx}.")
        folds.append({
            "name": f"test_{test_rx}_val_{val_rx if val_rx else 'source_split'}",
            "train_rx": train_rx,
            "val_rx": [val_rx] if val_rx else [],
            "test_rx": [test_rx],
            "days": days,
        })
    return folds


class CrossReceiverDataset(Dataset):
    def __init__(self, arrays: Dict[str, np.ndarray], transform=None):
        self.x = arrays["signals"]
        self.y = arrays["labels"]
        self.rx = arrays["rx_ids"]
        self.day = arrays["day_ids"]
        self.env = arrays["env_ids"]
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx].copy()
        if self.transform is not None:
            x = self.transform(x)
        return {
            "x": torch.as_tensor(x, dtype=torch.float32),
            "y": torch.tensor(self.y[idx], dtype=torch.long),
            "rx": torch.tensor(self.rx[idx], dtype=torch.long),
            "day": torch.tensor(self.day[idx], dtype=torch.long),
            "env": torch.tensor(self.env[idx], dtype=torch.long),
        }


class MixedEnvironmentBatchSampler(Sampler[List[int]]):
    def __init__(self, env_ids: np.ndarray, batch_size: int, seed: int = 42, drop_last: bool = True):
        self.env_ids = np.asarray(env_ids)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = drop_last
        self.by_env = {}
        for idx, env_id in enumerate(self.env_ids):
            self.by_env.setdefault(int(env_id), []).append(idx)
        self.env_keys = sorted(self.by_env.keys())

    def __iter__(self):
        rng = np.random.default_rng(self.seed + torch.randint(0, 10_000, ()).item())
        local = {k: rng.permutation(v).tolist() for k, v in self.by_env.items()}
        pointers = {k: 0 for k in self.env_keys}
        available = True
        while available:
            batch = []
            env_cycle = rng.permutation(self.env_keys).tolist()
            while len(batch) < self.batch_size and env_cycle:
                for env_k in list(env_cycle):
                    ptr = pointers[env_k]
                    env_bucket = local[env_k]
                    if ptr < len(env_bucket):
                        batch.append(env_bucket[ptr])
                        pointers[env_k] += 1
                        if len(batch) >= self.batch_size:
                            break
                    else:
                        env_cycle.remove(env_k)
            if len(batch) == self.batch_size:
                yield batch
            elif len(batch) > 0 and not self.drop_last:
                yield batch
            available = any(pointers[k] < len(local[k]) for k in self.env_keys)

    def __len__(self):
        if self.drop_last:
            return len(self.env_ids) // self.batch_size
        return math.ceil(len(self.env_ids) / self.batch_size)


def build_loaders(dataset_meta: Dict, fold: Dict, cfg: Dict, device: torch.device):
    days = list(fold["days"])
    train_arrays = build_manysig_cross_receiver_arrays(
        dataset_meta, cfg["known_tx"], fold["train_rx"], days, cfg["equalized"], cfg["max_sig_per_combo"]
    )
    if fold["val_rx"]:
        val_arrays = build_manysig_cross_receiver_arrays(
            dataset_meta, cfg["known_tx"], fold["val_rx"], days, cfg["equalized"], cfg["max_sig_per_combo"]
        )
    else:
        # With only two receivers, reserve a deterministic per-class tail of
        # the source receiver for validation.  No target-receiver sample is
        # used for model selection.
        val_fraction = float(cfg.get("val_fraction", 0.2))
        rng = np.random.default_rng(int(cfg.get("seed", 42)))
        n_source = len(train_arrays["labels"])
        val_idx, train_idx = [], []
        for cls in np.unique(train_arrays["labels"]):
            cls_idx = np.where(train_arrays["labels"] == cls)[0]
            rng.shuffle(cls_idx)
            n_val = max(1, int(round(len(cls_idx) * val_fraction)))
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
        dataset_meta, cfg["known_tx"], fold["test_rx"], days, cfg["equalized"], cfg["max_sig_per_combo"]
    )
    train_arrays = remap_env_ids_for_split(train_arrays)
    val_arrays = remap_env_ids_for_split(val_arrays)
    test_arrays = remap_env_ids_for_split(test_arrays)
    train_arrays = subsample_train_per_rx_day(
        train_arrays,
        cfg.get("train_max_sig_per_rx_day"),
        seed=int(cfg.get("seed", 42)),
    )
    cfg["num_train_env_classes"] = int(np.max(train_arrays["env_ids"]) + 1)

    if cfg.get("use_main_transforms", True):
        train_transform = transforms.Compose([augmentations.Normalize(), augmentations.RandomFilter(30)])
        test_transform = transforms.Compose([augmentations.Normalize()])
    else:
        train_transform = None
        test_transform = None

    train_ds = CrossReceiverDataset(train_arrays, transform=train_transform)
    val_ds = CrossReceiverDataset(val_arrays, transform=test_transform)
    test_ds = CrossReceiverDataset(test_arrays, transform=test_transform)
    sampler = MixedEnvironmentBatchSampler(train_arrays["env_ids"], cfg["batch_size"], seed=cfg["seed"])

    loader_kwargs = {
        "num_workers": cfg["num_workers"],
        "pin_memory": bool(cfg.get("pin_memory", False) and device.type == "cuda"),
    }
    if cfg["num_workers"] > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})

    loaders = {
        "train": DataLoader(train_ds, batch_sampler=sampler, **loader_kwargs),
        "val": DataLoader(val_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **loader_kwargs),
        "test": DataLoader(test_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **loader_kwargs),
    }
    arrays = {"train": train_arrays, "val": val_arrays, "test": test_arrays}
    return loaders, arrays


def kl_to_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()


def shuffle_confounder(z_c: torch.Tensor) -> torch.Tensor:
    return z_c[torch.randperm(z_c.size(0), device=z_c.device)]


def ramp_weight(epoch: int, target: float, cfg: Dict) -> float:
    warm = cfg["warmup_epochs"]
    if epoch < warm:
        return 0.0
    progress = (epoch - warm) / max(1, cfg["epochs"] - warm)
    progress = float(np.clip(progress, 0.0, 1.0))
    if cfg["anneal_mode"] == "linear":
        return target * progress
    sharp = cfg["anneal_sharpness"]
    sig = 1.0 / (1.0 + math.exp(-sharp * (progress - 0.5)))
    sig0 = 1.0 / (1.0 + math.exp(-sharp * -0.5))
    sig1 = 1.0 / (1.0 + math.exp(-sharp * 0.5))
    return target * (sig - sig0) / max(sig1 - sig0, 1e-8)


class GradientReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.scale * grad_output, None


def grad_reverse(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return GradientReverseFn.apply(x, scale)


def cross_covariance_penalty(z_f: torch.Tensor, z_c: torch.Tensor) -> torch.Tensor:
    zf = z_f - z_f.mean(dim=0, keepdim=True)
    zc = z_c - z_c.mean(dim=0, keepdim=True)
    zf = zf / zf.std(dim=0, keepdim=True).clamp_min(1e-6)
    zc = zc / zc.std(dim=0, keepdim=True).clamp_min(1e-6)
    return ((zf.t() @ zc) / max(1, zf.size(0) - 1)).pow(2).mean()


def _pairwise_rbf_mmd(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.size(0) < 2 or y.size(0) < 2:
        return x.new_zeros(())
    with torch.no_grad():
        sample = torch.cat([x, y], dim=0)
        dist = torch.cdist(sample, sample).pow(2)
        bandwidth = torch.median(dist[dist > 0]).clamp_min(1e-6)
    k_xx = torch.exp(-torch.cdist(x, x).pow(2) / bandwidth)
    k_yy = torch.exp(-torch.cdist(y, y).pow(2) / bandwidth)
    k_xy = torch.exp(-torch.cdist(x, y).pow(2) / bandwidth)
    return k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()


def class_conditional_mmd(z_f: torch.Tensor, labels: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
    losses = []
    for cls in labels.unique():
        cls_mask = labels == cls
        envs = env[cls_mask].unique()
        if envs.numel() < 2:
            continue
        groups = [z_f[cls_mask & (env == e)] for e in envs]
        groups = [g for g in groups if g.size(0) >= 2]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                losses.append(_pairwise_rbf_mmd(groups[i], groups[j]))
    return torch.stack(losses).mean() if losses else z_f.new_zeros(())


def _covariance(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=0, keepdim=True)
    return (x.t() @ x) / max(1, x.size(0) - 1)


def class_conditional_coral(z_f: torch.Tensor, labels: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
    losses = []
    dim = max(1, z_f.size(1))
    for cls in labels.unique():
        cls_mask = labels == cls
        envs = env[cls_mask].unique()
        if envs.numel() < 2:
            continue
        groups = [z_f[cls_mask & (env == e)] for e in envs]
        groups = [g for g in groups if g.size(0) >= 2]
        covs = [_covariance(g) for g in groups]
        for i in range(len(covs)):
            for j in range(i + 1, len(covs)):
                losses.append((covs[i] - covs[j]).pow(2).mean() / (4.0 * dim * dim))
    return torch.stack(losses).mean() if losses else z_f.new_zeros(())


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    if z1.size(0) < 2 or z2.size(0) < 2:
        return z1.new_zeros(())
    if z1.shape != z2.shape:
        raise ValueError(f"Expected paired views with same shape, got {tuple(z1.shape)} and {tuple(z2.shape)}")
    bsz = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    logits = (z @ z.t()) / max(float(temperature), 1e-6)
    diag = torch.eye(2 * bsz, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(diag, torch.finfo(logits.dtype).min)
    targets = torch.arange(2 * bsz, device=z.device)
    targets = (targets + bsz) % (2 * bsz)
    return F.cross_entropy(logits, targets)


def class_conditional_env_alignment(z_f: torch.Tensor, labels: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
    losses = []
    for cls in labels.unique():
        cls_mask = labels == cls
        envs = env[cls_mask].unique()
        if envs.numel() < 2:
            continue
        cls_center = z_f[cls_mask].mean(dim=0)
        for env_id in envs:
            group = z_f[cls_mask & (env == env_id)]
            if group.size(0) > 0:
                losses.append((group.mean(dim=0) - cls_center).pow(2).mean())
    return torch.stack(losses).mean() if losses else z_f.new_zeros(())


def soft_mixup_cross_entropy(logits: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    loss_a = F.cross_entropy(logits, y_a, reduction="none")
    loss_b = F.cross_entropy(logits, y_b, reduction="none")
    return (lam * loss_a + (1.0 - lam) * loss_b).mean()


def make_sigmix_batch(x: torch.Tensor, y: torch.Tensor, env: torch.Tensor, cfg: Dict, return_info: bool = False):
    """SigMix-style cross-domain linear interpolation inside a training batch.

    The pairing prefers samples from different receiver-day environments when
    available. This is a local reimplementation for fair comparison under the
    same WiSig protocol, not a verbatim copy of the authors' code.
    """
    alpha = float(cfg.get("sigmix_alpha", 0.4))
    mix_prob = float(cfg.get("sigmix_mix_prob", 1.0))
    if alpha <= 0 or x.size(0) < 2 or mix_prob <= 0:
        lam = torch.ones(x.size(0), device=x.device)
        output = (x, y, y, lam)
        return (*output, {"mixed_fraction": 0.0, "cross_env_fraction": 0.0, "same_label_fraction": 1.0}) if return_info else output

    n = x.size(0)
    perm = torch.randperm(n, device=x.device)
    pair_mode = str(cfg.get("sigmix_pair_mode", "random"))
    if pair_mode == "same_label_cross_env":
        # Prefer identity-preserving cross-domain pairs.  This is the useful
        # RF analogue of SigMix: receiver/date effects are interpolated while
        # the transmitter fingerprint is kept fixed.
        perm = torch.full((n,), -1, dtype=torch.long, device=x.device)
        for cls in y.unique(sorted=False).tolist():
            cls_idx = torch.where(y == cls)[0]
            if cls_idx.numel() < 2:
                continue
            # A cyclic assignment within each class is vectorized and avoids
            # one GPU synchronization per sample.
            shuffled = cls_idx[torch.randperm(cls_idx.numel(), device=x.device)]
            if env.unique().numel() > 1:
                ordered = shuffled[torch.argsort(env[shuffled], stable=True)]
                counts = torch.bincount(env[ordered])
                offset = min(cls_idx.numel() - 1, int(counts.max().item()))
                perm[ordered] = ordered.roll(max(1, offset))
            else:
                perm[shuffled] = shuffled.roll(1)
        missing = perm < 0
        if missing.any():
            missing_idx = torch.where(missing)[0]
            perm[missing_idx] = torch.roll(missing_idx, shifts=1)
    elif cfg.get("sigmix_cross_env", True) and env.unique().numel() > 1:
        # Build a genuine cross-environment assignment.  The previous
        # implementation only shuffled already-matching pairs, so it could
        # never improve the receiver/day coverage of the permutation.
        base = torch.randperm(n, device=x.device)
        ordered = base[torch.argsort(env[base], stable=True)]
        offsets = torch.randperm(n - 1, device=x.device)[: max(1, int(cfg.get("sigmix_pair_candidates", 32)))] + 1
        best_same = n + 1
        best_partner = None
        for offset in offsets.tolist():
            partner = ordered.roll(int(offset))
            same = int((env[ordered] == env[partner]).sum().item())
            if same < best_same:
                best_same = same
                best_partner = partner
                if same == 0:
                    break
        perm = torch.empty_like(ordered)
        perm[ordered] = best_partner
    elif n > 1:
        # Avoid self-pairs even when the batch contains one environment.
        perm = torch.roll(perm, shifts=1)

    beta = torch.distributions.Beta(alpha, alpha)
    lam = beta.sample((x.size(0),)).to(device=x.device, dtype=x.dtype)
    if mix_prob < 1.0:
        active = torch.rand(n, device=x.device) < mix_prob
        lam = torch.where(active, lam, torch.ones_like(lam))
    lam_x = lam.view(-1, 1, 1)
    mixed_x = lam_x * x + (1.0 - lam_x) * x[perm]
    if cfg.get("sigmix_renormalize", True):
        power = torch.sqrt(torch.mean(torch.sum(mixed_x.pow(2), dim=1), dim=1)).clamp_min(1e-6)
        mixed_x = mixed_x / power.view(-1, 1, 1)
    output = (mixed_x, y, y[perm], lam)
    if not return_info:
        return output
    mixed = lam < 1.0 - 1e-7
    info = {
        "mixed_fraction": float(mixed.float().mean().item()),
        "cross_env_fraction": float((env[perm] != env).float().mean().item()),
        "same_label_fraction": float((y[perm] == y).float().mean().item()),
    }
    return *output, info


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
        num_env = int(cfg.get("num_env_classes", 0))
        self.env_adv_head = nn.Linear(cfg["latent_dim"], num_env) if num_env > 1 else None
        self.env_head = nn.Linear(cfg["latent_dim"], num_env) if num_env > 1 else None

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
        mask = (conf > edges[i]) & (conf <= edges[i + 1]) if i > 0 else (conf >= edges[i]) & (conf <= edges[i + 1])
        if mask.any():
            ece = ece + mask.float().mean() * torch.abs(acc[mask].float().mean() - conf[mask].mean())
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
        out[f"coverage@risk{int(target_risk * 100)}"] = float(feasible.max().item()) if feasible.numel() else 0.0
    out["mean_conf"] = float(conf.mean().item())
    return out


@torch.no_grad()
def collect_outputs(model: nn.Module, loader: DataLoader, cfg: Dict, device: torch.device) -> Dict[str, torch.Tensor]:
    model.eval()
    all_logits, all_labels, all_zf, all_zc = [], [], [], []
    all_rx, all_day, all_env = [], [], []
    amp_enabled = bool(cfg.get("use_amp", False) and device.type == "cuda")
    for batch in loader:
        x = batch["x"].float().to(device, non_blocking=True)
        y = batch["y"].long().to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            out = model(x)
        all_logits.append(out.get("logits_mu", out["logits"]))
        all_labels.append(y)
        all_zf.append(out["z_f"])
        all_zc.append(out["z_c"])
        all_rx.append(batch["rx"].to(device, non_blocking=True))
        all_day.append(batch["day"].to(device, non_blocking=True))
        all_env.append(batch["env"].to(device, non_blocking=True))
    return {
        "logits": torch.cat(all_logits, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "z_f": torch.cat(all_zf, dim=0),
        "z_c": torch.cat(all_zc, dim=0),
        "rx": torch.cat(all_rx, dim=0),
        "day": torch.cat(all_day, dim=0),
        "env": torch.cat(all_env, dim=0),
    }


@torch.no_grad()
def evaluate_closed_set(model: nn.Module, loader: DataLoader, cfg: Dict, device: torch.device):
    cache = collect_outputs(model, loader, cfg, device)
    logits, labels = cache["logits"], cache["labels"]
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


def build_model(class_num: int, cfg: Dict, device: torch.device) -> nn.Module:
    cfg["num_env_classes"] = int(cfg.get("num_train_env_classes", 0))
    model = CrossReceiverSEI(class_num=class_num, cfg=cfg).to(device)
    if cfg.get("compile_model", False) and hasattr(torch, "compile"):
        model = torch.compile(model, mode="reduce-overhead")
    return model


def train_one_epoch(model, loader, optimizer, epoch: int, cfg: Dict, device: torch.device, scaler=None):
    model.train()
    meters = {k: 0.0 for k in ["loss", "cls", "nce", "cib", "env_adv", "env_cls", "orth", "align", "mmd", "coral", "supcon", "simclr", "sigmix_mixed_fraction", "sigmix_cross_env_fraction", "sigmix_same_label_fraction"]}
    meters["n"] = 0
    lambda_cib = ramp_weight(epoch, cfg["lambda_cib_target"], cfg)
    lambda_env_adv = ramp_weight(epoch, cfg["lambda_env_adv_target"], cfg)
    lambda_align = ramp_weight(epoch, cfg["lambda_align_target"], cfg)
    lambda_mmd = ramp_weight(epoch, cfg.get("lambda_mmd_target", 0.0), cfg)
    lambda_coral = ramp_weight(epoch, cfg.get("lambda_coral_target", 0.0), cfg)
    lambda_simclr = ramp_weight(epoch, cfg.get("lambda_simclr_target", 0.0), cfg)
    amp_enabled = bool(cfg.get("use_amp", False) and device.type == "cuda")
    for batch in loader:
        x = batch["x"].float().to(device, non_blocking=True)
        y = batch["y"].long().to(device, non_blocking=True)
        env = batch["env"].long().to(device, non_blocking=True)
        if cfg.get("train_noise_std", 0.0) > 0:
            x = x + cfg["train_noise_std"] * torch.randn_like(x)
        if cfg.get("use_sigmix", False):
            x, y_a, y_b, lam_mix, sigmix_info = make_sigmix_batch(x, y, env, cfg, return_info=True)
        else:
            y_a, y_b, lam_mix = y, y, None
            sigmix_info = {"mixed_fraction": 0.0, "cross_env_fraction": 0.0, "same_label_fraction": 1.0}

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            out = model(x)
            z_f, z_c = out["z_f"], out["z_c"]
            logits = out.get("logits_mu", out["logits"])
            if cfg.get("use_sigmix", False):
                l_cls = soft_mixup_cross_entropy(logits, y_a, y_b, lam_mix)
            else:
                l_cls = F.cross_entropy(logits, y, label_smoothing=cfg.get("label_smoothing", 0.0))
            l_cib = (
                kl_to_standard_normal(out["mu_f"], out["logvar_f"]) + kl_to_standard_normal(out["mu_c"], out["logvar_c"])
                if cfg.get("lambda_cib_target", 0.0) > 0.0
                else z_f.new_zeros(())
            )
            l_nce = (
                supervised_contrastive_loss(model.proj(torch.cat([z_f, shuffle_confounder(z_c)], dim=1)), y, temperature=cfg["temperature"])
                if cfg.get("lambda_nce", 0.0) > 0.0
                else z_f.new_zeros(())
            )
            l_supcon = (
                supervised_contrastive_loss(model.proj(torch.cat([z_f, z_c], dim=1)), y, temperature=cfg["temperature"])
                if cfg.get("lambda_supcon", 0.0) > 0.0
                else z_f.new_zeros(())
            )
            l_orth = cross_covariance_penalty(z_f, z_c) if cfg.get("lambda_orth", 0.0) > 0.0 else z_f.new_zeros(())
            l_align = class_conditional_env_alignment(z_f, y, env) if lambda_align > 0.0 else z_f.new_zeros(())
            l_mmd = class_conditional_mmd(z_f, y, env) if lambda_mmd > 0.0 else z_f.new_zeros(())
            l_coral = class_conditional_coral(z_f, y, env) if lambda_coral > 0.0 else z_f.new_zeros(())
            if lambda_simclr > 0.0:
                noise_std = float(cfg.get("simclr_noise_std", 0.02))
                x_view = x + noise_std * torch.randn_like(x) if noise_std > 0 else x
                out_view = model(x_view)
                z_view = out_view["z_f"]
                l_simclr = nt_xent_loss(model.proj(torch.cat([z_f, z_c], dim=1)), model.proj(torch.cat([z_view, out_view["z_c"]], dim=1)), temperature=cfg["temperature"])
            else:
                l_simclr = z_f.new_zeros(())
            l_env_adv = (
                F.cross_entropy(model.env_adv_head(grad_reverse(z_f, 1.0)), env)
                if model.env_adv_head is not None and lambda_env_adv > 0.0
                else z_f.new_zeros(())
            )
            l_env_cls = (
                F.cross_entropy(model.env_head(z_c), env)
                if model.env_head is not None and cfg.get("lambda_env_cls", 0.0) > 0.0
                else z_f.new_zeros(())
            )
            loss = (
                cfg["lambda_cls"] * l_cls
                + cfg["lambda_nce"] * l_nce
                + lambda_cib * l_cib
                + lambda_env_adv * l_env_adv
                + cfg["lambda_env_cls"] * l_env_cls
                + cfg["lambda_orth"] * l_orth
                + lambda_align * l_align
                + lambda_mmd * l_mmd
                + lambda_coral * l_coral
                + cfg.get("lambda_supcon", 0.0) * l_supcon
                + lambda_simclr * l_simclr
            )

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = x.size(0)
        for k, v in [("loss", loss), ("cls", l_cls), ("nce", l_nce), ("cib", l_cib), ("env_adv", l_env_adv), ("env_cls", l_env_cls), ("orth", l_orth), ("align", l_align), ("mmd", l_mmd), ("coral", l_coral), ("supcon", l_supcon), ("simclr", l_simclr)]:
            meters[k] += float(v.item()) * bs
        meters["sigmix_mixed_fraction"] += sigmix_info["mixed_fraction"] * bs
        meters["sigmix_cross_env_fraction"] += sigmix_info["cross_env_fraction"] * bs
        meters["sigmix_same_label_fraction"] += sigmix_info["same_label_fraction"] * bs
        meters["n"] += bs
    for k in ["loss", "cls", "nce", "cib", "env_adv", "env_cls", "orth", "align", "mmd", "coral", "supcon", "simclr", "sigmix_mixed_fraction", "sigmix_cross_env_fraction", "sigmix_same_label_fraction"]:
        meters[k] /= max(1, meters["n"])
    meters["lambda_cib"] = lambda_cib
    meters["lambda_env_adv"] = lambda_env_adv
    meters["lambda_align"] = lambda_align
    meters["lambda_mmd"] = lambda_mmd
    meters["lambda_coral"] = lambda_coral
    meters["lambda_simclr"] = lambda_simclr
    return meters


def run_one_fold(dataset_meta: Dict, fold: Dict, cfg: Dict, device: Optional[torch.device] = None, verbose: bool = True):
    cfg = copy.deepcopy(cfg)
    device = device or get_device()
    configure_torch_runtime(device, cfg)
    set_seed(cfg["seed"])
    loaders, arrays = build_loaders(dataset_meta, fold, cfg, device)
    if verbose:
        print(f"\n[fold] {fold['name']}")
        print(f"train_rx={fold['train_rx']} val_rx={fold['val_rx']} test_rx={fold['test_rx']}")
        print(f"sizes train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)} test={len(loaders['test'].dataset)}")
        if 'subsample_info' in arrays['train']:
            print(f"train subsample: {arrays['train']['subsample_info']}")

    model = build_model(len(dataset_meta["tx_list"]), cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.get("use_amp", False) and device.type == "cuda"))
    else:
        # torch < 2.3: GradScaler lives under torch.cuda.amp without a device argument.
        scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.get("use_amp", False) and device.type == "cuda"))

    history, best_state, best_score, best_epoch, bad_epochs = [], None, float("inf"), -1, 0
    patience = int(cfg.get("early_stop_patience", 0))
    eval_test_every = int(cfg.get("eval_test_every", 0))
    for epoch in range(cfg["epochs"]):
        train_stats = train_one_epoch(model, loaders["train"], optimizer, epoch, cfg, device, scaler)
        scheduler.step()
        val_stats = evaluate_closed_set(model, loaders["val"], cfg, device)
        test_stats = evaluate_closed_set(model, loaders["test"], cfg, device) if eval_test_every > 0 and ((epoch + 1) % eval_test_every == 0 or epoch == 0) else None
        score = val_stats["loss"] + 0.5 * val_stats["ece"] + cfg["selection_disent_penalty"] * (val_stats["disent_corr"] + max(0.0, val_stats["zf_env_probe_acc"]))
        is_better = score < best_score - 1e-4
        if is_better:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        row = {"epoch": epoch + 1, **train_stats, **{f"val_{k}": v for k, v in val_stats.items() if k != "cache"}}
        if test_stats is not None:
            row.update({f"test_{k}": v for k, v in test_stats.items() if k != "cache"})
        history.append(row)
        if verbose:
            test_msg = f" test_acc={test_stats['acc']:.4f}" if test_stats is not None else ""
            print(f"epoch={epoch+1:03d} train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} val_acc={val_stats['acc']:.4f} val_ece={val_stats['ece']:.4f}{test_msg} best={best_epoch}")
        if patience > 0 and bad_epochs >= patience:
            if verbose:
                print(f"early stop at epoch={epoch+1}, best_epoch={best_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate_closed_set(model, loaders["test"], cfg, device)
    val_metrics = evaluate_closed_set(model, loaders["val"], cfg, device)
    summary = {
        "method_name": cfg["method_name"],
        "fold": fold["name"],
        "train_rx": fold["train_rx"],
        "val_rx": fold["val_rx"],
        "test_rx": fold["test_rx"],
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        **{f"val_{k}": v for k, v in val_metrics.items() if k != "cache"},
        **{f"test_{k}": v for k, v in test_metrics.items() if k != "cache"},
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
    return {"summary": summary, "history": history, "model": model, "loaders": loaders, "arrays": arrays, "cfg": cfg}


def run_multi_fold(cfg: Dict, test_rxs: Optional[Sequence] = None, max_folds: Optional[int] = None, output_json: Optional[str] = None, verbose: bool = True):
    cfg = copy.deepcopy(cfg)
    device = get_device()
    configure_torch_runtime(device, cfg)
    dataset_meta = inspect_compact_dataset(cfg["data_root"], cfg["dataset_name"], verbose=verbose)
    folds = make_receiver_folds(dataset_meta, cfg, test_rxs=test_rxs)
    if max_folds is not None:
        folds = folds[:max_folds]
    summaries = []
    histories = {}
    last_result = None
    for i, fold in enumerate(folds, start=1):
        fold_cfg = copy.deepcopy(cfg)
        fold_cfg["seed"] = int(cfg["seed"]) + i - 1
        result = run_one_fold(dataset_meta, fold, fold_cfg, device=device, verbose=verbose)
        summaries.append(result["summary"])
        histories[fold["name"]] = result["history"]
        last_result = result
        if output_json:
            save_multi_fold_results(output_json, summaries, histories, cfg)
    return {"summaries": summaries, "histories": histories, "cfg": cfg, "last_result": last_result}


def summarize_folds(summaries: List[Dict]) -> Dict[str, Dict[str, float]]:
    metric_keys = [k for k in summaries[0].keys() if k.startswith("test_") and isinstance(summaries[0][k], (int, float))]
    out = {}
    for k in metric_keys:
        values = np.asarray([s[k] for s in summaries], dtype=float)
        finite = np.isfinite(values)
        if finite.any():
            out[k] = {
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values, ddof=1)) if finite.sum() > 1 else 0.0,
            }
        else:
            out[k] = {"mean": float("nan"), "std": float("nan")}
    return out


def save_multi_fold_results(path: str, summaries: List[Dict], histories: Dict, cfg: Dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cfg": cfg, "summaries": summaries, "aggregate": summarize_folds(summaries) if summaries else {}, "histories": histories}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def nearest_centroid_probe_np(features: np.ndarray, labels: np.ndarray) -> float:
    classes = np.unique(labels)
    if len(classes) < 2:
        return float("nan")
    centers = np.stack([features[labels == c].mean(axis=0) for c in classes], axis=0)
    pred = classes[((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)]
    return float((pred == labels).mean())


def class_conditional_domain_mixing(features: np.ndarray, tx: np.ndarray, domain: np.ndarray, k: int = 10) -> float:
    scores = []
    for cls in np.unique(tx):
        idx = np.where(tx == cls)[0]
        if len(idx) <= k or len(np.unique(domain[idx])) < 2:
            continue
        z_cls, d_cls = features[idx], domain[idx]
        dist = ((z_cls[:, None, :] - z_cls[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(dist, np.inf)
        nn = np.argsort(dist, axis=1)[:, :k]
        scores.append((d_cls[nn] != d_cls[:, None]).mean())
    return float(np.mean(scores)) if scores else float("nan")


def build_tsne_arrays(result: Dict):
    cfg, device, model = result["cfg"], get_device(), result["model"]
    val_cache = collect_outputs(model, result["loaders"]["val"], cfg, device)
    test_cache = collect_outputs(model, result["loaders"]["test"], cfg, device)

    def np_cache(cache, split):
        n = int(cache["labels"].numel())
        return {
            "z_f": cache["z_f"].detach().cpu().numpy(),
            "z_c": cache["z_c"].detach().cpu().numpy(),
            "labels": cache["labels"].detach().cpu().numpy(),
            "rx": cache["rx"].detach().cpu().numpy(),
            "split": np.asarray([split] * n),
        }

    val, test = np_cache(val_cache, "val_rx"), np_cache(test_cache, "test_rx")
    z_f = np.concatenate([val["z_f"], test["z_f"]], axis=0)
    z_c = np.concatenate([val["z_c"], test["z_c"]], axis=0)
    y = np.concatenate([val["labels"], test["labels"]], axis=0)
    rx = np.concatenate([val["rx"], test["rx"]], axis=0)
    split = np.concatenate([val["split"], test["split"]], axis=0)
    if len(z_f) > cfg["tsne_max_points"]:
        idx = np.random.default_rng(cfg["seed"]).choice(len(z_f), size=cfg["tsne_max_points"], replace=False)
        z_f, z_c, y, rx, split = z_f[idx], z_c[idx], y[idx], rx[idx], split[idx]
    perplexity = min(30, max(5, (len(z_f) - 1) // 3))
    emb = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=perplexity, random_state=cfg["seed"]).fit_transform(z_f)
    metrics = {
        "tsne_points": int(len(z_f)),
        "receiver_probe_on_zf": nearest_centroid_probe_np(z_f, rx),
        "receiver_probe_on_zc": nearest_centroid_probe_np(z_c, rx),
        "class_conditional_receiver_mixing@10": class_conditional_domain_mixing(z_f, y, rx, k=10),
    }
    return {"emb": emb, "labels": y, "rx": rx, "split": split, "metrics": metrics}
