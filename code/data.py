"""Compact RF datasets, receiver splits and training-time transforms."""

from __future__ import annotations
import math
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from numba import jit
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms


def load_compact_pkl_dataset(folder, name):
    with (Path(folder) / (name + ".pkl")).open("rb") as stream:
        return pickle.load(stream)


@jit
def _normalize(x):
    return (x - np.mean(x)) / np.std(x)


class Normalize:
    def __init__(self):
        return

    def __call__(self, x):
        return _normalize(x)


def _randomfilter(x, shape, mean, std):
    coeff_real = np.random.normal(mean, std, size=shape)
    coeff_imag = np.random.normal(mean, std, size=shape)
    coeff = coeff_real + 1j * coeff_imag
    x = np.convolve(x, coeff, mode="same")
    return x


class RandomFilter:
    def __init__(self, shape):
        self.shape = shape
        self.mean = 1.0 / (self.shape * 2.0)
        self.std = np.sqrt(1.0 / (self.shape * 2 + 1))

    def __call__(self, x):
        x = x[0, :] + 1j * x[1, :]
        x = _randomfilter(x, self.shape, self.mean, self.std)
        x = np.array([np.real(x), np.imag(x)], dtype="float32")
        return x


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    import random

    random.seed(seed)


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
    power = np.sqrt(np.mean(np.sum(signals**2, axis=-1), axis=-1))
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
    days = (
        resolve_items(capture_days, day_available)
        if capture_days is not None
        else list(day_available)
    )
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


def add_source_receiver_ids(
    arrays: Dict[str, np.ndarray], source_rx: Sequence, all_rx: Sequence
) -> Dict[str, np.ndarray]:
    arrays = dict(arrays)
    lookup = {all_rx.index(name): local_id for local_id, name in enumerate(source_rx)}
    arrays["rx_local"] = np.asarray(
        [lookup.get(int(rx), -1) for rx in arrays["rx_ids"]], dtype=np.int64
    )
    return arrays


def subsample_train_per_rx_day(
    arrays: Dict[str, np.ndarray], max_per_rx_day: Optional[int], seed: int = 42
) -> Dict[str, np.ndarray]:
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
            rest = np.asarray(
                [idx for idx in group.tolist() if idx not in selected_set], dtype=np.int64
            )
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
    out["kept_indices"] = keep
    return out


def make_receiver_folds(
    dataset: Dict, cfg: Dict, test_rxs: Optional[Sequence] = None
) -> List[Dict]:
    all_rx = list(dataset["rx_list"])
    rx_pool = (
        resolve_items(cfg.get("source_rx"), all_rx) if cfg.get("source_rx") is not None else all_rx
    )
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
        folds.append(
            {
                "name": f"test_{test_rx}_val_{val_rx if val_rx else 'source_split'}",
                "train_rx": train_rx,
                "val_rx": [val_rx] if val_rx else [],
                "test_rx": [test_rx],
                "days": days,
            }
        )
    return folds


class CrossReceiverDataset(Dataset):
    def __init__(self, arrays: Dict[str, np.ndarray], transform=None):
        self.x = arrays["signals"]
        self.y = arrays["labels"]
        self.rx = arrays["rx_ids"]
        self.day = arrays["day_ids"]
        self.env = arrays["env_ids"]
        self.rx_local = arrays.get("rx_local", np.full(len(self.y), -1, dtype=np.int64))
        self.nuisance_local = arrays.get("nuisance_local", np.full(len(self.y), -1, dtype=np.int64))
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
            "rx_local": torch.tensor(self.rx_local[idx], dtype=torch.long),
            "nuisance_local": torch.tensor(self.nuisance_local[idx], dtype=torch.long),
        }


class MixedEnvironmentBatchSampler(Sampler[List[int]]):
    def __init__(
        self, env_ids: np.ndarray, batch_size: int, seed: int = 42, drop_last: bool = True
    ):
        self.env_ids = np.asarray(env_ids)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = drop_last
        self.epoch = 0
        self.by_env = {}
        for idx, env_id in enumerate(self.env_ids):
            self.by_env.setdefault(int(env_id), []).append(idx)
        self.env_keys = sorted(self.by_env.keys())

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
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
        dataset_meta,
        cfg["known_tx"],
        fold["train_rx"],
        days,
        cfg["equalized"],
        cfg["max_sig_per_combo"],
    )
    if fold["val_rx"]:
        val_arrays = build_manysig_cross_receiver_arrays(
            dataset_meta,
            cfg["known_tx"],
            fold["val_rx"],
            days,
            cfg["equalized"],
            cfg["max_sig_per_combo"],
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
                out[key] = (
                    value[index]
                    if isinstance(value, np.ndarray) and len(value) == n_source
                    else value
                )
            return out

        val_arrays = take_rows(train_arrays, val_idx)
        train_arrays = take_rows(train_arrays, train_idx)
    test_arrays = None
    if cfg.get("include_test", True):
        test_arrays = build_manysig_cross_receiver_arrays(
            dataset_meta,
            cfg["known_tx"],
            fold["test_rx"],
            days,
            cfg["equalized"],
            cfg["max_sig_per_combo"],
        )
    train_arrays = remap_env_ids_for_split(train_arrays)
    val_arrays = remap_env_ids_for_split(val_arrays)
    if test_arrays is not None:
        test_arrays = remap_env_ids_for_split(test_arrays)
    train_arrays = add_source_receiver_ids(train_arrays, fold["train_rx"], dataset_meta["rx_list"])
    val_arrays = add_source_receiver_ids(val_arrays, fold["train_rx"], dataset_meta["rx_list"])
    if test_arrays is not None:
        test_arrays = add_source_receiver_ids(
            test_arrays, fold["train_rx"], dataset_meta["rx_list"]
        )
    cfg["num_receiver_classes"] = len(fold["train_rx"])
    train_rx_values = np.unique(train_arrays["rx_ids"])
    if len(train_rx_values) > 1:
        nuisance_map = {int(value): i for i, value in enumerate(train_rx_values.tolist())}
        train_arrays["nuisance_local"] = np.asarray(
            [nuisance_map[int(v)] for v in train_arrays["rx_ids"]], dtype=np.int64
        )
        cfg["num_nuisance_classes"] = len(train_rx_values)
    else:
        train_day_values = np.unique(train_arrays["day_ids"])
        nuisance_map = {int(value): i for i, value in enumerate(train_day_values.tolist())}
        train_arrays["nuisance_local"] = np.asarray(
            [nuisance_map[int(v)] for v in train_arrays["day_ids"]], dtype=np.int64
        )
        cfg["num_nuisance_classes"] = len(train_day_values)
    val_arrays["nuisance_local"] = np.full(len(val_arrays["labels"]), -1, dtype=np.int64)
    if test_arrays is not None:
        test_arrays["nuisance_local"] = np.full(len(test_arrays["labels"]), -1, dtype=np.int64)
    source_arrays = train_arrays
    train_arrays = subsample_train_per_rx_day(
        train_arrays,
        cfg.get("train_max_sig_per_rx_day"),
        seed=int(cfg.get("seed", 42)),
    )
    kept_indices = train_arrays.pop("kept_indices", None)
    if kept_indices is not None and cfg.get("source_probe", True):
        # The full source arrays are retained only long enough to form a
        # disjoint probe set.  The selected training indices are relative to
        # the pre-subsampling source array.
        keep_mask = np.ones(len(source_arrays["labels"]), dtype=bool)
        keep_mask[np.asarray(kept_indices, dtype=np.int64)] = False
        probe_arrays = {}
        for key, value in source_arrays.items():
            probe_arrays[key] = (
                value[keep_mask]
                if isinstance(value, np.ndarray) and len(value) == len(keep_mask)
                else value
            )
        probe_arrays = subsample_train_per_rx_day(
            probe_arrays, cfg.get("probe_max_per_rx_day", 1000), seed=int(cfg.get("seed", 42)) + 1
        )
        probe_arrays.pop("kept_indices", None)
    else:
        probe_arrays = None
    cfg["num_train_env_classes"] = int(np.max(train_arrays["env_ids"]) + 1)

    if cfg.get("use_main_transforms", True):
        train_transform = transforms.Compose([Normalize(), RandomFilter(30)])
        test_transform = transforms.Compose([Normalize()])
    else:
        train_transform = None
        test_transform = None

    train_ds = CrossReceiverDataset(train_arrays, transform=train_transform)
    val_ds = CrossReceiverDataset(val_arrays, transform=test_transform)
    probe_ds = (
        CrossReceiverDataset(probe_arrays, transform=test_transform)
        if probe_arrays is not None
        else None
    )
    test_ds = (
        CrossReceiverDataset(test_arrays, transform=test_transform)
        if test_arrays is not None
        else None
    )
    sampler = MixedEnvironmentBatchSampler(
        train_arrays["env_ids"], cfg["batch_size"], seed=cfg["seed"]
    )

    loader_kwargs = {
        "num_workers": cfg["num_workers"],
        "pin_memory": bool(cfg.get("pin_memory", False) and device.type == "cuda"),
        "worker_init_fn": seed_worker,
    }
    if cfg["num_workers"] > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})

    loaders = {
        "train": DataLoader(train_ds, batch_sampler=sampler, **loader_kwargs),
        "val": DataLoader(
            val_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **loader_kwargs
        ),
        **(
            {
                "probe": DataLoader(
                    probe_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **loader_kwargs
                )
            }
            if probe_ds is not None
            else {}
        ),
        **(
            {
                "test": DataLoader(
                    test_ds, batch_size=cfg["eval_batch_size"], shuffle=False, **loader_kwargs
                )
            }
            if test_ds is not None
            else {}
        ),
    }
    arrays = {"train": train_arrays, "val": val_arrays, "test": test_arrays, "probe": probe_arrays}
    if (
        os.environ.get("WISIG_GPU_PIPELINE", "1") == "1"
        and device.type == "cuda"
        and cfg["method_name"]
        in {
            "ifbcl_shared_crossrx",
            "ifbcl_uniform",
            "ifbcl_no_vfb",
            "ifbcl_vfb_0.0001",
            "ifbcl_vfb_0.0005",
            "ifbcl_vfb_0.005",
            "ifbcl_vfb_0.01",
        }
    ):
        from gpu_loader import enable_gpu_pipeline

        enable_gpu_pipeline(loaders, arrays, cfg, device)
    return loaders, arrays
