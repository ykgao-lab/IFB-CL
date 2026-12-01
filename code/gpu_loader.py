"""Batched I/Q filtering for WiSig ablations on CUDA."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F


_SIGNAL_KEYS = ("signals",)
_FIELD_MAP = {
    "labels": "y",
    "rx_ids": "rx",
    "day_ids": "day",
    "env_ids": "env",
    "rx_local": "rx_local",
    "nuisance_local": "nuisance_local",
}


def normalize_gpu(x: torch.Tensor) -> torch.Tensor:
    """Match augmentations.Normalize for [batch, 2, length] float tensors."""
    mean = x.mean(dim=(1, 2), keepdim=True)
    centered = x - mean
    std = centered.square().mean(dim=(1, 2), keepdim=True).sqrt()
    return centered / std.clamp_min(1e-12)


def complex_random_filter_gpu(
    x: torch.Tensor,
    taps: torch.Tensor,
) -> torch.Tensor:
    """Apply one complex FIR filter per sample with NumPy ``same`` alignment.

    ``x`` is [B, 2, L] and ``taps`` is [B, 2, K].  The grouped convolution
    keeps real and imaginary channels together and therefore performs the
    complex multiplication without constructing a complex CUDA tensor.
    """
    if x.ndim != 3 or taps.ndim != 3 or x.size(0) != taps.size(0):
        raise ValueError("Expected x=[B,2,L] and taps=[B,2,K]")
    batch, channels, length = x.shape
    if channels != 2:
        raise ValueError("The RF input must have I/Q channels")
    kernel = taps.size(-1)
    # np.convolve(..., mode='same') selects full-convolution samples
    # [floor((K-1)/2), floor((K-1)/2)+L).  Because conv1d is a
    # correlation after the kernel flip, the input padding is (15, 14)
    # for K=30 so that the first output is full-convolution sample 14.
    left = (kernel + 1) // 2
    right = kernel - 1 - left
    real = taps[:, 0].flip(-1)
    imag = taps[:, 1].flip(-1)
    weight = torch.zeros((2 * batch, 2, kernel), dtype=x.dtype, device=x.device)
    weight[0::2, 0] = real
    weight[0::2, 1] = -imag
    weight[1::2, 0] = imag
    weight[1::2, 1] = real
    grouped_input = x.reshape(1, 2 * batch, length)
    padded = F.pad(grouped_input, (left, right))
    output = F.conv1d(padded, weight, groups=batch)
    return output.reshape(batch, 2, length)


def random_filter_gpu(
    x: torch.Tensor,
    shape: int = 30,
) -> torch.Tensor:
    """Draw taps from NumPy's original stream and apply them on GPU."""
    mean = 1.0 / (shape * 2.0)
    std = math.sqrt(1.0 / (shape * 2.0 + 1.0))
    taps_np = np.random.normal(mean, std, size=(x.size(0), 2, shape)).astype(np.float32)
    taps = torch.as_tensor(taps_np, device=x.device, dtype=x.dtype)
    return complex_random_filter_gpu(x, taps)


class _GPUArrayDataset:
    def __init__(self, arrays: Dict[str, np.ndarray], device: torch.device):
        if not isinstance(arrays.get("signals"), np.ndarray):
            raise ValueError("GPU input pipeline requires NumPy signal arrays")
        self.signals = torch.as_tensor(arrays["signals"], dtype=torch.float32, device=device)
        n = len(arrays["signals"])
        self.fields = {
            output_key: torch.as_tensor(arrays[input_key], dtype=torch.long, device=device)
            for input_key, output_key in _FIELD_MAP.items()
            if isinstance(arrays.get(input_key), np.ndarray) and len(arrays[input_key]) == n
        }

    def __len__(self):
        return self.signals.size(0)


class GPUBatchLoader:
    """A small DataLoader-compatible iterator that yields device tensors."""

    def __init__(
        self,
        arrays: Dict[str, np.ndarray],
        device: torch.device,
        batch_size: int,
        sampler: Optional[Iterable] = None,
        train: bool = False,
        seed: int = 42,
        filter_shape: Optional[int] = 30,
    ):
        self.dataset = _GPUArrayDataset(arrays, device)
        self.device = device
        self.batch_size = int(batch_size)
        self.sampler = sampler
        self.train = bool(train)
        self.filter_shape = None if filter_shape is None else int(filter_shape)
        self._eval_batches = math.ceil(len(self.dataset) / self.batch_size)
        self._eval_cache = None
        if not self.train:
            # Validation/test inputs are invariant across epochs.  Keeping the
            # normalized tensors on device removes repeated host preparation.
            self.dataset.signals = normalize_gpu(self.dataset.signals)

    def __len__(self):
        return len(self.sampler) if self.sampler is not None else self._eval_batches

    def _make_batch(self, indices):
        index = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        x = self.dataset.signals.index_select(0, index)
        if self.train:
            x = normalize_gpu(x)
            if self.filter_shape is not None:
                x = random_filter_gpu(x, self.filter_shape)
        batch = {"x": x}
        batch.update(
            {key: value.index_select(0, index) for key, value in self.dataset.fields.items()}
        )
        return batch

    def __iter__(self):
        # Match the base-seed draw made by a num_workers=0 DataLoader iterator;
        # this preserves the global Torch RNG sequence used by dropout.
        torch.empty((), dtype=torch.int64).random_()
        if self.train:
            for indices in self.sampler:
                batch = self._make_batch(indices)
                yield batch
            return
        if self._eval_cache is None:
            batches = []
            for start in range(0, len(self.dataset), self.batch_size):
                batches.append(
                    self._make_batch(range(start, min(start + self.batch_size, len(self.dataset))))
                )
            self._eval_cache = batches
        yield from self._eval_cache


def enable_gpu_pipeline(
    loaders: Dict[str, object],
    arrays: Dict[str, Optional[Dict[str, np.ndarray]]],
    cfg: Dict,
    device: torch.device,
    filter_shape: Optional[int] = 30,
) -> Dict[str, object]:
    """Replace current-fold loaders with resident GPU loaders."""
    if device.type != "cuda":
        raise RuntimeError("The GPU input pipeline requires CUDA")
    required = sum(
        int(value.nbytes)
        for split in ("train", "val", "test", "probe")
        if arrays.get(split) is not None
        for value in arrays[split].values()
        if isinstance(value, np.ndarray)
    )
    free, _ = torch.cuda.mem_get_info(device)
    reserve = 4 * 1024**3
    if free < required + reserve:
        raise RuntimeError(
            f"GPU input residency needs {required / 1024**2:.0f} MiB and a 4-GiB reserve; "
            f"only {free / 1024**2:.0f} MiB is free"
        )
    train_loader = loaders["train"]
    loaders["train"] = GPUBatchLoader(
        arrays["train"],
        device,
        cfg["batch_size"],
        sampler=train_loader.batch_sampler,
        train=True,
        seed=cfg["seed"],
        filter_shape=filter_shape,
    )
    for split in ("val", "test", "probe"):
        if split not in loaders or arrays.get(split) is None:
            continue
        source = loaders[split]
        loaders[split] = GPUBatchLoader(
            arrays[split],
            device,
            source.batch_size,
            train=False,
            seed=cfg["seed"],
        )
    return loaders
