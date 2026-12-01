"""Contrastive objectives and domain regularization."""

from __future__ import annotations
import math
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ProjectionHead(nn.Module):
    """Small MLP projection head: in_dim -> hidden -> out_dim."""

    def __init__(
        self, in_dim: int, out_dim: int = 128, hidden_dim: Optional[int] = None, p_drop: float = 0.0
    ):
        super().__init__()
        h = hidden_dim if hidden_dim is not None else max(out_dim, in_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop) if p_drop > 0 else nn.Identity(),
            nn.Linear(h, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def supervised_contrastive_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Supervised contrastive loss (SupCon).

    - anchors are all samples in batch
    - positives for i are all j != i with labels[j] == labels[i]
    - negatives are all others
    """
    if z.dim() != 2:
        raise ValueError(f"Expected z [B, D], got {tuple(z.shape)}")
    if labels.dim() != 1:
        labels = labels.view(-1)
    if z.size(0) != labels.size(0):
        raise ValueError(f"Batch mismatch: z B={z.size(0)} labels B={labels.size(0)}")

    z = F.normalize(z, dim=1)
    b = z.size(0)

    # Similarity logits [B, B]
    logits = (z @ z.t()) / max(temperature, eps)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()  # stabilize

    labels = labels.contiguous()
    mask_pos = labels.view(b, 1).eq(labels.view(1, b)).to(z.dtype)  # includes diagonal

    # Exclude self-contrast
    diag = torch.eye(b, device=z.device, dtype=z.dtype)
    mask_pos = mask_pos - diag
    mask_pos = mask_pos.clamp_min(0.0)

    exp_logits = torch.exp(logits) * (1.0 - diag)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + eps)

    # Mean over positives per anchor; anchors with no positives are ignored
    pos_count = mask_pos.sum(dim=1)  # [B]
    per_anchor = (mask_pos * log_prob).sum(dim=1) / (pos_count + eps)

    valid = pos_count > 0
    if valid.any():
        return -per_anchor[valid].mean()
    # If no positives exist (all labels unique), fall back to 0 to keep graph valid
    return torch.zeros((), device=z.device, dtype=z.dtype, requires_grad=True)


def kl_to_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    mu = mu.float()
    logvar = logvar.float()
    return (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()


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


def deep_coral_by_receiver(features: torch.Tensor, receiver_ids: torch.Tensor) -> torch.Tensor:
    """Deep CORAL alignment across source receivers using the Frobenius loss."""
    order = receiver_ids.argsort(stable=True)
    _, group, counts = torch.unique_consecutive(
        receiver_ids[order], return_inverse=True, return_counts=True
    )
    valid = counts >= 2
    sizes = counts[valid]
    if sizes.numel() < 2:
        return features.new_zeros(())

    # Center before multiplying. Zero padding contributes nothing to a covariance.
    n, dim = sizes.numel(), features.size(1)
    within = torch.arange(order.numel(), device=order.device) - (counts.cumsum(0) - counts)[group]
    keep = valid[group]
    compact_group = (valid.long().cumsum(0) - 1)[group[keep]]
    width = int(sizes.max())
    padded = features.new_zeros((n, width, dim))
    padded[compact_group, within[keep]] = features[order[keep]]
    means = padded.sum(1, keepdim=True) / sizes[:, None, None]
    mask = torch.arange(width, device=order.device)[None, :] < sizes[:, None]
    centered = (padded - means) * mask.unsqueeze(-1)
    cov = centered.transpose(1, 2).bmm(centered) / (sizes[:, None, None] - 1)
    # Retain the original pairwise arithmetic and autocast policy in a single batch.
    left, right = torch.triu_indices(n, n, offset=1, device=order.device)
    return ((cov[left] - cov[right]).pow(2).sum((1, 2)) / (4.0 * dim * dim)).mean()


def exchange_indices(receiver_ids: torch.Tensor, mode: str = "uniform") -> torch.Tensor:
    n = int(receiver_ids.numel())
    if n < 2:
        return torch.arange(n, device=receiver_ids.device)
    if mode == "uniform":
        return torch.randperm(n, device=receiver_ids.device)
    if mode != "cross_receiver":
        raise ValueError(f"Unknown exchange mode: {mode}")
    groups = []
    for receiver in receiver_ids.unique().tolist():
        indices = torch.where(receiver_ids == receiver)[0]
        groups.append(indices[torch.randperm(indices.numel(), device=receiver_ids.device)])
    groups.sort(key=lambda indices: int(indices.numel()), reverse=True)
    largest = int(groups[0].numel())
    if 2 * largest > n:
        return torch.randperm(n, device=receiver_ids.device)
    target_order = torch.cat(groups)
    source_order = torch.cat(
        [group[torch.randperm(group.numel(), device=receiver_ids.device)] for group in groups]
    )
    source_order = torch.roll(source_order, shifts=-largest)
    perm = torch.empty(n, dtype=torch.long, device=receiver_ids.device)
    perm[target_order] = source_order
    return perm


def soft_mixup_cross_entropy(
    logits: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    loss_a = F.cross_entropy(logits, y_a, reduction="none", label_smoothing=label_smoothing)
    loss_b = F.cross_entropy(logits, y_b, reduction="none", label_smoothing=label_smoothing)
    return (lam * loss_a + (1.0 - lam) * loss_b).mean()


def make_sigmix_batch(
    x: torch.Tensor, y: torch.Tensor, env: torch.Tensor, cfg: Dict, return_info: bool = False
):
    """Mix same-label signals across acquisition environments when available."""
    alpha = float(cfg.get("sigmix_alpha", 0.4))
    mix_prob = float(cfg.get("sigmix_mix_prob", 1.0))
    if alpha <= 0 or x.size(0) < 2 or mix_prob <= 0:
        lam = torch.ones(x.size(0), device=x.device)
        output = (x, y, y, lam)
        return (
            (
                *output,
                {"mixed_fraction": 0.0, "cross_env_fraction": 0.0, "same_label_fraction": 1.0},
            )
            if return_info
            else output
        )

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
        offsets = (
            torch.randperm(n - 1, device=x.device)[
                : max(1, int(cfg.get("sigmix_pair_candidates", 32)))
            ]
            + 1
        )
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
    return (*output, info)


def cross_receiver_donor(rx, generator=None):
    # A random ordering within receiver, followed by a rotation by the largest group.
    shuffled = torch.randperm(len(rx), device=rx.device, generator=generator)
    order = shuffled[rx[shuffled].argsort(stable=True)]
    counts = rx[order].unique_consecutive(return_counts=True)[1]
    offset = int(counts.max())
    if 2 * offset > len(rx):
        raise ValueError("No cross-receiver permutation exists for this batch")
    donor = torch.empty_like(order)
    donor[order] = order.roll(offset)
    return donor


def cross_receiver_supcon(features, tx, rx, temperature):
    z = F.normalize(features.float(), dim=1)
    with torch.autocast(z.device.type, enabled=False):
        scores = z @ z.T / temperature
        diagonal = torch.eye(len(tx), dtype=torch.bool, device=tx.device)
        positives = (tx[:, None] == tx[None, :]) & (rx[:, None] != rx[None, :])
        count = positives.sum(1)
        log_denom = scores.masked_fill(diagonal, -torch.inf).logsumexp(1)
        sums = (scores * positives).sum(1)
        valid = count > 0
        return (log_denom - sums / count.clamp_min(1))[valid].sum() / valid.sum().clamp_min(1)
