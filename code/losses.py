"""
Loss functions for WiSig SEI experiments.

Includes:
- Variational feature bottleneck KL regularization
- Receiver-exchanged supervised contrastive loss
- Classification cross-entropy
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def cib_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    KL divergence to standard normal for a diagonal Gaussian q(z|x)=N(mu, diag(exp(logvar))).

    Returns a scalar (mean over batch).
    """
    if mu.shape != logvar.shape:
        raise ValueError(f"mu shape {tuple(mu.shape)} != logvar shape {tuple(logvar.shape)}")
    # KL per sample: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
    kl_per_sample = kl.sum(dim=1)
    return kl_per_sample.mean()


def shuffle_confounder(z_u: torch.Tensor) -> torch.Tensor:
    """Shuffle confounder/environment latents within a batch."""
    if z_u.dim() != 2:
        raise ValueError(f"Expected z_u [B, D], got {tuple(z_u.shape)}")
    perm = torch.randperm(z_u.size(0), device=z_u.device)
    return z_u[perm]


class ProjectionHead(nn.Module):
    """Small MLP projection head: in_dim -> hidden -> out_dim."""

    def __init__(self, in_dim: int, out_dim: int = 128, hidden_dim: Optional[int] = None, p_drop: float = 0.0):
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


def info_nce_loss(
    z_f: torch.Tensor,
    z_u_shuffled: torch.Tensor,
    labels: torch.Tensor,
    projection_head: nn.Module,
    temperature: float = 0.1,
) -> torch.Tensor:
    """
    Receiver-exchanged supervised contrastive loss.

    Build an exchanged latent z_tilde = [z_f, z_u_shuffled], project to z_proj,
    then apply supervised contrastive learning using the original labels.
    """
    if z_f.dim() != 2 or z_u_shuffled.dim() != 2:
        raise ValueError(f"Expected z_f,z_u_shuffled [B,D]. Got {tuple(z_f.shape)} and {tuple(z_u_shuffled.shape)}")
    if z_f.size(0) != z_u_shuffled.size(0):
        raise ValueError("Batch size mismatch between z_f and z_u_shuffled")
    z_tilde = torch.cat([z_f, z_u_shuffled], dim=1)
    z_proj = projection_head(z_tilde)
    return supervised_contrastive_loss(z_proj, labels, temperature=temperature)


def classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross entropy loss for device classification using z_f -> logits."""
    if labels.dim() != 1:
        labels = labels.view(-1)
    return F.cross_entropy(logits, labels)


@dataclass(frozen=True)
class LossWeights:
    lambda_cib: float = 1.0
    lambda_nce: float = 1.0
    lambda_cls: float = 1.0


def total_loss(
    *,
    mu_f: torch.Tensor,
    logvar_f: torch.Tensor,
    mu_u: torch.Tensor,
    logvar_u: torch.Tensor,
    z_f: torch.Tensor,
    z_u: torch.Tensor,
    logits: torch.Tensor,
    labels: torch.Tensor,
    projection_head: nn.Module,
    weights: LossWeights = LossWeights(),
    temperature: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (L_total, L_cib, L_nce, L_cls).
    """
    l_cib_f = cib_loss(mu_f, logvar_f)
    l_cib_u = cib_loss(mu_u, logvar_u)
    l_cib = l_cib_f + l_cib_u

    z_u_shuf = shuffle_confounder(z_u)
    l_nce = info_nce_loss(z_f, z_u_shuf, labels, projection_head, temperature=temperature)

    l_cls = classification_loss(logits, labels)

    l_total = weights.lambda_cib * l_cib + weights.lambda_nce * l_nce + weights.lambda_cls * l_cls
    return l_total, l_cib, l_nce, l_cls

