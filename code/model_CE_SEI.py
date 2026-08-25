"""
阶段 2：因果解耦 SEI — 双分支变分编码器 CE_SEI_Model。

输入 IQ ``[B, 2, L]``（默认 L=256），经 backbone 得到特征向量（默认 256 维），
再经 ``head_f`` / ``head_u`` 输出各潜变量的均值与对数方差，重参数化得到 ``z_f``、``z_u``，
并由 ``z_f`` 经分类头得到设备 logits。
"""
from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from resnet import BasicBlock, ResNet

BackboneName = Literal["resnet10", "resnet18", "vit"]


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """重参数化 trick：``z = mu + std * eps``，``std = exp(0.5 * logvar)``。"""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


class ResNetBackboneCE(nn.Module):
    """复用 ``resnet.ResNet`` 卷积体，输出 ``feature_dim`` 维向量（默认 256）。"""

    def __init__(
        self,
        variant: Literal["resnet10", "resnet18"] = "resnet10",
        feature_dim: int = 256,
        drop_out: float = 0.0,
    ):
        super().__init__()
        if variant == "resnet10":
            self.net = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=1, drop_out=drop_out)
        elif variant == "resnet18":
            self.net = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=1, drop_out=drop_out)
        else:
            raise ValueError(f"Unknown ResNet variant: {variant}")
        feat_in = 512 * BasicBlock.expansion
        self.proj = nn.Linear(feat_in, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.net
        x = n.relu(n.bn1(n.conv1(x)))
        x = n.maxpool(x)
        x = n.layer1(x)
        x = n.layer2(x)
        x = n.layer3(x)
        x = n.layer4(x)
        x = n.avgpool(x).flatten(1)
        x = n.dropout(x)
        return self.proj(x)


class IQViTBackbone(nn.Module):
    """PatchEmbed1D + Transformer encoder + CLS，映射到 ``feature_dim``。"""

    def __init__(
        self,
        signal_length: int = 256,
        patch_size: int = 16,
        in_chans: int = 2,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        feature_dim: int = 256,
    ):
        super().__init__()
        from models_DSMAE import PatchEmbed1D
        from timm.models.vision_transformer import Block

        norm_layer = nn.LayerNorm
        self.patch_embed = PatchEmbed1D(
            signal_length=signal_length,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        n_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.out_proj = nn.Linear(embed_dim, feature_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls_out = x[:, 0]
        return self.out_proj(cls_out)


class CE_SEI_Model(nn.Module):
    """
    双分支变分编码器 + 设备分类头。

    - ``head_f`` / ``head_u``: ``Linear(feature_dim, 2 * latent_dim)``，前一半为 ``mu``，后一半为 ``logvar``。
    - ``cls_head``: ``Linear(latent_dim, class_num)``，对 ``z_f`` 输出 logits。
    """

    def __init__(
        self,
        class_num: int,
        backbone: BackboneName = "resnet10",
        signal_length: int = 256,
        feature_dim: int = 256,
        latent_dim: int = 128,
        vit_embed_dim: int = 128,
        vit_depth: int = 4,
        vit_num_heads: int = 4,
        vit_patch_size: int = 16,
        vit_mlp_ratio: float = 4.0,
        resnet_dropout: float = 0.0,
    ):
        super().__init__()
        self.class_num = class_num
        self.latent_dim = latent_dim
        self.feature_dim = feature_dim
        self.backbone_name = backbone

        if backbone in ("resnet10", "resnet18"):
            self.backbone = ResNetBackboneCE(
                variant=backbone,
                feature_dim=feature_dim,
                drop_out=resnet_dropout,
            )
        elif backbone == "vit":
            self.backbone = IQViTBackbone(
                signal_length=signal_length,
                patch_size=vit_patch_size,
                in_chans=2,
                embed_dim=vit_embed_dim,
                depth=vit_depth,
                num_heads=vit_num_heads,
                mlp_ratio=vit_mlp_ratio,
                feature_dim=feature_dim,
            )
        else:
            raise ValueError(f"backbone must be one of resnet10, resnet18, vit; got {backbone}")

        d = feature_dim
        self.head_f = nn.Linear(d, 2 * latent_dim)
        self.head_u = nn.Linear(d, 2 * latent_dim)
        self.cls_head = nn.Linear(latent_dim, class_num)

    def split_mu_logvar(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: ``[B, 2, L]`` IQ 信号。

        Returns:
            dict 含 ``z_f, mu_f, logvar_f, z_u, mu_u, logvar_u, logits, z_all``。
        """
        if x.dim() != 3 or x.size(1) != 2:
            raise ValueError(f"Expected x [B, 2, L], got {tuple(x.shape)}")

        h = self.backbone(x)
        mu_f, logvar_f = self.split_mu_logvar(self.head_f(h))
        mu_u, logvar_u = self.split_mu_logvar(self.head_u(h))

        z_f = reparameterize(mu_f, logvar_f)
        z_u = reparameterize(mu_u, logvar_u)
        logits = self.cls_head(z_f)
        z_all = torch.cat([z_f, z_u], dim=1)

        return {
            "z_f": z_f,
            "mu_f": mu_f,
            "logvar_f": logvar_f,
            "z_u": z_u,
            "mu_u": mu_u,
            "logvar_u": logvar_u,
            "logits": logits,
            "z_all": z_all,
        }
