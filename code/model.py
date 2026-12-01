"""Residual I/Q encoder, latent heads and the deployment classifier."""

from __future__ import annotations
from copy import deepcopy
from typing import Dict, Literal, Tuple

import torch
from torch import nn


def conv3x3(in_planes, out_planes, stride=1):
    """A three-tap temporal convolution."""
    return nn.Conv1d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm1d(planes, affine=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm1d(planes, affine=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, num_classes, drop_out=0.0):
        self.inplanes = 64
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv1d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64, affine=True)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=4, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(drop_out)
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        self.softmax = nn.LogSoftmax(dim=1)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(planes * block.expansion, affine=True),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


class ResNetBackboneCE(nn.Module):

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


class CE_SEI_Model(nn.Module):

    def __init__(
        self,
        class_num: int,
        backbone: str = "resnet10",
        signal_length: int = 256,
        feature_dim: int = 256,
        latent_dim: int = 128,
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
        else:
            raise ValueError(f"backbone must be one of resnet10 or resnet18; got {backbone}")

        d = feature_dim
        self.head_f = nn.Linear(d, 2 * latent_dim)
        self.head_u = nn.Linear(d, 2 * latent_dim)
        self.cls_head = nn.Linear(latent_dim, class_num)

    def split_mu_logvar(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.dim() != 3 or x.size(1) != 2:
            raise ValueError(f"Expected x [B, 2, L], got {tuple(x.shape)}")

        h = self.backbone(x)
        mu_f, logvar_f = self.split_mu_logvar(self.head_f(h))
        mu_u, logvar_u = self.split_mu_logvar(self.head_u(h))
        logvar_f = logvar_f.clamp(min=-10.0, max=10.0)
        logvar_u = logvar_u.clamp(min=-10.0, max=10.0)

        if self.training:
            z_f = reparameterize(mu_f, logvar_f)
            z_u = reparameterize(mu_u, logvar_u)
        else:
            z_f = mu_f
            z_u = mu_u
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


class DeployedClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.backbone = deepcopy(encoder.backbone)
        if hasattr(self.backbone, "net"):
            self.backbone.net.fc = nn.Identity()
        dim = encoder.latent_dim
        self.mean = nn.Linear(encoder.feature_dim, dim)
        with torch.no_grad():
            self.mean.weight.copy_(encoder.head_f.weight[:dim])
            self.mean.bias.copy_(encoder.head_f.bias[:dim])
        self.classifier = deepcopy(encoder.cls_head)

    def forward(self, inputs):
        return self.classifier(self.mean(self.backbone(inputs)))
