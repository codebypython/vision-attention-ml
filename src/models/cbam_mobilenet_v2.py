"""CBAM-MobileNetV2 baseline integrating Channel and Spatial Attention in Stages 3-7."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

from .mobilenet_v2_base import InvertedResidual, _BaseMobileNetV2


class ChannelAttention(nn.Module):
    """CBAM Channel Attention using parallel AvgPool and MaxPool with shared 1x1 MLP."""

    def __init__(self, in_planes: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_planes = max(1, in_planes // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, hidden_planes, kernel_size=1, bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(hidden_planes, in_planes, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """CBAM Spatial Attention compressing channel mean/max followed by a 7x7 convolution."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(concat))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""

    def __init__(
        self,
        in_planes: int,
        reduction: int = 16,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.ca = ChannelAttention(in_planes, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out


class CBAMMobileNetV2(_BaseMobileNetV2):
    """MobileNetV2 with CBAM attached after every InvertedResidual block in selected stages."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        cbam_stages: Iterable[int] = (3, 4, 5, 6, 7),
    ) -> None:
        self.cbam_stages = tuple(int(s) for s in cbam_stages)
        cbam_stage_set = set(self.cbam_stages)

        def _build_block(
            stage_idx: int,
            inp: int,
            oup: int,
            stride: int,
            expand_ratio: int,
        ) -> nn.Module:
            block = InvertedResidual(inp, oup, stride, expand_ratio=expand_ratio)
            if stage_idx in cbam_stage_set:
                return nn.Sequential(block, CBAM(oup))
            return block

        super().__init__(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            block_builder=_build_block,
        )
