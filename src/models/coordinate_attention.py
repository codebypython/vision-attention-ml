"""Coordinate Attention module (Hou et al., CVPR 2021)."""

from __future__ import annotations

import torch
import torch.nn as nn


class h_sigmoid(nn.Module):
    """Hard-sigmoid activation: ReLU6(x + 3) / 6."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + 3.0) / 6.0


class h_swish(nn.Module):
    """Hard-swish activation: x * h_sigmoid(x)."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sigmoid(x)


class CoordinateAttention(nn.Module):
    """Factorized 2D attention preserving directional X and Y coordinates."""

    def __init__(self, inp: int, oup: int, reduction: int = 32) -> None:
        super().__init__()
        if inp <= 0 or oup <= 0:
            raise ValueError(f"inp and oup must be positive, got inp={inp}, oup={oup}")
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, got {reduction}")

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.size()

        # Pool vertically and horizontally into 1D coordinate descriptors.
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        return identity * a_w * a_h
