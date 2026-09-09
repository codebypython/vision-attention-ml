"""CA-MS-MobileNetV2 architecture with Channel-Split Multi-Scale DWConv and Coordinate Attention."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.coordinate_attention import CoordinateAttention
from src.models.mobilenet_v2_base import (
    INVERTED_RESIDUAL_SETTING,
    ConvBNReLU,
    InvertedResidual,
    _BaseMobileNetV2,
)


class CA_MS_InvertedResidual(nn.Module):
    """Inverted residual block with channel-split 3x3/5x5 DWConv and Coordinate Attention."""

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int = 6,
        use_multiscale: bool = True,
        use_ca: bool = True,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        self.stride = stride
        self.use_res_connect = stride == 1 and inp == oup
        self.hidden_dim = int(round(inp * expand_ratio))
        self.use_multiscale = bool(use_multiscale) and self.hidden_dim >= 2
        self.use_ca = bool(use_ca)

        self.expand: nn.Module = (
            ConvBNReLU(inp, self.hidden_dim, kernel_size=1)
            if expand_ratio != 1
            else nn.Identity()
        )

        if self.use_multiscale:
            self.c1 = self.hidden_dim // 2
            self.c2 = self.hidden_dim - self.c1
            self.dw3 = ConvBNReLU(
                self.c1,
                self.c1,
                kernel_size=3,
                stride=stride,
                groups=self.c1,
            )
            self.dw5 = ConvBNReLU(
                self.c2,
                self.c2,
                kernel_size=5,
                stride=stride,
                groups=self.c2,
            )
        else:
            self.dw = ConvBNReLU(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=3,
                stride=stride,
                groups=self.hidden_dim,
            )

        self.ca: nn.Module = (
            CoordinateAttention(self.hidden_dim, self.hidden_dim, reduction=32)
            if self.use_ca
            else nn.Identity()
        )

        # Linear bottleneck projection intentionally omits ReLU6 to avoid low-dim collapse.
        self.project = nn.Sequential(
            nn.Conv2d(self.hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.expand(x)
        if self.use_multiscale:
            if self.c1 == self.c2:
                x1, x2 = torch.chunk(feat, 2, dim=1)
            else:
                x1, x2 = torch.split(feat, [self.c1, self.c2], dim=1)
            out = torch.cat([self.dw3(x1), self.dw5(x2)], dim=1)
        else:
            out = self.dw(feat)

        out = self.ca(out)
        out = self.project(out)
        if self.use_res_connect:
            return x + out
        return out


class CAMSMobileNetV2(_BaseMobileNetV2):
    """7-stage MobileNetV2 backbone upgraded with CA_MS_InvertedResidual in selected stages."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        ca_stages: tuple[int, ...] | list[int] = (4, 5, 6),
        use_multiscale: bool = True,
        use_ca: bool = True,
    ) -> None:
        stage_tuple = tuple(int(s) for s in ca_stages)
        num_stages = len(INVERTED_RESIDUAL_SETTING)
        for s in stage_tuple:
            if s < 1 or s > num_stages:
                raise ValueError(f"ca_stages entries must be in 1..{num_stages}, got {s}")
        self.ca_stages = stage_tuple
        self.use_multiscale = bool(use_multiscale)
        self.use_ca = bool(use_ca)

        ca_stage_set = set(self.ca_stages)

        def _build_block(
            stage_idx: int,
            inp: int,
            oup: int,
            stride: int,
            expand_ratio: int,
        ) -> nn.Module:
            if stage_idx in ca_stage_set:
                return CA_MS_InvertedResidual(
                    inp,
                    oup,
                    stride=stride,
                    expand_ratio=expand_ratio,
                    use_multiscale=self.use_multiscale,
                    use_ca=self.use_ca,
                )
            return InvertedResidual(inp, oup, stride=stride, expand_ratio=expand_ratio)

        super().__init__(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            block_builder=_build_block,
        )
