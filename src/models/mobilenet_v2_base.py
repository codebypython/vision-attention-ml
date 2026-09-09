"""Baseline MobileNetV2 architecture for hot-rolled steel defect classification."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

# Standard 7-stage MobileNetV2 block configuration: (expand_ratio, channels, num_blocks, stride).
INVERTED_RESIDUAL_SETTING: tuple[tuple[int, int, int, int], ...] = (
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
)


def _make_divisible(v: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Round channel count to the nearest divisible integer without shrinking below 90%."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    """Standard Conv2d + BatchNorm2d + ReLU6 building block."""

    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_planes),
            # Avoid inplace=True so backward hooks (e.g., Grad-CAM) never hit view-modification errors.
            nn.ReLU6(inplace=False),
        )


class InvertedResidual(nn.Module):
    """MobileNetV2 Inverted Residual block with Linear Bottleneck projection."""

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup
        hidden_dim = int(round(inp * expand_ratio))

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1))

        layers.extend(
            [
                ConvBNReLU(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    groups=hidden_dim,
                ),
                # Linear bottleneck: no non-linearity after 1x1 projection to preserve low-dim manifolds.
                nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(oup),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


def init_kaiming_weights(module: nn.Module) -> None:
    """Apply uniform Kaiming He initialization for training from scratch."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class _BaseMobileNetV2(nn.Module):
    """Shared 7-stage MobileNetV2 backbone with configurable per-stage block builder."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        block_builder: Callable[[int, int, int, int, int], nn.Module] | None = None,
    ) -> None:
        super().__init__()
        input_channel = _make_divisible(32 * width_mult, 8)
        self.last_channel = _make_divisible(1280 * max(1.0, width_mult), 8)

        self.stem = ConvBNReLU(3, input_channel, kernel_size=3, stride=2)

        stages: list[nn.Module] = []
        for stage_idx, (t, c, n, s) in enumerate(INVERTED_RESIDUAL_SETTING, start=1):
            output_channel = _make_divisible(c * width_mult, 8)
            stage_blocks: list[nn.Module] = []
            for block_idx in range(n):
                stride = s if block_idx == 0 else 1
                if block_builder is not None:
                    block = block_builder(stage_idx, input_channel, output_channel, stride, t)
                else:
                    block = InvertedResidual(input_channel, output_channel, stride, expand_ratio=t)
                stage_blocks.append(block)
                input_channel = output_channel
            stages.append(nn.Sequential(*stage_blocks))

        self.stages = nn.Sequential(*stages)
        self.conv_head = ConvBNReLU(input_channel, self.last_channel, kernel_size=1, stride=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.last_channel, num_classes),
        )

        init_kaiming_weights(self)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 1280-D pooled feature embeddings before the linear classifier."""
        x = self.stem(x)
        x = self.stages(x)
        x = self.conv_head(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)


class MobileNetV2Base(_BaseMobileNetV2):
    """Standard MobileNetV2 baseline trained from scratch (weights=None)."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            block_builder=None,
        )
