"""CA-MS-MobileNetV2 v2 architecture with BlurPool2d, RepMSDW, and FastCoordinateAttention."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.blur_pool import BlurPool2d
from src.models.coordinate_attention import CoordinateAttention
from src.models.mobilenet_v2_base import (
    INVERTED_RESIDUAL_SETTING,
    ConvBNReLU,
    _make_divisible,
    init_kaiming_weights,
)
from src.models.rep_ms_dw import RepMSDW


class FastCoordinateAttention(CoordinateAttention):
    """Native PyTorch Hardswish/Hardsigmoid CoordinateAttention preserving Grad-CAM hooks."""

    def __init__(self, inp: int, oup: int, reduction: int = 32) -> None:
        super().__init__(inp=inp, oup=oup, reduction=reduction)
        self.act = nn.Hardswish(inplace=False)
        self.gate = nn.Hardsigmoid(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.size()

        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.gate(self.conv_h(x_h))
        a_w = self.gate(self.conv_w(x_w))
        return identity * a_w * a_h


class CA_MS_V2_InvertedResidual(nn.Module):
    """Inverted residual block with optional Anti-Aliased BlurPool, RepMSDW, and FastCA."""

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int = 6,
        use_blurpool: bool = True,
        use_rep_ms: bool = True,
        use_ca: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        self.stride = int(stride)
        self.use_res_connect = self.stride == 1 and inp == oup
        self.hidden_dim = int(round(inp * expand_ratio))
        self.use_blurpool = bool(use_blurpool)
        self.use_rep_ms = bool(use_rep_ms)
        self.use_ca = bool(use_ca)
        self.deploy = bool(deploy)

        self.expand: nn.Module = (
            ConvBNReLU(inp, self.hidden_dim, kernel_size=1)
            if expand_ratio != 1
            else nn.Identity()
        )

        dw_stride = 1 if (self.stride == 2 and self.use_blurpool) else self.stride
        if self.use_rep_ms:
            dw_layer: nn.Module = RepMSDW(
                self.hidden_dim,
                stride=dw_stride,
                deploy=self.deploy,
                use_activation=True,
            )
        else:
            dw_layer = ConvBNReLU(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=3,
                stride=dw_stride,
                groups=self.hidden_dim,
            )

        if self.stride == 2 and self.use_blurpool:
            self.dw: nn.Module = nn.Sequential(
                dw_layer,
                BlurPool2d(self.hidden_dim, stride=2),
            )
        else:
            self.dw = dw_layer

        self.ca: nn.Module = (
            FastCoordinateAttention(self.hidden_dim, self.hidden_dim, reduction=32)
            if self.use_ca
            else nn.Identity()
        )

        # Linear bottleneck projection omits ReLU6 to avoid low-dim manifold collapse.
        self.project = nn.Sequential(
            nn.Conv2d(self.hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.expand(x)
        out = self.dw(feat)
        out = self.ca(out)
        out = self.project(out)
        if self.use_res_connect:
            return x + out
        return out


class CAMSMobileNetV2V2(nn.Module):
    """7-stage MobileNetV2 v2 with Anti-Aliased Stem/BlurPool, RepMSDW, FastCA, and locked 1280-D head."""

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        fixed_last_channel: int = 1280,
        use_blurpool: bool = True,
        use_rep_ms: bool = True,
        rep_ms_stages: tuple[int, ...] | list[int] = (4, 5, 6),
        use_ca: bool = True,
        ca_stages: tuple[int, ...] | list[int] = (4, 5, 6),
        ca_mode: str = "all_blocks",
        deploy: bool = False,
    ) -> None:
        super().__init__()
        num_stages = len(INVERTED_RESIDUAL_SETTING)
        rep_tuple = tuple(int(s) for s in rep_ms_stages)
        ca_tuple = tuple(int(s) for s in ca_stages)
        for s in rep_tuple:
            if s < 1 or s > num_stages:
                raise ValueError(f"rep_ms_stages entries must be in 1..{num_stages}, got {s}")
        for s in ca_tuple:
            if s < 1 or s > num_stages:
                raise ValueError(f"ca_stages entries must be in 1..{num_stages}, got {s}")
        if ca_mode not in ("all_blocks", "stage_tail"):
            raise ValueError(f"ca_mode must be 'all_blocks' or 'stage_tail', got {ca_mode!r}")

        self.width_mult = float(width_mult)
        self.use_blurpool = bool(use_blurpool)
        self.use_rep_ms = bool(use_rep_ms)
        self.rep_ms_stages = rep_tuple
        self.use_ca = bool(use_ca)
        self.ca_stages = ca_tuple
        self.ca_mode = ca_mode
        self.last_channel = int(fixed_last_channel)
        self.deploy = bool(deploy)

        input_channel = _make_divisible(32 * self.width_mult, 8)
        if self.use_blurpool:
            self.stem: nn.Module = nn.Sequential(
                ConvBNReLU(3, input_channel, kernel_size=3, stride=1),
                BlurPool2d(input_channel, stride=2),
                ConvBNReLU(
                    input_channel,
                    input_channel,
                    kernel_size=5,
                    stride=1,
                    groups=input_channel,
                ),
            )
        else:
            self.stem = ConvBNReLU(3, input_channel, kernel_size=3, stride=2)

        rep_stage_set = set(self.rep_ms_stages)
        ca_stage_set = set(self.ca_stages)
        stages: list[nn.Module] = []
        for stage_idx, (t, c, n, s) in enumerate(INVERTED_RESIDUAL_SETTING, start=1):
            output_channel = _make_divisible(c * self.width_mult, 8)
            stage_blocks: list[nn.Module] = []
            for block_idx in range(n):
                stride = s if block_idx == 0 else 1
                block_rep_ms = self.use_rep_ms and (stage_idx in rep_stage_set)
                block_ca = self.use_ca and (stage_idx in ca_stage_set)
                if block_ca and self.ca_mode == "stage_tail":
                    block_ca = block_idx == (n - 1)
                stage_blocks.append(
                    CA_MS_V2_InvertedResidual(
                        input_channel,
                        output_channel,
                        stride=stride,
                        expand_ratio=t,
                        use_blurpool=self.use_blurpool,
                        use_rep_ms=block_rep_ms,
                        use_ca=block_ca,
                        deploy=self.deploy,
                    )
                )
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

    def switch_to_deploy(self) -> CAMSMobileNetV2V2:
        """Recursively fuse all RepMSDW blocks for single-branch inference."""
        for module in self.modules():
            if isinstance(module, RepMSDW):
                module.switch_to_deploy()
            elif isinstance(module, CA_MS_V2_InvertedResidual):
                module.deploy = True
        self.deploy = True
        return self


V2_SCALED_WIDTH_MULT: float = 1.10

V2_SCREENING_CANDIDATES: dict[str, dict[str, Any]] = {
    "V2-A": {
        "width_mult": 1.0,
        "fixed_last_channel": 1280,
        "use_blurpool": True,
        "use_rep_ms": True,
        "rep_ms_stages": [4, 5, 6],
        "use_ca": True,
        "ca_stages": [4, 5, 6],
        "ca_mode": "all_blocks",
    },
    "V2-B": {
        "width_mult": V2_SCALED_WIDTH_MULT,
        "fixed_last_channel": 1280,
        "use_blurpool": True,
        "use_rep_ms": True,
        "rep_ms_stages": [4, 5, 6],
        "use_ca": True,
        "ca_stages": [4, 5, 6],
        "ca_mode": "all_blocks",
    },
    "V2-C": {
        "width_mult": V2_SCALED_WIDTH_MULT,
        "fixed_last_channel": 1280,
        "use_blurpool": True,
        "use_rep_ms": True,
        "rep_ms_stages": [4, 5, 6],
        "use_ca": True,
        "ca_stages": [3, 4, 5, 6],
        "ca_mode": "stage_tail",
    },
    "V2-D": {
        "width_mult": V2_SCALED_WIDTH_MULT,
        "fixed_last_channel": 1280,
        "use_blurpool": True,
        "use_rep_ms": True,
        "rep_ms_stages": [3, 4, 5, 6],
        "use_ca": True,
        "ca_stages": [4, 5, 6],
        "ca_mode": "all_blocks",
    },
}
