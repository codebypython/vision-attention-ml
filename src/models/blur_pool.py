"""Anti-aliased BlurPool2d downsampling module (Zhang, ICML 2019)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BlurPool2d(nn.Module):
    """Fixed normalized [1, 2, 1] 2D low-pass filter followed by strided subsampling."""

    def __init__(self, channels: int, stride: int = 2) -> None:
        super().__init__()
        if int(channels) <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if int(stride) < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")

        self.channels = int(channels)
        self.stride = int(stride)

        vec = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        filt = vec[:, None] * vec[None, :]
        filt = (filt / filt.sum()).view(1, 1, 3, 3)
        self.register_buffer("kernel", filt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"BlurPool2d expects 4D NCHW tensor, got shape {tuple(x.shape)}")
        if x.shape[1] != self.channels:
            raise ValueError(
                f"BlurPool2d expected {self.channels} channels, got {x.shape[1]}"
            )

        pad_mode = "reflect" if (x.shape[-2] >= 2 and x.shape[-1] >= 2) else "replicate"
        padded = F.pad(x, (1, 1, 1, 1), mode=pad_mode)
        weight = self.kernel.to(dtype=x.dtype, device=x.device).expand(self.channels, 1, 3, 3)
        return F.conv2d(padded, weight, stride=self.stride, groups=self.channels)
