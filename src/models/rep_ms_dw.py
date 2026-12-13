"""Structurally re-parameterizable multi-scale depthwise convolution (RepMSDW)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepMSDW(nn.Module):
    """Full-channel multi-scale depthwise block (5x5 + 3x3 + 1x5 + 5x1 + Id) fused at deploy."""

    def __init__(
        self,
        channels: int,
        stride: int = 1,
        deploy: bool = False,
        use_activation: bool = True,
    ) -> None:
        super().__init__()
        if int(channels) <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if int(stride) not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        self.channels = int(channels)
        self.stride = int(stride)
        self.deploy = bool(deploy)
        self.use_activation = bool(use_activation)
        self.act: nn.Module = nn.ReLU6(inplace=False) if self.use_activation else nn.Identity()

        if self.deploy:
            self.dw_reparam = nn.Conv2d(
                self.channels,
                self.channels,
                kernel_size=5,
                stride=self.stride,
                padding=2,
                groups=self.channels,
                bias=True,
            )
        else:
            self.branch_5x5 = self._make_dw_bn((5, 5), (2, 2))
            self.branch_3x3 = self._make_dw_bn((3, 3), (1, 1))
            self.branch_1x5 = self._make_dw_bn((1, 5), (0, 2))
            self.branch_5x1 = self._make_dw_bn((5, 1), (2, 0))
            self.branch_id: nn.BatchNorm2d | None = (
                nn.BatchNorm2d(self.channels) if self.stride == 1 else None
            )

    def _make_dw_bn(
        self,
        kernel_size: tuple[int, int],
        padding: tuple[int, int],
    ) -> nn.Sequential:
        """Create a depthwise Conv2d + BatchNorm2d branch without bias."""
        return nn.Sequential(
            nn.Conv2d(
                self.channels,
                self.channels,
                kernel_size=kernel_size,
                stride=self.stride,
                padding=padding,
                groups=self.channels,
                bias=False,
            ),
            nn.BatchNorm2d(self.channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.dw_reparam(x))

        out = (
            self.branch_5x5(x)
            + self.branch_3x3(x)
            + self.branch_1x5(x)
            + self.branch_5x1(x)
        )
        if self.branch_id is not None:
            out = out + self.branch_id(x)
        return self.act(out)

    @staticmethod
    def _fuse_bn_tensor(
        conv: nn.Conv2d | None,
        bn: nn.BatchNorm2d,
        channels: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse Conv2d + BatchNorm2d (or identity BatchNorm2d) into float64 weight and bias."""
        if conv is None:
            kernel = torch.zeros((channels, 1, 5, 5), dtype=torch.float64, device=bn.weight.device)
            kernel[:, 0, 2, 2] = 1.0
        else:
            kernel = conv.weight.detach().to(dtype=torch.float64)

        running_mean = bn.running_mean.detach().to(dtype=torch.float64)
        running_var = bn.running_var.detach().to(dtype=torch.float64)
        gamma = bn.weight.detach().to(dtype=torch.float64)
        beta = bn.bias.detach().to(dtype=torch.float64)
        std = torch.sqrt(running_var + float(bn.eps))
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        fused_weight = kernel * scale
        fused_bias = beta - running_mean * gamma / std
        return fused_weight, fused_bias

    @staticmethod
    def _pad_to_5x5(kernel: torch.Tensor) -> torch.Tensor:
        """Zero-pad a smaller depthwise kernel (3x3, 1x5, 5x1) symmetrically to 5x5."""
        kh, kw = kernel.shape[-2], kernel.shape[-1]
        if kh == 5 and kw == 5:
            return kernel
        pad_h = (5 - kh) // 2
        pad_w = (5 - kw) // 2
        return F.pad(kernel, (pad_w, pad_w, pad_h, pad_h))

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute algebraically equivalent 5x5 depthwise weight and bias."""
        if self.deploy:
            return (
                self.dw_reparam.weight.detach().clone(),
                self.dw_reparam.bias.detach().clone(),
            )

        target_dtype = self.branch_5x5[0].weight.dtype
        w5, b5 = self._fuse_bn_tensor(self.branch_5x5[0], self.branch_5x5[1], self.channels)
        w3, b3 = self._fuse_bn_tensor(self.branch_3x3[0], self.branch_3x3[1], self.channels)
        w15, b15 = self._fuse_bn_tensor(self.branch_1x5[0], self.branch_1x5[1], self.channels)
        w51, b51 = self._fuse_bn_tensor(self.branch_5x1[0], self.branch_5x1[1], self.channels)

        total_w = (
            self._pad_to_5x5(w5)
            + self._pad_to_5x5(w3)
            + self._pad_to_5x5(w15)
            + self._pad_to_5x5(w51)
        )
        total_b = b5 + b3 + b15 + b51

        if self.branch_id is not None:
            wid, bid = self._fuse_bn_tensor(None, self.branch_id, self.channels)
            total_w = total_w + wid
            total_b = total_b + bid

        return total_w.to(dtype=target_dtype), total_b.to(dtype=target_dtype)

    def switch_to_deploy(self) -> RepMSDW:
        """Idempotently fuse multi-branch depthwise layers into a single 5x5 Conv2d."""
        if self.deploy:
            return self

        weight, bias = self.get_equivalent_kernel_bias()
        reparam = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=5,
            stride=self.stride,
            padding=2,
            groups=self.channels,
            bias=True,
        ).to(device=weight.device, dtype=weight.dtype)
        reparam.weight.data.copy_(weight)
        reparam.bias.data.copy_(bias)
        self.dw_reparam = reparam

        for attr in ("branch_5x5", "branch_3x3", "branch_1x5", "branch_5x1", "branch_id"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True
        return self
