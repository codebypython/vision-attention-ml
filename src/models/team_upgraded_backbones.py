"""Faithful adapters for the 3 upgraded teammate architectures (strict=True checkpoint compatible)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torchvision.ops import StochasticDepth

from src.models.coordinate_attention import CoordinateAttention
from src.models.external_backbones import MobileViTSSteel
from src.models.rep_ms_dw import RepMSDW


class _DropPathBasicBlock(nn.Module):
    """Wrap a ResNet BasicBlock to apply Stochastic Depth on the residual branch."""

    def __init__(self, block: nn.Module, drop_path_prob: float) -> None:
        super().__init__()
        self.block = block
        self.drop_path = (
            StochasticDepth(drop_path_prob, mode="row")
            if drop_path_prob > 0.0
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.block.downsample(x) if self.block.downsample is not None else x
        out = self.block.relu(self.block.bn1(self.block.conv1(x)))
        out = self.block.bn2(self.block.conv2(out))
        out = self.drop_path(out)
        return self.block.relu(out + identity)


class CAResNet18Steel(nn.Module):
    """Coordinate-Attentive Stage 3+4 Fusion ResNet-18 with Stochastic Depth (Ngoc)."""

    def __init__(
        self,
        num_classes: int = 6,
        dropout: float = 0.2,
        drop_path_rate: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone = tvm.resnet18(weights=None, num_classes=int(num_classes))
        self._apply_stochastic_depth(float(drop_path_rate))
        self.ca3 = CoordinateAttention(256, 256, reduction=32)
        self.ca4 = CoordinateAttention(512, 512, reduction=32)
        self.fusion = nn.Sequential(
            nn.Linear(256 + 512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(float(dropout))
        self.feature_dim = 512

    def _apply_stochastic_depth(self, max_rate: float) -> None:
        if max_rate <= 0.0:
            return
        stages = (self.backbone.layer2, self.backbone.layer3, self.backbone.layer4)
        total_blocks = sum(len(stage) for stage in stages)
        block_idx = 0
        for stage in stages:
            for i in range(len(stage)):
                block_idx += 1
                prob = max_rate * (block_idx / total_blocks)
                stage[i] = _DropPathBasicBlock(stage[i], prob)

    @property
    def layer4(self) -> nn.Sequential:
        return self.backbone.layer4

    @property
    def conv_head(self) -> nn.Module:
        """Expose final spatial CA block for Grad-CAM without duplicating weights."""
        return self.ca4

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer1(x)
        x = b.layer2(x)
        f3 = self.ca3(b.layer3(x))
        f4 = self.ca4(b.layer4(f3))
        p3 = torch.flatten(b.avgpool(f3), 1)
        p4 = torch.flatten(b.avgpool(f4), 1)
        return self.fusion(torch.cat([p3, p4], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.backbone.fc(self.dropout(features))


class _DWConvBNAct(nn.Module):
    """Depthwise spatial conv without in-place ops (Grad-CAM safe)."""

    def __init__(self, channels: int, k: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, k, padding=k // 2, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _MultiScaleFuse(nn.Module):
    """Channel-split 3x3 + 5x5 DWConv + 1x1 cross-scale mixing."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.c1 = cin // 2
        self.c2 = cin - self.c1
        self.dw3 = _DWConvBNAct(self.c1, k=3)
        self.dw5 = _DWConvBNAct(self.c2, k=5)
        self.pw = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.c1, self.c2], dim=1)
        return self.pw(torch.cat([self.dw3(x1), self.dw5(x2)], dim=1))


class _CoordAttV5(nn.Module):
    """Coordinate Attention with SiLU activation used in MSF-EfficientNet-B0 V5."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mip = max(16, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU()
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        return x * self.conv_h(x_h).sigmoid() * self.conv_w(x_w).sigmoid()


class MSFEfficientNetB0V5Steel(nn.Module):
    """MSF-EfficientNet-B0 V5 with 14x14 multi-scale fusion and CoordAtt (Huyen)."""

    def __init__(
        self,
        num_classes: int = 6,
        dropout: float = 0.2,
        stochastic_depth_prob: float = 0.2,
        fusion_resolution: int = 14,
    ) -> None:
        super().__init__()
        if int(fusion_resolution) != 14:
            raise ValueError("MSF-EfficientNet-B0 V5 requires fusion_resolution=14")
        self.fusion_resolution = int(fusion_resolution)
        self.features = tvm.efficientnet_b0(
            weights=None,
            num_classes=int(num_classes),
            dropout=float(dropout),
            stochastic_depth_prob=float(stochastic_depth_prob),
        ).features
        self.indices = (3, 5, 8)
        self.ca5 = _CoordAttV5(112, reduction=8)
        self.proj3 = nn.Sequential(
            nn.Conv2d(40, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            _DWConvBNAct(96, k=3),
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.proj5 = nn.Sequential(
            nn.Conv2d(112, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            _DWConvBNAct(96, k=3),
        )
        self.proj8 = nn.Sequential(
            nn.Conv2d(1280, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Upsample(size=(14, 14), mode="bilinear", align_corners=False),
        )
        self.branch_drop = nn.Dropout2d(p=0.05)
        self.conv_head = nn.Sequential(
            _MultiScaleFuse(288, 256),
            _CoordAttV5(256, reduction=8),
        )
        self.post_fuse_downsample = nn.Sequential(
            _DWConvBNAct(256, k=3),
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(256, int(num_classes)))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        f3 = f5 = None
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx == 3:
                f3 = x
            elif idx == 5:
                x = self.ca5(x)
                f5 = x
        f8 = x
        b3 = self.branch_drop(self.proj3(f3))
        b5 = self.branch_drop(self.proj5(f5))
        b8 = self.proj8(f8)
        fused = self.conv_head(torch.cat([b3, b5, b8], dim=1))
        fused = self.post_fuse_downsample(fused)
        return self.pool(fused).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class _FixedBlurPool(nn.Module):
    """Fixed channelwise binomial low-pass filter followed by stride-2 subsampling."""

    def __init__(self, channels: int, taps: tuple[int, ...]) -> None:
        super().__init__()
        kernel = torch.tensor(taps, dtype=torch.float32)
        kernel = torch.outer(kernel, kernel)
        self.radius = len(taps) // 2
        self.channels = int(channels)
        self.register_buffer("kernel", (kernel / kernel.sum())[None, None].repeat(self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.radius,) * 4, mode="reflect")
        return F.conv2d(x, self.kernel.to(dtype=x.dtype, device=x.device), stride=2, groups=self.channels)


def _anti_alias_conv(layer: nn.Module, taps: tuple[int, ...], channels: int) -> nn.Sequential:
    conv = layer.conv
    if conv.stride != (2, 2) or conv.out_channels != channels or conv.padding != (1, 1):
        raise RuntimeError("Unexpected MobileViT-S downsampling layer layout.")
    conv.stride = (1, 1)
    return nn.Sequential(layer, _FixedBlurPool(channels, taps))


class _SEBlockV9(nn.Module):
    """Squeeze-and-Excitation block with reduction=8."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels // 8
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class _MultiScaleResidualV9(nn.Module):
    """RepMSDW + BN/SiLU/1x1/BN residual block with DropPath."""

    def __init__(self, channels: int, deploy: bool = False, drop_path_prob: float = 0.05) -> None:
        super().__init__()
        from timm.layers import DropPath

        self.rep = RepMSDW(channels, stride=1, deploy=bool(deploy), use_activation=False)
        self.drop_path = DropPath(drop_path_prob, scale_by_keep=True) if drop_path_prob > 0.0 else nn.Identity()
        self.project = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop_path(self.project(self.rep(x)))


class _ResidualCoordinateAttentionV9(nn.Module):
    """Residual Coordinate Attention block (reduction=16)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ca = CoordinateAttention(channels, channels, reduction=16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ca(x)


class MobileViTSV9Steel(MobileViTSSteel):
    """MobileViT-S V9 Clean: BlurPool + RepMSDW + DropPath(0.05) + SE + ResCA + Cross-Stage Fusion (Chau Anh)."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.2, deploy: bool = False) -> None:
        super().__init__(num_classes=num_classes, dropout=dropout)
        self.deploy = bool(deploy)
        stages = self.backbone.stages
        self.backbone.stem = _anti_alias_conv(self.backbone.stem, (1, 4, 6, 4, 1), 16)
        for idx, channels in enumerate((128, 256, 384, 512), start=1):
            block = stages[idx][0]
            block.conv2_kxk = _anti_alias_conv(block.conv2_kxk, (1, 2, 1), channels)

        for i, c in enumerate((96, 128, 160)):
            stage = stages[i + 2]
            stage.add_module("ms", _MultiScaleResidualV9(c, deploy=self.deploy, drop_path_prob=0.05))
            stage.add_module("se", _SEBlockV9(c))
            stage.add_module("coord", _ResidualCoordinateAttentionV9(c))

        self.fusion = nn.Sequential(
            nn.LayerNorm(2 * sum((96, 128, 160))),
            nn.Linear(2 * sum((96, 128, 160)), 640, bias=False),
            nn.BatchNorm1d(640),
        )

    def switch_to_deploy(self) -> MobileViTSV9Steel:
        """Idempotently fuse RepMSDW branches in stages 2..4."""
        for idx in (2, 3, 4):
            self.backbone.stages[idx].ms.rep.switch_to_deploy()
        self.deploy = True
        return self.eval()

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        net = self.backbone
        out = net.stem(x)
        pooled = []
        for idx, stage in enumerate(net.stages):
            out = stage(out)
            if idx >= 2:
                var, mean = torch.var_mean(out.float(), dim=(2, 3), unbiased=False)
                pooled.extend([mean, (var + 1e-5).sqrt()])
        deep = net.head.global_pool(net.final_conv(out)).flatten(1)
        return deep + 0.35 * self.fusion(torch.cat(pooled, dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        head = self.backbone.head
        return head.fc(head.drop(self.extract_features(x)))
