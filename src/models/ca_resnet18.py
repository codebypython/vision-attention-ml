"""Coordinate-Attentive Multi-Layer Fusion ResNet-18 with Stochastic Depth."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision.ops import StochasticDepth

from src.models.coordinate_attention import CoordinateAttention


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
        identity = (
            self.block.downsample(x)
            if self.block.downsample is not None
            else x
        )
        out = self.block.relu(self.block.bn1(self.block.conv1(x)))
        out = self.block.bn2(self.block.conv2(out))
        out = self.drop_path(out)
        return self.block.relu(out + identity)


class CAResNet18(nn.Module):
    """Train-from-scratch ResNet-18 enhanced with CA, Layer3+4 fusion, and DropPath."""

    def __init__(
        self,
        num_classes: int = 6,
        dropout: float = 0.2,
        drop_path_rate: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone = resnet18(weights=None, num_classes=num_classes)
        self._apply_stochastic_depth(float(drop_path_rate))

        # Directional attention after Stage 3 (14x14) and Stage 4 (7x7).
        self.ca3 = CoordinateAttention(256, 256, reduction=32)
        self.ca4 = CoordinateAttention(512, 512, reduction=32)

        # Fuse fine-grained 14x14 (256-D) and semantic 7x7 (512-D) features into 512-D.
        self.fusion = nn.Sequential(
            nn.Linear(256 + 512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)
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
        # Expose the final spatial CA block for shared Grad-CAM hooks without duplicating weights.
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

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.extract_features(x)
        logits = self.backbone.fc(self.dropout(features))
        return logits, features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_features(x)[0]
