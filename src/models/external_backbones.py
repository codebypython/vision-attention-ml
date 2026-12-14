"""Adapters and state_dict key alignment for external 4-model benchmark backbones."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torchvision.models as tvm


class ResNet18Steel(nn.Module):
    """Standard torchvision ResNet-18 (weights=None) with Dropout(0.2), 512-D features, and conv_head."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = tvm.resnet18(weights=None)
        in_features = int(self.backbone.fc.in_features)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(in_features, int(num_classes)),
        )

    @property
    def conv_head(self) -> nn.Module:
        """Expose final residual stage for Grad-CAM without duplicating state_dict keys."""
        return self.backbone.layer4

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 512-D pooled feature embeddings before the classifier head."""
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        x = b.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.backbone.fc(feats)


class EfficientNetB0Steel(nn.Module):
    """Standard torchvision EfficientNet-B0 (weights=None) with 1280-D features and conv_head."""

    def __init__(
        self,
        num_classes: int = 6,
        dropout: float = 0.2,
        stochastic_depth_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = tvm.efficientnet_b0(
            weights=None,
            num_classes=int(num_classes),
            dropout=float(dropout),
            stochastic_depth_prob=float(stochastic_depth_prob),
        )

    @property
    def conv_head(self) -> nn.Module:
        """Expose final conv block for Grad-CAM without duplicating state_dict keys."""
        return self.backbone.features[-1]

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 1280-D pooled feature embeddings before the classifier head."""
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.backbone.classifier(feats)


class MobileViTSSteel(nn.Module):
    """timm MobileViT-S (pretrained=False) wrapper exposing 640-D embeddings and conv_head."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.2) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "timm is required to instantiate 'mobilevit_s'. Install it via `pip install timm`."
            ) from exc

        self.backbone = timm.create_model(
            "mobilevit_s",
            pretrained=False,
            num_classes=int(num_classes),
            drop_rate=float(dropout),
        )

    @property
    def conv_head(self) -> nn.Module:
        """Expose final_conv for Grad-CAM without duplicating state_dict keys."""
        return self.backbone.final_conv

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 640-D pooled feature embeddings before the linear classifier."""
        feats = self.backbone.forward_features(x)
        pooled = self.backbone.forward_head(feats, pre_logits=True)
        return torch.flatten(pooled, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def _rewrite_classifier_aliases(sd: dict[str, torch.Tensor], target_keys: set[str]) -> dict[str, torch.Tensor]:
    """Map common classifier head key variants (fc.weight <-> fc.1.weight, classifier.*)."""
    out = dict(sd)
    alias_pairs = (
        ("fc.weight", "fc.1.weight"),
        ("fc.bias", "fc.1.bias"),
        ("backbone.fc.weight", "backbone.fc.1.weight"),
        ("backbone.fc.bias", "backbone.fc.1.bias"),
        ("classifier.weight", "classifier.1.weight"),
        ("classifier.bias", "classifier.1.bias"),
        ("backbone.classifier.weight", "backbone.classifier.1.weight"),
        ("backbone.classifier.bias", "backbone.classifier.1.bias"),
    )
    for k_a, k_b in alias_pairs:
        if k_a in out and k_a not in target_keys and k_b in target_keys and k_b not in out:
            out[k_b] = out.pop(k_a)
        elif k_b in out and k_b not in target_keys and k_a in target_keys and k_a not in out:
            out[k_a] = out.pop(k_b)
    return out


def align_state_dict_keys(
    raw_sd: dict[str, Any],
    target_model: nn.Module,
) -> dict[str, torch.Tensor]:
    """Align external checkpoint state_dict keys (DataParallel, backbone/model prefixes, head aliases)."""
    target_keys = set(target_model.state_dict().keys())

    stripped: dict[str, torch.Tensor] = {}
    for key, val in raw_sd.items():
        clean_key = key[7:] if key.startswith("module.") else key
        stripped[clean_key] = val

    candidates: list[dict[str, torch.Tensor]] = [stripped]
    # Try adding or stripping common wrapper prefixes.
    candidates.append({f"backbone.{k}": v for k, v in stripped.items()})
    for src_prefix in ("model.", "network."):
        if any(k.startswith(src_prefix) for k in stripped):
            plen = len(src_prefix)
            candidates.append(
                {(f"backbone.{k[plen:]}" if k.startswith(src_prefix) else k): v for k, v in stripped.items()}
            )
            candidates.append(
                {(k[plen:] if k.startswith(src_prefix) else k): v for k, v in stripped.items()}
            )
    if any(k.startswith("backbone.") for k in stripped):
        candidates.append(
            {(k[9:] if k.startswith("backbone.") else k): v for k, v in stripped.items()}
        )

    for cand in candidates:
        aliased = _rewrite_classifier_aliases(cand, target_keys)
        if set(aliased.keys()) == target_keys:
            return aliased

    best = _rewrite_classifier_aliases(stripped, target_keys)
    missing = sorted(target_keys - set(best.keys()))[:8]
    unexpected = sorted(set(best.keys()) - target_keys)[:8]
    raise RuntimeError(
        f"Failed to align state_dict keys for {target_model.__class__.__name__}: "
        f"missing={missing}, unexpected={unexpected}"
    )
