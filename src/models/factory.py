"""Unified model factory for MobileNetV2 variants and the ResNet-18 baseline."""

from __future__ import annotations

import torch.nn as nn

from src.models.ca_ms_mobilenet_v2 import CAMSMobileNetV2


SUPPORTED_MODELS = ("mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2", "resnet18", "ca_resnet18")


def build_model(
    model_name: str,
    num_classes: int = 6,
    width_mult: float = 1.0,
    dropout: float = 0.2,
    ca_stages: tuple[int, ...] | list[int] = (4, 5, 6),
    use_multiscale: bool = True,
    use_ca: bool = True,
    drop_path_rate: float = 0.15,
) -> nn.Module:
    """Instantiate a benchmark architecture with train-from-scratch initialization."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            f"Unknown model_name {model_name!r}. Supported models: {SUPPORTED_MODELS}."
        )

    key = model_name.strip().lower()
    if key == "ca_resnet18":
        from src.models.ca_resnet18 import CAResNet18

        return CAResNet18(
            num_classes=num_classes,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
        )

    if key == "resnet18":
        from src.models.resnet18 import ResNet18Base

        return ResNet18Base(num_classes=num_classes, dropout=dropout)

    if key == "mobilenetv2":
        from src.models.mobilenet_v2_base import MobileNetV2Base

        return MobileNetV2Base(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
        )

    if key == "cbam_mobilenetv2":
        from src.models.cbam_mobilenet_v2 import CBAMMobileNetV2

        return CBAMMobileNetV2(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
        )

    if key == "ca_ms_mobilenetv2":
        return CAMSMobileNetV2(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            ca_stages=tuple(ca_stages),
            use_multiscale=use_multiscale,
            use_ca=use_ca,
        )

    raise ValueError(
        f"Unknown model_name {model_name!r}. Supported models: {SUPPORTED_MODELS}."
    )
