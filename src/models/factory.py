"""Unified model factory for MobileNetV2, CBAM-MobileNetV2, and CA-MS-MobileNetV2."""

from __future__ import annotations

import torch.nn as nn

from src.models.ca_ms_mobilenet_v2 import CAMSMobileNetV2
from src.models.ca_ms_mobilenet_v2_v2 import CAMSMobileNetV2V2


SUPPORTED_MODELS = (
    "mobilenetv2",
    "cbam_mobilenetv2",
    "ca_ms_mobilenetv2",
    "ca_ms_mobilenetv2_v2",
    "resnet18",
    "efficientnet_b0",
    "mobilevit_s",
    "ca_resnet18",
    "msf_efficientnet_b0_v5",
    "mobilevit_s_v9",
)


def build_model(
    model_name: str,
    num_classes: int = 6,
    width_mult: float = 1.0,
    dropout: float = 0.2,
    ca_stages: tuple[int, ...] | list[int] = (4, 5, 6),
    use_multiscale: bool = True,
    use_ca: bool = True,
    fixed_last_channel: int = 1280,
    use_blurpool: bool = True,
    use_rep_ms: bool = True,
    rep_ms_stages: tuple[int, ...] | list[int] = (4, 5, 6),
    ca_mode: str = "all_blocks",
    deploy: bool = False,
    stochastic_depth_prob: float = 0.2,
    drop_path_rate: float = 0.15,
    fusion_resolution: int = 14,
) -> nn.Module:
    """Instantiate one of the benchmark architectures with train-from-scratch initialization."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            f"Unknown model_name {model_name!r}. Supported models: {SUPPORTED_MODELS}."
        )

    key = model_name.strip().lower()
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

    if key == "ca_ms_mobilenetv2_v2":
        return CAMSMobileNetV2V2(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            fixed_last_channel=fixed_last_channel,
            use_blurpool=use_blurpool,
            use_rep_ms=use_rep_ms,
            rep_ms_stages=tuple(rep_ms_stages),
            use_ca=use_ca,
            ca_stages=tuple(ca_stages),
            ca_mode=ca_mode,
            deploy=deploy,
        )

    if key == "resnet18":
        from src.models.external_backbones import ResNet18Steel

        return ResNet18Steel(num_classes=num_classes, dropout=dropout)

    if key == "efficientnet_b0":
        from src.models.external_backbones import EfficientNetB0Steel

        return EfficientNetB0Steel(
            num_classes=num_classes,
            dropout=dropout,
            stochastic_depth_prob=stochastic_depth_prob,
        )

    if key == "mobilevit_s":
        from src.models.external_backbones import MobileViTSSteel

        return MobileViTSSteel(num_classes=num_classes, dropout=dropout)

    if key == "ca_resnet18":
        from src.models.team_upgraded_backbones import CAResNet18Steel

        return CAResNet18Steel(
            num_classes=num_classes,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
        )

    if key == "msf_efficientnet_b0_v5":
        from src.models.team_upgraded_backbones import MSFEfficientNetB0V5Steel

        return MSFEfficientNetB0V5Steel(
            num_classes=num_classes,
            dropout=dropout,
            stochastic_depth_prob=stochastic_depth_prob,
            fusion_resolution=fusion_resolution,
        )

    if key == "mobilevit_s_v9":
        from src.models.team_upgraded_backbones import MobileViTSV9Steel

        return MobileViTSV9Steel(
            num_classes=num_classes,
            dropout=dropout,
            deploy=deploy,
        )

    raise ValueError(
        f"Unknown model_name {model_name!r}. Supported models: {SUPPORTED_MODELS}."
    )
