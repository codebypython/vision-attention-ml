"""Model package exports for steel surface defect classification."""

from __future__ import annotations

from typing import Any

from .cbam_mobilenet_v2 import CBAM, CBAMMobileNetV2, ChannelAttention, SpatialAttention
from .mobilenet_v2_base import ConvBNReLU, InvertedResidual, MobileNetV2Base, init_kaiming_weights

__all__ = [
    "ConvBNReLU",
    "InvertedResidual",
    "MobileNetV2Base",
    "init_kaiming_weights",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "CBAMMobileNetV2",
    "CoordinateAttention",
    "CA_MS_InvertedResidual",
    "CAMSMobileNetV2",
    "build_model",
    "ResNet18Base",
    "CAResNet18",
]


def __getattr__(name: str) -> Any:
    """Lazily expose CA-MS and factory symbols owned by sibling modules."""
    if name == "CAResNet18":
        from .ca_resnet18 import CAResNet18

        return CAResNet18
    if name == "ResNet18Base":
        from .resnet18 import ResNet18Base

        return ResNet18Base
    if name == "build_model":
        from .factory import build_model

        return build_model
    if name == "CoordinateAttention":
        from .coordinate_attention import CoordinateAttention

        return CoordinateAttention
    if name in ("CA_MS_InvertedResidual", "CAMSMobileNetV2"):
        from . import ca_ms_mobilenet_v2

        return getattr(ca_ms_mobilenet_v2, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
