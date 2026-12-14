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
    "BlurPool2d",
    "RepMSDW",
    "FastCoordinateAttention",
    "CAMSMobileNetV2V2",
    "ResNet18Steel",
    "EfficientNetB0Steel",
    "MobileViTSSteel",
    "align_state_dict_keys",
    "build_model",
]


def __getattr__(name: str) -> Any:
    """Lazily expose CA-MS and factory symbols owned by sibling modules."""
    if name == "build_model":
        from .factory import build_model

        return build_model
    if name == "CoordinateAttention":
        from .coordinate_attention import CoordinateAttention

        return CoordinateAttention
    if name in ("CA_MS_InvertedResidual", "CAMSMobileNetV2"):
        from . import ca_ms_mobilenet_v2

        return getattr(ca_ms_mobilenet_v2, name)
    if name == "BlurPool2d":
        from .blur_pool import BlurPool2d

        return BlurPool2d
    if name == "RepMSDW":
        from .rep_ms_dw import RepMSDW

        return RepMSDW
    if name in ("FastCoordinateAttention", "CAMSMobileNetV2V2"):
        from . import ca_ms_mobilenet_v2_v2

        return getattr(ca_ms_mobilenet_v2_v2, name)
    if name in ("ResNet18Steel", "EfficientNetB0Steel", "MobileViTSSteel", "align_state_dict_keys"):
        from . import external_backbones

        return getattr(external_backbones, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
