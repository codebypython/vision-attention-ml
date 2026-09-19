"""Standalone hook-based Grad-CAM explainability and 4x4 visual comparison grid."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

if "matplotlib.pyplot" not in sys.modules and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.evaluation.ieee_style import ieee_style_context, save_ieee_dual
from src.models.coordinate_attention import CoordinateAttention

DEFAULT_MODEL_TITLES: dict[str, str] = {
    "mobilenetv2": "MobileNetV2",
    "cbam_mobilenetv2": "CBAM-MobileNetV2",
    "ca_ms_mobilenetv2": "CA-MS-MobileNetV2",
}


def _prepare_single_input(input_tensor: torch.Tensor, caller: str = "GradCAM") -> torch.Tensor:
    """Validate and coerce a single sample tensor to shape (1, 3, H, W)."""
    if input_tensor.ndim == 3:
        return input_tensor.unsqueeze(0)
    if input_tensor.ndim == 4 and input_tensor.shape[0] == 1:
        return input_tensor
    raise ValueError(
        f"{caller} expects single sample shape (3, H, W) or (1, 3, H, W), got {tuple(input_tensor.shape)}."
    )


def _locate_last_ca_module(model: nn.Module, stage_idx: int) -> nn.Module:
    """Find the final CoordinateAttention module inside 1-based stage `stage_idx`."""
    stages = getattr(model, "stages", None)
    if stages is None or not isinstance(stages, nn.Sequential):
        raise ValueError("Model must expose a sequential 'stages' attribute.")

    idx = int(stage_idx)
    if idx < 1 or idx > len(stages):
        raise ValueError(f"stage_idx must be in 1..{len(stages)}, got {stage_idx}.")

    target_stage = stages[idx - 1]
    ca_modules = [
        module
        for module in target_stage.modules()
        if isinstance(module, CoordinateAttention)
        or (
            module.__class__.__name__ == "CoordinateAttention"
            and hasattr(module, "conv_h")
            and hasattr(module, "conv_w")
        )
    ]
    if not ca_modules:
        raise ValueError(f"No CoordinateAttention module found inside Stage {idx}.")
    return ca_modules[-1]


def extract_ca_directional_profiles(
    model: nn.Module,
    input_tensor: torch.Tensor,
    stage_idx: int = 5,
) -> dict[str, Any]:
    """Capture upsampled 1D Coordinate Attention Y/X profiles from the last CA block in Stage `stage_idx`."""
    x = _prepare_single_input(input_tensor, caller="extract_ca_directional_profiles")
    _, _, input_h, input_w = x.shape

    ca_module = _locate_last_ca_module(model, stage_idx=stage_idx)
    first_param = next(model.parameters(), None)
    model_device = first_param.device if first_param is not None else x.device
    was_training = model.training
    model.eval()

    captured: dict[str, torch.Tensor | None] = {"h": None, "w": None}

    def _hook_h(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        captured["h"] = output.detach()

    def _hook_w(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        captured["w"] = output.detach()

    handles = [
        ca_module.conv_h.register_forward_hook(_hook_h),
        ca_module.conv_w.register_forward_hook(_hook_w),
    ]

    try:
        with torch.no_grad():
            logits = model(x.to(model_device))
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)
        pred_idx = int(logits.argmax(dim=1).item())

        raw_h = captured["h"]
        raw_w = captured["w"]
        if raw_h is None or raw_w is None:
            raise RuntimeError(
                f"Failed to capture CoordinateAttention conv_h/conv_w outputs in Stage {stage_idx}."
            )

        # CoordinateAttention applies .sigmoid() after conv_h (1, C, H, 1) and conv_w (1, C, 1, W).
        a_h_1d = torch.sigmoid(raw_h).mean(dim=1).permute(0, 2, 1)  # (1, 1, H)
        a_w_1d = torch.sigmoid(raw_w).mean(dim=1)  # (1, 1, W)

        y_up = F.interpolate(a_h_1d, size=input_h, mode="linear", align_corners=False)[0, 0]
        x_up = F.interpolate(a_w_1d, size=input_w, mode="linear", align_corners=False)[0, 0]

        return {
            "y_profile": y_up.detach().cpu().numpy().astype(np.float32),
            "x_profile": x_up.detach().cpu().numpy().astype(np.float32),
            "pred_idx": pred_idx,
            "probs": probs,
        }
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
        if was_training:
            model.train()


class GradCAM:
    """Hook-based Grad-CAM targeting `model.conv_head` with explicit hook cleanup."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        if target_layer is None:
            target_layer = getattr(model, "conv_head", None)
        if target_layer is None:
            raise ValueError(
                "Target layer not provided and model does not expose 'conv_head'."
            )
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[Any] = []
        self.last_pred_idx: int | None = None
        self.last_probs: np.ndarray | None = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Attach forward activation and backward gradient hooks onto target_layer."""
        if self._handles:
            return

        def _forward_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            self._activations = output.detach()

        def _backward_hook(
            _module: nn.Module,
            _grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            if grad_output and grad_output[0] is not None:
                self._gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(_forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(_backward_hook))

    def remove_hooks(self) -> None:
        """Detach registered hooks and clear retained tensor references."""
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()
        self._activations = None
        self._gradients = None

    def close(self) -> None:
        """Alias for remove_hooks()."""
        self.remove_hooks()

    def __enter__(self) -> GradCAM:
        self._register_hooks()
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.remove_hooks()

    def __del__(self) -> None:
        try:
            self.remove_hooks()
        except Exception:
            pass

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Compute normalized (H, W) Grad-CAM heatmap, predicted index, and softmax probabilities."""
        if not self._handles:
            self._register_hooks()

        x = _prepare_single_input(input_tensor, caller="GradCAM")

        model_device = next(self.model.parameters()).device
        was_training = self.model.training
        self.model.eval()

        _, _, input_h, input_w = x.shape
        x_var = x.to(model_device).detach().requires_grad_(True)

        self._activations = None
        self._gradients = None
        self.model.zero_grad(set_to_none=True)

        try:
            with torch.enable_grad():
                logits = self.model(x_var)
                probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)
                pred_idx = int(logits.argmax(dim=1).item())
                cls_idx = pred_idx if target_class is None else int(target_class)

                score = logits[0, cls_idx]
                score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    "GradCAM failed to capture activations/gradients on target layer."
                )

            activations = self._activations
            gradients = self._gradients
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * activations, dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=(input_h, input_w),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)

            cam_min = float(cam_np.min())
            cam_max = float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros((input_h, input_w), dtype=np.float32)

            self.last_pred_idx = pred_idx
            self.last_probs = probs
            return cam_np, pred_idx, probs
        finally:
            self._activations = None
            self._gradients = None
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> np.ndarray:
        """Return normalized (H, W) Grad-CAM heatmap in [0, 1] as float32 ndarray."""
        cam_np, _, _ = self.generate(input_tensor, target_class=target_class)
        return cam_np


def _to_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Convert a 2D/3D grayscale or RGB array into contiguous (H, W, 3) uint8 RGB."""
    arr = np.asarray(img)
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.max() <= 1.0 and arr.min() >= 0.0 else 1.0
        arr_u8 = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    else:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    if arr_u8.ndim == 2:
        return np.stack([arr_u8, arr_u8, arr_u8], axis=-1)
    if arr_u8.ndim == 3 and arr_u8.shape[2] == 1:
        squeezed = arr_u8[:, :, 0]
        return np.stack([squeezed, squeezed, squeezed], axis=-1)
    if arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
        return arr_u8
    raise ValueError(f"Unsupported image shape for overlay: {arr.shape}")


def overlay_cam_on_gray(
    gray_img: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay a [0, 1] Grad-CAM heatmap onto a grayscale steel surface image in RGB uint8."""
    base_rgb = _to_rgb_uint8(gray_img)
    height, width = base_rgb.shape[:2]

    cam_arr = np.asarray(cam, dtype=np.float32)
    if cam_arr.ndim != 2:
        raise ValueError(f"Expected 2D cam heatmap, got shape {cam_arr.shape}")
    if cam_arr.shape != (height, width):
        cam_arr = cv2.resize(cam_arr, (width, height), interpolation=cv2.INTER_LINEAR)
    cam_arr = np.clip(cam_arr, 0.0, 1.0)

    heatmap_bgr = cv2.applyColorMap(np.uint8(np.round(cam_arr * 255.0)), colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = (1.0 - float(alpha)) * base_rgb.astype(np.float32) + float(alpha) * heatmap_rgb.astype(
        np.float32
    )
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _format_label_name(raw_name: str) -> str:
    """Format canonical defect class name into clean academic display text."""
    return str(raw_name).replace("_", " ").replace("-", " ").title()


def plot_gradcam_grid(
    samples: list[dict[str, Any]],
    models: dict[str, nn.Module],
    save_path: str | Path,
    device: str | torch.device = "cpu",
    alpha: float = 0.45,
    dpi: int = 300,
    model_order: tuple[str, ...] = ("mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2"),
    model_titles: dict[str, str] | None = None,
    title: str = "Grad-CAM Visual Attention Comparison Across Models",
    pdf_path: str | Path | None = None,
) -> Path:
    """Plot and save 4x4 [Original | MobileNetV2 | CBAM-MobileNetV2 | CA-MS-MobileNetV2] grid at 300 DPI."""
    if not samples:
        raise ValueError("samples must contain at least one entry.")
    if not models:
        raise ValueError("models dictionary must contain at least one model.")

    if all(key in models for key in model_order):
        ordered_keys = list(model_order)
    else:
        ordered_keys = list(models.keys())

    title_map = dict(DEFAULT_MODEL_TITLES)
    if model_titles:
        title_map.update(model_titles)

    n_rows = len(samples)
    n_cols = 1 + len(ordered_keys)

    resolved_device = (
        torch.device("cpu")
        if (str(device).startswith("cuda") and not torch.cuda.is_available())
        else torch.device(device)
    )

    # Precompute overlays model-by-model so each GradCAM hook context cleans up cleanly.
    overlays_by_col: dict[str, list[tuple[np.ndarray, int, float]]] = {}
    for model_key in ordered_keys:
        model = models[model_key].to(resolved_device).eval()
        col_results: list[tuple[np.ndarray, int, float]] = []
        with GradCAM(model) as cam_extractor:
            for sample in samples:
                gray = sample.get("gray") if "gray" in sample else sample.get("image")
                if gray is None:
                    raise KeyError("Each sample dict must provide 'gray' (or 'image').")
                tensor = sample["tensor"]
                target_cls = sample.get("label_idx", None)
                cam_map, pred_idx, probs = cam_extractor.generate(tensor, target_class=target_cls)
                overlay_rgb = overlay_cam_on_gray(gray, cam_map, alpha=alpha)
                conf_pct = float(probs[pred_idx] * 100.0)
                col_results.append((overlay_rgb, pred_idx, conf_pct))
        overlays_by_col[model_key] = col_results

    with ieee_style_context():
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(3.1 * n_cols, 3.0 * n_rows),
            squeeze=False,
            facecolor="white",
        )

        col_headers = ["Original"] + [title_map.get(k, k) for k in ordered_keys]
        for col_idx, header in enumerate(col_headers):
            axes[0, col_idx].set_title(
                header, fontsize=11, fontweight="bold", pad=10, color="#0F172A"
            )

        for row_idx, sample in enumerate(samples):
            gray = sample.get("gray") if "gray" in sample else sample.get("image")
            orig_rgb = _to_rgb_uint8(gray)
            ax_orig = axes[row_idx, 0]
            ax_orig.imshow(orig_rgb)

            row_label = sample.get("label_name") or sample.get("class_name") or f"Sample {row_idx + 1}"
            ax_orig.set_ylabel(
                _format_label_name(str(row_label)),
                fontsize=10.5,
                fontweight="bold",
                color="#1E293B",
                labelpad=8,
            )

            for col_offset, model_key in enumerate(ordered_keys):
                ax = axes[row_idx, 1 + col_offset]
                overlay_rgb, _pred_idx, conf_pct = overlays_by_col[model_key][row_idx]
                ax.imshow(overlay_rgb)
                ax.text(
                    0.03,
                    0.96,
                    f"Conf: {conf_pct:.1f}%",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color="white",
                    bbox={"facecolor": "#0F172A", "alpha": 0.65, "edgecolor": "none", "pad": 2.0},
                )

            for col_idx in range(n_cols):
                ax = axes[row_idx, col_idx]
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#CBD5E1")
                    spine.set_linewidth(0.8)

        if title:
            fig.suptitle(title, fontsize=13, fontweight="bold", color="#0F172A", y=1.01)

        fig.tight_layout()
        out_path, _ = save_ieee_dual(fig, save_path, pdf_path=pdf_path, dpi=dpi)
        return out_path
