"""Generate symmetric deep quantitative analysis and 600-DPI figures for all 4 team models."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.manifold import TSNE
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_unified_4model_benchmark import MODEL_COLORS, MODEL_DISPLAY, MODEL_SHORT, _load_external_checkpoint
from src.datasets.steel_dataset import SteelDefectDataset, _make_dataloader
from src.datasets.transforms import CLASS_NAMES, apply_input_mode, load_grayscale_image, resolve_manifest_filepath
from src.evaluation.ieee_style import ieee_style_context
from src.evaluation.metrics import _evaluate_split, resolve_device
from src.models.factory import build_model

OFFICIAL_KEYS: tuple[str, ...] = ("resnet18", "efficientnet_b0", "mobilevit_s", "ca_ms_mobilenetv2_v2")
SHORT_FILE: dict[str, str] = {
    "resnet18": "01_resnet18",
    "efficientnet_b0": "02_efficientnet_b0",
    "mobilevit_s": "03_mobilevit_s",
    "ca_ms_mobilenetv2_v2": "04_cams_v2",
}
SPLIT_MANIFESTS: dict[str, Path] = {
    "test_neu_clean": PROJECT_ROOT / "data/processed/manifests/test_neu_clean.csv",
    "test_enriched": PROJECT_ROOT / "data/processed/manifests/test_enriched.csv",
    "test_blur": PROJECT_ROOT / "data/stress_test/test_blur.csv",
    "test_glare": PROJECT_ROOT / "data/stress_test/test_glare.csv",
}
SPLIT_LABELS: dict[str, str] = {
    "test_neu_clean": "Test_NEU_Clean",
    "test_enriched": "Test_Enriched",
    "test_blur": "Test_Blur",
    "test_glare": "Test_Glare",
}
CLASS_SHORT: tuple[str, ...] = ("crazing", "inclusion", "patches", "pitted", "rolled", "scratches")
CLASS_COLORS: tuple[str, ...] = ("#1F4E79", "#D97706", "#0F766E", "#B91C1C", "#6D28D9", "#374151")


def _extract_features_and_logits(
    model: torch.nn.Module,
    loader: Any,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run forward pass returning (embeddings, logits, labels)."""
    model.eval()
    feats, logits_list, labels_list = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            f = model.extract_features(x)
            out = model(x)
            feats.append(f.cpu().numpy())
            logits_list.append(out.cpu().numpy())
            labels_list.append(y.numpy())
    return np.concatenate(feats, axis=0), np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)


def _compute_gradcam_map(model: torch.nn.Module, x_tensor: torch.Tensor, target_class: int) -> np.ndarray:
    """Compute retained-grad Grad-CAM heatmap in [0, 1] resized to (224, 224)."""
    acts: dict[str, torch.Tensor] = {}

    def fwd_hook(_m: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        out.retain_grad()
        acts["v"] = out

    handle = model.conv_head.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x_tensor)
        score = logits[0, target_class]
        score.backward()
        act = acts["v"][0].detach()
        grad = acts["v"].grad[0].detach()
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cv2.resize(cam.astype(np.float32), (224, 224))
    finally:
        handle.remove()


def _load_normalized_history(model_key: str, seed: int) -> dict[str, np.ndarray]:
    """Load training history JSON and normalize accuracy/F1 to percentage [0, 100]."""
    fname_map = {
        "resnet18": f"resnet18_seed{seed}.json",
        "efficientnet_b0": f"efficientnet_b0_seed{seed}.json",
        "mobilevit_s": f"mobilevit_s_seed{seed}.json",
        "ca_ms_mobilenetv2_v2": f"ca_ms_v2_seed{seed}.json",
    }
    raw = json.loads((PROJECT_ROOT / "reports/unified_4models/histories" / fname_map[model_key]).read_text(encoding="utf-8"))
    if "rows" in raw:
        rows = raw["rows"]
        tl = np.array([r["train_loss"] for r in rows], dtype=np.float64)
        vl = np.array([r["val_loss"] for r in rows], dtype=np.float64)
        vf = np.array([r["val_f1"] for r in rows], dtype=np.float64)
        lr = np.array([r["lr"] for r in rows], dtype=np.float64)
    else:
        tl = np.array(raw["train_loss"], dtype=np.float64)
        vl = np.array(raw["val_loss"], dtype=np.float64)
        vf = np.array(raw.get("val_f1", raw.get("val_macro_f1")), dtype=np.float64)
        lr = np.array(raw.get("lrs", [1e-3] * len(tl)), dtype=np.float64)
    if vf.max() <= 1.05:
        vf = vf * 100.0
    return {"train_loss": tl, "val_loss": vl, "val_f1": vf, "lr": lr}


def _inspect_model_profiles() -> dict[str, Any]:
    """Inspect real PyTorch layer/stage parameter counts for all 4 upgraded models."""
    profiles: dict[str, Any] = {}
    configs = {
        "resnet18": ("ca_resnet18", {"num_classes": 6, "dropout": 0.2, "drop_path_rate": 0.15}),
        "efficientnet_b0": ("msf_efficientnet_b0_v5", {"num_classes": 6, "dropout": 0.2, "stochastic_depth_prob": 0.2, "fusion_resolution": 14}),
        "mobilevit_s": ("mobilevit_s_v9", {"num_classes": 6, "dropout": 0.2, "deploy": True}),
        "ca_ms_mobilenetv2_v2": (
            "ca_ms_mobilenetv2_v2",
            {
                "width_mult": 1.10,
                "use_blurpool": True,
                "use_rep_ms": True,
                "rep_ms_stages": (3, 4, 5, 6),
                "use_ca": True,
                "ca_stages": (4, 5, 6),
                "ca_mode": "all_blocks",
            },
        ),
    }
    for key, (mname, kw) in configs.items():
        m = build_model(mname, **kw)
        total_p = sum(p.numel() for p in m.parameters())
        stage_rows = []
        if key == "resnet18":
            b = m.backbone
            parts = [
                ("Stem (Conv 7x7 s=2 + BN + ReLU + MaxPool 3x3 s=2)", [b.conv1, b.bn1]),
                ("Stage 1 (2x BasicBlock 3x3, C=64, 56x56)", [b.layer1]),
                ("Stage 2 (2x DropPath BasicBlock 3x3, C=128, 28x28)", [b.layer2]),
                ("Stage 3 (2x DropPath BasicBlock + CA3, C=256, 14x14)", [b.layer3, m.ca3]),
                ("Stage 4 (2x DropPath BasicBlock + CA4, C=512, 7x7)", [b.layer4, m.ca4]),
                ("Fusion (768->512) + Classifier Head (512->6)", [m.fusion, b.fc]),
            ]
        elif key == "efficientnet_b0":
            feats = m.features
            parts = [(f"Backbone Stage {i} ({type(feats[i]).__name__})", [feats[i]]) for i in range(len(feats))]
            parts.append(("CA5 + MSF Proj (3/5/8 -> 14x14) + Head + Classifier (256->6)", [m.ca5, m.proj3, m.proj5, m.proj8, m.conv_head, m.post_fuse_downsample, m.classifier]))
        elif key == "mobilevit_s":
            b = m.backbone
            parts = [("Stem (Conv 3x3 + 5-tap BlurPool s=2, C=16, 112x112)", [b.stem])]
            for i, st in enumerate(b.stages):
                parts.append((f"Stage {i+1} ({type(st).__name__})", [st]))
            parts.append(("Cross-Stage Fusion (Mean+Std) + Final Conv 1x1 + Head (640->6)", [m.fusion, b.final_conv, b.head]))
        else:
            parts = [
                ("Stem (Wide Conv 3x3 + BlurPool s=2 + DWConv 5x5, C=40, 112x112)", [m.stem]),
                ("Stage 1 (InvertedResidual t=1, C=16->24, 112x112)", [m.stages[0]]),
                ("Stage 2 (2x IR s=2 via BlurPool, C=24->32, 56x56)", [m.stages[1]]),
                ("Stage 3 (3x RepMSDW s=2 via BlurPool, C=32->40, 28x28)", [m.stages[2]]),
                ("Stage 4 (4x RepMSDW + FastCA, C=64->72, 14x14)", [m.stages[3]]),
                ("Stage 5 (3x RepMSDW + FastCA, C=96->104, 14x14)", [m.stages[4]]),
                ("Stage 6 (3x RepMSDW + FastCA, C=160->176, 7x7)", [m.stages[5]]),
                ("Stage 7 (1x IR, C=320->352, 7x7)", [m.stages[6]]),
                ("Conv Head 1x1 (C=1280) + Classifier (GAP + Dropout + Linear)", [m.conv_head, m.classifier]),
            ]
        for label, mods in parts:
            n_p = sum(p.numel() for mod in mods for p in mod.parameters())
            stage_rows.append({"stage": label, "params": int(n_p), "pct": round(100.0 * n_p / max(1, total_p), 2)})
        extra: dict[str, Any] = {"total_params": int(total_p), "stages": stage_rows}
        if hasattr(m, "switch_to_deploy"):
            m.eval()
            m.switch_to_deploy()
            extra["deploy_params"] = int(sum(p.numel() for p in m.parameters()))
        profiles[key] = extra
    return profiles


def _draw_arch_diagrams(fig_dir: Path) -> None:
    """Draw 4 clean 600-DPI technical architecture diagrams."""
    def box(ax: Any, x: float, y: float, w: float, h: float, text: str, fc: str = "#F0F5FA", ec: str = "#1F4E79", tc: str = "#111827", fs: float = 8.5, bold: bool = False) -> None:
        p = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", family="DejaVu Sans")

    def arrow(ax: Any, x1: float, y1: float, x2: float, y2: float, color: str = "#334155") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=1, shrinkB=1))

    specs = [
        (
            "fig_arch_01_resnet18.png",
            "Kiến trúc ResNet-18 (Phan Thị Như Ngọc) — 11.180M Params | 1.824G MACs",
            [
                ("Đầu vào\n3x224x224\n(fusion_3ch)", "#E2E8F0", "#475569"),
                ("Stem\nConv 7x7 s=2\nMaxPool 3x3 s=2\n64x56x56", "#DBEAFE", "#1F4E79"),
                ("Stage 1\n2x BasicBlock\n3x3 + Skip\n64x56x56", "#F0F5FA", "#1F4E79"),
                ("Stage 2\n2x BasicBlock\ns=2 + 1x1 Proj\n128x28x28", "#F0F5FA", "#1F4E79"),
                ("Stage 3\n2x BasicBlock\ns=2 + 1x1 Proj\n256x14x14", "#F0F5FA", "#1F4E79"),
                ("Stage 4\n2x BasicBlock\ns=2 + 1x1 Proj\n512x7x7", "#EDE9FE", "#6D28D9"),
                ("GAP + FC\n512 -> 6 lớp", "#DCFCE7", "#15803D"),
            ],
            "Đặc trưng quy nạp: Phép cộng phần dư đồng nhất (y = F(x) + x) kết hợp Stem 7x7 giúp bảo toàn biên thô khi ảnh bị nhòe chuyển động (Motion Blur).",
        ),
        (
            "fig_arch_02_efficientnet_b0.png",
            "Kiến trúc EfficientNet-B0 (Nguyễn Thanh Huyền) — 4.015M Params | 0.414G MACs",
            [
                ("Đầu vào\n3x224x224\n(fusion_3ch)", "#E2E8F0", "#475569"),
                ("Stem\nConv 3x3 s=2\nSwish\n32x112x112", "#DBEAFE", "#1F4E79"),
                ("Stage 2-3\nMBConv1/6 (3x3)\n+ SE Channel Attn\n24x56x56", "#D1FAE5", "#047857"),
                ("Stage 4-5\nMBConv6 (5x5)\n+ SE Channel Attn\n80x14x14", "#D1FAE5", "#047857"),
                ("Stage 6-7\nMBConv6 (5x5/3x3)\n+ SE Channel Attn\n320x7x7", "#D1FAE5", "#047857"),
                ("Conv 1x1\n1280x7x7", "#F0F5FA", "#1F4E79"),
                ("GAP + Drop(0.2)\nFC 1280 -> 6", "#DCFCE7", "#15803D"),
            ],
            "Đặc trưng quy nạp: Mở rộng đồng đều (d=1.0, w=1.0, r=224) + Squeeze-and-Excitation (SE) nén toàn cục tối ưu cho phân biệt ngoài miền Enriched.",
        ),
        (
            "fig_arch_03_mobilevit_s.png",
            "Kiến trúc MobileViT-S (Lê Nguyễn Châu Anh) — 4.929M Params | 1.420G MACs",
            [
                ("Đầu vào\n3x224x224\n(fusion_3ch)", "#E2E8F0", "#475569"),
                ("Stem + MV2\nConv 3x3 s=2\nMV2 Stages 1-2\n64x56x56", "#FEF3C7", "#B45309"),
                ("Stage 3 (MV2)\nLocal Conv 3x3\n96x28x28", "#FEF3C7", "#B45309"),
                ("MobileViT Block 1\nUnfold(2x2) -> 4x\nMHSA -> Fold\n96x28x28", "#FFEDD5", "#C2410C"),
                ("MobileViT Block 2\nUnfold(2x2) -> 4x\nMHSA -> Fold\n128x14x14", "#FFEDD5", "#C2410C"),
                ("MobileViT Block 3\nUnfold(2x2) -> 3x\nMHSA -> Fold\n160x7x7", "#FFEDD5", "#C2410C"),
                ("Conv 1x1 (640)\nGAP + FC -> 6", "#DCFCE7", "#15803D"),
            ],
            "Đặc trưng quy nạp: Kết hợp cục bộ (MV2) và chú ý toàn cục (Transformer MHSA); đòi hỏi tập dữ liệu rất lớn để tránh quá khớp khi huấn luyện từ đầu.",
        ),
    ]
    for fname, title, blocks, note in specs:
        fig, ax = plt.subplots(figsize=(11.5, 3.3), dpi=600)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.text(0.5, 0.92, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1F4E79")
        n = len(blocks)
        w = 0.115
        gap = (0.94 - n * w) / max(1, n - 1)
        for i, (txt, fc, ec) in enumerate(blocks):
            x = 0.03 + i * (w + gap)
            box(ax, x, 0.28, w, 0.50, txt, fc=fc, ec=ec, fs=7.5, bold=(i in (0, n - 1)))
            if i < n - 1:
                arrow(ax, x + w + 0.002, 0.53, x + w + gap - 0.002, 0.53)
        ax.text(0.5, 0.11, note, ha="center", va="center", fontsize=8.2, style="italic", color="#334155")
        fig.savefig(fig_dir / fname, dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # Dedicated detailed diagram for CA-MS-MobileNetV2 v2 (V2-D)
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=600)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.94, "Kiến trúc Đề xuất CA-MS-MobileNetV2 v2 (V2-D) — 3.125M Params (Deploy) | 0.457G MACs", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#991B1B")
    top_blocks = [
        ("Đầu vào\n3x224x224\nfusion_3ch", "#E2E8F0", "#475569"),
        ("Wide Stem\nConv 3x3 s=1\nBlurPool s=2\nDW 5x5", "#DBEAFE", "#1F4E79"),
        ("Stage 1-2\nIR (w=1.10)\nBlurPool s=2", "#F0F5FA", "#1F4E79"),
        ("Stage 3\nRepMSDW\nBlurPool s=2", "#FEE2E2", "#B91C1C"),
        ("Stage 4-6\nRepMSDW +\nFastCA (14/7)", "#FEE2E2", "#991B1B"),
        ("Stage 7 +\nConv 1x1\n1280x7x7", "#F0F5FA", "#1F4E79"),
        ("GAP + Drop\nLinear\n1280 -> 6", "#DCFCE7", "#15803D"),
    ]
    n = len(top_blocks)
    w = 0.115
    gap = (0.94 - n * w) / (n - 1)
    for i, (txt, fc, ec) in enumerate(top_blocks):
        x = 0.03 + i * (w + gap)
        box(ax, x, 0.56, w, 0.30, txt, fc=fc, ec=ec, fs=7.5, bold=(i in (3, 4, 6)))
        if i < n - 1:
            arrow(ax, x + w + 0.002, 0.71, x + w + gap - 0.002, 0.71)

    # Bottom panel: RepMSDW algebraic reparameterization + FastCA
    box(ax, 0.03, 0.08, 0.54, 0.38, "", fc="#FFF7ED", ec="#C2410C")
    ax.text(0.30, 0.42, "Cơ chế Tái tham số hóa Cấu trúc RepMSDW (100% kênh)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#9A3412")
    box(ax, 0.05, 0.13, 0.24, 0.23, "Huấn luyện (5 nhánh //):\nDW 5x5 + DW 3x3 +\nDW 1x5 + DW 5x1 + Id\n(kèm BatchNorm từng nhánh)", fc="#FFFFFF", ec="#C2410C", fs=7.2)
    arrow(ax, 0.295, 0.245, 0.345, 0.245, color="#9A3412")
    box(ax, 0.35, 0.13, 0.20, 0.23, "Suy luận (switch_to_deploy):\n1 lớp DWConv 5x5 + bias\nSai số <= 3.58e-7\nKhông tốn chi phí đa nhánh", fc="#DCFCE7", ec="#15803D", fs=7.2, bold=True)

    box(ax, 0.60, 0.08, 0.37, 0.38, "", fc="#F0F9FF", ec="#1F4E79")
    ax.text(0.785, 0.42, "Khối FastCA & BlurPool2d", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1F4E79")
    ax.text(0.785, 0.24, "• BlurPool2d: Lọc thông thấp cố định [1,2,1] 2D\n  khử răng cưa aliasing khi stride=2 (0 tham số).\n• FastCA: Gộp 1D (H,1) & (1,W) + Hardswish /\n  Hardsigmoid gốc tăng tốc suy luận T4/RTX.", ha="center", va="center", fontsize=7.3, color="#1E293B")
    fig.savefig(fig_dir / "fig_arch_04_cams_v2.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_training_curves(fig_dir: Path) -> None:
    """Plot 4 individual training convergence figures + 1 cross-model overlay."""
    epochs = np.arange(1, 81)
    all_hist: dict[str, dict[str, np.ndarray]] = {}
    for key in OFFICIAL_KEYS:
        runs = [_load_normalized_history(key, s) for s in (42, 123, 2026)]
        tl = np.stack([r["train_loss"] for r in runs], axis=0)
        vl = np.stack([r["val_loss"] for r in runs], axis=0)
        vf = np.stack([r["val_f1"] for r in runs], axis=0)
        all_hist[key] = {"tl": tl, "vl": vl, "vf": vf}

        with ieee_style_context():
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=600)
            col = MODEL_COLORS[key]
            for ax, arr_tr, arr_va, title, ylab in [
                (ax1, tl, vl, f"{MODEL_SHORT[key]}: Hàm mất mát Train/Val (3 seeds)", "Cross-Entropy Loss"),
            ]:
                pass
            tl_m, tl_s = tl.mean(0), tl.std(0, ddof=1)
            vl_m, vl_s = vl.mean(0), vl.std(0, ddof=1)
            ax1.plot(epochs, tl_m, color="#1F4E79", lw=1.8, label="Train Loss (Mean)")
            ax1.fill_between(epochs, tl_m - tl_s, tl_m + tl_s, color="#1F4E79", alpha=0.15)
            ax1.plot(epochs, vl_m, color=col, lw=1.8, linestyle="--", label="Val Loss (Mean +/- Std)")
            ax1.fill_between(epochs, vl_m - vl_s, vl_m + vl_s, color=col, alpha=0.18)
            ax1.set_title(f"{MODEL_SHORT[key]}: Hội tụ Loss (80 Epoch)", fontsize=10, fontweight="bold")
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Loss")
            ax1.grid(True, linestyle=":", alpha=0.5)
            ax1.legend(loc="upper right", fontsize=8)

            vf_m, vf_s = vf.mean(0), vf.std(0, ddof=1)
            ax2.plot(epochs, vf_m, color=col, lw=2.0, label="Val Macro-F1 (Mean +/- Std)")
            ax2.fill_between(epochs, vf_m - vf_s, np.minimum(100.0, vf_m + vf_s), color=col, alpha=0.18)
            ax2.set_title(f"{MODEL_SHORT[key]}: Val Macro-F1 (%) qua 3 Seeds", fontsize=10, fontweight="bold")
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Val Macro-F1 (%)")
            ax2.set_ylim(max(0, float(vf_m.min()) - 8), 100.5)
            ax2.grid(True, linestyle=":", alpha=0.5)
            ax2.legend(loc="lower right", fontsize=8)
            fig.tight_layout()
            fig.savefig(fig_dir / f"fig_train_{SHORT_FILE[key]}.png", dpi=600, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    with ieee_style_context():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0), dpi=600)
        for key in OFFICIAL_KEYS:
            col = MODEL_COLORS[key]
            vf_m = all_hist[key]["vf"].mean(0)
            vl_m = all_hist[key]["vl"].mean(0)
            ax1.plot(epochs, vf_m, color=col, lw=1.9, label=MODEL_SHORT[key])
            ax2.plot(epochs, vl_m, color=col, lw=1.9, label=MODEL_SHORT[key])
        ax1.set_title("Đối sánh Val Macro-F1 (%) Trung bình 3 Seeds", fontsize=10, fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Val Macro-F1 (%)")
        ax1.set_ylim(45, 100.5)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="lower right", fontsize=8)

        ax2.set_title("Đối sánh Validation Loss Trung bình 3 Seeds", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Validation Loss")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_train_05_4models_overlay.png", dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def _plot_cm_roc_tsne_stats_gcam(
    fig_dir: Path,
    cm_agg: dict[str, dict[str, np.ndarray]],
    roc_data: dict[str, dict[str, Any]],
    manifold_data: dict[str, dict[str, Any]],
    stats_rows: list[dict[str, Any]],
    gcam_samples: dict[str, list[dict[str, Any]]],
) -> None:
    """Plot CM, ROC/PR, t-SNE, Bootstrap CI, and Grad-CAM figures."""
    # 1. Confusion Matrices (4 models x 3 splits)
    for key in OFFICIAL_KEYS:
        with ieee_style_context():
            fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), dpi=600)
            for ax, split in zip(axes, ("test_neu_clean", "test_enriched", "test_blur")):
                cm = cm_agg[key][split]
                cm_norm = cm.astype(np.float64) / np.maximum(1, cm.sum(axis=1, keepdims=True)) * 100.0
                ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
                for r in range(6):
                    for c in range(6):
                        val_pct = cm_norm[r, c]
                        cnt = int(cm[r, c])
                        txt_col = "white" if val_pct > 55 else "#0F172A"
                        ax.text(c, r, f"{val_pct:.0f}%\n({cnt})", ha="center", va="center", fontsize=6.5, color=txt_col)
                ax.set_xticks(range(6))
                ax.set_yticks(range(6))
                ax.set_xticklabels(CLASS_SHORT, rotation=30, ha="right", fontsize=7.5)
                ax.set_yticklabels(CLASS_SHORT, fontsize=7.5)
                ax.set_title(f"{MODEL_SHORT[key]} — {SPLIT_LABELS[split]}", fontsize=9.2, fontweight="bold")
                ax.set_xlabel("Dự đoán")
                if split == "test_neu_clean":
                    ax.set_ylabel("Nhãn thật")
            fig.tight_layout()
            fig.savefig(fig_dir / f"fig_cm_{SHORT_FILE[key]}.png", dpi=600, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    # 2. ROC & PR 6-class on Test_Blur (pooled 3 seeds for smooth stable curves)
    for key in OFFICIAL_KEYS:
        probs = roc_data[key]["probs"]
        labels = roc_data[key]["labels"]
        y_bin = label_binarize(labels, classes=list(range(6)))
        with ieee_style_context():
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), dpi=600)
            for c_idx in range(6):
                fpr, tpr, _ = roc_curve(y_bin[:, c_idx], probs[:, c_idx])
                ra = auc(fpr, tpr)
                prec, rec, _ = precision_recall_curve(y_bin[:, c_idx], probs[:, c_idx])
                ap = average_precision_score(y_bin[:, c_idx], probs[:, c_idx])
                ax1.plot(fpr, tpr, color=CLASS_COLORS[c_idx], lw=1.6, label=f"{CLASS_NAMES[c_idx]} (AUC={ra:.3f})")
                ax2.plot(rec, prec, color=CLASS_COLORS[c_idx], lw=1.6, label=f"{CLASS_NAMES[c_idx]} (AP={ap:.3f})")
            ax1.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.6)
            ax1.set_title(f"{MODEL_SHORT[key]}: Đường cong ROC 6 lớp (Test_Blur)", fontsize=9.8, fontweight="bold")
            ax1.set_xlabel("False Positive Rate")
            ax1.set_ylabel("True Positive Rate")
            ax1.grid(True, linestyle=":", alpha=0.5)
            ax1.legend(loc="lower right", fontsize=7.2)

            ax2.set_title(f"{MODEL_SHORT[key]}: Đường cong Precision-Recall (Test_Blur)", fontsize=9.8, fontweight="bold")
            ax2.set_xlabel("Recall")
            ax2.set_ylabel("Precision")
            ax2.grid(True, linestyle=":", alpha=0.5)
            ax2.legend(loc="lower left", fontsize=7.2)
            fig.tight_layout()
            fig.savefig(fig_dir / f"fig_rocpr_{SHORT_FILE[key]}.png", dpi=600, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    # 3. t-SNE 2x2 grids (Test_Enriched & Test_Blur)
    for split_key, out_name in [("test_enriched", "fig_tsne_4models_grid.png"), ("test_blur", "fig_tsne_4models_blur.png")]:
        with ieee_style_context():
            fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.2), dpi=600)
            for ax, key in zip(axes.flat, OFFICIAL_KEYS):
                entry = manifold_data[split_key][key]
                coords = np.asarray(entry["tsne"])
                lbls = np.asarray(entry["labels"])
                for c_idx in range(6):
                    mask = lbls == c_idx
                    ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.82, color=CLASS_COLORS[c_idx], label=CLASS_SHORT[c_idx])
                ax.set_title(
                    f"{MODEL_SHORT[key]} (Sil={entry['silhouette']:.3f}, DBI={entry['dbi']:.3f})",
                    fontsize=9.5,
                    fontweight="bold",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(True, linestyle=":", alpha=0.35)
            handles, lbl_txt = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, lbl_txt, loc="lower center", ncol=6, fontsize=8.2, frameon=True, bbox_to_anchor=(0.5, 0.01))
            fig.suptitle(f"Phân bố Đặc trưng 1280-D / Penultimate qua t-SNE ({SPLIT_LABELS[split_key]}, Seed 42)", fontsize=11, fontweight="bold", y=0.98)
            fig.tight_layout(rect=[0, 0.05, 1, 0.95])
            fig.savefig(fig_dir / out_name, dpi=600, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    # 4. Bootstrap 95% CI Forest Plot
    with ieee_style_context():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=600)
        for ax, sp in [(ax1, "test_enriched"), (ax2, "test_blur")]:
            sub = [r for r in stats_rows if r["split"] == sp]
            y_pos = np.arange(len(sub))
            diffs = [r["delta_f1_pp"] for r in sub]
            lows = [r["delta_f1_pp"] - r["ci_low_pp"] for r in sub]
            highs = [r["ci_high_pp"] - r["delta_f1_pp"] for r in sub]
            labels = [f"{r['model_a_short']} - {r['model_b_short']}\n(p={r['mcnemar_p']:.3g})" for r in sub]
            ax.axvline(0.0, color="#64748B", linestyle="--", lw=1.1)
            ax.errorbar(diffs, y_pos, xerr=[lows, highs], fmt="o", color="#1F4E79", ecolor="#1F4E79", elinewidth=1.8, capsize=4, markersize=5.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=7.8)
            ax.invert_yaxis()
            ax.set_xlabel("Chênh lệch Macro-F1 (điểm %, 95% Bootstrap CI)")
            ax.set_title(f"Kiểm định Cặp trên {SPLIT_LABELS[sp]}", fontsize=9.8, fontweight="bold")
            ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_stats_bootstrap_ci.png", dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # 5. Individual 6-class Grad-CAM strips (Clean vs Blur 7px)
    for key in OFFICIAL_KEYS:
        items = gcam_samples[key]
        fig, axes = plt.subplots(2, 6, figsize=(12.2, 5.0), dpi=600)
        for col_idx in range(6):
            for row_idx, cond in enumerate(("clean", "blur7")):
                rec = items[col_idx * 2 + row_idx]
                ax = axes[row_idx, col_idx]
                ax.imshow(rec["overlay"])
                ok = rec["pred"] == rec["true"]
                tcol = "#15803D" if ok else "#B91C1C"
                prefix = "Clean" if cond == "clean" else "Blur 7px"
                ax.set_title(f"{prefix}: {CLASS_SHORT[rec['true']]}\nP: {CLASS_SHORT[rec['pred']]} ({rec['conf']:.0f}%)", fontsize=7.2, color=tcol, fontweight="bold", pad=4)
                ax.axis("off")
        fig.suptitle(f"Bản đồ Giải thích Grad-CAM 6 Lớp Khuyết tật — {MODEL_DISPLAY[key]} (Seed 42)", fontsize=10.5, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.03, wspace=0.10, hspace=0.38)
        fig.savefig(fig_dir / f"fig_gcam_{SHORT_FILE[key]}.png", dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate deep 4-model quantitative artifacts.")
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Recompute statistical_tests.{json,csv} only without overwriting figures_v3 plots.",
    )
    parser.add_argument(
        "--no-legacy-plots",
        action="store_true",
        help="Recompute all deep analysis JSON/CSV files without overwriting figures_v3 plots.",
    )
    args = parser.parse_args(argv)

    out_dir = PROJECT_ROOT / "reports/unified_4models/deep_analysis"
    fig_dir = PROJECT_ROOT / "reports/unified_4models/deep_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device("cuda")
    cfg = json.loads((PROJECT_ROOT / "reports/unified_4models/checkpoints_config.json").read_text(encoding="utf-8"))
    ref_ckpt = torch.load(PROJECT_ROOT / cfg["ca_ms_mobilenetv2_v2"][0]["path"], map_location="cpu", weights_only=False)
    mean = tuple(float(x) for x in ref_ckpt["norm_mean"])
    std = tuple(float(x) for x in ref_ckpt["norm_std"])

    # Load test loaders once
    loaders: dict[str, Any] = {}
    split_labels_ref: dict[str, np.ndarray] = {}
    for sk, mpath in SPLIT_MANIFESTS.items():
        ds = SteelDefectDataset(mpath, input_mode="fusion_3ch", norm_mean=mean, norm_std=std, root_dir=PROJECT_ROOT)
        loaders[sk] = _make_dataloader(ds, batch_size=32, shuffle=False, drop_last=False, num_workers=0, seed=42)
        split_labels_ref[sk] = np.asarray(ds.labels, dtype=np.int64)

    # 1. Model layer profiles
    if not args.stats_only:
        profiles = _inspect_model_profiles()
        (out_dir / "model_layer_profiles.json").write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Evaluate all 12 official checkpoints
    per_model_detail: dict[str, Any] = {}
    detailed_csv_rows: list[dict[str, Any]] = []
    cm_agg: dict[str, dict[str, np.ndarray]] = {k: {s: np.zeros((6, 6), dtype=np.int64) for s in SPLIT_MANIFESTS} for k in OFFICIAL_KEYS}
    roc_data: dict[str, dict[str, Any]] = {}
    seed_preds: dict[str, dict[str, list[np.ndarray]]] = {k: {s: [] for s in SPLIT_MANIFESTS} for k in OFFICIAL_KEYS}
    seed_probs: dict[str, dict[str, list[np.ndarray]]] = {k: {s: [] for s in SPLIT_MANIFESTS} for k in OFFICIAL_KEYS}
    seed42_preds: dict[str, dict[str, np.ndarray]] = {k: {} for k in OFFICIAL_KEYS}
    seed42_probs: dict[str, dict[str, np.ndarray]] = {k: {} for k in OFFICIAL_KEYS}
    manifold_data: dict[str, dict[str, Any]] = {s: {} for s in ("test_neu_clean", "test_enriched", "test_blur")}
    gcam_samples: dict[str, list[dict[str, Any]]] = {}

    # Prepare 6 clean + 6 blur7 representative samples for Grad-CAM
    clean_df = pd.read_csv(SPLIT_MANIFESTS["test_neu_clean"])
    blur7_df = pd.read_csv(PROJECT_ROOT / "data/stress_test/test_blur_7px.csv")
    rep_pairs: list[tuple[int, Path, Path]] = []
    for c_idx in range(6):
        c_row = clean_df[clean_df["label"] == c_idx].iloc[0]
        oid = str(c_row["origin_id"])
        b_sub = blur7_df[blur7_df["origin_id"].astype(str) == oid]
        b_row = b_sub.iloc[0] if len(b_sub) > 0 else blur7_df[blur7_df["label"] == c_idx].iloc[0]
        rep_pairs.append((c_idx, resolve_manifest_filepath(str(c_row["filepath"]), root_dir=PROJECT_ROOT), resolve_manifest_filepath(str(b_row["filepath"]), root_dir=PROJECT_ROOT)))

    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    for key in OFFICIAL_KEYS:
        print(f"[DEEP_EVAL] Running {key}...")
        entries = sorted(cfg[key], key=lambda e: int(e["seed"]))
        per_model_detail[key] = {"display_name": MODEL_DISPLAY[key], "splits": {}}
        blur_probs_all, blur_lbls_all = [], []
        split_seed_stats: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLIT_MANIFESTS}

        for entry in entries:
            seed = int(entry["seed"])
            model, _, deploy_diff = _load_external_checkpoint(key, PROJECT_ROOT / entry["path"], entry.get("model_kwargs", {}), device, arch_key=entry.get("arch_key"))
            for sk, loader in loaders.items():
                feats, logits, lbls = _extract_features_and_logits(model, loader, device)
                probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
                preds = logits.argmax(axis=1)
                acc = float((preds == lbls).mean() * 100.0)
                mf1 = float(f1_score(lbls, preds, average="macro") * 100.0)
                y_bin = label_binarize(lbls, classes=list(range(6)))
                roc_ovr = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
                pr_ovr = float(average_precision_score(y_bin, probs, average="macro"))
                p_cls, r_cls, f_cls, _ = precision_recall_fscore_support(lbls, preds, labels=list(range(6)), zero_division=0)
                cm = confusion_matrix(lbls, preds, labels=list(range(6)))
                cm_agg[key][sk] += cm
                seed_preds[key][sk].append(preds)
                seed_probs[key][sk].append(probs)
                split_seed_stats[sk].append({
                    "seed": seed,
                    "acc": acc,
                    "macro_f1": mf1,
                    "roc_auc": roc_ovr,
                    "pr_ap": pr_ovr,
                    "per_class_p": (p_cls * 100.0).tolist(),
                    "per_class_r": (r_cls * 100.0).tolist(),
                    "per_class_f1": (f_cls * 100.0).tolist(),
                    "deploy_diff": deploy_diff,
                })
                if sk == "test_blur":
                    blur_probs_all.append(probs)
                    blur_lbls_all.append(lbls)
                if (not args.stats_only) and seed == 42:
                    seed42_preds[key][sk] = preds
                    seed42_probs[key][sk] = probs
                    if sk in manifold_data:
                        sil = float(silhouette_score(feats, lbls, metric="euclidean"))
                        dbi = float(davies_bouldin_score(feats, lbls))
                        tsne_2d = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(feats)
                        manifold_data[sk][key] = {"silhouette": sil, "dbi": dbi, "tsne": tsne_2d.tolist(), "labels": lbls.tolist()}

            if (not args.stats_only) and seed == 42:
                g_list = []
                for c_idx, cp, bp in rep_pairs:
                    for cond, ipath in [("clean", cp), ("blur7", bp)]:
                        gray = load_grayscale_image(ipath)
                        rgb = apply_input_mode(gray, "fusion_3ch")
                        xt = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device) / 255.0
                        xt = (xt - mean_t) / std_t
                        with torch.no_grad():
                            pr_vec = torch.softmax(model(xt), dim=1)[0].cpu().numpy()
                        pred_c = int(pr_vec.argmax())
                        conf = float(pr_vec[pred_c] * 100.0)
                        cam = _compute_gradcam_map(model, xt, pred_c)
                        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
                        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
                        base_rgb = np.stack([gray, gray, gray], axis=-1)
                        overlay = np.uint8(np.clip(0.58 * base_rgb + 0.42 * heat, 0, 255))
                        g_list.append({"true": c_idx, "pred": pred_c, "conf": conf, "cond": cond, "overlay": overlay})
                gcam_samples[key] = g_list

        roc_data[key] = {"probs": np.concatenate(blur_probs_all, axis=0), "labels": np.concatenate(blur_lbls_all, axis=0)}

        # Aggregate split stats for this model
        for sk in SPLIT_MANIFESTS:
            runs = split_seed_stats[sk]
            p_arr = np.array([r["per_class_p"] for r in runs])
            r_arr = np.array([r["per_class_r"] for r in runs])
            f_arr = np.array([r["per_class_f1"] for r in runs])
            cm_total = cm_agg[key][sk]
            err_pairs = []
            for i in range(6):
                row_sum = max(1, int(cm_total[i].sum()))
                for j in range(6):
                    if i != j and cm_total[i, j] > 0:
                        err_pairs.append({"true": CLASS_NAMES[i], "pred": CLASS_NAMES[j], "count": int(cm_total[i, j]), "row_pct": round(100.0 * cm_total[i, j] / row_sum, 2)})
            err_pairs.sort(key=lambda x: x["count"], reverse=True)
            per_model_detail[key]["splits"][sk] = {
                "runs": runs,
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in runs])),
                "macro_f1_std": float(np.std([r["macro_f1"] for r in runs], ddof=1)),
                "acc_mean": float(np.mean([r["acc"] for r in runs])),
                "acc_std": float(np.std([r["acc"] for r in runs], ddof=1)),
                "roc_auc_mean": float(np.mean([r["roc_auc"] for r in runs])),
                "pr_ap_mean": float(np.mean([r["pr_ap"] for r in runs])),
                "confusion_matrix_3seeds": cm_total.tolist(),
                "top_confusions": err_pairs[:5],
                "per_class": {
                    CLASS_NAMES[c]: {
                        "precision_mean": float(p_arr[:, c].mean()),
                        "precision_std": float(p_arr[:, c].std(ddof=1)),
                        "recall_mean": float(r_arr[:, c].mean()),
                        "recall_std": float(r_arr[:, c].std(ddof=1)),
                        "f1_mean": float(f_arr[:, c].mean()),
                        "f1_std": float(f_arr[:, c].std(ddof=1)),
                    }
                    for c in range(6)
                },
            }
            for c in range(6):
                detailed_csv_rows.append({
                    "model": key,
                    "split": sk,
                    "class": CLASS_NAMES[c],
                    "precision_mean": round(float(p_arr[:, c].mean()), 2),
                    "precision_std": round(float(p_arr[:, c].std(ddof=1)), 2),
                    "recall_mean": round(float(r_arr[:, c].mean()), 2),
                    "recall_std": round(float(r_arr[:, c].std(ddof=1)), 2),
                    "f1_mean": round(float(f_arr[:, c].mean()), 2),
                    "f1_std": round(float(f_arr[:, c].std(ddof=1)), 2),
                })

    if not args.stats_only:
        (out_dir / "per_model_detailed_metrics.json").write_text(json.dumps(per_model_detail, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(detailed_csv_rows).to_csv(out_dir / "per_model_detailed_metrics.csv", index=False)

        # Save manifold metrics (without bulky coords in summary, keep coords in separate json)
        manifold_summary = {
            sk: {mk: {"silhouette": v["silhouette"], "dbi": v["dbi"]} for mk, v in mv.items()}
            for sk, mv in manifold_data.items()
        }
        (out_dir / "feature_manifold_4models.json").write_text(json.dumps(manifold_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Statistical tests (6 pairs x 4 splits) — ZERO pseudoreplication over N unique images
    def _fast_macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
        cm = np.bincount(yt * 6 + yp, minlength=36).reshape(6, 6)
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        denom = 2.0 * tp + fp + fn
        f1s = np.where(denom > 0, (2.0 * tp) / np.maximum(1.0, denom), 0.0)
        return float(f1s.mean() * 100.0)

    rng = np.random.default_rng(42)
    stats_rows: list[dict[str, Any]] = []
    for sk in SPLIT_MANIFESTS:
        y_true = split_labels_ref[sk]
        n_unique = len(y_true)
        boot_idx = rng.integers(0, n_unique, size=(2000, n_unique))
        for ma, mb in combinations(("ca_ms_mobilenetv2_v2", "resnet18", "efficientnet_b0", "mobilevit_s"), 2):
            preds_a_list = seed_preds[ma][sk]
            preds_b_list = seed_preds[mb][sk]
            ens_pa = np.mean(seed_probs[ma][sk], axis=0).argmax(axis=1)
            ens_pb = np.mean(seed_probs[mb][sk], axis=0).argmax(axis=1)

            ca = ens_pa == y_true
            cb = ens_pb == y_true
            b_cnt = int(np.sum(ca & (~cb)))
            c_cnt = int(np.sum((~ca) & cb))
            mcn_p = float(binomtest(min(b_cnt, c_cnt), b_cnt + c_cnt, p=0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0

            per_seed_p: list[float] = []
            for s_idx in range(len(preds_a_list)):
                ca_s = preds_a_list[s_idx] == y_true
                cb_s = preds_b_list[s_idx] == y_true
                bs = int(np.sum(ca_s & (~cb_s)))
                cs = int(np.sum((~ca_s) & cb_s))
                ps = float(binomtest(min(bs, cs), bs + cs, p=0.5).pvalue) if (bs + cs) > 0 else 1.0
                per_seed_p.append(round(ps, 6))

            delta = float(np.mean([
                _fast_macro_f1(y_true, pa_s) - _fast_macro_f1(y_true, pb_s)
                for pa_s, pb_s in zip(preds_a_list, preds_b_list)
            ]))
            deltas = [
                float(np.mean([
                    _fast_macro_f1(y_true[idx], pa_s[idx]) - _fast_macro_f1(y_true[idx], pb_s[idx])
                    for pa_s, pb_s in zip(preds_a_list, preds_b_list)
                ]))
                for idx in boot_idx
            ]
            ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
            stats_rows.append({
                "split": sk,
                "split_label": SPLIT_LABELS[sk],
                "model_a": ma,
                "model_b": mb,
                "model_a_short": MODEL_SHORT[ma],
                "model_b_short": MODEL_SHORT[mb],
                "n_samples": n_unique,
                "delta_f1_pp": round(delta, 2),
                "ci_low_pp": round(float(ci_lo), 2),
                "ci_high_pp": round(float(ci_hi), 2),
                "mcnemar_a_only": b_cnt,
                "mcnemar_b_only": c_cnt,
                "mcnemar_p": mcn_p,
                "significant_05": bool(mcn_p < 0.05),
                "mcnemar_per_seed_p": per_seed_p,
                "mcnemar_seeds_sig": int(sum(p < 0.05 for p in per_seed_p)),
                "method": "ensemble_mcnemar_plus_image_cluster_bootstrap",
            })

    (out_dir / "statistical_tests.json").write_text(json.dumps(stats_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(stats_rows).to_csv(out_dir / "statistical_tests.csv", index=False)

    if args.stats_only or args.no_legacy_plots:
        print(f"[DEEP_EVAL] --stats-only/--no-legacy-plots complete: wrote {len(stats_rows)} rows to {out_dir / 'statistical_tests.json'}")
        return

    # 4. Generate all 24 600-DPI figures
    print("[DEEP_EVAL] Rendering 24 600-DPI figures...")
    _draw_arch_diagrams(fig_dir)
    _plot_training_curves(fig_dir)
    _plot_cm_roc_tsne_stats_gcam(fig_dir, cm_agg, roc_data, manifold_data, stats_rows, gcam_samples)
    pngs = sorted(fig_dir.glob("*.png"))
    print(f"[DEEP_EVAL] Complete: {len(pngs)} figures in {fig_dir}")


if __name__ == "__main__":
    main()
