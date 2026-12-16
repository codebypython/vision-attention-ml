"""Unified 600-DPI publication-grade data, training, stress, manifold & XAI charts (v3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    silhouette_score,
    davies_bouldin_score,
)
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_unified_4model_benchmark import MODEL_SHORT, _load_external_checkpoint
from src.datasets.steel_dataset import SteelDefectDataset, _make_dataloader
from src.datasets.transforms import (
    CLASS_NAMES,
    apply_input_mode,
    load_grayscale_image,
    resolve_manifest_filepath,
    rotate_and_flip_reflect,
)
from src.evaluation.metrics import resolve_device

from .style import (
    CLASS_COLORS_V3,
    CLASS_SHORT_LABELS,
    CLASS_VI_LABELS,
    MODEL_COLORS_V3,
    MODEL_LABELS_V3,
    PALETTE,
    apply_v3_style,
    save_v3_figure,
)

OFFICIAL_KEYS: tuple[str, ...] = ("resnet18", "efficientnet_b0", "mobilevit_s", "ca_ms_mobilenetv2_v2")
BENCHMARK_5_KEYS: tuple[str, ...] = ("mobilenetv2", "resnet18", "efficientnet_b0", "mobilevit_s", "ca_ms_mobilenetv2_v2")
SHORT_FILE: dict[str, str] = {
    "resnet18": "01_resnet18",
    "efficientnet_b0": "02_efficientnet_b0",
    "mobilevit_s": "03_mobilevit_s",
    "ca_ms_mobilenetv2_v2": "04_cams_v2",
}
PLOT_CACHE_PATH = PROJECT_ROOT / "reports/assets/_plot_cache.npz"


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


def _extract_stage5_fastca_profiles(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Stage-5 FastCA directional profiles (a_w, a_h) for CA-MS v2."""
    ca = model.stages[4][-1].ca
    buf: dict[str, np.ndarray] = {}

    def hook_h(_m: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        buf["a_h"] = ca.gate(out).detach().mean(dim=(0, 1)).squeeze().cpu().numpy()

    def hook_w(_m: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        buf["a_w"] = ca.gate(out).detach().mean(dim=(0, 1)).squeeze().cpu().numpy()

    hh = ca.conv_h.register_forward_hook(hook_h)
    hw = ca.conv_w.register_forward_hook(hook_w)
    try:
        with torch.no_grad():
            _ = model(x_tensor)
    finally:
        hh.remove()
        hw.remove()
    return np.asarray(buf["a_w"], dtype=np.float32), np.asarray(buf["a_h"], dtype=np.float32)


def build_or_load_plot_cache(recompute: bool = False) -> dict[str, Any]:
    """Build or load cached GPU probabilities, t-SNE coords, Grad-CAMs, and FastCA profiles."""
    if PLOT_CACHE_PATH.is_file() and not recompute:
        raw = np.load(PLOT_CACHE_PATH, allow_pickle=True)
        return {k: raw[k].item() if raw[k].dtype == object and raw[k].ndim == 0 else raw[k] for k in raw.files}

    print("[V3_CACHE] Running GPU extraction for ROC/PR, t-SNE, Grad-CAM, and FastCA profiles...")
    device = resolve_device("cuda")
    cfg = json.loads((PROJECT_ROOT / "reports/unified_4models/checkpoints_config.json").read_text(encoding="utf-8"))
    ref_ckpt = torch.load(PROJECT_ROOT / cfg["ca_ms_mobilenetv2_v2"][0]["path"], map_location="cpu", weights_only=False)
    mean = tuple(float(x) for x in ref_ckpt["norm_mean"])
    std = tuple(float(x) for x in ref_ckpt["norm_std"])
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    split_manifests = {
        "test_enriched": PROJECT_ROOT / "data/processed/manifests/test_enriched.csv",
        "test_blur": PROJECT_ROOT / "data/stress_test/test_blur.csv",
    }
    loaders: dict[str, Any] = {}
    for sk, mp in split_manifests.items():
        ds = SteelDefectDataset(mp, input_mode="fusion_3ch", norm_mean=mean, norm_std=std, root_dir=PROJECT_ROOT)
        loaders[sk] = _make_dataloader(ds, batch_size=32, shuffle=False, drop_last=False, num_workers=0, seed=42)

    clean_df = pd.read_csv(PROJECT_ROOT / "data/processed/manifests/test_neu_clean.csv")
    blur7_df = pd.read_csv(PROJECT_ROOT / "data/stress_test/test_blur_7px.csv")
    rep_pairs: list[tuple[int, Path, Path]] = []
    for c_idx in range(6):
        c_row = clean_df[clean_df["label"] == c_idx].iloc[0]
        oid = str(c_row["origin_id"])
        b_sub = blur7_df[blur7_df["origin_id"].astype(str) == oid]
        b_row = b_sub.iloc[0] if len(b_sub) > 0 else blur7_df[blur7_df["label"] == c_idx].iloc[0]
        rep_pairs.append(
            (
                c_idx,
                resolve_manifest_filepath(str(c_row["filepath"]), root_dir=PROJECT_ROOT),
                resolve_manifest_filepath(str(b_row["filepath"]), root_dir=PROJECT_ROOT),
            )
        )

    roc_data: dict[str, Any] = {}
    manifold_data: dict[str, Any] = {"test_enriched": {}, "test_blur": {}}
    gcam_samples: dict[str, list[dict[str, Any]]] = {}
    u05_samples: dict[str, Any] = {"grays": [], "labels": [], "models": {}}
    ca_profiles: list[dict[str, Any]] = []

    u05_indices = [0, 5, 3, 2]  # crazing, scratches, pitted_surface, patches

    for key in OFFICIAL_KEYS:
        entries = sorted(cfg[key], key=lambda e: int(e["seed"]))
        blur_probs_all, blur_lbls_all = [], []
        for entry in entries:
            seed = int(entry["seed"])
            model, _, _ = _load_external_checkpoint(key, PROJECT_ROOT / entry["path"], entry.get("model_kwargs", {}), device)
            model.eval()
            for sk, loader in loaders.items():
                feats_l, logits_l, lbls_l = [], [], []
                with torch.no_grad():
                    for x, y in loader:
                        x = x.to(device, non_blocking=True)
                        feats_l.append(model.extract_features(x).cpu().numpy())
                        logits_l.append(model(x).cpu().numpy())
                        lbls_l.append(y.numpy())
                feats = np.concatenate(feats_l, axis=0)
                logits = np.concatenate(logits_l, axis=0)
                lbls = np.concatenate(lbls_l, axis=0)
                probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
                if sk == "test_blur":
                    blur_probs_all.append(probs)
                    blur_lbls_all.append(lbls)
                if seed == 42:
                    sil = float(silhouette_score(feats, lbls, metric="euclidean"))
                    dbi = float(davies_bouldin_score(feats, lbls))
                    tsne_2d = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(feats)
                    manifold_data[sk][key] = {"silhouette": sil, "dbi": dbi, "tsne": tsne_2d, "labels": lbls}

            if seed == 42:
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
                        g_list.append({"true": c_idx, "pred": pred_c, "conf": conf, "cond": cond, "overlay": overlay, "gray": gray})
                gcam_samples[key] = g_list

                u05_list = []
                for ci in u05_indices:
                    rec = g_list[ci * 2]  # clean sample
                    u05_list.append({"overlay": rec["overlay"], "conf": rec["conf"], "pred": rec["pred"]})
                    if len(u05_samples["grays"]) < len(u05_indices):
                        u05_samples["grays"].append(rec["gray"])
                        u05_samples["labels"].append(CLASS_VI_LABELS[ci])
                u05_samples["models"][key] = u05_list

                if key == "ca_ms_mobilenetv2_v2":
                    # 4 representative samples for FastCA directional profiles
                    ca_targets = [
                        (5, "blur7", "Scratches (Nhòe 7px)"),
                        (0, "clean", "Crazing (Sạch)"),
                        (3, "clean", "Pitted Surface (Sạch)"),
                        (2, "blur7", "Patches (Nhòe 7px)"),
                    ]
                    for ci, cond, lbl_txt in ca_targets:
                        rec_idx = ci * 2 + (0 if cond == "clean" else 1)
                        rec = g_list[rec_idx]
                        ipath = rep_pairs[ci][1] if cond == "clean" else rep_pairs[ci][2]
                        gray = load_grayscale_image(ipath)
                        rgb = apply_input_mode(gray, "fusion_3ch")
                        xt = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device) / 255.0
                        xt = (xt - mean_t) / std_t
                        a_w, a_h = _extract_stage5_fastca_profiles(model, xt)
                        ca_profiles.append(
                            {
                                "label": lbl_txt,
                                "gray": gray,
                                "overlay": rec["overlay"],
                                "pred": CLASS_SHORT_LABELS[rec["pred"]],
                                "true": CLASS_SHORT_LABELS[rec["true"]],
                                "conf": rec["conf"],
                                "a_w": a_w,
                                "a_h": a_h,
                            }
                        )

        roc_data[key] = {
            "probs": np.concatenate(blur_probs_all, axis=0),
            "labels": np.concatenate(blur_lbls_all, axis=0),
        }

    PLOT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PLOT_CACHE_PATH,
        roc_data=np.array(roc_data, dtype=object),
        manifold_data=np.array(manifold_data, dtype=object),
        gcam_samples=np.array(gcam_samples, dtype=object),
        u05_samples=np.array(u05_samples, dtype=object),
        ca_profiles=np.array(ca_profiles, dtype=object),
    )
    return {
        "roc_data": roc_data,
        "manifold_data": manifold_data,
        "gcam_samples": gcam_samples,
        "u05_samples": u05_samples,
        "ca_profiles": ca_profiles,
    }


def _load_normalized_history(model_key: str, seed: int) -> dict[str, np.ndarray]:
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
    else:
        tl = np.array(raw["train_loss"], dtype=np.float64)
        vl = np.array(raw["val_loss"], dtype=np.float64)
        vf = np.array(raw.get("val_f1", raw.get("val_macro_f1")), dtype=np.float64)
    if vf.max() <= 1.05:
        vf = vf * 100.0
    return {"train_loss": tl, "val_loss": vl, "val_f1": vf}


def plot_data_eda_and_fusion(deep_fig_dir: Path) -> None:
    """Plot fig_data_01_eda_splits.png and fig_data_02_fusion_reflect.png."""
    # 1. fig_data_01_eda_splits.png
    with apply_v3_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.18, 1.0]})
        x = np.arange(6)
        bw = 0.25
        neu_cls = [300] * 6
        sev_cls = [175, 0, 175, 175, 0, 175]
        xsdd_cls = [0, 175, 0, 0, 175, 0]
        aug_cls = [1100] * 6

        ax1.bar(x - bw, neu_cls, width=bw, color=PALETTE["navy"], label="NEU-DET Gốc (300/lớp)")
        ax1.bar(x, sev_cls, width=bw, color=PALETTE["teal"], label="Severstal Làm giàu (+175)")
        ax1.bar(x, xsdd_cls, width=bw, bottom=sev_cls, color=PALETTE["ochre"], label="X-SDD Làm giàu (+175)")
        ax1.bar(x + bw, aug_cls, width=bw, color=PALETTE["rose"], label="Train Aug Reflect-101 (1,100/lớp)")

        halo = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.90)
        for i in range(6):
            ax1.text(x[i] - bw, 322, "300", ha="center", va="bottom", fontsize=7.0, color=PALETTE["navy"], fontweight="bold", bbox=halo)
            ax1.text(x[i], 192, "175", ha="center", va="bottom", fontsize=7.0, color=PALETTE["slate_dark"], fontweight="bold", bbox=halo)
            ax1.text(x[i] + bw, 1122, "1,100", ha="center", va="bottom", fontsize=7.0, color=PALETTE["rose"], fontweight="bold", bbox=halo)

        ax1.set_xticks(x)
        ax1.set_xticklabels(CLASS_VI_LABELS, rotation=16, ha="right", fontsize=8.8)
        ax1.set_ylabel("Số lượng ảnh mỗi lớp")
        ax1.set_ylim(0, 1480)
        ax1.set_title("(a) Làm giàu Đa nguồn & Tăng cường theo Lớp")
        ax1.legend(loc="upper left", ncol=2, fontsize=7.8)

        splits = [
            ("Train Aug (Reflect-101)", 4200, 1600, 800),
            ("Train Raw (Chống rò rỉ)", 1236, 468, 234),
            ("Test_Blur (7px + 11px)", 720, 0, 0),
            ("Test_Glare (Amp 0.35)", 360, 0, 0),
            ("Test_NEU_Clean", 360, 0, 0),
            ("Validation", 222, 80, 40),
            ("Test_Enriched", 0, 140, 70),
        ]
        y_pos = np.arange(len(splits))
        s_neu = np.array([r[1] for r in splits])
        s_sev = np.array([r[2] for r in splits])
        s_xsdd = np.array([r[3] for r in splits])
        tots = s_neu + s_sev + s_xsdd

        ax2.barh(y_pos, s_neu, height=0.58, color=PALETTE["navy"], label="NEU-DET")
        ax2.barh(y_pos, s_sev, left=s_neu, height=0.58, color=PALETTE["teal"], label="Severstal")
        ax2.barh(y_pos, s_xsdd, left=s_neu + s_sev, height=0.58, color=PALETTE["ochre"], label="X-SDD")
        for i, tot in enumerate(tots):
            ax2.text(tot + 95, y_pos[i], f"{tot:,}", va="center", ha="left", fontsize=8.8, fontweight="bold", color=PALETTE["ink"])

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([r[0] for r in splits], fontsize=8.8)
        ax2.invert_yaxis()
        ax2.set_xlim(0, 7700)
        ax2.set_xlabel("Tổng số ảnh (Khóa SHA256, 0 rò rỉ)")
        ax2.set_title("(b) Quy mô 7 Tập dữ liệu Chuẩn hóa")
        ax2.legend(loc="lower right", fontsize=8.2)

        fig.suptitle("Phân bố Dữ liệu Đa nguồn (NEU-DET, Severstal, X-SDD) và Giao thức Tách Nguồn", fontsize=12.0, fontweight="bold", y=1.01)
        fig.tight_layout()
        save_v3_figure(fig, deep_fig_dir / "fig_data_01_eda_splits.png")

    # 2. fig_data_02_fusion_reflect.png
    clean_df = pd.read_csv(PROJECT_ROOT / "data/processed/manifests/test_neu_clean.csv")
    targets = [(5, "Scratches (Vết xước)"), (0, "Crazing (Rạn nứt)"), (3, "Pitted Surface (Rỗ bề mặt)")]
    col_titles = [
        "Ảnh gốc (ROI 224x224)",
        "Kênh 0: Grayscale",
        "Kênh 1: CLAHE (2.0, 8x8)",
        "Kênh 2: Bilateral + Sobel",
        "Xoay +30° (Reflect-101)",
        "Xoay +30° (Zero-Pad Lỗi)",
    ]
    with apply_v3_style():
        fig, axes = plt.subplots(3, 6, figsize=(13.2, 6.8))
        for r_idx, (c_idx, r_title) in enumerate(targets):
            row = clean_df[clean_df["label"] == c_idx].iloc[0]
            ipath = resolve_manifest_filepath(str(row["filepath"]), root_dir=PROJECT_ROOT)
            gray = load_grayscale_image(ipath)
            fus = apply_input_mode(gray, "fusion_3ch")
            refl = rotate_and_flip_reflect(gray, angle=30.0, flip_h=False, flip_v=False)
            h, w = gray.shape[:2]
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 30.0, 1.0)
            zpad = cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            panels = [gray, fus[:, :, 0], fus[:, :, 1], fus[:, :, 2], refl, zpad]
            for c_col, img in enumerate(panels):
                ax = axes[r_idx, c_col]
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    if c_col == 5:
                        sp.set_edgecolor(PALETTE["rose"])
                        sp.set_linewidth(2.0)
                    else:
                        sp.set_edgecolor("#CBD5E1")
                        sp.set_linewidth(0.8)
                if r_idx == 0:
                    ax.set_title(col_titles[c_col], fontsize=9.0, fontweight="bold", color=PALETTE["rose"] if c_col == 5 else PALETTE["ink"], pad=7)
                if c_col == 0:
                    ax.set_ylabel(r_title, fontsize=9.0, fontweight="bold", labelpad=8)
        fig.suptitle("Biểu diễn 3 Kênh Vật lý fusion_3ch và Đối chiếu Phép xoay Reflect-101 với Zero-Padding", fontsize=12.0, fontweight="bold", y=0.99)
        fig.subplots_adjust(left=0.04, right=0.99, top=0.90, bottom=0.02, wspace=0.08, hspace=0.10)
        save_v3_figure(fig, deep_fig_dir / "fig_data_02_fusion_reflect.png")


def plot_ca_directional_profiles(deep_fig_dir: Path, ca_profiles: list[dict[str, Any]]) -> None:
    """Plot fig_ca_directional_profiles.png with clean non-overlapping GridSpec."""
    with apply_v3_style():
        fig = plt.figure(figsize=(11.6, 10.6))
        outer = gridspec.GridSpec(4, 3, width_ratios=[1.0, 1.0, 1.45], wspace=0.22, hspace=0.34)
        for r_idx, item in enumerate(ca_profiles):
            ax_img = fig.add_subplot(outer[r_idx, 0])
            ax_img.imshow(item["gray"], cmap="gray")
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            ax_img.set_ylabel(item["label"], fontsize=9.2, fontweight="bold", labelpad=8)
            if r_idx == 0:
                ax_img.set_title("Ảnh đầu vào", fontsize=10.0, fontweight="bold", pad=8)

            ax_cam = fig.add_subplot(outer[r_idx, 1])
            ax_cam.imshow(item["overlay"])
            ax_cam.set_xticks([])
            ax_cam.set_yticks([])
            ok = item["pred"] == item["true"]
            pcol = PALETTE["teal"] if ok else PALETTE["rose"]
            ax_cam.text(
                0.04,
                0.95,
                f"Dự đoán: {item['pred']} ({item['conf']:.1f}%)",
                transform=ax_cam.transAxes,
                va="top",
                ha="left",
                fontsize=7.8,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=pcol, edgecolor="none", alpha=0.88),
            )
            if r_idx == 0:
                ax_cam.set_title("Grad-CAM CA-MS v2 (V2-D)", fontsize=10.0, fontweight="bold", pad=8)

            # Nested 2-row mini subplot for a_w (horizontal) and a_h (vertical)
            sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[r_idx, 2], hspace=0.45)
            ax_w = fig.add_subplot(sub_gs[0])
            ax_h = fig.add_subplot(sub_gs[1])
            aw = item["a_w"]
            ah = item["a_h"]
            xw = np.arange(len(aw))
            xh = np.arange(len(ah))

            ax_w.plot(xw, aw, color=PALETTE["navy"], lw=1.7, marker="o", markersize=2.6)
            ax_w.fill_between(xw, aw.min(), aw, color=PALETTE["navy"], alpha=0.14)
            ax_w.set_ylabel("a_w", fontsize=8.2, fontweight="bold", color=PALETTE["navy"])
            ax_w.set_xlim(0, max(1, len(aw) - 1))
            ax_w.tick_params(labelsize=7.5)
            if r_idx == 0:
                ax_w.set_title("Hồ sơ Chú ý Định hướng FastCA (Stage 5)", fontsize=10.0, fontweight="bold", pad=8)

            ax_h.plot(xh, ah, color=PALETTE["rose"], lw=1.7, marker="s", markersize=2.6)
            ax_h.fill_between(xh, ah.min(), ah, color=PALETTE["rose"], alpha=0.14)
            ax_h.set_ylabel("a_h", fontsize=8.2, fontweight="bold", color=PALETTE["rose"])
            ax_h.set_xlim(0, max(1, len(ah) - 1))
            ax_h.tick_params(labelsize=7.5)
            if r_idx == 3:
                ax_h.set_xlabel("Chỉ số vị trí không gian (0..13)", fontsize=8.4)

        fig.suptitle("Giải thích Đa chiều: Grad-CAM & Hồ sơ Chú ý Định hướng FastCA tại Stage 5 (Seed 42)", fontsize=12.0, fontweight="bold", y=0.985)
        fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.05)
        save_v3_figure(fig, deep_fig_dir / "fig_ca_directional_profiles.png")


def plot_unified_comparison_charts(uni_fig_dir: Path) -> None:
    """Redesign fig_u01, fig_u02, fig_u03 in clean v3 Vietnamese style."""
    main_list = json.loads((PROJECT_ROOT / "reports/unified_4models/unified_main_comparison.json").read_text(encoding="utf-8"))
    by_key = {r["model_key"]: r for r in main_list}

    # 1. fig_u01_pareto_blur_latency_macs.png (5 models, hardware-agnostic MACs X-axis + Kaggle Tesla T4 latencies)
    t4_ms = {
        "resnet18": "T4: 3.36 ms",
        "efficientnet_b0": "T4: 8.30 ms",
        "ca_ms_mobilenetv2_v2": "T4: 10.04 ms",
    }
    with apply_v3_style():
        fig, ax = plt.subplots(figsize=(10.4, 5.6))
        ax.axvspan(0.12, 0.55, color=PALETTE["teal_fill"], alpha=0.45, zorder=0)
        ax.text(0.15, 78.2, "Ngân sách siêu nhẹ (<= 0.55G MACs)", ha="left", va="top", fontsize=8.4, color=PALETTE["teal"], style="italic")

        px = [by_key["ca_ms_mobilenetv2_v2"]["macs_g"], by_key["resnet18"]["macs_g"]]
        py = [by_key["ca_ms_mobilenetv2_v2"]["blur_f1_mean"], by_key["resnet18"]["blur_f1_mean"]]
        ax.plot(px, py, linestyle="--", color=PALETTE["navy"], lw=1.4, alpha=0.75, zorder=2)

        offsets = {
            "mobilenetv2": (18, 10, "left"),
            "efficientnet_b0": (20, -2, "left"),
            "ca_ms_mobilenetv2_v2": (0, 28, "center"),
            "mobilevit_s": (0, 28, "center"),
            "resnet18": (-20, -28, "right"),
        }

        for mk in BENCHMARK_5_KEYS:
            r = by_key[mk]
            is_off = mk in OFFICIAL_KEYS
            col = MODEL_COLORS_V3[mk]
            sz = 120.0 + float(r["params_m"]) * 55.0
            ax.scatter(
                r["macs_g"],
                r["blur_f1_mean"],
                s=sz,
                color=col,
                alpha=0.92 if is_off else 0.72,
                edgecolors=PALETTE["ink"] if is_off else PALETTE["slate_dark"],
                linewidths=1.5 if is_off else 1.1,
                zorder=5 if is_off else 3,
            )
            dx, dy, ha_val = offsets[mk]
            t4_str = f" | {t4_ms[mk]}" if mk in t4_ms else ""
            lbl = f"{MODEL_LABELS_V3[mk]}\n{r['params_m']:.2f}M | {r['macs_g']:.2f}G{t4_str}"
            ax.annotate(
                lbl,
                xy=(r["macs_g"], r["blur_f1_mean"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.3 if is_off else 7.9,
                fontweight="bold" if is_off else "normal",
                color=col if is_off else PALETTE["slate_dark"],
                ha=ha_val,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8, shrinkA=2, shrinkB=6),
                zorder=6,
            )

        legend_handles = [
            Line2D([0], [0], marker="o", color="w", label="4 mô hình chính thức (Kích thước theo Params M)", markerfacecolor=PALETTE["rose"], markeredgecolor=PALETTE["ink"], markersize=8.5),
            Line2D([0], [0], marker="o", color="w", label="Baseline đối chứng (MobileNetV2)", markerfacecolor=MODEL_COLORS_V3["mobilenetv2"], markeredgecolor=PALETTE["slate_dark"], markersize=7.8),
            Line2D([0], [0], color=PALETTE["navy"], linestyle="--", lw=1.4, label="Biên Pareto"),
        ]
        ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, fontsize=8.0)

        ax.set_xlim(0.12, 2.08)
        ax.set_ylim(51.0, 79.0)
        ax.set_xlabel("Chi phí tính toán MACs (G) — Bất biến theo phần cứng")
        ax.set_ylabel("Macro-F1 trên Test_Blur (%)")
        ax.set_title("Đánh đổi Pareto: Độ bền Motion Blur, MACs và Số tham số (5 Mô hình, kèm Độ trễ Tesla T4)", pad=28)
        fig.tight_layout()
        save_v3_figure(fig, uni_fig_dir / "fig_u01_pareto_blur_latency_macs.png")

    # 2. fig_u02_progressive_stress_4models.png (5 models)
    df_st = pd.read_csv(PROJECT_ROOT / "reports/unified_4models/unified_stress_progressive.csv")
    markers = {"resnet18": "o", "efficientnet_b0": "s", "mobilevit_s": "^", "ca_ms_mobilenetv2_v2": "D"}
    with apply_v3_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
        for ax, stype, xlabel, title_s in [
            (ax1, "blur", "Chiều dài nhân nhòe chuyển động ngang (px)", "(a) Suy giảm theo mức Nhòe chuyển động (Motion Blur)"),
            (ax2, "glare", "Biên độ lóa sáng phản quang (Specular Glare)", "(b) Suy giảm theo mức Lóa sáng (Specular Glare)"),
        ]:
            sub = df_st[df_st["stress_type"] == stype]
            mdf_base = sub[sub["model_key"] == "mobilenetv2"].sort_values("severity")
            ax.plot(
                mdf_base["severity"],
                mdf_base["f1_mean"],
                linestyle="--",
                lw=1.6,
                alpha=0.85,
                color=MODEL_COLORS_V3["mobilenetv2"],
                label=MODEL_LABELS_V3["mobilenetv2"],
                zorder=2,
            )
            for mk in OFFICIAL_KEYS:
                mdf = sub[sub["model_key"] == mk].sort_values("severity")
                xv = mdf["severity"].to_numpy()
                yv = mdf["f1_mean"].to_numpy()
                ys = mdf["f1_std"].to_numpy()
                col = MODEL_COLORS_V3[mk]
                ax.plot(xv, yv, marker=markers[mk], markersize=5.2, lw=2.2, color=col, label=MODEL_LABELS_V3[mk], zorder=4)
                ax.fill_between(xv, np.maximum(0, yv - ys), np.minimum(100.0, yv + ys), color=col, alpha=0.13, zorder=3)

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Macro-F1 (%)")
            ax.set_title(title_s)

        ax1.axvline(7.0, color=PALETTE["axis"], linestyle=":", lw=1.1)
        ax1.axvline(11.0, color=PALETTE["axis"], linestyle=":", lw=1.1)
        ax1.text(6.8, 22.0, "Mức 7px", ha="right", fontsize=7.8, color=PALETTE["slate"], bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))
        ax1.text(10.8, 22.0, "Mức 11px", ha="right", fontsize=7.8, color=PALETTE["slate"], bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))
        ax1.set_ylim(20, 104)

        ax2.axvline(0.35, color=PALETTE["axis"], linestyle=":", lw=1.1)
        ax2.text(0.34, 81.2, "Ngưỡng Test_Glare (0.35)", ha="right", fontsize=7.8, color=PALETTE["slate"], bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))
        ax2.set_ylim(80, 101.2)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.3, bbox_to_anchor=(0.5, 0.95))
        fig.suptitle("Đường cong Suy giảm Hiệu năng dưới Nhiễu Băng chuyền Tăng dần (5 Mô hình, Mean +/- Std)", fontsize=11.8, fontweight="bold", y=1.02)
        fig.tight_layout(rect=[0, 0, 1, 0.89])
        save_v3_figure(fig, uni_fig_dir / "fig_u02_progressive_stress_4models.png")

    # 3. fig_u03_per_class_blur_comparison.png (5 models, zero overlap)
    df_pc = pd.read_csv(PROJECT_ROOT / "reports/unified_4models/unified_per_class_metrics.csv")
    blur_pc = df_pc[df_pc["split"] == "test_blur"]
    with apply_v3_style():
        fig, ax = plt.subplots(figsize=(12.2, 5.0))
        x_idx = np.arange(len(CLASS_NAMES))
        w_bar = 0.16
        for idx, mk in enumerate(BENCHMARK_5_KEYS):
            mdf = blur_pc[blur_pc["model_key"] == mk].set_index("class_name")
            vals = [float(mdf.loc[c, "f1_mean"]) if c in mdf.index else 0.0 for c in CLASS_NAMES]
            offset = (idx - 2.0) * w_bar
            col = MODEL_COLORS_V3[mk]
            ax.bar(x_idx + offset, vals, width=w_bar, color=col, edgecolor="white", linewidth=0.6, label=MODEL_LABELS_V3[mk], zorder=3)
            for b_i, v in enumerate(vals):
                bx = x_idx[b_i] + offset
                if v < 0.5:
                    ax.text(bx, 2.2, "0.0%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["rose"], rotation=90)
                else:
                    ax.text(
                        bx,
                        v + 1.8,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.9,
                        fontweight="bold" if mk == "ca_ms_mobilenetv2_v2" else "normal",
                        color=PALETTE["slate_dark"] if mk == "mobilenetv2" else col,
                        rotation=90,
                    )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(CLASS_VI_LABELS, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Macro-F1 trên Test_Blur (%)")
        ax.set_ylim(0, 114)
        ax.set_title("Đối chiếu Macro-F1 từng Lớp Khuyết tật trên Test_Blur (5 Mô hình Đối chứng)", pad=28)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, fontsize=8.3)
        fig.tight_layout()
        save_v3_figure(fig, uni_fig_dir / "fig_u03_per_class_blur_comparison.png")


def plot_u05_gradcam_grid(uni_fig_dir: Path, u05_samples: dict[str, Any]) -> None:
    """Redesign fig_u05_gradcam_4team_models.png in clean 4x5 Vietnamese layout."""
    col_titles = ["Ảnh gốc", "ResNet-18", "EfficientNet-B0", "MobileViT-S", "CA-MS v2 (V2-D)"]
    row_labels = u05_samples["labels"]
    with apply_v3_style():
        fig, axes = plt.subplots(4, 5, figsize=(12.2, 9.6))
        for r_idx in range(4):
            ax0 = axes[r_idx, 0]
            ax0.imshow(u05_samples["grays"][r_idx], cmap="gray")
            ax0.set_xticks([])
            ax0.set_yticks([])
            ax0.set_ylabel(row_labels[r_idx], fontsize=9.8, fontweight="bold", labelpad=8)
            if r_idx == 0:
                ax0.set_title(col_titles[0], fontsize=10.2, fontweight="bold", pad=8)

            for c_idx, mk in enumerate(OFFICIAL_KEYS, start=1):
                ax = axes[r_idx, c_idx]
                rec = u05_samples["models"][mk][r_idx]
                ax.imshow(rec["overlay"])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(
                    0.04,
                    0.95,
                    f"{rec['conf']:.1f}%",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=7.8,
                    fontweight="bold",
                    color="white",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor="none", alpha=0.78),
                )
                if r_idx == 0:
                    ax.set_title(col_titles[c_idx], fontsize=10.2, fontweight="bold", color=MODEL_COLORS_V3[mk], pad=8)
        fig.suptitle("So sánh Trực diện Bản đồ Định vị Chú ý Grad-CAM giữa 4 Mô hình Chính thức (Seed 42)", fontsize=12.0, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=0.05, right=0.98, top=0.91, bottom=0.02, wspace=0.06, hspace=0.08)
        save_v3_figure(fig, uni_fig_dir / "fig_u05_gradcam_4team_models.png")


def plot_training_and_eval_suite(deep_fig_dir: Path, cache: dict[str, Any]) -> None:
    """Plot fig_train_01..05, fig_cm_01..04, fig_rocpr_01..04, fig_tsne_*, fig_stats_bootstrap_ci, fig_gcam_01..04."""
    epochs = np.arange(1, 81)
    all_hist: dict[str, dict[str, np.ndarray]] = {}

    # 1. Individual & Overlay Training Curves
    for key in OFFICIAL_KEYS:
        runs = [_load_normalized_history(key, s) for s in (42, 123, 2026)]
        tl = np.stack([r["train_loss"] for r in runs], axis=0)
        vl = np.stack([r["val_loss"] for r in runs], axis=0)
        vf = np.stack([r["val_f1"] for r in runs], axis=0)
        all_hist[key] = {"tl": tl, "vl": vl, "vf": vf}
        col = MODEL_COLORS_V3[key]

        with apply_v3_style():
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
            tl_m, tl_s = tl.mean(0), tl.std(0, ddof=1)
            vl_m, vl_s = vl.mean(0), vl.std(0, ddof=1)

            ax1.axvspan(1, 5, color=PALETTE["navy_fill"], alpha=0.65, zorder=0)
            ax1.text(3.0, 0.04, "Warmup", transform=ax1.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.4, color=PALETTE["navy"], bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
            ax1.plot(epochs, tl_m, color=PALETTE["slate_dark"], lw=1.8, label="Train Loss (Trung bình)")
            ax1.fill_between(epochs, tl_m - tl_s, tl_m + tl_s, color=PALETTE["slate_dark"], alpha=0.14)
            ax1.plot(epochs, vl_m, color=col, lw=1.9, linestyle="--", label="Val Loss (Mean +/- Std)")
            ax1.fill_between(epochs, vl_m - vl_s, vl_m + vl_s, color=col, alpha=0.18)
            y_cap = min(float(max(tl_m.max(), vl_m.max())) * 1.06, 1.15)
            ax1.set_ylim(0.20, y_cap)
            if float(vl_m[0]) > y_cap:
                ax1.text(8.5, y_cap * 0.90, f"Ep 1 Val Loss: {vl_m[0]:.2f} (vượt khung)", fontsize=7.8, color=col, fontweight="bold")
            ax1.set_title(f"{MODEL_LABELS_V3[key]}: Hội tụ Hàm mất mát (80 Epoch)")
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Cross-Entropy Loss")
            ax1.legend(loc="upper right", fontsize=8.0)

            vf_m, vf_s = vf.mean(0), vf.std(0, ddof=1)
            ax2.axvspan(1, 5, color=PALETTE["navy_fill"], alpha=0.65, zorder=0)
            ax2.text(3.0, 0.96, "Warmup", transform=ax2.get_xaxis_transform(), ha="center", va="top", fontsize=7.6, color=PALETTE["navy"])
            ax2.plot(epochs, vf_m, color=col, lw=2.0, label="Val Macro-F1 (Mean +/- Std)")
            ax2.fill_between(epochs, vf_m - vf_s, np.minimum(100.0, vf_m + vf_s), color=col, alpha=0.18)
            pk_idx = int(np.argmax(vf_m))
            ax2.scatter([epochs[pk_idx]], [vf_m[pk_idx]], color=col, s=40, zorder=5, edgecolor="white", linewidth=1.0)
            ax2.annotate(
                f"Đỉnh: {vf_m[pk_idx]:.2f}% (Ep {epochs[pk_idx]})",
                xy=(epochs[pk_idx], vf_m[pk_idx]),
                xytext=(50.0, 84.5),
                ha="center",
                fontsize=7.9,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=col, lw=0.8, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.0, shrinkB=4),
            )
            ax2.set_ylim(74.0, 101.0)
            if float(vf_m[0]) < 74.0:
                ax2.text(6.0, 75.4, f"Ep 1: {vf_m[0]:.1f}%", fontsize=7.8, color=col, fontweight="bold")
            ax2.set_title(f"{MODEL_LABELS_V3[key]}: Val Macro-F1 (%) qua 3 Hạt giống")
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Val Macro-F1 (%)")
            ax2.legend(loc="lower right", fontsize=8.0)
            fig.tight_layout()
            save_v3_figure(fig, deep_fig_dir / f"fig_train_{SHORT_FILE[key]}.png")

    with apply_v3_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
        ax1.axvspan(1, 5, color=PALETTE["navy_fill"], alpha=0.65, zorder=0)
        ax1.text(3.0, 0.96, "Warmup", transform=ax1.get_xaxis_transform(), ha="center", va="top", fontsize=7.6, color=PALETTE["navy"])
        ax2.axvspan(1, 5, color=PALETTE["navy_fill"], alpha=0.65, zorder=0)
        ax2.text(3.0, 0.04, "Warmup", transform=ax2.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.4, color=PALETTE["navy"], bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
        for key in OFFICIAL_KEYS:
            col = MODEL_COLORS_V3[key]
            ax1.plot(epochs, all_hist[key]["vf"].mean(0), color=col, lw=2.0, label=MODEL_LABELS_V3[key])
            ax2.plot(epochs, all_hist[key]["vl"].mean(0), color=col, lw=2.0, label=MODEL_LABELS_V3[key])

        ax1.set_ylim(78.0, 100.8)
        ax1.text(6.0, 79.2, "EfficientNet-B0 Ep 1: 56.4%", fontsize=7.6, color=MODEL_COLORS_V3["efficientnet_b0"])
        ax1.set_title("(a) Đối sánh Val Macro-F1 (%) Trung bình 3 Hạt giống")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Val Macro-F1 (%)")

        ax2.set_ylim(0.24, 0.88)
        ax2.text(9.0, 0.82, "EfficientNet-B0 Ep 1: 2.90", fontsize=7.6, color=MODEL_COLORS_V3["efficientnet_b0"])
        ax2.set_title("(b) Đối sánh Validation Loss Trung bình 3 Hạt giống")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Validation Loss")

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.98))
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        save_v3_figure(fig, deep_fig_dir / "fig_train_05_4models_overlay.png")

    # 2. Confusion Matrices (4 models x 3 splits)
    detail = json.loads((PROJECT_ROOT / "reports/unified_4models/deep_analysis/per_model_detailed_metrics.json").read_text(encoding="utf-8"))
    split_titles = {"test_neu_clean": "Test_NEU_Clean", "test_enriched": "Test_Enriched", "test_blur": "Test_Blur"}
    for key in OFFICIAL_KEYS:
        with apply_v3_style():
            fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1))
            im_ref = None
            for ax, sp in zip(axes, ("test_neu_clean", "test_enriched", "test_blur")):
                sp_obj = detail[key]["splits"][sp]
                cm = np.array(sp_obj["confusion_matrix_3seeds"], dtype=np.int64)
                cm_norm = cm.astype(np.float64) / np.maximum(1, cm.sum(axis=1, keepdims=True)) * 100.0
                im_ref = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
                ax.grid(False)
                for r in range(6):
                    for c in range(6):
                        vp = cm_norm[r, c]
                        cnt = int(cm[r, c])
                        tcol = "white" if vp > 55 else PALETTE["ink"]
                        ax.text(c, r, f"{vp:.0f}%\n({cnt})", ha="center", va="center", fontsize=6.8, color=tcol, fontweight="bold" if r == c else "normal")
                ax.set_xticks(range(6))
                ax.set_yticks(range(6))
                ax.set_xticklabels(CLASS_SHORT_LABELS, rotation=28, ha="right", fontsize=8.0)
                if sp == "test_neu_clean":
                    ax.set_yticklabels(CLASS_SHORT_LABELS, fontsize=8.0)
                    ax.set_ylabel("Nhãn thực tế")
                else:
                    ax.set_yticklabels([])
                ax.set_title(f"{split_titles[sp]} (F1: {sp_obj['macro_f1_mean']:.2f}%)", fontsize=9.6, fontweight="bold")
                ax.set_xlabel("Nhãn dự đoán")
            cbar = fig.colorbar(im_ref, ax=axes.ravel().tolist(), shrink=0.84, pad=0.02)
            cbar.set_label("Tỷ lệ theo hàng (%)", fontsize=8.6)
            fig.suptitle(f"Ma trận Nhầm lẫn Gộp 3 Hạt giống — {MODEL_LABELS_V3[key]}", fontsize=11.6, fontweight="bold", y=1.01)
            save_v3_figure(fig, deep_fig_dir / f"fig_cm_{SHORT_FILE[key]}.png")

    # 3. ROC & PR 6-class (legend moved outside below!)
    roc_data = cache["roc_data"]
    for key in OFFICIAL_KEYS:
        probs = roc_data[key]["probs"]
        labels = roc_data[key]["labels"]
        y_bin = label_binarize(labels, classes=list(range(6)))
        sp_info = detail[key]["splits"]["test_blur"]
        with apply_v3_style():
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8))
            leg_handles = []
            for c_idx in range(6):
                fpr, tpr, _ = roc_curve(y_bin[:, c_idx], probs[:, c_idx])
                ra = auc(fpr, tpr)
                prec, rec, _ = precision_recall_curve(y_bin[:, c_idx], probs[:, c_idx])
                ap = average_precision_score(y_bin[:, c_idx], probs[:, c_idx])
                ax1.plot(fpr, tpr, color=CLASS_COLORS_V3[c_idx], lw=1.8)
                ax2.plot(rec, prec, color=CLASS_COLORS_V3[c_idx], lw=1.8)
                leg_handles.append(
                    Line2D([0], [0], color=CLASS_COLORS_V3[c_idx], lw=2.0, label=f"{CLASS_VI_LABELS[c_idx]} (AUC={ra:.3f}, AP={ap:.3f})")
                )
            ax1.plot([0, 1], [0, 1], color=PALETTE["axis"], linestyle="--", lw=1.0)
            ax1.set_title(f"{MODEL_LABELS_V3[key]}: Đường cong ROC (Macro-AUC = {sp_info['roc_auc_mean']:.3f})")
            ax1.set_xlabel("False Positive Rate (FPR)")
            ax1.set_ylabel("True Positive Rate (TPR)")
            ax1.set_xlim(-0.02, 1.02)
            ax1.set_ylim(-0.02, 1.03)

            ax2.set_title(f"{MODEL_LABELS_V3[key]}: Đường cong PR (Macro-AP = {sp_info['pr_ap_mean']:.3f})")
            ax2.set_xlabel("Recall")
            ax2.set_ylabel("Precision")
            ax2.set_xlim(-0.02, 1.02)
            ax2.set_ylim(-0.02, 1.03)

            fig.legend(handles=leg_handles, loc="lower center", ncol=3, fontsize=8.1, bbox_to_anchor=(0.5, -0.01))
            fig.tight_layout(rect=[0, 0.11, 1, 1])
            save_v3_figure(fig, deep_fig_dir / f"fig_rocpr_{SHORT_FILE[key]}.png")

    # 4. t-SNE 2x2 Grids
    manifold_data = cache["manifold_data"]
    for split_key, out_name, sp_vi in [
        ("test_enriched", "fig_tsne_4models_grid.png", "Test_Enriched (Ngoài miền)"),
        ("test_blur", "fig_tsne_4models_blur.png", "Test_Blur (Nhòe chuyển động)"),
    ]:
        with apply_v3_style():
            fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.6))
            for ax, key in zip(axes.flat, OFFICIAL_KEYS):
                entry = manifold_data[split_key][key]
                coords = np.asarray(entry["tsne"])
                lbls = np.asarray(entry["labels"])
                for c_idx in range(6):
                    m = lbls == c_idx
                    ax.scatter(coords[m, 0], coords[m, 1], s=22, alpha=0.85, color=CLASS_COLORS_V3[c_idx], edgecolors="white", linewidths=0.3, label=CLASS_VI_LABELS[c_idx])
                pad_x = (coords[:, 0].max() - coords[:, 0].min()) * 0.08
                pad_y = (coords[:, 1].max() - coords[:, 1].min()) * 0.08
                ax.set_xlim(coords[:, 0].min() - pad_x, coords[:, 0].max() + pad_x)
                ax.set_ylim(coords[:, 1].min() - pad_y, coords[:, 1].max() + pad_y)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor("#CBD5E1")
                    sp.set_linewidth(1.0)
                ax.set_title(f"{MODEL_LABELS_V3[key]}  |  Sil = {entry['silhouette']:.3f}, DBI = {entry['dbi']:.3f}", fontsize=9.8, fontweight="bold", color=MODEL_COLORS_V3[key])
            handles, lbl_txt = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, lbl_txt, loc="lower center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
            fig.suptitle(f"Trực quan hóa Không gian Đặc trưng qua t-SNE — {sp_vi} (Seed 42)", fontsize=11.8, fontweight="bold", y=0.98)
            fig.tight_layout(rect=[0, 0.05, 1, 0.95])
            save_v3_figure(fig, deep_fig_dir / out_name)

    # 5. Bootstrap 95% CI Forest Plot (modeled on dual_branch_bone_age fig3_5)
    stats_rows = json.loads((PROJECT_ROOT / "reports/unified_4models/deep_analysis/statistical_tests.json").read_text(encoding="utf-8"))
    with apply_v3_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))
        for ax, sp, sp_title, xlims in [
            (ax1, "test_enriched", "(a) Kiểm định cặp trên Test_Enriched", (-8.5, 27.5)),
            (ax2, "test_blur", "(b) Kiểm định cặp trên Test_Blur", (-9.0, 44.0)),
        ]:
            sub = [r for r in stats_rows if r["split"] == sp]
            y_pos = np.arange(len(sub))
            ax.axvline(0.0, color=PALETTE["axis"], linestyle="--", lw=1.2)
            labels = []
            for idx, r in enumerate(sub):
                d = float(r["delta_f1_pp"])
                lo = d - float(r["ci_low_pp"])
                hi = float(r["ci_high_pp"]) - d
                sig = bool(r["significant_05"])
                col = PALETTE["slate"] if not sig else (PALETTE["teal"] if d > 0 else PALETTE["rose"])
                ax.errorbar(d, idx, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4.5, markersize=6.0)
                ci_txt = f"{d:+.2f} [{r['ci_low_pp']:+.2f}; {r['ci_high_pp']:+.2f}]"
                ax.text(xlims[1] - 0.5, idx, ci_txt, va="center", ha="right", fontsize=8.2, fontweight="bold" if sig else "normal", color=col)
                labels.append(f"{r['model_a_short']} - {r['model_b_short']}\n(p={r['mcnemar_p']:.3g}, {r.get('mcnemar_seeds_sig', 0)}/3 seeds)")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=8.0)
            ax.invert_yaxis()
            ax.set_xlim(*xlims)
            ax.set_xlabel("Chênh lệch Macro-F1 (điểm %, KTC Cluster Bootstrap 95%)")
            ax.set_title(sp_title)
            ax.grid(True, axis="x", linestyle="-", alpha=0.6)
        fig.suptitle("Kiểm định Ý nghĩa Thống kê Cặp (Exact McNemar trên N ảnh Độc lập & Cluster Bootstrap 2,000 lần)", fontsize=11.4, fontweight="bold", y=1.01)
        fig.tight_layout()
        save_v3_figure(fig, deep_fig_dir / "fig_stats_bootstrap_ci.png")

    # 6. Individual 6-class Grad-CAM strips (Clean vs Blur 7px)
    gcam_samples = cache["gcam_samples"]
    for key in OFFICIAL_KEYS:
        items = gcam_samples[key]
        with apply_v3_style():
            fig, axes = plt.subplots(2, 6, figsize=(12.6, 5.2))
            for col_idx in range(6):
                for row_idx, cond in enumerate(("clean", "blur7")):
                    rec = items[col_idx * 2 + row_idx]
                    ax = axes[row_idx, col_idx]
                    ax.imshow(rec["overlay"])
                    ok = rec["pred"] == rec["true"]
                    tcol = PALETTE["teal"] if ok else PALETTE["rose"]
                    prefix = "Sạch" if cond == "clean" else "Nhòe 7px"
                    ax.set_title(f"{prefix}: {CLASS_SHORT_LABELS[rec['true']]}\nDự đoán: {CLASS_SHORT_LABELS[rec['pred']]} ({rec['conf']:.0f}%)", fontsize=7.4, color=tcol, fontweight="bold", pad=5)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(True)
                        sp.set_edgecolor(PALETTE["rose"] if not ok else "#CBD5E1")
                        sp.set_linewidth(2.0 if not ok else 0.8)
            fig.suptitle(f"Bản đồ Giải thích Grad-CAM 6 Lớp Khuyết tật — {MODEL_LABELS_V3[key]} (Seed 42)", fontsize=11.4, fontweight="bold", y=0.98)
            fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.03, wspace=0.10, hspace=0.40)
            save_v3_figure(fig, deep_fig_dir / f"fig_gcam_{SHORT_FILE[key]}.png")
