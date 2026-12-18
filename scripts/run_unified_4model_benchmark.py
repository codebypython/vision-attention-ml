"""Unified same-device benchmark across all 4 team architectures + internal baselines."""

from __future__ import annotations

import argparse
import copy
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    davies_bouldin_score,
    f1_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.steel_dataset import SteelDefectDataset, _make_dataloader, build_dataloaders
from src.datasets.transforms import CLASS_NAMES, apply_input_mode, load_grayscale_image, resolve_manifest_filepath
from src.engine.stress_generator import make_progressive_blur_arrays, make_progressive_glare_arrays
from src.evaluation.gradcam import plot_gradcam_grid
from src.evaluation.ieee_style import IEEE_MODEL_COLORS, ieee_style_context, save_ieee_dual
from src.evaluation.metrics import (
    _evaluate_split,
    benchmark_latency,
    profile_model_complexity,
    resolve_device,
)
from src.models.ca_ms_mobilenet_v2_v2 import V2_SCREENING_CANDIDATES
from src.models.external_backbones import align_state_dict_keys
from src.models.factory import build_model

DEFAULT_MODEL_ORDER: tuple[str, ...] = (
    "mobilenetv2",
    "cbam_mobilenetv2",
    "ca_ms_mobilenetv2",
    "ca_ms_mobilenetv2_v2",
    "resnet18",
    "efficientnet_b0",
    "mobilevit_s",
)

MODEL_DISPLAY: dict[str, str] = {
    "mobilenetv2": "MobileNetV2 (Baseline)",
    "cbam_mobilenetv2": "CBAM-MobileNetV2",
    "ca_ms_mobilenetv2": "CA-MS-MobileNetV2 v1",
    "ca_ms_mobilenetv2_v2": "CA-MS-MobileNetV2 v2 (V2-D)",
    "resnet18": "CA-ResNet-18",
    "efficientnet_b0": "MSF-EfficientNet-B0 V5",
    "mobilevit_s": "MobileViT-S V9 Clean",
}

MODEL_SHORT: dict[str, str] = {
    "mobilenetv2": "MobileNetV2",
    "cbam_mobilenetv2": "CBAM-MV2",
    "ca_ms_mobilenetv2": "CA-MS v1",
    "ca_ms_mobilenetv2_v2": "CA-MS v2",
    "resnet18": "CA-ResNet-18",
    "efficientnet_b0": "MSF-EffNet-B0 V5",
    "mobilevit_s": "MobileViT-S V9",
}

MODEL_COLORS: dict[str, str] = {
    "mobilenetv2": IEEE_MODEL_COLORS.get("mobilenetv2", "#0072B2"),
    "cbam_mobilenetv2": IEEE_MODEL_COLORS.get("cbam_mobilenetv2", "#D55E00"),
    "ca_ms_mobilenetv2": "#0F766E",
    "ca_ms_mobilenetv2_v2": IEEE_MODEL_COLORS.get("ca_ms_mobilenetv2", "#B91C1C"),
    "resnet18": "#6D28D9",
    "efficientnet_b0": "#009E73",
    "mobilevit_s": "#E69F00",
}

PROGRESSIVE_BLUR_LENGTHS: tuple[int, ...] = (0, 3, 5, 7, 9, 11, 15)
PROGRESSIVE_GLARE_AMPLITUDES: tuple[float, ...] = (0.0, 0.20, 0.35, 0.50)
SEEDS: tuple[int, ...] = (42, 123, 2026)


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Compute sample mean and sample std (ddof=1 when n > 1)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return float(np.mean(arr)), std


def _fmt_ms(mean_val: float, std_val: float, n: int) -> str:
    return f"{mean_val:.2f} +/- {std_val:.2f}" if n > 1 else f"{mean_val:.2f}"


def _extract_seed_from_name(name: str) -> int | None:
    m = re.search(r"seed(\d+)", name)
    return int(m.group(1)) if m else None


def _discover_checkpoints_dir(ckpt_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Auto-discover checkpoint files inside ckpt_dir using canonical naming patterns."""
    patterns: dict[str, tuple[str, dict[str, Any]]] = {
        "mobilenetv2": ("mobilenetv2_seed*_best.pth", {}),
        "cbam_mobilenetv2": ("cbam_mobilenetv2_seed*_best.pth", {}),
        "ca_ms_mobilenetv2": ("ca_ms_mobilenetv2_seed*_best.pth", {}),
        "ca_ms_mobilenetv2_v2": ("*ca_ms_mobilenetv2_v2_seed*_best.pth", dict(V2_SCREENING_CANDIDATES["V2-D"])),
        "resnet18": ("*resnet18*seed*.pth", {}),
        "efficientnet_b0": ("*efficientnet*seed*.pth", {}),
        "mobilevit_s": ("*mobilevit*seed*.pth", {}),
    }
    discovered: dict[str, list[dict[str, Any]]] = {}
    for model_key, (glob_pat, default_kw) in patterns.items():
        entries: list[dict[str, Any]] = []
        seen_seeds: set[int] = set()
        for p in sorted(ckpt_dir.rglob(glob_pat)):
            if p.name.startswith(("t1_", "t3_", "abl_")):
                continue
            if model_key == "ca_ms_mobilenetv2_v2" and p.name.startswith("screen_") and "V2-D" not in p.name:
                continue
            seed = _extract_seed_from_name(p.name)
            if seed is None or seed in seen_seeds:
                continue
            seen_seeds.add(seed)
            entries.append({"seed": seed, "path": str(p), "model_kwargs": dict(default_kw)})
        if entries:
            discovered[model_key] = sorted(entries, key=lambda x: int(x["seed"]))
    return discovered


def _load_external_checkpoint(
    model_key: str,
    ckpt_path: Path,
    model_kwargs: dict[str, Any],
    device: torch.device,
    arch_key: str | None = None,
) -> tuple[torch.nn.Module, dict[str, Any], float | None]:
    """Load checkpoint, align state_dict keys, verify deploy equivalence, and return (model, ckpt, deploy_diff)."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        ckpt_meta = raw
        if "model_state_dict" in raw:
            raw_sd = raw["model_state_dict"]
        elif "state_dict" in raw:
            raw_sd = raw["state_dict"]
        elif "model" in raw and isinstance(raw["model"], dict):
            raw_sd = raw["model"]
        else:
            raw_sd = {k: v for k, v in raw.items() if torch.is_tensor(v)}
            ckpt_meta = {}
        resolved_kw = dict(ckpt_meta.get("model_kwargs") or {})
        resolved_kw.update(model_kwargs)
        if bool(ckpt_meta.get("deploy", False)):
            resolved_kw["deploy"] = True
    else:
        raise ValueError(f"Unsupported checkpoint payload type in {ckpt_path}: {type(raw).__name__}")

    if "ca_stages" in resolved_kw and resolved_kw["ca_stages"] is not None:
        resolved_kw["ca_stages"] = tuple(int(s) for s in resolved_kw["ca_stages"])
    if "rep_ms_stages" in resolved_kw and resolved_kw["rep_ms_stages"] is not None:
        resolved_kw["rep_ms_stages"] = tuple(int(s) for s in resolved_kw["rep_ms_stages"])

    build_key = str(arch_key or model_key)
    model = build_model(build_key, **resolved_kw)
    aligned_sd = align_state_dict_keys(raw_sd, model)
    model.load_state_dict(aligned_sd, strict=True)
    model.eval()

    deploy_diff: float | None = None
    if hasattr(model, "switch_to_deploy"):
        probe = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            pre = model(probe)
            model.switch_to_deploy()
            post = model(probe)
        deploy_diff = float((pre - post).abs().max().item())
        if deploy_diff >= 1e-5:
            raise AssertionError(
                f"switch_to_deploy() equivalence violated for {ckpt_path.name}: {deploy_diff}"
            )

    model.to(device).eval()
    return model, ckpt_meta, deploy_diff


def _compute_ovr_roc_pr(logits: np.ndarray, labels: np.ndarray, num_classes: int = 6) -> tuple[float | None, float | None]:
    """Compute macro-averaged One-vs-Rest ROC-AUC and PR-AP safely."""
    if len(np.unique(labels)) < num_classes:
        return None, None
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    y_bin = label_binarize(labels, classes=list(range(num_classes)))
    try:
        roc_auc = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
        pr_ap = float(average_precision_score(y_bin, probs, average="macro"))
        return roc_auc, pr_ap
    except ValueError:
        return None, None


def _compute_embedding_quality(embeddings: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None]:
    """Compute Silhouette and Davies-Bouldin scores when class counts allow."""
    unique_labels, counts = np.unique(labels, return_counts=True)
    if len(unique_labels) < 2 or int(counts.min()) < 2 or embeddings.shape[0] <= len(unique_labels):
        return None, None
    try:
        sil = float(silhouette_score(embeddings, labels, metric="euclidean"))
        dbi = float(davies_bouldin_score(embeddings, labels))
        return sil, dbi
    except ValueError:
        return None, None


def _eval_array_collection(
    model: torch.nn.Module,
    images: list[np.ndarray],
    labels: list[int],
    norm_stats: dict[str, list[float]],
    batch_size: int,
    device: torch.device,
) -> float:
    """Evaluate Macro-F1 (%) on an in-memory list of uint8 grayscale arrays."""
    mean_t = torch.tensor(norm_stats["mean"], dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor([max(s, 1e-6) for s in norm_stats["std"]], dtype=torch.float32).view(3, 1, 1)
    tensors = []
    for gray in images:
        arr3 = apply_input_mode(gray, input_mode="fusion_3ch")
        t = torch.from_numpy(arr3).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        tensors.append(((t - mean_t) / std_t).contiguous())
    ds = TensorDataset(torch.stack(tensors, dim=0), torch.tensor(labels, dtype=torch.long))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.inference_mode():
        for bx, by in loader:
            logits = model(bx.to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(by.numpy())
    y_pred = np.concatenate(preds, axis=0)
    y_true = np.concatenate(targets, axis=0)
    return float(f1_score(y_true, y_pred, labels=list(range(len(CLASS_NAMES))), average="macro", zero_division=0) * 100.0)


def _attach_extra_blur_splits(
    loaders: dict[str, DataLoader],
    manifest_dir: Path,
    norm_stats: dict[str, list[float]],
    batch_size: int,
    seed: int,
) -> dict[str, DataLoader]:
    """Attach stress-test DataLoaders (7px, 11px, combined blur, glare) if CSVs exist."""
    out = dict(loaders)
    for split_key in ("test_blur_7px", "test_blur_11px", "test_blur", "test_glare"):
        if split_key in out:
            continue
        for base in (
            manifest_dir,
            manifest_dir.parent / "stress_test",
            manifest_dir.parent.parent / "stress_test",
        ):
            csv_path = base / f"{split_key}.csv"
            if csv_path.is_file():
                ds = SteelDefectDataset(
                    csv_path,
                    input_mode="fusion_3ch",
                    norm_mean=norm_stats["mean"],
                    norm_std=norm_stats["std"],
                    cache_in_ram=True,
                )
                out[split_key] = _make_dataloader(
                    ds, batch_size=batch_size, num_workers=0, shuffle=False, drop_last=False, seed=seed
                )
                break
    return out


def _write_markdown_table(df: pd.DataFrame, title: str, path: Path) -> None:
    headers = list(df.columns)
    lines = [f"# {title}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in df.to_dict(orient="records"):
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _generate_figures(
    main_rows: list[dict[str, Any]],
    per_class_rows: list[dict[str, Any]],
    prog_rows: list[dict[str, Any]],
    rep_models: dict[str, torch.nn.Module],
    manifest_dir: Path,
    norm_stats: dict[str, list[float]],
    fig_dir: Path,
    device: torch.device,
) -> None:
    """Render up to 4 consistent IEEE-styled 600-DPI PNG+PDF figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = fig_dir / "ieee_pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pareto: Deploy GPU Latency vs Blur Combined F1 (bubble size ~ MACs)
    if main_rows:
        with ieee_style_context():
            fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor="white")
            for r in main_rows:
                mk = r["model_key"]
                x_val = r["gpu_ms_mean"] if r["gpu_ms_mean"] is not None else r["cpu_ms_mean"]
                y_val = r["blur_f1_mean"]
                size = max(80.0, float(r["macs_g"]) * 420.0)
                ax.scatter(
                    x_val,
                    y_val,
                    s=size,
                    color=MODEL_COLORS.get(mk, "#0072B2"),
                    alpha=0.85,
                    edgecolors="#0F172A",
                    linewidth=1.0,
                    label=f"{MODEL_SHORT.get(mk, mk)} ({r['params_m']:.2f}M, {r['macs_g']:.2f}G)",
                )
            ax.set_xlabel("Same-Device Inference Latency (ms/image)")
            ax.set_ylabel("Motion Blur Combined Macro-F1 (%)")
            ax.set_title("Accuracy-Latency-MACs Pareto Trade-off Across Model Families")
            ax.grid(True, linestyle="--", alpha=0.45)
            ax.legend(fontsize=8, loc="best")
            fig.tight_layout()
            save_ieee_dual(
                fig,
                fig_dir / "fig_u01_pareto_blur_latency_macs.png",
                pdf_path=pdf_dir / "fig_u01_pareto_blur_latency_macs.pdf",
                dpi=600,
            )

    # 2. Progressive Stress Curves (if available)
    if prog_rows:
        df_p = pd.DataFrame(prog_rows)
        with ieee_style_context():
            fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), facecolor="white")
            for ax, stype, xlabel, title_s in (
                (axes[0], "blur", "Horizontal Motion Blur Kernel (px)", "Progressive Motion Blur"),
                (axes[1], "glare", "Gaussian Specular Glare Amplitude", "Progressive Specular Glare"),
            ):
                sub = df_p[df_p["stress_type"] == stype]
                for mk in sub["model_key"].unique():
                    mdf = sub[sub["model_key"] == mk].sort_values("severity")
                    ax.errorbar(
                        mdf["severity"],
                        mdf["f1_mean"],
                        yerr=mdf["f1_std"],
                        marker="o",
                        linewidth=1.8,
                        capsize=3,
                        color=MODEL_COLORS.get(mk, "#0072B2"),
                        label=MODEL_SHORT.get(mk, mk),
                    )
                ax.set_xlabel(xlabel)
                ax.set_ylabel("Macro-F1 (%)")
                ax.set_title(title_s)
                ax.grid(True, linestyle="--", alpha=0.45)
                ax.legend(fontsize=8)
            fig.tight_layout()
            save_ieee_dual(
                fig,
                fig_dir / "fig_u02_progressive_stress_4models.png",
                pdf_path=pdf_dir / "fig_u02_progressive_stress_4models.pdf",
                dpi=600,
            )

    # 3. Per-Class F1 Comparison on Test_Blur
    if per_class_rows:
        df_pc = pd.DataFrame(per_class_rows)
        blur_pc = df_pc[df_pc["split"] == "test_blur"]
        if not blur_pc.empty:
            models_present = list(blur_pc["model_key"].unique())
            x_idx = np.arange(len(CLASS_NAMES))
            width = 0.8 / max(1, len(models_present))
            with ieee_style_context():
                fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor="white")
                for idx, mk in enumerate(models_present):
                    mdf = blur_pc[blur_pc["model_key"] == mk].set_index("class_name")
                    vals = [float(mdf.loc[c, "f1_mean"]) if c in mdf.index else 0.0 for c in CLASS_NAMES]
                    offset = (idx - (len(models_present) - 1) / 2.0) * width
                    ax.bar(
                        x_idx + offset,
                        vals,
                        width=width,
                        color=MODEL_COLORS.get(mk, "#0072B2"),
                        label=MODEL_SHORT.get(mk, mk),
                    )
                ax.set_xticks(x_idx)
                ax.set_xticklabels([c.replace("_", " ").title() for c in CLASS_NAMES], rotation=15)
                ax.set_ylabel("Macro-F1 (%) on Test_Blur")
                ax.set_title("Per-Class Robustness Under Motion Blur (Crazing Collapse Analysis)")
                ax.set_ylim(0, 105)
                ax.grid(True, axis="y", linestyle="--", alpha=0.45)
                ax.legend(fontsize=8, ncol=2)
                fig.tight_layout()
                save_ieee_dual(
                    fig,
                    fig_dir / "fig_u03_per_class_blur_comparison.png",
                    pdf_path=pdf_dir / "fig_u03_per_class_blur_comparison.pdf",
                    dpi=600,
                )

    # 4. Grad-CAM Grid across available models
    test_csv = manifest_dir / "test_neu_clean.csv"
    if rep_models and test_csv.is_file():
        df_test = pd.read_csv(test_csv)
        samples: list[dict[str, Any]] = []
        mean_t = torch.tensor(norm_stats["mean"], dtype=torch.float32).view(3, 1, 1)
        std_t = torch.tensor([max(s, 1e-6) for s in norm_stats["std"]], dtype=torch.float32).view(3, 1, 1)
        for cls_name in ("crazing", "scratches", "pitted_surface", "patches"):
            sub = df_test[df_test["class_name"] == cls_name]
            if sub.empty:
                continue
            row = sub.iloc[0]
            img_path = resolve_manifest_filepath(row["filepath"], manifest_dir=manifest_dir)
            gray = load_grayscale_image(img_path)
            arr3 = apply_input_mode(gray, input_mode="fusion_3ch")
            t = torch.from_numpy(arr3).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
            t = ((t - mean_t) / std_t).contiguous()
            samples.append(
                {
                    "gray": gray,
                    "tensor": t,
                    "label_idx": int(row["label"]),
                    "label_name": cls_name,
                }
            )
        if samples:
            ordered = tuple(k for k in DEFAULT_MODEL_ORDER if k in rep_models)
            plot_gradcam_grid(
                samples=samples,
                models=rep_models,
                save_path=fig_dir / "fig_u04_gradcam_4models_grid.png",
                pdf_path=pdf_dir / "fig_u04_gradcam_4models_grid.pdf",
                device=device,
                dpi=600,
                model_order=ordered,
                model_titles=MODEL_SHORT,
                title="Grad-CAM Attention Localization Across Benchmark Model Families",
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified Same-Device Benchmark for 4-Model Steel Defect Study.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/processed/manifests"))
    parser.add_argument("--checkpoints-config", type=Path, default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/unified_4models"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gpu-warmup", type=int, default=100)
    parser.add_argument("--gpu-runs", type=int, default=300)
    parser.add_argument("--cpu-warmup", type=int, default=10)
    parser.add_argument("--cpu-runs", type=int, default=50)
    parser.add_argument("--skip-progressive", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.checkpoints_config is not None:
        ckpt_plan: dict[str, list[dict[str, Any]]] = json.loads(
            args.checkpoints_config.read_text(encoding="utf-8")
        )
    else:
        ckpt_plan = _discover_checkpoints_dir(args.checkpoints_dir)

    if not ckpt_plan:
        raise RuntimeError("No checkpoints discovered or provided in --checkpoints-config.")

    # Compute canonical train-only norm_stats once from train_aug.csv.
    base_loaders, norm_stats = build_dataloaders(
        manifest_dir=str(args.manifest_dir),
        batch_size=args.batch_size,
        num_workers=0,
        input_mode="fusion_3ch",
        use_enriched_train=True,
        use_offline_aug=True,
        seed=42,
    )
    loaders = _attach_extra_blur_splits(
        base_loaders, args.manifest_dir, norm_stats, batch_size=args.batch_size, seed=42
    )

    prog_blur_data = (
        make_progressive_blur_arrays(args.manifest_dir / "test_neu_clean.csv", PROGRESSIVE_BLUR_LENGTHS)
        if (not args.skip_progressive and (args.manifest_dir / "test_neu_clean.csv").is_file())
        else {}
    )
    prog_glare_data = (
        make_progressive_glare_arrays(args.manifest_dir / "test_neu_clean.csv", PROGRESSIVE_GLARE_AMPLITUDES)
        if (not args.skip_progressive and (args.manifest_dir / "test_neu_clean.csv").is_file())
        else {}
    )

    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }
    (output_dir / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    all_runs: dict[str, list[dict[str, Any]]] = {}
    rep_models: dict[str, torch.nn.Module] = {}

    for model_key in DEFAULT_MODEL_ORDER:
        entries = ckpt_plan.get(model_key, [])
        if not entries:
            print(f"[SKIP] No checkpoint entries configured for '{model_key}'")
            continue

        model_runs: list[dict[str, Any]] = []
        for entry in entries:
            seed = int(entry["seed"])
            ckpt_path = Path(entry["path"])
            if not ckpt_path.is_file():
                print(f"[SKIP] Missing checkpoint file for {model_key} seed={seed}: {ckpt_path}")
                continue

            model, _ckpt_meta, deploy_diff = _load_external_checkpoint(
                model_key=model_key,
                ckpt_path=ckpt_path,
                model_kwargs=dict(entry.get("model_kwargs") or {}),
                device=device,
                arch_key=entry.get("arch_key"),
            )
            params_m, macs_g = profile_model_complexity(model)
            file_mb = float(ckpt_path.stat().st_size / (1024.0 * 1024.0))
            lat = benchmark_latency(
                model,
                gpu_warmup=args.gpu_warmup,
                gpu_runs=args.gpu_runs,
                cpu_warmup=args.cpu_warmup,
                cpu_runs=args.cpu_runs,
            )

            split_out: dict[str, Any] = {}
            for s_name, loader in loaders.items():
                if s_name == "train":
                    continue
                res = _evaluate_split(model, loader, device=device, class_names=list(CLASS_NAMES))
                roc_auc, pr_ap = _compute_ovr_roc_pr(res["logits"], res["labels"], len(CLASS_NAMES))
                sil, dbi = _compute_embedding_quality(res["embeddings"], res["labels"])
                split_out[s_name] = {
                    "accuracy": float(res["accuracy"]),
                    "macro_f1": float(res["macro_f1"]),
                    "macro_precision": float(res["macro_precision"]),
                    "macro_recall": float(res["macro_recall"]),
                    "per_class_f1": res["per_class_f1"],
                    "roc_auc": roc_auc,
                    "pr_ap": pr_ap,
                    "silhouette": sil,
                    "dbi": dbi,
                }

            prog_blur_res = {
                f"{k}px": _eval_array_collection(model, imgs, lbls, norm_stats, args.batch_size, device)
                for k, (imgs, lbls) in prog_blur_data.items()
            }
            prog_glare_res = {
                f"{k:.2f}": _eval_array_collection(model, imgs, lbls, norm_stats, args.batch_size, device)
                for k, (imgs, lbls) in prog_glare_data.items()
            }

            run_rec = {
                "model_key": model_key,
                "seed": seed,
                "checkpoint_path": str(ckpt_path),
                "params_m": params_m,
                "macs_g": macs_g,
                "file_size_mb": file_mb,
                "gpu_latency_ms": lat["gpu_latency_ms"],
                "gpu_fps": lat["gpu_fps"],
                "cpu_latency_ms": lat["cpu_latency_ms"],
                "cpu_fps": lat["cpu_fps"],
                "deploy_max_abs_diff": deploy_diff,
                "splits": split_out,
                "progressive_blur": prog_blur_res,
                "progressive_glare": prog_glare_res,
            }
            model_runs.append(run_rec)
            if model_key not in rep_models or seed == 42:
                rep_models[model_key] = copy.deepcopy(model).cpu().eval()

            neu_f1 = split_out.get("test_neu_clean", {}).get("macro_f1", 0.0)
            blur_f1 = split_out.get("test_blur", {}).get("macro_f1", 0.0)
            print(
                f"[EVAL] {model_key} seed={seed} | {params_m:.3f}M {macs_g:.3f}G | "
                f"gpu={lat['gpu_latency_ms']}ms | NEU={neu_f1:.2f}% Blur={blur_f1:.2f}%"
            )

        if model_runs:
            all_runs[model_key] = model_runs

    (output_dir / "unified_all_runs.json").write_text(json.dumps(all_runs, indent=2), encoding="utf-8")

    # Build aggregated main comparison, per-class, and progressive tables.
    main_rows: list[dict[str, Any]] = []
    main_md_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    prog_rows: list[dict[str, Any]] = []

    for mk, runs in all_runs.items():
        n = len(runs)
        gpu_vals = [float(r["gpu_latency_ms"]) for r in runs if r["gpu_latency_ms"] is not None]
        gpu_mean, gpu_std = _mean_std(gpu_vals) if gpu_vals else (None, None)
        cpu_mean, cpu_std = _mean_std([float(r["cpu_latency_ms"]) for r in runs])
        params_m = float(np.mean([r["params_m"] for r in runs]))
        macs_g = float(np.mean([r["macs_g"] for r in runs]))
        file_mb = float(np.mean([r["file_size_mb"] for r in runs]))

        def _agg_split(skey: str, metric: str = "macro_f1") -> tuple[float, float]:
            vals = [float(r["splits"][skey][metric]) for r in runs if skey in r["splits"]]
            return _mean_std(vals)

        val_m, val_s = _agg_split("val")
        neu_m, neu_s = _agg_split("test_neu_clean")
        enr_m, enr_s = _agg_split("test_enriched")
        b7_m, b7_s = _agg_split("test_blur_7px")
        b11_m, b11_s = _agg_split("test_blur_11px")
        blur_m, blur_s = _agg_split("test_blur")
        glare_m, glare_s = _agg_split("test_glare")

        main_rows.append(
            {
                "model_key": mk,
                "model": MODEL_DISPLAY.get(mk, mk),
                "seeds": n,
                "params_m": round(params_m, 4),
                "macs_g": round(macs_g, 4),
                "file_mb": round(file_mb, 2),
                "gpu_ms_mean": round(gpu_mean, 3) if gpu_mean is not None else None,
                "cpu_ms_mean": round(cpu_mean, 3),
                "val_f1_mean": round(val_m, 2),
                "val_f1_std": round(val_s, 2),
                "neu_clean_f1_mean": round(neu_m, 2),
                "neu_clean_f1_std": round(neu_s, 2),
                "enriched_f1_mean": round(enr_m, 2),
                "enriched_f1_std": round(enr_s, 2),
                "blur_7px_f1_mean": round(b7_m, 2),
                "blur_11px_f1_mean": round(b11_m, 2),
                "blur_f1_mean": round(blur_m, 2),
                "blur_f1_std": round(blur_s, 2),
                "glare_f1_mean": round(glare_m, 2),
                "glare_f1_std": round(glare_s, 2),
            }
        )
        main_md_rows.append(
            {
                "Model": MODEL_DISPLAY.get(mk, mk),
                "Seeds": n,
                "Params (M)": f"{params_m:.3f}",
                "MACs (G)": f"{macs_g:.3f}",
                ".pth (MB)": f"{file_mb:.2f}",
                "GPU ms": _fmt_ms(gpu_mean, gpu_std, len(gpu_vals)) if gpu_mean is not None else "N/A",
                "CPU ms": _fmt_ms(cpu_mean, cpu_std, n),
                "Val F1 (%)": _fmt_ms(val_m, val_s, n),
                "NEU_Clean F1 (%)": _fmt_ms(neu_m, neu_s, n),
                "Enriched F1 (%)": _fmt_ms(enr_m, enr_s, n),
                "Blur F1 (%)": _fmt_ms(blur_m, blur_s, n),
                "Glare F1 (%)": _fmt_ms(glare_m, glare_s, n),
            }
        )

        for skey in ("test_neu_clean", "test_enriched", "test_blur", "test_blur_7px", "test_blur_11px"):
            present = [r["splits"][skey] for r in runs if skey in r["splits"]]
            if not present:
                continue
            for cname in CLASS_NAMES:
                m_c, s_c = _mean_std([float(p["per_class_f1"][cname]) for p in present])
                per_class_rows.append(
                    {
                        "model_key": mk,
                        "model": MODEL_SHORT.get(mk, mk),
                        "split": skey,
                        "class_name": cname,
                        "f1_mean": round(m_c, 2),
                        "f1_std": round(s_c, 2),
                    }
                )

        if runs[0]["progressive_blur"]:
            for length in PROGRESSIVE_BLUR_LENGTHS:
                key = f"{length}px"
                m_p, s_p = _mean_std([float(r["progressive_blur"][key]) for r in runs])
                prog_rows.append(
                    {
                        "model_key": mk,
                        "stress_type": "blur",
                        "severity": float(length),
                        "f1_mean": round(m_p, 2),
                        "f1_std": round(s_p, 2),
                    }
                )
        if runs[0]["progressive_glare"]:
            for amp in PROGRESSIVE_GLARE_AMPLITUDES:
                key = f"{amp:.2f}"
                m_p, s_p = _mean_std([float(r["progressive_glare"][key]) for r in runs])
                prog_rows.append(
                    {
                        "model_key": mk,
                        "stress_type": "glare",
                        "severity": float(amp),
                        "f1_mean": round(m_p, 2),
                        "f1_std": round(s_p, 2),
                    }
                )

    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(output_dir / "unified_main_comparison.csv", index=False)
    (output_dir / "unified_main_comparison.json").write_text(json.dumps(main_rows, indent=2), encoding="utf-8")
    _write_markdown_table(
        pd.DataFrame(main_md_rows),
        "Unified Same-Device Benchmark Comparison (MACs from thop)",
        output_dir / "unified_main_comparison.md",
    )

    df_pc = pd.DataFrame(per_class_rows)
    df_pc.to_csv(output_dir / "unified_per_class_metrics.csv", index=False)
    (output_dir / "unified_per_class_metrics.json").write_text(json.dumps(per_class_rows, indent=2), encoding="utf-8")
    if not df_pc.empty:
        _write_markdown_table(df_pc, "Unified Per-Class Macro-F1 Metrics", output_dir / "unified_per_class_metrics.md")

    if prog_rows:
        df_prog = pd.DataFrame(prog_rows)
        df_prog.to_csv(output_dir / "unified_stress_progressive.csv", index=False)
        (output_dir / "unified_stress_progressive.json").write_text(json.dumps(prog_rows, indent=2), encoding="utf-8")
        _write_markdown_table(
            df_prog,
            "Unified Progressive Conveyor Stress Curves",
            output_dir / "unified_stress_progressive.md",
        )

    if not args.skip_figures:
        _generate_figures(
            main_rows=main_rows,
            per_class_rows=per_class_rows,
            prog_rows=prog_rows,
            rep_models=rep_models,
            manifest_dir=args.manifest_dir,
            norm_stats=norm_stats,
            fig_dir=output_dir / "figures",
            device=device,
        )

    print(f"[OK] Unified benchmark complete -> {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
