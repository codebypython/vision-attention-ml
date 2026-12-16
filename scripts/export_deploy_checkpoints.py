"""Export algebraically fused single-branch deploy checkpoints for CA-MS-MobileNetV2 v2."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import load_model_from_checkpoint, profile_model_complexity  # noqa: E402


V2D_CHECKPOINTS: tuple[Path, ...] = (
    PROJECT_ROOT / "checkpoints/v2/final_V2D/screen_V2-D_ca_ms_mobilenetv2_v2_seed42_best.pth",
    PROJECT_ROOT / "checkpoints/v2/final_V2D/v2_V2-D_ca_ms_mobilenetv2_v2_seed123_best.pth",
    PROJECT_ROOT / "checkpoints/v2/final_V2D/v2_V2-D_ca_ms_mobilenetv2_v2_seed2026_best.pth",
)


def export_deploy_checkpoint(src_path: Path, dst_path: Path | None = None) -> dict[str, Any]:
    """Convert a trained multi-branch v2 checkpoint into a verified deploy=True checkpoint."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {src_path}")

    out_path = dst_path or src_path.with_name(f"{src_path.stem}_deploy.pth")
    train_model, orig_ckpt = load_model_from_checkpoint(src_path, device="cpu")
    deploy_model = copy.deepcopy(train_model).eval().switch_to_deploy()

    torch.manual_seed(0)
    probe = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits_train = train_model(probe)
        logits_deploy = deploy_model(probe)
    max_abs_diff = float((logits_train - logits_deploy).abs().max().item())
    if max_abs_diff >= 1e-5:
        raise AssertionError(f"Deploy conversion max_abs_diff={max_abs_diff:.3e} >= 1e-5 for {src_path}")

    orig_kwargs = dict(orig_ckpt.get("model_kwargs") or {})
    deploy_payload: dict[str, Any] = {
        "model_name": str(orig_ckpt["model_name"]),
        "model_kwargs": {**orig_kwargs, "deploy": True},
        "deploy": True,
        "norm_mean": orig_ckpt.get("norm_mean"),
        "norm_std": orig_ckpt.get("norm_std"),
        "seed": orig_ckpt.get("seed"),
        "val_macro_f1": orig_ckpt.get("val_macro_f1"),
        "epoch": orig_ckpt.get("epoch"),
        "model_state_dict": deploy_model.state_dict(),
    }
    torch.save(deploy_payload, out_path)

    reloaded_deploy, reloaded_ckpt = load_model_from_checkpoint(out_path, device="cpu")
    if not bool(reloaded_ckpt.get("deploy", False)):
        raise AssertionError(f"Reloaded checkpoint missing deploy=True: {out_path}")
    with torch.no_grad():
        logits_reloaded = reloaded_deploy(probe)
    roundtrip_diff = float((logits_train - logits_reloaded).abs().max().item())
    if roundtrip_diff >= 1e-5:
        raise AssertionError(f"Reloaded deploy roundtrip diff={roundtrip_diff:.3e} >= 1e-5 for {out_path}")

    params_m, macs_g = profile_model_complexity(reloaded_deploy)
    return {
        "source": str(src_path),
        "deploy_path": str(out_path),
        "max_abs_diff": max_abs_diff,
        "roundtrip_diff": roundtrip_diff,
        "params_m": params_m,
        "macs_g": macs_g,
        "size_mb": out_path.stat().st_size / (1024.0 * 1024.0),
    }


def main() -> None:
    for src in V2D_CHECKPOINTS:
        info = export_deploy_checkpoint(src)
        print(
            f"[OK] {Path(info['deploy_path']).name}: "
            f"params={info['params_m']:.4f}M, macs={info['macs_g']:.4f}G, "
            f"size={info['size_mb']:.2f}MB, diff={info['roundtrip_diff']:.3e}"
        )


if __name__ == "__main__":
    main()
