"""Sequential single-GPU Batch 1 training runner for Table 1 and Models 1-2 (runs 0..8)."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.trainer import run_experiment
from src.evaluation.metrics import load_model_from_checkpoint

REQUIRED_CKPT_KEYS: tuple[str, ...] = (
    "model_name",
    "model_kwargs",
    "input_mode",
    "norm_mean",
    "norm_std",
    "class_names",
    "seed",
    "best_epoch",
    "val_macro_f1",
    "model_state_dict",
)

HISTORY_SERIES_KEYS: tuple[str, ...] = (
    "train_loss",
    "val_loss",
    "train_acc",
    "val_acc",
    "val_f1",
    "lrs",
)

BATCH1_RUNS: tuple[dict[str, Any], ...] = (
    {
        "label": "Table 1 Config A (NEU Raw Gray)",
        "model_name": "mobilenetv2",
        "seed": 42,
        "use_enriched_train": False,
        "use_offline_aug": False,
        "input_mode": "gray_3ch",
        "checkpoint_tag": "t1_cfgA",
    },
    {
        "label": "Table 1 Config B (NEU Aug Gray)",
        "model_name": "mobilenetv2",
        "seed": 42,
        "use_enriched_train": False,
        "use_offline_aug": True,
        "input_mode": "gray_3ch",
        "checkpoint_tag": "t1_cfgB",
    },
    {
        "label": "Table 1 Config C (Enriched Aug Gray)",
        "model_name": "mobilenetv2",
        "seed": 42,
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "gray_3ch",
        "checkpoint_tag": "t1_cfgC",
    },
    {
        "label": "Model 1 Seed 42 (Table 1 Config D / Table 3 Row 1)",
        "model_name": "mobilenetv2",
        "seed": 42,
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "fusion_3ch",
        "checkpoint_tag": None,
    },
    {
        "label": "Model 1 Seed 123",
        "model_name": "mobilenetv2",
        "seed": 123,
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "fusion_3ch",
        "checkpoint_tag": None,
    },
    {
        "label": "Model 1 Seed 2026",
        "model_name": "mobilenetv2",
        "seed": 2026,
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "fusion_3ch",
        "checkpoint_tag": None,
    },
    {
        "label": "Model 2 Seed 42",
        "model_name": "cbam_mobilenetv2",
        "seed": 42,
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "fusion_3ch",
        "checkpoint_tag": None,
    },
    {
        "label": "Model 2 Seed 123",
        "model_name": "cbam_mobilenetv2",
        "seed": 123,
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "fusion_3ch",
        "checkpoint_tag": None,
    },
    {
        "label": "Model 2 Seed 2026",
        "model_name": "cbam_mobilenetv2",
        "seed": 2026,
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "fusion_3ch",
        "checkpoint_tag": None,
    },
)


def expected_artifact_paths(run_spec: dict[str, Any], save_dir: Path) -> tuple[Path, Path]:
    """Return expected checkpoint .pth and history .json paths matching trainer naming."""
    tag = run_spec.get("checkpoint_tag")
    prefix = f"{tag}_" if tag else ""
    stem = f"{prefix}{run_spec['model_name']}_seed{run_spec['seed']}"
    return save_dir / f"{stem}_best.pth", save_dir / f"{stem}_history.json"


def clear_cuda_memory() -> None:
    """Release Python object references and clear CUDA cache between sequential GPU runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def validate_history_payload(payload: dict[str, Any], expected_spec: dict[str, Any]) -> int:
    """Validate history JSON fields and verify all scalar/series values are finite."""
    if payload.get("model_name") != expected_spec["model_name"]:
        raise ValueError(
            f"History model_name mismatch: {payload.get('model_name')} != {expected_spec['model_name']}"
        )
    if int(payload.get("seed", -1)) != int(expected_spec["seed"]):
        raise ValueError(f"History seed mismatch: {payload.get('seed')} != {expected_spec['seed']}")

    best_epoch = int(payload.get("best_epoch", 0))
    if best_epoch <= 0:
        raise ValueError(f"Invalid best_epoch={best_epoch} in history JSON.")

    for scalar_key in ("best_val_macro_f1", "best_val_acc"):
        val = float(payload.get(scalar_key, float("nan")))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite {scalar_key}={val} detected in history JSON.")

    lengths: set[int] = set()
    for series_key in HISTORY_SERIES_KEYS:
        series = payload.get(series_key)
        if not isinstance(series, list) or not series:
            raise ValueError(f"History series '{series_key}' is missing or empty.")
        lengths.add(len(series))
        for epoch_idx, item in enumerate(series, start=1):
            num = float(item)
            if not math.isfinite(num):
                raise ValueError(
                    f"Non-finite value {num} in history['{series_key}'] at epoch {epoch_idx}."
                )

    if len(lengths) != 1:
        raise ValueError(f"Mismatched history series lengths: {sorted(lengths)}")

    return next(iter(lengths))


def validate_run_outputs(run_idx: int, run_spec: dict[str, Any], save_dir: Path) -> dict[str, Any]:
    """Verify checkpoint schema, finite weights, dummy CPU forward pass, and history JSON."""
    ckpt_path, history_path = expected_artifact_paths(run_spec, save_dir)
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise FileNotFoundError(f"Run {run_idx} missing or empty checkpoint: {ckpt_path}")
    if not history_path.is_file() or history_path.stat().st_size == 0:
        raise FileNotFoundError(f"Run {run_idx} missing or empty history: {history_path}")

    payload = json.loads(history_path.read_text(encoding="utf-8"))
    epochs_ran = validate_history_payload(payload, run_spec)

    model, ckpt = load_model_from_checkpoint(ckpt_path, device="cpu")
    try:
        missing = [k for k in REQUIRED_CKPT_KEYS if k not in ckpt]
        if missing:
            raise KeyError(f"Run {run_idx} checkpoint missing Contract 4.3 keys: {missing}")
        if ckpt["input_mode"] != run_spec["input_mode"]:
            raise ValueError(
                f"Run {run_idx} input_mode mismatch: {ckpt['input_mode']} != {run_spec['input_mode']}"
            )
        if int(ckpt["best_epoch"]) <= 0:
            raise ValueError(f"Run {run_idx} invalid ckpt best_epoch={ckpt['best_epoch']}")
        if not math.isfinite(float(ckpt["val_macro_f1"])):
            raise ValueError(f"Run {run_idx} non-finite ckpt val_macro_f1={ckpt['val_macro_f1']}")

        for param_name, tensor in ckpt["model_state_dict"].items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Run {run_idx} non-finite weight in '{param_name}'")

        with torch.inference_mode():
            dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
            logits = model(dummy)
        if tuple(logits.shape) != (1, 6) or not torch.isfinite(logits).all():
            raise ValueError(
                f"Run {run_idx} invalid dummy forward output shape={tuple(logits.shape)}"
            )
    finally:
        del model, ckpt

    return {
        "idx": run_idx,
        "label": run_spec["label"],
        "model_name": run_spec["model_name"],
        "seed": int(run_spec["seed"]),
        "checkpoint_tag": run_spec["checkpoint_tag"] or "-",
        "input_mode": run_spec["input_mode"],
        "epochs_ran": epochs_ran,
        "best_epoch": int(payload["best_epoch"]),
        "best_val_acc": float(payload["best_val_acc"]),
        "best_val_macro_f1": float(payload["best_val_macro_f1"]),
        "ckpt_size_mb": ckpt_path.stat().st_size / (1024.0 * 1024.0),
        "checkpoint_path": str(ckpt_path),
        "history_path": str(history_path),
    }


def load_base_config(config_path: Path) -> dict[str, Any]:
    """Load default YAML configuration and resolve manifest_dir relative to project root."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected dict in {config_path}, got {type(cfg).__name__}")

    manifest_raw = cfg.get("manifest_dir", "data/processed/manifests")
    manifest_path = Path(str(manifest_raw))
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    cfg["manifest_dir"] = str(manifest_path)
    return cfg


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    """Print an ASCII summary table of completed or verified runs."""
    print("\n--- Batch 1 Summary ---", flush=True)
    header = (
        f"{'Idx':>3}  {'Model':<16}  {'Seed':>4}  {'Tag':<8}  "
        f"{'Mode':<10}  {'Ep':>3}  {'BestEp':>6}  {'ValAcc':>7}  {'ValF1':>7}  {'MB':>5}"
    )
    print(header, flush=True)
    for row in summaries:
        print(
            f"{row['idx']:>3}  {row['model_name']:<16}  {row['seed']:>4}  {row['checkpoint_tag']:<8}  "
            f"{row['input_mode']:<10}  {row['epochs_ran']:>3}  {row['best_epoch']:>6}  "
            f"{row['best_val_acc'] * 100.0:>6.2f}%  {row['best_val_macro_f1'] * 100.0:>6.2f}%  "
            f"{row['ckpt_size_mb']:>5.2f}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for inclusive run range and verification mode."""
    parser = argparse.ArgumentParser(
        description="Run Batch 1 sequential GPU experiments (indices 0..8 inclusive)."
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Inclusive start run index in [0, 8].",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=len(BATCH1_RUNS) - 1,
        help="Inclusive end run index in [0, 8].",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints",
        help="Directory to store checkpoints and history JSON files.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing checkpoints and histories in [--start, --end] without training.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute sequential single-GPU training runs or validate saved artifacts."""
    args = parse_args()
    max_idx = len(BATCH1_RUNS) - 1
    if not (0 <= args.start <= args.end <= max_idx):
        raise ValueError(
            f"Invalid range --start {args.start} --end {args.end}; expected 0 <= start <= end <= {max_idx}."
        )

    save_dir = args.save_dir if args.save_dir.is_absolute() else (PROJECT_ROOT / args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        summaries = [
            validate_run_outputs(idx, BATCH1_RUNS[idx], save_dir)
            for idx in range(args.start, args.end + 1)
        ]
        print_summary_table(summaries)
        print(f"[PASS] Verified {len(summaries)} run(s) cleanly.", flush=True)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Batch 1 training but is unavailable.")

    base_cfg = load_base_config(args.config)
    device_name = torch.cuda.get_device_name(0)
    print(
        f"[START] Batch 1 runs {args.start}..{args.end} on {device_name} | save_dir={save_dir}",
        flush=True,
    )

    summaries: list[dict[str, Any]] = []
    for idx in range(args.start, args.end + 1):
        spec = BATCH1_RUNS[idx]
        run_cfg = copy.deepcopy(base_cfg)
        run_cfg.update(
            {
                "use_enriched_train": bool(spec["use_enriched_train"]),
                "use_offline_aug": bool(spec["use_offline_aug"]),
                "input_mode": str(spec["input_mode"]),
                "checkpoint_tag": spec["checkpoint_tag"],
            }
        )

        print(
            f"\n[RUN {idx}/8] {spec['label']} | model={spec['model_name']} seed={spec['seed']} "
            f"mode={spec['input_mode']} enriched={spec['use_enriched_train']} "
            f"aug={spec['use_offline_aug']} tag={spec['checkpoint_tag']}",
            flush=True,
        )
        clear_cuda_memory()
        t0 = time.perf_counter()
        result = run_experiment(
            model_name=str(spec["model_name"]),
            seed=int(spec["seed"]),
            config=run_cfg,
            save_dir=str(save_dir),
        )
        elapsed_s = time.perf_counter() - t0
        del result
        clear_cuda_memory()

        summary = validate_run_outputs(idx, spec, save_dir)
        summaries.append(summary)
        print(
            f"[OK {idx}/8] best_epoch={summary['best_epoch']}/{summary['epochs_ran']} "
            f"best_val_acc={summary['best_val_acc']:.4f} "
            f"best_val_f1={summary['best_val_macro_f1']:.4f} "
            f"size={summary['ckpt_size_mb']:.2f}MB elapsed={elapsed_s:.1f}s",
            flush=True,
        )

    print_summary_table(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
