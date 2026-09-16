"""Sequential single-GPU Wave 2 Part 1 training runner (12 full 80-epoch runs)."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("STEEL_CACHE_DIR", r"C:\Users\kien1\AppData\Local\Temp\steel_3ch_cache")

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.steel_dataset import build_dataloaders
from src.engine.trainer import run_experiment
from src.evaluation.metrics import load_model_from_checkpoint

SEEDS: tuple[int, ...] = (42, 123, 2026)
EXPECTED_EPOCHS = 80
EXPECTED_WEIGHT_DECAY = 0.0005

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

_PART1_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "label_prefix": "Table 1 Config A (NEU Raw Gray)",
        "model_name": "mobilenetv2",
        "use_enriched_train": False,
        "use_offline_aug": False,
        "input_mode": "gray_3ch",
        "checkpoint_tag": "t1_cfgA",
    },
    {
        "label_prefix": "Table 1 Config B (NEU Aug Gray)",
        "model_name": "mobilenetv2",
        "use_enriched_train": False,
        "use_offline_aug": True,
        "input_mode": "gray_3ch",
        "checkpoint_tag": "t1_cfgB",
    },
    {
        "label_prefix": "Table 1 Config C (Enriched Aug Gray)",
        "model_name": "mobilenetv2",
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "gray_3ch",
        "checkpoint_tag": "t1_cfgC",
    },
    {
        "label_prefix": "Table 1 Config D / Model 1 (Enriched Aug Fusion)",
        "model_name": "mobilenetv2",
        "use_enriched_train": True,
        "use_offline_aug": True,
        "input_mode": "fusion_3ch",
        "checkpoint_tag": None,
    },
)

PART1_RUNS: tuple[dict[str, Any], ...] = tuple(
    {
        "label": f"{cfg['label_prefix']} seed {seed}",
        "model_name": cfg["model_name"],
        "seed": seed,
        "use_enriched_train": cfg["use_enriched_train"],
        "use_offline_aug": cfg["use_offline_aug"],
        "input_mode": cfg["input_mode"],
        "checkpoint_tag": cfg["checkpoint_tag"],
    }
    for cfg in _PART1_CONFIGS
    for seed in SEEDS
)


def expected_artifact_paths(run_spec: dict[str, Any], save_dir: Path) -> tuple[Path, Path]:
    """Return expected checkpoint .pth and history .json paths matching trainer naming."""
    tag = run_spec.get("checkpoint_tag")
    prefix = f"{tag}_" if tag else ""
    stem = f"{prefix}{run_spec['model_name']}_seed{run_spec['seed']}"
    return save_dir / f"{stem}_best.pth", save_dir / f"{stem}_history.json"


def clear_cuda_memory() -> None:
    """Release Python references and empty CUDA allocator cache between runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def load_base_config(config_path: Path) -> dict[str, Any]:
    """Load YAML config, resolve manifest_dir, and enforce Wave 2 training settings."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected dict in {config_path}, got {type(cfg).__name__}")

    epochs = int(cfg.get("epochs", -1))
    patience = int(cfg.get("early_stopping_patience", -1))
    weight_decay = float(cfg.get("weight_decay", -1.0))
    if epochs != EXPECTED_EPOCHS:
        raise ValueError(f"Expected epochs={EXPECTED_EPOCHS} in {config_path}, got {epochs}")
    if patience != 0:
        raise ValueError(
            f"Expected early_stopping_patience=0 in {config_path}, got {patience}"
        )
    if abs(weight_decay - EXPECTED_WEIGHT_DECAY) > 1e-9:
        raise ValueError(
            f"Expected weight_decay={EXPECTED_WEIGHT_DECAY} in {config_path}, got {weight_decay}"
        )

    manifest_raw = cfg.get("manifest_dir", "data/processed/manifests")
    manifest_path = Path(str(manifest_raw))
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    cfg["manifest_dir"] = str(manifest_path)
    return cfg


def prewarm_cache(runs: tuple[dict[str, Any], ...], base_cfg: dict[str, Any]) -> None:
    """Pre-warm C: disk cache once per distinct (enriched, aug, input_mode) tuple."""
    seen: set[tuple[bool, bool, str]] = set()
    for spec in runs:
        key = (
            bool(spec["use_enriched_train"]),
            bool(spec["use_offline_aug"]),
            str(spec["input_mode"]),
        )
        if key in seen:
            continue
        seen.add(key)
        t0 = time.perf_counter()
        loaders, _ = build_dataloaders(
            manifest_dir=str(base_cfg["manifest_dir"]),
            batch_size=int(base_cfg.get("batch_size", 32)),
            num_workers=int(base_cfg.get("num_workers", 0)),
            input_mode=key[2],
            use_enriched_train=key[0],
            use_offline_aug=key[1],
            seed=int(spec["seed"]),
        )
        elapsed_s = time.perf_counter() - t0
        split_counts = {k: len(v.dataset) for k, v in loaders.items()}
        del loaders
        gc.collect()
        print(
            f"[WARM] enriched={key[0]} aug={key[1]} mode={key[2]} "
            f"splits={split_counts} elapsed={elapsed_s:.2f}s",
            flush=True,
        )


def validate_history_payload(
    payload: dict[str, Any],
    expected_spec: dict[str, Any],
    expected_epochs: int = EXPECTED_EPOCHS,
) -> int:
    """Validate history JSON fields, finite series values, and exact epoch count."""
    if payload.get("model_name") != expected_spec["model_name"]:
        raise ValueError(
            f"History model_name mismatch: {payload.get('model_name')} != {expected_spec['model_name']}"
        )
    if int(payload.get("seed", -1)) != int(expected_spec["seed"]):
        raise ValueError(f"History seed mismatch: {payload.get('seed')} != {expected_spec['seed']}")
    if payload.get("checkpoint_tag") != expected_spec["checkpoint_tag"]:
        raise ValueError(
            f"History checkpoint_tag mismatch: {payload.get('checkpoint_tag')} != "
            f"{expected_spec['checkpoint_tag']}"
        )

    best_epoch = int(payload.get("best_epoch", 0))
    if not (1 <= best_epoch <= expected_epochs):
        raise ValueError(
            f"Invalid best_epoch={best_epoch} (expected 1..{expected_epochs}) in history JSON."
        )

    for scalar_key in ("best_val_macro_f1", "best_val_loss", "best_val_acc"):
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

    epochs_ran = next(iter(lengths))
    if epochs_ran != expected_epochs:
        raise ValueError(
            f"Incomplete history: len(train_loss)={epochs_ran}, expected {expected_epochs}."
        )
    return epochs_ran


def validate_run_outputs(
    run_idx: int,
    run_spec: dict[str, Any],
    save_dir: Path,
    expected_epochs: int = EXPECTED_EPOCHS,
) -> dict[str, Any]:
    """Verify checkpoint schema, finite weights, dummy CPU forward pass, and 80-ep history."""
    ckpt_path, history_path = expected_artifact_paths(run_spec, save_dir)
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise FileNotFoundError(f"Run {run_idx} missing or empty checkpoint: {ckpt_path}")
    if not history_path.is_file() or history_path.stat().st_size == 0:
        raise FileNotFoundError(f"Run {run_idx} missing or empty history: {history_path}")

    payload = json.loads(history_path.read_text(encoding="utf-8"))
    epochs_ran = validate_history_payload(payload, run_spec, expected_epochs=expected_epochs)

    model, ckpt = load_model_from_checkpoint(ckpt_path, device="cpu")
    try:
        missing = [k for k in REQUIRED_CKPT_KEYS if k not in ckpt]
        if missing:
            raise KeyError(f"Run {run_idx} checkpoint missing Contract 4.3 keys: {missing}")
        if ckpt["model_name"] != run_spec["model_name"]:
            raise ValueError(
                f"Run {run_idx} model_name mismatch: {ckpt['model_name']} != {run_spec['model_name']}"
            )
        if int(ckpt["seed"]) != int(run_spec["seed"]):
            raise ValueError(
                f"Run {run_idx} seed mismatch: {ckpt['seed']} != {run_spec['seed']}"
            )
        if ckpt["input_mode"] != run_spec["input_mode"]:
            raise ValueError(
                f"Run {run_idx} input_mode mismatch: {ckpt['input_mode']} != {run_spec['input_mode']}"
            )
        if int(ckpt["best_epoch"]) != int(payload["best_epoch"]):
            raise ValueError(
                f"Run {run_idx} best_epoch mismatch: ckpt={ckpt['best_epoch']} vs hist={payload['best_epoch']}"
            )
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
        "best_val_loss": float(payload["best_val_loss"]),
        "best_val_acc": float(payload["best_val_acc"]),
        "best_val_macro_f1": float(payload["best_val_macro_f1"]),
        "ckpt_size_mb": ckpt_path.stat().st_size / (1024.0 * 1024.0),
        "checkpoint_path": str(ckpt_path),
        "history_path": str(history_path),
    }


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    """Print an ASCII summary table of completed or verified Part 1 runs."""
    print("\n--- Wave 2 Part 1 Summary ---", flush=True)
    header = (
        f"{'Idx':>3}  {'Tag':<8}  {'Seed':>4}  {'Mode':<10}  "
        f"{'Ep':>3}  {'BestEp':>6}  {'ValLoss':>7}  {'ValAcc':>7}  {'ValF1':>7}  {'MB':>5}"
    )
    print(header, flush=True)
    for row in summaries:
        print(
            f"{row['idx']:>3}  {row['checkpoint_tag']:<8}  {row['seed']:>4}  "
            f"{row['input_mode']:<10}  {row['epochs_ran']:>3}  {row['best_epoch']:>6}  "
            f"{row['best_val_loss']:>7.4f}  {row['best_val_acc'] * 100.0:>6.2f}%  "
            f"{row['best_val_macro_f1'] * 100.0:>6.2f}%  {row['ckpt_size_mb']:>5.2f}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for inclusive Part 1 run range, cache warm-up, and verification."""
    max_idx = len(PART1_RUNS) - 1
    parser = argparse.ArgumentParser(
        description=f"Run Wave 2 Part 1 sequential GPU experiments (indices 0..{max_idx} inclusive)."
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help=f"Inclusive start run index in [0, {max_idx}].",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=max_idx,
        help=f"Inclusive end run index in [0, {max_idx}].",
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
        "--warm-cache",
        action="store_true",
        help="Pre-warm C: disk cache for unique dataset configs in [--start, --end] before training.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing checkpoints and 80-epoch histories in [--start, --end] without training.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute sequential single-GPU training runs or validate saved artifacts."""
    args = parse_args()
    max_idx = len(PART1_RUNS) - 1
    if not (0 <= args.start <= args.end <= max_idx):
        raise ValueError(
            f"Invalid range --start {args.start} --end {args.end}; expected 0 <= start <= end <= {max_idx}."
        )

    save_dir = args.save_dir if args.save_dir.is_absolute() else (PROJECT_ROOT / args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = load_base_config(args.config)

    if args.verify_only:
        summaries = [
            validate_run_outputs(
                idx,
                PART1_RUNS[idx],
                save_dir,
                expected_epochs=int(base_cfg["epochs"]),
            )
            for idx in range(args.start, args.end + 1)
        ]
        print_summary_table(summaries)
        print(f"[PASS] Verified {len(summaries)} Part 1 run(s) cleanly.", flush=True)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Wave 2 Part 1 training but is unavailable.")

    cache_dir = os.environ.get("STEEL_CACHE_DIR", "")
    device_name = torch.cuda.get_device_name(0)
    print(
        f"[START] Wave 2 Part 1 runs {args.start}..{args.end} on {device_name} | "
        f"epochs={base_cfg['epochs']} patience={base_cfg['early_stopping_patience']} "
        f"wd={base_cfg['weight_decay']} | cache={cache_dir} | save_dir={save_dir}",
        flush=True,
    )

    if args.warm_cache:
        prewarm_cache(PART1_RUNS[args.start : args.end + 1], base_cfg)

    summaries: list[dict[str, Any]] = []
    for idx in range(args.start, args.end + 1):
        spec = PART1_RUNS[idx]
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
            f"\n[RUN {idx}/{max_idx}] {spec['label']} | model={spec['model_name']} "
            f"seed={spec['seed']} mode={spec['input_mode']} "
            f"enriched={spec['use_enriched_train']} aug={spec['use_offline_aug']} "
            f"tag={spec['checkpoint_tag']}",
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

        summary = validate_run_outputs(
            idx,
            spec,
            save_dir,
            expected_epochs=int(base_cfg["epochs"]),
        )
        summaries.append(summary)
        print(
            f"[OK {idx}/{max_idx}] elapsed={elapsed_s:.1f}s "
            f"best_epoch={summary['best_epoch']}/{summary['epochs_ran']} "
            f"best_val_f1={summary['best_val_macro_f1']:.4f} "
            f"best_val_loss={summary['best_val_loss']:.4f} "
            f"best_val_acc={summary['best_val_acc']:.4f} "
            f"size={summary['ckpt_size_mb']:.2f}MB",
            flush=True,
        )

    print_summary_table(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
