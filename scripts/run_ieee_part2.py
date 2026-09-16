"""Wave 2 sequential single-GPU 80-epoch runner for Part 2 (10 runs: Models 2, 3, and Table 3 ablations)."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.trainer import run_experiment
from src.evaluation.metrics import load_model_from_checkpoint

DEFAULT_CACHE_DIR = r"C:\Users\kien1\AppData\Local\Temp\steel_3ch_cache"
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


@dataclass(frozen=True)
class RunSpec:
    """Deterministic training specification for one Wave 2 Part 2 run."""

    index: int
    label: str
    model_name: str
    seed: int
    ca_stages: tuple[int, ...]
    use_multiscale: bool
    use_ca: bool
    checkpoint_tag: str | None


PART2_RUNS: tuple[RunSpec, ...] = (
    RunSpec(
        index=0,
        label="Model 2 CBAM-MobileNetV2 seed 42",
        model_name="cbam_mobilenetv2",
        seed=42,
        ca_stages=(),
        use_multiscale=False,
        use_ca=False,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=1,
        label="Model 2 CBAM-MobileNetV2 seed 123",
        model_name="cbam_mobilenetv2",
        seed=123,
        ca_stages=(),
        use_multiscale=False,
        use_ca=False,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=2,
        label="Model 2 CBAM-MobileNetV2 seed 2026",
        model_name="cbam_mobilenetv2",
        seed=2026,
        ca_stages=(),
        use_multiscale=False,
        use_ca=False,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=3,
        label="Model 3 CA-MS-MobileNetV2 seed 42",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(4, 5, 6),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=4,
        label="Model 3 CA-MS-MobileNetV2 seed 123",
        model_name="ca_ms_mobilenetv2",
        seed=123,
        ca_stages=(4, 5, 6),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=5,
        label="Model 3 CA-MS-MobileNetV2 seed 2026",
        model_name="ca_ms_mobilenetv2",
        seed=2026,
        ca_stages=(4, 5, 6),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag=None,
    ),
    RunSpec(
        index=6,
        label="Table 3 Ablation MS-only seed 42",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(4, 5, 6),
        use_multiscale=True,
        use_ca=False,
        checkpoint_tag="t3_ms_only",
    ),
    RunSpec(
        index=7,
        label="Table 3 Ablation CA-only seed 42",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(4, 5, 6),
        use_multiscale=False,
        use_ca=True,
        checkpoint_tag="t3_ca_only",
    ),
    RunSpec(
        index=8,
        label="Table 3 Ablation Stage 7 seed 42",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(7,),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag="t3_stage7",
    ),
    RunSpec(
        index=9,
        label="Table 3 Ablation Stage 2-7 seed 42",
        model_name="ca_ms_mobilenetv2",
        seed=42,
        ca_stages=(2, 3, 4, 5, 6, 7),
        use_multiscale=True,
        use_ca=True,
        checkpoint_tag="t3_stage2to7",
    ),
)


def expected_artifact_paths(spec: RunSpec, save_dir: Path) -> tuple[Path, Path]:
    """Return expected checkpoint .pth and history .json paths matching trainer naming."""
    prefix = f"{spec.checkpoint_tag}_" if spec.checkpoint_tag else ""
    stem = f"{prefix}{spec.model_name}_seed{spec.seed}"
    return save_dir / f"{stem}_best.pth", save_dir / f"{stem}_history.json"


def clear_cuda_memory() -> None:
    """Release Python references and clear CUDA allocator cache between GPU runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def load_base_config(config_path: Path) -> dict[str, Any]:
    """Load default YAML config, resolve manifest_dir, and enforce Wave 2 training settings."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected dict in {config_path}, got {type(cfg).__name__}")

    epochs = int(cfg.get("epochs", 0))
    patience = int(cfg.get("early_stopping_patience", -1))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    if epochs != EXPECTED_EPOCHS:
        raise ValueError(f"Expected epochs={EXPECTED_EPOCHS} in {config_path}, got {epochs}")
    if patience != 0:
        raise ValueError(f"Expected early_stopping_patience=0 in {config_path}, got {patience}")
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


def build_run_config(base_cfg: dict[str, Any], spec: RunSpec) -> dict[str, Any]:
    """Construct per-run training config dict for run_experiment."""
    run_cfg = copy.deepcopy(base_cfg)
    run_cfg.update(
        {
            "epochs": EXPECTED_EPOCHS,
            "early_stopping_patience": 0,
            "weight_decay": EXPECTED_WEIGHT_DECAY,
            "input_mode": "fusion_3ch",
            "use_enriched_train": True,
            "use_offline_aug": True,
            "checkpoint_tag": spec.checkpoint_tag,
        }
    )
    if spec.model_name == "ca_ms_mobilenetv2":
        run_cfg.update(
            {
                "ca_stages": list(spec.ca_stages),
                "use_multiscale": spec.use_multiscale,
                "use_ca": spec.use_ca,
            }
        )
    return run_cfg


def validate_history_payload(
    payload: dict[str, Any],
    spec: RunSpec,
    expected_epochs: int = EXPECTED_EPOCHS,
) -> int:
    """Validate history JSON schema, exact epoch count, and finite scalar/series values."""
    if payload.get("model_name") != spec.model_name:
        raise ValueError(
            f"History model_name mismatch: {payload.get('model_name')} != {spec.model_name}"
        )
    if int(payload.get("seed", -1)) != spec.seed:
        raise ValueError(f"History seed mismatch: {payload.get('seed')} != {spec.seed}")
    if payload.get("checkpoint_tag") != spec.checkpoint_tag:
        raise ValueError(
            f"History checkpoint_tag mismatch: {payload.get('checkpoint_tag')} != {spec.checkpoint_tag}"
        )

    best_epoch = int(payload.get("best_epoch", 0))
    if not (1 <= best_epoch <= expected_epochs):
        raise ValueError(
            f"Invalid best_epoch={best_epoch}; expected within [1, {expected_epochs}]."
        )

    for scalar_key in ("best_val_macro_f1", "best_val_loss", "best_val_acc"):
        val = float(payload.get(scalar_key, float("nan")))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite {scalar_key}={val} in history JSON.")

    for series_key in HISTORY_SERIES_KEYS:
        series = payload.get(series_key)
        if not isinstance(series, list) or len(series) != expected_epochs:
            actual_len = len(series) if isinstance(series, list) else type(series).__name__
            raise ValueError(
                f"History series '{series_key}' length mismatch: got {actual_len}, expected {expected_epochs}."
            )
        for epoch_idx, item in enumerate(series, start=1):
            num = float(item)
            if not math.isfinite(num):
                raise ValueError(
                    f"Non-finite value {num} in history['{series_key}'] at epoch {epoch_idx}."
                )

    return expected_epochs


def validate_run_outputs(
    spec: RunSpec,
    save_dir: Path,
    expected_epochs: int = EXPECTED_EPOCHS,
) -> dict[str, Any]:
    """Verify saved checkpoint Contract 4.3 schema, weights, CPU forward pass, and history JSON."""
    ckpt_path, history_path = expected_artifact_paths(spec, save_dir)
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise FileNotFoundError(f"Run {spec.index} missing or empty checkpoint: {ckpt_path}")
    if not history_path.is_file() or history_path.stat().st_size == 0:
        raise FileNotFoundError(f"Run {spec.index} missing or empty history: {history_path}")

    payload = json.loads(history_path.read_text(encoding="utf-8"))
    epochs_ran = validate_history_payload(payload, spec, expected_epochs=expected_epochs)

    model, ckpt = load_model_from_checkpoint(ckpt_path, device="cpu")
    try:
        missing = [k for k in REQUIRED_CKPT_KEYS if k not in ckpt]
        if missing:
            raise KeyError(f"Run {spec.index} missing Contract 4.3 keys: {missing}")
        if ckpt["input_mode"] != "fusion_3ch":
            raise ValueError(f"Run {spec.index} input_mode={ckpt['input_mode']} != fusion_3ch")
        if int(ckpt["seed"]) != spec.seed:
            raise ValueError(f"Run {spec.index} ckpt seed={ckpt['seed']} != {spec.seed}")
        if int(ckpt["best_epoch"]) != int(payload["best_epoch"]):
            raise ValueError(
                f"Run {spec.index} ckpt best_epoch={ckpt['best_epoch']} != history {payload['best_epoch']}"
            )
        if not math.isfinite(float(ckpt["val_macro_f1"])):
            raise ValueError(f"Run {spec.index} non-finite ckpt val_macro_f1={ckpt['val_macro_f1']}")

        if spec.model_name == "ca_ms_mobilenetv2":
            kwargs = dict(ckpt.get("model_kwargs") or {})
            if [int(s) for s in kwargs.get("ca_stages", [])] != list(spec.ca_stages):
                raise ValueError(
                    f"Run {spec.index} ca_stages mismatch: {kwargs.get('ca_stages')} != {list(spec.ca_stages)}"
                )
            if bool(kwargs.get("use_multiscale")) != spec.use_multiscale:
                raise ValueError(
                    f"Run {spec.index} use_multiscale mismatch: {kwargs.get('use_multiscale')} != {spec.use_multiscale}"
                )
            if bool(kwargs.get("use_ca")) != spec.use_ca:
                raise ValueError(
                    f"Run {spec.index} use_ca mismatch: {kwargs.get('use_ca')} != {spec.use_ca}"
                )

        for param_name, tensor in ckpt["model_state_dict"].items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Run {spec.index} non-finite weight in '{param_name}'")

        with torch.inference_mode():
            dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
            logits = model(dummy)
        if tuple(logits.shape) != (1, 6) or not torch.isfinite(logits).all():
            raise ValueError(
                f"Run {spec.index} invalid dummy forward output shape={tuple(logits.shape)}"
            )
    finally:
        del model, ckpt

    return {
        "idx": spec.index,
        "label": spec.label,
        "model_name": spec.model_name,
        "seed": spec.seed,
        "checkpoint_tag": spec.checkpoint_tag or "-",
        "epochs_ran": epochs_ran,
        "best_epoch": int(payload["best_epoch"]),
        "best_val_acc": float(payload["best_val_acc"]),
        "best_val_loss": float(payload["best_val_loss"]),
        "best_val_macro_f1": float(payload["best_val_macro_f1"]),
        "ckpt_size_mb": ckpt_path.stat().st_size / (1024.0 * 1024.0),
        "checkpoint_path": str(ckpt_path),
        "history_path": str(history_path),
    }


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    """Print an ASCII summary table of completed or verified Part 2 runs."""
    print("\n--- IEEE Wave 2 Part 2 Summary ---", flush=True)
    header = (
        f"{'Idx':>3}  {'Model':<17}  {'Seed':>4}  {'Tag':<12}  "
        f"{'Ep':>3}  {'BestEp':>6}  {'ValAcc':>7}  {'ValF1':>7}  {'ValLoss':>7}  {'MB':>5}"
    )
    print(header, flush=True)
    for row in summaries:
        print(
            f"{row['idx']:>3}  {row['model_name']:<17}  {row['seed']:>4}  {row['checkpoint_tag']:<12}  "
            f"{row['epochs_ran']:>3}  {row['best_epoch']:>6}  "
            f"{row['best_val_acc'] * 100.0:>6.2f}%  {row['best_val_macro_f1'] * 100.0:>6.2f}%  "
            f"{row['best_val_loss']:>7.4f}  {row['ckpt_size_mb']:>5.2f}",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for half-open [start, end) run slicing and artifact verification."""
    parser = argparse.ArgumentParser(
        description="Run Wave 2 Part 2 sequential 80-epoch GPU experiments over [start, end) in 0..10."
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Inclusive start run index in [0, 9] (default: 0).",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=len(PART2_RUNS),
        help=f"Exclusive end run index in [1, {len(PART2_RUNS)}] (default: {len(PART2_RUNS)}).",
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
        help="Directory to save checkpoints and history JSON files.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing checkpoints and 80-epoch histories in [start, end) without training.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute sequential single-GPU training runs or verify saved Part 2 artifacts."""
    args = parse_args(argv)
    total_runs = len(PART2_RUNS)
    if not (0 <= args.start < args.end <= total_runs):
        raise ValueError(
            f"Invalid half-open range --start {args.start} --end {args.end}; "
            f"expected 0 <= start < end <= {total_runs}."
        )

    if not os.environ.get("STEEL_CACHE_DIR", "").strip():
        os.environ["STEEL_CACHE_DIR"] = DEFAULT_CACHE_DIR

    save_dir = args.save_dir if args.save_dir.is_absolute() else (PROJECT_ROOT / args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        summaries = [
            validate_run_outputs(PART2_RUNS[idx], save_dir)
            for idx in range(args.start, args.end)
        ]
        print_summary_table(summaries)
        print(f"[PASS] Verified {len(summaries)} Part 2 run(s) cleanly.", flush=True)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Wave 2 Part 2 training but is unavailable.")

    base_cfg = load_base_config(args.config)
    device_name = torch.cuda.get_device_name(0)
    print(
        f"[START] Part 2 runs [{args.start}, {args.end}) on {device_name} | "
        f"STEEL_CACHE_DIR={os.environ['STEEL_CACHE_DIR']} | save_dir={save_dir}",
        flush=True,
    )

    summaries: list[dict[str, Any]] = []
    for idx in range(args.start, args.end):
        spec = PART2_RUNS[idx]
        run_cfg = build_run_config(base_cfg, spec)
        print(
            f"\n[RUN {idx}/{total_runs - 1}] {spec.label} | model={spec.model_name} seed={spec.seed} "
            f"ca_stages={list(spec.ca_stages)} use_ms={spec.use_multiscale} "
            f"use_ca={spec.use_ca} tag={spec.checkpoint_tag}",
            flush=True,
        )
        clear_cuda_memory()
        t0 = time.perf_counter()
        result = run_experiment(
            model_name=spec.model_name,
            seed=spec.seed,
            config=run_cfg,
            save_dir=str(save_dir),
        )
        elapsed_s = time.perf_counter() - t0
        del result
        clear_cuda_memory()

        summary = validate_run_outputs(spec, save_dir)
        summary["elapsed_s"] = round(elapsed_s, 1)
        summaries.append(summary)
        print(
            f"[OK {idx}/{total_runs - 1}] elapsed={elapsed_s:.1f}s "
            f"best_epoch={summary['best_epoch']}/{summary['epochs_ran']} "
            f"best_val_acc={summary['best_val_acc']:.4f} "
            f"best_val_f1={summary['best_val_macro_f1']:.4f} "
            f"best_val_loss={summary['best_val_loss']:.4f} "
            f"size={summary['ckpt_size_mb']:.2f}MB",
            flush=True,
        )

    print_summary_table(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
