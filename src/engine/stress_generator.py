"""Deterministic conveyor stress test generators (Motion Blur and Specular Glare)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.datasets.transforms import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    load_grayscale_image,
    resolve_manifest_filepath,
)

_MOTION_BLUR_LENGTHS: tuple[int, int] = (7, 11)
_GLARE_AMPLITUDE: float = 0.35
_GLARE_SIGMA: float = 45.0


def _make_horizontal_motion_kernel(length: int) -> np.ndarray:
    """Create a normalized horizontal motion blur kernel of given pixel length."""
    if length < 1:
        raise ValueError(f"Motion blur kernel length must be >= 1, got {length}.")
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0 / float(length)
    return kernel


def apply_horizontal_motion_blur(gray_uint8: np.ndarray, length: int) -> np.ndarray:
    """Apply horizontal motion blur with BORDER_REFLECT_101 to prevent black borders."""
    kernel = _make_horizontal_motion_kernel(length)
    blurred = cv2.filter2D(
        gray_uint8,
        ddepth=-1,
        kernel=kernel,
        borderType=cv2.BORDER_REFLECT_101,
    )
    return np.ascontiguousarray(blurred, dtype=np.uint8)


def apply_gaussian_glare(
    gray_uint8: np.ndarray,
    rng: np.random.Generator,
    amplitude: float = _GLARE_AMPLITUDE,
    sigma: float = _GLARE_SIGMA,
) -> np.ndarray:
    """Add a 2D Gaussian specular glare hotspot onto a uint8 grayscale steel image."""
    height, width = gray_uint8.shape[:2]
    cx = float(rng.uniform(0.15 * width, 0.85 * width))
    cy = float(rng.uniform(0.15 * height, 0.85 * height))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    gaussian_mask = amplitude * np.exp(
        -(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * (float(sigma) ** 2)))
    )

    img_float = gray_uint8.astype(np.float32) / 255.0
    glared = np.clip(img_float + gaussian_mask, 0.0, 1.0)
    return np.ascontiguousarray(np.rint(glared * 255.0).astype(np.uint8))


def _save_png(image: np.ndarray, path: Path) -> None:
    """Write a lossless PNG image to disk, raising if encoding fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Failed to write stress test image to {path}")


def _parse_label_int(raw_label: object) -> int:
    """Convert manifest label value (class index or canonical name) into int in [0, 5]."""
    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label)
        if 0 <= idx < len(CLASS_NAMES):
            return idx
        raise ValueError(f"Label index out of range [0, {len(CLASS_NAMES) - 1}]: {idx}")

    text = str(raw_label).strip()
    if text in CLASS_TO_IDX:
        return CLASS_TO_IDX[text]
    if text.isdigit():
        idx = int(text)
        if 0 <= idx < len(CLASS_NAMES):
            return idx
    raise ValueError(f"Unknown defect label {raw_label!r}; expected one of {CLASS_NAMES}.")


def _load_clean_test_samples(
    test_neu_csv: str | Path,
) -> tuple[list[np.ndarray], list[int]]:
    """Load clean (224, 224) uint8 grayscale images and integer labels from a manifest CSV."""
    src_csv = Path(test_neu_csv)
    if not src_csv.is_file():
        raise FileNotFoundError(f"Source test manifest not found: {src_csv}")

    df = pd.read_csv(src_csv)
    if df.empty:
        raise ValueError(f"Source test manifest is empty: {src_csv}")
    if "filepath" not in df.columns or "label" not in df.columns:
        raise ValueError(
            f"Source manifest must include 'filepath' and 'label'; got {list(df.columns)}."
        )

    images: list[np.ndarray] = []
    labels: list[int] = []
    for row in df.to_dict(orient="records"):
        img_path = resolve_manifest_filepath(row["filepath"], manifest_dir=src_csv.parent)
        gray = load_grayscale_image(img_path, target_size=IMAGE_SIZE)
        images.append(np.ascontiguousarray(gray, dtype=np.uint8))
        labels.append(_parse_label_int(row["label"]))
    return images, labels


def make_progressive_blur_arrays(
    test_neu_csv: str | Path,
    lengths: Sequence[int] = (0, 3, 5, 7, 9, 11, 15),
) -> dict[int, tuple[list[np.ndarray], list[int]]]:
    """Generate in-memory progressive horizontal motion blur arrays keyed by blur kernel length."""
    length_list = [int(length) for length in lengths]
    if not length_list:
        raise ValueError("lengths must contain at least one blur kernel length.")
    if any(length < 0 for length in length_list):
        raise ValueError(f"All blur lengths must be >= 0, got {length_list}.")

    base_images, base_labels = _load_clean_test_samples(test_neu_csv)
    results: dict[int, tuple[list[np.ndarray], list[int]]] = {}
    for length in length_list:
        if length <= 1:
            blurred_list = [img.copy() for img in base_images]
        else:
            blurred_list = [
                apply_horizontal_motion_blur(img, length=length) for img in base_images
            ]
        results[length] = (blurred_list, list(base_labels))
    return results


def make_progressive_glare_arrays(
    test_neu_csv: str | Path,
    amplitudes: Sequence[float] = (0.0, 0.20, 0.35, 0.50),
    sigma: float = 45.0,
    seed: int = 42,
) -> dict[float, tuple[list[np.ndarray], list[int]]]:
    """Generate in-memory progressive specular glare arrays keyed by glare amplitude."""
    amp_list = [float(amp) for amp in amplitudes]
    if not amp_list:
        raise ValueError("amplitudes must contain at least one glare amplitude.")
    if any(amp < 0.0 for amp in amp_list):
        raise ValueError(f"All glare amplitudes must be >= 0.0, got {amp_list}.")
    sigma_val = float(sigma)
    if sigma_val <= 0.0:
        raise ValueError(f"Glare sigma must be > 0.0, got {sigma}.")

    base_images, base_labels = _load_clean_test_samples(test_neu_csv)
    results: dict[float, tuple[list[np.ndarray], list[int]]] = {}
    for amp in amp_list:
        if amp == 0.0:
            glared_list = [img.copy() for img in base_images]
        else:
            # Reset RNG per amplitude so hotspot coordinates remain identical across severities.
            rng = np.random.default_rng(seed)
            glared_list = [
                apply_gaussian_glare(img, rng=rng, amplitude=amp, sigma=sigma_val)
                for img in base_images
            ]
        results[amp] = (glared_list, list(base_labels))
    return results


def generate_stress_sets(
    test_neu_csv: str | Path,
    out_dir: str | Path,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate deterministic Motion Blur (7px, 11px, combined) and Specular Glare stress sets."""
    src_csv = Path(test_neu_csv)
    if not src_csv.is_file():
        raise FileNotFoundError(f"Source test manifest not found: {src_csv}")

    df = pd.read_csv(src_csv)
    if df.empty:
        raise ValueError(f"Source test manifest is empty: {src_csv}")
    if "filepath" not in df.columns or "label" not in df.columns:
        raise ValueError(
            f"Source manifest must include 'filepath' and 'label'; got {list(df.columns)}."
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    blur_dirs = {
        length: out_path / f"motion_blur_{length}px" for length in _MOTION_BLUR_LENGTHS
    }
    glare_dir = out_path / "glare"

    rng = np.random.default_rng(seed)
    blur_rows: dict[int, list[dict[str, object]]] = {length: [] for length in _MOTION_BLUR_LENGTHS}
    glare_rows: list[dict[str, object]] = []

    for idx, row in enumerate(df.to_dict(orient="records")):
        img_path = resolve_manifest_filepath(row["filepath"], manifest_dir=src_csv.parent)
        gray = load_grayscale_image(img_path, target_size=IMAGE_SIZE)
        stem_name = f"{idx:04d}_{img_path.stem}.png"

        base_meta = {k: v for k, v in row.items() if k != "filepath"}
        if "origin_id" not in base_meta:
            base_meta["origin_id"] = img_path.stem
        if "source" not in base_meta:
            base_meta["source"] = "neu_det"

        for length in _MOTION_BLUR_LENGTHS:
            blurred = apply_horizontal_motion_blur(gray, length=length)
            dst_img = blur_dirs[length] / stem_name
            _save_png(blurred, dst_img)
            blur_rows[length].append(
                {
                    "filepath": dst_img.as_posix(),
                    **base_meta,
                    "stress_type": f"motion_blur_{length}px",
                    "blur_length": length,
                }
            )

        glared = apply_gaussian_glare(
            gray,
            rng=rng,
            amplitude=_GLARE_AMPLITUDE,
            sigma=_GLARE_SIGMA,
        )
        dst_glare = glare_dir / stem_name
        _save_png(glared, dst_glare)
        glare_rows.append(
            {
                "filepath": dst_glare.as_posix(),
                **base_meta,
                "stress_type": "specular_glare",
                "glare_amplitude": _GLARE_AMPLITUDE,
                "glare_sigma": _GLARE_SIGMA,
            }
        )

    csv_paths: dict[str, Path] = {}
    combined_blur_frames: list[pd.DataFrame] = []
    for length in _MOTION_BLUR_LENGTHS:
        blur_df = pd.DataFrame(blur_rows[length])
        blur_csv = out_path / f"test_blur_{length}px.csv"
        blur_df.to_csv(blur_csv, index=False, encoding="utf-8")
        csv_paths[f"test_blur_{length}px"] = blur_csv
        combined_blur_frames.append(blur_df)

    combined_blur_csv = out_path / "test_blur.csv"
    pd.concat(combined_blur_frames, ignore_index=True).to_csv(
        combined_blur_csv, index=False, encoding="utf-8"
    )
    csv_paths["test_blur"] = combined_blur_csv

    glare_csv = out_path / "test_glare.csv"
    pd.DataFrame(glare_rows).to_csv(glare_csv, index=False, encoding="utf-8")
    csv_paths["test_glare"] = glare_csv

    return csv_paths
