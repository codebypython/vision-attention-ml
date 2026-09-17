"""Domain preprocessing transforms, reflect augmentation, and dataset statistics."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES: list[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

IMAGE_SIZE: int = 224
VALID_INPUT_MODES: tuple[str, ...] = ("fusion_3ch", "gray_3ch", "clahe_3ch")
_CLAHE_CLIP_LIMIT: float = 2.0
_CLAHE_TILE_GRID: tuple[int, int] = (8, 8)


def _validate_input_mode(input_mode: str) -> None:
    """Validate that input_mode is one of the supported 3-channel representations."""
    if input_mode not in VALID_INPUT_MODES:
        raise ValueError(
            f"Unsupported input_mode {input_mode!r}. Expected one of {VALID_INPUT_MODES}."
        )


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Convert numeric image array to uint8 in [0, 255] without altering uint8 inputs."""
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        scaled = arr * 255.0 if (arr.min() >= 0.0 and arr.max() <= 1.0) else arr
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def ensure_gray_224_uint8(
    image: np.ndarray,
    target_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Normalize an image array to 2D (target_size, target_size) uint8 grayscale."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty numpy.ndarray.")

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0]
        elif channels == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported channel count {channels}; expected 1, 3, or 4.")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")

    gray_u8 = _to_uint8(gray)
    if gray_u8.shape != (target_size, target_size):
        gray_u8 = cv2.resize(
            gray_u8,
            (target_size, target_size),
            interpolation=cv2.INTER_LINEAR,
        )
    return np.ascontiguousarray(gray_u8, dtype=np.uint8)


def load_grayscale_image(
    path: str | Path,
    target_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Read an image from disk as a (target_size, target_size) uint8 grayscale array."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {img_path}")
    raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Failed to decode image file via OpenCV: {img_path}")
    return ensure_gray_224_uint8(raw, target_size=target_size)


def resolve_manifest_filepath(
    filepath: str | Path,
    manifest_dir: str | Path | None = None,
    root_dir: str | Path | None = None,
) -> Path:
    """Resolve an image filepath from a manifest against cwd, root_dir, or manifest ancestors."""
    candidate = Path(filepath)
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Manifest image does not exist: {candidate}")

    if candidate.is_file():
        return candidate

    search_bases: list[Path] = []
    if root_dir is not None:
        search_bases.append(Path(root_dir))
    if manifest_dir is not None:
        base = Path(manifest_dir).resolve()
        search_bases.extend([base, base.parent, base.parent.parent, base.parent.parent.parent])

    for base in search_bases:
        resolved = base / candidate
        if resolved.is_file():
            return resolved

    raise FileNotFoundError(f"Could not resolve manifest image filepath: {filepath}")


def apply_input_mode(
    gray_uint8: np.ndarray,
    input_mode: str = "fusion_3ch",
) -> np.ndarray:
    """Convert a grayscale image to a (224, 224, 3) uint8 representation for the given mode."""
    _validate_input_mode(input_mode)
    gray = ensure_gray_224_uint8(gray_uint8, target_size=IMAGE_SIZE)

    if input_mode == "gray_3ch":
        return np.stack([gray, gray, gray], axis=-1)

    clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILE_GRID)
    clahe_img = clahe.apply(gray)
    if input_mode == "clahe_3ch":
        return np.stack([clahe_img, clahe_img, clahe_img], axis=-1)

    # fusion_3ch: [C0: raw gray, C1: CLAHE local contrast, C2: bilateral-denoised Sobel magnitude]
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    gx = cv2.Sobel(denoised, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(denoised, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
    return np.stack([gray, clahe_img, sobel_mag], axis=-1)


def rotate_and_flip_reflect(
    gray_uint8: np.ndarray,
    angle: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
) -> np.ndarray:
    """Rotate and flip an image using BORDER_REFLECT_101 to avoid zero-padded corner artifacts."""
    if not isinstance(gray_uint8, np.ndarray) or gray_uint8.size == 0:
        raise ValueError("Input image must be a non-empty numpy.ndarray.")
    if gray_uint8.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got shape {gray_uint8.shape}.")

    out = _to_uint8(gray_uint8)
    if abs(float(angle)) > 1e-9:
        height, width = out.shape[:2]
        # Use (size - 1) / 2.0 so 90/180/270-degree rotations stay pixel-centered without drift.
        center = ((width - 1) / 2.0, (height - 1) / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        out = cv2.warpAffine(
            out,
            rot_mat,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    if flip_h and flip_v:
        out = cv2.flip(out, -1)
    elif flip_h:
        out = cv2.flip(out, 1)
    elif flip_v:
        out = cv2.flip(out, 0)

    return np.ascontiguousarray(out, dtype=np.uint8)


def compute_channel_stats(
    paths_or_arrays: Sequence[str | Path | np.ndarray] | np.ndarray,
    input_mode: str = "fusion_3ch",
    already_transformed: bool = False,
) -> dict[str, list[float]]:
    """Compute per-channel [0, 1] mean and std over train images for Normalize."""
    _validate_input_mode(input_mode)

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for item in paths_or_arrays:
        if isinstance(item, (str, Path)):
            img_3ch = apply_input_mode(load_grayscale_image(item), input_mode=input_mode)
        elif isinstance(item, np.ndarray):
            if already_transformed:
                if item.ndim != 3 or item.shape[2] != 3:
                    raise ValueError(
                        f"Pre-transformed array must have shape (H, W, 3), got {item.shape}."
                    )
                img_3ch = _to_uint8(item)
            else:
                img_3ch = apply_input_mode(item, input_mode=input_mode)
        else:
            raise TypeError(
                f"Expected file path or numpy.ndarray in paths_or_arrays, got {type(item).__name__}."
            )

        scaled = img_3ch.astype(np.float64) / 255.0
        channel_sum += scaled.sum(axis=(0, 1))
        channel_sq_sum += np.square(scaled).sum(axis=(0, 1))
        total_pixels += img_3ch.shape[0] * img_3ch.shape[1]

    if total_pixels == 0:
        raise ValueError("Cannot compute channel statistics from an empty collection.")

    mean = channel_sum / float(total_pixels)
    variance = np.maximum((channel_sq_sum / float(total_pixels)) - np.square(mean), 0.0)
    std = np.sqrt(variance)

    return {
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
    }
