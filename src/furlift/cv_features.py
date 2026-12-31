"""Deterministic pixel-math computer vision features and 64-bit perceptual dHash.

Designed so Python (NumPy/PIL) and browser JavaScript (HTML5 Canvas ImageData)
compute identical feature vectors on a 128x128 RGB grid with < 1e-5 drift.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
from PIL import Image

CV_GRID_SIZE = 128

CV_FEATURE_NAMES: List[str] = [
    "luma_mean",
    "luma_std",
    "shadow_clip_ratio",
    "highlight_clip_ratio",
    "sat_mean",
    "sat_std",
    "warmth_rb_ratio",
    "laplacian_sharpness",
    "center_sharpness_ratio",
    "center_contrast_saliency",
    "edge_density",
    "bg_clutter_entropy",
    "border_uniformity_collage",
    "aspect_deviation",
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def extract_cv_features_from_rgb128(
    rgb128: np.ndarray,
    orig_width: int = CV_GRID_SIZE,
    orig_height: int = CV_GRID_SIZE,
) -> Dict[str, float]:
    """Extract 14 deterministic CV features from a (128, 128, 3) uint8 RGB array."""
    if rgb128.shape != (CV_GRID_SIZE, CV_GRID_SIZE, 3):
        raise ValueError(f"Expected (128, 128, 3) array, got {rgb128.shape}")

    arr = rgb128.astype(np.float64) / 255.0
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    # Rec. 709 relative luminance
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b

    luma_mean = float(np.mean(y))
    luma_std = float(np.std(y))
    shadow_clip_ratio = float(np.mean(y < 0.08))
    highlight_clip_ratio = float(np.mean(y > 0.94))

    # HSV saturation
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / (cmax + 1e-6)
    sat_mean = float(np.mean(sat))
    sat_std = float(np.std(sat))

    warmth_rb_ratio = _clamp((float(np.mean(r)) + 0.05) / (float(np.mean(b)) + 0.05), 0.4, 2.5)

    # 4-neighbor Laplacian on interior [1..126, 1..126]
    lap = (
        4.0 * y[1:-1, 1:-1]
        - y[:-2, 1:-1]
        - y[2:, 1:-1]
        - y[1:-1, :-2]
        - y[1:-1, 2:]
    )
    lap_var = float(np.var(lap))
    laplacian_sharpness = float(math.log1p(1000.0 * lap_var))

    # Center [32..96, 32..96] vs border mask on interior (indices 0..125 correspond to 1..126)
    n_int = CV_GRID_SIZE - 2
    yy, xx = np.ogrid[:n_int, :n_int]
    center_int = (yy >= 31) & (yy < 95) & (xx >= 31) & (xx < 95)
    center_lap_var = float(np.var(lap[center_int]))
    border_lap_var = float(np.var(lap[~center_int]))
    center_sharpness_ratio = _clamp((center_lap_var + 1e-5) / (border_lap_var + 1e-5), 0.1, 6.0)

    # Center vs border luminance saliency
    yy_full, xx_full = np.ogrid[:CV_GRID_SIZE, :CV_GRID_SIZE]
    center_full = (yy_full >= 32) & (yy_full < 96) & (xx_full >= 32) & (xx_full < 96)
    y_center = y[center_full]
    y_border = y[~center_full]
    center_contrast_saliency = float(
        abs(float(np.mean(y_center)) - float(np.mean(y_border)))
        + 0.5 * max(0.0, float(np.std(y_center)) - float(np.std(y_border)))
    )

    # Simple gradient magnitude on interior
    gx = np.abs(y[1:-1, 2:] - y[1:-1, :-2])
    gy = np.abs(y[2:, 1:-1] - y[:-2, 1:-1])
    grad = gx + gy
    edge_mask = grad > 0.16
    edge_density = float(np.mean(edge_mask))
    border_edge_density = float(np.mean(edge_mask[~center_int]))

    # 16-bin Shannon entropy of border luminance (explicit bin index to match JS exactly)
    bin_idx = np.clip((y_border * 16.0).astype(np.int64), 0, 15)
    counts = np.bincount(bin_idx, minlength=16).astype(np.float64)
    probs = counts / float(y_border.size)
    nz = probs[probs > 0.0]
    border_entropy = float(-np.sum(nz * np.log2(nz)))
    bg_clutter_entropy = float(border_entropy * border_edge_density)

    # Outer 6-pixel frame solid-white / solid-black ratio + center split seam (collage/screenshot detector)
    frame_mask = (
        (yy_full < 6)
        | (yy_full >= CV_GRID_SIZE - 6)
        | (xx_full < 6)
        | (xx_full >= CV_GRID_SIZE - 6)
    )
    y_frame = y[frame_mask]
    extreme_frame = float(np.mean((y_frame > 0.95) | (y_frame < 0.05)))
    v_seam = float(np.mean(np.abs(y[:, 64] - y[:, 63])))
    h_seam = float(np.mean(np.abs(y[64, :] - y[63, :])))
    neighbor_avg = float(np.mean(np.abs(y[:, 1:] - y[:, :-1]))) + 1e-4
    seam_ratio = _clamp((max(v_seam, h_seam) / neighbor_avg - 1.5) / 6.0, 0.0, 1.0)
    border_uniformity_collage = _clamp(0.65 * extreme_frame + 0.35 * seam_ratio, 0.0, 1.0)

    aspect_deviation = float(
        abs(math.log(max(1.0, float(orig_width)) / max(1.0, float(orig_height))))
    )

    return {
        "luma_mean": round(luma_mean, 6),
        "luma_std": round(luma_std, 6),
        "shadow_clip_ratio": round(shadow_clip_ratio, 6),
        "highlight_clip_ratio": round(highlight_clip_ratio, 6),
        "sat_mean": round(sat_mean, 6),
        "sat_std": round(sat_std, 6),
        "warmth_rb_ratio": round(warmth_rb_ratio, 6),
        "laplacian_sharpness": round(laplacian_sharpness, 6),
        "center_sharpness_ratio": round(center_sharpness_ratio, 6),
        "center_contrast_saliency": round(center_contrast_saliency, 6),
        "edge_density": round(edge_density, 6),
        "bg_clutter_entropy": round(bg_clutter_entropy, 6),
        "border_uniformity_collage": round(border_uniformity_collage, 6),
        "aspect_deviation": round(aspect_deviation, 6),
    }


def compute_dhash_from_rgb128(rgb128: np.ndarray) -> str:
    """Compute a 64-bit perceptual difference hash (16-char hex) via exact box pooling."""
    if rgb128.shape != (CV_GRID_SIZE, CV_GRID_SIZE, 3):
        raise ValueError(f"Expected (128, 128, 3) array, got {rgb128.shape}")

    arr = rgb128.astype(np.float64) / 255.0
    y = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]

    # Exact integer bin boundaries over 128x128 -> 8 rows x 9 cols (matches JS bit-for-bit)
    grid = np.zeros((8, 9), dtype=np.float64)
    for row in range(8):
        r0 = (row * CV_GRID_SIZE) // 8
        r1 = ((row + 1) * CV_GRID_SIZE) // 8
        for col in range(9):
            c0 = (col * CV_GRID_SIZE) // 9
            c1 = ((col + 1) * CV_GRID_SIZE) // 9
            grid[row, col] = float(np.mean(y[r0:r1, c0:c1]))

    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (1 if grid[row, col] > grid[row, col + 1] else 0)
    return f"{bits:016x}"


def dhash_hamming_distance(hex_a: str, hex_b: str) -> int:
    """Return Hamming distance (0..64) between two 16-hex-char 64-bit dHashes."""
    xor = int(hex_a, 16) ^ int(hex_b, 16)
    return bin(xor).count("1")


def load_rgb128_from_image(path_or_img: Union[str, Path, Image.Image]) -> Tuple[np.ndarray, int, int]:
    """Load an image file or PIL Image into a (128, 128, 3) uint8 RGB array + original dims."""
    if isinstance(path_or_img, Image.Image):
        img = path_or_img.convert("RGB")
    else:
        with Image.open(path_or_img) as opened:
            img = opened.convert("RGB")
    orig_w, orig_h = img.size
    resample = getattr(Image, "Resampling", Image).BILINEAR
    resized = img.resize((CV_GRID_SIZE, CV_GRID_SIZE), resample)
    return np.asarray(resized, dtype=np.uint8), orig_w, orig_h


def extract_cv_features_from_image(path_or_img: Union[str, Path, Image.Image]) -> Tuple[Dict[str, float], str]:
    """Extract both 14 CV features and 64-bit dHash from an image path or PIL Image."""
    rgb128, orig_w, orig_h = load_rgb128_from_image(path_or_img)
    return extract_cv_features_from_rgb128(rgb128, orig_w, orig_h), compute_dhash_from_rgb128(rgb128)


def synthesize_pet_photo_rgb128(
    rng: np.random.Generator,
    exposure: float,
    blur_sigma: float,
    clutter: float,
    warmth: float,
    subject_scale: float,
    collage_border: bool = False,
) -> np.ndarray:
    """Synthesize a realistic 128x128 benchmark pet portrait with controllable visual cues.

    Used ONLY when running local CI / benchmark calibration without the gated Kaggle JPG archive.
    """
    yy, xx = np.mgrid[0:CV_GRID_SIZE, 0:CV_GRID_SIZE].astype(np.float64)
    # Soft studio or shelter wall background
    bg_base = np.clip(0.32 + 0.35 * exposure, 0.08, 0.88)
    img = np.zeros((CV_GRID_SIZE, CV_GRID_SIZE, 3), dtype=np.float64)
    grad = (yy / CV_GRID_SIZE - 0.5) * 0.14
    img[:, :, 0] = bg_base * (1.0 + 0.10 * warmth) + grad
    img[:, :, 1] = bg_base + grad * 0.8
    img[:, :, 2] = bg_base * (1.0 - 0.10 * warmth) + grad * 0.6

    # Background shelter clutter (cage bars / tile noise)
    if clutter > 0.15:
        bar_period = float(rng.integers(10, 20))
        bars = (np.sin(2.0 * math.pi * xx / bar_period) > 0.72).astype(np.float64)
        noise = rng.normal(0.0, 0.14 * clutter, size=(CV_GRID_SIZE, CV_GRID_SIZE))
        for ch in range(3):
            img[:, :, ch] = img[:, :, ch] - 0.28 * clutter * bars + noise

    # Centered pet silhouette (head + ears + bright eye highlights + nose)
    cx = 64.0 + float(rng.uniform(-10.0, 10.0))
    cy = 62.0 + float(rng.uniform(-8.0, 8.0))
    rad = float(np.clip(24.0 + 20.0 * subject_scale, 18.0, 46.0))
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    coat_hue = rng.choice(["golden", "tabby", "dark", "cream"])
    coat_rgb = {
        "golden": (0.76, 0.54, 0.28),
        "tabby": (0.58, 0.49, 0.39),
        "dark": (0.20, 0.18, 0.17),
        "cream": (0.85, 0.79, 0.69),
    }[coat_hue]

    fur_texture = rng.normal(0.0, 0.055, size=(CV_GRID_SIZE, CV_GRID_SIZE))
    pet_mask = dist < rad
    for ch in range(3):
        tone = coat_rgb[ch] * (0.65 + 0.55 * exposure)
        img[:, :, ch] = np.where(pet_mask, tone + fur_texture, img[:, :, ch])

    # Crisp eyes & catchlights (strong signal for Pawpularity Eyes / Focus!)
    eye_offset_x = rad * 0.36
    eye_offset_y = rad * 0.18
    eye_r = max(2.5, rad * 0.14)
    for sign in (-1.0, 1.0):
        ex = cx + sign * eye_offset_x
        ey = cy - eye_offset_y
        ed = np.sqrt((xx - ex) ** 2 + (yy - ey) ** 2)
        for ch in range(3):
            img[:, :, ch] = np.where(ed < eye_r, 0.07, img[:, :, ch])
        # Catchlight
        cd = np.sqrt((xx - (ex - eye_r * 0.28)) ** 2 + (yy - (ey - eye_r * 0.28)) ** 2)
        for ch in range(3):
            img[:, :, ch] = np.where(cd < max(1.2, eye_r * 0.35), 0.96, img[:, :, ch])

    # Simple box blur if blur_sigma > 0
    passes = int(np.clip(round(blur_sigma * 2.5), 0, 5))
    for _ in range(passes):
        padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
        img = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 1:-1]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 9.0

    # Optional white collage frame + vertical divider
    if collage_border:
        img[:6, :, :] = 0.98
        img[-6:, :, :] = 0.98
        img[:, :6, :] = 0.98
        img[:, -6:, :] = 0.98
        img[:, 63:65, :] = 0.98

    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
