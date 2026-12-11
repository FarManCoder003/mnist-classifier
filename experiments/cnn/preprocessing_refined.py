from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cnn.compare_preprocessing import strip_solid_border_bars
from experiments.cnn.preprocessing_cc import filter_connected_components


def otsu_threshold_fast(arr_u8: np.ndarray) -> int:
    """Vectorized global Otsu threshold over uint8 pixel intensities."""
    hist = np.bincount(arr_u8.ravel(), minlength=256).astype(np.float64)
    total = float(arr_u8.size)
    if total == 0.0:
        return 0

    bins = np.arange(256, dtype=np.float64)
    w_b = np.cumsum(hist)
    w_f = total - w_b
    sum_b = np.cumsum(hist * bins)
    sum_total = sum_b[-1]

    valid = (w_b > 0.0) & (w_f > 0.0)
    if not np.any(valid):
        return 0

    m_b = np.zeros(256, dtype=np.float64)
    m_f = np.zeros(256, dtype=np.float64)
    m_b[valid] = sum_b[valid] / w_b[valid]
    m_f[valid] = (sum_total - sum_b[valid]) / w_f[valid]

    between_var = np.full(256, -1.0, dtype=np.float64)
    between_var[valid] = w_b[valid] * w_f[valid] * (m_b[valid] - m_f[valid]) ** 2
    return int(np.argmax(between_var))


def morph_open_horiz_1d(arr: np.ndarray, kernel_len: int) -> np.ndarray:
    """1D grayscale horizontal morphological opening (erosion followed by dilation)."""
    _, width = arr.shape
    k = max(3, min(kernel_len, width))
    if k % 2 == 0:
        k -= 1
    r = k // 2

    padded = np.pad(arr, ((0, 0), (r, r)), mode="edge")
    eroded = np.lib.stride_tricks.sliding_window_view(padded, k, axis=1).min(axis=-1)
    padded_e = np.pad(eroded, ((0, 0), (r, r)), mode="edge")
    opened = np.lib.stride_tricks.sliding_window_view(padded_e, k, axis=1).max(axis=-1)
    return opened


def suppress_horizontal_lines(arr: np.ndarray, line_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Suppress full-width horizontal notebook lines while preserving digit crossbars.

    Returns (suppressed_array, detected_horizontal_structure).
    """
    if line_mode == "none" or arr.shape[1] < 32:
        return arr, np.zeros_like(arr)

    _, width = arr.shape
    if line_mode == "morph_tophat":
        k = max(15, int(round(0.85 * width)))
        detected = morph_open_horiz_1d(arr, k)
        suppressed = np.clip(arr - detected, 0.0, 255.0)
        return suppressed, detected

    if line_mode == "row_p15":
        row_bg = np.percentile(arr, 15, axis=1, keepdims=True)
        detected = np.broadcast_to(row_bg, arr.shape).copy()
        suppressed = np.clip(arr - row_bg, 0.0, 255.0)
        return suppressed, detected

    raise ValueError(f"Unknown line_mode: {line_mode}")


def estimate_background_floor(arr: np.ndarray, t_otsu: int, bg_mode: str) -> float:
    """Estimate background floor from pixels <= Otsu threshold (Experiment D)."""
    bg_vals = arr[arr <= t_otsu]
    if bg_vals.size == 0:
        return 0.0

    if bg_mode == "p98":
        return float(np.percentile(bg_vals, 98))
    if bg_mode == "median":
        return float(np.median(bg_vals))
    if bg_mode == "p75":
        return float(np.percentile(bg_vals, 75))
    if bg_mode == "adaptive_mad":
        med = float(np.median(bg_vals))
        mad = float(np.median(np.abs(bg_vals - med)))
        sigma = 1.4826 * mad
        return min(float(t_otsu), med + 2.5 * sigma)

    raise ValueError(f"Unknown bg_mode: {bg_mode}")


def preprocess_mnist_refined(
    image: Image.Image,
    bg_mode: str = "adaptive_mad",
    line_mode: str = "row_p15",
    strip_border_bars: bool = True,
    use_cc: bool = True,
    min_rel_area: float = 0.05,
    min_abs_area: int = 3,
    return_debug: bool = False,
) -> tuple[Image.Image, torch.Tensor, dict]:
    """Configurable refined MNIST-style preprocessing for Experiments D, E, and Combined."""
    arr = np.asarray(image.convert("L"), dtype=np.float32)

    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    border_median = float(np.median(border_pixels))
    inverted = border_median > 127.5
    if inverted:
        arr = 255.0 - arr

    inverted_arr = arr.copy() if return_debug else None
    suppressed, detected_lines = suppress_horizontal_lines(arr, line_mode)

    arr_u8 = np.clip(suppressed, 0.0, 255.0).astype(np.uint8)
    t_otsu = otsu_threshold_fast(arr_u8)

    bg_floor = estimate_background_floor(suppressed, t_otsu, bg_mode)
    fg_vals = suppressed[suppressed > t_otsu]
    fg_ceil = float(np.percentile(fg_vals, 98)) if fg_vals.size > 0 else 255.0
    if fg_ceil <= bg_floor:
        fg_ceil = max(float(suppressed.max()), bg_floor + 1.0)

    norm = np.clip((suppressed - bg_floor) / (fg_ceil - bg_floor), 0.0, 1.0)

    mask = norm > 0.15
    stripped_pixels = 0
    if strip_border_bars:
        stripped = strip_solid_border_bars(mask)
        if np.any(stripped):
            removed = mask & ~stripped
            stripped_pixels = int(removed.sum())
            if stripped_pixels > 0:
                norm = norm.copy()
                norm[removed] = 0.0
            mask = stripped

    cc_info = {
        "total_comps": 0,
        "kept_comps": 0,
        "removed_small": 0,
        "removed_rules": 0,
    }
    if use_cc and np.any(mask):
        filtered_mask, cc_info = filter_connected_components(
            mask,
            min_rel_area=min_rel_area,
            min_abs_area=min_abs_area,
            filter_horizontal_rules=True,
        )
        removed_cc = mask & ~filtered_mask
        if np.any(removed_cc):
            norm = norm.copy()
            norm[removed_cc] = 0.0
        mask = filtered_mask

    if not np.any(mask):
        mask = norm > 0.0

    if np.any(mask):
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = norm[y0:y1, x0:x1]
    else:
        y0, y1, x0, x1 = 0, suppressed.shape[0], 0, suppressed.shape[1]
        crop = norm

    crop_h, crop_w = crop.shape
    scale = 20.0 / max(crop_h, crop_w)
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))

    crop_pil = Image.fromarray(np.round(crop * 255.0).astype(np.uint8), mode="L")
    resized = (
        np.asarray(crop_pil.resize((new_w, new_h), Image.Resampling.LANCZOS), dtype=np.float32)
        / 255.0
    )

    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    if float(canvas.sum()) > 0.0:
        yy, xx = np.indices((28, 28))
        cy = float((yy * canvas).sum() / canvas.sum())
        cx = float((xx * canvas).sum() / canvas.sum())
        dy = int(round(13.5 - cy))
        dx = int(round(13.5 - cx))

        shifted = np.zeros_like(canvas)
        src_y0, src_y1 = max(0, -dy), min(28, 28 - dy)
        src_x0, src_x1 = max(0, -dx), min(28, 28 - dx)
        dst_y0, dst_y1 = max(0, dy), min(28, 28 + dy)
        dst_x0, dst_x1 = max(0, dx), min(28, 28 + dx)
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = canvas[src_y0:src_y1, src_x0:src_x1]
        canvas = shifted

    out_pil = Image.fromarray(np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    tensor = torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)

    metadata = {
        "bg_mode": bg_mode,
        "line_mode": line_mode,
        "inverted": inverted,
        "otsu_threshold": t_otsu,
        "bg_floor": bg_floor,
        "fg_ceil": fg_ceil,
        "bbox": (x0, y0, x1, y1),
        "resized_shape": (new_w, new_h),
        **cc_info,
    }
    if return_debug:
        metadata["inverted_arr"] = inverted_arr
        metadata["detected_lines"] = detected_lines
        metadata["suppressed_arr"] = suppressed

    return out_pil, tensor, metadata
