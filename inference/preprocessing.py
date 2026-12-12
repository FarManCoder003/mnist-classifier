from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageOps


class ImageValidationError(ValueError):
    """Raised when an input image is invalid or cannot be preprocessed."""


class EmptyImageError(ImageValidationError):
    """Raised when an image is blank, fully transparent, or lacks handwritten foreground."""


def to_grayscale_with_alpha_compositing(image: Image.Image) -> tuple[Image.Image, dict]:
    """Convert any PIL image to grayscale, compositing transparent images onto an opaque background.

    For RGBA, LA, and palette-based transparent images, inspects visible pixels
    (alpha > 16) to select an opaque background that preserves stroke contrast:
    white background (255) for dark/colored strokes (such as HTML5 canvas exports),
    or black background (0) for bright white strokes.
    """
    if not isinstance(image, Image.Image):
        raise ImageValidationError("Input must be a PIL.Image.Image instance.")
    if image.width <= 0 or image.height <= 0:
        raise ImageValidationError(f"Invalid image dimensions: {image.size}.")

    has_transparency = image.mode in ("RGBA", "LA", "RGBa", "La") or (
        image.mode in ("P", "L") and "transparency" in image.info
    )
    if not has_transparency:
        return image.convert("L"), {"had_alpha": False, "composited_bg": None}

    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    if int(alpha.max()) == 0:
        raise EmptyImageError("Image is fully transparent and contains no visible digit.")

    visible_mask = alpha > 16
    if not np.any(visible_mask):
        raise EmptyImageError("Image has no visible opaque strokes (alpha <= 16 everywhere).")

    rgb_luma = np.asarray(rgba.convert("L"), dtype=np.float32)
    mean_visible_luma = float(rgb_luma[visible_mask].mean())

    if mean_visible_luma > 192.0:
        bg_rgba = (0, 0, 0, 255)
        bg_label = "black"
    else:
        bg_rgba = (255, 255, 255, 255)
        bg_label = "white"

    background = Image.new("RGBA", rgba.size, bg_rgba)
    composited = Image.alpha_composite(background, rgba).convert("L")
    return composited, {"had_alpha": True, "composited_bg": bg_label}


def validate_non_empty_grayscale(
    arr: np.ndarray, min_dynamic_range: float = 10.0, min_std: float = 1.5
) -> None:
    """Reject completely uniform, blank white, or blank black images before preprocessing."""
    if arr.size == 0:
        raise EmptyImageError("Image contains zero pixels.")
    dynamic_range = float(arr.max() - arr.min())
    std = float(arr.std())
    if dynamic_range < min_dynamic_range or std < min_std:
        raise EmptyImageError(
            "Image appears blank or uniform with insufficient contrast to contain a handwritten digit."
        )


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


def suppress_horizontal_lines_row_p15(arr: np.ndarray) -> np.ndarray:
    """Suppress full-width horizontal notebook lines via row-wise 15th-percentile subtraction."""
    if arr.shape[1] < 32:
        return arr
    row_bg = np.percentile(arr, 15, axis=1, keepdims=True)
    return np.clip(arr - row_bg, 0.0, 255.0)


def strip_solid_border_bars(mask: np.ndarray, fill_ratio: float = 0.80) -> np.ndarray:
    """Remove contiguous full-width/full-height border bars flush against image edges."""
    cleaned = mask.copy()
    height, width = cleaned.shape

    for row in range(height):
        if cleaned[row, :].mean() >= fill_ratio:
            cleaned[row, :] = False
        else:
            break

    for row in range(height - 1, -1, -1):
        if cleaned[row, :].mean() >= fill_ratio:
            cleaned[row, :] = False
        else:
            break

    for col in range(width):
        if cleaned[:, col].mean() >= fill_ratio:
            cleaned[:, col] = False
        else:
            break

    for col in range(width - 1, -1, -1):
        if cleaned[:, col].mean() >= fill_ratio:
            cleaned[:, col] = False
        else:
            break

    return cleaned


def label_connected_components_8(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 8-connected foreground components using run-length Union-Find."""
    height, width = mask.shape
    parent: list[int] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    prev_runs: list[tuple[int, int, int]] = []
    row_runs: list[list[tuple[int, int, int]]] = []

    for y in range(height):
        row = mask[y]
        if not np.any(row):
            prev_runs = []
            row_runs.append([])
            continue

        padded = np.empty(width + 2, dtype=np.bool_)
        padded[0] = False
        padded[1:-1] = row
        padded[-1] = False
        diffs = np.diff(padded.view(np.int8))
        starts = np.nonzero(diffs == 1)[0]
        ends = np.nonzero(diffs == -1)[0] - 1

        cur_runs: list[tuple[int, int, int]] = []
        p_idx = 0
        n_prev = len(prev_runs)

        for start, end in zip(starts.tolist(), ends.tolist()):
            lbl: int | None = None
            while p_idx < n_prev and prev_runs[p_idx][1] < start - 1:
                p_idx += 1
            j = p_idx
            while j < n_prev and prev_runs[j][0] <= end + 1:
                prev_lbl = prev_runs[j][2]
                if lbl is None:
                    lbl = prev_lbl
                else:
                    union(lbl, prev_lbl)
                j += 1
            if lbl is None:
                lbl = len(parent)
                parent.append(lbl)
            cur_runs.append((start, end, lbl))

        prev_runs = cur_runs
        row_runs.append(cur_runs)

    root_map: dict[int, int] = {}
    labels = np.zeros((height, width), dtype=np.int32)
    for y, runs in enumerate(row_runs):
        for start, end, lbl in runs:
            root = find(lbl)
            cid = root_map.get(root)
            if cid is None:
                cid = len(root_map) + 1
                root_map[root] = cid
            labels[y, start : end + 1] = cid

    return labels, len(root_map)


def filter_connected_components(
    mask: np.ndarray,
    min_rel_area: float = 0.05,
    min_abs_area: int = 3,
    filter_horizontal_rules: bool = True,
) -> tuple[np.ndarray, dict]:
    """Filter small isolated noise components while preserving multi-stroke digits."""
    labels, num_comps = label_connected_components_8(mask)
    if num_comps <= 1:
        return mask, {
            "total_comps": num_comps,
            "kept_comps": num_comps,
            "removed_small": 0,
            "removed_rules": 0,
        }

    height, width = mask.shape
    areas = np.bincount(labels.ravel())[1:]
    max_area = int(areas.max())
    area_thresh = max(min_abs_area, int(np.ceil(min_rel_area * max_area)))

    keep_ids: list[int] = []
    removed_small = 0
    removed_rules = 0

    for cid in range(1, num_comps + 1):
        area = int(areas[cid - 1])
        if area < area_thresh:
            removed_small += 1
            continue

        if filter_horizontal_rules:
            ys, xs = np.where(labels == cid)
            comp_h = int(ys.max() - ys.min() + 1)
            comp_w = int(xs.max() - xs.min() + 1)
            if (
                comp_w >= 0.75 * width
                and comp_h <= max(3, int(round(0.08 * height)))
                and (comp_w / max(comp_h, 1)) >= 8.0
            ):
                removed_rules += 1
                continue

        keep_ids.append(cid)

    if not keep_ids:
        keep_ids = [int(np.argmax(areas)) + 1]
        removed_small = max(0, num_comps - 1 - removed_rules)

    filtered = np.isin(labels, keep_ids)
    return filtered, {
        "total_comps": num_comps,
        "kept_comps": len(keep_ids),
        "removed_small": removed_small,
        "removed_rules": removed_rules,
    }


def preprocess_mnist(
    image: Image.Image,
    min_rel_area: float = 0.05,
    min_abs_area: int = 3,
) -> tuple[Image.Image, torch.Tensor, dict]:
    """Production MNIST-aligned preprocessing pipeline (validated e_row_p15).

    Stages:
    1. Alpha compositing (for RGBA/LA/transparent P images) and grayscale conversion.
    2. Empty/uniform image validation.
    3. Automatic background polarity detection via outer border median.
    4. Row-wise 15th-percentile horizontal baseline subtraction (row_p15).
    5. Otsu-guided p98 background suppression and p98 foreground contrast scaling.
    6. Solid border-bar stripping and 8-connected component filtering.
    7. Tight bounding-box cropping and aspect-ratio-preserving 20x20 LANCZOS resizing.
    8. Placement on a 28x28 black canvas with intensity center-of-mass alignment.
    """
    gray, alpha_meta = to_grayscale_with_alpha_compositing(image)
    arr = np.asarray(gray, dtype=np.float32)
    validate_non_empty_grayscale(arr)

    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    border_median = float(np.median(border_pixels))
    inverted = border_median > 127.5
    if inverted:
        arr = 255.0 - arr

    suppressed = suppress_horizontal_lines_row_p15(arr)
    if float(suppressed.max() - suppressed.min()) < 10.0:
        raise EmptyImageError(
            "No handwritten digit foreground detected after background line suppression."
        )

    arr_u8 = np.clip(suppressed, 0.0, 255.0).astype(np.uint8)
    t_otsu = otsu_threshold_fast(arr_u8)

    bg_vals = suppressed[suppressed <= t_otsu]
    fg_vals = suppressed[suppressed > t_otsu]
    bg_floor = float(np.percentile(bg_vals, 98)) if bg_vals.size > 0 else 0.0
    fg_ceil = float(np.percentile(fg_vals, 98)) if fg_vals.size > 0 else 255.0
    if fg_ceil <= bg_floor:
        fg_ceil = max(float(suppressed.max()), bg_floor + 1.0)

    norm = np.clip((suppressed - bg_floor) / (fg_ceil - bg_floor), 0.0, 1.0)

    mask = norm > 0.15
    stripped = strip_solid_border_bars(mask)
    if np.any(stripped):
        removed = mask & ~stripped
        if np.any(removed):
            norm = norm.copy()
            norm[removed] = 0.0
        mask = stripped

    cc_info = {
        "total_comps": 0,
        "kept_comps": 0,
        "removed_small": 0,
        "removed_rules": 0,
    }
    if np.any(mask):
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

    if not np.any(mask):
        raise EmptyImageError("No meaningful handwritten foreground detected after preprocessing.")

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = norm[y0:y1, x0:x1]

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

    canvas_sum = float(canvas.sum())
    if canvas_sum < 1.0:
        raise EmptyImageError("Preprocessed 28x28 canvas contains no visible foreground.")

    yy, xx = np.indices((28, 28))
    cy = float((yy * canvas).sum() / canvas_sum)
    cx = float((xx * canvas).sum() / canvas_sum)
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
        **alpha_meta,
        "inverted": inverted,
        "otsu_threshold": t_otsu,
        "bg_floor": bg_floor,
        "fg_ceil": fg_ceil,
        "bbox": (x0, y0, x1, y1),
        "resized_shape": (new_w, new_h),
        **cc_info,
    }
    return out_pil, tensor, metadata


def preprocess_baseline(image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    """Original baseline preprocessing: alpha compositing, invert, direct 28x28 LANCZOS resize."""
    gray, _ = to_grayscale_with_alpha_compositing(image)
    validate_non_empty_grayscale(np.asarray(gray, dtype=np.float32))
    inverted = ImageOps.invert(gray)
    resized = inverted.resize((28, 28), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return resized, tensor


def preprocess_image(image: Image.Image, method: str = "mnist") -> tuple[Image.Image, torch.Tensor]:
    """Dispatch production preprocessing for 'mnist' (e_row_p15) or 'baseline' mode."""
    if method == "mnist":
        out_pil, tensor, _ = preprocess_mnist(image)
        return out_pil, tensor
    if method == "baseline":
        return preprocess_baseline(image)
    raise ValueError(f"Unsupported preprocessing method: {method!r}. Expected 'mnist' or 'baseline'.")
