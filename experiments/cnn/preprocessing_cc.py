import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cnn.compare_preprocessing import (
    CHECKPOINTS_DIR,
    IMAGE_EXTENSIONS,
    RESULTS_DIR,
    TEST_IMAGES_DIR,
    otsu_threshold,
    predict_probs,
    preprocess_mnist_style,
    strip_solid_border_bars,
)
from models.cnn import MNIST_CNN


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


def preprocess_mnist_style_cc(
    image: Image.Image,
    strip_border_bars: bool = True,
    min_rel_area: float = 0.05,
    min_abs_area: int = 3,
    filter_horizontal_rules: bool = True,
) -> tuple[Image.Image, torch.Tensor, dict]:
    """Experimental MNIST-style preprocessing extended with connected-component filtering."""
    arr = np.asarray(image.convert("L"), dtype=np.float32)

    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    border_median = float(np.median(border_pixels))
    inverted = border_median > 127.5
    if inverted:
        arr = 255.0 - arr

    arr_u8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    t_otsu = otsu_threshold(arr_u8)

    bg_vals = arr[arr <= t_otsu]
    fg_vals = arr[arr > t_otsu]
    bg_floor = float(np.percentile(bg_vals, 98)) if bg_vals.size > 0 else 0.0
    fg_ceil = float(np.percentile(fg_vals, 98)) if fg_vals.size > 0 else 255.0
    if fg_ceil <= bg_floor:
        fg_ceil = max(float(arr.max()), bg_floor + 1.0)

    norm = np.clip((arr - bg_floor) / (fg_ceil - bg_floor), 0.0, 1.0)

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
    if np.any(mask):
        filtered_mask, cc_info = filter_connected_components(
            mask,
            min_rel_area=min_rel_area,
            min_abs_area=min_abs_area,
            filter_horizontal_rules=filter_horizontal_rules,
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
        y0, y1, x0, x1 = 0, arr.shape[0], 0, arr.shape[1]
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
    out_border = np.concatenate([canvas[0, :], canvas[-1, :], canvas[:, 0], canvas[:, -1]])

    metadata = {
        "inverted": inverted,
        "border_median": border_median,
        "otsu_threshold": t_otsu,
        "bg_floor": bg_floor,
        "fg_ceil": fg_ceil,
        "stripped_pixels": stripped_pixels,
        "bbox": (x0, y0, x1, y1),
        "resized_shape": (new_w, new_h),
        "border_mean": float(out_border.mean()),
        "tensor_min": float(canvas.min()),
        "tensor_max": float(canvas.max()),
        "tensor_mean": float(canvas.mean()),
        **cc_info,
    }
    return out_pil, tensor, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment A: Compare MNIST-style preprocessing with and without connected-component filtering."
    )
    parser.add_argument("--images-dir", type=Path, default=TEST_IMAGES_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "mnist_cnn.pth")
    parser.add_argument("--save-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--min-rel-area", type=float, default=0.05)
    parser.add_argument("--min-abs-area", type=int, default=3)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images_dir = args.images_dir if args.images_dir.is_absolute() else PROJECT_ROOT / args.images_dir
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    save_dir = args.save_dir if args.save_dir.is_absolute() else PROJECT_ROOT / args.save_dir

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    device = torch.device("cpu")
    model = MNIST_CNN().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    preview_dir = save_dir / "preprocessed_28x28_cc"
    preview_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    records = []
    print(f"Experiment A: Connected-component filtering (min_rel_area={args.min_rel_area}, min_abs_area={args.min_abs_area})")
    print("Note: Softmax outputs are uncalibrated model scores, not calibrated probabilities.")
    print("=" * 78)

    for img_path in image_paths:
        orig_gray = Image.open(img_path).convert("L")

        m_pil, m_tensor, m_meta = preprocess_mnist_style(orig_gray, strip_border_bars=True)
        cc_pil, cc_tensor, cc_meta = preprocess_mnist_style_cc(
            orig_gray,
            strip_border_bars=True,
            min_rel_area=args.min_rel_area,
            min_abs_area=args.min_abs_area,
        )

        m_probs = predict_probs(model, m_tensor, device)
        cc_probs = predict_probs(model, cc_tensor, device)
        m_pred = int(np.argmax(m_probs))
        cc_pred = int(np.argmax(cc_probs))

        m_pil.save(preview_dir / f"mnist_style_{img_path.stem}.png")
        cc_pil.save(preview_dir / f"mnist_style_cc_{img_path.stem}.png")

        records.append(
            {
                "name": img_path.name,
                "orig": orig_gray,
                "m_pil": m_pil,
                "cc_pil": cc_pil,
                "m_probs": m_probs,
                "cc_probs": cc_probs,
                "m_pred": m_pred,
                "cc_pred": cc_pred,
            }
        )

        print(f"Image: {img_path.name} | Original size: {orig_gray.size}")
        print(
            f"  MNIST-style:      pred={m_pred} (softmax={m_probs[m_pred] * 100:6.2f}%) | "
            f"bbox={m_meta['bbox']}, resized={m_meta['resized_shape']}"
        )
        print(
            f"  MNIST-style + CC: pred={cc_pred} (softmax={cc_probs[cc_pred] * 100:6.2f}%) | "
            f"bbox={cc_meta['bbox']}, resized={cc_meta['resized_shape']} | "
            f"comps(total={cc_meta['total_comps']}, kept={cc_meta['kept_comps']}, "
            f"removed_small={cc_meta['removed_small']}, removed_rules={cc_meta['removed_rules']})"
        )
        print(f"  Prediction changed: {m_pred != cc_pred}")
        print("  Softmax distribution (%) [Digit: MNIST-style -> MNIST-style + CC]:")
        for digit in range(10):
            print(f"    {digit}: {m_probs[digit] * 100:6.2f}% -> {cc_probs[digit] * 100:6.2f}%")
        print("-" * 78)

    fig, axes = plt.subplots(len(records), 4, figsize=(15, 3.2 * len(records)))
    if len(records) == 1:
        axes = np.expand_dims(axes, axis=0)

    digits = np.arange(10)
    bar_w = 0.38

    for row, rec in enumerate(records):
        ax_orig, ax_m, ax_cc, ax_bar = axes[row]
        ax_orig.imshow(rec["orig"], cmap="gray")
        ax_orig.set_title(f"{rec['name']} ({rec['orig'].size[0]}x{rec['orig'].size[1]})")
        ax_orig.axis("off")

        ax_m.imshow(rec["m_pil"], cmap="gray", vmin=0, vmax=255)
        ax_m.set_title(f"MNIST-style\nPred: {rec['m_pred']} ({rec['m_probs'][rec['m_pred']] * 100:.2f}%)")
        ax_m.axis("off")

        ax_cc.imshow(rec["cc_pil"], cmap="gray", vmin=0, vmax=255)
        ax_cc.set_title(f"MNIST-style + CC\nPred: {rec['cc_pred']} ({rec['cc_probs'][rec['cc_pred']] * 100:.2f}%)")
        ax_cc.axis("off")

        ax_bar.bar(digits - bar_w / 2, rec["m_probs"] * 100, width=bar_w, label="MNIST-style")
        ax_bar.bar(digits + bar_w / 2, rec["cc_probs"] * 100, width=bar_w, label="MNIST-style + CC")
        ax_bar.set_xticks(digits)
        ax_bar.set_ylim(0, 105)
        ax_bar.set_xlabel("Digit")
        ax_bar.set_ylabel("Softmax (%)")
        ax_bar.set_title("Uncalibrated Softmax Scores")
        ax_bar.grid(axis="y", alpha=0.3)
        if row == 0:
            ax_bar.legend()

    plt.tight_layout()
    fig_path = save_dir / "experiment_a_cc_comparison.png"
    plt.savefig(fig_path, dpi=150)
    print(f"Saved Experiment A visual comparison: {fig_path}")
    print(f"Saved 28x28 previews: {preview_dir}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
