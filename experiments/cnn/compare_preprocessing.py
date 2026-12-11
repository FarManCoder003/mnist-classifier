import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import MNIST_CNN

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
TEST_IMAGES_DIR = PROJECT_ROOT / "test_images"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def preprocess_baseline(image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    """Reproduce the baseline preprocessing from inference/predict_image.py."""
    gray = image.convert("L")
    inverted = ImageOps.invert(gray)
    resized = inverted.resize((28, 28), Image.Resampling.LANCZOS)
    tensor = transforms.ToTensor()(resized).unsqueeze(0)
    return resized, tensor


def otsu_threshold(arr_u8: np.ndarray) -> int:
    """Compute a global Otsu threshold over uint8 pixel intensities."""
    hist, _ = np.histogram(arr_u8.ravel(), bins=256, range=(0, 256))
    total = arr_u8.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0.0
    max_var = -1.0
    thresh = 0

    for t in range(256):
        w_b += float(hist[t])
        if w_b == 0:
            continue
        w_f = float(total) - w_b
        if w_f == 0:
            break
        sum_b += float(t * hist[t])
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        between_var = w_b * w_f * (m_b - m_f) ** 2
        if between_var > max_var:
            max_var = between_var
            thresh = t

    return thresh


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


def preprocess_mnist_style(
    image: Image.Image, strip_border_bars: bool = True
) -> tuple[Image.Image, torch.Tensor, dict]:
    """Experimental MNIST-aligned preprocessing pipeline.

    Steps:
    1. Convert to grayscale.
    2. Detect background polarity from border pixels; invert only if background is bright.
    3. Suppress background haze and stretch foreground contrast using Otsu-guided percentiles.
    4. Detect foreground bounding box (optionally stripping solid edge banners) and crop tightly.
    5. Resize while preserving aspect ratio so the longest side fits within 20 pixels.
    6. Place on a 28x28 black canvas and shift to align intensity center of mass to (13.5, 13.5).
    """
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
    }
    return out_pil, tensor, metadata


def predict_probs(model: MNIST_CNN, tensor: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.inference_mode():
        logits = model(tensor.to(device))
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    return probs


def tensor_stats(tensor: torch.Tensor) -> dict:
    arr = tensor.squeeze().cpu().numpy()
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "border_mean": float(border.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline vs experimental MNIST-style CNN preprocessing on external images."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=TEST_IMAGES_DIR,
        help="Directory containing external handwritten digit images.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "mnist_cnn.pth",
        help="Path to trained MNIST_CNN weights.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory where comparison outputs and 28x28 previews are saved.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the matplotlib comparison figure interactively.",
    )
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images_dir = args.images_dir if args.images_dir.is_absolute() else PROJECT_ROOT / args.images_dir
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    save_dir = args.save_dir if args.save_dir.is_absolute() else PROJECT_ROOT / args.save_dir

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {images_dir}")

    device = torch.device("cpu")
    model = MNIST_CNN().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    preview_dir = save_dir / "preprocessed_28x28"
    preview_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    records = []

    print(f"Found {len(image_paths)} images in {images_dir}")
    print("=" * 72)

    for img_path in image_paths:
        orig_gray = Image.open(img_path).convert("L")

        base_pil, base_tensor = preprocess_baseline(orig_gray)
        exp_pil, exp_tensor, exp_meta = preprocess_mnist_style(orig_gray, strip_border_bars=True)
        _, no_strip_tensor, no_strip_meta = preprocess_mnist_style(orig_gray, strip_border_bars=False)

        base_probs = predict_probs(model, base_tensor, device)
        exp_probs = predict_probs(model, exp_tensor, device)
        no_strip_probs = predict_probs(model, no_strip_tensor, device)

        base_pred = int(np.argmax(base_probs))
        exp_pred = int(np.argmax(exp_probs))
        no_strip_pred = int(np.argmax(no_strip_probs))

        base_stats = tensor_stats(base_tensor)

        base_pil.save(preview_dir / f"baseline_{img_path.stem}.png")
        exp_pil.save(preview_dir / f"mnist_style_{img_path.stem}.png")

        records.append(
            {
                "name": img_path.name,
                "orig": orig_gray,
                "base_pil": base_pil,
                "exp_pil": exp_pil,
                "base_probs": base_probs,
                "exp_probs": exp_probs,
                "base_pred": base_pred,
                "exp_pred": exp_pred,
            }
        )

        changed = base_pred != exp_pred
        print(f"Image: {img_path.name} | Original size: {orig_gray.size}")
        print(
            f"  Baseline:    pred={base_pred} ({base_probs[base_pred] * 100:6.2f}%) | "
            f"stats(min={base_stats['min']:.3f}, max={base_stats['max']:.3f}, "
            f"mean={base_stats['mean']:.3f}, border={base_stats['border_mean']:.3f})"
        )
        print(
            f"  MNIST-style: pred={exp_pred} ({exp_probs[exp_pred] * 100:6.2f}%) | "
            f"stats(min={exp_meta['tensor_min']:.3f}, max={exp_meta['tensor_max']:.3f}, "
            f"mean={exp_meta['tensor_mean']:.3f}, border={exp_meta['border_mean']:.3f}) | "
            f"inverted={exp_meta['inverted']}, otsu={exp_meta['otsu_threshold']}, "
            f"bbox={exp_meta['bbox']}, resized={exp_meta['resized_shape']}, "
            f"stripped_px={exp_meta['stripped_pixels']}"
        )
        print(
            f"  Ablation (strip_border_bars=False): pred={no_strip_pred} "
            f"({no_strip_probs[no_strip_pred] * 100:6.2f}%), bbox={no_strip_meta['bbox']}"
        )
        print(f"  Prediction changed (Baseline vs MNIST-style): {changed}")
        print("  Probability distribution (%) [Digit: Baseline -> MNIST-style]:")
        for digit in range(10):
            print(
                f"    {digit}: {base_probs[digit] * 100:6.2f}% -> {exp_probs[digit] * 100:6.2f}%"
            )
        print("-" * 72)

    # Save 4-column visual comparison grid
    num_images = len(records)
    fig, axes = plt.subplots(num_images, 4, figsize=(15, 3.2 * num_images))
    if num_images == 1:
        axes = np.expand_dims(axes, axis=0)

    digits = np.arange(10)
    bar_w = 0.38

    for row, rec in enumerate(records):
        ax_orig, ax_base, ax_exp, ax_bar = axes[row]

        ax_orig.imshow(rec["orig"], cmap="gray")
        ax_orig.set_title(f"{rec['name']} ({rec['orig'].size[0]}x{rec['orig'].size[1]})")
        ax_orig.axis("off")

        ax_base.imshow(rec["base_pil"], cmap="gray", vmin=0, vmax=255)
        ax_base.set_title(
            f"Baseline 28x28\nPred: {rec['base_pred']} ({rec['base_probs'][rec['base_pred']] * 100:.2f}%)"
        )
        ax_base.axis("off")

        ax_exp.imshow(rec["exp_pil"], cmap="gray", vmin=0, vmax=255)
        ax_exp.set_title(
            f"MNIST-style 28x28\nPred: {rec['exp_pred']} ({rec['exp_probs'][rec['exp_pred']] * 100:.2f}%)"
        )
        ax_exp.axis("off")

        ax_bar.bar(digits - bar_w / 2, rec["base_probs"] * 100, width=bar_w, label="Baseline")
        ax_bar.bar(digits + bar_w / 2, rec["exp_probs"] * 100, width=bar_w, label="MNIST-style")
        ax_bar.set_xticks(digits)
        ax_bar.set_ylim(0, 105)
        ax_bar.set_xlabel("Digit")
        ax_bar.set_ylabel("Probability (%)")
        ax_bar.set_title("Class Probabilities")
        ax_bar.grid(axis="y", alpha=0.3)
        if row == 0:
            ax_bar.legend()

    plt.tight_layout()
    comparison_fig_path = save_dir / "preprocessing_comparison.png"
    plt.savefig(comparison_fig_path, dpi=150)
    print(f"Saved visual comparison figure: {comparison_fig_path}")
    print(f"Saved individual 28x28 previews in: {preview_dir}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)

    # Polarity invariance sanity check on MNIST test subset (if locally cached)
    mnist_raw = DATA_DIR / "MNIST" / "raw"
    if mnist_raw.exists():
        ds = datasets.MNIST(root=str(DATA_DIR), train=False, download=False, transform=None)
        sample_count = min(500, len(ds))
        correct_raw = 0
        correct_dark = 0
        correct_light = 0
        to_tensor = transforms.ToTensor()

        with torch.inference_mode():
            for idx in range(sample_count):
                img, label = ds[idx]
                t_raw = to_tensor(img).unsqueeze(0)
                _, t_dark, _ = preprocess_mnist_style(img, strip_border_bars=True)
                _, t_light, _ = preprocess_mnist_style(ImageOps.invert(img), strip_border_bars=True)

                correct_raw += int(model(t_raw).argmax(dim=1).item() == label)
                correct_dark += int(model(t_dark).argmax(dim=1).item() == label)
                correct_light += int(model(t_light).argmax(dim=1).item() == label)

        print(f"\nMNIST Polarity-Invariance Sanity Check (first {sample_count} test images):")
        print(f"  Raw MNIST tensor:            {correct_raw}/{sample_count} ({correct_raw / sample_count * 100:.2f}%)")
        print(f"  MNIST-style (dark-bg input): {correct_dark}/{sample_count} ({correct_dark / sample_count * 100:.2f}%)")
        print(f"  MNIST-style (light-bg input):{correct_light}/{sample_count} ({correct_light / sample_count * 100:.2f}%)")


if __name__ == "__main__":
    main()
