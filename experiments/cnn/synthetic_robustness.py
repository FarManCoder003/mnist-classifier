import argparse
import csv
import io
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cnn.compare_preprocessing import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    RESULTS_DIR,
    preprocess_baseline,
    preprocess_mnist_style,
)
from experiments.cnn.preprocessing_cc import preprocess_mnist_style_cc
from models.cnn import MNIST_CNN

METHODS = ("original_tensor", "baseline", "mnist_style", "mnist_style_cc")
CONDITIONS = (
    "native_mnist_dark",
    "inverted_mnist_light",
    "bright_bg_clean",
    "dark_bg_clean",
    "scale_variation",
    "translations",
    "added_whitespace",
    "notebook_lines",
    "reduced_contrast",
    "gaussian_noise",
    "jpeg_compression",
    "realistic_paper_combo",
)
EXTERNAL_CONDITIONS = CONDITIONS[2:]


def preprocess_original_tensor(image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    """Method 1: native grayscale tensor (resizing only if not already 28x28)."""
    gray = image.convert("L")
    if gray.size != (28, 28):
        gray = gray.resize((28, 28), Image.Resampling.LANCZOS)
    tensor = transforms.ToTensor()(gray).unsqueeze(0)
    return gray, tensor


def apply_method(method: str, image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    if method == "original_tensor":
        return preprocess_original_tensor(image)
    if method == "baseline":
        return preprocess_baseline(image)
    if method == "mnist_style":
        out_pil, tensor, _ = preprocess_mnist_style(image, strip_border_bars=True)
        return out_pil, tensor
    if method == "mnist_style_cc":
        out_pil, tensor, _ = preprocess_mnist_style_cc(image, strip_border_bars=True)
        return out_pil, tensor
    raise ValueError(f"Unknown method: {method}")


def render_on_canvas(
    digit_img: Image.Image,
    canvas_size: int = 112,
    bg_val: int = 255,
    ink_val: int = 0,
    scale_frac: float = 0.75,
    dx_frac: float = 0.0,
    dy_frac: float = 0.0,
) -> Image.Image:
    """Render a 28x28 white-on-black MNIST digit onto a controlled grayscale canvas without clipping."""
    alpha = np.asarray(digit_img.convert("L"), dtype=np.float32) / 255.0
    target_dim = max(8, int(round(canvas_size * scale_frac)))
    alpha_pil = Image.fromarray(np.round(alpha * 255.0).astype(np.uint8), mode="L").resize(
        (target_dim, target_dim), Image.Resampling.LANCZOS
    )
    alpha_scaled = np.asarray(alpha_pil, dtype=np.float32) / 255.0

    canvas = np.full((canvas_size, canvas_size), float(bg_val), dtype=np.float32)
    margin = 6
    max_offset = max(0, (canvas_size - target_dim) // 2 - margin)
    center_xy = (canvas_size - target_dim) // 2
    left = int(np.clip(round(center_xy + dx_frac * max_offset), margin, canvas_size - target_dim - margin))
    top = int(np.clip(round(center_xy + dy_frac * max_offset), margin, canvas_size - target_dim - margin))

    patch = canvas[top : top + target_dim, left : left + target_dim]
    canvas[top : top + target_dim, left : left + target_dim] = (
        alpha_scaled * float(ink_val) + (1.0 - alpha_scaled) * patch
    )
    return Image.fromarray(np.round(np.clip(canvas, 0.0, 255.0)).astype(np.uint8), mode="L")


def add_notebook_lines(img: Image.Image, line_val: int = 165, spacing: int = 22, thickness: int = 2) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for y in range(18, h, spacing):
        draw.line([(0, y), (w - 1, y)], fill=line_val, width=thickness)
    return out


def add_gaussian_noise(img: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    noisy = arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return Image.fromarray(np.round(np.clip(noisy, 0.0, 255.0)).astype(np.uint8), mode="L")


def apply_jpeg_compression(img: Image.Image, quality: int = 15) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("L")


def generate_condition_image(
    digit_img: Image.Image, condition: str, rng: np.random.Generator
) -> Image.Image:
    if condition == "native_mnist_dark":
        return digit_img.convert("L")
    if condition == "inverted_mnist_light":
        return ImageOps.invert(digit_img.convert("L"))
    if condition == "bright_bg_clean":
        return render_on_canvas(digit_img, bg_val=255, ink_val=0, scale_frac=0.75)
    if condition == "dark_bg_clean":
        return render_on_canvas(digit_img, bg_val=0, ink_val=255, scale_frac=0.75)
    if condition == "scale_variation":
        scale = float(rng.uniform(0.45, 0.90))
        return render_on_canvas(digit_img, bg_val=255, ink_val=0, scale_frac=scale)
    if condition == "translations":
        dx = float(rng.uniform(-1.0, 1.0))
        dy = float(rng.uniform(-1.0, 1.0))
        return render_on_canvas(digit_img, bg_val=255, ink_val=0, scale_frac=0.55, dx_frac=dx, dy_frac=dy)
    if condition == "added_whitespace":
        return render_on_canvas(digit_img, bg_val=255, ink_val=0, scale_frac=0.35)
    if condition == "notebook_lines":
        base = render_on_canvas(digit_img, bg_val=225, ink_val=50, scale_frac=0.65)
        return add_notebook_lines(base, line_val=165, spacing=22, thickness=2)
    if condition == "reduced_contrast":
        return render_on_canvas(digit_img, bg_val=215, ink_val=115, scale_frac=0.70)
    if condition == "gaussian_noise":
        base = render_on_canvas(digit_img, bg_val=235, ink_val=30, scale_frac=0.70)
        return add_gaussian_noise(base, sigma=15.0, rng=rng)
    if condition == "jpeg_compression":
        base = render_on_canvas(digit_img, bg_val=240, ink_val=20, scale_frac=0.70)
        return apply_jpeg_compression(base, quality=15)
    if condition == "realistic_paper_combo":
        dx = float(rng.uniform(-0.8, 0.8))
        dy = float(rng.uniform(-0.8, 0.8))
        base = render_on_canvas(digit_img, bg_val=220, ink_val=70, scale_frac=0.55, dx_frac=dx, dy_frac=dy)
        lined = add_notebook_lines(base, line_val=175, spacing=24, thickness=2)
        noisy = add_gaussian_noise(lined, sigma=8.0, rng=rng)
        return apply_jpeg_compression(noisy, quality=25)
    raise ValueError(f"Unknown condition: {condition}")


def sample_stratified_mnist(dataset: datasets.MNIST, per_digit: int, seed: int) -> list[tuple[int, Image.Image, int]]:
    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    selected: list[tuple[int, Image.Image, int]] = []
    for digit in range(10):
        idxs = np.where(targets == digit)[0]
        chosen = rng.choice(idxs, size=per_digit, replace=False)
        for idx in sorted(chosen.tolist()):
            img, label = dataset[idx]
            selected.append((idx, img, int(label)))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment B: Synthetic robustness evaluation across four preprocessing methods."
    )
    parser.add_argument("--per-digit", type=int, default=100, help="Stratified samples per digit (default: 100 -> 1000 total).")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed (default: 42).")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "mnist_cnn.pth")
    parser.add_argument("--save-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    save_dir = args.save_dir if args.save_dir.is_absolute() else PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = MNIST_CNN().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)
    samples = sample_stratified_mnist(dataset, per_digit=args.per_digit, seed=args.seed)
    labels_arr = np.array([lbl for _, _, lbl in samples], dtype=np.int64)
    total = len(samples)

    print(f"Experiment B: Synthetic Robustness Evaluation (N={total}, {args.per_digit}/digit, seed={args.seed})")
    print("=" * 88)

    results_acc: dict[str, dict[str, float]] = {cond: {} for cond in CONDITIONS}
    per_digit_acc: dict[str, dict[str, dict[int, float]]] = {
        cond: {m: {} for m in METHODS} for cond in CONDITIONS
    }
    csv_rows = []
    per_digit_rows = []

    sample_viz_idx = 0
    sample_viz_rows = []

    for cond_idx, condition in enumerate(CONDITIONS):
        cond_rng = np.random.default_rng(args.seed + (cond_idx + 1) * 1000)
        cond_images = [generate_condition_image(img, condition, cond_rng) for _, img, _ in samples]

        method_tensors: dict[str, list[torch.Tensor]] = {m: [] for m in METHODS}
        viz_entry = {"condition": condition, "orig": cond_images[sample_viz_idx]}

        for s_idx, cond_img in enumerate(cond_images):
            for method in METHODS:
                pil_28, tensor = apply_method(method, cond_img)
                method_tensors[method].append(tensor)
                if s_idx == sample_viz_idx:
                    viz_entry[method] = pil_28

        sample_viz_rows.append(viz_entry)

        with torch.inference_mode():
            for method in METHODS:
                batch = torch.cat(method_tensors[method], dim=0).to(device)
                preds = model(batch).argmax(dim=1).cpu().numpy()
                correct = int((preds == labels_arr).sum())
                acc = 100.0 * correct / total
                results_acc[condition][method] = acc
                csv_rows.append(
                    {
                        "condition": condition,
                        "method": method,
                        "correct": correct,
                        "total": total,
                        "accuracy_pct": f"{acc:.2f}",
                    }
                )

                for digit in range(10):
                    d_mask = labels_arr == digit
                    d_total = int(d_mask.sum())
                    d_correct = int((preds[d_mask] == digit).sum())
                    d_acc = 100.0 * d_correct / d_total
                    per_digit_acc[condition][method][digit] = d_acc
                    per_digit_rows.append(
                        {
                            "condition": condition,
                            "method": method,
                            "digit": digit,
                            "correct": d_correct,
                            "total": d_total,
                            "accuracy_pct": f"{d_acc:.2f}",
                        }
                    )

    # Diagnostic on native_mnist_dark: correlate mnist_style errors with elevated bg_floor
    native_bg_floor_errs = 0
    native_total_errs = 0
    with torch.inference_mode():
        for _, img, lbl in samples:
            _, t_m, meta = preprocess_mnist_style(img, strip_border_bars=True)
            pred_m = int(model(t_m).argmax(dim=1).item())
            if pred_m != lbl:
                native_total_errs += 1
                if meta["bg_floor"] > 20.0:
                    native_bg_floor_errs += 1

    # Print summary table
    header = f"{'Condition':<24} | {'Original':>10} | {'Baseline':>10} | {'MNIST-style':>11} | {'MNIST+CC':>10}"
    print(header)
    print("-" * len(header))
    for cond in CONDITIONS:
        row_vals = results_acc[cond]
        print(
            f"{cond:<24} | {row_vals['original_tensor']:>9.2f}% | {row_vals['baseline']:>9.2f}% | "
            f"{row_vals['mnist_style']:>10.2f}% | {row_vals['mnist_style_cc']:>9.2f}%"
        )

    print("-" * len(header))
    ext_means = {m: float(np.mean([results_acc[c][m] for c in EXTERNAL_CONDITIONS])) for m in METHODS}
    all_means = {m: float(np.mean([results_acc[c][m] for c in CONDITIONS])) for m in METHODS}
    print(
        f"{'Mean (10 ext. conds)':<24} | {ext_means['original_tensor']:>9.2f}% | {ext_means['baseline']:>9.2f}% | "
        f"{ext_means['mnist_style']:>10.2f}% | {ext_means['mnist_style_cc']:>9.2f}%"
    )
    print(
        f"{'Mean (all 12 conds)':<24} | {all_means['original_tensor']:>9.2f}% | {all_means['baseline']:>9.2f}% | "
        f"{all_means['mnist_style']:>10.2f}% | {all_means['mnist_style_cc']:>9.2f}%"
    )

    print("\nPer-digit macro-average accuracy (%) across the 10 external-style (112x112) conditions:")
    d_header = f"{'Digit':<6} | {'Original':>10} | {'Baseline':>10} | {'MNIST-style':>11} | {'MNIST+CC':>10}"
    print(d_header)
    print("-" * len(d_header))
    for digit in range(10):
        vals = {
            m: float(np.mean([per_digit_acc[c][m][digit] for c in EXTERNAL_CONDITIONS]))
            for m in METHODS
        }
        print(
            f"{digit:<6} | {vals['original_tensor']:>9.2f}% | {vals['baseline']:>9.2f}% | "
            f"{vals['mnist_style']:>10.2f}% | {vals['mnist_style_cc']:>9.2f}%"
        )

    print(
        f"\nNative MNIST diagnostic (mnist_style): {native_total_errs}/{total} errors; "
        f"{native_bg_floor_errs}/{native_total_errs} errors had bg_floor > 20.0 "
        f"(98th-percentile background clipping eroding low-intensity stroke edges)."
    )

    # Save CSVs
    overall_csv = save_dir / "synthetic_robustness_results.csv"
    with overall_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "method", "correct", "total", "accuracy_pct"])
        writer.writeheader()
        writer.writerows(csv_rows)

    per_digit_csv = save_dir / "synthetic_robustness_per_digit.csv"
    with per_digit_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "method", "digit", "correct", "total", "accuracy_pct"])
        writer.writeheader()
        writer.writerows(per_digit_rows)

    # Save accuracy grouped bar chart
    fig, ax = plt.subplots(figsize=(15, 6))
    x = np.arange(len(CONDITIONS))
    width = 0.2
    labels_pretty = {
        "original_tensor": "Original Tensor",
        "baseline": "Baseline (Invert+Resize)",
        "mnist_style": "MNIST-style",
        "mnist_style_cc": "MNIST-style + CC",
    }
    for i, method in enumerate(METHODS):
        vals = [results_acc[c][method] for c in CONDITIONS]
        ax.bar(x + (i - 1.5) * width, vals, width=width, label=labels_pretty[method])

    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Synthetic Robustness Comparison (N={total} MNIST Test Samples, Seed={args.seed})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    acc_fig = save_dir / "synthetic_robustness_accuracy.png"
    plt.savefig(acc_fig, dpi=150)
    if not args.show:
        plt.close(fig)

    # Save visual verification sample grid
    fig_s, axes_s = plt.subplots(len(sample_viz_rows), 5, figsize=(12, 2.1 * len(sample_viz_rows)))
    col_titles = ["Condition Input", "Original Tensor 28x28", "Baseline 28x28", "MNIST-style 28x28", "MNIST-style + CC 28x28"]
    for row_idx, entry in enumerate(sample_viz_rows):
        imgs_row = [
            entry["orig"],
            entry["original_tensor"],
            entry["baseline"],
            entry["mnist_style"],
            entry["mnist_style_cc"],
        ]
        for col_idx, im in enumerate(imgs_row):
            ax_cell = axes_s[row_idx, col_idx]
            ax_cell.imshow(im, cmap="gray", vmin=0, vmax=255)
            if row_idx == 0:
                ax_cell.set_title(col_titles[col_idx], fontsize=9)
            if col_idx == 0:
                ax_cell.set_ylabel(entry["condition"], fontsize=8, rotation=0, labelpad=65, va="center")
            ax_cell.set_xticks([])
            ax_cell.set_yticks([])

    plt.tight_layout()
    samples_fig = save_dir / "synthetic_robustness_samples.png"
    plt.savefig(samples_fig, dpi=140)
    if args.show:
        plt.show()
    else:
        plt.close(fig_s)

    print(f"\nSaved overall CSV: {overall_csv}")
    print(f"Saved per-digit CSV: {per_digit_csv}")
    print(f"Saved accuracy plot: {acc_fig}")
    print(f"Saved sample verification grid: {samples_fig}")


if __name__ == "__main__":
    main()
