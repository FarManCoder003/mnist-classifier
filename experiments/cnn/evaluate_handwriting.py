import argparse
import csv
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cnn.compare_preprocessing import (
    CHECKPOINTS_DIR,
    IMAGE_EXTENSIONS,
    RESULTS_DIR,
)
from experiments.cnn.synthetic_robustness import apply_method
from models.cnn import MNIST_CNN

AVAILABLE_METHODS = ("original_tensor", "baseline", "mnist_style", "mnist_style_cc")


def load_labelled_images(images_dir: Path, labels_csv: Path | None) -> list[tuple[Path, int, str]]:
    """Load (image_path, actual_label, display_name) from CSV, <digit>/ subfolders, or <digit>_* filenames."""
    records: list[tuple[Path, int, str]] = []

    if labels_csv is not None:
        csv_path = labels_csv if labels_csv.is_absolute() else PROJECT_ROOT / labels_csv
        if not csv_path.exists():
            raise FileNotFoundError(f"Labels CSV not found: {csv_path}")
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "filename" not in reader.fieldnames or "label" not in reader.fieldnames:
                raise ValueError("Labels CSV must contain 'filename' and 'label' columns.")
            for row in reader:
                rel_name = row["filename"].strip()
                label = int(row["label"].strip())
                if not 0 <= label <= 9:
                    raise ValueError(f"Label out of range 0-9 for {rel_name}: {label}")
                img_path = images_dir / rel_name
                if not img_path.exists():
                    raise FileNotFoundError(f"Image listed in CSV not found: {img_path}")
                records.append((img_path, label, rel_name))
        return sorted(records, key=lambda item: item[2])

    # Option 1: <images_dir>/<digit>/* subfolders
    digit_dirs = [
        d for d in images_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and 0 <= int(d.name) <= 9
    ]
    if digit_dirs:
        for d in sorted(digit_dirs, key=lambda item: int(item.name)):
            label = int(d.name)
            for img_path in sorted(d.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                    rel_name = str(img_path.relative_to(images_dir))
                    records.append((img_path, label, rel_name))
        if records:
            return records

    # Option 2: flat directory where filename starts with a digit (<digit>_* or <digit>.*)
    for img_path in sorted(images_dir.iterdir()):
        if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS):
            continue
        stem = img_path.stem
        if stem and stem[0].isdigit() and (len(stem) == 1 or not stem[1].isdigit()):
            label = int(stem[0])
            records.append((img_path, label, img_path.name))
        else:
            raise ValueError(
                f"Cannot infer digit label for '{img_path.name}'. "
                "Use --labels-csv, <digit>/ subfolders, or <digit>_* filenames."
            )

    if not records:
        raise FileNotFoundError(f"No labelled images found in {images_dir}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment C: Evaluate genuine handwritten digit images across preprocessing methods."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="Directory of clean handwritten digit images (subfolders 0-9/, <digit>_* filenames, or paired with --labels-csv).",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="Optional CSV with columns 'filename,label' mapping relative image paths to ground-truth digits 0-9.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "mnist_cnn.pth",
        help="Path to trained MNIST_CNN checkpoint (default: checkpoints/mnist_cnn.pth).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=AVAILABLE_METHODS,
        default=["baseline", "mnist_style", "mnist_style_cc"],
        help="Preprocessing methods to evaluate.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=RESULTS_DIR / "handwriting_eval_results.csv",
        help="Output CSV path for per-image predictions and softmax scores.",
    )
    parser.add_argument(
        "--save-grid",
        type=Path,
        default=None,
        help="Optional path to save a visual grid of evaluated images (highlighting errors).",
    )
    args = parser.parse_args()

    images_dir = args.images_dir if args.images_dir.is_absolute() else PROJECT_ROOT / args.images_dir
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    output_csv = args.output_csv if args.output_csv.is_absolute() else PROJECT_ROOT / args.output_csv

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    labelled_images = load_labelled_images(images_dir, args.labels_csv)

    device = torch.device("cpu")
    model = MNIST_CNN().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    csv_rows = []
    summary: dict[str, list[dict]] = {m: [] for m in args.methods}

    with torch.inference_mode():
        for img_path, actual_label, display_name in labelled_images:
            orig = Image.open(img_path).convert("L")
            for method in args.methods:
                _, tensor = apply_method(method, orig)
                logits = model(tensor.to(device))
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                order = np.argsort(probs)[::-1]
                pred_label = int(order[0])
                runner_up = int(order[1])
                top_score = float(probs[pred_label])
                runner_score = float(probs[runner_up])
                is_correct = pred_label == actual_label

                row = {
                    "filename": display_name,
                    "actual_label": actual_label,
                    "method": method,
                    "predicted_label": pred_label,
                    "is_correct": is_correct,
                    "top_softmax_score": f"{top_score:.6f}",
                    "runner_up_label": runner_up,
                    "runner_up_softmax_score": f"{runner_score:.6f}",
                }
                csv_rows.append(row)
                summary[method].append(
                    {
                        "filename": display_name,
                        "actual": actual_label,
                        "predicted": pred_label,
                        "correct": is_correct,
                        "top_score": top_score,
                        "orig": orig,
                    }
                )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "actual_label",
                "method",
                "predicted_label",
                "is_correct",
                "top_softmax_score",
                "runner_up_label",
                "runner_up_softmax_score",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Evaluated {len(labelled_images)} labelled handwritten images from: {images_dir}")
    print("Note: Softmax confidence scores are uncalibrated model scores, not calibrated probabilities.")
    print("      Use only clean, non-watermarked genuine handwriting as evaluation evidence.")
    print("=" * 78)

    for method in args.methods:
        entries = summary[method]
        correct_count = sum(1 for e in entries if e["correct"])
        total_count = len(entries)
        acc = 100.0 * correct_count / total_count
        print(f"Method: {method} -> Accuracy: {correct_count}/{total_count} ({acc:.2f}%)")

        present_digits = sorted({e["actual"] for e in entries})
        digit_parts = []
        for digit in present_digits:
            d_entries = [e for e in entries if e["actual"] == digit]
            d_ok = sum(1 for e in d_entries if e["correct"])
            digit_parts.append(f"{digit}: {d_ok}/{len(d_entries)}")
        print("  Per-digit: " + " | ".join(digit_parts))

        mistakes = [e for e in entries if not e["correct"]]
        if mistakes:
            print("  Incorrect predictions:")
            for err in mistakes:
                print(
                    f"    - {err['filename']}: actual={err['actual']}, "
                    f"predicted={err['predicted']}, softmax={err['top_score'] * 100:.2f}%"
                )
        else:
            print("  Incorrect predictions: None")
        print("-" * 78)

    print(f"Saved evaluation CSV: {output_csv}")

    if args.save_grid is not None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        grid_path = args.save_grid if args.save_grid.is_absolute() else PROJECT_ROOT / args.save_grid
        grid_path.parent.mkdir(parents=True, exist_ok=True)
        primary_method = args.methods[-1]
        entries = summary[primary_method][:25]
        cols = min(5, len(entries))
        rows = int(np.ceil(len(entries) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 2.8 * rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for idx, ax in enumerate(axes_flat):
            if idx < len(entries):
                e = entries[idx]
                ax.imshow(e["orig"], cmap="gray")
                status = "OK" if e["correct"] else "ERR"
                ax.set_title(
                    f"{e['filename']}\nA:{e['actual']} P:{e['predicted']} [{status}]",
                    fontsize=8,
                    color=("green" if e["correct"] else "red"),
                )
            ax.axis("off")
        plt.suptitle(f"Handwriting Evaluation ({primary_method})", fontsize=11)
        plt.tight_layout()
        plt.savefig(grid_path, dpi=140)
        plt.close(fig)
        print(f"Saved evaluation grid: {grid_path}")


if __name__ == "__main__":
    main()
