import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cnn.compare_preprocessing import preprocess_baseline
from experiments.cnn.preprocessing_refined import preprocess_mnist_refined
from models.cnn import MNIST_CNN

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "test_images" / "digit_7_with_a_crossbar.jpg"
DEFAULT_CHECKPOINT_PATH = CHECKPOINTS_DIR / "mnist_cnn.pth"


def preprocess_image(image: Image.Image, method: str) -> tuple[Image.Image, torch.Tensor]:
    """Preprocess an external handwritten-digit image for MNIST_CNN inference."""
    if method == "mnist":
        out_pil, image_tensor, _ = preprocess_mnist_refined(
            image,
            bg_mode="p98",
            line_mode="row_p15",
            strip_border_bars=True,
            use_cc=True,
            min_rel_area=0.05,
            min_abs_area=3,
        )
        return out_pil, image_tensor

    if method == "baseline":
        return preprocess_baseline(image)

    raise ValueError(f"Unsupported preprocessing method: {method}")


def resolve_input_path(path: Path) -> Path:
    """Resolve CLI path from CWD first, falling back to repository root."""
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict a handwritten digit from an external image using the trained CNN."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Path to the input handwritten digit image (default: test_images/digit_7_with_a_crossbar.jpg).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to the trained CNN checkpoint (default: checkpoints/mnist_cnn.pth).",
    )
    parser.add_argument(
        "--preprocess",
        choices=("mnist", "baseline"),
        default="mnist",
        help=(
            "Preprocessing method: 'mnist' uses the validated e_row_p15 MNIST-aligned "
            "pipeline (default); 'baseline' uses the original invert + 28x28 resize."
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip displaying the matplotlib prediction figure.",
    )
    args = parser.parse_args()

    device = torch.device("cpu")
    image_path = resolve_input_path(args.image)
    checkpoint_path = resolve_input_path(args.checkpoint)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    # Load trained CNN
    model = MNIST_CNN().to(device)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.eval()

    # Load and preprocess image
    raw_image = Image.open(image_path).convert("L")
    preprocessed_image, image_tensor = preprocess_image(raw_image, args.preprocess)

    if tuple(image_tensor.shape) != (1, 1, 28, 28):
        raise ValueError(f"Unexpected model input shape: {tuple(image_tensor.shape)}")
    t_min = float(image_tensor.min().item())
    t_max = float(image_tensor.max().item())
    if not torch.isfinite(image_tensor).all() or t_min < 0.0 or t_max > 1.0:
        raise ValueError(f"Invalid model input tensor range: [{t_min}, {t_max}]")

    print("Image path:", image_path)
    print("Preprocessing method:", args.preprocess)
    print("Original image size:", raw_image.size)
    print("Model input shape:", image_tensor.shape)
    print(f"Model input range: [{t_min:.4f}, {t_max:.4f}]")

    # Predict
    with torch.inference_mode():
        logits = model(image_tensor.to(device))
        probabilities = F.softmax(logits, dim=1)
        predicted_digit = int(probabilities.argmax(dim=1).item())

    # Display results (softmax scores are uncalibrated model scores)
    print("\nPredicted digit:", predicted_digit)
    print("\nClass probabilities (uncalibrated softmax scores):")
    for digit, probability in enumerate(probabilities[0]):
        print(f"Digit {digit}: {probability.item() * 100:.2f}%")

    # Visualise input and prediction
    if not args.no_plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(preprocessed_image, cmap="gray", vmin=0, vmax=255)
        plt.title(f"Preprocessed ({args.preprocess})")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.bar(range(10), probabilities[0].cpu().numpy())
        plt.xticks(range(10))
        plt.xlabel("Digit")
        plt.ylabel("Softmax score")
        plt.title(f"Prediction: {predicted_digit}")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
