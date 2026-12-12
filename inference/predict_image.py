from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.preprocessing import (
    EmptyImageError,
    ImageValidationError,
    preprocess_image,
)
from models.cnn import MNIST_CNN

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "test_images" / "digit_7_with_a_crossbar.jpg"
DEFAULT_CHECKPOINT_PATH = CHECKPOINTS_DIR / "mnist_cnn.pth"


def resolve_input_path(path: Path) -> Path:
    """Resolve CLI path from CWD first, falling back to repository root."""
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def load_model(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    device: str | torch.device = "cpu",
) -> MNIST_CNN:
    """Load the trained MNIST_CNN model onto the target device in evaluation mode."""
    resolved_path = resolve_input_path(Path(checkpoint_path))
    if not resolved_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {resolved_path}")

    torch_device = torch.device(device)
    model = MNIST_CNN().to(torch_device)
    try:
        state_dict = torch.load(resolved_path, map_location=torch_device, weights_only=True)
    except TypeError:
        state_dict = torch.load(resolved_path, map_location=torch_device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def load_image(image_path: Path | str) -> Image.Image:
    """Open and eagerly validate an external image file from disk."""
    resolved_path = resolve_input_path(Path(image_path))
    if not resolved_path.exists():
        raise FileNotFoundError(f"Input image not found: {resolved_path}")

    try:
        with Image.open(resolved_path) as img:
            img.load()
            return img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(
            f"Unable to read valid image file '{resolved_path}': {exc}"
        ) from exc


def predict_pil_image(
    image: Image.Image,
    model: MNIST_CNN,
    method: str = "mnist",
    device: str | torch.device = "cpu",
) -> dict:
    """Preprocess a PIL image and run CNN inference, returning prediction and softmax scores."""
    preprocessed_image, image_tensor = preprocess_image(image, method=method)

    if tuple(image_tensor.shape) != (1, 1, 28, 28) or image_tensor.dtype != torch.float32:
        raise ValueError(
            f"Unexpected tensor shape/dtype: {tuple(image_tensor.shape)}, {image_tensor.dtype}"
        )
    t_min = float(image_tensor.min().item())
    t_max = float(image_tensor.max().item())
    if not torch.isfinite(image_tensor).all() or t_min < 0.0 or t_max > 1.0:
        raise ValueError(f"Invalid model input tensor range: [{t_min}, {t_max}]")

    torch_device = torch.device(device)
    with torch.inference_mode():
        logits = model(image_tensor.to(torch_device))
        probs_tensor = F.softmax(logits, dim=1)[0].cpu()

    probabilities = [float(p) for p in probs_tensor.tolist()]
    predicted_digit = int(probs_tensor.argmax().item())

    return {
        "predicted_digit": predicted_digit,
        "probabilities": probabilities,
        "top_score": probabilities[predicted_digit],
        "method": method,
        "preprocessed_image": preprocessed_image,
        "input_tensor": image_tensor,
    }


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

    try:
        device = torch.device("cpu")
        image_path = resolve_input_path(args.image)
        model = load_model(args.checkpoint, device=device)
        raw_image = load_image(image_path)
        result = predict_pil_image(raw_image, model, method=args.preprocess, device=device)
    except (FileNotFoundError, EmptyImageError, ImageValidationError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    image_tensor = result["input_tensor"]
    t_min = float(image_tensor.min().item())
    t_max = float(image_tensor.max().item())

    print("Image path:", image_path)
    print("Preprocessing method:", args.preprocess)
    print("Original image size:", raw_image.size)
    print("Model input shape:", image_tensor.shape)
    print(f"Model input range: [{t_min:.4f}, {t_max:.4f}]")

    print("\nPredicted digit:", result["predicted_digit"])
    print("\nClass probabilities (uncalibrated softmax scores):")
    for digit, probability in enumerate(result["probabilities"]):
        print(f"Digit {digit}: {probability * 100:.2f}%")

    if not args.no_plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(result["preprocessed_image"], cmap="gray", vmin=0, vmax=255)
        plt.title(f"Preprocessed ({args.preprocess})")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.bar(range(10), result["probabilities"])
        plt.xticks(range(10))
        plt.xlabel("Digit")
        plt.ylabel("Softmax score")
        plt.title(f"Prediction: {result['predicted_digit']}")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
