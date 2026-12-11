import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import MNIST_CNN

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "test_images" / "1.jpg"
DEFAULT_CHECKPOINT_PATH = CHECKPOINTS_DIR / "mnist_cnn.pth"

# ----------------------------------------
# 1. Configuration
# ----------------------------------------

parser = argparse.ArgumentParser(
    description="Predict a handwritten digit from an external image using the trained CNN."
)
parser.add_argument(
    "--image",
    type=Path,
    default=DEFAULT_IMAGE_PATH,
    help="Path to the input handwritten digit image (default: test_images/1.jpg).",
)
parser.add_argument(
    "--checkpoint",
    type=Path,
    default=DEFAULT_CHECKPOINT_PATH,
    help="Path to the trained CNN checkpoint (default: checkpoints/mnist_cnn.pth).",
)
parser.add_argument(
    "--no-plot",
    action="store_true",
    help="Skip displaying the matplotlib prediction figure.",
)
args = parser.parse_args()

DEVICE = torch.device("cpu")
IMAGE_PATH = args.image if args.image.is_absolute() else (PROJECT_ROOT / args.image if not args.image.exists() else args.image)
CHECKPOINT_PATH = (
    args.checkpoint
    if args.checkpoint.is_absolute()
    else (PROJECT_ROOT / args.checkpoint if not args.checkpoint.exists() else args.checkpoint)
)

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Input image not found: {IMAGE_PATH}")
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")

# ----------------------------------------
# 2. Load trained CNN
# ----------------------------------------

model = MNIST_CNN().to(DEVICE)

model.load_state_dict(
    torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
)

model.eval()

# ----------------------------------------
# 3. Load image
# ----------------------------------------

image = Image.open(IMAGE_PATH).convert("L")

print("Image path:", IMAGE_PATH)
print("Original image size:", image.size)

# ----------------------------------------
# 4. Preprocess image
# ----------------------------------------

# Convert white background / black ink
# into MNIST-style black background / white ink.

image = ImageOps.invert(image)

# Resize to MNIST dimensions
image = image.resize((28, 28), Image.Resampling.LANCZOS)

transform = transforms.ToTensor()

image_tensor = transform(image).unsqueeze(0)

print("Model input shape:", image_tensor.shape)

# ----------------------------------------
# 5. Predict
# ----------------------------------------

with torch.inference_mode():

    logits = model(image_tensor.to(DEVICE))

    probabilities = F.softmax(logits, dim=1)

    predicted_digit = probabilities.argmax(dim=1).item()

# ----------------------------------------
# 6. Display results
# ----------------------------------------

print("\nPredicted digit:", predicted_digit)

print("\nClass probabilities:")

for digit, probability in enumerate(probabilities[0]):

    print(f"Digit {digit}: {probability.item() * 100:.2f}%")

# ----------------------------------------
# 7. Visualise input and prediction
# ----------------------------------------

if not args.no_plot:
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Preprocessed image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.bar(range(10), probabilities[0].cpu().numpy())
    plt.xticks(range(10))
    plt.xlabel("Digit")
    plt.ylabel("Probability")
    plt.title(f"Prediction: {predicted_digit}")

    plt.tight_layout()
    plt.show()
