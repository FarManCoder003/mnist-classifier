from pathlib import Path
import sys

import torch
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.vit import VisionTransformer

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Configuration
device = torch.device("cpu")

# Load one MNIST image
test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
)

image, actual_label = test_dataset[0]
image = image.unsqueeze(0).to(device)


# Load trained model
model = VisionTransformer().to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_vit.pth", map_location=device, weights_only=True
    )
)

model.eval()


# Extract representations
with torch.no_grad():

    logits = model(image)

    before = model.patch_embeddings_before_encoder
    after = model.patch_embeddings_after_encoder

    prediction = torch.argmax(logits, dim=1).item()


# Remove batch dimension
before = before.squeeze(0)
after = after.squeeze(0)


# Compare representations
print("Actual digit:", actual_label)
print("Predicted digit:", prediction)

print("\nBefore encoder:", before.shape)
print("After encoder:", after.shape)

# Exclude CLS token for patch comparison
before_patches = before[1:]
after_patches = after[1:]

print("\nPatch representations:")
print("Before encoder:", before_patches.shape)
print("After encoder:", after_patches.shape)

# Calculate average absolute change
difference = torch.abs(after_patches - before_patches)

print("\nAverage absolute representation change:", difference.mean().item())

# Inspect CLS token
cls_representation = after[0]

print("\nCLS representation shape:", cls_representation.shape)
print("First 10 CLS values:")
print(cls_representation[:10])
