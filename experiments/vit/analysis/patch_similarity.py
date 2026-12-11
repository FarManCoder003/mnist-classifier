from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.vit import VisionTransformer

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Configuration
device = torch.device("cpu")

# Load test image
test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
)

image, actual_label = test_dataset[0]
image_batch = image.unsqueeze(0).to(device)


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

    logits = model(image_batch)

    before = model.patch_embeddings_before_encoder[0, 1:]
    after = model.patch_embeddings_after_encoder[0, 1:]

    prediction = logits.argmax(dim=1).item()


# Calculate pairwise cosine similarities
before_normalised = F.normalize(before, p=2, dim=1)
after_normalised = F.normalize(after, p=2, dim=1)

similarity_before = before_normalised @ before_normalised.T
similarity_after = after_normalised @ after_normalised.T


# Print results
print("Actual digit:", actual_label)
print("Predicted digit:", prediction)

print("\nSimilarity matrix before encoder:")
print(similarity_before)

print("\nSimilarity matrix after encoder:")
print(similarity_after)

print("\nSimilarity matrix shapes:")
print(similarity_before.shape)
print(similarity_after.shape)


# Visualise results
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image.squeeze(), cmap="gray")
axes[0].set_title("Original Image")
axes[0].axis("off")

im1 = axes[1].imshow(similarity_before.numpy(), cmap="coolwarm", vmin=-1, vmax=1)
axes[1].set_title("Before Transformer")

im2 = axes[2].imshow(similarity_after.numpy(), cmap="coolwarm", vmin=-1, vmax=1)
axes[2].set_title("After Transformer")

fig.colorbar(im1, ax=axes[1], fraction=0.046)
fig.colorbar(im2, ax=axes[2], fraction=0.046)

plt.tight_layout()
plt.show()
