from pathlib import Path

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"

# Load MNIST test dataset
test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
)

# Select an image
image, label = test_dataset[0]

# Add batch dimension
image_batch = image.unsqueeze(0)

# Divide image into 7x7 patches
patch_extractor = torch.nn.Unfold(kernel_size=7, stride=7)

patches = patch_extractor(image_batch)

# Rearrange patches
patches = patches.transpose(1, 2)

print("Original image shape:", image_batch.shape)
print("Extracted patches shape:", patches.shape)

# Visualise original image
plt.figure(figsize=(4, 4))
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Original digit: {label}")
plt.axis("off")
plt.show()

# Visualise all 16 patches
fig, axes = plt.subplots(4, 4, figsize=(7, 7))

for i, ax in enumerate(axes.flat):
    patch = patches[0, i].reshape(7, 7)

    ax.imshow(patch, cmap="gray")
    ax.set_title(f"Patch {i + 1}")
    ax.axis("off")

plt.suptitle("MNIST Image Divided into 16 Patches")
plt.tight_layout()
plt.show()
