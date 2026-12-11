from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name)
model.eval()

# Load MNIST image
dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

image, actual_label = dataset[0]

inputs = processor(images=image, return_tensors="pt")

with torch.inference_mode():

    vision_output = model.vision_model(pixel_values=inputs["pixel_values"])

    patches = vision_output.last_hidden_state[:, 1:, :]
    patches = patches.squeeze(0)

    patches = F.normalize(patches, p=2, dim=1)

    similarity_matrix = patches @ patches.T

    # Exclude each patch's similarity with itself
    similarity_without_diagonal = similarity_matrix.clone()
    similarity_without_diagonal.fill_diagonal_(0)

    # Calculate average similarity to the other 48 patches
    mean_similarity = similarity_without_diagonal.sum(dim=1) / 48

    # Calculate average pixel intensity for each image patch
    pixel_values = inputs["pixel_values"]

    pixel_patches = pixel_values.unfold(2, 32, 32).unfold(3, 32, 32)

    # Shape: [1, 3, 7, 7, 32, 32]
    patch_intensity = pixel_patches.mean(dim=(1, 4, 5)).squeeze(0)


# Convert to 7x7 spatial grids
similarity_grid = mean_similarity.reshape(7, 7).numpy()
intensity_grid = patch_intensity.numpy()

print("Actual digit:", actual_label)

print("\nMean patch similarity:")
print(mean_similarity.mean().item())

print("\nSpatial similarity grid:")
print(similarity_grid)

# Visualise the results
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original MNIST image")

im1 = axes[1].imshow(similarity_grid, cmap="viridis", vmin=0, vmax=1)
axes[1].set_title("Average patch similarity")
fig.colorbar(im1, ax=axes[1])

im2 = axes[2].imshow(intensity_grid, cmap="viridis")
axes[2].set_title("Average normalised pixel values")
fig.colorbar(im2, ax=axes[2])

for ax in axes:
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))

plt.tight_layout()
plt.show()
