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

dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

image, actual_label = dataset[0]

inputs = processor(images=image, return_tensors="pt")

with torch.inference_mode():

    vision_output = model.vision_model(pixel_values=inputs["pixel_values"])

    hidden_states = vision_output.last_hidden_state

    # Remove CLS token
    patches = hidden_states[:, 1:, :]

    # Remove batch dimension
    patches = patches.squeeze(0)

    # Normalise every patch representation
    patches = F.normalize(patches, p=2, dim=1)

    # Compare every patch with every other patch
    similarity_matrix = patches @ patches.T


print("Actual digit:", actual_label)
print("Patch representation shape:", patches.shape)
print("Similarity matrix shape:", similarity_matrix.shape)

print("\nSimilarity statistics:")

mask = ~torch.eye(49, dtype=torch.bool)

values = similarity_matrix[mask]

print("Minimum:", values.min().item())
print("Maximum:", values.max().item())
print("Mean:", values.mean().item())

print("\nSimilarity matrix:")
print(similarity_matrix)

# Visualise the complete similarity matrix
plt.figure(figsize=(9, 7))

plt.imshow(similarity_matrix.numpy(), cmap="viridis", vmin=-1, vmax=1)

plt.colorbar(label="Cosine similarity")

plt.title("CLIP Vision Encoder: Patch Similarity")
plt.xlabel("Patch index")
plt.ylabel("Patch index")

plt.tight_layout()
plt.show()
