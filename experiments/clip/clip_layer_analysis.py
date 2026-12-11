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

    # Request hidden states from every layer
    vision_output = model.vision_model(
        pixel_values=inputs["pixel_values"], output_hidden_states=True
    )

    all_hidden_states = vision_output.hidden_states

    layer_mean_similarities = []

    for layer_index, hidden_state in enumerate(all_hidden_states):

        # Remove CLS token
        patches = hidden_state[:, 1:, :].squeeze(0)

        # Normalise patch representations
        patches = F.normalize(patches, p=2, dim=1)

        # Calculate pairwise similarity
        similarity_matrix = patches @ patches.T

        # Exclude diagonal
        mask = ~torch.eye(similarity_matrix.shape[0], dtype=torch.bool)

        mean_similarity = similarity_matrix[mask].mean()

        layer_mean_similarities.append(mean_similarity.item())


print("Actual digit:", actual_label)
print("Number of hidden-state outputs:", len(all_hidden_states))

print("\nLayer-wise mean patch similarity:")

for index, similarity in enumerate(layer_mean_similarities):

    if index == 0:
        name = "Embedding output"
    else:
        name = f"Transformer layer {index}"

    print(f"{name}: {similarity:.4f}")


# Plot representation similarity across layers
plt.figure(figsize=(10, 5))

plt.plot(range(len(layer_mean_similarities)), layer_mean_similarities, marker="o")

plt.xlabel("Layer")
plt.ylabel("Mean pairwise patch cosine similarity")
plt.title("CLIP: Patch Representation Similarity Across Layers")

plt.xticks(range(len(layer_mean_similarities)))
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
