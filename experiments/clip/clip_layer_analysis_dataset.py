from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from collections import Counter
from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name)
model.eval()

dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

# Select 40 reproducible, randomly sampled images
generator = torch.Generator().manual_seed(42)

indices = torch.randperm(len(dataset), generator=generator)[:40].tolist()

labels = [dataset[i][1] for i in indices]

print("Images selected:", len(indices))
print("Digit distribution:", dict(Counter(labels)))

batch_size = 8
num_layers = 13

# Store similarity measurements for every image and layer
similarities = [[] for _ in range(num_layers)]

for start in range(0, len(indices), batch_size):

    batch_indices = indices[start : start + batch_size]

    images = [dataset[i][0] for i in batch_indices]

    inputs = processor(images=images, return_tensors="pt")

    with torch.inference_mode():

        output = model.vision_model(
            pixel_values=inputs["pixel_values"], output_hidden_states=True
        )

        for layer_index, hidden_state in enumerate(output.hidden_states):

            # Shape: [batch, 49, 768]
            patches = hidden_state[:, 1:, :]

            patches = F.normalize(patches, p=2, dim=-1)

            # Pairwise similarities for each image
            similarity_matrix = patches @ patches.transpose(1, 2)

            # Exclude self-similarity
            mask = ~torch.eye(49, dtype=torch.bool)

            # Mean of 49 * 48 non-diagonal similarities
            mean_similarity = similarity_matrix[:, mask].mean(dim=1)

            similarities[layer_index].extend(mean_similarity.tolist())

    print(
        f"Processed {min(start + batch_size, len(indices))}" f"/{len(indices)} images"
    )


# Calculate mean and standard deviation across images
means = []
stds = []

for layer_values in similarities:

    values = torch.tensor(layer_values)

    means.append(values.mean().item())
    stds.append(values.std().item())


print("\nDataset-level results:")

for index in range(num_layers):

    name = "Embedding output" if index == 0 else f"Transformer layer {index}"

    print(f"{name}: " f"mean={means[index]:.4f}, " f"std={stds[index]:.4f}")


# Plot mean similarity with standard deviation
plt.figure(figsize=(11, 5))

plt.errorbar(range(num_layers), means, yerr=stds, marker="o", capsize=4)

plt.xlabel("Layer")
plt.ylabel("Mean pairwise patch cosine similarity")
plt.title("CLIP Layer Similarity Across 40 MNIST Images")

plt.xticks(range(num_layers))
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
