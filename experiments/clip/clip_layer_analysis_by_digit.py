from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from collections import defaultdict
from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name)
model.eval()

dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

# Group dataset indices by digit
class_indices = defaultdict(list)

for index, (_, label) in enumerate(dataset):
    class_indices[label].append(index)

# Select 10 reproducible random images per digit
generator = torch.Generator().manual_seed(42)

selected_indices = {}

for digit in range(10):

    candidates = class_indices[digit]

    order = torch.randperm(len(candidates), generator=generator)

    selected_indices[digit] = [candidates[i] for i in order[:10].tolist()]

# Store measurements separately for each digit
results = {digit: [[] for _ in range(13)] for digit in range(10)}

batch_size = 10

for digit in range(10):

    indices = selected_indices[digit]

    for start in range(0, len(indices), batch_size):

        batch_indices = indices[start : start + batch_size]

        images = [dataset[i][0] for i in batch_indices]

        inputs = processor(images=images, return_tensors="pt")

        with torch.inference_mode():

            output = model.vision_model(
                pixel_values=inputs["pixel_values"], output_hidden_states=True
            )

            for layer_index, hidden_state in enumerate(output.hidden_states):

                patches = hidden_state[:, 1:, :]

                patches = F.normalize(patches, p=2, dim=-1)

                similarity_matrix = patches @ patches.transpose(1, 2)

                mask = ~torch.eye(49, dtype=torch.bool)

                mean_similarity = similarity_matrix[:, mask].mean(dim=1)

                results[digit][layer_index].extend(mean_similarity.tolist())

    print(f"Completed digit {digit}")


# Calculate mean similarity for each digit and layer
digit_means = {}

print("\nLayer 5 and Layer 12 comparison:")

for digit in range(10):

    values = results[digit]

    means = [torch.tensor(layer_values).mean().item() for layer_values in values]

    digit_means[digit] = means

    print(
        f"Digit {digit}: " f"Layer 5 = {means[5]:.4f}, " f"Layer 12 = {means[12]:.4f}"
    )


# Plot all ten digit profiles
plt.figure(figsize=(12, 6))

for digit in range(10):

    plt.plot(range(13), digit_means[digit], marker="o", label=f"Digit {digit}")

plt.xlabel("Layer")
plt.ylabel("Mean pairwise patch cosine similarity")
plt.title("CLIP Representation Similarity by Digit Class")

plt.xticks(range(13))
plt.grid(True, alpha=0.3)
plt.legend(ncol=2)

plt.tight_layout()
plt.show()
