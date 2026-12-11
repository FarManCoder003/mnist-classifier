from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

torch.manual_seed(42)

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name)
model.eval()

dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

# Randomly select 100 images from each digit
images_per_digit = 100
selected_indices = []

for digit in range(10):

    digit_indices = [i for i, (_, label) in enumerate(dataset) if label == digit]

    permutation = torch.randperm(len(digit_indices))[:images_per_digit]

    selected_indices.extend([digit_indices[i] for i in permutation.tolist()])

selected_images = []
selected_labels = []

for index in selected_indices:

    image, label = dataset[index]

    selected_images.append(image)
    selected_labels.append(label)

print("Total images:", len(selected_images))

# Extract CLIP embeddings in batches
all_embeddings = []

batch_size = 32

for start in range(0, len(selected_images), batch_size):

    batch_images = selected_images[start : start + batch_size]

    inputs = processor(images=batch_images, return_tensors="pt")

    with torch.inference_mode():

        output = model.get_image_features(**inputs)

        embeddings = output.pooler_output

        embeddings = F.normalize(embeddings, p=2, dim=1)

        all_embeddings.append(embeddings)

    print(
        f"Processed {min(start + batch_size, len(selected_images))}"
        f"/{len(selected_images)}"
    )

embeddings = torch.cat(all_embeddings, dim=0)
labels = torch.tensor(selected_labels)

print("\nEmbedding shape:", embeddings.shape)

# Calculate pairwise image similarities
similarity_matrix = embeddings @ embeddings.T

# Calculate average similarity for every digit pair
digit_matrix = torch.zeros(10, 10)

for digit_a in range(10):

    indices_a = torch.where(labels == digit_a)[0]

    for digit_b in range(10):

        indices_b = torch.where(labels == digit_b)[0]

        similarities = similarity_matrix[indices_a[:, None], indices_b[None, :]]

        if digit_a == digit_b:

            # Exclude each image's similarity with itself
            mask = ~torch.eye(len(indices_a), dtype=torch.bool)

            similarities = similarities[mask]

        digit_matrix[digit_a, digit_b] = similarities.mean()


print("\nDigit similarity matrix:")
print(digit_matrix)

# Calculate within-class and between-class averages
within_class = digit_matrix.diag().mean()

off_diagonal_mask = ~torch.eye(10, dtype=torch.bool)

between_class = digit_matrix[off_diagonal_mask].mean()

print("\nWithin-digit similarity:", within_class.item())
print("Between-digit similarity:", between_class.item())
print("Difference:", (within_class - between_class).item())

# Find most and least similar different-digit pairs
off_diagonal = digit_matrix.clone()
off_diagonal.fill_diagonal_(-float("inf"))

most_similar = torch.argmax(off_diagonal)
least_similar = torch.argmin(
    torch.where(torch.eye(10, dtype=torch.bool), float("inf"), digit_matrix)
)

most_a = (most_similar // 10).item()
most_b = (most_similar % 10).item()

least_a = (least_similar // 10).item()
least_b = (least_similar % 10).item()

print(
    f"\nMost similar different digits: "
    f"{most_a} and {most_b}: "
    f"{digit_matrix[most_a, most_b].item():.4f}"
)

print(
    f"Least similar different digits: "
    f"{least_a} and {least_b}: "
    f"{digit_matrix[least_a, least_b].item():.4f}"
)

# Visualise the matrix
plt.figure(figsize=(9, 7))

plt.imshow(digit_matrix.numpy(), cmap="viridis", vmin=0, vmax=1)

plt.colorbar(label="Mean cosine similarity")

plt.xticks(range(10))
plt.yticks(range(10))

plt.xlabel("Digit B")
plt.ylabel("Digit A")

plt.title("CLIP: Similarity Between MNIST Digit Classes")

for i in range(10):
    for j in range(10):

        plt.text(
            j, i, f"{digit_matrix[i, j]:.2f}", ha="center", va="center", color="white"
        )

plt.tight_layout()
plt.show()
