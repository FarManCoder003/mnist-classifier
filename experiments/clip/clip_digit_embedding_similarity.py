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

# Select 20 images from each digit
images_per_digit = 20

selected_images = []
selected_labels = []

for digit in range(10):

    digit_indices = [i for i, (_, label) in enumerate(dataset) if label == digit][
        :images_per_digit
    ]

    for index in digit_indices:

        image, label = dataset[index]

        selected_images.append(image)
        selected_labels.append(label)


print("Total images:", len(selected_images))

all_embeddings = []

batch_size = 20

for start in range(0, len(selected_images), batch_size):

    batch_images = selected_images[start : start + batch_size]

    inputs = processor(images=batch_images, return_tensors="pt")

    with torch.inference_mode():

        output = model.get_image_features(**inputs)

        # Transformers v5 may return a structured output
        # rather than a Tensor.
        embeddings = output.pooler_output

        embeddings = F.normalize(embeddings, p=2, dim=1)

        all_embeddings.append(embeddings)


embeddings = torch.cat(all_embeddings, dim=0)

labels = torch.tensor(selected_labels)

print("Embedding shape:", embeddings.shape)

# Calculate cosine similarity between all images
similarity_matrix = embeddings @ embeddings.T

same_digit_similarities = []
different_digit_similarities = []

for i in range(len(labels)):

    for j in range(i + 1, len(labels)):

        similarity = similarity_matrix[i, j].item()

        if labels[i] == labels[j]:
            same_digit_similarities.append(similarity)
        else:
            different_digit_similarities.append(similarity)


same_mean = sum(same_digit_similarities) / len(same_digit_similarities)

different_mean = sum(different_digit_similarities) / len(different_digit_similarities)

print("\nSame-digit similarity:")
print(f"Mean: {same_mean:.4f}")

print("\nDifferent-digit similarity:")
print(f"Mean: {different_mean:.4f}")

print("\nDifference:")
print(f"{same_mean - different_mean:.4f}")


# Visualise the two distributions
plt.figure(figsize=(9, 5))

plt.hist(same_digit_similarities, bins=40, alpha=0.6, label="Same digit")

plt.hist(different_digit_similarities, bins=40, alpha=0.6, label="Different digits")

plt.xlabel("Cosine similarity")
plt.ylabel("Number of image pairs")
plt.title("CLIP Image Embedding Similarity: Same vs Different Digits")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
