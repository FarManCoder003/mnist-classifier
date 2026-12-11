from pathlib import Path

import torch
from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Configuration
device = torch.device("cpu")

model_name = "openai/clip-vit-base-patch32"

# Load pretrained CLIP
print("Loading CLIP model...")

processor = CLIPProcessor.from_pretrained(model_name)

model = CLIPModel.from_pretrained(model_name)
model = model.to(device)
model.eval()

print("CLIP loaded successfully!")


# Load one MNIST image as a PIL image
test_dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

image, actual_label = test_dataset[0]

print("\nActual MNIST digit:", actual_label)


# Candidate descriptions
descriptions = [
    "A handwritten digit 7",
    "The number seven written by hand",
    "A student writing the number 7 on paper",
    "A handwritten digit 1",
    "A handwritten digit 2",
    "A handwritten digit 9",
    "A photograph of a cat",
]


# Prepare image and text
inputs = processor(text=descriptions, images=image, return_tensors="pt", padding=True)

inputs = {key: value.to(device) for key, value in inputs.items()}


# Generate embeddings and similarity scores
with torch.inference_mode():

    outputs = model(**inputs)

    image_embeddings = outputs.image_embeds
    text_embeddings = outputs.text_embeds

    # Normalise embeddings
    image_embeddings = torch.nn.functional.normalize(image_embeddings, p=2, dim=1)

    text_embeddings = torch.nn.functional.normalize(text_embeddings, p=2, dim=1)

    # Calculate cosine similarity
    similarities = image_embeddings @ text_embeddings.T

    # Calculate CLIP matching probabilities
    probabilities = torch.softmax(outputs.logits_per_image, dim=1)


# Display results
print("\nImage embedding shape:", image_embeddings.shape)
print("Text embedding shape:", text_embeddings.shape)

print("\nImage-text similarities:")

for description, score in zip(descriptions, similarities[0]):
    print(f"{description}: {score.item():.4f}")


print("\nCLIP matching probabilities:")

for description, probability in zip(descriptions, probabilities[0]):
    print(f"{description}: {probability.item() * 100:.2f}%")


best_match = torch.argmax(similarities, dim=1).item()

print("\nBest matching description:")
print(descriptions[best_match])
