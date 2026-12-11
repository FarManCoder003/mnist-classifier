from pathlib import Path

import torch
from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name)
model.eval()

# Load the same MNIST image
dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

image, actual_label = dataset[0]

descriptions = [
    "A handwritten digit 7",
    "A handwritten digit 1",
    "A handwritten digit 2",
    "A handwritten digit 9",
]

inputs = processor(text=descriptions, images=image, return_tensors="pt", padding=True)

with torch.inference_mode():
    outputs = model(**inputs)

    image_embeddings = F.normalize(outputs.image_embeds, dim=1)

    text_embeddings = F.normalize(outputs.text_embeds, dim=1)

    cosine_similarities = image_embeddings @ text_embeddings.T

    scale = model.logit_scale.exp()

    calculated_logits = cosine_similarities * scale

    probabilities = torch.softmax(outputs.logits_per_image, dim=1)

print("Actual digit:", actual_label)

print("\nLearned logit scale:")
print(scale.item())

print("\nLearned temperature:")
print((1 / scale).item())

print("\nComparison:")

for i, description in enumerate(descriptions):
    print(f"\n{description}")
    print(f"Cosine similarity: {cosine_similarities[0, i].item():.4f}")
    print(f"Scaled logit:      {calculated_logits[0, i].item():.4f}")
    print(f"Model logit:       {outputs.logits_per_image[0, i].item():.4f}")
    print(f"Probability:       {probabilities[0, i].item() * 100:.2f}%")
