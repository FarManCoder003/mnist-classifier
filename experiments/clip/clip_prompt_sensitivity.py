from pathlib import Path

import torch
from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name)
model.eval()

# Load the same MNIST image
dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)

image, actual_label = dataset[0]

print("Actual digit:", actual_label)

# Experiment A: five descriptions
prompts_a = [
    "A handwritten digit 7",
    "A handwritten digit 1",
    "A handwritten digit 2",
    "A handwritten digit 9",
    "A photograph of a cat",
]

# Experiment B: seven descriptions
prompts_b = [
    "A handwritten digit 7",
    "The number seven written by hand",
    "A student writing the number 7 on paper",
    "A handwritten digit 1",
    "A handwritten digit 2",
    "A handwritten digit 9",
    "A photograph of a cat",
]


def evaluate_prompts(prompts):

    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)

    with torch.inference_mode():
        outputs = model(**inputs)

        similarities = (
            torch.nn.functional.normalize(outputs.image_embeds, dim=1)
            @ torch.nn.functional.normalize(outputs.text_embeds, dim=1).T
        )

        probabilities = torch.softmax(outputs.logits_per_image, dim=1)

    return similarities[0], probabilities[0]


similarities_a, probabilities_a = evaluate_prompts(prompts_a)
similarities_b, probabilities_b = evaluate_prompts(prompts_b)


print("\nEXPERIMENT A: FIVE DESCRIPTIONS")

for prompt, similarity, probability in zip(prompts_a, similarities_a, probabilities_a):
    print(
        f"{prompt}\n"
        f"  Similarity: {similarity.item():.4f}"
        f" | Probability: {probability.item() * 100:.2f}%"
    )


print("\nEXPERIMENT B: SEVEN DESCRIPTIONS")

for prompt, similarity, probability in zip(prompts_b, similarities_b, probabilities_b):
    print(
        f"{prompt}\n"
        f"  Similarity: {similarity.item():.4f}"
        f" | Probability: {probability.item() * 100:.2f}%"
    )


print("\nCOMPARISON OF THE FIRST DESCRIPTION")

print("Five prompts:")
print(f"Similarity: {similarities_a[0].item():.4f}")
print(f"Probability: {probabilities_a[0].item() * 100:.2f}%")

print("\nSeven prompts:")
print(f"Similarity: {similarities_b[0].item():.4f}")
print(f"Probability: {probabilities_b[0].item() * 100:.2f}%")
