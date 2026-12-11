from pathlib import Path

import torch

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

# Reproduce the same 100 images per digit
selected_indices = []

for digit in range(10):

    digit_indices = [i for i, (_, label) in enumerate(dataset) if label == digit]

    selected = torch.randperm(len(digit_indices))[:100]

    selected_indices.extend([digit_indices[i] for i in selected.tolist()])

images = []
labels = []

for index in selected_indices:

    image, label = dataset[index]

    images.append(image)
    labels.append(label)

labels = torch.tensor(labels)

# Five different descriptions
templates = {
    "Original": "A handwritten digit {}",
    "Numeral": "A handwritten numeral {}",
    "Photo": "A photo of the number {}",
    "Paper": "The number {} written on paper",
    "Image": "A black and white image of the digit {}",
}

batch_size = 32

results = {}

for template_name, template in templates.items():

    prompts = [template.format(digit) for digit in range(10)]

    correct = 0
    total = 0

    print(f"\nTesting template: {template_name}")

    for start in range(0, len(images), batch_size):

        batch_images = images[start : start + batch_size]
        batch_labels = labels[start : start + batch_size]

        inputs = processor(
            images=batch_images, text=prompts, return_tensors="pt", padding=True
        )

        with torch.inference_mode():

            outputs = model(**inputs)

            predictions = outputs.logits_per_image.argmax(dim=1)

        correct += (predictions == batch_labels).sum().item()

        total += len(batch_labels)

    accuracy = 100 * correct / total

    results[template_name] = accuracy

    print(f"Accuracy: {accuracy:.2f}%")


print("\nFinal comparison")
print("----------------")

for name, accuracy in results.items():

    print(f"{name}: {accuracy:.2f}%")
