from pathlib import Path

import torch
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

# Select 100 images per digit
torch.manual_seed(42)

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

# Create ten text descriptions
prompts = [f"A handwritten digit {digit}" for digit in range(10)]

correct = 0
total = 0

class_correct = defaultdict(int)
class_total = defaultdict(int)

all_predictions = []

batch_size = 32

for start in range(0, len(images), batch_size):

    batch_images = images[start : start + batch_size]
    batch_labels = labels[start : start + batch_size]

    inputs = processor(
        images=batch_images, text=prompts, return_tensors="pt", padding=True
    )

    with torch.inference_mode():

        outputs = model(**inputs)

        # Shape: [batch_size, 10]
        logits = outputs.logits_per_image

        predictions = logits.argmax(dim=1)

    for prediction, actual in zip(predictions.tolist(), batch_labels.tolist()):

        all_predictions.append(prediction)

        class_total[actual] += 1

        if prediction == actual:

            correct += 1
            class_correct[actual] += 1

        total += 1

    print(f"Processed {total}/{len(images)} images")


# Overall accuracy
accuracy = 100 * correct / total

print("\nCLIP zero-shot results")
print("----------------------")

print(f"Correct: {correct}/{total}")
print(f"Accuracy: {accuracy:.2f}%")


# Per-digit accuracy
print("\nPer-digit accuracy:")

class_accuracies = []

for digit in range(10):

    digit_accuracy = 100 * class_correct[digit] / class_total[digit]

    class_accuracies.append(digit_accuracy)

    print(
        f"Digit {digit}: "
        f"{class_correct[digit]}/{class_total[digit]} "
        f"({digit_accuracy:.2f}%)"
    )


# Build confusion matrix
confusion = torch.zeros(10, 10)

for actual, predicted in zip(labels.tolist(), all_predictions):

    confusion[actual, predicted] += 1


print("\nConfusion matrix:")
print(confusion)


# Visualise confusion matrix
plt.figure(figsize=(9, 7))

plt.imshow(confusion.numpy(), cmap="Blues")

plt.colorbar(label="Number of images")

plt.xticks(range(10))
plt.yticks(range(10))

plt.xlabel("Predicted digit")
plt.ylabel("Actual digit")

plt.title("CLIP Zero-Shot MNIST Confusion Matrix")

for i in range(10):
    for j in range(10):

        plt.text(j, i, int(confusion[i, j].item()), ha="center", va="center")

plt.tight_layout()
plt.show()


# Visualise per-digit accuracy
plt.figure(figsize=(9, 5))

plt.bar(range(10), class_accuracies)

plt.xlabel("Digit")
plt.ylabel("Accuracy (%)")

plt.title("CLIP Zero-Shot Accuracy by Digit")

plt.xticks(range(10))
plt.ylim(0, 100)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()
