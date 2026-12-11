from pathlib import Path
import sys

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.fnn import MNISTClassifier

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Load test dataset
test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
)

test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Load trained model
model = MNISTClassifier()
model.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_fnn.pth", map_location="cpu", weights_only=True
    )
)
model.eval()

# Create a 10 x 10 confusion matrix
confusion = torch.zeros(10, 10, dtype=torch.int64)

with torch.no_grad():
    for images, labels in test_loader:

        logits = model(images)
        predictions = torch.argmax(logits, dim=1)

        for actual, predicted in zip(labels, predictions):
            confusion[actual, predicted] += 1

# Display confusion matrix
plt.figure(figsize=(9, 7))

plt.imshow(confusion.numpy(), cmap="Blues")

plt.colorbar(label="Number of images")

plt.xticks(range(10))
plt.yticks(range(10))

plt.xlabel("Predicted digit")
plt.ylabel("Actual digit")

plt.title("MNIST FNN Confusion Matrix")

for row in range(10):
    for column in range(10):
        plt.text(
            column,
            row,
            str(confusion[row, column].item()),
            ha="center",
            va="center",
            fontsize=8,
        )

plt.tight_layout()
plt.show()

# Find the most common mistakes
mistakes = []

for actual in range(10):
    for predicted in range(10):
        if actual != predicted:
            mistakes.append((confusion[actual, predicted].item(), actual, predicted))

mistakes.sort(reverse=True)

print("\nMost common misclassifications:")

for count, actual, predicted in mistakes[:10]:
    print(f"Actual {actual} predicted as {predicted}: " f"{count} images")
