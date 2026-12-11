from pathlib import Path
import sys

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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

# Error patterns we want to investigate
target_pairs = [(8, 3), (4, 9), (9, 4), (8, 5)]

# Store up to 5 examples of each error
examples = {pair: [] for pair in target_pairs}

with torch.no_grad():
    for images, labels in test_loader:

        logits = model(images)
        predictions = torch.argmax(logits, dim=1)

        for image, actual, predicted in zip(images, labels, predictions):
            pair = (actual.item(), predicted.item())

            if pair in examples and len(examples[pair]) < 5:
                examples[pair].append(image.squeeze().clone())

# Display the examples
fig, axes = plt.subplots(len(target_pairs), 5, figsize=(10, 8))

for row, pair in enumerate(target_pairs):

    for column in range(5):

        ax = axes[row, column]

        if column < len(examples[pair]):
            ax.imshow(examples[pair][column], cmap="gray")
            ax.set_title(f"Actual {pair[0]} → Predicted {pair[1]}")
        else:
            ax.axis("off")

        ax.axis("off")

plt.suptitle("Examples of Model Misclassifications")
plt.tight_layout()
plt.show()
