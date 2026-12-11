from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.vit import VisionTransformer

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Configuration
batch_size = 64
device = torch.device("cpu")

# Load test dataset
transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transform
)

test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Load trained model
model = VisionTransformer().to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_vit.pth", map_location=device, weights_only=True
    )
)

model.eval()

# Create 10 x 10 confusion matrix
confusion = torch.zeros(10, 10, dtype=torch.int64)

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        for actual, predicted in zip(labels, predictions):
            confusion[actual, predicted] += 1


# Display confusion matrix
print("Confusion Matrix:")
print(confusion)

# Find most common mistakes
errors = []

for actual in range(10):
    for predicted in range(10):

        if actual != predicted and confusion[actual, predicted] > 0:

            errors.append((actual, predicted, confusion[actual, predicted].item()))

errors.sort(key=lambda x: x[2], reverse=True)

print("\nMost common misclassifications:")

for actual, predicted, count in errors[:10]:

    print(f"Actual {actual} predicted as {predicted}: " f"{count} images")
