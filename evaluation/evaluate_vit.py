from pathlib import Path
import sys

import torch
from torch import nn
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

criterion = nn.CrossEntropyLoss()

correct = 0
total = 0
total_loss = 0.0


# Evaluate model
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)
        total_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)


# Calculate results
accuracy = 100 * correct / total
average_loss = total_loss / len(test_loader)

print(f"Test Accuracy: {accuracy:.2f}%")
print(f"Correct predictions: {correct}/{total}")
print(f"Test Loss: {average_loss:.4f}")
