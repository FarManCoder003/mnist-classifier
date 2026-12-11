from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.fnn import MNISTClassifier

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# 1. Load the test dataset
transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transform
)

test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

# 2. Recreate the model architecture
model = MNISTClassifier()

# 3. Load the trained weights
model.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_fnn.pth", map_location="cpu", weights_only=True
    )
)

# 4. Switch to evaluation mode
model.eval()

# 5. Evaluate the model
correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        predictions = model(images)

        predicted_digits = torch.argmax(predictions, dim=1)

        correct += (predicted_digits == labels).sum().item()
        total += labels.size(0)

# 6. Calculate accuracy
accuracy = 100 * correct / total

print(f"Correct predictions: {correct}/{total}")
print(f"Test accuracy: {accuracy:.2f}%")
