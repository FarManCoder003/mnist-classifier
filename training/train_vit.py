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
epochs = 5
learning_rate = 0.001

device = torch.device("cpu")


# Load MNIST dataset
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=True, download=True, transform=transform
)

test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# Initialise model
model = VisionTransformer().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


# Training loop
for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)

    print(f"Epoch [{epoch + 1}/{epochs}], " f"Loss: {average_loss:.4f}")


# Save trained model
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), CHECKPOINTS_DIR / "mnist_vit.pth")

print("Training complete. Model saved.")
