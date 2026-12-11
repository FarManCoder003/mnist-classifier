from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import MNIST_CNN

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# 1. Load training dataset
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=True, download=True, transform=transform
)

train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

# 2. Create CNN
model = MNIST_CNN()

# 3. Define loss function
loss_function = nn.CrossEntropyLoss()

# 4. Define optimiser
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 5. Train the CNN
epochs = 5

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for images, labels in train_loader:

        # Forward propagation
        predictions = model(images)

        # Calculate loss
        loss = loss_function(predictions, labels)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    average_loss = total_loss / len(train_dataset)

    print(f"Epoch [{epoch + 1}/{epochs}], " f"Loss: {average_loss:.4f}")

# 6. Save trained CNN
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), CHECKPOINTS_DIR / "mnist_cnn.pth")

print("CNN training completed!")
print("CNN model saved successfully!")
