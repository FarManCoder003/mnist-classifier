from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Convert images into tensors
transform = transforms.ToTensor()

# Load training dataset
train_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=True, download=True, transform=transform
)

# Create batches
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

# Get one batch
images, labels = next(iter(train_loader))

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("First 10 labels:", labels[:10])
print("Image data type:", images.dtype)
