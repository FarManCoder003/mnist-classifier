from pathlib import Path

import torch
import torchvision
import matplotlib.pyplot as plt
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Convert images into PyTorch tensors
transform = transforms.ToTensor()

# Download and load the training dataset
train_dataset = torchvision.datasets.MNIST(
    root=str(DATA_DIR), train=True, download=True, transform=transform
)

# Get the first image and its label
image, label = train_dataset[0]

print("Dataset size:", len(train_dataset))
print("Image shape:", image.shape)
print("Image data type:", image.dtype)
print("Actual label:", label)

# Display the image
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Actual digit: {label}")
plt.axis("off")
plt.show()
