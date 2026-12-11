from pathlib import Path
import sys

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import MNIST_CNN

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# 1. Load test dataset
test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
)

# 2. Load trained CNN
model = MNIST_CNN()
model.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_cnn.pth", map_location="cpu", weights_only=True
    )
)
model.eval()

# 3. Select an image
index = 0
image, label = test_dataset[index]

# Add batch dimension
image_batch = image.unsqueeze(0)

# 4. Extract feature maps
with torch.no_grad():

    # First convolution + ReLU
    first_features = model.features[1](model.features[0](image_batch))

    # First pooling + second convolution + ReLU
    second_features = model.features[4](
        model.features[3](model.features[2](first_features))
    )

# 5. Display original image
plt.figure(figsize=(3, 3))
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Original image: {label}")
plt.axis("off")
plt.show()

# 6. Display first convolutional layer
fig, axes = plt.subplots(4, 4, figsize=(9, 9))

for i, ax in enumerate(axes.flat):
    ax.imshow(first_features[0, i], cmap="viridis")
    ax.set_title(f"Filter {i + 1}")
    ax.axis("off")

plt.suptitle("First Convolutional Layer: 16 Feature Maps")
plt.tight_layout()
plt.show()

# 7. Display second convolutional layer
fig, axes = plt.subplots(4, 8, figsize=(14, 8))

for i, ax in enumerate(axes.flat):
    ax.imshow(second_features[0, i], cmap="viridis")
    ax.set_title(f"Filter {i + 1}")
    ax.axis("off")

plt.suptitle("Second Convolutional Layer: 32 Feature Maps")
plt.tight_layout()
plt.show()

print("Original image shape:", image_batch.shape)
print("First feature maps:", first_features.shape)
print("Second feature maps:", second_features.shape)
