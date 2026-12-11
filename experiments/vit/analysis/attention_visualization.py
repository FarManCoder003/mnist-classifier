from pathlib import Path
import sys

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.vit import VisionTransformer

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# Configuration
device = torch.device("cpu")

# Load MNIST test dataset
test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
)

# Load trained Vision Transformer
model = VisionTransformer().to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_vit.pth", map_location=device, weights_only=True
    )
)

model.eval()

# Find an image where actual 5 is predicted as 3
selected_image = None

with torch.no_grad():

    for index in range(len(test_dataset)):

        image, actual_label = test_dataset[index]

        if actual_label != 5:
            continue

        image_batch = image.unsqueeze(0)

        logits = model(image_batch)
        prediction = torch.argmax(logits, dim=1).item()

        if prediction == 3:

            selected_image = image
            selected_index = index
            selected_prediction = prediction
            selected_attention = model.encoder.last_attention_weights.clone()

            break


if selected_image is None:
    print("No 5-to-3 misclassification found.")
    exit()


# Extract CLS attention towards image patches
cls_attention = selected_attention[0, :, 0, 1:]

average_attention = cls_attention.mean(dim=0)

average_map = average_attention.reshape(4, 4)

head_maps = [cls_attention[head].reshape(4, 4) for head in range(4)]

print("Test dataset index:", selected_index)
print("Actual digit: 5")
print("Predicted digit:", selected_prediction)
print("Attention tensor shape:", selected_attention.shape)
print("CLS attention shape:", cls_attention.shape)


# Visualise results
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# Original image
axes[0, 0].imshow(selected_image.squeeze(), cmap="gray")
axes[0, 0].set_title(
    f"Original Image\nActual: {actual_label}, Predicted: {selected_prediction}"
)

# Average attention
axes[0, 1].imshow(average_map.numpy(), cmap="viridis", interpolation="nearest")
axes[0, 1].set_title("Average Attention")

# Individual attention heads
for head in range(4):

    row = (head + 2) // 3
    col = (head + 2) % 3

    axes[row, col].imshow(
        head_maps[head].numpy(), cmap="viridis", interpolation="nearest"
    )

    axes[row, col].set_title(f"Attention Head {head + 1}")


# Format all plots
for ax in axes.flat:
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xlabel("Patch column")
    ax.set_ylabel("Patch row")

plt.tight_layout()
plt.show()
