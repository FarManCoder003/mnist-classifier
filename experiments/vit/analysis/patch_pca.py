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

device = torch.device("cpu")

# Load MNIST test dataset
test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
)

image, actual_label = test_dataset[0]
image = image.unsqueeze(0).to(device)

# Load trained ViT
model = VisionTransformer().to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_vit.pth", map_location=device, weights_only=True
    )
)

model.eval()

# Extract patch representations
with torch.no_grad():
    logits = model(image)

    before = model.patch_embeddings_before_encoder
    after = model.patch_embeddings_after_encoder

    prediction = torch.argmax(logits, dim=1).item()

# Remove batch dimension and CLS token
before = before.squeeze(0)[1:]
after = after.squeeze(0)[1:]

# Calculate the magnitude of each patch representation
before_norms = torch.linalg.vector_norm(before, dim=1)
after_norms = torch.linalg.vector_norm(after, dim=1)

print("\nPatch representation magnitudes:")
print("Before encoder:")
print(before_norms)

print("\nAfter encoder:")
print(after_norms)

print("\nAverage magnitude before:", before_norms.mean().item())
print("Average magnitude after:", after_norms.mean().item())


# Normalise every patch representation to unit length
before_normalised = torch.nn.functional.normalize(
    before, p=2, dim=1
)

after_normalised = torch.nn.functional.normalize(
    after, p=2, dim=1
)

# Combine normalised representations
combined = torch.cat(
    (before_normalised, after_normalised),
    dim=0
)

print("\nNormalised magnitudes:")
print("Before:", torch.linalg.vector_norm(before_normalised, dim=1))

print("After:", torch.linalg.vector_norm(after_normalised, dim=1))

# PCA using PyTorch
centred = combined - combined.mean(dim=0)

U, S, V = torch.linalg.svd(centred, full_matrices=False)

pca = centred @ V[:2].T

# Separate before and after
before_2d = pca[:16]
after_2d = pca[16:]

# Plot
plt.figure(figsize=(10, 7))

plt.scatter(before_2d[:, 0], before_2d[:, 1], label="Before encoder", marker="o")

plt.scatter(after_2d[:, 0], after_2d[:, 1], label="After encoder", marker="x")

# Connect corresponding patches
for i in range(16):
    plt.plot(
        [before_2d[i, 0], after_2d[i, 0]], [before_2d[i, 1], after_2d[i, 1]], alpha=0.4
    )

plt.title(
    f"Patch Representation Changes | Actual: {actual_label}, "
    f"Predicted: {prediction}"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid()

plt.show()
