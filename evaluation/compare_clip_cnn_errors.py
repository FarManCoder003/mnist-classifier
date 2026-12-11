from pathlib import Path
import sys

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import MNIST_CNN

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BATCH_SIZE = 128
DEVICE = torch.device("cpu")

# --------------------------------------------------
# 2. Load MNIST test dataset
# --------------------------------------------------

transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transform
)

test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --------------------------------------------------
# 3. Load trained CNN
# --------------------------------------------------

cnn = MNIST_CNN().to(DEVICE)

cnn.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_cnn.pth", map_location=DEVICE, weights_only=True
    )
)

cnn.eval()

# --------------------------------------------------
# 4. Load trained CLIP linear classifier
# --------------------------------------------------

clip_classifier = nn.Linear(512, 10).to(DEVICE)

clip_classifier.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "clip_linear_classifier.pth",
        map_location=DEVICE,
        weights_only=True,
    )
)

clip_classifier.eval()

# --------------------------------------------------
# 5. Load cached CLIP test embeddings
# --------------------------------------------------

clip_data = torch.load(
    CHECKPOINTS_DIR / "clip_test_embeddings.pth", map_location=DEVICE, weights_only=True
)

clip_embeddings = clip_data["embeddings"]
clip_labels = clip_data["labels"]

print("CLIP embeddings:", clip_embeddings.shape)
print("CLIP labels:", clip_labels.shape)

# --------------------------------------------------
# 6. Generate predictions from both models
# --------------------------------------------------

cnn_predictions = []
clip_predictions = []
true_labels = []

embedding_index = 0

with torch.inference_mode():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # CNN prediction
        cnn_logits = cnn(images)
        cnn_preds = cnn_logits.argmax(dim=1)

        # CLIP linear probe prediction
        batch_size = labels.size(0)

        batch_embeddings = clip_embeddings[
            embedding_index : embedding_index + batch_size
        ]

        clip_logits = clip_classifier(batch_embeddings)
        clip_preds = clip_logits.argmax(dim=1)

        embedding_index += batch_size

        cnn_predictions.extend(cnn_preds.tolist())
        clip_predictions.extend(clip_preds.tolist())
        true_labels.extend(labels.tolist())

# --------------------------------------------------
# 7. Verify test labels match
# --------------------------------------------------

if not torch.equal(torch.tensor(true_labels), clip_labels):
    raise ValueError("CLIP labels do not match the MNIST test labels.")

# --------------------------------------------------
# 8. Compare predictions
# --------------------------------------------------

cnn_predictions = torch.tensor(cnn_predictions)
clip_predictions = torch.tensor(clip_predictions)
true_labels = torch.tensor(true_labels)

cnn_correct = cnn_predictions == true_labels
clip_correct = clip_predictions == true_labels

both_correct = cnn_correct & clip_correct
cnn_only_correct = cnn_correct & ~clip_correct
clip_only_correct = ~cnn_correct & clip_correct
both_wrong = ~cnn_correct & ~clip_correct

total = len(true_labels)

print("\n========== MODEL COMPARISON ==========")

print(f"Total test images: {total}")

print(f"CNN accuracy: " f"{cnn_correct.sum().item() / total * 100:.2f}%")

print(f"CLIP accuracy: " f"{clip_correct.sum().item() / total * 100:.2f}%")

print("\n========== ERROR OVERLAP ==========")

print(f"Both correct: " f"{both_correct.sum().item()}")

print(f"CNN correct, CLIP wrong: " f"{cnn_only_correct.sum().item()}")

print(f"CLIP correct, CNN wrong: " f"{clip_only_correct.sum().item()}")

print(f"Both wrong: " f"{both_wrong.sum().item()}")

# --------------------------------------------------
# 9. Calculate unique errors
# --------------------------------------------------

shared_errors = both_wrong.sum().item()

print("\n========== ERROR ANALYSIS ==========")

print(f"CNN-only errors: {clip_only_correct.sum().item()}")
print(f"CLIP-only errors: {cnn_only_correct.sum().item()}")
print(f"Shared errors: {shared_errors}")

# --------------------------------------------------
# 10. Most frequent misclassifications
# --------------------------------------------------


def show_top_errors(predictions, labels, model_name):

    errors = []

    for actual, predicted in zip(labels.tolist(), predictions.tolist()):

        if actual != predicted:
            errors.append((actual, predicted))

    counts = Counter(errors)

    print(f"\nTop errors for {model_name}:")

    for (actual, predicted), count in counts.most_common(10):

        print(f"Actual {actual} predicted as {predicted}: " f"{count} times")


show_top_errors(cnn_predictions, true_labels, "CNN")

show_top_errors(clip_predictions, true_labels, "CLIP linear probe")

# --------------------------------------------------
# 11. Display examples where models disagree
# --------------------------------------------------

print("\n========== DISAGREEMENT EXAMPLES ==========")

disagreement_indices = torch.where(cnn_predictions != clip_predictions)[0]

print(f"Number of images with different predictions: " f"{len(disagreement_indices)}")

print("\nFirst 20 disagreements:")

for index in disagreement_indices[:20]:

    actual = true_labels[index].item()
    cnn_pred = cnn_predictions[index].item()
    clip_pred = clip_predictions[index].item()

    print(
        f"Image {index.item()}: "
        f"Actual={actual}, "
        f"CNN={cnn_pred}, "
        f"CLIP={clip_pred}"
    )
