from pathlib import Path
import sys

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.fnn import MNISTClassifier

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# 1. Load the test dataset
test_dataset = datasets.MNIST(
    root=str(DATA_DIR), train=False, download=True, transform=transforms.ToTensor()
)

# 2. Load our trained model
model = MNISTClassifier()
model.load_state_dict(
    torch.load(
        CHECKPOINTS_DIR / "mnist_fnn.pth", map_location="cpu", weights_only=True
    )
)
model.eval()

# 3. Select an image
index = 0
image, actual_label = test_dataset[index]

# 4. Make a prediction
with torch.no_grad():
    image_batch = image.unsqueeze(0)

    logits = model(image_batch)

    probabilities = torch.softmax(logits, dim=1)

    predicted_label = torch.argmax(probabilities, dim=1).item()

    confidence = probabilities[0, predicted_label].item() * 100

# 5. Display the image and prediction
print("Actual digit:", actual_label)
print("Predicted digit:", predicted_label)
print(f"Confidence: {confidence:.2f}%")

plt.imshow(image.squeeze(), cmap="gray")
plt.title(
    f"Actual: {actual_label} | "
    f"Predicted: {predicted_label} | "
    f"Confidence: {confidence:.2f}%"
)
plt.axis("off")
plt.show()

# 6. Display probabilities for all digits
plt.bar(range(10), probabilities[0].tolist())
plt.xticks(range(10))
plt.xlabel("Digit")
plt.ylabel("Probability")
plt.title("Model's prediction probabilities")
plt.show()
