from pathlib import Path

import torch
from torch import nn
from torchvision import datasets
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

torch.manual_seed(42)

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
clip = CLIPModel.from_pretrained(model_name)
clip.eval()

# Freeze every CLIP parameter
for parameter in clip.parameters():
    parameter.requires_grad = False

train_dataset = datasets.MNIST(root=str(DATA_DIR), train=True, download=True, transform=None)

test_dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)


def extract_embeddings(dataset, batch_size=32):

    embeddings_list = []
    labels_list = []

    # Process dataset indices directly.
    # Avoid DataLoader because CLIP needs PIL images.
    for start in range(0, len(dataset), batch_size):

        end = min(start + batch_size, len(dataset))

        batch = [dataset[i] for i in range(start, end)]

        images = [item[0] for item in batch]

        batch_labels = torch.tensor([item[1] for item in batch])

        inputs = processor(images=images, return_tensors="pt")

        with torch.inference_mode():

            output = clip.get_image_features(**inputs)

            batch_embeddings = output.pooler_output

        embeddings_list.append(batch_embeddings)
        labels_list.append(batch_labels)

        if end % 5000 == 0 or end == len(dataset):

            print(f"Extracted: {end}/{len(dataset)}")

    return (torch.cat(embeddings_list), torch.cat(labels_list))


print("Extracting training embeddings...")
train_embeddings, train_labels = extract_embeddings(train_dataset)

print("\nExtracting test embeddings...")
test_embeddings, test_labels = extract_embeddings(test_dataset)

print("\nTraining embedding shape:", train_embeddings.shape)
print("Test embedding shape:", test_embeddings.shape)


# Trainable linear classifier
classifier = nn.Linear(512, 10)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)

batch_size = 256
epochs = 15

for epoch in range(epochs):

    permutation = torch.randperm(len(train_embeddings))

    total_loss = 0

    classifier.train()

    for start in range(0, len(train_embeddings), batch_size):

        indices = permutation[start : start + batch_size]

        batch_x = train_embeddings[indices]
        batch_y = train_labels[indices]

        optimizer.zero_grad()

        logits = classifier(batch_x)

        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / (len(train_embeddings) / batch_size)

    print(f"Epoch {epoch + 1}/{epochs} " f"- Loss: {average_loss:.4f}")


# Evaluate classifier
classifier.eval()

with torch.inference_mode():

    predictions = classifier(test_embeddings).argmax(dim=1)

    correct = (predictions == test_labels).sum().item()

    accuracy = 100 * correct / len(test_labels)

print("\nCLIP linear probe accuracy:")
print(f"{correct}/{len(test_labels)}")
print(f"Accuracy: {accuracy:.2f}%")

CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
torch.save(classifier.state_dict(), CHECKPOINTS_DIR / "clip_linear_classifier.pth")

torch.save(
    {"embeddings": test_embeddings, "labels": test_labels},
    CHECKPOINTS_DIR / "clip_test_embeddings.pth",
)
