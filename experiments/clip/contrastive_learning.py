import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(42)

# Configuration
num_pairs = 3
embedding_dim = 8
temperature = 0.1

# Create trainable image embeddings
image_embeddings = nn.Parameter(torch.randn(num_pairs, embedding_dim))

# Create trainable text embeddings
text_embeddings = nn.Parameter(torch.randn(num_pairs, embedding_dim))

# Optimiser
optimizer = torch.optim.Adam([image_embeddings, text_embeddings], lr=0.05)


def calculate_similarity():

    # Normalise embeddings
    images = F.normalize(image_embeddings, p=2, dim=1)
    texts = F.normalize(text_embeddings, p=2, dim=1)

    # Calculate image-text similarity
    similarity = images @ texts.T

    # Scale similarities using temperature
    logits = similarity / temperature

    return logits


# Initial similarity matrix
initial_logits = calculate_similarity()

targets = torch.arange(num_pairs)

initial_loss = (
    F.cross_entropy(initial_logits, targets)
    + F.cross_entropy(initial_logits.T, targets)
) / 2

print("Initial similarity matrix:")
print(initial_logits.detach())

print("\nInitial contrastive loss:")
print(initial_loss.item())


# Training
for epoch in range(200):

    optimizer.zero_grad()

    logits = calculate_similarity()

    # Image-to-text loss
    image_loss = F.cross_entropy(logits, targets)

    # Text-to-image loss
    text_loss = F.cross_entropy(logits.T, targets)

    # Combined contrastive loss
    loss = (image_loss + text_loss) / 2

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch + 1}, " f"Loss: {loss.item():.4f}")


# Final similarity matrix
final_logits = calculate_similarity()

print("\nFinal similarity matrix:")
print(final_logits.detach())

print("\nFinal contrastive loss:")
print(
    (
        F.cross_entropy(final_logits, targets)
        + F.cross_entropy(final_logits.T, targets)
    ).item()
    / 2
)

# Recover raw cosine similarities
final_similarity = final_logits.detach() * temperature

print("\nFinal cosine similarity matrix:")
print(final_similarity)

# Convert logits into probabilities
probabilities = torch.softmax(final_logits.detach(), dim=1)

print("\nImage-to-text matching probabilities:")
print(probabilities)

# Show predicted text for each image
predictions = torch.argmax(probabilities, dim=1)

print("\nPredicted matching text:")
print(predictions)

print("\nCorrect matching indices:")
print(targets)
