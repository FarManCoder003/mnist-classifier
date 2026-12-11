import torch
from torch import nn

# Create 16 patch embeddings
embeddings = torch.randn(1, 16, 64)

# Generate Q, K and V
query_layer = nn.Linear(64, 64)
key_layer = nn.Linear(64, 64)
value_layer = nn.Linear(64, 64)

Q = query_layer(embeddings)
K = key_layer(embeddings)
V = value_layer(embeddings)

# Calculate similarity scores
scores = torch.matmul(Q, K.transpose(-2, -1))

# Scale scores
dimension = K.shape[-1]
scaled_scores = scores / (dimension**0.5)

# Apply Softmax
attention_weights = torch.softmax(scaled_scores, dim=-1)

print("Attention weights shape:", attention_weights.shape)

# Display attention weights for the first patch
print("First patch attention weights:")
print(attention_weights[0, 0])

# Check whether the weights sum to 1
print("Sum of attention weights:", attention_weights[0, 0].sum().item())
