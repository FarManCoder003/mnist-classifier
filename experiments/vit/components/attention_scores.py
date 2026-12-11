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

# Calculate Query-Key similarity
scores = torch.matmul(Q, K.transpose(-2, -1))

print("Raw attention scores:", scores.shape)

# Scale the scores
dimension = K.shape[-1]
scaled_scores = scores / (dimension**0.5)

print("Scaled attention scores:", scaled_scores.shape)

# Display the first patch's attention scores
print("First patch scores:")
print(scaled_scores[0, 0])
