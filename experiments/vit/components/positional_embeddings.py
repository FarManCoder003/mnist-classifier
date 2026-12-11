import torch
from torch import nn

# Simulate 16 patch embeddings
embeddings = torch.randn(1, 16, 64)

print("Original embeddings:", embeddings.shape)

# Create learnable positional embeddings
position_embeddings = nn.Parameter(torch.randn(1, 16, 64))

# Add positional information
final_embeddings = embeddings + position_embeddings

print("Positional embeddings:", position_embeddings.shape)
print("Final embeddings:", final_embeddings.shape)
