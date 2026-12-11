import torch
from torch import nn

# Configuration
embedding_dim = 64
hidden_dim = 128

# Simulate Transformer input
x = torch.randn(1, 16, embedding_dim)

# Feed-Forward Network
feed_forward = nn.Sequential(
    nn.Linear(embedding_dim, hidden_dim),
    nn.GELU(),
    nn.Linear(hidden_dim, embedding_dim),
)

# Forward pass
output = feed_forward(x)

print("Input shape:", x.shape)
print("After first Linear:", feed_forward[0](x).shape)
print("After GELU:", feed_forward[1](feed_forward[0](x)).shape)
print("Final output:", output.shape)

print("First patch output:")
print(output[0, 0])
