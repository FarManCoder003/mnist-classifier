import torch
from torch import nn

# 1. Simulate 16 patch embeddings
embeddings = torch.randn(1, 16, 64)

# 2. Create three learnable transformations
query_layer = nn.Linear(64, 64)
key_layer = nn.Linear(64, 64)
value_layer = nn.Linear(64, 64)

# 3. Generate Q, K and V
Q = query_layer(embeddings)
K = key_layer(embeddings)
V = value_layer(embeddings)

# 4. Display dimensions
print("Input:", embeddings.shape)
print("Query:", Q.shape)
print("Key:", K.shape)
print("Value:", V.shape)
