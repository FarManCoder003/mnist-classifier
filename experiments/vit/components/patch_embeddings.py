import torch
from torch import nn

# Simulate one MNIST image
image = torch.randn(1, 1, 28, 28)

# Extract 7x7 patches
patch_size = 7

patches = image.unfold(2, patch_size, patch_size)
patches = patches.unfold(3, patch_size, patch_size)

# Rearrange into a sequence of patches
patches = patches.permute(0, 2, 3, 1, 4, 5)

patches = patches.reshape(1, 16, 49)

print("Patch shape:", patches.shape)

# Convert each 49-dimensional patch into a 64-dimensional embedding
embedding_layer = nn.Linear(49, 64)

embeddings = embedding_layer(patches)

print("Embedding shape:", embeddings.shape)
