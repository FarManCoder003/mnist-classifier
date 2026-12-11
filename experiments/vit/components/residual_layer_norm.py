import torch
from torch import nn

# Original embeddings
x = torch.randn(1, 16, 64)

# Simulated attention output
attention_output = torch.randn(1, 16, 64)

# Residual connection
residual_output = x + attention_output

# Layer Normalisation
layer_norm = nn.LayerNorm(64)

final_output = layer_norm(residual_output)

print("Input shape:", x.shape)
print("Residual output:", residual_output.shape)
print("Final output:", final_output.shape)

# Inspect the first patch
print("First patch mean:", final_output[0, 0].mean().item())
print("First patch standard deviation:", final_output[0, 0].std(unbiased=False).item())
