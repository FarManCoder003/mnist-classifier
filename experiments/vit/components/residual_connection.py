import torch

# Original input embeddings
x = torch.randn(1, 16, 64)

# Simulated attention output
attention_output = torch.randn(1, 16, 64)

# Residual connection
output = x + attention_output

print("Original input:", x.shape)
print("Attention output:", attention_output.shape)
print("Residual output:", output.shape)

# Compare values
print("First 5 original values:", x[0, 0, :5])
print("First 5 attention values:", attention_output[0, 0, :5])
print("First 5 residual values:", output[0, 0, :5])
