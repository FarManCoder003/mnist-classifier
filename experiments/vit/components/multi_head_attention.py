import torch
from torch import nn
import math

# Configuration
batch_size = 1
num_patches = 16
embedding_dim = 64
num_heads = 4
head_dim = embedding_dim // num_heads

# Input embeddings
embeddings = torch.randn(batch_size, num_patches, embedding_dim)

# Learnable Q, K and V projections
query_layer = nn.Linear(embedding_dim, embedding_dim)
key_layer = nn.Linear(embedding_dim, embedding_dim)
value_layer = nn.Linear(embedding_dim, embedding_dim)

Q = query_layer(embeddings)
K = key_layer(embeddings)
V = value_layer(embeddings)

# Split into four attention heads
Q = Q.reshape(batch_size, num_patches, num_heads, head_dim)
K = K.reshape(batch_size, num_patches, num_heads, head_dim)
V = V.reshape(batch_size, num_patches, num_heads, head_dim)

# Move head dimension before patch dimension
Q = Q.transpose(1, 2)
K = K.transpose(1, 2)
V = V.transpose(1, 2)

print("Q shape:", Q.shape)
print("K shape:", K.shape)
print("V shape:", V.shape)

# Calculate attention scores for each head
scores = torch.matmul(Q, K.transpose(-2, -1))

# Scale and apply Softmax
scaled_scores = scores / math.sqrt(head_dim)
attention_weights = torch.softmax(scaled_scores, dim=-1)

# Calculate attention output
attention_output = torch.matmul(attention_weights, V)

print("Attention output per head:", attention_output.shape)

# Combine all four heads
attention_output = attention_output.transpose(1, 2)

attention_output = attention_output.reshape(batch_size, num_patches, embedding_dim)

# Final learnable projection
output_layer = nn.Linear(embedding_dim, embedding_dim)
final_output = output_layer(attention_output)

print("Combined attention output:", attention_output.shape)
print("Final output:", final_output.shape)
