import torch
from torch import nn

# 1. Create patch embeddings
embeddings = torch.randn(1, 16, 64)

# 2. Create Q, K and V transformations
query_layer = nn.Linear(64, 64)
key_layer = nn.Linear(64, 64)
value_layer = nn.Linear(64, 64)

Q = query_layer(embeddings)
K = key_layer(embeddings)
V = value_layer(embeddings)

# 3. Calculate attention scores
scores = torch.matmul(Q, K.transpose(-2, -1))

# 4. Scale scores
dimension = K.shape[-1]
scaled_scores = scores / (dimension**0.5)

# 5. Apply Softmax
attention_weights = torch.softmax(scaled_scores, dim=-1)

# 6. Multiply attention weights by Values
output = torch.matmul(attention_weights, V)

# 7. Display results
print("Input embeddings:", embeddings.shape)
print("Attention weights:", attention_weights.shape)
print("Value matrix:", V.shape)
print("Final attention output:", output.shape)

print("First patch output:")
print(output[0, 0])
