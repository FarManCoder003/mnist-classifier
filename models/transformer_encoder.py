import torch
from torch import nn


class TransformerEncoderBlock(nn.Module):

    def __init__(self, embedding_dim=64, num_heads=4, hidden_dim=128):
        super().__init__()
        self.last_attention_weights = None

        # First Layer Normalisation
        self.norm1 = nn.LayerNorm(embedding_dim)

        # Multi-Head Self-Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, batch_first=True
        )

        # Second Layer Normalisation
        self.norm2 = nn.LayerNorm(embedding_dim)

        # Feed-Forward Network
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x):

        # First sublayer: Self-Attention
        normalised = self.norm1(x)

        attention_output, attention_weights = self.attention(
            normalised,
            normalised,
            normalised,
            need_weights=True,
            average_attn_weights=False,
        )

        self.last_attention_weights = attention_weights

        # First residual connection
        x = x + attention_output

        # Second sublayer: Feed-Forward Network
        normalised = self.norm2(x)

        feed_forward_output = self.feed_forward(normalised)

        # Second residual connection
        x = x + feed_forward_output

        return x


# Test the encoder
if __name__ == "__main__":

    model = TransformerEncoderBlock()

    # Simulate 16 image patches with 64-dimensional embeddings
    sample = torch.randn(1, 16, 64)

    output = model(sample)

    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Transformer Encoder:")
    print(model)
