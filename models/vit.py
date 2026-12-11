from pathlib import Path
import sys

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.transformer_encoder import TransformerEncoderBlock


class VisionTransformer(nn.Module):

    def __init__(self):
        super().__init__()

        # Configuration
        self.image_size = 28
        self.patch_size = 7
        self.num_patches = 16
        self.embedding_dim = 64

        # Project each 7x7 patch: 49 -> 64
        self.patch_projection = nn.Linear(49, 64)

        # Learnable classification token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 64))

        # Positional embeddings for 16 patches + CLS token
        self.positional_embedding = nn.Parameter(torch.zeros(1, 17, 64))

        # Transformer Encoder
        self.encoder = TransformerEncoderBlock(
            embedding_dim=64, num_heads=4, hidden_dim=128
        )

        # Classification head
        self.norm = nn.LayerNorm(64)
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):

        batch_size = x.shape[0]

        # Step 1: Extract 7x7 patches
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7)

        patches = patches.permute(0, 2, 3, 1, 4, 5)

        patches = patches.reshape(batch_size, 16, 49)

        # Step 2: Project patches into 64 dimensions
        embeddings = self.patch_projection(patches)

        # Step 3: Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        embeddings = torch.cat((cls_tokens, embeddings), dim=1)

        # Step 4: Add positional information
        embeddings = embeddings + self.positional_embedding

        # Step 5: Transformer Encoder
        encoded = self.encoder(embeddings)

        # Save intermediate representations for analysis
        self.patch_embeddings_before_encoder = embeddings
        self.patch_embeddings_after_encoder = encoded

        # Step 6: Extract CLS token representation
        cls_output = encoded[:, 0]

        # Step 7: Classification
        cls_output = self.norm(cls_output)

        logits = self.classifier(cls_output)

        return logits


# Test the Vision Transformer
if __name__ == "__main__":

    model = VisionTransformer()

    # Simulate a batch of two MNIST images
    sample = torch.randn(2, 1, 28, 28)

    output = model(sample)

    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)

    print("\nModel prediction logits:")
    print(output)

    print("\nTotal parameters:", sum(p.numel() for p in model.parameters()))
