import torch
from torch import nn


class MNISTClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()

        self.network = nn.Sequential(
            nn.Linear(28 * 28, 128), nn.ReLU(), nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.network(x)
        return logits


if __name__ == "__main__":

    model = MNISTClassifier()

    sample = torch.randn(64, 1, 28, 28)

    output = model(sample)

    print("Output shape:", output.shape)
    print("Model:", model)
