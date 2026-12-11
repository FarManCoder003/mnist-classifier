import torch
from torch import nn


class MNIST_CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # First convolutional layer
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            # First pooling layer
            nn.MaxPool2d(kernel_size=2),
            # Second convolutional layer
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            # Second pooling layer
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


if __name__ == "__main__":

    model = MNIST_CNN()

    sample = torch.randn(64, 1, 28, 28)

    output = model(sample)

    print("Output shape:", output.shape)
    print("Model:", model)
