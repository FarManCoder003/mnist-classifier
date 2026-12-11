from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.fnn import MNISTClassifier
from models.cnn import MNIST_CNN

fnn = MNISTClassifier()
cnn = MNIST_CNN()

fnn_parameters = sum(parameter.numel() for parameter in fnn.parameters())

cnn_parameters = sum(parameter.numel() for parameter in cnn.parameters())

print("FNN parameters:", fnn_parameters)
print("CNN parameters:", cnn_parameters)

print("CNN parameter increase:", f"{(cnn_parameters / fnn_parameters - 1) * 100:.2f}%")
