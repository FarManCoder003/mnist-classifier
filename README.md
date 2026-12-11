# MNIST Digit Classification & Representation Analysis

An educational and experimental PyTorch machine learning repository exploring handwritten-digit classification across four model families — **Feedforward Neural Network (FNN)**, **Convolutional Neural Network (CNN)**, **Vision Transformer (ViT)**, and **Contrastive Language-Image Pretraining (CLIP)** — alongside representation analysis, error comparison, and external handwritten-digit image inference.

## Research & Learning Objectives

1. **Progressive Neural Architecture Study**: Build, train, and evaluate image classifiers from scratch in PyTorch, moving from a flattened pixel baseline (FNN) to spatial inductive bias (CNN) and patch-based self-attention (ViT).
2. **Transformer Mechanics from First Principles**: Decompose ViT into standalone executable building blocks (patching, linear projection, positional embeddings, Q/K/V, scaled dot-product attention, multi-head attention, residuals, layer normalisation, and GELU feed-forward networks).
3. **Foundation Model Transfer & Representation Probing**: Evaluate pretrained `openai/clip-vit-base-patch32` on MNIST via zero-shot prompting, prompt sensitivity analysis, layer-wise patch similarity, and supervised linear probing.
4. **Systematic Error & Model Comparison**: Compare the highest-performing task-specific model (CNN) against a frozen foundation-model linear probe (CLIP) on identical test samples.
5. **External Handwritten-Digit Inference**: Apply the trained CNN to real-world photographed/drawn digit images with preprocessing aligned to MNIST conventions.

---

## Model Architectures

| Model | Class / Backbone | Trainable Parameters | Architectural Summary |
|---|---|---:|---|
| **FNN** | `models.fnn.MNISTClassifier` | 101,770 | `Flatten(28x28) -> Linear(784, 128) -> ReLU -> Linear(128, 10)` |
| **CNN** *(Primary)* | `models.cnn.MNIST_CNN` | 206,922 | `Conv2d(1->16, 3x3, pad=1) -> ReLU -> MaxPool(2) -> Conv2d(16->32, 3x3, pad=1) -> ReLU -> MaxPool(2) -> Flatten -> Linear(1568, 128) -> ReLU -> Linear(128, 10)` |
| **ViT** | `models.vit.VisionTransformer` | 38,602 | `7x7` patches (`16` tokens) -> `Linear(49, 64)` + `[CLS]` + positional embedding `(1, 17, 64)` -> 1 `TransformerEncoderBlock` (`d=64`, `4` heads, `mlp=128`, Pre-LN) -> `LayerNorm(64)` -> `Linear(64, 10)` |
| **CLIP Zero-Shot** | `openai/clip-vit-base-patch32` | 0 (pretrained) | Cosine similarity between normalised 512-dim image embeddings and `"A handwritten digit {0..9}"` text embeddings scaled by learned `logit_scale` |
| **Frozen CLIP + Linear Probe** | `openai/clip-vit-base-patch32` + `nn.Linear(512, 10)` | 5,130 | Frozen CLIP vision encoder (`pooler_output`, 512-dim) followed by a supervised 10-way linear classifier |

### Training Configurations

- **FNN, CNN, ViT**: Trained from scratch on the 60,000 MNIST training images for `5` epochs using `Adam(lr=0.001)`, `CrossEntropyLoss`, and batch size `64` (`ToTensor()` scaling to `[0, 1]`).
- **CLIP Linear Probe**: Trained for `15` epochs using `Adam(lr=0.001)`, `CrossEntropyLoss`, and batch size `256` over cached 512-dim features extracted from the frozen CLIP image encoder.

---

## Dataset Information

- **Dataset**: [MNIST](http://yann.lecun.com/exdb/mnist/) (`torchvision.datasets.MNIST`)
- **Splits**: 60,000 training images and 10,000 test images
- **Format**: `28 x 28` single-channel grayscale images of handwritten digits (`0`–`9`), white digit strokes on a black background
- **Storage**: Automatically downloaded by `torchvision` into `data/` on first run (`data/` is excluded from Git via `.gitignore`).

---

## Experimental Results

### Measured MNIST Test Performance

| Model | Evaluation Scope | Measured MNIST Test Accuracy |
|---|---|---:|
| **FNN** (`MNISTClassifier`) | Full test set (10,000 images) | **97.52%** |
| **CNN** (`MNIST_CNN`) | Full test set (10,000 images) | **98.77%** |
| **ViT** (`VisionTransformer`) | Full test set (10,000 images) | **95.93%** |
| **CLIP Zero-Shot** | Stratified subset (1,000 images; 100/digit) | **35.50%** |
| **Frozen CLIP + Linear Probe** | Full test set (10,000 images) | **97.79%** |

The **CNN (`98.77%`)** achieved the highest measured test accuracy and is selected as the primary inference model (`checkpoints/mnist_cnn.pth`).

### Model Comparison: CNN vs. Frozen CLIP Linear Probe

Evaluated head-to-head on the exact same **10,000 MNIST test images** (`evaluation/compare_clip_cnn_errors.py`):

| Outcome Category | Count | Share of Test Set |
|---|---:|---:|
| **Both correct** | 9,700 | 97.00% |
| **CNN correct, CLIP linear probe incorrect** | 177 | 1.77% |
| **CLIP linear probe correct, CNN incorrect** | 79 | 0.79% |
| **Both incorrect** | 44 | 0.44% |
| **Total** | **10,000** | **100.00%** |

### External Handwritten-Digit Image Testing (Preliminary Qualitative Check)

- **Scope**: Six external handwritten-digit images were tested manually with the trained CNN (`inference/predict_image.py`), preprocessing each image by converting to grayscale, inverting white-background/dark-ink images to black-background/light-ink, and resizing to `28 x 28`.
- **Result**: All **6** manual test predictions were correct. Five sample images (`1.jpg`, `2.jpg`, `4.jpg`, `7.jpg`, `9.jpg`) are included in `test_images/`.
- **Important Caveat**: This is **preliminary qualitative testing**, not a statistically representative accuracy measurement.

---

## Key Observations & Limitations

### Measured Findings

- **Local spatial features outperform flat pixels and a small single-block ViT under 5-epoch MNIST training**: CNN (`98.77%`) outperformed both the FNN (`97.52%`) and the compact 1-layer ViT (`95.93%`) trained for the same 5 epochs with Adam (`lr=0.001`).
- **Pretrained CLIP struggles zero-shot on MNIST (`35.50%`) but retains highly discriminative visual features (`97.79%` linear probe)**: A linear head trained on frozen 512-dim CLIP image features improved accuracy by `+62.29` percentage points over zero-shot prompting on the stratified benchmark, approaching task-specific CNN accuracy without fine-tuning the vision backbone.
- **Complementary error patterns**: On the 10,000 test images, the CNN and CLIP linear probe disagreed on `256` images (`177` CNN-only correct + `79` CLIP-only correct) and shared only `44` joint errors.

### Preliminary Observations & Hypotheses (Unverified / Not Measured at Scale)

- **Why ViT trailed CNN (`95.93%` vs. `98.77%`)**: Likely reflects the lack of convolutional spatial inductive bias, small model/epoch budget (1 encoder block, 38,602 parameters, 5 epochs), and absence of data augmentation — this architectural explanation is a hypothesis rather than a controlled ablation result.
- **Why CLIP zero-shot underperformed**: CLIP was pretrained on natural web image-text pairs (with `224 x 224` RGB inputs), whereas MNIST consists of low-resolution `28 x 28` centred grayscale strokes; furthermore, zero-shot softmax probabilities depend on the candidate prompt set and learned logit scale (explored in `experiments/clip/`).
- **External image fragility**: Because `inference/predict_image.py` directly inverts and resizes the entire image to `28 x 28` without bounding-box cropping, centring, contrast normalisation, or stroke-thickness standardisation, accuracy on arbitrary real-world photos with uneven lighting, shadows, or off-centre digits is not guaranteed.

---

## Installation

### Prerequisites

- Python 3.10+ (developed and tested on **Python 3.14.7**)
- `git`

### Setup

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note on `transformers` version**: The CLIP embedding extraction scripts read `output.pooler_output` from `CLIPModel.get_image_features(...)`, which expects `transformers>=5.0.0` (tested on `transformers==5.27.0`).

---

## Usage

Run all commands from the repository root (`mnist-classifier/`).

### 1. Train Models

Pre-trained checkpoints for FNN, CNN, ViT, and the CLIP linear probe are already provided in `checkpoints/`. To retrain from scratch:

```bash
# Train FNN -> checkpoints/mnist_fnn.pth
python training/train_fnn.py

# Train CNN -> checkpoints/mnist_cnn.pth
python training/train_cnn.py

# Train ViT -> checkpoints/mnist_vit.pth
python training/train_vit.py

# Extract CLIP test embeddings & train linear probe -> checkpoints/clip_linear_classifier.pth & checkpoints/clip_test_embeddings.pth
python training/train_clip_linear_probe.py
```

*(Note: `training/train_clip_linear_probe.py` downloads `openai/clip-vit-base-patch32` from Hugging Face on first run and caches the 10,000 test embeddings locally to `checkpoints/clip_test_embeddings.pth`.)*

### 2. Evaluate Models

```bash
# Evaluate individual checkpoints on MNIST test set
python evaluation/evaluate_fnn.py
python evaluation/evaluate_cnn.py
python evaluation/evaluate_vit.py

# Confusion matrices & top misclassifications
python evaluation/confusion_matrix_fnn.py
python evaluation/confusion_matrix_cnn.py
python evaluation/confusion_matrix_vit.py

# Parameter count comparison (FNN vs CNN)
python evaluation/compare_parameters.py

# Head-to-head error overlap (requires checkpoints/clip_test_embeddings.pth from train_clip_linear_probe.py)
python evaluation/compare_clip_cnn_errors.py
```

### 3. Run Handwritten-Image Inference (Primary CNN Model)

```bash
# Predict a sample image with interactive matplotlib visualisation
python inference/predict_image.py --image test_images/1.jpg

# Run headless / CLI-only without opening a plot window
python inference/predict_image.py --image test_images/7.jpg --no-plot
```

Optional flags for `inference/predict_image.py`:
- `--image`: Path to a handwritten-digit image (default: `test_images/1.jpg`)
- `--checkpoint`: Path to CNN weights (default: `checkpoints/mnist_cnn.pth`)
- `--no-plot`: Print predicted digit and class probabilities without rendering a matplotlib window

To run FNN inference on an MNIST test-set sample:

```bash
python inference/predict_mnist_fnn.py
```

### 4. Exploratory & Educational Scripts

See [docs/experiments_overview.md](docs/experiments_overview.md) for the full catalogue of all 51 preserved scripts covering FNN foundations, CNN feature maps, ViT component walkthroughs, ViT attention/PCA analysis, and CLIP zero-shot & layer-wise experiments.

---

## Project Structure

```text
mnist-classifier/
├── .gitignore
├── README.md
├── requirements.txt
├── checkpoints/
│   ├── mnist_fnn.pth                  # Trained FNN checkpoint (0.39 MB)
│   ├── mnist_cnn.pth                  # Trained CNN checkpoint - primary inference model (0.79 MB)
│   ├── mnist_vit.pth                  # Trained ViT checkpoint (0.15 MB)
│   └── clip_linear_classifier.pth     # Trained CLIP linear probe head (0.02 MB)
├── docs/
│   └── experiments_overview.md        # Detailed guide to every script & experiment
├── evaluation/
│   ├── compare_clip_cnn_errors.py
│   ├── compare_parameters.py
│   ├── confusion_matrix_cnn.py
│   ├── confusion_matrix_fnn.py
│   ├── confusion_matrix_vit.py
│   ├── evaluate_cnn.py
│   ├── evaluate_fnn.py
│   └── evaluate_vit.py
├── experiments/
│   ├── clip/                          # Contrastive learning, zero-shot, prompt & layer analyses
│   ├── cnn/                           # Convolutional feature map visualisation
│   ├── fnn/                           # Tensor intro, DataLoader check, error inspection
│   └── vit/
│       ├── analysis/                  # Attention maps, patch similarity & PCA
│       └── components/                # Standalone ViT & attention building blocks
├── inference/
│   ├── predict_image.py               # External handwritten-digit image CLI (CNN)
│   └── predict_mnist_fnn.py           # MNIST test-sample prediction (FNN)
├── models/
│   ├── __init__.py
│   ├── cnn.py                         # MNIST_CNN
│   ├── fnn.py                         # MNISTClassifier
│   ├── transformer_encoder.py         # TransformerEncoderBlock
│   └── vit.py                         # VisionTransformer
├── results/
│   └── .gitkeep                       # Directory for saved plots and experiment outputs
├── test_images/                       # Sample external handwritten-digit images (5 files)
│   ├── 1.jpg
│   ├── 2.jpg
│   ├── 4.jpg
│   ├── 7.jpg
│   └── 9.jpg
└── training/
    ├── train_clip_linear_probe.py
    ├── train_cnn.py
    ├── train_fnn.py
    └── train_vit.py
```

*(Local-only directories/files excluded by `.gitignore`: `.venv/`, `data/`, and `checkpoints/clip_test_embeddings.pth`.)*

---

## Future Development Roadmap

- **Robust External Preprocessing**: Add automatic thresholding, bounding-box cropping, aspect-ratio-preserving padding, and centre-of-mass alignment to `inference/predict_image.py` to better match MNIST normalisation on arbitrary photos.
- **Controlled Ablations & Seeds**: Standardise random seeds, validation splits, data augmentation, and learning-rate schedules across FNN, CNN, and ViT experiments to enable controlled comparisons.
- **Automated Plot Exporting**: Add `--save-dir results/` options to confusion matrix, feature-map, attention, and CLIP layer-analysis scripts.
- **Expanded Out-of-Distribution Evaluation**: Build a larger, systematically labelled external handwritten-digit evaluation set beyond the initial 6 manual test images.
- **Interactive Inference Demo**: Package the primary CNN inference pipeline into a lightweight web interface or API in a future milestone.
