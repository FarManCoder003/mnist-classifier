# MNIST Digit Classification & Representation Analysis

An educational and experimental PyTorch machine learning repository exploring handwritten-digit classification across four model families — **Feedforward Neural Network (FNN)**, **Convolutional Neural Network (CNN)**, **Vision Transformer (ViT)**, and **Contrastive Language-Image Pretraining (CLIP)** — alongside representation analysis, error comparison, external handwritten-digit image inference, and a containerised FastAPI web demo.

- **Live Demo (Vercel Hobby)**: https://mnist-classifier-phi.vercel.app *(deployed from commit `a36248f` on Fluid Compute, `2 GB` RAM / `1 vCPU`, Python `3.12`; idle instances scale to zero so initial requests may incur a cold-start delay with no guaranteed uptime or response-time SLA)*
- **Primary Model**: `MNIST_CNN` (`206,922` parameters, **98.77%** verified MNIST test accuracy)
- **Technologies Used**: PyTorch (CPU inference & training), NumPy, Pillow, FastAPI, Uvicorn, Vanilla HTML5/CSS3/JavaScript (`<canvas>`), Vercel Functions (Fluid Compute), Docker (`python:3.12-slim`), and Hugging Face `transformers` + `torchvision` (research/CLIP scripts)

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

- **Phase 5 Statistical & Deployment Summary** ([docs/cnn_vs_clip_evaluation.md](docs/cnn_vs_clip_evaluation.md)): On the 10,000-image MNIST test set (`evaluation/phase5_cnn_vs_clip.py`), `MNIST_CNN` outperforms the frozen CLIP linear probe by **`+0.98` percentage points** (a statistically significant difference: exact McNemar $p = 8.41 \times 10^{-10}$, paired bootstrap 95% CI `[+0.67, +1.29]` pp), with lower Brier score/ECE and **`170.1×` faster** single-image end-to-end CPU inference than the full CLIP image pathway (`0.419 ms` vs. `71.206 ms` median). Softmax outputs remain uncalibrated model scores, and these findings apply to the MNIST test distribution rather than general real-world handwriting.

### External Handwritten-Digit Image Testing & Preprocessing Validation

- **Production Default Preprocessing (`--preprocess mnist`, validated `e_row_p15`)**: Reuses `experiments.cnn.preprocessing_refined.preprocess_mnist_refined()` with:
  1. Grayscale conversion (`L`).
  2. Automatic background polarity detection (invert when outer 1-pixel border median `> 127.5`).
  3. Row-wise `15th`-percentile horizontal baseline subtraction (`row_p15`, active for `width >= 32`) to suppress full-width notebook lines while preserving digit crossbars.
  4. Otsu-guided `p98` background floor and `p98` foreground ceiling contrast normalisation (`[0, 1]`).
  5. Foreground thresholding (`norm > 0.15`) + solid edge border-bar stripping (`fill_ratio >= 0.80`) + 8-connected component filtering (`min_rel_area=0.05`, `min_abs_area=3`, detached horizontal rule filter).
  6. Tight bounding-box crop -> aspect-ratio-preserving `LANCZOS` resize (`max(H, W) = 20` px) -> placement on a `28 x 28` black canvas -> integer center-of-mass alignment to `(13.5, 13.5)`.
- **Synthetic Robustness Benchmark (`N = 1,000` stratified MNIST test images, `seed = 42`)**: Across 10 external-style synthetic conditions (`112 x 112` polarity, scale, translation, whitespace, ruled notebook lines, reduced contrast, Gaussian noise, JPEG compression, realistic paper combo), `e_row_p15` achieved **97.62%** macro-average accuracy (**97.68%** across all 12 conditions, **98.00%** on native MNIST, **97.50%** on `notebook_lines`, **97.00%** on `realistic_paper_combo`), compared to **61.28%** external mean for the original `--preprocess baseline` (invert + direct `28 x 28` resize). Full tables are in [docs/preprocessing_refinement_study.md](docs/preprocessing_refinement_study.md).
- **Genuine External Image Check (Qualitative Only)**: Five preserved external images (`narrow_digit_1.jpg`, `curved_digit_2.jpg`, `digit_4_with_a_open_top.jpg`, `digit_7_with_a_crossbar.jpg`, `digit_9.jpg`) are in `test_images/`. All **5** are classified correctly by both `--preprocess mnist` and `--preprocess baseline`, and **6** images were originally tested manually with all 6 predicted correctly.
- **Synthetic vs. Genuine Handwriting Distinction**: Synthetic robustness accuracy (`97.62%`) measures perturbation invariance on MNIST-derived shapes, **not** genuine external handwriting accuracy. Two files in `test_images/` (`narrow_digit_1.jpg`, `digit_9.jpg`) are watermarked stock graphics (`digit_9.jpg` is a seven-segment display), so `test_images/` is a qualitative artefact check rather than a benchmark. To evaluate clean genuine handwritten images, use `experiments/cnn/evaluate_handwriting.py`.

---

## Key Observations & Limitations

### Measured Findings

- **Local spatial features outperform flat pixels and a small single-block ViT under 5-epoch MNIST training**: CNN (`98.77%`) outperformed both the FNN (`97.52%`) and the compact 1-layer ViT (`95.93%`) trained for the same 5 epochs with Adam (`lr=0.001`).
- **Pretrained CLIP struggles zero-shot on MNIST (`35.50%`) but retains highly discriminative visual features (`97.79%` linear probe)**: A linear head trained on frozen 512-dim CLIP image features improved accuracy by `+62.29` percentage points over zero-shot prompting on the stratified benchmark, approaching task-specific CNN accuracy without fine-tuning the vision backbone.
- **Complementary error patterns**: On the 10,000 test images, the CNN and CLIP linear probe disagreed on `256` images (`177` CNN-only correct + `79` CLIP-only correct) and shared only `44` joint errors.

### Preliminary Observations & Hypotheses (Unverified / Not Measured at Scale)

- **Why ViT trailed CNN (`95.93%` vs. `98.77%`)**: Likely reflects the lack of convolutional spatial inductive bias, small model/epoch budget (1 encoder block, 38,602 parameters, 5 epochs), and absence of data augmentation — this architectural explanation is a hypothesis rather than a controlled ablation result.
- **Why CLIP zero-shot underperformed**: CLIP was pretrained on natural web image-text pairs (with `224 x 224` RGB inputs), whereas MNIST consists of low-resolution `28 x 28` centred grayscale strokes; furthermore, zero-shot softmax probabilities depend on the candidate prompt set and learned logit scale (explored in `experiments/clip/`).
- **External image preprocessing limitations**: While `--preprocess mnist` (`e_row_p15`) handles clean, low-contrast, noisy, off-centre, inverted, and horizontally ruled inputs much more reliably than `--preprocess baseline`, `row_p15` assumes ruled lines are approximately horizontal (lines tilted beyond a few degrees cross multiple rows), strong uneven shadows/lighting gradients are not locally normalised, and CNN softmax outputs remain **uncalibrated model scores** rather than calibrated probabilities.
- **Native MNIST evaluation separation**: Native `28 x 28` MNIST evaluation (`evaluation/evaluate_cnn.py`, `98.77%`) uses raw `transforms.ToTensor()` directly; external preprocessing (`--preprocess mnist`, `98.00%` on native MNIST) is intentionally scoped only to external-image inference (`inference/predict_image.py`).

---

## Installation

### Prerequisites

- **Python**: `3.10+` (developed and verified locally — including clean-environment reproducibility — on **Python 3.14.7**; `Dockerfile` targets **`python:3.12-slim`**)
- **`git`**
- **Docker Desktop / Docker Engine** *(optional, required only for container builds)*

### Setup

#### Windows (PowerShell)

```powershell
# Full research + web environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Or minimal CPU-only web backend + UI environment (clean-env verified)
python -m venv .venv-web
.\.venv-web\Scripts\Activate.ps1
pip install -r requirements-web.txt
```

#### macOS / Linux

```bash
# Full research + web environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Or minimal CPU-only web backend + UI environment
python3 -m venv .venv-web
source .venv-web/bin/activate
pip install -r requirements-web.txt
```

> **Platform notes**:
> - In a clean isolated Windows Python `3.14.7` virtualenv, `pip install -r requirements-web.txt` installed `torch==2.15.0+cpu`, `numpy==2.5.5`, `pillow==13.0.0`, `fastapi==0.168.0`, `uvicorn==0.56.0`, and `python-multipart==0.0.34` with zero `matplotlib`, `torchvision`, or `transformers` dependencies, and served `/` and all API endpoints cleanly.
> - `Dockerfile` explicitly installs `torch` from `https://download.pytorch.org/whl/cpu` prior to `requirements-web.txt` so Linux container builds avoid CUDA wheel pulls from PyPI.
> - **Note on `transformers` version**: The CLIP embedding extraction scripts read `output.pooler_output` from `CLIPModel.get_image_features(...)`, which expects `transformers>=5.0.0` (tested on `transformers==5.27.0`).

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
# Predict a sample image with the default MNIST-aligned preprocessing (e_row_p15)
python inference/predict_image.py --image test_images/digit_7_with_a_crossbar.jpg

# Run headless / CLI-only without opening a plot window
python inference/predict_image.py --image test_images/digit_4_with_a_open_top.jpg --no-plot

# Compare with the original baseline preprocessing (invert + direct 28x28 resize)
python inference/predict_image.py --image test_images/digit_7_with_a_crossbar.jpg --preprocess baseline --no-plot
```

Optional flags for `inference/predict_image.py`:
- `--image`: Path to a handwritten-digit image (default: `test_images/digit_7_with_a_crossbar.jpg`)
- `--checkpoint`: Path to CNN weights (default: `checkpoints/mnist_cnn.pth`)
- `--preprocess`: Preprocessing pipeline — `mnist` (default, validated `e_row_p15` pipeline) or `baseline` (original invert + `28 x 28` resize)
- `--no-plot`: Print predicted digit and softmax scores without rendering a matplotlib window

Standalone preprocessing & validation ([inference/preprocessing.py](inference/preprocessing.py)):
- **Decoupled runtime**: `inference/preprocessing.py` and `inference/predict_image.py` depend only on PyTorch, NumPy, and Pillow for inference (no `experiments.*`, `torchvision`, or `matplotlib` unless plotting).
- **RGBA / transparency compositing**: `RGBA`, `LA`, and palette-based transparent PNGs (`P` with `transparency`) are composited onto an opaque white (`255`) background for dark/colored strokes (such as HTML5 canvas exports) or black (`0`) for white strokes before grayscale conversion.
- **Empty-image validation**: Rejects fully transparent images, uniform/blank white or black canvases (`dynamic_range < 10.0` or `std < 1.5`), and blank ruled-paper images lacking digit foreground (`EmptyImageError`), rather than predicting arbitrary digits. *(Limitation: images containing strong non-digit ink clutter or heavy shadows/noise exceeding those contrast bounds will still pass to the classifier.)*

Run the automated inference and web API tests (requires `pytest`):

```bash
python -m pytest -v tests/test_inference.py tests/test_api.py
```

### 4. Run the Web Application (FastAPI + Interactive UI)

The repository includes a lightweight web interface (`static/`) integrated with a CPU-only FastAPI backend (`app/main.py`) serving `MNIST_CNN`:

- **Features**:
  - Interactive HTML5 `<canvas>` drawing pad (mouse & touch) and drag-and-drop image upload (`PNG`, `JPEG`, `WebP`, max `5 MB`, max `2048 x 2048 px`).
  - Preprocessing mode selector (`mnist` recommended `e_row_p15` pipeline or `baseline`).
  - Prominent predicted digit, exact `28 x 28` preprocessed CNN input preview, 10-class bar chart explicitly labelled **Softmax output (uncalibrated)**, live API health indicator, and structured error handling (`400`, `413`, `422`, `503`).
- **Install web-only dependencies** (if not using the full research `requirements.txt`):

```bash
pip install -r requirements-web.txt
```

- **Start the application locally from the repository root**:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Once running locally (or against the live deployment at https://mnist-classifier-phi.vercel.app):
- **Web Interface**: http://127.0.0.1:8000/ (Live: https://mnist-classifier-phi.vercel.app/)
- **OpenAPI / Swagger Docs**: http://127.0.0.1:8000/docs (Live: https://mnist-classifier-phi.vercel.app/docs)
- **API Endpoints**:
  - `GET /api/health` — returns service status (`"ok"` / `"unavailable"`), `model_loaded`, `model` (`"MNIST_CNN"`), `device` (`"cpu"`), and `preprocessing_modes` (`["mnist", "baseline"]`).
  - `POST /api/predict` — accepts `multipart/form-data` (`file` in PNG/JPEG/WebP up to `5 MB` locally / `4.5 MB` Vercel request-body cap, and `2048 x 2048 px`, plus optional `preprocessing_mode` = `"mnist"` [default, `e_row_p15`] or `"baseline"`). Returns `predicted_digit`, 10 uncalibrated softmax `scores` (`0`–`9`, not calibrated correctness probabilities), `preprocessing_mode`, base64 `preprocessed_image` (`28 x 28` grayscale PNG), and `model`.

- **Example API Usage**:

```bash
# Check backend health and model status
curl -s https://mnist-classifier-phi.vercel.app/api/health

# Run CNN inference using the default MNIST-aligned preprocessing ('mnist' / e_row_p15)
curl -s -X POST https://mnist-classifier-phi.vercel.app/api/predict \
  -F "file=@test_images/digit_7_with_a_crossbar.jpg" \
  -F "preprocessing_mode=mnist"

# Compare with baseline preprocessing ('baseline')
curl -s -X POST https://mnist-classifier-phi.vercel.app/api/predict \
  -F "file=@test_images/digit_7_with_a_crossbar.jpg" \
  -F "preprocessing_mode=baseline"
```

- **Deployment Architecture (Vercel Hobby + Portable Docker)**:
  - **Vercel Hobby (`$0`, Active Live Deployment)**: Native Python `3.12` FastAPI Function running on **Fluid Compute** (`2 GB` RAM / `1 vCPU`, `300s` max duration, `iad1` region), configured via [pyproject.toml](pyproject.toml) (CPU-only `torch` index + `entrypoint = "app.main:app"`), [vercel.json](vercel.json) (`fluid: true` + `excludeFiles`), and [.vercelignore](.vercelignore), with `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` (Large Functions beta, up to `5 GB` bundle), `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`. `checkpoints/mnist_cnn.pth` (`0.79 MB`) is loaded once at FastAPI `lifespan` startup.
  - **Portable Docker Container (Optional Local / Self-Host)**: [Dockerfile](Dockerfile) (`python:3.12-slim`, non-root `appuser`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `exec uvicorn` bound to `0.0.0.0:${PORT:-8000}` with `--workers 1 --proxy-headers --limit-concurrency 2`, `$PORT`-aware `HEALTHCHECK`) and [.dockerignore](.dockerignore) (excludes `.venv/`, `data/`, `results/`, experiments, tests, and non-CNN checkpoints).
  - **Build and run Docker locally**:

```bash
docker build -t mnist-classifier:render-test .
docker run --rm --memory=512m --memory-swap=512m --cpus=0.5 -e PORT=10000 -p 10000:10000 mnist-classifier:render-test
```

  - **Verification status**:
    - **Local environment (`.venv` & isolated clean virtualenv)**: Verified FastAPI lifespan loading, `GET /`, `GET /static/*`, `GET /api/health`, `GET /docs`, `POST /api/predict` on all 5 `test_images/` in both modes, `46/46` pytest tests (`tests/test_api.py`, `tests/test_evaluation_metrics.py`, `tests/test_inference.py`), and browser error-state/recovery checks.
    - **Linux Docker (`python:3.12-slim`, `512 MB` RAM, `PORT=10000`)**: Verified non-root `appuser`, `exec uvicorn` as PID 1, `healthy` Docker healthcheck, `GET /`, `/static/*`, `/api/health`, `2048 x 2048` prediction acceptance (`200`), `2049 x 2049` rejection (`400`), clean SIGTERM exit (`0`), `284.4 MiB` cgroup peak memory with `OOMKilled=false`, and `40/40` pytest tests inside the container when test fixtures are mounted.
    - **Live Vercel (`https://mnist-classifier-phi.vercel.app`, commit `a36248f`)**: Verified `GET /api/health` (`200`), `GET /` (`200`), `GET /static/styles.css` (`200`), `GET /static/app.js` (`200`), `GET /docs` (`200`), and all `10` sequential `POST /api/predict` requests across the `5` preserved `test_images/` (`mnist` and `baseline` modes: `10/10` expected digits matched, `10` scores summing to `1.000000`, `28 x 28` grayscale previews). *(Qualitative sanity check only — 5 preserved images do not constitute a statistically representative real-world accuracy benchmark.)*

### Deployment Platform Assessment

| Option | CPU / Memory Fit | Free Tier & Cold Starts | Deployment & Maintenance | Portfolio Suitability |
|---|---|---|---|---|
| **Vercel Hobby (Fluid Compute)** *(Current Live Deployment)* | Native FastAPI Python `3.12` with `2 GB` RAM / `1 vCPU` and `5 GB` Large Functions bundle (`VERCEL_SUPPORT_LARGE_FUNCTIONS=1`) | `$0/month` Hobby tier; scales to zero when idle (cold start reloads PyTorch + checkpoint); `4.5 MB` request body limit | Very low — auto-deploys from GitHub via [pyproject.toml](pyproject.toml) + [vercel.json](vercel.json) | Active live portfolio demo |
| **Hugging Face Spaces (Docker)** | `cpu-basic` (`16 GB` RAM) provides larger headroom if PyTorch workloads grow | Free tier with sleep after inactivity; single container cold start | Very low — deploys directly from [Dockerfile](Dockerfile) | Strong alternative if higher RAM headroom is needed |
| **Render Free (Docker)** *(Retired)* | `512 MB` RAM requires `--workers 1`, `--limit-concurrency 2`, and `2048 x 2048` cap (`284.4 MiB` measured peak) | Free tier sleeps after inactivity with tighter RAM headroom than Vercel Hobby | Low — deploys directly from [Dockerfile](Dockerfile) | Superseded by Vercel Hobby (`4×` RAM headroom) |

### Web & Deployment Limitations

- **Scale-to-zero cold starts & no SLA**: Vercel Hobby instances scale to zero after inactivity, causing temporary cold-start delays while Python, PyTorch, and `MNIST_CNN` load; no guaranteed uptime or response-time SLA applies.
- **Payload & concurrency limits**: Vercel Functions enforce a **`4.5 MB` request/response body cap** (while [app/main.py](app/main.py) and [static/app.js](static/app.js) allow up to `5 MB` locally). In Docker deployments, `--limit-concurrency 2` protects `512 MB` RAM hosts against concurrent large uploads.
- **Uncalibrated scores & qualitative samples**: Softmax values returned by `/api/predict` are raw uncalibrated scores, and the 5 `test_images/` files are a qualitative check (2 files — `narrow_digit_1.jpg` and `digit_9.jpg` — are watermarked stock graphics), not a statistical benchmark.
- **No built-in rate limiting & licensing**: Only upload size, pixel dimensions (`2048 x 2048`), and platform/container limits apply; no open-source `LICENSE` file has been added yet.

To run FNN inference on an MNIST test-set sample:

```bash
python inference/predict_mnist_fnn.py
```

### 5. Exploratory & Educational Scripts

See [docs/experiments_overview.md](docs/experiments_overview.md) for the full catalogue of all 51 preserved scripts covering FNN foundations, CNN feature maps, ViT component walkthroughs, ViT attention/PCA analysis, and CLIP zero-shot & layer-wise experiments.

---

## Project Structure

```text
mnist-classifier/
├── .dockerignore                      # Excludes .venv, data, results, experiments & non-CNN checkpoints
├── .gitignore
├── .vercelignore                      # Excludes research/test/data & non-CNN checkpoints from Vercel
├── Dockerfile                         # CPU-only container definition for FastAPI + static UI
├── pyproject.toml                     # Vercel Python 3.12 FastAPI config & CPU-only PyTorch source
├── README.md
├── requirements-web.txt               # Production CPU-only web backend dependencies
├── requirements.txt
├── vercel.json                        # Vercel Fluid Compute & excludeFiles config
├── app/
│   ├── __init__.py
│   └── main.py                        # FastAPI server (/api/health, /api/predict, static UI)
├── checkpoints/
│   ├── mnist_fnn.pth                  # Trained FNN checkpoint (0.39 MB)
│   ├── mnist_cnn.pth                  # Trained CNN checkpoint - primary inference model (0.79 MB)
│   ├── mnist_vit.pth                  # Trained ViT checkpoint (0.15 MB)
│   └── clip_linear_classifier.pth     # Trained CLIP linear probe head (0.02 MB)
├── docs/
│   ├── cnn_vs_clip_evaluation.md      # Phase 5.2 statistical, calibration & latency report
│   ├── experiments_overview.md        # Detailed guide to every script & experiment
│   ├── preprocessing_refinement_study.md  # Experiments D, E & 7-way combined evaluation
│   └── preprocessing_robustness_study.md  # Experiments A, B & C robustness study
├── evaluation/
│   ├── compare_clip_cnn_errors.py
│   ├── compare_parameters.py
│   ├── confusion_matrix_cnn.py
│   ├── confusion_matrix_fnn.py
│   ├── confusion_matrix_vit.py
│   ├── evaluate_cnn.py
│   ├── evaluate_fnn.py
│   ├── evaluate_vit.py
│   └── phase5_cnn_vs_clip.py          # Phase 5.2 reproducible CNN vs CLIP evaluation suite
├── experiments/
│   ├── clip/                          # Contrastive learning, zero-shot, prompt & layer analyses
│   ├── cnn/                           # Feature maps & preprocessing robustness experiments
│   ├── fnn/                           # Tensor intro, DataLoader check, error inspection
│   └── vit/
│       ├── analysis/                  # Attention maps, patch similarity & PCA
│       └── components/                # Standalone ViT & attention building blocks
├── inference/
│   ├── predict_image.py               # External handwritten-digit image CLI & reusable CNN helpers
│   ├── predict_mnist_fnn.py           # MNIST test-sample prediction (FNN)
│   └── preprocessing.py               # Standalone e_row_p15 & baseline preprocessing, RGBA & empty checks
├── models/
│   ├── __init__.py
│   ├── cnn.py                         # MNIST_CNN
│   ├── fnn.py                         # MNISTClassifier
│   ├── transformer_encoder.py         # TransformerEncoderBlock
│   └── vit.py                         # VisionTransformer
├── results/
│   └── .gitkeep                       # Directory for saved plots and experiment outputs
├── static/
│   ├── app.js                         # Canvas drawing, file upload, and API UI logic
│   ├── index.html                     # Lightweight web interface
│   └── styles.css                     # Responsive UI styling
├── test_images/                       # Sample external images (5 files; qualitative checks)
│   ├── curved_digit_2.jpg
│   ├── digit_4_with_a_open_top.jpg
│   ├── digit_7_with_a_crossbar.jpg
│   ├── digit_9.jpg
│   └── narrow_digit_1.jpg
├── tests/
│   ├── test_api.py                    # Automated FastAPI & static UI pytest suite
│   ├── test_evaluation_metrics.py     # Automated unit tests for Phase 5.2 statistical metrics
│   └── test_inference.py              # Automated pytest suite for inference & preprocessing
└── training/
    ├── train_clip_linear_probe.py
    ├── train_cnn.py
    ├── train_fnn.py
    └── train_vit.py
```

*(Local-only directories/files excluded by `.gitignore`: `.venv/`, `data/`, and `checkpoints/clip_test_embeddings.pth`.)*

---

## Future Development Roadmap

- **Extended External Preprocessing**: Add deskewing / local illumination normalisation to handle tilted notebook lines and heavy camera shadows on real photos.
- **Controlled Ablations & Seeds**: Standardise random seeds, validation splits, data augmentation, and learning-rate schedules across FNN, CNN, and ViT experiments to enable controlled comparisons.
- **Automated Plot Exporting**: Add `--save-dir results/` options to confusion matrix, feature-map, attention, and CLIP layer-analysis scripts.
- **Expanded Out-of-Distribution Evaluation**: Collect a clean, non-watermarked genuine external handwritten-digit benchmark and evaluate it with `experiments/cnn/evaluate_handwriting.py`.
- **Interactive Inference Demo**: Completed locally (`app/main.py` + `static/`), verified in a `512 MB` Linux Docker container, and deployed live on Vercel Hobby (`https://mnist-classifier-phi.vercel.app`). Adding a UI screenshot to the README and an open-source `LICENSE` remain for a future portfolio polish step.
