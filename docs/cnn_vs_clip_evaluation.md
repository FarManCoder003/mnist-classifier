# Phase 5.2 Evaluation Report: MNIST CNN vs. Frozen CLIP Linear Probe

## 1. Research Question and Motivation

**Research question**: Does `MNIST_CNN` provide a statistically meaningful accuracy advantage over the frozen `openai/clip-vit-base-patch32` linear-probe classifier on the `10,000` MNIST test examples, and how do their per-class errors, softmax calibration, model complexity, and CPU inference latency compare?

Previously, [evaluation/compare_clip_cnn_errors.py](../evaluation/compare_clip_cnn_errors.py) reported aggregate test accuracies (`98.77%` vs. `97.79%`) and paired overlap counts (`9,700` / `177` / `79` / `44`), but lacked persisted per-sample probability outputs, hypothesis tests, confidence intervals, per-class F1 scores, calibration analysis, and controlled CPU latency measurements. This study implements a deterministic, non-retraining evaluation pipeline ([evaluation/phase5_cnn_vs_clip.py](../evaluation/phase5_cnn_vs_clip.py)) to test those claims rigorously.

---

## 2. Model Descriptions

Both models are evaluated strictly from existing frozen checkpoints on CPU without retraining or hyperparameter changes:

- **Primary Task-Specific Model (`MNIST_CNN`)** — [models/cnn.py](../models/cnn.py), checkpoint [checkpoints/mnist_cnn.pth](../checkpoints/mnist_cnn.pth):
  - Architecture: `Conv2d(1->16, 3x3, pad=1) -> ReLU -> MaxPool(2) -> Conv2d(16->32, 3x3, pad=1) -> ReLU -> MaxPool(2) -> Flatten -> Linear(1568, 128) -> ReLU -> Linear(128, 10)`.
  - Trained from scratch on 60,000 MNIST training examples (`5` epochs, `Adam(lr=0.001)`, batch size `64`). All `206,922` parameters were trainable during training and remain frozen during evaluation.
- **Frozen CLIP + Linear Probe** — backbone `openai/clip-vit-base-patch32` + `nn.Linear(512, 10)` head ([checkpoints/clip_linear_classifier.pth](../checkpoints/clip_linear_classifier.pth)):
  - Vision backbone (`vision_model` + `visual_projection`) is completely frozen (`requires_grad=False`) and extracts 512-dimensional `pooler_output` features.
  - Only the 10-way linear classifier (`5,130` parameters: `512×10` weights + `10` biases) was trained (`15` epochs, `Adam(lr=0.001)`, batch size `256`, `torch.manual_seed(42)`).
  - The CLIP text encoder (`text_model`, `text_projection`, `logit_scale`) is unused in linear-probe inference and excluded from image-pathway parameter counts.

---

## 3. Dataset, Preprocessing, and Cache Verification

- **Dataset**: Standard `torchvision.datasets.MNIST(train=False)` split (`10,000` test images, `10` digit classes `0`–`9`), loaded sequentially with `shuffle=False` and original indices `0..9999` preserved.
- **Model-specific preprocessing (by design)**:
  - **CNN**: `28×28` single-channel grayscale tensor via `transforms.ToTensor()`, scaled to `[0, 1]`, shape `(1, 28, 28)`.
  - **CLIP**: `28×28` PIL image processed by `CLIPProcessor("openai/clip-vit-base-patch32")` (RGB conversion, bicubic resize/center-crop to `224×224`, CLIP channel normalisation) before extracting `clip.get_image_features(**inputs).pooler_output`.
- **Cached embedding verification**:
  - `checkpoints/clip_test_embeddings.pth` (`float32`, shape `(10000, 512)`) matched MNIST test labels element-for-element (`torch.equal == True`).
  - A deterministic 20-image stratified spot-check (`2` per digit, `seed=42`, indices recorded in [metadata.json](../results/phase5_evaluation/metadata.json)) comparing cached embeddings against freshly computed local `CLIPModel` `pooler_output` vectors measured `max_abs_diff = 1.907e-6`, `mean_abs_diff = 1.244e-8`, and `min_cosine_similarity = 0.99999952`.

---

## 4. Experimental Methodology & Reproducibility Metadata

- **Runtime environment**: Python `3.14.7`, PyTorch `2.15.0+cpu`, NumPy `2.5.5`, Transformers `5.27.0`, CPU (`device="cpu"`), `model.eval()`, `torch.inference_mode()`, `batch_size=128`, `seed=42`.
- **Artifact SHA-256 digests**:
  - `checkpoints/mnist_cnn.pth`: `8930f1eb543b335b16b78852de3946f24732cd5f19b05805aa75214b067c7a6e`
  - `checkpoints/clip_linear_classifier.pth`: `c0af698d0251ebb2be49e178a8e533e00cc5fe0c10f025a140fa32a69666d943`
  - `checkpoints/clip_test_embeddings.pth`: `a17c6f02ca57c46cbc824d929be48f532556f1acd7ba8379666915b2a7387bac`
- Full configuration details are saved in [results/phase5_evaluation/metadata.json](../results/phase5_evaluation/metadata.json).

---

## 5. Statistical Methods

Implemented directly in pure Python stdlib and NumPy ([evaluation/phase5_cnn_vs_clip.py](../evaluation/phase5_cnn_vs_clip.py)) and verified via unit tests ([tests/test_evaluation_metrics.py](../tests/test_evaluation_metrics.py)):

1. **Classification metrics**: Overall accuracy/error rate, `10×10` confusion matrix, per-class precision, recall, F1, and error rate, plus macro-averaged and support-weighted precision, recall, and F1 (zero-predicted-count classes return `0.0`).
2. **Paired McNemar test** on sample-aligned correctness vectors `(cnn_ok, clip_ok)`:
   - Exact two-sided binomial p-value computed in log-space with `math.lgamma`: $p = \min(1,\, 2 \sum_{i=0}^{\min(b,c)} \binom{b+c}{i} 0.5^{b+c})$.
   - Continuity-corrected chi-square statistic: $\chi^2_{\text{cc}} = \max(0, |b - c| - 1)^2 / (b + c)$ with $p = \text{erfc}(\sqrt{\chi^2_{\text{cc}} / 2})$ (exact $\chi^2_1$ tail).
3. **Paired bootstrap confidence intervals**: `10,000` bootstrap resamples (`seed=42`) drawing **shared sample indices** of length `10,000` with replacement (`np.random.default_rng(42)`) for both models simultaneously, taking 2.5th and 97.5th percentiles for accuracy difference and macro-F1 difference.
4. **Calibration**: Multiclass Brier score ($\frac{1}{N}\sum_i \sum_k (p_{ik} - y_{ik})^2$), NLL ($-\frac{1}{N}\sum_i \log \max(p_{i,y_i}, 10^{-12})$), and `15`-bin Expected Calibration Error (ECE) where bin `0` covers `[0.0, 1/15]`, bins `1..14` cover `(low, high]`, and empty bins (`count=0`) contribute `0.0` weight.

---

## 6. Verified Results

### A. Previously Verified Metrics vs. Newly Reproduced Summary

| Metric | Previously Reported | Phase 5.2 Reproduced |
|---|---:|---:|
| CNN Test Accuracy | 98.77% | **98.77%** (`9,877 / 10,000`) |
| CLIP Linear-Probe Accuracy | 97.79% | **97.79%** (`9,779 / 10,000`) |
| Both Correct | 9,700 | **9,700** |
| CNN Correct, CLIP Incorrect ($b$) | 177 | **177** |
| CLIP Correct, CNN Incorrect ($c$) | 79 | **79** |
| Both Incorrect | 44 | **44** |

### B. Newly Generated Aggregate & Statistical Comparison Metrics

| Comparison / Metric | `MNIST_CNN` | Frozen CLIP + Linear Probe | Difference / Test Result |
|---|---:|---:|---|
| **Accuracy / Error Rate** | `98.77%` / `1.23%` | `97.79%` / `2.21%` | **`+0.98` percentage points** (`-0.98` pp error) |
| **Macro Precision / Recall / F1** | `0.9877` / `0.9876` / `0.9876` | `0.9779` / `0.9777` / `0.9778` | **`+0.9821` pp** macro-F1 |
| **Weighted Precision / Recall / F1** | `0.9878` / `0.9877` / `0.9877` | `0.9779` / `0.9779` / `0.9779` | `+0.9815` pp weighted-F1 |
| **McNemar Exact Binomial $p$-value** | — | — | **`8.4089 × 10⁻¹⁰`** ($b=177, c=79$) |
| **McNemar Continuity-Corrected $\chi^2$ ($p$-value)** | — | — | **`36.7539`** (**`1.3402 × 10⁻⁹`**) |
| **Paired Bootstrap 95% CI (Accuracy Diff)** | — | — | **`[+0.67, +1.29]` pp** (`mean +0.98` pp, `std 0.16` pp) |
| **Paired Bootstrap 95% CI (Macro-F1 Diff)** | — | — | **`[+0.67, +1.29]` pp** (`[0.6659, 1.2940]` pp) |
| **Total Prediction Disagreements (`CNN != CLIP`)** | — | — | `274` images (`177 + 79 + 18` differing shared errors) |

Both exact McNemar ($p = 8.41 \times 10^{-10}$) and continuity-corrected McNemar ($\chi^2 = 36.75, p = 1.34 \times 10^{-9}$), together with paired bootstrap 95% percentile confidence intervals excluding zero (`[+0.67, +1.29]` pp for both accuracy difference and macro-F1 difference over shared test-set resamples), show that `MNIST_CNN`'s observed `+0.98` pp advantage on the 10,000-image MNIST test set is **statistically significant** against test-set sampling variability for these two fixed checkpoints.

**Statistical vs. practical significance**: A very small $p$-value reflects low sampling variance across 10,000 paired examples and does not by itself determine practical importance. In practical deployment terms, `+0.98` pp cuts the MNIST test error rate by `44.3%` relative (`2.21%` -> `1.23%`, `98` fewer errors) while simultaneously achieving `170.1×` faster end-to-end CPU inference and `424.6×` fewer image-pathway parameters — making the CNN clearly preferable for MNIST-like CPU deployment. Conversely, whether a `+0.98` pp gap matters for other tasks depends on error cost, domain shift, and available compute.

### C. Per-Class Precision, Recall, F1, and Error Rate

Full precision CSV is saved in [results/phase5_evaluation/per_class_metrics.csv](../results/phase5_evaluation/per_class_metrics.csv).

| Digit | Support | CNN Precision | CNN Recall | CNN F1 | CNN Err % | CLIP Precision | CLIP Recall | CLIP F1 | CLIP Err % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | 980 | 0.9889 | 0.9980 | 0.9934 | 0.20% | 0.9827 | 0.9867 | 0.9847 | 1.33% |
| `1` | 1,135 | 0.9878 | 0.9982 | 0.9930 | 0.18% | 0.9842 | 0.9903 | 0.9873 | 0.97% |
| `2` | 1,032 | 0.9932 | 0.9903 | 0.9918 | 0.97% | 0.9639 | 0.9845 | 0.9741 | 1.55% |
| `3` | 1,010 | 0.9980 | 0.9703 | 0.9839 | 2.97% | 0.9724 | **0.9772** | 0.9748 | **2.28%** |
| `4` | 982 | 0.9939 | 0.9878 | 0.9908 | 1.22% | 0.9818 | 0.9868 | 0.9843 | 1.32% |
| `5` | 892 | 0.9714 | 0.9899 | 0.9806 | 1.01% | 0.9796 | 0.9697 | 0.9746 | 3.03% |
| `6` | 958 | 0.9926 | 0.9864 | 0.9895 | 1.36% | 0.9760 | 0.9760 | 0.9760 | 2.40% |
| `7` | 1,028 | 0.9825 | 0.9835 | 0.9830 | 1.65% | 0.9832 | 0.9679 | 0.9755 | 3.21% |
| `8` | 974 | 0.9928 | 0.9846 | 0.9887 | 1.54% | 0.9754 | 0.9784 | 0.9769 | 2.16% |
| `9` | 1,009 | 0.9755 | 0.9871 | 0.9813 | 1.29% | 0.9798 | 0.9594 | 0.9695 | 4.06% |

*(CNN leads on 9 of 10 digits in F1 and recall, whereas CLIP achieves higher recall/lower error rate specifically on digit `3`: `97.72%` vs. `97.03%`.)*

---

## 7. Calibration Findings

Generated from raw 10-class softmax outputs (`n_bins=15`, saved in [results/phase5_evaluation/calibration_metrics.json](../results/phase5_evaluation/calibration_metrics.json) and plotted in `results/phase5_evaluation/reliability_diagrams.png`):

### Aggregate Summary vs. Bin-Level Metrics

| Metric | `MNIST_CNN` | Frozen CLIP Linear Probe |
|---|---:|---:|
| **Multiclass Brier Score** (lower is better) | **`0.01869`** | `0.03604` |
| **Negative Log-Likelihood (NLL)** (lower is better) | **`0.03705`** | `0.08611` |
| **15-bin ECE** (sample-weighted, lower is better) | **`0.00319`** | `0.02642` |
| **Max Calibration Error (MCE)** (unweighted worst non-empty bin) | `0.63170` *(1 sample in `(0.3333, 0.4000]`)* | `0.42438` *(3 samples in `(0.2000, 0.2667]`)* |
| **Aggregate Mean Max Softmax vs. Empirical Accuracy** | `0.9900` vs. `0.9877` (`-0.23` pp `acc - conf`) | `0.9515` vs. `0.9779` (`+2.64` pp `acc - conf`) |

### Bin-Level Verification (`15` Equal-Width Confidence Bins)

Verified directly against [results/phase5_evaluation/calibration_metrics.json](../results/phase5_evaluation/calibration_metrics.json) and `results/phase5_evaluation/reliability_diagrams.png` (`Δ = empirical_accuracy − avg_confidence`; positive `Δ` indicates empirical accuracy exceeds mean softmax score in that bin, negative `Δ` indicates overconfidence):

| Bin | Interval | CNN `n` | CNN Conf | CNN Acc | CNN `Δ` | CLIP `n` | CLIP Conf | CLIP Acc | CLIP `Δ` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0–2` | `[0.0000, 0.2000]` | 0 | — | — | — | 0 | — | — | — |
| `3` | `(0.2000, 0.2667]` | 0 | — | — | — | 3 | `0.2423` | `0.6667` | `+0.4244` *(MCE)* |
| `4` | `(0.2667, 0.3333]` | 1 | `0.2959` | `0.0000` | `-0.2959` | 18 | `0.3086` | `0.3333` | `+0.0248` |
| `5` | `(0.3333, 0.4000]` | 1 | `0.3683` | `1.0000` | `+0.6317` *(MCE)* | 30 | `0.3665` | `0.4000` | `+0.0335` |
| `6` | `(0.4000, 0.4667]` | 8 | `0.4378` | `0.6250` | `+0.1872` | 52 | `0.4375` | `0.5962` | `+0.1586` |
| `7` | `(0.4667, 0.5333]` | 24 | `0.5147` | `0.4583` | `-0.0563` | 98 | `0.5016` | `0.5306` | `+0.0290` |
| `8` | `(0.5333, 0.6000]` | 32 | `0.5708` | `0.5313` | `-0.0395` | 105 | `0.5673` | `0.6190` | `+0.0517` |
| `9` | `(0.6000, 0.6667]` | 31 | `0.6420` | `0.7097` | `+0.0676` | 102 | `0.6365` | `0.8039` | `+0.1674` |
| `10` | `(0.6667, 0.7333]` | 34 | `0.7010` | `0.5294` | `-0.1715` | 124 | `0.7035` | `0.8871` | `+0.1836` |
| `11` | `(0.7333, 0.8000]` | 49 | `0.7699` | `0.6735` | `-0.0964` | 183 | `0.7706` | `0.8907` | `+0.1201` |
| `12` | `(0.8000, 0.8667]` | 52 | `0.8386` | `0.7692` | `-0.0693` | 296 | `0.8361` | `0.9662` | `+0.1301` |
| `13` | `(0.8667, 0.9333]` | 117 | `0.9055` | `0.8718` | `-0.0337` | 693 | `0.9056` | `0.9870` | `+0.0814` |
| `14` | `(0.9333, 1.0000]` | 9,651 | `0.9983` | `0.9976` | `-0.0007` | 8,296 | `0.9882` | `0.9988` | `+0.0106` |

**Interpretation (distinguishing aggregate, bin-level, ECE, and MCE)**:
- **Aggregate confidence vs. accuracy**: Mean max softmax alone can hide opposing errors across bins. Here, `MNIST_CNN`'s mean confidence (`99.00%`) slightly exceeds accuracy (`98.77%`), while the CLIP linear probe's mean confidence (`95.15%`) sits `2.64` pp below its accuracy (`97.79%`).
- **Bin-level calibration**:
  - For **`MNIST_CNN`**, low-count bins `4–6` (`n=1, 1, 8`) fluctuate sharply; among populated uncertain-to-high bins, `7–8` (`n=24, 32`) and `10–13` (`n=34, 49, 52, 117`) are consistently **overconfident** (`Δ` from `-0.0337` to `-0.1715`), bin `9` (`n=31`) is slightly underconfident (`+0.0676`), and bin `14` (`n=9,651`, `96.51%` of data) is closely aligned (`-0.0007`).
  - For the **CLIP linear probe**, every non-empty bin `3–14` lies **above** the calibration diagonal (`Δ > 0`) — confirming at the bin level (not merely in aggregate) that the frozen-feature linear head assigns conservative softmax scores, most pronounced across populated bins `9–13` (`n=102–693`, `Δ` from `+0.0814` to `+0.1836`) and narrowing to `+0.0106` in bin `14` (`n=8,296`, `82.96%` of data).
- **ECE vs. MCE**: Sample-weighted **ECE** is dominated by bin `14` (`MNIST_CNN`: `0.00319`; CLIP: `0.02642`). By contrast, unweighted **MCE** is driven by tiny low-confidence bins (`MNIST_CNN`: `0.63170` from `n=1` in bin `5`; CLIP: `0.42438` from `n=3` in bin `3`) and therefore reflects worst-case sparse-bin variance rather than typical miscalibration.
- **Important caveat**: Raw softmax outputs remain **uncalibrated model scores**. Neither model's scores should be treated as calibrated probabilities on individual uncertain predictions or shifted/external handwritten inputs without post-hoc calibration (e.g., temperature scaling) fitted on a held-out validation split.

---

## 8. Computational Comparison (Complexity & CPU Latency)

### Model Parameter Counts (Image Inference Pathway Only)

| Model | Trainable Parameters | Frozen Image-Pathway Parameters | Total Image-Pathway Parameters | Excluded Unused Parameters |
|---|---:|---:|---:|---:|
| **`MNIST_CNN`** | `206,922` | `0` | **`206,922`** | — |
| **Frozen CLIP + Linear Probe** | `5,130` (`nn.Linear(512, 10)`) | `87,849,216` (`87,456,000` `vision_model` + `393,216` `visual_projection`) | **`87,854,346`** (`424.6×` CNN) | `63,428,097` (`text_model`, `text_projection`, `logit_scale`) |

### CPU Inference Latency (`N = 200` Stratified Subset, `seed = 42`, Batch = `1`)

| Workload Configuration | Warm-up | Median (ms) | p95 (ms) | Mean (ms) | 10k Batch-128 Time (s) |
|---|---:|---:|---:|---:|---:|
| **1. `MNIST_CNN` end-to-end** (`PIL -> ToTensor -> MNIST_CNN -> softmax`) | 10 | **`0.419 ms`** | **`0.647 ms`** | `0.463 ms` | `2.145 s` |
| **2. CLIP linear head only on cached embeddings** *(excludes backbone)* | 10 | `0.036 ms` | `0.041 ms` | `0.035 ms` | `0.0048 s` |
| **3. Full CLIP image pathway** (`PIL -> CLIPProcessor -> ViT-B/32 + proj + head -> softmax`) | 5 | **`71.206 ms`** | **`78.125 ms`** | `70.463 ms` | *(`~11.9 min` est. from `71.2 ms`/img, not run at 10k)* |

Workload 2 measures only a `(1, 512) -> (1, 10)` matrix multiplication on precomputed features and is **not equivalent** to end-to-end inference. In genuine end-to-end CPU image classification, `MNIST_CNN` is **`170.1×` faster** at median single-image latency (`0.419 ms` vs. `71.206 ms`).

---

## 9. Error Analysis

Inspecting `confusion_matrix_cnn.csv`, `confusion_matrix_clip.csv`, and the generated visual grids under `results/phase5_evaluation/`:

- **CNN top confusion pairs (`123` total errors)**:
  1. `Actual 3 -> Predicted 5`: `17` images (responsible for over half of CNN's `30` misses on digit `3`)
  2. `Actual 4 -> Predicted 9`: `10` images
  3. `Actual 7 -> Predicted 9`: `6` images; `Actual 7 -> 1`: `5`; `Actual 7 -> 2`: `5`
- **CLIP linear-probe top confusion pairs (`221` total errors)**:
  1. `Actual 5 -> Predicted 3`: `17` images
  2. `Actual 9 -> Predicted 8`: `12` images (`9 -> 7`: `7`)
  3. `Actual 3 -> Predicted 5`: `11` images
  4. `Actual 7 -> Predicted 2`: `10` images (`7 -> 9`: `8`; `7 -> 4`: `6`)
  5. `Actual 0 -> Predicted 2`: `8` images (`0` times for CNN)
- **Qualitative visual grids saved** (first 16 examples by ascending `sample_id`, or deterministic representatives; not a complete census of all `274` disagreements):
  - `results/phase5_evaluation/error_grid_cnn_only_correct.png` (first 16 of `177`)
  - `results/phase5_evaluation/error_grid_clip_only_correct.png` (first 16 of `79`)
  - `results/phase5_evaluation/error_grid_shared_errors.png` (first 16 of `44`)
  - `results/phase5_evaluation/error_grid_representative_types.png`
  - Side-by-side matrices: `results/phase5_evaluation/confusion_matrices.png`

---

## 10. Limitations

1. **In-distribution scope only**: All metrics apply exclusively to the `10,000`-image MNIST test set and do **not** establish out-of-distribution generalisation to real photographs, messy handwriting, or non-MNIST domains.
2. **Fixed single-seed training checkpoints**: Neither model was trained across multiple random seeds (`train_cnn.py` omits a manual seed); paired statistical tests evaluate prediction differences of the **two delivered checkpoints** over test sampling variability, not training-run variance.
3. **No held-out validation split for calibration/hyperparameters**: Training scripts used fixed constants (`5` vs. `15` epochs, `lr=0.001`) directly against training loss; temperature scaling cannot be fitted on the test set without leakage.
4. **Full CLIP CPU latency subset**: Full CLIP end-to-end latency was timed on a deterministic `200`-image stratified subset (`seed=42`) rather than all `10,000` images to keep CPU benchmarking practical.

---

## 11. Reproducibility Instructions

Run all commands from the repository root (`mnist-classifier/`):

```bash
# 1. Verify statistical & calibration metric unit tests (alongside API/inference tests)
python -m pytest tests/ -v

# 2. Reproduce the full Phase 5.2 comparison, metrics, latency benchmark & plots
python evaluation/phase5_cnn_vs_clip.py
```

*(Note: Requires `checkpoints/mnist_cnn.pth`, `checkpoints/clip_linear_classifier.pth`, `checkpoints/clip_test_embeddings.pth`, local MNIST files in `data/`, and locally cached or downloadable `openai/clip-vit-base-patch32`.)*

---

## 12. Conclusions and Future Experiments

- **Conclusion**: `MNIST_CNN` outperforms the frozen CLIP `ViT-B/32` linear probe on the MNIST test set both **statistically** (`98.77%` vs. `97.79%`, $+0.98$ pp, exact McNemar $p = 8.41 \times 10^{-10}$, paired bootstrap 95% percentile CI `[+0.67, +1.29]` pp) and **practically for MNIST-like CPU deployment** (`44.3%` fewer errors, lower Brier score `0.0187` vs. `0.0360`, lower sample-weighted ECE `0.0032` vs. `0.0264`, `424.6×` fewer image-pathway parameters `206,922` vs. `87,854,346`, and `170.1×` faster end-to-end single-image CPU inference `0.419 ms` vs. `71.206 ms`). Bin-level calibration shows `MNIST_CNN` is nearly aligned in bin `14` (`96.51%` of data) but overconfident across most populated uncertain bins (`7–8`, `10–13`), whereas CLIP is underconfident in every non-empty bin `3–14`. CLIP linear probing remains competitive for a frozen general-purpose vision backbone and avoids `79` of `MNIST_CNN`'s `123` errors (notably improving recall on digit `3`).
- **Future experiments**:
  1. Split the 60,000 MNIST training examples into 50k train / 10k validation to evaluate temperature scaling for both models without test leakage.
  2. Multi-seed training runs (`3–5` seeds) to quantify training-seed variance alongside test-set variance.
  3. Out-of-distribution evaluation comparing `e_row_p15`-preprocessed CNN against CLIP linear probe on genuine external handwritten digits.
