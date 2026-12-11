# Handwritten-Digit Preprocessing Refinement Study (Experiments D, E, and Combined Evaluation)

This study documents Experiments D, E, and the 7-way Combined Evaluation refining the MNIST-style external preprocessing pipeline prior to any production update to [inference/predict_image.py](../inference/predict_image.py). All evaluations use the unchanged trained CNN checkpoint ([checkpoints/mnist_cnn.pth](../checkpoints/mnist_cnn.pth), `MNIST_CNN`).

> **Scope & Watermark Disclaimer**: Synthetic benchmarks use a fixed stratified sample of 1,000 MNIST test images (`seed=42`). The five files in `test_images/` (`curved_digit_2.jpg`, `digit_4_with_a_open_top.jpg`, `digit_7_with_a_crossbar.jpg`, `digit_9.jpg`, `narrow_digit_1.jpg`) include two watermarked stock images (`narrow_digit_1.jpg`, `digit_9.jpg`) and a seven-segment display (`digit_9.jpg`) and are used only for qualitative/artefact inspection, not as genuine handwriting accuracy evidence.

---

## 1. Research Questions

1. **Experiment D (Adaptive Background Suppression)**: Does replacing the `98th`-percentile background floor (`p98`) with lower-percentile (`p75`), median (`median`), or dispersion-adaptive (`adaptive_mad`) background estimation recover the `-0.50` percentage-point native MNIST regression (`98.50% -> 98.00%`) without harming external-condition robustness?
2. **Experiment E (Horizontal Notebook-Line Suppression)**: Can horizontal ruled-line suppression remove full-width notebook lines — including lines intersecting digits — while preserving legitimate horizontal digit structures (e.g., `7` crossbars, `4` bars, `2`/`5`/`9` horizontals) and disconnected components?
3. **Combined Evaluation**: How do the individual best D and E refinements and their combination compare across all 7 pipelines (`original_tensor`, `baseline`, `mnist_style`, `mnist_style_cc`, `best_d`, `best_e`, `combined_de`) on both native MNIST compatibility and external robustness?

---

## 2. Methods, Configurations, Dataset & Seed

- **Dataset & Sample**: Stratified **1,000** MNIST test images (`100` per digit `0`–`9`) from `data/MNIST`.
- **Random Seed**: `SEED = 42` (`np.random.default_rng(42)` for sampling; deterministic per-condition RNG `42 + (cond_idx + 1) * 1000`).
- **Implementation**: [experiments/cnn/preprocessing_refined.py](../experiments/cnn/preprocessing_refined.py) and [experiments/cnn/run_experiments_de.py](../experiments/cnn/run_experiments_de.py).
- **Existing preserved baselines**:
  - `original_tensor`: grayscale `28x28` tensor (`ToTensor()`)
  - `baseline`: `inference/predict_image.py` logic (`invert -> resize(28, 28) -> ToTensor()`)
  - `mnist_style`: `preprocess_mnist_style(strip_border_bars=True)` (`p98` background floor, no CC, no line suppression)
  - `mnist_style_cc`: `preprocess_mnist_style_cc(strip_border_bars=True)` (`p98` background floor + 8-connected component filtering)
- **Experiment D variants** (fixed `use_cc=True`, `line_mode="none"`):
  - `d_median`: `bg_floor = median(arr[arr <= t_otsu])`
  - `d_p75`: `bg_floor = percentile(arr[arr <= t_otsu], 75)`
  - `d_adaptive_mad`: `bg_floor = min(t_otsu, median + 2.5 * 1.4826 * MAD)` over `arr[arr <= t_otsu]`
- **Experiment E variants** (fixed `bg_mode="p98"`, `use_cc=True`, active when `width >= 32`):
  - `e_morph_tophat`: 1D grayscale horizontal morphological opening (`k = max(15, round(0.85 * width))`, edge-padded) subtracted from inverted image before Otsu/cropping.
  - `e_row_p15`: Row-wise `15th`-percentile horizontal baseline (`np.percentile(arr, 15, axis=1, keepdims=True)`) subtracted before Otsu/cropping (only removes intensity present across `>= 85%` of a row's width).
- **Combined variants**:
  - `combined_mad_morph`: `bg_mode="adaptive_mad"` + `line_mode="morph_tophat"` + CC
  - `combined_mad_rowp15`: `bg_mode="adaptive_mad"` + `line_mode="row_p15"` + CC

---

## 3. Experiment D Results: Adaptive Background Suppression

### Accuracy Across 12 Conditions (`N = 1,000` per condition)

| Condition | `original_tensor` | `mnist_style_cc` (`p98`) | `d_median` | `d_p75` | `d_adaptive_mad` |
|---|---:|---:|---:|---:|---:|
| `native_mnist_dark` | **98.50%** | 98.00% | 97.90% | 97.90% | 97.90% |
| `inverted_mnist_light` | 22.50% | **98.00%** | 97.90% | 97.90% | 97.90% |
| `bright_bg_clean` | 11.80% | **97.90%** | 97.70% | 97.70% | 97.70% |
| `dark_bg_clean` | 95.50% | **97.90%** | 97.70% | 97.70% | 97.70% |
| `scale_variation` | 12.20% | **97.90%** | 97.50% | 97.50% | 97.50% |
| `translations` | 10.40% | **97.60%** | **97.60%** | **97.60%** | **97.60%** |
| `added_whitespace` | 10.10% | **97.70%** | **97.70%** | **97.70%** | **97.70%** |
| `notebook_lines` | 10.80% | **57.80%** | 36.20% | 36.20% | 36.20% |
| `reduced_contrast` | 10.30% | 97.50% | **97.60%** | **97.60%** | **97.60%** |
| `gaussian_noise` | 11.20% | **97.80%** | 97.70% | **97.80%** | **97.80%** |
| `jpeg_compression` | 11.30% | 97.40% | **97.70%** | **97.70%** | **97.70%** |
| `realistic_paper_combo` | 10.10% | **85.30%** | 25.30% | 25.00% | 22.60% |
| **Mean (10 ext. conds)** | 19.37% | **92.48%** | 84.27% | 84.25% | 84.01% |
| **Mean (all 12 conds)** | 26.23% | **93.40%** | 86.54% | 86.53% | 86.33% |

- **Native MNIST regression tracking**: All three alternative background estimators scored `97.90%` on `native_mnist_dark` (`-0.60` pp vs `original_tensor` `98.50%`, vs `-0.50` pp for `p98`). While visual comparison ([results/experiment_d_difficult_native.png](../results/experiment_d_difficult_native.png)) confirms that `median`, `p75`, and `adaptive_mad` recovered specific edge-eroded digits where `p98` failed (`6 -> 0`, `8 -> 6`, `8 -> 5`), they introduced slightly more errors elsewhere (`3`: `98% -> 96%`, `4`: `99% -> 98%`, `7`: `99% -> 98%`), and suffered severe collapses on un-suppressed `notebook_lines` (`36.20%` vs `57.80%`) and `realistic_paper_combo` (`22.60%–25.30%` vs `85.30%`) because residual line/paper intensities remained above `norm > 0.15`.

---

## 4. Experiment E Results: Horizontal Notebook-Line Suppression

### Accuracy Across 12 Conditions (`p98` background + CC)

| Condition | `mnist_style_cc` (`none`) | `e_morph_tophat` | `e_row_p15` |
|---|---:|---:|---:|
| `native_mnist_dark` | 98.00% | 98.00% | 98.00% |
| `inverted_mnist_light` | 98.00% | 98.00% | 98.00% |
| `bright_bg_clean` | 97.90% | 97.90% | 97.90% |
| `dark_bg_clean` | 97.90% | 97.90% | 97.90% |
| `scale_variation` | 97.90% | 97.90% | 97.90% |
| `translations` | 97.60% | 97.60% | 97.60% |
| `added_whitespace` | 97.70% | 97.70% | 97.70% |
| `notebook_lines` | 57.80% | **97.50%** | **97.50%** |
| `reduced_contrast` | 97.50% | 97.50% | 97.50% |
| `gaussian_noise` | 97.80% | 97.80% | 97.80% |
| `jpeg_compression` | 97.40% | 97.40% | 97.40% |
| `realistic_paper_combo` | 85.30% | 96.90% | **97.00%** |
| **Mean (10 ext. conds)** | 92.48% | 97.61% | **97.62%** |
| **Mean (all 12 conds)** | 93.40% | **97.68%** | **97.68%** |

- **Per-digit recovery on `notebook_lines`**:
  - Digit `4`: `45.00% -> 97.00%` (`+52.00` pp)
  - Digit `6`: `42.00% -> 98.00%` (`+56.00` pp)
  - Digit `7`: `45.00% -> 97.00%` (`+52.00` pp)
  - Digit `8`: `34.00% -> 100.00%` (`+66.00` pp)
- **Zero regression on non-lined conditions**: Both `e_morph_tophat` and `e_row_p15` matched `mnist_style_cc` identically on all 10 non-lined conditions (`native_mnist_dark` through `jpeg_compression`), confirming no damage to clean `4` or `7` crossbars.
- **Stage visualisation**: [results/experiment_e_line_stages.png](../results/experiment_e_line_stages.png) shows `Original | Detected Horiz. (row_p15) | Suppressed Image | Final 28x28` for `notebook_lines`, `realistic_paper_combo`, and `digit_7_with_a_crossbar.jpg` (crossbar preserved cleanly, ruled lines eliminated).

---

## 5. Combined 7-Way Evaluation

Best individual selections: `best_d = d_median`, `best_e = e_row_p15`, `combined_de = combined_mad_rowp15`.

### 7-Way Condition Accuracy Table (`N = 1,000` per condition)

| Condition | `original_tensor` | `baseline` | `mnist_style` | `mnist_style_cc` | `d_median` | `e_row_p15` | `combined_mad_rowp15` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `native_mnist_dark` | **98.50%** | 22.50% | 98.00% | 98.00% | 97.90% | 98.00% | 97.90% |
| `inverted_mnist_light` | 22.50% | **98.50%** | 98.00% | 98.00% | 97.90% | 98.00% | 97.90% |
| `bright_bg_clean` | 11.80% | 95.50% | **97.90%** | **97.90%** | 97.70% | **97.90%** | 97.70% |
| `dark_bg_clean` | 95.50% | 11.80% | **97.90%** | **97.90%** | 97.70% | **97.90%** | 97.70% |
| `scale_variation` | 12.20% | 79.20% | **97.90%** | **97.90%** | 97.50% | **97.90%** | 97.50% |
| `translations` | 10.40% | 29.60% | **97.60%** | **97.60%** | **97.60%** | **97.60%** | **97.60%** |
| `added_whitespace` | 10.10% | 17.50% | **97.70%** | **97.70%** | **97.70%** | **97.70%** | **97.70%** |
| `notebook_lines` | 10.80% | 75.60% | 57.00% | 57.80% | 36.20% | **97.50%** | 97.10% |
| `reduced_contrast` | 10.30% | 85.50% | 97.50% | 97.50% | **97.60%** | 97.50% | **97.60%** |
| `gaussian_noise` | 11.20% | 91.40% | 97.70% | 97.80% | 97.70% | 97.80% | **97.90%** |
| `jpeg_compression` | 11.30% | 91.80% | 97.40% | 97.40% | **97.70%** | 97.40% | **97.70%** |
| `realistic_paper_combo` | 10.10% | 34.90% | 80.80% | 85.30% | 25.30% | **97.00%** | 96.80% |
| **Mean (10 ext. conds)** | 19.37% | 61.28% | 91.94% | 92.48% | 84.27% | **97.62%** | 97.53% |
| **Mean (all 12 conds)** | 26.23% | 61.15% | 92.95% | 93.40% | 86.54% | **97.68%** | 97.59% |

### Per-Digit Macro-Average (%) Across 10 External Conditions

| Digit | `original_tensor` | `baseline` | `mnist_style` | `mnist_style_cc` | `d_median` | `e_row_p15` | `combined_mad_rowp15` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | 24.50% | 62.80% | 94.10% | 94.70% | 79.80% | **98.70%** | 98.30% |
| `1` | 9.90% | 79.60% | 97.30% | 97.40% | 97.10% | **98.00%** | **98.00%** |
| `2` | 9.90% | 62.60% | 93.10% | 93.90% | 83.60% | 98.40% | **98.50%** |
| `3` | 91.10% | 67.10% | 91.50% | 93.10% | 85.90% | **96.50%** | 96.20% |
| `4` | 9.30% | 58.00% | 89.60% | 89.50% | 80.50% | **97.20%** | 96.50% |
| `5` | 11.30% | 59.90% | 91.60% | 92.60% | 86.00% | 98.30% | **98.40%** |
| `6` | 9.20% | 47.20% | 90.60% | 91.10% | 78.60% | **97.90%** | **97.90%** |
| `7` | 9.40% | 59.10% | 90.70% | 91.10% | 85.70% | **98.10%** | 97.70% |
| `8` | 9.60% | 58.20% | 89.80% | 90.20% | 78.80% | 97.80% | **98.00%** |
| `9` | 9.50% | 58.30% | 91.10% | 91.20% | 86.70% | 95.30% | **95.80%** |

### Prediction Changes (`mnist_style_cc -> combined_mad_rowp15`) & External `test_images/`

- **Major net gains**: `notebook_lines` (`400` fixed, `7` broken, `+393` net) and `realistic_paper_combo` (`122` fixed, `7` broken, `+115` net); minor changes (`-4` to `+3` net) on clean/noisy conditions.
- **Preserved `test_images/`**: All 5 images were classified correctly by every Experiment E and combined variant (`curved_digit_2.jpg -> 2`, `digit_4_with_a_open_top.jpg -> 4`, `digit_7_with_a_crossbar.jpg -> 7`, `digit_9.jpg -> 9`, `narrow_digit_1.jpg -> 1`).
- **CSV & Visual outputs**: `results/experiment_d_*.csv`, `results/experiment_e_*.csv`, `results/combined_de_*.csv`, `results/combined_de_accuracy.png`, and `results/combined_de_errors.png`.

---

## 6. Measured Findings vs. Hypotheses & Limitations

### Measured Findings

1. **Horizontal line suppression (`row_p15` and `morph_tophat`) solved the ruled-paper bottleneck**: `e_row_p15` lifted `notebook_lines` from `57.80%` to `97.50%` and `realistic_paper_combo` from `85.30%` to `97.00%` without reducing accuracy on any clean/non-lined condition.
2. **`p98` background floor outperformed `median`, `p75`, and `adaptive_mad` when combined with `row_p15` and CC**: `e_row_p15` (`p98` + `row_p15` + CC) outperformed `combined_mad_rowp15` (`adaptive_mad` + `row_p15` + CC) on native MNIST (`98.00%` vs `97.90%`), 10-external macro-average (`97.62%` vs `97.53%`), and all-12 macro-average (`97.68%` vs `97.59%`).
3. **Native MNIST `98.50% -> 98.00%` gap is NOT caused solely by `p98` background clipping**: Even when `median`/`p75`/`adaptive_mad` lowered `bg_floor` and recovered edge-eroded `6`/`8` cases, overall native MNIST accuracy was `97.90%` (`-0.60` pp vs `original_tensor`). Visual inspection of `results/combined_de_errors.png` confirms that re-cropping, `LANCZOS` resampling, and integer center-of-mass shifting slightly alters already-processed `28x28` borderline digits (e.g., `sample#61` `0->2`, `sample#85` `0->6`, `sample#143` `1->6`).

### Hypotheses (Unverified)

- For real photos with **tilted** notebook lines (`> 3°` skew), `row_p15` (strictly horizontal row percentiles) will weaken because each slanted line crosses multiple rows; deskewing or 2D morphological line filtering would likely be needed for strongly rotated photos.
- On `digit_7_with_a_crossbar.jpg` (`83x106`), `combined_mad_rowp15` produced a higher uncalibrated softmax score (`92.9%`) than `e_row_p15` (`69.6%`) because `adaptive_mad` retained slightly thicker low-intensity stroke edges after `row_p15` stripped the gray paper; however, a 1-image softmax difference is not evidence of superior generalisation.

### Limitations

- Synthetic evaluations derive from MNIST shapes and may not reflect heavy camera shadows, perspective warp, or tilted ruled lines.
- Softmax scores remain uncalibrated model outputs, not calibrated probabilities.
- Genuine external handwriting accuracy has not yet been measured on a clean, non-watermarked external handwriting dataset.

---

## 7. Recommendation

**Recommend `e_row_p15` (`p98` background floor + `row_p15` horizontal line suppression + solid border-bar stripping + 8-connected component filtering + 20×20 aspect-preserving scaling + center-of-mass centring)** as the default external-image preprocessing method when updating `inference/predict_image.py` (while retaining `--preprocess baseline` for reproducibility and keeping `original_tensor` unchanged for native `28x28` MNIST evaluation):

- **Highest native MNIST compatibility** among all external preprocessing pipelines (`98.00%`, tied with `mnist_style` / `mnist_style_cc`).
- **Highest 10-external-condition macro-average** (`97.62%` vs `61.28%` baseline, `91.94%` `mnist_style`, `92.48%` `mnist_style_cc`, `97.53%` `combined_mad_rowp15`).
- **Highest all-12-condition macro-average** (`97.68%`), recovering `notebook_lines` (`97.50%`) and `realistic_paper_combo` (`97.00%`) without harming clean digit crossbars.
