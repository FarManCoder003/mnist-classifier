# Handwritten-Digit Preprocessing Robustness Study

This study documents controlled experiments evaluating MNIST-aligned external-image preprocessing alternatives prior to modifying production inference ([inference/predict_image.py](../inference/predict_image.py)). All experiments use the unchanged trained CNN checkpoint ([checkpoints/mnist_cnn.pth](../checkpoints/mnist_cnn.pth), `MNIST_CNN`, 206,922 parameters, `98.77%` full MNIST test accuracy).

> **Important disclaimer on external test images**: Only 5 images are preserved in `test_images/` (`1.jpg`, `2.jpg`, `4.jpg`, `7.jpg`, `9.jpg`). Two of those images (`1.jpg` and `9.jpg`) are watermarked stock images (`shutterstock`) and `9.jpg` is a seven-segment display rather than natural handwriting. They are useful for inspecting artefact robustness (banners, watermarks, multi-component strokes) but **must not** be used as evidence of genuine handwriting accuracy.

---

## 1. Research Question

Can an MNIST-aligned external-image preprocessing pipeline — incorporating automatic background polarity detection, Otsu-guided contrast normalisation, solid border-bar stripping, connected-component filtering, tight cropping, aspect-ratio-preserving `20x20` scaling, and center-of-mass alignment on a `28x28` canvas — improve robustness across realistic photo variations (polarity, scale, translation, whitespace, reduced contrast, noise, compression, and ruled paper) **without** breaking disconnected multi-stroke digits or degrading clean MNIST-like inputs?

---

## 2. Preprocessing Configurations Tested

1. **`original_tensor`** (`experiments/cnn/synthetic_robustness.py`):
   - Grayscale conversion (`L`), resize to `28x28` via `LANCZOS` only if not already `28x28`, then `transforms.ToTensor()`.
2. **`baseline`** (`experiments/cnn/compare_preprocessing.py`, mirroring `inference/predict_image.py`):
   - Grayscale conversion (`L`), unconditional `ImageOps.invert()`, direct `resize((28, 28), LANCZOS)`, then `transforms.ToTensor()`.
3. **`mnist_style`** (`experiments/cnn/compare_preprocessing.py`):
   - Border-median polarity check (`invert` if `border_median > 127.5`).
   - Otsu threshold `t_otsu`: `bg_floor = 98th percentile` of pixels `<= t_otsu`, `fg_ceil = 98th percentile` of pixels `> t_otsu`, clipped to `[0, 1]`.
   - Foreground mask `norm > 0.15`, followed by `strip_solid_border_bars(fill_ratio=0.80)`.
   - Tight bounding-box crop, `LANCZOS` resize keeping aspect ratio with longest side `= 20` px, centred onto `28x28` black canvas, then integer-shifted to align intensity center of mass to `(13.5, 13.5)`.
4. **`mnist_style_cc`** (`experiments/cnn/preprocessing_cc.py`):
   - Identical to `mnist_style`, plus 8-connected component filtering (`filter_connected_components`) applied to the foreground mask after `strip_solid_border_bars`:
     - Retains every component with `area >= max(min_abs_area=3, ceil(0.05 * max_area))` so disconnected digit strokes are preserved rather than keeping only the single largest component.
     - Excludes detached thin near-full-width horizontal rule lines (`comp_w >= 0.75 * width`, `comp_h <= max(3, round(0.08 * height))`, `comp_w / comp_h >= 8.0`).
     - Zeroes removed pixels in the normalised float image before cropping.

---

## 3. Experiment A: Connected-Component Filtering on Preserved External Images

- **Script**: `experiments/cnn/preprocessing_cc.py`
- **Sample**: All 5 preserved files in `test_images/`
- **Visual outputs**: `results/experiment_a_cc_comparison.png`, `results/preprocessed_28x28_cc/`

| Image | `mnist_style` Pred (Uncalibrated Softmax) | `mnist_style_cc` Pred (Uncalibrated Softmax) | Components `(total -> kept)` | BBox Change | Pred Changed? |
|---|---:|---:|---|---|---|
| `1.jpg` | `1` (`97.59%`) | `1` (`94.17%`) | `15 -> 1` (14 small removed) | `(52,46,208,275) -> (80,46,164,224)` | No |
| `2.jpg` | `2` (`100.00%`) | `2` (`100.00%`) | `1 -> 1` | `(134,92,426,460)` unchanged | No |
| `4.jpg` | `4` (`99.80%`) | `4` (`99.80%`) | `9 -> 1` (8 small removed) | `(32,21,386,532)` unchanged | No |
| `7.jpg` | `7` (`84.62%`) | `7` (`91.51%`) | `8 -> 1` (7 small removed) | `(2,30,83,92) -> (9,30,83,92)` | No |
| `9.jpg` | `9` (`97.23%`) | `9` (`97.23%`) | `6 -> 6` (0 removed) | `(140,81,292,352)` unchanged | No |

*(Softmax scores above are uncalibrated model scores, not calibrated probabilities.)*

---

## 4. Experiment B: Controlled Synthetic Robustness Evaluation

- **Script**: `experiments/cnn/synthetic_robustness.py`
- **Dataset & Sample**: Stratified sample of **1,000** MNIST test images (`100` per digit `0`–`9`) from `data/MNIST`.
- **Random Seed**: `SEED = 42` (`np.random.default_rng(42)` for sampling; deterministic per-condition RNG `SEED + (cond_idx + 1) * 1000`).
- **Canvas**: Conditions 1–2 are `28x28`; conditions 3–12 are rendered onto `112x112` canvases with at least `6 px` margin so digits are never clipped and ground-truth labels remain intact.
- **Outputs**: `results/synthetic_robustness_results.csv`, `results/synthetic_robustness_per_digit.csv`, `results/synthetic_robustness_accuracy.png`, `results/synthetic_robustness_samples.png`.

### Overall Accuracy (%) Across 12 Conditions (`N = 1,000` per condition)

| Condition | `original_tensor` | `baseline` | `mnist_style` | `mnist_style_cc` |
|---|---:|---:|---:|---:|
| `native_mnist_dark` | **98.50%** | 22.50% | 98.00% | 98.00% |
| `inverted_mnist_light` | 22.50% | **98.50%** | 98.00% | 98.00% |
| `bright_bg_clean` | 11.80% | 95.50% | **97.90%** | **97.90%** |
| `dark_bg_clean` | 95.50% | 11.80% | **97.90%** | **97.90%** |
| `scale_variation` (`0.45`–`0.90`) | 12.20% | 79.20% | **97.90%** | **97.90%** |
| `translations` | 10.40% | 29.60% | **97.60%** | **97.60%** |
| `added_whitespace` (`0.35` scale) | 10.10% | 17.50% | **97.70%** | **97.70%** |
| `notebook_lines` (`line_val=165`) | 10.80% | **75.60%** | 57.00% | 57.80% |
| `reduced_contrast` (`bg=215, ink=115`) | 10.30% | 85.50% | **97.50%** | **97.50%** |
| `gaussian_noise` (`sigma=15`) | 11.20% | 91.40% | 97.70% | **97.80%** |
| `jpeg_compression` (`q=15`) | 11.30% | 91.80% | **97.40%** | **97.40%** |
| `realistic_paper_combo` | 10.10% | 34.90% | 80.80% | **85.30%** |
| **Mean (10 external conditions)** | 19.37% | 61.28% | 91.94% | **92.48%** |
| **Mean (all 12 conditions)** | 26.23% | 61.15% | 92.95% | **93.40%** |

### Per-Digit Macro-Average Accuracy (%) Across the 10 External-Style (`112x112`) Conditions

| Digit | `original_tensor` | `baseline` | `mnist_style` | `mnist_style_cc` |
|---:|---:|---:|---:|---:|
| `0` | 24.50% | 62.80% | 94.10% | **94.70%** |
| `1` | 9.90% | 79.60% | 97.30% | **97.40%** |
| `2` | 9.90% | 62.60% | 93.10% | **93.90%** |
| `3` | 91.10% | 67.10% | 91.50% | **93.10%** |
| `4` | 9.30% | 58.00% | **89.60%** | 89.50% |
| `5` | 11.30% | 59.90% | 91.60% | **92.60%** |
| `6` | 9.20% | 47.20% | 90.60% | **91.10%** |
| `7` | 9.40% | 59.10% | 90.70% | **91.10%** |
| `8` | 9.60% | 58.20% | 89.80% | **90.20%** |
| `9` | 9.50% | 58.30% | 91.10% | **91.20%** |

---

## 5. Experiment C: Genuine Handwriting Evaluation Procedure

- **Script**: `experiments/cnn/evaluate_handwriting.py`
- Accepts any directory of clean genuine handwritten images via `--images-dir`, supporting:
  1. `--labels-csv` (`filename,label`),
  2. `<digit>/image.*` subfolder layout (`0/`–`9/`), or
  3. `<digit>_*` filename prefixes.
- Evaluates selectable preprocessing methods (`baseline`, `mnist_style`, `mnist_style_cc`, `original_tensor`), outputs a CSV (`filename,actual_label,method,predicted_label,is_correct,top_softmax_score,runner_up_label,runner_up_softmax_score`), reports overall & per-digit accuracy, and lists all incorrect predictions.

Example usage:

```bash
python experiments/cnn/evaluate_handwriting.py \
  --images-dir path/to/clean_handwriting \
  --output-csv results/handwriting_eval_results.csv \
  --save-grid results/handwriting_eval_grid.png
```

---

## 6. Observations vs. Hypotheses & Limitations

### Direct Measured Observations

1. **Multi-stroke preservation**: `mnist_style_cc` preserved all 6 disconnected segments in `9.jpg` (`97.23%`) while removing all 14 isolated watermark character fragments in `1.jpg` and 7 small specks in `7.jpg`.
2. **Polarity, scale, translation, and whitespace invariance**: Across `bright_bg_clean`, `dark_bg_clean`, `scale_variation`, `translations`, `added_whitespace`, `reduced_contrast`, `gaussian_noise`, and `jpeg_compression`, `mnist_style` and `mnist_style_cc` stayed between **97.40% and 98.00%**, whereas `baseline` dropped as low as `11.80%` (`dark_bg_clean`), `17.50%` (`added_whitespace`), and `29.60%` (`translations`).
3. **Why `native_mnist_dark` dropped from `98.50%` to `98.00%`**: Out of `20/1000` errors by `mnist_style` on `native_mnist_dark`, **18/20** occurred when `bg_floor > 20.0`. Because `bg_floor` uses the **98th percentile** of pixels `<= t_otsu`, anti-aliased gray edge pixels on already-clean `28x28` MNIST strokes fall below `t_otsu`, raising `bg_floor` and eroding faint stroke edges.
4. **Why `notebook_lines` dropped for `mnist_style` (`57.00%`) and `mnist_style_cc` (`57.80%`) vs `baseline` (`75.60%`)**: Visual inspection of `results/synthetic_robustness_samples.png` shows that ruled lines (`line_val=165` on `bg_val=225`) passed above `norm > 0.15` and **intersected the digit**, fusing into a single `112 px`-wide connected component. Cropping that fused component stretched the horizontal bounding box across the entire `112 px` frame and shrank the digit vertically into a small band inside the `28x28` canvas. In `realistic_paper_combo` (`line_val=175` + noise + JPEG), more line pixels fell below threshold and `mnist_style_cc` outperformed `mnist_style` (`85.30%` vs `80.80%`, and both far outperformed `baseline` at `34.90%`).

### Hypotheses (Not Yet Tested via Ablations)

1. **Lowering or adapting `bg_floor` (e.g., median or 50th–75th percentile of `arr <= t_otsu` when background variance is low)** would likely eliminate most of the `-0.50` percentage-point gap on clean `native_mnist_dark` while still suppressing uniform paper haze, though it may retain slightly more noise on textured paper.
2. **Row-wise / morphological horizontal line removal prior to connected-component cropping** (e.g., suppressing rows whose dark coverage spans nearly the entire image width outside the main stroke, or morphological opening along the horizontal axis) would likely fix the `notebook_lines` bounding-box collapse observed when ruled lines touch the digit.

### Limitations

- Synthetic variations in Experiment B are derived from MNIST digits and do not capture all real-world camera lighting gradients, perspective skew, shadows, or varied pen-stroke styles.
- Softmax outputs remain uncalibrated model scores and cannot be interpreted as calibrated correctness probabilities.
- Genuine external handwriting accuracy remains unmeasured until a clean, non-watermarked external handwritten dataset is collected and evaluated with `experiments/cnn/evaluate_handwriting.py`.

---

## 7. Recommendation Before Production Changes

1. **Keep `inference/predict_image.py` unchanged for now** until one targeted follow-up check (and/or your review of these findings):
   - `mnist_style_cc` is clearly superior to `baseline` across almost every realistic external condition (`92.48%` vs `61.28%` mean across the 10 external conditions), **except** intersecting high-contrast `notebook_lines` (`57.80%` vs `75.60%`), where ruled lines merge into the digit's connected component and collapse its aspect ratio.
2. **Recommended next steps before promoting to `inference/predict_image.py`**:
   - Either promote `mnist_style_cc` now with documented limitations on intersecting ruled lines, **or** run one small follow-up experiment testing (a) background-aware horizontal rule suppression (for lines touching digits like `7.jpg` and `notebook_lines`) and (b) median/lower-percentile `bg_floor` (to recover native MNIST accuracy toward `98.50%`), and evaluate on a small set of clean genuine handwritten images via `experiments/cnn/evaluate_handwriting.py`.

---

## 8. Production Integration Update (Post-Experiments D & E)

Following the follow-up refinement study documented in [docs/preprocessing_refinement_study.md](preprocessing_refinement_study.md), the **`e_row_p15`** configuration (`preprocess_mnist_refined` with `bg_mode="p98"`, `line_mode="row_p15"`, `strip_border_bars=True`, `use_cc=True`, `min_rel_area=0.05`, `min_abs_area=3`) was integrated as the default `--preprocess mnist` pipeline in `inference/predict_image.py` (while retaining `--preprocess baseline`).

- **Selected Configuration & Experimental Performance (`N = 1,000`, `seed = 42`)**: `e_row_p15` achieved **98.00%** on `native_mnist_dark`, **97.50%** on `notebook_lines`, **97.00%** on `realistic_paper_combo`, **97.62%** macro-average across the 10 external-style synthetic conditions, and **97.68%** across all 12 conditions.
- **Limitations & Evaluation Scope**: `row_p15` assumes ruled lines are roughly horizontal (`<= ~3°` skew) and does not correct uneven shadows or perspective warp; CNN softmax outputs remain uncalibrated model scores; and synthetic MNIST perturbations are not a substitute for benchmarking on a clean, non-watermarked genuine external handwriting dataset via `experiments/cnn/evaluate_handwriting.py`.
