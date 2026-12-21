from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import MNIST_CNN

DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "phase5_evaluation"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using 64 KB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10
) -> np.ndarray:
    """Return a num_classes x num_classes integer confusion matrix (rows=true, cols=pred)."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(f"Shape mismatch: {y_true_arr.shape} vs {y_pred_arr.shape}")
    if y_true_arr.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    if (
        int(y_true_arr.min()) < 0
        or int(y_true_arr.max()) >= num_classes
        or int(y_pred_arr.min()) < 0
        or int(y_pred_arr.max()) >= num_classes
    ):
        raise ValueError("Labels/predictions must fall within [0, num_classes - 1].")
    pair_idx = y_true_arr * num_classes + y_pred_arr
    return np.bincount(pair_idx, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def _metrics_from_confusion(cm: np.ndarray) -> dict[str, Any]:
    """Compute accuracy, per-class metrics, and macro/weighted averages from a confusion matrix."""
    total = int(cm.sum())
    if total == 0:
        raise ValueError("Confusion matrix has zero total samples.")

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted_count = cm.sum(axis=0).astype(np.float64)
    fp = predicted_count - tp
    fn = support - tp

    precision = np.divide(tp, predicted_count, out=np.zeros_like(tp), where=predicted_count > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1_denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, f1_denom, out=np.zeros_like(tp), where=f1_denom > 0)
    error_rate = np.divide(fn, support, out=np.zeros_like(tp), where=support > 0)

    weights = support / float(total)
    accuracy = float(tp.sum() / total)

    per_class = []
    for cls_idx in range(cm.shape[0]):
        per_class.append(
            {
                "digit": cls_idx,
                "support": int(support[cls_idx]),
                "predicted_count": int(predicted_count[cls_idx]),
                "tp": int(tp[cls_idx]),
                "fp": int(fp[cls_idx]),
                "fn": int(fn[cls_idx]),
                "precision": float(precision[cls_idx]),
                "recall": float(recall[cls_idx]),
                "f1": float(f1[cls_idx]),
                "error_rate": float(error_rate[cls_idx]),
            }
        )

    return {
        "total": total,
        "correct": int(tp.sum()),
        "accuracy": accuracy,
        "error_rate": 1.0 - accuracy,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float((precision * weights).sum()),
        "weighted_recall": float((recall * weights).sum()),
        "weighted_f1": float((f1 * weights).sum()),
        "per_class": per_class,
    }


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10
) -> dict[str, Any]:
    """Compute overall, per-class, macro, and weighted classification metrics."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    result = _metrics_from_confusion(cm)
    result["confusion_matrix"] = cm.tolist()
    return result


def compute_mcnemar(
    model_a_correct: np.ndarray, model_b_correct: np.ndarray
) -> dict[str, Any]:
    """Compute exact binomial and continuity-corrected chi-square paired McNemar tests."""
    a_ok = np.asarray(model_a_correct, dtype=bool)
    b_ok = np.asarray(model_b_correct, dtype=bool)
    if a_ok.shape != b_ok.shape:
        raise ValueError(f"Shape mismatch: {a_ok.shape} vs {b_ok.shape}")
    total = int(a_ok.size)
    if total == 0:
        raise ValueError("Input arrays must be non-empty.")

    both_correct = int(np.sum(a_ok & b_ok))
    a_only_correct = int(np.sum(a_ok & ~b_ok))
    b_only_correct = int(np.sum(~a_ok & b_ok))
    both_wrong = int(np.sum(~a_ok & ~b_ok))

    b = a_only_correct
    c = b_only_correct
    n_discordant = b + c

    if n_discordant == 0:
        exact_p = 1.0
        chi2_cc = 0.0
        chi2_p = 1.0
    else:
        k_min = min(b, c)
        log_n_fact = math.lgamma(n_discordant + 1)
        log_half_pow = n_discordant * math.log(2.0)
        one_sided = sum(
            math.exp(
                log_n_fact
                - math.lgamma(i + 1)
                - math.lgamma(n_discordant - i + 1)
                - log_half_pow
            )
            for i in range(k_min + 1)
        )
        exact_p = min(1.0, 2.0 * one_sided)

        numerator = max(0, abs(b - c) - 1)
        chi2_cc = float((numerator * numerator) / n_discordant)
        chi2_p = float(math.erfc(math.sqrt(chi2_cc / 2.0)))

    acc_a = (both_correct + a_only_correct) / total
    acc_b = (both_correct + b_only_correct) / total
    return {
        "total": total,
        "both_correct": both_correct,
        "a_only_correct": a_only_correct,
        "b_only_correct": b_only_correct,
        "both_wrong": both_wrong,
        "discordant_total": n_discordant,
        "accuracy_a": float(acc_a),
        "accuracy_b": float(acc_b),
        "net_accuracy_diff": float(acc_a - acc_b),
        "net_accuracy_diff_pp": float((acc_a - acc_b) * 100.0),
        "exact_binomial_p_value": float(exact_p),
        "continuity_corrected_chi2": float(chi2_cc),
        "continuity_corrected_p_value": float(chi2_p),
    }


def compute_paired_bootstrap(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
    num_classes: int = 10,
) -> dict[str, Any]:
    """Paired bootstrap over shared example indices for accuracy and macro-F1 differences."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    preds_a_arr = np.asarray(preds_a, dtype=np.int64)
    preds_b_arr = np.asarray(preds_b, dtype=np.int64)
    n = int(y_true_arr.size)
    if n == 0 or preds_a_arr.shape != (n,) or preds_b_arr.shape != (n,):
        raise ValueError("Inputs must be non-empty 1D arrays of matching length.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")

    cm_a_obs = compute_confusion_matrix(y_true_arr, preds_a_arr, num_classes=num_classes)
    cm_b_obs = compute_confusion_matrix(y_true_arr, preds_b_arr, num_classes=num_classes)
    obs_a = _metrics_from_confusion(cm_a_obs)
    obs_b = _metrics_from_confusion(cm_b_obs)
    obs_acc_diff = obs_a["accuracy"] - obs_b["accuracy"]
    obs_f1_diff = obs_a["macro_f1"] - obs_b["macro_f1"]

    corr_diff = (preds_a_arr == y_true_arr).astype(np.float64) - (
        preds_b_arr == y_true_arr
    ).astype(np.float64)
    pair_a = y_true_arr * num_classes + preds_a_arr
    pair_b = y_true_arr * num_classes + preds_b_arr
    n_pairs = num_classes * num_classes

    rng = np.random.default_rng(seed)
    acc_diffs = np.empty(n_resamples, dtype=np.float64)
    f1_diffs = np.empty(n_resamples, dtype=np.float64)

    for rep in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        acc_diffs[rep] = corr_diff[idx].mean()

        cm_a = np.bincount(pair_a[idx], minlength=n_pairs).reshape(num_classes, num_classes)
        cm_b = np.bincount(pair_b[idx], minlength=n_pairs).reshape(num_classes, num_classes)

        tp_a = np.diag(cm_a).astype(np.float64)
        den_a = cm_a.sum(axis=0) + cm_a.sum(axis=1)
        f1_a = np.divide(2.0 * tp_a, den_a, out=np.zeros_like(tp_a), where=den_a > 0).mean()

        tp_b = np.diag(cm_b).astype(np.float64)
        den_b = cm_b.sum(axis=0) + cm_b.sum(axis=1)
        f1_b = np.divide(2.0 * tp_b, den_b, out=np.zeros_like(tp_b), where=den_b > 0).mean()

        f1_diffs[rep] = f1_a - f1_b

    acc_ci_low, acc_ci_high = np.percentile(acc_diffs, [2.5, 97.5])
    f1_ci_low, f1_ci_high = np.percentile(f1_diffs, [2.5, 97.5])

    return {
        "n_samples": n,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "paired_shared_indices": True,
        "accuracy_diff": {
            "observed": float(obs_acc_diff),
            "observed_pp": float(obs_acc_diff * 100.0),
            "bootstrap_mean_pp": float(acc_diffs.mean() * 100.0),
            "bootstrap_std_pp": float(acc_diffs.std(ddof=1) * 100.0),
            "ci_95_low": float(acc_ci_low),
            "ci_95_high": float(acc_ci_high),
            "ci_95_low_pp": float(acc_ci_low * 100.0),
            "ci_95_high_pp": float(acc_ci_high * 100.0),
        },
        "macro_f1_diff": {
            "observed": float(obs_f1_diff),
            "observed_pp": float(obs_f1_diff * 100.0),
            "bootstrap_mean_pp": float(f1_diffs.mean() * 100.0),
            "bootstrap_std_pp": float(f1_diffs.std(ddof=1) * 100.0),
            "ci_95_low": float(f1_ci_low),
            "ci_95_high": float(f1_ci_high),
            "ci_95_low_pp": float(f1_ci_low * 100.0),
            "ci_95_high_pp": float(f1_ci_high * 100.0),
        },
    }


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute multiclass Brier score, NLL, and equal-width confidence ECE.

    Bin boundary convention:
    - Bin 0 covers [0.0, 1 / n_bins] (closed on both ends).
    - Bin m (m >= 1) covers (m / n_bins, (m + 1) / n_bins] (left-open, right-closed).
    - Empty bins (count == 0) record avg_confidence=None, empirical_accuracy=None, gap=0.0,
      and contribute 0.0 weight to ECE.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    probs_arr = np.asarray(probs, dtype=np.float64)
    n, num_classes = probs_arr.shape
    if n == 0 or y_true_arr.shape != (n,):
        raise ValueError("Invalid y_true or probs shape.")
    if not np.all(np.isfinite(probs_arr)):
        raise ValueError("Probability array contains non-finite values.")

    one_hot = np.zeros_like(probs_arr)
    one_hot[np.arange(n), y_true_arr] = 1.0
    brier_score = float(np.mean(np.sum((probs_arr - one_hot) ** 2, axis=1)))

    true_probs = np.clip(probs_arr[np.arange(n), y_true_arr], eps, 1.0)
    nll = float(-np.mean(np.log(true_probs)))

    confidences = probs_arr.max(axis=1)
    predictions = probs_arr.argmax(axis=1)
    accuracies = (predictions == y_true_arr).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_data = []
    ece = 0.0
    max_gap = 0.0

    for bin_idx in range(n_bins):
        low = float(edges[bin_idx])
        high = float(edges[bin_idx + 1])
        if bin_idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
            interval_str = f"[{low:.4f}, {high:.4f}]"
        else:
            in_bin = (confidences > low) & (confidences <= high)
            interval_str = f"({low:.4f}, {high:.4f}]"

        count = int(in_bin.sum())
        if count > 0:
            avg_conf = float(confidences[in_bin].mean())
            emp_acc = float(accuracies[in_bin].mean())
            gap = abs(emp_acc - avg_conf)
            ece += (count / n) * gap
            max_gap = max(max_gap, gap)
        else:
            avg_conf = None
            emp_acc = None
            gap = 0.0

        bins_data.append(
            {
                "bin_index": bin_idx,
                "lower": low,
                "upper": high,
                "interval": interval_str,
                "count": count,
                "fraction": float(count / n),
                "avg_confidence": avg_conf,
                "empirical_accuracy": emp_acc,
                "gap": float(gap),
            }
        )

    return {
        "n_samples": n,
        "num_classes": num_classes,
        "n_bins": n_bins,
        "bin_boundary_convention": "bin_0=[0, 1/M]; bins_1..M-1=(low, high]; empty bins ignored (0 weight)",
        "brier_score": brier_score,
        "nll": nll,
        "ece": float(ece),
        "mce": float(max_gap),
        "mean_confidence": float(confidences.mean()),
        "empirical_accuracy": float(accuracies.mean()),
        "bins": bins_data,
    }


def select_stratified_indices(labels: np.ndarray, total_samples: int, seed: int) -> np.ndarray:
    """Deterministically select a class-balanced stratified subset of indices."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class = total_samples // len(classes)
    remainder = total_samples % len(classes)
    chosen: list[np.ndarray] = []
    for idx, cls in enumerate(classes):
        cls_indices = np.where(labels == cls)[0]
        take = per_class + (1 if idx < remainder else 0)
        picked = rng.choice(cls_indices, size=take, replace=False)
        chosen.append(np.sort(picked))
    return np.sort(np.concatenate(chosen))


def verify_clip_cache(
    clip_embeddings: torch.Tensor,
    clip_labels: torch.Tensor,
    mnist_labels: torch.Tensor,
    raw_dataset: datasets.MNIST,
    clip_model: CLIPModel,
    processor: CLIPProcessor,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate cached CLIP embeddings against MNIST labels and a 20-image live spot-check."""
    if tuple(clip_embeddings.shape) != (len(mnist_labels), 512):
        raise ValueError(f"Unexpected CLIP embeddings shape: {tuple(clip_embeddings.shape)}")
    if not torch.isfinite(clip_embeddings).all():
        raise ValueError("Cached CLIP embeddings contain non-finite values.")
    if not torch.equal(clip_labels.cpu(), mnist_labels.cpu()):
        raise ValueError("Cached CLIP labels do not match MNIST test labels.")

    spot_indices = select_stratified_indices(mnist_labels.numpy(), total_samples=20, seed=seed)
    images = [raw_dataset[int(i)][0] for i in spot_indices]
    inputs = processor(images=images, return_tensors="pt")
    with torch.inference_mode():
        fresh_features = clip_model.get_image_features(**inputs).pooler_output.cpu()

    cached_subset = clip_embeddings[spot_indices].cpu()
    abs_diff = (fresh_features - cached_subset).abs()
    max_abs_diff = float(abs_diff.max().item())
    mean_abs_diff = float(abs_diff.mean().item())
    cos_sim = F.cosine_similarity(fresh_features, cached_subset, dim=1)
    min_cos_sim = float(cos_sim.min().item())

    if max_abs_diff >= 1e-3 or min_cos_sim < 0.9999:
        raise RuntimeError(
            f"CLIP embedding spot-check failed: max_abs_diff={max_abs_diff:.6e}, min_cos_sim={min_cos_sim:.6f}"
        )

    return {
        "embedding_shape": list(clip_embeddings.shape),
        "embedding_dtype": str(clip_embeddings.dtype),
        "labels_match_mnist_exact": True,
        "spot_check_count": int(len(spot_indices)),
        "spot_check_indices": spot_indices.tolist(),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "min_cosine_similarity": min_cos_sim,
    }


def benchmark_cpu_latency(
    cnn_model: MNIST_CNN,
    clip_model: CLIPModel,
    processor: CLIPProcessor,
    clip_classifier: nn.Linear,
    raw_dataset: datasets.MNIST,
    tensor_dataset: datasets.MNIST,
    clip_embeddings: torch.Tensor,
    subset_indices: np.ndarray,
    cnn_warmup: int = 10,
    clip_warmup: int = 5,
) -> dict[str, Any]:
    """Benchmark CNN end-to-end, cached CLIP head, and full CLIP image pathway on CPU."""
    to_tensor = transforms.ToTensor()
    subset_list = [int(i) for i in subset_indices.tolist()]

    # 1. CNN end-to-end single-image latency (PIL -> ToTensor -> MNIST_CNN -> softmax)
    for idx in subset_list[:cnn_warmup]:
        pil_img = raw_dataset[idx][0]
        with torch.inference_mode():
            x = to_tensor(pil_img).unsqueeze(0)
            _ = F.softmax(cnn_model(x), dim=1)

    cnn_single_ms: list[float] = []
    for idx in subset_list:
        pil_img = raw_dataset[idx][0]
        t0 = time.perf_counter()
        with torch.inference_mode():
            x = to_tensor(pil_img).unsqueeze(0)
            _ = F.softmax(cnn_model(x), dim=1)
        cnn_single_ms.append((time.perf_counter() - t0) * 1000.0)

    # Full 10k batch-128 CNN inference latency
    loader_10k = DataLoader(tensor_dataset, batch_size=128, shuffle=False)
    t_cnn_batch_start = time.perf_counter()
    with torch.inference_mode():
        for imgs, _ in loader_10k:
            _ = F.softmax(cnn_model(imgs), dim=1)
    cnn_10k_total_s = time.perf_counter() - t_cnn_batch_start

    # 2. CLIP linear head only on cached embeddings (not equivalent to end-to-end inference)
    for idx in subset_list[:cnn_warmup]:
        emb = clip_embeddings[idx : idx + 1]
        with torch.inference_mode():
            _ = F.softmax(clip_classifier(emb), dim=1)

    clip_head_single_ms: list[float] = []
    for idx in subset_list:
        emb = clip_embeddings[idx : idx + 1]
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = F.softmax(clip_classifier(emb), dim=1)
        clip_head_single_ms.append((time.perf_counter() - t0) * 1000.0)

    t_head_batch_start = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(clip_embeddings), 128):
            _ = F.softmax(clip_classifier(clip_embeddings[start : start + 128]), dim=1)
    clip_head_10k_total_s = time.perf_counter() - t_head_batch_start

    # 3. Full CLIP image pathway (PIL -> CLIPProcessor -> vision_model + visual_projection -> linear head -> softmax)
    for idx in subset_list[:clip_warmup]:
        pil_img = raw_dataset[idx][0]
        with torch.inference_mode():
            inputs = processor(images=pil_img, return_tensors="pt")
            feats = clip_model.get_image_features(**inputs).pooler_output
            _ = F.softmax(clip_classifier(feats), dim=1)

    clip_full_single_ms: list[float] = []
    for idx in subset_list:
        pil_img = raw_dataset[idx][0]
        t0 = time.perf_counter()
        with torch.inference_mode():
            inputs = processor(images=pil_img, return_tensors="pt")
            feats = clip_model.get_image_features(**inputs).pooler_output
            _ = F.softmax(clip_classifier(feats), dim=1)
        clip_full_single_ms.append((time.perf_counter() - t0) * 1000.0)

    def summarize(samples_ms: list[float]) -> dict[str, float]:
        arr = np.asarray(samples_ms, dtype=np.float64)
        return {
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
        }

    cnn_stats = summarize(cnn_single_ms)
    head_stats = summarize(clip_head_single_ms)
    full_stats = summarize(clip_full_single_ms)

    return {
        "device": "cpu",
        "stratified_subset_size": len(subset_list),
        "cnn_warmup_iters": cnn_warmup,
        "clip_warmup_iters": clip_warmup,
        "workloads": {
            "cnn_end_to_end": {
                "description": "PIL image -> transforms.ToTensor() -> MNIST_CNN -> softmax (batch=1)",
                **cnn_stats,
                "full_10k_batch128_seconds": float(cnn_10k_total_s),
            },
            "clip_cached_head_only": {
                "description": "Pre-extracted 512-dim cached embedding -> nn.Linear(512, 10) -> softmax (batch=1; excludes vision backbone)",
                **head_stats,
                "full_10k_batch128_seconds": float(clip_head_10k_total_s),
            },
            "clip_full_image_pathway": {
                "description": "PIL image -> CLIPProcessor (224x224 RGB + norm) -> CLIP vision_model + visual_projection -> nn.Linear(512, 10) -> softmax (batch=1)",
                **full_stats,
            },
        },
        "full_clip_vs_cnn_median_ratio": float(full_stats["median_ms"] / cnn_stats["median_ms"]),
    }


def save_csv_outputs(
    output_dir: Path,
    cnn_metrics: dict[str, Any],
    clip_metrics: dict[str, Any],
) -> None:
    """Save per-class metrics and both 10x10 confusion matrices to CSV."""
    with (output_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "digit",
                "support",
                "predicted_count",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "error_rate",
            ]
        )
        for model_name, metrics in (("cnn", cnn_metrics), ("clip_linear_probe", clip_metrics)):
            for row in metrics["per_class"]:
                writer.writerow(
                    [
                        model_name,
                        row["digit"],
                        row["support"],
                        row["predicted_count"],
                        row["tp"],
                        row["fp"],
                        row["fn"],
                        f"{row['precision']:.6f}",
                        f"{row['recall']:.6f}",
                        f"{row['f1']:.6f}",
                        f"{row['error_rate']:.6f}",
                    ]
                )

    for filename, cm in (
        ("confusion_matrix_cnn.csv", cnn_metrics["confusion_matrix"]),
        ("confusion_matrix_clip.csv", clip_metrics["confusion_matrix"]),
    ):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["actual_vs_pred", *[f"pred_{d}" for d in range(10)]])
            for actual_digit, row in enumerate(cm):
                writer.writerow([f"actual_{actual_digit}", *row])


def plot_confusion_matrices(
    output_path: Path, cm_cnn: np.ndarray, cm_clip: np.ndarray
) -> None:
    """Plot side-by-side raw-count 10x10 confusion matrices for CNN and CLIP linear probe."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    for ax, cm, title in (
        (axes[0], cm_cnn, "MNIST_CNN (98.77%)"),
        (axes[1], cm_clip, "Frozen CLIP + Linear Probe (97.79%)"),
    ):
        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted digit")
        ax.set_ylabel("Actual digit")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        thresh = cm.max() * 0.5
        for r in range(10):
            for c in range(10):
                val = int(cm[r, c])
                ax.text(
                    c,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if val > thresh else "black",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("MNIST Test Confusion Matrices (N = 10,000)", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagrams(
    output_path: Path, cal_cnn: dict[str, Any], cal_clip: dict[str, Any]
) -> None:
    """Plot 15-bin reliability diagrams alongside bin sample count histograms."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150, sharex=True)
    for col_idx, (title, cal) in enumerate(
        (
            (f"MNIST_CNN (ECE={cal_cnn['ece']:.4f}, Brier={cal_cnn['brier_score']:.4f})", cal_cnn),
            (
                f"CLIP Linear Probe (ECE={cal_clip['ece']:.4f}, Brier={cal_clip['brier_score']:.4f})",
                cal_clip,
            ),
        )
    ):
        top_ax = axes[0, col_idx]
        bot_ax = axes[1, col_idx]

        bins = cal["bins"]
        non_empty = [b for b in bins if b["count"] > 0]
        confs = [b["avg_confidence"] for b in non_empty]
        accs = [b["empirical_accuracy"] for b in non_empty]

        top_ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        top_ax.plot(confs, accs, marker="o", linewidth=1.8, color="#1f4e79", label="Empirical")
        top_ax.set_title(title, fontsize=10.5)
        top_ax.set_ylabel("Empirical accuracy")
        top_ax.set_ylim(0.0, 1.05)
        top_ax.set_xlim(0.0, 1.0)
        top_ax.grid(alpha=0.3)
        top_ax.legend(loc="lower right", fontsize=8.5)

        centers = [(b["lower"] + b["upper"]) / 2.0 for b in bins]
        widths = [b["upper"] - b["lower"] for b in bins]
        counts = [b["count"] for b in bins]
        bot_ax.bar(centers, counts, width=widths, edgecolor="black", alpha=0.75, color="#4a7c59")
        bot_ax.set_yscale("log")
        bot_ax.set_ylabel("Sample count (log)")
        bot_ax.set_xlabel("Max softmax score (15 equal-width bins)")
        bot_ax.grid(alpha=0.3)

    fig.suptitle("Reliability Diagrams on MNIST Test Set (Uncalibrated Softmax Outputs)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_grid(
    output_path: Path,
    raw_dataset: datasets.MNIST,
    indices: list[int],
    true_labels: np.ndarray,
    cnn_preds: np.ndarray,
    clip_preds: np.ndarray,
    title: str,
) -> None:
    """Render a deterministic 4x4 grid of MNIST test examples with sample IDs and predictions."""
    selected = indices[:16]
    cols = 4
    rows = max(1, math.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10.5, 2.7 * rows), dpi=150)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_arr):
        ax.axis("off")
        if ax_idx >= len(selected):
            continue
        sample_id = int(selected[ax_idx])
        img, _ = raw_dataset[sample_id]
        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"ID {sample_id} | True:{int(true_labels[sample_id])}\n"
            f"CNN:{int(cnn_preds[sample_id])} CLIP:{int(clip_preds[sample_id])}",
            fontsize=8.5,
        )

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 5.2 research-grade comparison of MNIST_CNN vs frozen CLIP linear probe."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latency-samples", type=int, default=200)
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    cnn_ckpt_path = CHECKPOINTS_DIR / "mnist_cnn.pth"
    clip_head_ckpt_path = CHECKPOINTS_DIR / "clip_linear_classifier.pth"
    clip_cache_path = CHECKPOINTS_DIR / "clip_test_embeddings.pth"

    for required in (cnn_ckpt_path, clip_head_ckpt_path, clip_cache_path):
        if not required.exists():
            raise FileNotFoundError(f"Required artifact not found: {required}")

    print("Loading MNIST test datasets (shuffle=False)...")
    tensor_dataset = datasets.MNIST(
        root=str(DATA_DIR), train=False, download=False, transform=transforms.ToTensor()
    )
    raw_dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=False, transform=None)
    test_loader = DataLoader(tensor_dataset, batch_size=args.batch_size, shuffle=False)

    print("Loading frozen models and cached CLIP embeddings...")
    cnn_model = MNIST_CNN().to(device)
    cnn_model.load_state_dict(torch.load(cnn_ckpt_path, map_location=device, weights_only=True))
    cnn_model.eval()

    clip_classifier = nn.Linear(512, 10).to(device)
    clip_classifier.load_state_dict(
        torch.load(clip_head_ckpt_path, map_location=device, weights_only=True)
    )
    clip_classifier.eval()

    clip_cache = torch.load(clip_cache_path, map_location=device, weights_only=True)
    clip_embeddings = clip_cache["embeddings"]
    clip_labels = clip_cache["labels"]

    try:
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME, local_files_only=True)
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME, local_files_only=True).to(device)
    except OSError:
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False

    mnist_labels = torch.tensor(tensor_dataset.targets, dtype=torch.int64)
    print("Verifying cached CLIP embedding integrity (labels, finiteness, 20-image spot-check)...")
    cache_verification = verify_clip_cache(
        clip_embeddings=clip_embeddings,
        clip_labels=clip_labels,
        mnist_labels=mnist_labels,
        raw_dataset=raw_dataset,
        clip_model=clip_model,
        processor=processor,
        seed=args.seed,
    )

    print("Running deterministic 10,000-image inference for both models...")
    cnn_probs_list: list[np.ndarray] = []
    clip_probs_list: list[np.ndarray] = []
    true_labels_list: list[np.ndarray] = []
    offset = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            bsz = labels.size(0)
            cnn_logits = cnn_model(images.to(device))
            cnn_probs = F.softmax(cnn_logits, dim=1).cpu().numpy()

            emb_batch = clip_embeddings[offset : offset + bsz].to(device)
            clip_logits = clip_classifier(emb_batch)
            clip_probs = F.softmax(clip_logits, dim=1).cpu().numpy()

            offset += bsz
            cnn_probs_list.append(cnn_probs)
            clip_probs_list.append(clip_probs)
            true_labels_list.append(labels.numpy())

    true_labels = np.concatenate(true_labels_list, axis=0)
    cnn_probs_all = np.concatenate(cnn_probs_list, axis=0).astype(np.float64)
    clip_probs_all = np.concatenate(clip_probs_list, axis=0).astype(np.float64)
    cnn_preds = cnn_probs_all.argmax(axis=1)
    clip_preds = clip_probs_all.argmax(axis=1)

    if not np.array_equal(true_labels, clip_labels.cpu().numpy()):
        raise ValueError("Sample ordering mismatch between DataLoader and cached CLIP labels.")

    cnn_metrics = compute_classification_metrics(true_labels, cnn_preds)
    clip_metrics = compute_classification_metrics(true_labels, clip_preds)
    mcnemar_results = compute_mcnemar(cnn_preds == true_labels, clip_preds == true_labels)

    print(
        f"Verified accuracy: CNN={cnn_metrics['accuracy']*100:.2f}%, "
        f"CLIP={clip_metrics['accuracy']*100:.2f}% | "
        f"Paired: both={mcnemar_results['both_correct']}, "
        f"cnn_only={mcnemar_results['a_only_correct']}, "
        f"clip_only={mcnemar_results['b_only_correct']}, "
        f"both_wrong={mcnemar_results['both_wrong']}"
    )

    print(f"Running paired bootstrap ({args.bootstrap_samples} resamples, seed={args.seed})...")
    bootstrap_results = compute_paired_bootstrap(
        true_labels,
        cnn_preds,
        clip_preds,
        n_resamples=args.bootstrap_samples,
        seed=args.seed,
    )

    cal_cnn = compute_calibration_metrics(true_labels, cnn_probs_all, n_bins=15)
    cal_clip = compute_calibration_metrics(true_labels, clip_probs_all, n_bins=15)
    calibration_results = {"cnn": cal_cnn, "clip_linear_probe": cal_clip}

    # Model complexity (explicitly isolating CLIP image inference pathway from text encoder)
    cnn_total_params = sum(p.numel() for p in cnn_model.parameters())
    cnn_trainable_params = sum(p.numel() for p in cnn_model.parameters() if p.requires_grad)

    vision_encoder_params = sum(p.numel() for p in clip_model.vision_model.parameters())
    visual_proj_params = sum(p.numel() for p in clip_model.visual_projection.parameters())
    clip_image_backbone_params = vision_encoder_params + visual_proj_params
    clip_head_params = sum(p.numel() for p in clip_classifier.parameters())
    clip_head_trainable_params = sum(
        p.numel() for p in clip_classifier.parameters() if p.requires_grad
    )
    clip_text_excluded_params = sum(p.numel() for p in clip_model.text_model.parameters()) + sum(
        p.numel() for p in clip_model.text_projection.parameters()
    ) + 1  # +1 for logit_scale

    complexity = {
        "cnn": {
            "total_params": cnn_total_params,
            "trainable_params": cnn_trainable_params,
            "frozen_params": cnn_total_params - cnn_trainable_params,
        },
        "clip_linear_probe": {
            "vision_model_params": vision_encoder_params,
            "visual_projection_params": visual_proj_params,
            "image_backbone_frozen_params": clip_image_backbone_params,
            "linear_classifier_trainable_params": clip_head_trainable_params,
            "linear_classifier_total_params": clip_head_params,
            "total_image_inference_pathway_params": clip_image_backbone_params + clip_head_params,
            "unused_text_and_logit_scale_excluded_params": clip_text_excluded_params,
        },
    }

    print(f"Benchmarking CPU inference latency on {args.latency_samples} stratified samples...")
    latency_indices = select_stratified_indices(
        true_labels, total_samples=args.latency_samples, seed=args.seed
    )
    latency_benchmark = benchmark_cpu_latency(
        cnn_model=cnn_model,
        clip_model=clip_model,
        processor=processor,
        clip_classifier=clip_classifier,
        raw_dataset=raw_dataset,
        tensor_dataset=tensor_dataset,
        clip_embeddings=clip_embeddings,
        subset_indices=latency_indices,
    )

    sample_ids = np.arange(len(true_labels), dtype=np.int64)
    np.savez_compressed(
        output_dir / "sample_predictions.npz",
        sample_id=sample_ids,
        true_label=true_labels.astype(np.int64),
        cnn_pred=cnn_preds.astype(np.int64),
        clip_pred=clip_preds.astype(np.int64),
        cnn_probs=cnn_probs_all.astype(np.float32),
        clip_probs=clip_probs_all.astype(np.float32),
    )

    save_csv_outputs(output_dir, cnn_metrics, clip_metrics)

    metadata = {
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "transformers": transformers.__version__,
        },
        "configuration": {
            "dataset": "torchvision.datasets.MNIST(train=False)",
            "num_test_samples": int(len(true_labels)),
            "shuffle": False,
            "device": str(device),
            "batch_size": args.batch_size,
            "seed": args.seed,
            "bootstrap_resamples": args.bootstrap_samples,
            "latency_stratified_samples": args.latency_samples,
            "cnn_preprocessing": "28x28 grayscale transforms.ToTensor() in [0, 1]",
            "clip_preprocessing": "PIL -> CLIPProcessor('openai/clip-vit-base-patch32') -> pooler_output (512-dim)",
        },
        "artifact_sha256": {
            "checkpoints/mnist_cnn.pth": compute_sha256(cnn_ckpt_path),
            "checkpoints/clip_linear_classifier.pth": compute_sha256(clip_head_ckpt_path),
            "checkpoints/clip_test_embeddings.pth": compute_sha256(clip_cache_path),
        },
        "clip_cache_verification": cache_verification,
    }

    summary = {
        "research_question": (
            "Does MNIST_CNN provide a statistically meaningful accuracy advantage over the "
            "frozen CLIP linear probe on the 10,000 MNIST test images, and how do errors, "
            "calibration, and CPU cost compare?"
        ),
        "cnn_metrics": {k: v for k, v in cnn_metrics.items() if k != "confusion_matrix"},
        "clip_metrics": {k: v for k, v in clip_metrics.items() if k != "confusion_matrix"},
        "paired_mcnemar": mcnemar_results,
        "paired_bootstrap": bootstrap_results,
        "calibration_summary": {
            model_key: {
                "brier_score": val["brier_score"],
                "nll": val["nll"],
                "ece": val["ece"],
                "mce": val["mce"],
                "mean_confidence": val["mean_confidence"],
                "empirical_accuracy": val["empirical_accuracy"],
            }
            for model_key, val in calibration_results.items()
        },
        "model_complexity": complexity,
        "latency_benchmark": latency_benchmark,
        "total_disagreement_count": int(np.sum(cnn_preds != clip_preds)),
    }

    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "bootstrap_results.json").write_text(
        json.dumps(bootstrap_results, indent=2), encoding="utf-8"
    )
    (output_dir / "calibration_metrics.json").write_text(
        json.dumps(calibration_results, indent=2), encoding="utf-8"
    )
    (output_dir / "latency_benchmark.json").write_text(
        json.dumps(latency_benchmark, indent=2), encoding="utf-8"
    )

    print("Generating confusion matrices, reliability diagrams, and error grids...")
    plot_confusion_matrices(
        output_dir / "confusion_matrices.png",
        np.asarray(cnn_metrics["confusion_matrix"]),
        np.asarray(clip_metrics["confusion_matrix"]),
    )
    plot_reliability_diagrams(output_dir / "reliability_diagrams.png", cal_cnn, cal_clip)

    cnn_ok = cnn_preds == true_labels
    clip_ok = clip_preds == true_labels
    cnn_only_ids = np.where(cnn_ok & ~clip_ok)[0].tolist()
    clip_only_ids = np.where(~cnn_ok & clip_ok)[0].tolist()
    shared_err_ids = np.where(~cnn_ok & ~clip_ok)[0].tolist()

    plot_error_grid(
        output_dir / "error_grid_cnn_only_correct.png",
        raw_dataset,
        cnn_only_ids,
        true_labels,
        cnn_preds,
        clip_preds,
        f"CNN Correct, CLIP Linear Probe Incorrect (First 16 of {len(cnn_only_ids)} by sample ID)",
    )
    plot_error_grid(
        output_dir / "error_grid_clip_only_correct.png",
        raw_dataset,
        clip_only_ids,
        true_labels,
        cnn_preds,
        clip_preds,
        f"CLIP Linear Probe Correct, CNN Incorrect (First 16 of {len(clip_only_ids)} by sample ID)",
    )
    plot_error_grid(
        output_dir / "error_grid_shared_errors.png",
        raw_dataset,
        shared_err_ids,
        true_labels,
        cnn_preds,
        clip_preds,
        f"Shared Errors: Both Incorrect (First 16 of {len(shared_err_ids)} by sample ID)",
    )

    # Representative error types: deterministic first example of top frequent confusions & disagreements
    rep_ids: list[int] = []
    seen: set[int] = set()
    for mask_arr in (
        (true_labels == 3) & (cnn_preds == 5) & (clip_preds == 3),  # CNN 3->5 confusion
        (true_labels == 4) & (cnn_preds == 9) & (clip_preds == 4),  # CNN 4->9 confusion
        (true_labels == 5) & (clip_preds == 3) & (cnn_preds == 5),  # CLIP 5->3 confusion
        (true_labels == 9) & (clip_preds == 8) & (cnn_preds == 9),  # CLIP 9->8 confusion
        (~cnn_ok & ~clip_ok & (cnn_preds == clip_preds)),           # shared identical error
        (~cnn_ok & ~clip_ok & (cnn_preds != clip_preds)),           # shared distinct errors
    ):
        matches = np.where(mask_arr)[0]
        for m in matches[:3]:
            if int(m) not in seen and len(rep_ids) < 16:
                rep_ids.append(int(m))
                seen.add(int(m))

    plot_error_grid(
        output_dir / "error_grid_representative_types.png",
        raw_dataset,
        rep_ids,
        true_labels,
        cnn_preds,
        clip_preds,
        "Representative Error Types (Top Confusion Pairs & Shared Errors, Deterministic Selection)",
    )

    print(f"Phase 5.2 artifacts written to: {output_dir}")


if __name__ == "__main__":
    main()
