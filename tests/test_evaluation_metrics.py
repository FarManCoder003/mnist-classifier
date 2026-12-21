from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.phase5_cnn_vs_clip import (
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_mcnemar,
    compute_paired_bootstrap,
)


def test_confusion_matrix_and_per_class_metrics_including_absent_class() -> None:
    # 3 classes: class 2 is never predicted (absent predicted class edge case)
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1, 0, 1], dtype=np.int64)

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)
    expected_cm = np.array(
        [
            [1, 1, 0],
            [0, 2, 0],
            [1, 1, 0],
        ],
        dtype=np.int64,
    )
    assert np.array_equal(cm, expected_cm)

    metrics = compute_classification_metrics(y_true, y_pred, num_classes=3)
    assert metrics["total"] == 6
    assert metrics["correct"] == 3
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["error_rate"] == pytest.approx(0.5)

    c0, c1, c2 = metrics["per_class"]
    # Class 0: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5, err=0.5
    assert c0["precision"] == pytest.approx(0.5)
    assert c0["recall"] == pytest.approx(0.5)
    assert c0["f1"] == pytest.approx(0.5)
    assert c0["error_rate"] == pytest.approx(0.5)

    # Class 1: TP=2, FP=2, FN=0 -> P=0.5, R=1.0, F1=2/3, err=0.0
    assert c1["precision"] == pytest.approx(0.5)
    assert c1["recall"] == pytest.approx(1.0)
    assert c1["f1"] == pytest.approx(2.0 / 3.0)
    assert c1["error_rate"] == pytest.approx(0.0)

    # Class 2: TP=0, FP=0, FN=2 -> P=0.0, R=0.0, F1=0.0, err=1.0
    assert c2["predicted_count"] == 0
    assert c2["precision"] == 0.0
    assert c2["recall"] == 0.0
    assert c2["f1"] == 0.0
    assert c2["error_rate"] == pytest.approx(1.0)

    expected_macro_f1 = (0.5 + (2.0 / 3.0) + 0.0) / 3.0
    assert metrics["macro_f1"] == pytest.approx(expected_macro_f1)
    assert metrics["weighted_f1"] == pytest.approx(expected_macro_f1)


def test_weighted_f1_differs_from_macro_under_class_imbalance() -> None:
    y_true = np.array([0, 0, 0, 0, 1], dtype=np.int64)
    y_pred = np.array([0, 0, 0, 0, 0], dtype=np.int64)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=2)
    # Class 0: TP=4, FP=1, FN=0 -> F1 = 8/9; Class 1: F1 = 0
    f1_0 = 8.0 / 9.0
    assert metrics["macro_f1"] == pytest.approx(f1_0 / 2.0)
    assert metrics["weighted_f1"] == pytest.approx((4.0 / 5.0) * f1_0)


def test_mcnemar_exact_and_continuity_corrected() -> None:
    # Known small synthetic case: b = 10, c = 2, n = 12
    # Exact two-sided binomial p = 2 * sum_{i=0}^{2} C(12, i) / 2^12 = 2 * (1 + 12 + 66) / 4096
    a_ok = np.array([True] * 20 + [True] * 10 + [False] * 2 + [False] * 5)
    b_ok = np.array([True] * 20 + [False] * 10 + [True] * 2 + [False] * 5)
    res = compute_mcnemar(a_ok, b_ok)

    assert res["both_correct"] == 20
    assert res["a_only_correct"] == 10
    assert res["b_only_correct"] == 2
    assert res["both_wrong"] == 5

    expected_exact_p = 2.0 * (1 + 12 + 66) / 4096.0
    assert res["exact_binomial_p_value"] == pytest.approx(expected_exact_p, rel=1e-9)

    expected_chi2 = ((abs(10 - 2) - 1) ** 2) / 12.0
    expected_chi2_p = math.erfc(math.sqrt(expected_chi2 / 2.0))
    assert res["continuity_corrected_chi2"] == pytest.approx(expected_chi2, rel=1e-9)
    assert res["continuity_corrected_p_value"] == pytest.approx(expected_chi2_p, rel=1e-9)


def test_mcnemar_edge_cases_zero_and_equal_discordant() -> None:
    same = np.array([True, False, True])
    res_zero = compute_mcnemar(same, same)
    assert res_zero["discordant_total"] == 0
    assert res_zero["exact_binomial_p_value"] == 1.0
    assert res_zero["continuity_corrected_chi2"] == 0.0
    assert res_zero["continuity_corrected_p_value"] == 1.0

    # |b - c| == 1 -> continuity correction clamps numerator to 0
    a_ok = np.array([True, True, False])
    b_ok = np.array([False, False, True])
    res_one = compute_mcnemar(a_ok, b_ok)
    assert res_one["continuity_corrected_chi2"] == 0.0
    assert res_one["continuity_corrected_p_value"] == 1.0
    assert res_one["exact_binomial_p_value"] == 1.0


def test_calibration_brier_nll_and_15_bin_ece() -> None:
    # 3 samples, 3 classes, with explicit bin boundaries and empty bins
    y_true = np.array([0, 1, 2], dtype=np.int64)
    probs = np.array(
        [
            [0.9, 0.1, 0.0],   # conf=0.9 (bin 13: (13/15, 14/15]), correct=1
            [0.6, 0.4, 0.0],   # conf=0.6 (bin 8: (8/15, 9/15]), correct=0
            [0.0, 0.0, 1.0],   # conf=1.0 (bin 14: (14/15, 1.0]), correct=1
        ],
        dtype=np.float64,
    )
    cal = compute_calibration_metrics(y_true, probs, n_bins=15)

    # Brier: ((0.1^2 + 0.1^2) + (0.6^2 + 0.6^2) + 0) / 3 = (0.02 + 0.72) / 3
    expected_brier = (0.02 + 0.72) / 3.0
    expected_nll = -(math.log(0.9) + math.log(0.4) + math.log(1.0)) / 3.0
    expected_ece = (abs(1.0 - 0.9) + abs(0.0 - 0.6) + abs(1.0 - 1.0)) / 3.0

    assert cal["brier_score"] == pytest.approx(expected_brier, rel=1e-9)
    assert cal["nll"] == pytest.approx(expected_nll, rel=1e-9)
    assert cal["ece"] == pytest.approx(expected_ece, rel=1e-9)
    assert len(cal["bins"]) == 15

    non_empty_counts = sum(b["count"] for b in cal["bins"] if b["count"] > 0)
    empty_bins = [b for b in cal["bins"] if b["count"] == 0]
    assert non_empty_counts == 3
    assert len(empty_bins) == 12
    for empty_bin in empty_bins:
        assert empty_bin["avg_confidence"] is None
        assert empty_bin["empirical_accuracy"] is None
        assert empty_bin["gap"] == 0.0


def test_paired_bootstrap_shared_indices_and_determinism() -> None:
    # Identical predictions for both models -> zero difference across all shared bootstrap draws
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0], dtype=np.int64)
    preds = np.array([0, 1, 0, 0, 1, 2, 1, 1, 2, 0], dtype=np.int64)

    identical = compute_paired_bootstrap(
        y_true, preds, preds, n_resamples=200, seed=42, num_classes=3
    )
    assert identical["paired_shared_indices"] is True
    assert identical["accuracy_diff"]["ci_95_low_pp"] == 0.0
    assert identical["accuracy_diff"]["ci_95_high_pp"] == 0.0
    assert identical["macro_f1_diff"]["ci_95_low_pp"] == 0.0
    assert identical["macro_f1_diff"]["ci_95_high_pp"] == 0.0

    # Non-identical models -> exact bit-for-bit determinism under fixed seed
    preds_b = np.array([0, 0, 0, 0, 0, 2, 1, 1, 2, 0], dtype=np.int64)
    run1 = compute_paired_bootstrap(
        y_true, preds, preds_b, n_resamples=500, seed=42, num_classes=3
    )
    run2 = compute_paired_bootstrap(
        y_true, preds, preds_b, n_resamples=500, seed=42, num_classes=3
    )
    assert run1 == run2
    assert run1["accuracy_diff"]["ci_95_low_pp"] <= run1["accuracy_diff"]["observed_pp"] <= run1["accuracy_diff"]["ci_95_high_pp"]
