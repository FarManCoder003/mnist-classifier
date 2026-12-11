import argparse
import csv
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cnn.compare_preprocessing import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    IMAGE_EXTENSIONS,
    RESULTS_DIR,
    TEST_IMAGES_DIR,
    otsu_threshold,
    preprocess_baseline,
    preprocess_mnist_style,
)
from experiments.cnn.preprocessing_cc import preprocess_mnist_style_cc
from experiments.cnn.preprocessing_refined import otsu_threshold_fast, preprocess_mnist_refined
from experiments.cnn.synthetic_robustness import (
    CONDITIONS,
    EXTERNAL_CONDITIONS,
    generate_condition_image,
    preprocess_original_tensor,
    sample_stratified_mnist,
)
from models.cnn import MNIST_CNN

ALL_PIPELINES = {
    "original_tensor": ("Original Tensor", lambda im: preprocess_original_tensor(im)),
    "baseline": ("Baseline", lambda im: preprocess_baseline(im)),
    "mnist_style": ("MNIST-style", lambda im: preprocess_mnist_style(im, strip_border_bars=True)[:2]),
    "mnist_style_cc": ("MNIST-style + CC", lambda im: preprocess_mnist_style_cc(im, strip_border_bars=True)[:2]),
    "d_median": ("D: Median Bg", lambda im: preprocess_mnist_refined(im, bg_mode="median", line_mode="none")[:2]),
    "d_p75": ("D: P75 Bg", lambda im: preprocess_mnist_refined(im, bg_mode="p75", line_mode="none")[:2]),
    "d_adaptive_mad": ("D: Adaptive MAD", lambda im: preprocess_mnist_refined(im, bg_mode="adaptive_mad", line_mode="none")[:2]),
    "e_morph_tophat": ("E: Morph Top-Hat", lambda im: preprocess_mnist_refined(im, bg_mode="p98", line_mode="morph_tophat")[:2]),
    "e_row_p15": ("E: Row P15", lambda im: preprocess_mnist_refined(im, bg_mode="p98", line_mode="row_p15")[:2]),
    "combined_mad_morph": ("Combined (MAD+Morph)", lambda im: preprocess_mnist_refined(im, bg_mode="adaptive_mad", line_mode="morph_tophat")[:2]),
    "combined_mad_rowp15": ("Combined (MAD+RowP15)", lambda im: preprocess_mnist_refined(im, bg_mode="adaptive_mad", line_mode="row_p15")[:2]),
}


def verify_otsu_equivalence() -> None:
    rng = np.random.default_rng(123)
    for _ in range(10):
        arr = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        t_ref = otsu_threshold(arr)
        t_fast = otsu_threshold_fast(arr)
        if t_ref != t_fast:
            raise AssertionError(f"Otsu mismatch: {t_ref} vs {t_fast}")


def save_csv_metrics(
    path: Path,
    methods: list[str],
    acc_map: dict[str, dict[str, float]],
    per_digit_map: dict[str, dict[str, dict[int, float]]],
    total: int,
    per_digit_n: int,
) -> tuple[Path, Path]:
    overall_path = path.with_name(f"{path.stem}_results.csv")
    per_digit_path = path.with_name(f"{path.stem}_per_digit.csv")

    with overall_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "method", "correct", "total", "accuracy_pct"])
        writer.writeheader()
        for cond in CONDITIONS:
            for m in methods:
                acc = acc_map[cond][m]
                writer.writerow(
                    {
                        "condition": cond,
                        "method": m,
                        "correct": int(round(acc / 100.0 * total)),
                        "total": total,
                        "accuracy_pct": f"{acc:.2f}",
                    }
                )

    with per_digit_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "method", "digit", "correct", "total", "accuracy_pct"])
        writer.writeheader()
        for cond in CONDITIONS:
            for m in methods:
                for d in range(10):
                    d_acc = per_digit_map[cond][m][d]
                    writer.writerow(
                        {
                            "condition": cond,
                            "method": m,
                            "digit": d,
                            "correct": int(round(d_acc / 100.0 * per_digit_n)),
                            "total": per_digit_n,
                            "accuracy_pct": f"{d_acc:.2f}",
                        }
                    )

    return overall_path, per_digit_path


def print_condition_table(title: str, methods: list[str], acc_map: dict[str, dict[str, float]]) -> None:
    print(f"\n{title}")
    col_w = 15
    header = f"{'Condition':<23} | " + " | ".join(f"{m:>{col_w}}" for m in methods)
    print(header)
    print("-" * len(header))
    for cond in CONDITIONS:
        vals = " | ".join(f"{acc_map[cond][m]:>{col_w - 1}.2f}%" for m in methods)
        print(f"{cond:<23} | {vals}")
    print("-" * len(header))
    ext_vals = " | ".join(
        f"{np.mean([acc_map[c][m] for c in EXTERNAL_CONDITIONS]):>{col_w - 1}.2f}%" for m in methods
    )
    all_vals = " | ".join(
        f"{np.mean([acc_map[c][m] for c in CONDITIONS]):>{col_w - 1}.2f}%" for m in methods
    )
    print(f"{'Mean (10 ext. conds)':<23} | {ext_vals}")
    print(f"{'Mean (all 12 conds)':<23} | {all_vals}")


def print_per_digit_table(
    title: str,
    methods: list[str],
    per_digit_map: dict[str, dict[str, dict[int, float]]],
    conditions_subset: tuple[str, ...],
) -> None:
    print(f"\n{title}")
    col_w = 15
    header = f"{'Digit':<6} | " + " | ".join(f"{m:>{col_w}}" for m in methods)
    print(header)
    print("-" * len(header))
    for d in range(10):
        vals = " | ".join(
            f"{np.mean([per_digit_map[c][m][d] for c in conditions_subset]):>{col_w - 1}.2f}%"
            for m in methods
        )
        print(f"{d:<6} | {vals}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Experiments D, E, and Combined 7-Way Evaluation on synthetic & external data."
    )
    parser.add_argument("--per-digit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "mnist_cnn.pth")
    parser.add_argument("--save-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    verify_otsu_equivalence()

    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
    save_dir = args.save_dir if args.save_dir.is_absolute() else PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = MNIST_CNN().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=None)
    samples = sample_stratified_mnist(dataset, per_digit=args.per_digit, seed=args.seed)
    labels_arr = np.array([lbl for _, _, lbl in samples], dtype=np.int64)
    total = len(samples)

    pipeline_keys = list(ALL_PIPELINES.keys())
    acc_map: dict[str, dict[str, float]] = {c: {} for c in CONDITIONS}
    per_digit_map: dict[str, dict[str, dict[int, float]]] = {
        c: {m: {} for m in pipeline_keys} for c in CONDITIONS
    }
    preds_store: dict[str, dict[str, np.ndarray]] = {c: {} for c in CONDITIONS}

    # Retain condition images for difficult native & error plots
    native_images = [img for _, img, _ in samples]
    saved_cond_images: dict[str, list[Image.Image]] = {}

    print(f"Running Experiments D, E, and Combined Evaluation (N={total}, {args.per_digit}/digit, seed={args.seed})...")

    for cond_idx, cond in enumerate(CONDITIONS):
        cond_rng = np.random.default_rng(args.seed + (cond_idx + 1) * 1000)
        cond_images = [generate_condition_image(img, cond, cond_rng) for _, img, _ in samples]
        if cond in {"native_mnist_dark", "notebook_lines", "realistic_paper_combo"}:
            saved_cond_images[cond] = cond_images

        for m_key in pipeline_keys:
            _, fn = ALL_PIPELINES[m_key]
            tensors = [fn(im)[1] for im in cond_images]
            batch = torch.cat(tensors, dim=0).to(device)
            with torch.inference_mode():
                preds = model(batch).argmax(dim=1).cpu().numpy()

            preds_store[cond][m_key] = preds
            acc = 100.0 * float((preds == labels_arr).mean())
            acc_map[cond][m_key] = acc

            for d in range(10):
                d_mask = labels_arr == d
                per_digit_map[cond][m_key][d] = 100.0 * float((preds[d_mask] == d).mean())

    # ------------------------------------------------------------
    # Experiment D Summary
    # ------------------------------------------------------------
    d_methods = ["original_tensor", "mnist_style_cc", "d_median", "d_p75", "d_adaptive_mad"]
    print_condition_table("EXPERIMENT D: Adaptive Background Suppression (with CC)", d_methods, acc_map)
    print_per_digit_table(
        "Experiment D Per-Digit Accuracy (%) on Native MNIST (native_mnist_dark):",
        d_methods,
        per_digit_map,
        ("native_mnist_dark",),
    )
    print_per_digit_table(
        "Experiment D Per-Digit Macro-Average (%) across 10 External Conditions:",
        d_methods,
        per_digit_map,
        EXTERNAL_CONDITIONS,
    )
    save_csv_metrics(save_dir / "experiment_d", d_methods, acc_map, per_digit_map, total, args.per_digit)

    # Select best D (highest native MNIST, tie-broken by 10-ext mean)
    d_candidates = ["d_median", "d_p75", "d_adaptive_mad"]
    best_d = max(
        d_candidates,
        key=lambda m: (
            acc_map["native_mnist_dark"][m],
            np.mean([acc_map[c][m] for c in EXTERNAL_CONDITIONS]),
        ),
    )

    # ------------------------------------------------------------
    # Experiment E Summary
    # ------------------------------------------------------------
    e_methods = ["mnist_style_cc", "e_morph_tophat", "e_row_p15"]
    print_condition_table("EXPERIMENT E: Horizontal Notebook-Line Suppression (p98 Bg + CC)", e_methods, acc_map)
    print_per_digit_table(
        "Experiment E Per-Digit Accuracy (%) on notebook_lines:",
        e_methods,
        per_digit_map,
        ("notebook_lines",),
    )
    print_per_digit_table(
        "Experiment E Per-Digit Macro-Average (%) across 10 External Conditions:",
        e_methods,
        per_digit_map,
        EXTERNAL_CONDITIONS,
    )
    save_csv_metrics(save_dir / "experiment_e", e_methods, acc_map, per_digit_map, total, args.per_digit)

    # Evaluate external test_images/ across E variants & combined candidates
    ext_paths = sorted(
        p for p in TEST_IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    print("\nExternal test_images/ Comparison (Uncalibrated Softmax Scores):")
    ext_check_keys = [
        "baseline",
        "mnist_style",
        "mnist_style_cc",
        best_d,
        "e_morph_tophat",
        "e_row_p15",
        "combined_mad_morph",
        "combined_mad_rowp15",
    ]
    for p in ext_paths:
        im = Image.open(p)
        parts = []
        for k in ext_check_keys:
            _, fn = ALL_PIPELINES[k]
            _, t = fn(im)
            with torch.inference_mode():
                probs = F.softmax(model(t.to(device)), dim=1)[0]
            pred = int(probs.argmax().item())
            parts.append(f"{k}={pred}({probs[pred]*100:.1f}%)")
        print(f"  {p.name:<30}: " + " | ".join(parts))

    # Select best E & combined_de balancing external macro-avg, lined conditions, and non-lined crossbar digits
    e_candidates = ["e_morph_tophat", "e_row_p15"]
    best_e = max(
        e_candidates,
        key=lambda m: (
            np.mean([acc_map[c][m] for c in EXTERNAL_CONDITIONS]),
            acc_map["bright_bg_clean"][m],
        ),
    )
    combined_de = "combined_mad_rowp15" if best_e == "e_row_p15" else "combined_mad_morph"

    print(f"\nSelected Best D: {best_d} | Best E: {best_e} | Combined: {combined_de}")

    # ------------------------------------------------------------
    # Combined 7-Way Evaluation
    # ------------------------------------------------------------
    seven_methods = [
        "original_tensor",
        "baseline",
        "mnist_style",
        "mnist_style_cc",
        best_d,
        best_e,
        combined_de,
    ]
    print_condition_table("COMBINED 7-WAY EVALUATION", seven_methods, acc_map)
    print_per_digit_table(
        "Combined 7-Way Per-Digit Accuracy (%) on Native MNIST:",
        seven_methods,
        per_digit_map,
        ("native_mnist_dark",),
    )
    print_per_digit_table(
        "Combined 7-Way Per-Digit Macro-Average (%) across 10 External Conditions:",
        seven_methods,
        per_digit_map,
        EXTERNAL_CONDITIONS,
    )
    save_csv_metrics(save_dir / "combined_de", seven_methods, acc_map, per_digit_map, total, args.per_digit)

    # Prediction changes: mnist_style_cc -> combined_de
    print(f"\nPrediction Changes (mnist_style_cc -> {combined_de}):")
    print(f"{'Condition':<23} | {'Changed':>8} | {'Fixed (W->R)':>13} | {'Broken (R->W)':>14} | {'Net':>6}")
    print("-" * 76)
    for cond in CONDITIONS:
        p_old = preds_store[cond]["mnist_style_cc"]
        p_new = preds_store[cond][combined_de]
        changed = int((p_old != p_new).sum())
        fixed = int(((p_old != labels_arr) & (p_new == labels_arr)).sum())
        broken = int(((p_old == labels_arr) & (p_new != labels_arr)).sum())
        print(f"{cond:<23} | {changed:>8} | {fixed:>13} | {broken:>14} | {fixed - broken:>+6}")

    # ------------------------------------------------------------
    # Visual 1: Difficult Native MNIST images (p98 vs Experiment D variants)
    # ------------------------------------------------------------
    p_p98 = preds_store["native_mnist_dark"]["mnist_style_cc"]
    p_mad = preds_store["native_mnist_dark"][best_d]
    recovered_idxs = np.where((p_p98 != labels_arr) & (p_mad == labels_arr))[0][:6]
    if len(recovered_idxs) == 0:
        recovered_idxs = np.where(p_p98 != labels_arr)[0][:6]

    if len(recovered_idxs) > 0:
        d_cols = ["original_tensor", "mnist_style_cc", "d_median", "d_p75", "d_adaptive_mad"]
        fig_d, axes_d = plt.subplots(len(recovered_idxs), len(d_cols), figsize=(11, 2.2 * len(recovered_idxs)))
        if len(recovered_idxs) == 1:
            axes_d = np.expand_dims(axes_d, axis=0)
        for r_i, s_idx in enumerate(recovered_idxs):
            im = native_images[s_idx]
            lbl = int(labels_arr[s_idx])
            for c_i, m_key in enumerate(d_cols):
                pil_28, _ = ALL_PIPELINES[m_key][1](im)
                pred_v = int(preds_store["native_mnist_dark"][m_key][s_idx])
                ax = axes_d[r_i, c_i]
                ax.imshow(pil_28, cmap="gray", vmin=0, vmax=255)
                color = "green" if pred_v == lbl else "red"
                prefix = f"{ALL_PIPELINES[m_key][0]}\n" if r_i == 0 else ""
                ax.set_title(f"{prefix}A:{lbl} P:{pred_v}", fontsize=8, color=color)
                ax.axis("off")
        plt.suptitle("Experiment D: Native MNIST Images Where P98 Failed vs. Adaptive Variants", fontsize=11)
        plt.tight_layout()
        plt.savefig(save_dir / "experiment_d_difficult_native.png", dpi=150)
        plt.close(fig_d)

    # ------------------------------------------------------------
    # Visual 2: Experiment E 4-stage pipeline on targeted images
    # ------------------------------------------------------------
    win_line_mode = "row_p15" if best_e == "e_row_p15" else "morph_tophat"
    # Pick a synthetic digit 7 from notebook_lines and realistic_paper_combo
    idx_seven = int(np.where(labels_arr == 7)[0][0])
    stage_inputs = [
        ("notebook_lines (7)", saved_cond_images["notebook_lines"][idx_seven]),
        ("realistic_paper (7)", saved_cond_images["realistic_paper_combo"][idx_seven]),
    ]
    for target_name in ("digit_7_with_a_crossbar.jpg", "digit_4_with_a_open top.jpg", "9.jpg"):
        tp = TEST_IMAGES_DIR / target_name
        if tp.exists():
            stage_inputs.append((target_name, Image.open(tp)))

    fig_e, axes_e = plt.subplots(len(stage_inputs), 4, figsize=(12, 2.7 * len(stage_inputs)))
    if len(stage_inputs) == 1:
        axes_e = np.expand_dims(axes_e, axis=0)
    stage_titles = [
        "1. Original",
        f"2. Detected Horiz. ({win_line_mode})",
        "3. Suppressed Image",
        "4. Final 28x28 Result",
    ]
    for r_i, (label_name, im_in) in enumerate(stage_inputs):
        out_28, t_out, dbg = preprocess_mnist_refined(
            im_in, bg_mode="adaptive_mad", line_mode=win_line_mode, return_debug=True
        )
        with torch.inference_mode():
            probs = F.softmax(model(t_out.to(device)), dim=1)[0]
        pred_v = int(probs.argmax().item())

        panels = [
            (im_in.convert("L"), label_name, None),
            (dbg["detected_lines"], "Detected Horiz.", (0, 255)),
            (dbg["suppressed_arr"], "Suppressed (inv.)", (0, 255)),
            (out_28, f"Pred: {pred_v} ({probs[pred_v]*100:.1f}%)", (0, 255)),
        ]
        for c_i, (arr_im, sub_t, clim) in enumerate(panels):
            ax = axes_e[r_i, c_i]
            if clim is None:
                ax.imshow(arr_im, cmap="gray")
            else:
                ax.imshow(arr_im, cmap="gray", vmin=clim[0], vmax=clim[1])
            title_txt = f"{stage_titles[c_i]}\n{sub_t}" if r_i == 0 else sub_t
            ax.set_title(title_txt, fontsize=8)
            ax.axis("off")

    plt.suptitle(f"Experiment E: Horizontal Line Suppression Stages ({win_line_mode})", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_dir / "experiment_e_line_stages.png", dpi=150)
    plt.close(fig_e)

    # ------------------------------------------------------------
    # Visual 3: Combined 7-Way Accuracy Bar Chart
    # ------------------------------------------------------------
    fig_c, ax_c = plt.subplots(figsize=(16, 6))
    x = np.arange(len(CONDITIONS))
    width = 0.11
    for i, m_key in enumerate(seven_methods):
        vals = [acc_map[c][m_key] for c in CONDITIONS]
        ax_c.bar(x + (i - 3.0) * width, vals, width=width, label=ALL_PIPELINES[m_key][0])

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(CONDITIONS, rotation=30, ha="right")
    ax_c.set_ylim(0, 105)
    ax_c.set_ylabel("Accuracy (%)")
    ax_c.set_title(f"Combined 7-Way Robustness Comparison (N={total} MNIST Samples, Seed={args.seed})")
    ax_c.grid(axis="y", alpha=0.3)
    ax_c.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_dir / "combined_de_accuracy.png", dpi=150)
    plt.close(fig_c)

    # ------------------------------------------------------------
    # Visual 4: Error examples for combined_de
    # ------------------------------------------------------------
    err_records = []
    for cond in ("native_mnist_dark", "notebook_lines", "realistic_paper_combo"):
        p_comb = preds_store[cond][combined_de]
        err_idxs = np.where(p_comb != labels_arr)[0][:4]
        for s_idx in err_idxs:
            in_im = saved_cond_images[cond][int(s_idx)]
            out_28, _ = ALL_PIPELINES[combined_de][1](in_im)
            err_records.append((cond, int(s_idx), int(labels_arr[s_idx]), int(p_comb[s_idx]), in_im, out_28))

    print(f"\nSample error examples for {combined_de} (plotted in combined_de_errors.png):")
    if err_records:
        fig_err, axes_err = plt.subplots(len(err_records), 2, figsize=(6, 2.0 * len(err_records)))
        if len(err_records) == 1:
            axes_err = np.expand_dims(axes_err, axis=0)
        for r_i, (cond, s_idx, act, pred_v, in_im, out_28) in enumerate(err_records):
            print(f"  - {cond} sample#{s_idx}: actual={act}, predicted={pred_v}")
            axes_err[r_i, 0].imshow(in_im, cmap="gray")
            axes_err[r_i, 0].set_title(f"{cond} #{s_idx}", fontsize=8)
            axes_err[r_i, 0].axis("off")
            axes_err[r_i, 1].imshow(out_28, cmap="gray", vmin=0, vmax=255)
            axes_err[r_i, 1].set_title(f"A:{act} -> P:{pred_v}", fontsize=8, color="red")
            axes_err[r_i, 1].axis("off")
        plt.suptitle(f"Representative Error Examples ({combined_de})", fontsize=10)
        plt.tight_layout()
        plt.savefig(save_dir / "combined_de_errors.png", dpi=140)
        plt.close(fig_err)

    print("\nSaved CSVs and visualisations to:", save_dir)


if __name__ == "__main__":
    main()
