from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.predict_image import (
    DEFAULT_CHECKPOINT_PATH,
    load_image,
    load_model,
    predict_pil_image,
)
from inference.preprocessing import (
    EmptyImageError,
    ImageValidationError,
    preprocess_baseline,
    preprocess_image,
    preprocess_mnist,
    to_grayscale_with_alpha_compositing,
)
from models.cnn import MNIST_CNN


def make_synthetic_digit_1(
    mode: str = "L",
    size: tuple[int, int] = (200, 200),
    bg_color=255,
    fg_color=0,
) -> Image.Image:
    """Create a synthetic high-contrast digit '1' on a controlled canvas."""
    img = Image.new(mode, size, color=bg_color)
    draw = ImageDraw.Draw(img)
    cx = size[0] // 2
    draw.line([(cx, int(size[1] * 0.18)), (cx, int(size[1] * 0.82))], fill=fg_color, width=18)
    draw.line([(cx - 18, int(size[1] * 0.28)), (cx, int(size[1] * 0.18))], fill=fg_color, width=14)
    return img


def make_synthetic_digit_0_rgba_canvas(size: tuple[int, int] = (280, 280)) -> Image.Image:
    """Simulate an HTML5 canvas export: transparent background with black digit strokes."""
    img = Image.new("RGBA", size, color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([70, 50, 210, 230], outline=(0, 0, 0, 255), width=20)
    return img


def make_palette_transparent_digit() -> Image.Image:
    """Create a palette-based PNG (mode='P') with transparency metadata."""
    rgba = make_synthetic_digit_0_rgba_canvas((200, 200))
    buf = io.BytesIO()
    pal = rgba.convert("P", palette=Image.Palette.ADAPTIVE)
    pal.save(buf, format="PNG", transparency=0)
    buf.seek(0)
    loaded = Image.open(buf)
    loaded.load()
    return loaded


def assert_valid_model_tensor(tensor: torch.Tensor) -> None:
    assert tuple(tensor.shape) == (1, 1, 28, 28)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    assert float(tensor.min().item()) >= 0.0
    assert float(tensor.max().item()) <= 1.0


def test_grayscale_image_preprocessing() -> None:
    img = make_synthetic_digit_1(mode="L", bg_color=255, fg_color=0)
    out_pil, tensor = preprocess_image(img, method="mnist")
    assert out_pil.size == (28, 28)
    assert out_pil.mode == "L"
    assert_valid_model_tensor(tensor)
    assert float(tensor.sum().item()) > 10.0


def test_rgb_image_preprocessing() -> None:
    img = make_synthetic_digit_1(mode="RGB", bg_color=(240, 240, 240), fg_color=(20, 20, 40))
    out_pil, tensor = preprocess_image(img, method="mnist")
    assert out_pil.size == (28, 28)
    assert_valid_model_tensor(tensor)
    assert float(tensor.sum().item()) > 10.0


def test_rgba_transparent_canvas_preserves_black_strokes() -> None:
    rgba = make_synthetic_digit_0_rgba_canvas()
    gray, meta = to_grayscale_with_alpha_compositing(rgba)
    assert meta["had_alpha"] is True
    assert meta["composited_bg"] == "white"
    assert gray.mode == "L"

    for mode in ("mnist", "baseline"):
        _, tensor = preprocess_image(rgba, method=mode)
        assert_valid_model_tensor(tensor)
        assert float(tensor.sum().item()) > 15.0


def test_rgba_transparent_preserves_white_strokes() -> None:
    rgba = Image.new("RGBA", (200, 200), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.ellipse([50, 40, 150, 160], outline=(255, 255, 255, 255), width=16)
    _, meta = to_grayscale_with_alpha_compositing(rgba)
    assert meta["had_alpha"] is True
    assert meta["composited_bg"] == "black"
    _, tensor = preprocess_image(rgba, method="mnist")
    assert_valid_model_tensor(tensor)
    assert float(tensor.sum().item()) > 15.0


def test_palette_transparent_png() -> None:
    pal_img = make_palette_transparent_digit()
    assert pal_img.mode == "P"
    _, tensor = preprocess_image(pal_img, method="mnist")
    assert_valid_model_tensor(tensor)
    assert float(tensor.sum().item()) > 10.0


@pytest.mark.parametrize("method", ["mnist", "baseline"])
def test_fully_transparent_image_rejected(method: str) -> None:
    img = Image.new("RGBA", (128, 128), color=(0, 0, 0, 0))
    with pytest.raises(EmptyImageError):
        preprocess_image(img, method=method)


@pytest.mark.parametrize("method", ["mnist", "baseline"])
def test_blank_white_image_rejected(method: str) -> None:
    img = Image.new("L", (128, 128), color=255)
    with pytest.raises(EmptyImageError):
        preprocess_image(img, method=method)


@pytest.mark.parametrize("method", ["mnist", "baseline"])
def test_blank_black_image_rejected(method: str) -> None:
    img = Image.new("L", (128, 128), color=0)
    with pytest.raises(EmptyImageError):
        preprocess_image(img, method=method)


def test_blank_ruled_lines_only_rejected_in_mnist_mode() -> None:
    img = Image.new("L", (112, 112), color=230)
    draw = ImageDraw.Draw(img)
    for y in range(20, 112, 22):
        draw.line([(0, y), (111, y)], fill=165, width=2)
    with pytest.raises(EmptyImageError):
        preprocess_image(img, method="mnist")


def test_checkpoint_loading_and_missing_checkpoint() -> None:
    model = load_model(DEFAULT_CHECKPOINT_PATH, device="cpu")
    assert isinstance(model, MNIST_CNN)
    assert model.training is False
    assert sum(p.numel() for p in model.parameters()) == 206_922

    with pytest.raises(FileNotFoundError):
        load_model(PROJECT_ROOT / "checkpoints" / "nonexistent.pth")


@pytest.mark.parametrize("method", ["mnist", "baseline"])
def test_valid_handwritten_prediction_outputs(method: str) -> None:
    model = load_model(DEFAULT_CHECKPOINT_PATH, device="cpu")
    rgba_zero = make_synthetic_digit_0_rgba_canvas()
    result = predict_pil_image(rgba_zero, model, method=method)

    assert len(result["probabilities"]) == 10
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-5
    assert all(0.0 <= p <= 1.0 for p in result["probabilities"])
    expected_arg = max(range(10), key=lambda i: result["probabilities"][i])
    assert result["predicted_digit"] == expected_arg
    assert result["predicted_digit"] == 0
    assert result["top_score"] == result["probabilities"][result["predicted_digit"]]
    assert_valid_model_tensor(result["input_tensor"])


def test_invalid_file_and_invalid_method() -> None:
    with pytest.raises(FileNotFoundError):
        load_image(PROJECT_ROOT / "test_images" / "missing_digit.jpg")
    with pytest.raises(ImageValidationError):
        load_image(PROJECT_ROOT / "README.md")

    img = make_synthetic_digit_1()
    with pytest.raises(ValueError):
        preprocess_image(img, method="unknown_mode")


def test_direct_preprocess_functions_return_expected_outputs() -> None:
    img = make_synthetic_digit_1(mode="RGB", bg_color=(255, 255, 255), fg_color=(0, 0, 0))
    pil_m, t_m, meta = preprocess_mnist(img)
    pil_b, t_b = preprocess_baseline(img)
    assert pil_m.size == (28, 28) and pil_b.size == (28, 28)
    assert_valid_model_tensor(t_m)
    assert_valid_model_tensor(t_b)
    assert meta["inverted"] is True


def test_no_heavy_research_imports_loaded() -> None:
    script = (
        "import sys; "
        "import inference.preprocessing; "
        "import inference.predict_image; "
        "loaded = {m.split('.')[0] for m in sys.modules}; "
        "forbidden = loaded & {'experiments', 'matplotlib', 'torchvision'}; "
        "assert not forbidden, f'Forbidden modules loaded: {sorted(forbidden)}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
