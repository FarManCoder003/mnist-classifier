from __future__ import annotations

import base64
import io
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.main as app_main
from app.main import MAX_IMAGE_DIMENSION, MAX_UPLOAD_BYTES, app
from models.cnn import MNIST_CNN


def encode_image_bytes(image: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def make_digit_1(mode: str = "L", bg=255, fg=0, size=(200, 200)) -> Image.Image:
    img = Image.new(mode, size, color=bg)
    draw = ImageDraw.Draw(img)
    cx = size[0] // 2
    draw.line([(cx, int(size[1] * 0.18)), (cx, int(size[1] * 0.82))], fill=fg, width=18)
    draw.line([(cx - 18, int(size[1] * 0.28)), (cx, int(size[1] * 0.18))], fill=fg, width=14)
    return img


def make_rgba_canvas_digit_0(size=(280, 280)) -> Image.Image:
    img = Image.new("RGBA", size, color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([70, 50, 210, 230], outline=(0, 0, 0, 255), width=20)
    return img


def assert_valid_predict_payload(data: dict, expected_mode: str) -> None:
    assert data["model"] == "MNIST_CNN"
    assert data["preprocessing_mode"] == expected_mode
    assert isinstance(data["predicted_digit"], int)
    assert 0 <= data["predicted_digit"] <= 9

    scores = data["scores"]
    assert len(scores) == 10
    assert [item["digit"] for item in scores] == list(range(10))
    prob_values = [item["score"] for item in scores]
    assert all(0.0 <= p <= 1.0 for p in prob_values)
    assert abs(sum(prob_values) - 1.0) < 1e-4

    best_digit = max(scores, key=lambda item: item["score"])["digit"]
    assert data["predicted_digit"] == best_digit

    preview_bytes = base64.b64decode(data["preprocessed_image"], validate=True)
    with Image.open(io.BytesIO(preview_bytes)) as preview_img:
        assert preview_img.format == "PNG"
        assert preview_img.size == (28, 28)


def test_health_and_startup_model_loading() -> None:
    with TestClient(app) as client:
        assert getattr(app.state, "model_loaded", False) is True
        assert isinstance(app.state.model, MNIST_CNN)
        assert app.state.model.training is False

        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ok",
            "model_loaded": True,
            "model": "MNIST_CNN",
            "device": "cpu",
            "preprocessing_modes": ["mnist", "baseline"],
        }


def test_model_loaded_once_per_lifespan(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    real_load_model = app_main.load_model

    def counting_load_model(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_load_model(*args, **kwargs)

    monkeypatch.setattr(app_main, "load_model", counting_load_model)

    png_bytes = encode_image_bytes(make_digit_1(), "PNG")
    with TestClient(app) as client:
        assert calls == 1
        for _ in range(3):
            resp = client.post(
                "/api/predict",
                files={"file": ("digit.png", png_bytes, "image/png")},
                data={"preprocessing_mode": "mnist"},
            )
            assert resp.status_code == 200
        assert calls == 1


@pytest.mark.parametrize(
    ("fmt", "filename", "mime"),
    [
        ("PNG", "digit.png", "image/png"),
        ("JPEG", "digit.jpg", "image/jpeg"),
        ("WEBP", "digit.webp", "image/webp"),
    ],
)
def test_predict_supported_formats(fmt: str, filename: str, mime: str) -> None:
    img = make_digit_1(mode="RGB", bg=(245, 245, 245), fg=(15, 15, 15))
    payload = encode_image_bytes(img, fmt)
    with TestClient(app) as client:
        resp = client.post(
            "/api/predict",
            files={"file": (filename, payload, mime)},
            data={"preprocessing_mode": "mnist"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert_valid_predict_payload(body, "mnist")
        assert body["predicted_digit"] == 1


def test_predict_rgba_transparent_drawing_canvas() -> None:
    rgba_bytes = encode_image_bytes(make_rgba_canvas_digit_0(), "PNG")
    with TestClient(app) as client:
        for mode in ("mnist", "baseline"):
            resp = client.post(
                "/api/predict",
                files={"file": ("canvas.png", rgba_bytes, "image/png")},
                data={"preprocessing_mode": mode},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert_valid_predict_payload(body, mode)
            assert body["predicted_digit"] == 0


@pytest.mark.parametrize(
    ("label", "img"),
    [
        ("blank_white", Image.new("L", (128, 128), color=255)),
        ("blank_black", Image.new("L", (128, 128), color=0)),
        ("fully_transparent", Image.new("RGBA", (128, 128), color=(0, 0, 0, 0))),
    ],
)
def test_blank_and_transparent_images_rejected(label: str, img: Image.Image) -> None:
    raw = encode_image_bytes(img, "PNG")
    with TestClient(app) as client:
        for mode in ("mnist", "baseline"):
            resp = client.post(
                "/api/predict",
                files={"file": (f"{label}.png", raw, "image/png")},
                data={"preprocessing_mode": mode},
            )
            assert resp.status_code == 422
            assert "detail" in resp.json()


def test_corrupted_and_empty_uploads_rejected() -> None:
    with TestClient(app) as client:
        corrupted = client.post(
            "/api/predict",
            files={"file": ("broken.png", b"not_a_real_png_stream_12345", "image/png")},
        )
        assert corrupted.status_code == 400

        empty = client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty.status_code == 422


def test_unsupported_image_format_spoofed_extension_rejected() -> None:
    bmp_bytes = encode_image_bytes(make_digit_1(), "BMP")
    with TestClient(app) as client:
        resp = client.post(
            "/api/predict",
            files={"file": ("spoofed.png", bmp_bytes, "image/png")},
        )
        assert resp.status_code == 400
        assert "Unsupported image format" in resp.json()["detail"]


def test_oversized_upload_rejected() -> None:
    oversized = b"\x00" * (MAX_UPLOAD_BYTES + 1)
    with TestClient(app) as client:
        resp = client.post(
            "/api/predict",
            files={"file": ("huge.png", oversized, "image/png")},
        )
        assert resp.status_code == 413


def test_excessive_image_dimensions_rejected() -> None:
    accepted_img = Image.new("L", (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), color=255)
    draw = ImageDraw.Draw(accepted_img)
    draw.line([(900, 350), (900, 1700)], fill=0, width=120)
    ok_raw = encode_image_bytes(accepted_img, "PNG")
    assert len(ok_raw) < MAX_UPLOAD_BYTES

    rejected_img = Image.new("L", (MAX_IMAGE_DIMENSION + 1, MAX_IMAGE_DIMENSION + 1), color=255)
    bad_raw = encode_image_bytes(rejected_img, "PNG")
    assert len(bad_raw) < MAX_UPLOAD_BYTES

    with TestClient(app) as client:
        ok_resp = client.post(
            "/api/predict",
            files={"file": ("2048x2048.png", ok_raw, "image/png")},
            data={"preprocessing_mode": "mnist"},
        )
        assert ok_resp.status_code == 200
        assert_valid_predict_payload(ok_resp.json(), "mnist")

        bad_resp = client.post(
            "/api/predict",
            files={"file": ("2049x2049.png", bad_raw, "image/png")},
        )
        assert bad_resp.status_code == 400
        assert "dimensions" in bad_resp.json()["detail"].lower()


def test_invalid_preprocessing_mode_rejected() -> None:
    raw = encode_image_bytes(make_digit_1(), "PNG")
    with TestClient(app) as client:
        resp = client.post(
            "/api/predict",
            files={"file": ("digit.png", raw, "image/png")},
            data={"preprocessing_mode": "invalid_mode"},
        )
        assert resp.status_code == 422


def test_model_unavailable_returns_503() -> None:
    raw = encode_image_bytes(make_digit_1(), "PNG")
    with TestClient(app) as client:
        orig_model = app.state.model
        orig_loaded = app.state.model_loaded
        try:
            app.state.model = None
            app.state.model_loaded = False

            h_resp = client.get("/api/health")
            assert h_resp.status_code == 503

            p_resp = client.post(
                "/api/predict",
                files={"file": ("digit.png", raw, "image/png")},
            )
            assert p_resp.status_code == 503
        finally:
            app.state.model = orig_model
            app.state.model_loaded = orig_loaded


@pytest.mark.parametrize(
    ("filename", "expected_digit"),
    [
        ("narrow_digit_1.jpg", 1),
        ("curved_digit_2.jpg", 2),
        ("digit_4_with_a_open_top.jpg", 4),
        ("digit_7_with_a_crossbar.jpg", 7),
        ("digit_9.jpg", 9),
    ],
)
def test_existing_test_images_regression(filename: str, expected_digit: int) -> None:
    img_bytes = (PROJECT_ROOT / "test_images" / filename).read_bytes()
    with TestClient(app) as client:
        for mode in ("mnist", "baseline"):
            resp = client.post(
                "/api/predict",
                files={"file": (filename, img_bytes, "image/jpeg")},
                data={"preprocessing_mode": mode},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert_valid_predict_payload(body, mode)
            assert body["predicted_digit"] == expected_digit


def test_frontend_static_assets_served() -> None:
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        assert "MNIST Classifier" in index_resp.text
        assert "Softmax output (uncalibrated)" in index_resp.text
        assert "/static/app.js" in index_resp.text

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "/api/predict" in js_resp.text


def test_api_imports_do_not_load_research_packages() -> None:
    script = (
        "import sys; "
        "import app.main; "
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
