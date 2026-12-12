from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
from pathlib import Path
import sys
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.predict_image import (
    DEFAULT_CHECKPOINT_PATH,
    load_model,
    predict_pil_image,
)
from inference.preprocessing import EmptyImageError, ImageValidationError

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096
MAX_IMAGE_PIXELS = MAX_IMAGE_DIMENSION * MAX_IMAGE_DIMENSION
UPLOAD_CHUNK_SIZE = 64 * 1024

ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP"})
ALLOWED_PREPROCESSING_MODES: tuple[str, ...] = ("mnist", "baseline")
MODEL_NAME = "MNIST_CNN"
DEVICE = "cpu"
STATIC_DIR = PROJECT_ROOT / "static"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model: str
    device: str
    preprocessing_modes: list[str]


class ClassScore(BaseModel):
    digit: int = Field(..., ge=0, le=9)
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Uncalibrated softmax score (not a calibrated probability of correctness).",
    )


class PredictResponse(BaseModel):
    predicted_digit: int = Field(..., ge=0, le=9)
    scores: list[ClassScore] = Field(
        ...,
        min_length=10,
        max_length=10,
        description=(
            "All ten uncalibrated CNN softmax scores for digits 0-9. "
            "These are raw softmax outputs, not calibrated correctness probabilities."
        ),
    )
    preprocessing_mode: Literal["mnist", "baseline"]
    preprocessed_image: str = Field(
        ...,
        description="Base64-encoded PNG of the exact 28x28 grayscale input supplied to the CNN.",
    )
    model: str


@asynccontextmanager
async def lifespan(application: FastAPI):
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        model = load_model(DEFAULT_CHECKPOINT_PATH, device=DEVICE)
        application.state.model = model
        application.state.model_loaded = True
    except Exception:
        application.state.model = None
        application.state.model_loaded = False

    try:
        yield
    finally:
        application.state.model = None
        application.state.model_loaded = False


app = FastAPI(
    title="MNIST Classifier API",
    description=(
        "CPU-only FastAPI backend serving the trained MNIST_CNN model with "
        "validated e_row_p15 ('mnist') and 'baseline' preprocessing modes. "
        "Note: Returned softmax scores are uncalibrated model scores, not calibrated probabilities."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


async def read_upload_with_limit(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read uploaded file in chunks and abort immediately if it exceeds max_bytes."""
    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds the maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)

    if total_read == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")

    return b"".join(chunks)


def decode_and_validate_image(raw_bytes: bytes) -> Image.Image:
    """Validate actual decoded image format, dimensions, and pixel integrity."""
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported image format: {img.format or 'unknown'}. "
                        "Allowed formats: PNG, JPEG, WebP."
                    ),
                )

            width, height = img.size
            if width <= 0 or height <= 0:
                raise HTTPException(status_code=400, detail="Invalid image dimensions.")
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION or (width * height) > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Image dimensions {width}x{height} exceed the maximum allowed "
                        f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} ({MAX_IMAGE_PIXELS:,} pixels)."
                    ),
                )

            img.load()
            return img.copy()
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=400,
            detail="Image rejected by decompression-bomb protection.",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file.",
        ) from exc


def encode_png_base64(image: Image.Image) -> str:
    """Encode a 28x28 PIL image as a base64 PNG string."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/api/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse | JSONResponse:
    model_loaded = bool(getattr(request.app.state, "model_loaded", False)) and (
        getattr(request.app.state, "model", None) is not None
    )
    payload = HealthResponse(
        status="ok" if model_loaded else "unavailable",
        model_loaded=model_loaded,
        model=MODEL_NAME,
        device=DEVICE,
        preprocessing_modes=list(ALLOWED_PREPROCESSING_MODES),
    )
    if not model_loaded:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


@app.post("/api/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Digit image file (PNG, JPEG, or WebP, max 5 MB)."),
    preprocessing_mode: str = Form(
        "mnist",
        description="Preprocessing mode: 'mnist' (default, e_row_p15) or 'baseline'.",
    ),
) -> PredictResponse:
    model = getattr(request.app.state, "model", None)
    model_loaded = bool(getattr(request.app.state, "model_loaded", False))
    if not model_loaded or model is None:
        raise HTTPException(status_code=503, detail="CNN model is currently unavailable.")

    if preprocessing_mode not in ALLOWED_PREPROCESSING_MODES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Invalid preprocessing_mode '{preprocessing_mode}'. "
                f"Allowed modes: {', '.join(ALLOWED_PREPROCESSING_MODES)}."
            ),
        )

    raw_bytes = await read_upload_with_limit(file, MAX_UPLOAD_BYTES)
    pil_image = decode_and_validate_image(raw_bytes)

    try:
        result = predict_pil_image(
            pil_image,
            model=model,
            method=preprocessing_mode,
            device=DEVICE,
        )
    except EmptyImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    scores = [
        ClassScore(digit=digit, score=score)
        for digit, score in enumerate(result["probabilities"])
    ]
    preview_b64 = encode_png_base64(result["preprocessed_image"])

    return PredictResponse(
        predicted_digit=result["predicted_digit"],
        scores=scores,
        preprocessing_mode=preprocessing_mode,  # type: ignore[arg-type]
        preprocessed_image=preview_b64,
        model=MODEL_NAME,
    )
