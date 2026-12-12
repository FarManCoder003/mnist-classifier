FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.0.0,<3.0.0" \
    && pip install --no-cache-dir -r requirements-web.txt

RUN useradd --create-home --shell /bin/bash appuser

COPY models ./models
COPY inference/preprocessing.py ./inference/preprocessing.py
COPY inference/predict_image.py ./inference/predict_image.py
COPY app ./app
COPY static ./static
COPY checkpoints/mnist_cnn.pth ./checkpoints/mnist_cnn.pth

RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
