"use strict";

const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

const healthPill = document.getElementById("health-pill");
const healthText = document.getElementById("health-text");

const tabDraw = document.getElementById("tab-draw");
const tabUpload = document.getElementById("tab-upload");
const panelDraw = document.getElementById("panel-draw");
const panelUpload = document.getElementById("panel-upload");

const drawCanvas = document.getElementById("draw-canvas");
const ctx = drawCanvas.getContext("2d");
const clearCanvasBtn = document.getElementById("clear-canvas-btn");

const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const dropZoneEmpty = document.getElementById("drop-zone-empty");
const uploadPreviewWrap = document.getElementById("upload-preview-wrap");
const uploadPreview = document.getElementById("upload-preview");
const uploadFilename = document.getElementById("upload-filename");
const uploadFilesize = document.getElementById("upload-filesize");
const replaceFileBtn = document.getElementById("replace-file-btn");
const clearFileBtn = document.getElementById("clear-file-btn");

const errorBanner = document.getElementById("error-banner");
const predictBtn = document.getElementById("predict-btn");
const resetBtn = document.getElementById("reset-btn");

const resultsEmpty = document.getElementById("results-empty");
const resultsContent = document.getElementById("results-content");
const resultMetaBadge = document.getElementById("result-meta-badge");
const predictedDigitEl = document.getElementById("predicted-digit");
const resultModelEl = document.getElementById("result-model");
const resultModeEl = document.getElementById("result-mode");
const resultTopScoreEl = document.getElementById("result-top-score");
const preprocessedPreview = document.getElementById("preprocessed-preview");
const scoresChart = document.getElementById("scores-chart");

let activeTab = "draw";
let selectedFile = null;
let previewObjectUrl = null;
let isDrawing = false;
let isSubmitting = false;

function initCanvas() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  ctx.strokeStyle = "#000000";
  ctx.lineWidth = 18;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}

function getCanvasPoint(event) {
  const rect = drawCanvas.getBoundingClientRect();
  const scaleX = drawCanvas.width / rect.width;
  const scaleY = drawCanvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.hidden = true;
}

function clearResults() {
  resultsContent.hidden = true;
  resultsEmpty.hidden = false;
  resultMetaBadge.hidden = true;
  predictedDigitEl.textContent = "—";
  scoresChart.innerHTML = "";
  preprocessedPreview.removeAttribute("src");
}

function setActiveTab(tab) {
  activeTab = tab;
  const isDraw = tab === "draw";
  tabDraw.classList.toggle("active", isDraw);
  tabUpload.classList.toggle("active", !isDraw);
  tabDraw.setAttribute("aria-selected", String(isDraw));
  tabUpload.setAttribute("aria-selected", String(!isDraw));
  panelDraw.hidden = !isDraw;
  panelUpload.hidden = isDraw;
  clearError();
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function clearUploadedFile() {
  selectedFile = null;
  fileInput.value = "";
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }
  uploadPreview.removeAttribute("src");
  uploadPreviewWrap.hidden = true;
  dropZoneEmpty.hidden = false;
}

function handleSelectedFile(file) {
  clearError();
  if (!file) return;

  if (file.size === 0) {
    clearUploadedFile();
    showError("The selected file is empty (0 bytes). Please choose a valid image.");
    return;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    clearUploadedFile();
    showError("Image exceeds the 5 MB upload limit. Please select a smaller file.");
    return;
  }
  if (file.type && !ALLOWED_MIME_TYPES.has(file.type)) {
    clearUploadedFile();
    showError("Unsupported file format. Please upload a PNG, JPEG, or WebP image.");
    return;
  }

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  selectedFile = file;
  previewObjectUrl = URL.createObjectURL(file);
  uploadPreview.src = previewObjectUrl;
  uploadFilename.textContent = file.name;
  uploadFilesize.textContent = formatBytes(file.size);
  dropZoneEmpty.hidden = true;
  uploadPreviewWrap.hidden = false;
}

function getSelectedPreprocessingMode() {
  const checked = document.querySelector('input[name="preprocessing_mode"]:checked');
  return checked ? checked.value : "mnist";
}

function canvasToPngBlob() {
  return new Promise((resolve, reject) => {
    drawCanvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Could not export canvas image."));
      } else {
        resolve(blob);
      }
    }, "image/png");
  });
}

function renderResults(data) {
  resultsEmpty.hidden = true;
  resultsContent.hidden = false;
  resultMetaBadge.hidden = false;
  resultMetaBadge.textContent = `${data.preprocessing_mode} mode`;

  predictedDigitEl.textContent = String(data.predicted_digit);
  resultModelEl.textContent = data.model;
  resultModeEl.textContent = data.preprocessing_mode;

  const topEntry = data.scores.find((item) => item.digit === data.predicted_digit);
  resultTopScoreEl.textContent = topEntry ? `${(topEntry.score * 100).toFixed(2)}%` : "—";

  preprocessedPreview.src = `data:image/png;base64,${data.preprocessed_image}`;

  scoresChart.innerHTML = "";
  for (const item of data.scores) {
    const row = document.createElement("div");
    row.className = "score-row" + (item.digit === data.predicted_digit ? " is-top" : "");

    const digitEl = document.createElement("span");
    digitEl.className = "score-digit";
    digitEl.textContent = String(item.digit);

    const track = document.createElement("div");
    track.className = "score-track";
    const fill = document.createElement("div");
    fill.className = "score-fill";
    const pct = item.score * 100;
    fill.style.width = `${Math.max(pct, 0.5).toFixed(2)}%`;
    track.appendChild(fill);

    const valueEl = document.createElement("span");
    valueEl.className = "score-value";
    valueEl.textContent = `${pct.toFixed(2)}%`;

    row.appendChild(digitEl);
    row.appendChild(track);
    row.appendChild(valueEl);
    scoresChart.appendChild(row);
  }
}

function formatApiError(status, detail) {
  const msg = typeof detail === "string" && detail.trim() ? detail : "";
  if (status === 413) {
    return msg || "Upload exceeds the 5 MB size limit.";
  }
  if (status === 400) {
    return msg || "Invalid or unsupported image file. Supported formats: PNG, JPEG, WebP.";
  }
  if (status === 422) {
    return msg || "Image appears blank or invalid for prediction.";
  }
  if (status === 503) {
    return "Prediction service unavailable: CNN model is not loaded.";
  }
  return msg || "An unexpected server error occurred while running prediction.";
}

async function checkHealth() {
  healthPill.className = "health-pill health-checking";
  healthText.textContent = "Checking API…";
  try {
    const resp = await fetch("/api/health", { cache: "no-store" });
    const data = await resp.json();
    if (resp.ok && data.model_loaded) {
      healthPill.className = "health-pill health-ok";
      healthText.textContent = `API Online (${data.model} · ${data.device.toUpperCase()})`;
    } else {
      healthPill.className = "health-pill health-error";
      healthText.textContent = "API Unavailable (Model not loaded)";
    }
  } catch {
    healthPill.className = "health-pill health-error";
    healthText.textContent = "Backend Unreachable";
  }
}

async function submitPrediction() {
  if (isSubmitting) return;
  clearError();

  let imageFileOrBlob = null;
  let filename = "digit.png";

  if (activeTab === "upload") {
    if (!selectedFile) {
      showError("Please choose or drop a PNG, JPEG, or WebP image before predicting.");
      return;
    }
    imageFileOrBlob = selectedFile;
    filename = selectedFile.name;
  } else {
    try {
      imageFileOrBlob = await canvasToPngBlob();
    } catch {
      showError("Unable to read drawing canvas image.");
      return;
    }
  }

  const formData = new FormData();
  formData.append("file", imageFileOrBlob, filename);
  formData.append("preprocessing_mode", getSelectedPreprocessingMode());

  isSubmitting = true;
  predictBtn.disabled = true;
  predictBtn.textContent = "Predicting…";

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    let body = null;
    try {
      body = await resp.json();
    } catch {
      body = null;
    }

    if (!resp.ok) {
      showError(formatApiError(resp.status, body && body.detail));
      return;
    }
    renderResults(body);
  } catch {
    showError("Unable to reach the FastAPI backend. Ensure the server is running.");
  } finally {
    isSubmitting = false;
    predictBtn.disabled = false;
    predictBtn.textContent = "Predict Digit";
  }
}

// Drawing events (mouse + touch via PointerEvents)
drawCanvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  drawCanvas.setPointerCapture(event.pointerId);
  isDrawing = true;
  const pt = getCanvasPoint(event);
  ctx.beginPath();
  ctx.moveTo(pt.x, pt.y);
  ctx.lineTo(pt.x + 0.01, pt.y + 0.01);
  ctx.stroke();
});

drawCanvas.addEventListener("pointermove", (event) => {
  if (!isDrawing) return;
  const pt = getCanvasPoint(event);
  ctx.lineTo(pt.x, pt.y);
  ctx.stroke();
});

function stopDrawing(event) {
  if (!isDrawing) return;
  isDrawing = false;
  ctx.closePath();
  if (event && drawCanvas.hasPointerCapture(event.pointerId)) {
    drawCanvas.releasePointerCapture(event.pointerId);
  }
}

drawCanvas.addEventListener("pointerup", stopDrawing);
drawCanvas.addEventListener("pointercancel", stopDrawing);

clearCanvasBtn.addEventListener("click", () => {
  initCanvas();
  clearError();
});

tabDraw.addEventListener("click", () => setActiveTab("draw"));
tabUpload.addEventListener("click", () => setActiveTab("upload"));

dropZone.addEventListener("click", (event) => {
  if (event.target.closest("button")) return;
  fileInput.click();
});

dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

replaceFileBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  fileInput.click();
});

clearFileBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  clearUploadedFile();
  clearError();
});

fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files.length > 0) {
    handleSelectedFile(fileInput.files[0]);
  }
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag-over");
  if (event.dataTransfer && event.dataTransfer.files.length > 0) {
    handleSelectedFile(event.dataTransfer.files[0]);
  }
});

predictBtn.addEventListener("click", submitPrediction);
resetBtn.addEventListener("click", () => {
  clearResults();
  clearError();
});

initCanvas();
checkHealth();
