const input = document.querySelector("#image-input");
const headerUploadBtn = document.querySelector("#header-upload-btn");
const chooseButton = document.querySelector("#choose-button");
const changeButton = document.querySelector("#change-button");
const enhanceAnotherBtn = document.querySelector("#enhance-another-btn");
const heroSplit = document.querySelector("#hero-split");
const dropZone = document.querySelector("#drop-zone");
const preview = document.querySelector("#preview");
const stageFrame = document.querySelector("#stage-frame");
const previewImage = document.querySelector("#preview-image");
const fileName = document.querySelector("#file-name");
const fileSize = document.querySelector("#file-size");
const errorMessage = document.querySelector("#error-message");
const enhanceButton = document.querySelector("#enhance-button");
const reEnhanceBtn = document.querySelector("#re-enhance-btn");
const processingStatus = document.querySelector("#processing-status");
const processingProgress = document.querySelector("#processing-progress");
const processingSteps = document.querySelector("#processing-steps");
const processingStepElements = new Map(
  [...document.querySelectorAll(".processing-step")].map((el) => [el.dataset.step, el]),
);
const comparison = document.querySelector("#comparison");
const resultMetrics = document.querySelector("#result-metrics");
const comparisonGrid = document.querySelector("#comparison-grid");
const splitViewer = document.querySelector("#split-viewer");
const splitBeforeImage = document.querySelector("#split-before-image");
const splitAfterImage = document.querySelector("#split-after-image");
const splitAfterWrap = document.querySelector("#split-after-wrap");
const splitDivider = document.querySelector("#split-divider");
const splitHandle = document.querySelector("#split-handle");
const splitRange = document.querySelector("#split-range");
const viewSplitBtn = document.querySelector("#view-split-btn");
const viewSideBtn = document.querySelector("#view-side-btn");
const strengthButtons = [...document.querySelectorAll("[data-strength]")];
const outputScaleButtons = [...document.querySelectorAll("[data-output-scale]")];
const beforeImage = document.querySelector("#before-image");
const afterImage = document.querySelector("#after-image");
const finalEnhancedImage = document.querySelector("#final-enhanced-image");
const inspectFullBtn = document.querySelector("#inspect-full-btn");
const downloadJpegLink = document.querySelector("#download-jpeg");
const downloadPngLink = document.querySelector("#download-png");
const imageLightbox = document.querySelector("#image-lightbox");
const lightboxImage = document.querySelector("#lightbox-image");
const lightboxCaption = document.querySelector("#lightbox-caption");
const lightboxToggle = document.querySelector("#lightbox-toggle");
const lightboxOrigBtn = document.querySelector("#lightbox-orig-btn");
const lightboxEnhBtn = document.querySelector("#lightbox-enh-btn");
const lightboxCloseButton = document.querySelector("#lightbox-close");

const supportedTypes = new Set(["image/jpeg", "image/png", "image/gif", "image/webp"]);
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let currentImageUrl = null;
let enhancedImageUrl = null;
let enhancedPngUrl = null;
let currentFile = null;
let selectionVersion = 0;
let isProcessing = false;
let selectedStrength = "1.0";
let selectedOutputScale = "1x";
let comparisonMode = "split";
let revealRafId = null;

function openPicker() {
  input.click();
}

function setSplitPosition(percent) {
  const value = Math.max(0, Math.min(100, Number(percent) || 0));
  splitAfterWrap.style.clipPath = `inset(0 0 0 ${value}%)`;
  splitDivider.style.left = `${value}%`;
  splitHandle.style.left = `${value}%`;
  splitRange.value = String(value);
}

function cancelRevealSweep() {
  if (revealRafId !== null) {
    cancelAnimationFrame(revealRafId);
    revealRafId = null;
  }
}

function playRevealSweep() {
  cancelRevealSweep();
  if (reducedMotion) {
    setSplitPosition(50);
    return;
  }
  const start = performance.now();
  const duration = 950;
  const from = 8;
  const to = 50;
  setSplitPosition(from);
  const tick = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    setSplitPosition(from + (to - from) * eased);
    if (t < 1) {
      revealRafId = requestAnimationFrame(tick);
    } else {
      revealRafId = null;
    }
  };
  revealRafId = requestAnimationFrame(tick);
}

function setComparisonView(mode) {
  comparisonMode = mode === "side" ? "side" : "split";
  const showSplit = comparisonMode === "split";
  splitViewer.hidden = !showSplit;
  comparisonGrid.hidden = showSplit;
  viewSplitBtn.setAttribute("aria-pressed", showSplit ? "true" : "false");
  viewSideBtn.setAttribute("aria-pressed", showSplit ? "false" : "true");
}

function revokeEnhancedUrls() {
  if (enhancedImageUrl) URL.revokeObjectURL(enhancedImageUrl);
  if (enhancedPngUrl) URL.revokeObjectURL(enhancedPngUrl);
  enhancedImageUrl = null;
  enhancedPngUrl = null;
}

function setActionButtonsBusy(busy) {
  enhanceButton.disabled = busy || !currentFile;
  enhanceButton.textContent = busy ? "Enhancing..." : "Enhance photo";
  reEnhanceBtn.disabled = busy || !currentFile;
  reEnhanceBtn.textContent = busy ? "Enhancing..." : "Re-enhance";
}

function setLightboxVersion(version) {
  const showEnhanced = version === "enhanced" && Boolean(enhancedImageUrl);
  if (showEnhanced) {
    lightboxImage.src = enhancedImageUrl;
    lightboxImage.alt = "Enhanced photo";
    lightboxCaption.textContent = "Enhanced";
  } else if (currentImageUrl) {
    lightboxImage.src = currentImageUrl;
    lightboxImage.alt = "Original photo";
    lightboxCaption.textContent = "Original";
  }
  lightboxOrigBtn.setAttribute("aria-pressed", showEnhanced ? "false" : "true");
  lightboxEnhBtn.setAttribute("aria-pressed", showEnhanced ? "true" : "false");
}

function openImageLightbox(targetVersion = "enhanced") {
  if (!currentImageUrl && !enhancedImageUrl) return;
  const initial = targetVersion === "enhanced" && enhancedImageUrl ? "enhanced" : "original";
  lightboxToggle.hidden = !enhancedImageUrl;
  setLightboxVersion(initial);
  if (!imageLightbox.open) imageLightbox.showModal();
}

function clearEnhancedOutput() {
  cancelRevealSweep();
  revokeEnhancedUrls();
  afterImage.removeAttribute("src");
  beforeImage.removeAttribute("src");
  splitAfterImage.removeAttribute("src");
  splitBeforeImage.removeAttribute("src");
  finalEnhancedImage.removeAttribute("src");
  downloadPngLink.removeAttribute("href");
  downloadPngLink.removeAttribute("download");
  downloadJpegLink.removeAttribute("href");
  downloadJpegLink.removeAttribute("download");
  resultMetrics.textContent = "";
  comparison.hidden = true;
}

function setProcessingStatus(message, progress = null, isError = false) {
  processingStatus.textContent = message;
  processingStatus.dataset.error = isError ? "true" : "false";
  if (progress === "indeterminate") {
    processingProgress.hidden = false;
    processingProgress.removeAttribute("value");
  } else if (typeof progress === "number") {
    processingProgress.hidden = false;
    processingProgress.value = progress;
  } else {
    processingProgress.hidden = true;
    processingProgress.value = 0;
  }
}

function resetProcessingSteps() {
  processingStepElements.forEach((element) => {
    element.dataset.status = "pending";
    element.querySelector(".step-status").textContent = "Waiting";
    element.querySelector(".step-progress").textContent = "";
  });
}

function renderProcessingProgress(payload) {
  let completed = 0;
  let activeProgress = 0;
  let activeLabel = "";

  payload.steps.forEach((step) => {
    const element = processingStepElements.get(step.id);
    if (!element) return;
    element.dataset.status = step.status;
    if (step.status === "done") {
      completed += 1;
      element.querySelector(".step-status").textContent = "Done";
      element.querySelector(".step-progress").textContent = "";
    } else if (step.status === "running") {
      activeProgress = step.progress || 0;
      activeLabel = step.label;
      element.querySelector(".step-status").textContent = "Running";
      element.querySelector(".step-progress").textContent = activeProgress > 0
        ? `${Math.round(activeProgress)}%`
        : "";
    } else if (step.status === "error") {
      element.querySelector(".step-status").textContent = "Error";
    } else {
      element.querySelector(".step-status").textContent = "Waiting";
      element.querySelector(".step-progress").textContent = "";
    }
  });

  if (payload.state === "queued") {
    setProcessingStatus("Preparing processing slot...", "indeterminate");
  } else if (payload.state === "processing" && activeLabel) {
    const pct = ((completed + activeProgress / 100) / payload.steps.length) * 100;
    const detail = activeProgress > 0 ? ` (${Math.round(activeProgress)}%)` : "";
    setProcessingStatus(`${activeLabel}${detail}`, pct);
  } else if (payload.state === "completed") {
    setProcessingStatus("All six stages complete.", 100);
  } else if (payload.state === "failed") {
    setProcessingStatus("Processing stopped before completion.", null, true);
  }
}

async function monitorProgress(requestId, isFinished, onProgress) {
  const update = async () => {
    const response = await fetch(`/api/progress/${requestId}`, { cache: "no-store" });
    if (response.status === 404) return;
    if (!response.ok) throw new Error(`Progress endpoint returned HTTP ${response.status}.`);
    onProgress(await response.json());
  };

  while (!isFinished()) {
    try {
      await update();
    } catch {
      // transient poll failure ignored while request is active
    }
    await new Promise((resolve) => setTimeout(resolve, 260));
  }

  try {
    await update();
  } catch {
    // final poll best-effort
  }
}

function createRequestId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) =>
    byte.toString(16).padStart(2, "0"),
  ).join("");
}

function markRunningStepAsFailed() {
  processingStepElements.forEach((element) => {
    if (element.dataset.status === "running") {
      element.dataset.status = "error";
      element.querySelector(".step-status").textContent = "Error";
      element.querySelector(".step-progress").textContent = "";
    }
  });
}

function showImage(file) {
  errorMessage.textContent = "";
  if (!file) return;

  if (!supportedTypes.has(file.type)) {
    errorMessage.textContent = "Unsupported file type. Choose a JPG, PNG, GIF, or WebP image.";
    return;
  }

  const selectionToken = ++selectionVersion;
  const imageUrl = URL.createObjectURL(file);
  const image = new Image();
  image.onload = () => {
    if (selectionToken !== selectionVersion) {
      URL.revokeObjectURL(imageUrl);
      return;
    }
    if (currentImageUrl) URL.revokeObjectURL(currentImageUrl);
    clearEnhancedOutput();
    processingSteps.hidden = true;
    resetProcessingSteps();
    currentImageUrl = imageUrl;
    currentFile = file;
    previewImage.src = imageUrl;
    fileName.textContent = file.name;
    const kb = Math.max(1, Math.round(file.size / 1024));
    const sizeText = kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb} KB`;
    fileSize.textContent = `${image.naturalWidth} × ${image.naturalHeight} px · ${sizeText}`;
    heroSplit.hidden = true;
    preview.hidden = false;
    setProcessingStatus(isProcessing ? "Finishing the previous photo first." : "");
    window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
  };
  image.onerror = () => {
    URL.revokeObjectURL(imageUrl);
    if (selectionToken === selectionVersion) {
      errorMessage.textContent = "Couldn't read that image. Try choosing a different file.";
    }
  };
  image.src = imageUrl;
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error(`Could not create ${type} export.`));
    }, type, quality);
  });
}

async function createPngBlob(jpegBlob) {
  const bitmap = await createImageBitmap(jpegBlob);
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  try {
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not prepare PNG export.");
    context.drawImage(bitmap, 0, 0);
    return await canvasToBlob(canvas, "image/png");
  } finally {
    bitmap.close();
    canvas.width = 1;
    canvas.height = 1;
  }
}

async function readServiceError(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const payload = await response.json();
    if (typeof payload.detail === "string") return payload.detail;
  }
  return `Service returned HTTP ${response.status}.`;
}

function strengthLabel(val) {
  if (val === "0.65") return "Subtle";
  if (val === "1.4") return "Vivid";
  return "Balanced";
}

function syncStrengthButtons(strengthValue) {
  selectedStrength = String(strengthValue);
  strengthButtons.forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.strength === selectedStrength ? "true" : "false");
  });
}

function syncOutputScaleButtons(scaleValue) {
  selectedOutputScale = scaleValue === "4k" || scaleValue === "2x" ? scaleValue : "1x";
  outputScaleButtons.forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.outputScale === selectedOutputScale ? "true" : "false");
  });
}

async function applyEnhancement({ scrollToResult = true } = {}) {
  if (!currentFile || isProcessing) return;
  const runVersion = selectionVersion;
  const usedStrength = selectedStrength;
  const usedScale = selectedOutputScale;
  const isRefresh = !comparison.hidden && Boolean(enhancedImageUrl);
  isProcessing = true;
  setActionButtonsBusy(true);
  stageFrame.classList.add("is-processing");
  if (isRefresh) {
    comparison.classList.add("is-refreshing");
  } else {
    comparison.hidden = true;
  }
  processingSteps.hidden = false;
  resetProcessingSteps();
  setProcessingStatus(`Running ${strengthLabel(usedStrength)} preset...`, "indeterminate");

  const temporaryUrls = [];
  const requestId = createRequestId();
  let requestFinished = false;
  const progressTask = monitorProgress(requestId, () => requestFinished, (payload) => {
    if (runVersion === selectionVersion) renderProcessingProgress(payload);
  });

  try {
    const formData = new FormData();
    formData.append("file", currentFile, currentFile.name);
    formData.append("strength", usedStrength);
    formData.append("outputScale", usedScale);

    let response;
    try {
      response = await fetch("/api/enhance", {
        method: "POST",
        headers: { "X-Request-ID": requestId },
        body: formData,
      });
    } catch {
      throw new Error("Could not reach the enhancement service. Please refresh and try again.");
    } finally {
      requestFinished = true;
    }

    await progressTask;
    if (!response.ok) throw new Error(await readServiceError(response));
    if (!(response.headers.get("content-type") || "").startsWith("image/jpeg")) {
      throw new Error("The service returned an unexpected image format.");
    }

    const width = response.headers.get("X-Image-Width");
    const height = response.headers.get("X-Image-Height");
    const origWidth = response.headers.get("X-Original-Width");
    const origHeight = response.headers.get("X-Original-Height");
    const outScale = response.headers.get("X-Output-Scale") || "1x";
    const meanChange = response.headers.get("X-Mean-Absolute-Pixel-Change");
    const changedPixels = response.headers.get("X-Changed-Pixels-Percent");

    const jpegBlob = await response.blob();
    if (runVersion !== selectionVersion) return;

    const jpegUrl = URL.createObjectURL(jpegBlob);
    temporaryUrls.push(jpegUrl);
    setProcessingStatus("Preparing downloads...", "indeterminate");
    const pngBlob = await createPngBlob(jpegBlob);
    const pngUrl = URL.createObjectURL(pngBlob);
    temporaryUrls.push(pngUrl);
    if (runVersion !== selectionVersion) return;

    const previousMode = comparisonMode;
    clearEnhancedOutput();
    enhancedImageUrl = jpegUrl;
    enhancedPngUrl = pngUrl;
    temporaryUrls.length = 0;

    const baseName = currentFile.name.replace(/\.[^.]+$/, "") || "picture";
    beforeImage.src = currentImageUrl;
    afterImage.src = enhancedImageUrl;
    splitBeforeImage.src = currentImageUrl;
    splitAfterImage.src = enhancedImageUrl;
    finalEnhancedImage.src = enhancedImageUrl;

    setComparisonView(isRefresh ? previousMode : "split");
    downloadPngLink.href = enhancedPngUrl;
    downloadPngLink.download = `${baseName}-enhanced.png`;
    downloadJpegLink.href = enhancedImageUrl;
    downloadJpegLink.download = `${baseName}-enhanced.jpg`;

    const parts = [];
    if (width && height) {
      if (outScale !== "1x" && origWidth && origHeight && (origWidth !== width || origHeight !== height)) {
        parts.push(`${origWidth}×${origHeight} → ${width}×${height} px (${outScale.toUpperCase()})`);
      } else {
        parts.push(`${width} × ${height} px`);
      }
    }
    parts.push(`${strengthLabel(usedStrength)} preset`);
    if (meanChange !== null) parts.push(`Avg tone shift ${meanChange}/255`);
    if (changedPixels !== null) parts.push(`${changedPixels}% pixels refined`);
    resultMetrics.textContent = parts.join(" · ");

    comparison.hidden = false;
    setProcessingStatus("Enhancement complete.", 100);

    // Smoothly scroll on first run and replay reveal wipe
    requestAnimationFrame(() => {
      if (scrollToResult && !isRefresh) {
        comparison.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
      }
      if (comparisonMode === "split") {
        setTimeout(playRevealSweep, reducedMotion ? 0 : (isRefresh ? 80 : 260));
      }
    });
  } catch (error) {
    if (runVersion === selectionVersion) {
      markRunningStepAsFailed();
      setProcessingStatus(`Couldn't enhance this photo: ${error.message}`, null, true);
    }
  } finally {
    requestFinished = true;
    await progressTask;
    for (const url of temporaryUrls) URL.revokeObjectURL(url);
    stageFrame.classList.remove("is-processing");
    comparison.classList.remove("is-refreshing");
    isProcessing = false;
    setActionButtonsBusy(false);
  }
}

headerUploadBtn.addEventListener("click", openPicker);
chooseButton.addEventListener("click", openPicker);
changeButton.addEventListener("click", openPicker);
enhanceAnotherBtn.addEventListener("click", openPicker);
enhanceButton.addEventListener("click", () => applyEnhancement({ scrollToResult: true }));
reEnhanceBtn.addEventListener("click", () => applyEnhancement({ scrollToResult: false }));

strengthButtons.forEach((button) => {
  button.addEventListener("click", () => {
    syncStrengthButtons(button.dataset.strength);
    if (currentFile && !comparison.hidden && !isProcessing) {
      applyEnhancement({ scrollToResult: false });
    }
  });
});

outputScaleButtons.forEach((button) => {
  button.addEventListener("click", () => {
    syncOutputScaleButtons(button.dataset.outputScale);
    if (currentFile && !comparison.hidden && !isProcessing) {
      applyEnhancement({ scrollToResult: false });
    }
  });
});

splitRange.addEventListener("input", () => {
  cancelRevealSweep();
  setSplitPosition(splitRange.value);
});

viewSplitBtn.addEventListener("click", () => setComparisonView("split"));
viewSideBtn.addEventListener("click", () => setComparisonView("side"));
inspectFullBtn.addEventListener("click", () => openImageLightbox("enhanced"));

document.querySelectorAll("[data-lightbox-target]").forEach((trigger) => {
  trigger.addEventListener("click", () => openImageLightbox(trigger.dataset.lightboxTarget));
});

lightboxOrigBtn.addEventListener("click", () => setLightboxVersion("original"));
lightboxEnhBtn.addEventListener("click", () => setLightboxVersion("enhanced"));
lightboxCloseButton.addEventListener("click", () => imageLightbox.close());

imageLightbox.addEventListener("click", (event) => {
  if (event.target === imageLightbox) imageLightbox.close();
});

imageLightbox.addEventListener("close", () => {
  lightboxImage.removeAttribute("src");
  lightboxImage.alt = "";
});

dropZone.addEventListener("click", openPicker);
dropZone.addEventListener("keydown", (event) => {
  if (event.target === dropZone && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    openPicker();
  }
});

input.addEventListener("change", () => {
  showImage(input.files[0]);
  input.value = "";
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("is-dragging");
});
dropZone.addEventListener("dragleave", (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("is-dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("is-dragging");
  showImage(event.dataTransfer.files[0]);
});

// Allow dropping a new photo anywhere over the preview stage too
stageFrame.addEventListener("dragover", (event) => event.preventDefault());
stageFrame.addEventListener("drop", (event) => {
  event.preventDefault();
  showImage(event.dataTransfer.files[0]);
});

window.addEventListener("beforeunload", () => {
  cancelRevealSweep();
  if (currentImageUrl) URL.revokeObjectURL(currentImageUrl);
  revokeEnhancedUrls();
});
