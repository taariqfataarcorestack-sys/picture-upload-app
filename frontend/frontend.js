import * as dom from "./js/dom.js";
import { createPngBlob, readServiceError } from "./js/export.js";
import { enhanceImageLocally } from "./js/localEngine.js";
import { apiUrl, hasBackendApi, isNativeApp } from "./js/runtime.js";
import {
  createRequestId, setProcessingStatus, resetProcessingSteps, renderProcessingProgress, monitorProgress, markRunningStepAsFailed } from "./js/progress.js";
import {
  getComparisonMode, setSplitPosition, cancelRevealSweep, playRevealSweep, setComparisonView, setLightboxVersion, openImageLightbox, clearEnhancedOutput } from "./js/viewer.js";

if (isNativeApp()) {
  document.querySelectorAll("[data-web-only]").forEach((el) => {
    el.hidden = true;
  });
}

let currentImageUrl = null;
let enhancedImageUrl = null;
let enhancedPngUrl = null;
let currentFile = null;
let selectionVersion = 0;
let isProcessing = false;

const getUrls = () => ({ currentImageUrl, enhancedImageUrl });
const openPicker = () => dom.input.click();

function revokeEnhancedUrls() {
  if (enhancedImageUrl) URL.revokeObjectURL(enhancedImageUrl);
  if (enhancedPngUrl) URL.revokeObjectURL(enhancedPngUrl);
  enhancedImageUrl = null;
  enhancedPngUrl = null;
  currentEnhancedJpegBlob = null;
  currentEnhancedPngBlob = null;
}

function showImage(file) {
  dom.errorMessage.textContent = "";
  if (!file) return;

  if (!dom.supportedTypes.has(file.type)) {
    dom.errorMessage.textContent = "Unsupported file type. Choose a JPG, PNG, GIF, or WebP image.";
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
    clearEnhancedOutput(revokeEnhancedUrls);
    dom.processingSteps.hidden = true;
    resetProcessingSteps();
    currentImageUrl = imageUrl;
    currentFile = file;
    dom.previewImage.src = imageUrl;
    dom.fileName.textContent = file.name;
    const kb = Math.max(1, Math.round(file.size / 1024));
    const sizeText = kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb} KB`;
    dom.fileSize.textContent = `${image.naturalWidth} × ${image.naturalHeight} px · ${sizeText}`;
    dom.heroSplit.hidden = true;
    dom.preview.hidden = false;
    window.scrollTo({ top: 0, behavior: dom.reducedMotion ? "auto" : "smooth" });
    // Automatically run the adaptive 6-stage computational pipeline (zero manual options)
    if (!isProcessing) {
      applyEnhancement({ scrollToResult: true });
    } else {
      setProcessingStatus("Finishing the previous photo first — drop again once complete.");
    }
  };
  image.onerror = () => {
    URL.revokeObjectURL(imageUrl);
    if (selectionToken === selectionVersion) {
      dom.errorMessage.textContent = "Couldn't read that image. Try choosing a different file.";
    }
  };
  image.src = imageUrl;
}

async function applyEnhancement({ scrollToResult = true } = {}) {
  if (!currentFile || isProcessing) return;
  const runVersion = selectionVersion;
  isProcessing = true;
  dom.stageFrame.classList.add("is-processing");
  dom.comparison.hidden = true;
  dom.processingSteps.hidden = false;
  resetProcessingSteps();
  setProcessingStatus("Diagnosing scene exposure, warmth & optical sharpness...", "indeterminate");

  const temporaryUrls = [];
  const useBackend = hasBackendApi();
  const requestId = createRequestId();
  let requestFinished = false;
  let progressTask = Promise.resolve();

  try {
    let jpegBlob;
    let width;
    let height;
    let origWidth;
    let origHeight;
    let outScale = "1x";
    let autoSummary;
    let meanChange = null;
    let changedPixels = null;

    if (useBackend) {
      progressTask = monitorProgress(requestId, () => requestFinished, (payload) => {
        if (runVersion === selectionVersion) renderProcessingProgress(payload);
      });

      const formData = new FormData();
      formData.append("file", currentFile, currentFile.name);

      let response = null;
      let networkFailed = false;
      try {
        response = await fetch(apiUrl("/api/enhance"), {
          method: "POST",
          headers: { "X-Request-ID": requestId },
          body: formData,
        });
      } catch {
        networkFailed = true;
      } finally {
        requestFinished = true;
      }

      await progressTask;

      if (networkFailed) {
        resetProcessingSteps();
        setProcessingStatus("Backend offline — running on-device darkroom pipeline...", "indeterminate");
        const local = await enhanceImageLocally(currentFile, (payload) => {
          if (runVersion === selectionVersion) renderProcessingProgress(payload);
        });
        jpegBlob = local.blob;
        width = String(local.width);
        height = String(local.height);
        origWidth = String(local.origWidth);
        origHeight = String(local.origHeight);
        outScale = local.outputScale;
        autoSummary = local.autoSummary;
        meanChange = local.meanAbsChange;
        changedPixels = local.changedPixelsPercent;
      } else {
        if (!response.ok) throw new Error(await readServiceError(response));
        if (!(response.headers.get("content-type") || "").startsWith("image/jpeg")) {
          throw new Error("The service returned an unexpected image format.");
        }

        width = response.headers.get("X-Image-Width");
        height = response.headers.get("X-Image-Height");
        origWidth = response.headers.get("X-Original-Width");
        origHeight = response.headers.get("X-Original-Height");
        outScale = response.headers.get("X-Output-Scale") || "1x";
        autoSummary = response.headers.get("X-Auto-Summary");
        meanChange = response.headers.get("X-Mean-Absolute-Pixel-Change");
        changedPixels = response.headers.get("X-Changed-Pixels-Percent");
        jpegBlob = await response.blob();
      }
    } else {
      requestFinished = true;
      const local = await enhanceImageLocally(currentFile, (payload) => {
        if (runVersion === selectionVersion) renderProcessingProgress(payload);
      });
      jpegBlob = local.blob;
      width = String(local.width);
      height = String(local.height);
      origWidth = String(local.origWidth);
      origHeight = String(local.origHeight);
      outScale = local.outputScale;
      autoSummary = local.autoSummary;
      meanChange = local.meanAbsChange;
      changedPixels = local.changedPixelsPercent;
    }

    if (runVersion !== selectionVersion) return;

    const jpegUrl = URL.createObjectURL(jpegBlob);
    temporaryUrls.push(jpegUrl);
    setProcessingStatus("Preparing downloads...", "indeterminate");
    const pngBlob = await createPngBlob(jpegBlob);
    const pngUrl = URL.createObjectURL(pngBlob);
    temporaryUrls.push(pngUrl);
    if (runVersion !== selectionVersion) return;

    clearEnhancedOutput(revokeEnhancedUrls);
    enhancedImageUrl = jpegUrl;
    enhancedPngUrl = pngUrl;
    currentEnhancedJpegBlob = jpegBlob;
    currentEnhancedPngBlob = pngBlob;
    temporaryUrls.length = 0;

    const baseName = currentFile.name.replace(/\.[^.]+$/, "") || "picture";
    dom.beforeImage.src = currentImageUrl;
    dom.afterImage.src = enhancedImageUrl;
    dom.splitBeforeImage.src = currentImageUrl;
    dom.splitAfterImage.src = enhancedImageUrl;
    dom.finalEnhancedImage.src = enhancedImageUrl;

    setComparisonView("split");
    dom.downloadPngLink.href = enhancedPngUrl;
    dom.downloadPngLink.download = `${baseName}-enhanced.png`;
    dom.downloadJpegLink.href = enhancedImageUrl;
    dom.downloadJpegLink.download = `${baseName}-enhanced.jpg`;

    const parts = [];
    if (autoSummary) parts.push(autoSummary);
    if (width && height) {
      if (outScale !== "1x" && origWidth && origHeight && (origWidth !== width || origHeight !== height)) {
        parts.push(`${origWidth}×${origHeight} → ${width}×${height} px`);
      } else {
        parts.push(`${width} × ${height} px`);
      }
    }
    if (meanChange !== null) parts.push(`Avg tone shift ${meanChange}/255`);
    if (changedPixels !== null) parts.push(`${changedPixels}% pixels refined`);
    dom.resultMetrics.textContent = parts.join(" · ");

    dom.comparison.hidden = false;
    setProcessingStatus("Enhancement complete.", 100);

    requestAnimationFrame(() => {
      if (scrollToResult) {
        dom.comparison.scrollIntoView({ behavior: dom.reducedMotion ? "auto" : "smooth", block: "start" });
      }
      if (getComparisonMode() === "split") {
        setTimeout(playRevealSweep, dom.reducedMotion ? 0 : 260);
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
    dom.stageFrame.classList.remove("is-processing");
    isProcessing = false;
  }
}

let currentEnhancedJpegBlob = null;
let currentEnhancedPngBlob = null;

async function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read image data."));
    reader.readAsDataURL(blob);
  });
}

async function handleNativeDownload(event, blob, fallbackName, mimeType) {
  const bridge = window.PictureStudioBridge;
  if (!bridge || typeof bridge.saveImage !== "function" || !blob) return;
  event.preventDefault();
  try {
    const dataUrl = await blobToDataUrl(blob);
    const saved = bridge.saveImage(dataUrl, fallbackName, mimeType);
    setProcessingStatus(
      saved ? `Saved ${fallbackName} to Pictures/Picture Studio.` : "Couldn't save photo to Gallery.",
      saved ? 100 : null,
      !saved,
    );
  } catch {
    setProcessingStatus("Couldn't save photo to Gallery.", null, true);
  }
}

async function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read image data."));
    reader.readAsDataURL(blob);
  });
}

async function handleNativeDownload(event, blob, fallbackName, mimeType) {
  const bridge = window.PictureStudioBridge;
  if (!bridge || typeof bridge.saveImage !== "function" || !blob) return;
  event.preventDefault();
  try {
    const dataUrl = await blobToDataUrl(blob);
    const saved = bridge.saveImage(dataUrl, fallbackName, mimeType);
    setProcessingStatus(
      saved ? `Saved ${fallbackName} to Pictures/Picture Studio.` : "Couldn't save photo to Gallery.",
      saved ? 100 : null,
      !saved,
    );
  } catch {
    setProcessingStatus("Couldn't save photo to Gallery.", null, true);
  }
}

dom.headerUploadBtn.addEventListener("click", openPicker);
dom.chooseButton.addEventListener("click", openPicker);
dom.changeButton.addEventListener("click", openPicker);
dom.enhanceAnotherBtn.addEventListener("click", openPicker);

dom.downloadJpegLink.addEventListener("click", (event) => {
  handleNativeDownload(event, currentEnhancedJpegBlob, dom.downloadJpegLink.download || "picture-enhanced.jpg", "image/jpeg");
});
dom.downloadPngLink.addEventListener("click", (event) => {
  handleNativeDownload(event, currentEnhancedPngBlob, dom.downloadPngLink.download || "picture-enhanced.png", "image/png");
});

dom.downloadJpegLink.addEventListener("click", (event) => {
  handleNativeDownload(event, currentEnhancedJpegBlob, dom.downloadJpegLink.download || "picture-enhanced.jpg", "image/jpeg");
});
dom.downloadPngLink.addEventListener("click", (event) => {
  handleNativeDownload(event, currentEnhancedPngBlob, dom.downloadPngLink.download || "picture-enhanced.png", "image/png");
});

dom.splitRange.addEventListener("input", () => {
  cancelRevealSweep();
  setSplitPosition(dom.splitRange.value);
});

dom.viewSplitBtn.addEventListener("click", () => setComparisonView("split"));
dom.viewSideBtn.addEventListener("click", () => setComparisonView("side"));
dom.inspectFullBtn.addEventListener("click", () => openImageLightbox("enhanced", getUrls()));

document.querySelectorAll("[data-lightbox-target]").forEach((trigger) => {
  trigger.addEventListener("click", () => openImageLightbox(trigger.dataset.lightboxTarget, getUrls()));
});

dom.lightboxOrigBtn.addEventListener("click", () => setLightboxVersion("original", getUrls()));
dom.lightboxEnhBtn.addEventListener("click", () => setLightboxVersion("enhanced", getUrls()));
dom.lightboxCloseButton.addEventListener("click", () => dom.imageLightbox.close());

dom.imageLightbox.addEventListener("click", (event) => {
  if (event.target === dom.imageLightbox) dom.imageLightbox.close();
});

dom.imageLightbox.addEventListener("close", () => {
  dom.lightboxImage.removeAttribute("src");
  dom.lightboxImage.alt = "";
});

dom.dropZone.addEventListener("click", openPicker);
dom.dropZone.addEventListener("keydown", (event) => {
  if (event.target === dom.dropZone && (event.key === "Enter" || event.key === " ")) {
    event.preventDefault();
    openPicker();
  }
});

dom.input.addEventListener("change", () => {
  showImage(dom.input.files[0]);
  dom.input.value = "";
});

dom.dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dom.dropZone.classList.add("is-dragging");
});
dom.dropZone.addEventListener("dragleave", (event) => {
  if (!dom.dropZone.contains(event.relatedTarget)) dom.dropZone.classList.remove("is-dragging");
});
dom.dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dom.dropZone.classList.remove("is-dragging");
  showImage(event.dataTransfer.files[0]);
});

// Allow dropping a new photo anywhere over the dom.preview stage too
dom.stageFrame.addEventListener("dragover", (event) => event.preventDefault());
dom.stageFrame.addEventListener("drop", (event) => {
  event.preventDefault();
  showImage(event.dataTransfer.files[0]);
});

window.addEventListener("beforeunload", () => {
  cancelRevealSweep();
  if (currentImageUrl) URL.revokeObjectURL(currentImageUrl);
  revokeEnhancedUrls();
});
