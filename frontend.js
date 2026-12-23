const input = document.querySelector("#image-input");
const chooseButton = document.querySelector("#choose-button");
const changeButton = document.querySelector("#change-button");
const dropZone = document.querySelector("#drop-zone");
const preview = document.querySelector("#preview");
const previewImage = document.querySelector("#preview-image");
const fileName = document.querySelector("#file-name");
const fileSize = document.querySelector("#file-size span");
const errorMessage = document.querySelector("#error-message");
const enhancementPanel = document.querySelector("#enhancement-panel");
const enhanceButton = document.querySelector("#enhance-button");
const processingStatus = document.querySelector("#processing-status");
const processingProgress = document.querySelector("#processing-progress");
const processingSteps = document.querySelector("#processing-steps");
const processingStepElements = new Map(
  [...document.querySelectorAll(".processing-step")].map((element) => [element.dataset.step, element]),
);
const comparison = document.querySelector("#comparison");
const beforeImage = document.querySelector("#before-image");
const afterImage = document.querySelector("#after-image");
const downloadJpegLink = document.querySelector("#download-jpeg");
const downloadPngLink = document.querySelector("#download-png");
const imageLightbox = document.querySelector("#image-lightbox");
const lightboxImage = document.querySelector("#lightbox-image");
const lightboxCaption = document.querySelector("#lightbox-caption");
const lightboxCloseButton = document.querySelector("#lightbox-close");
const supportedTypes = new Set(["image/jpeg", "image/png", "image/gif", "image/webp"]);
let currentImageUrl = null;
let enhancedImageUrl = null;
let enhancedPngUrl = null;
let currentFile = null;
let selectionVersion = 0;
let isProcessing = false;

function openPicker() {
  input.click();
}

function openImageLightbox(trigger) {
  const image = trigger.querySelector("img");
  if (!image?.src || imageLightbox.open) return;

  lightboxImage.src = image.currentSrc || image.src;
  lightboxImage.alt = image.alt;
  lightboxCaption.textContent = image.alt;
  imageLightbox.showModal();
}

function clearEnhancedOutput() {
  if (enhancedImageUrl) URL.revokeObjectURL(enhancedImageUrl);
  if (enhancedPngUrl) URL.revokeObjectURL(enhancedPngUrl);
  enhancedImageUrl = null;
  enhancedPngUrl = null;
  afterImage.removeAttribute("src");
  beforeImage.removeAttribute("src");
  downloadPngLink.removeAttribute("href");
  downloadPngLink.removeAttribute("download");
  downloadJpegLink.removeAttribute("href");
  downloadJpegLink.removeAttribute("download");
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
      element.querySelector(".step-status").textContent = "Complete";
      element.querySelector(".step-progress").textContent = "";
    } else if (step.status === "running") {
      activeProgress = step.progress || 0;
      activeLabel = step.label;
      element.querySelector(".step-status").textContent = "Working";
      element.querySelector(".step-progress").textContent = activeProgress > 0
        ? `${Math.round(activeProgress)}%`
        : "";
    } else if (step.status === "error") {
      element.querySelector(".step-status").textContent = "Issue";
    } else {
      element.querySelector(".step-status").textContent = "Waiting";
      element.querySelector(".step-progress").textContent = "";
    }
  });

  if (payload.state === "queued") {
    setProcessingStatus("Waiting for the local processing slot...", "indeterminate");
  } else if (payload.state === "processing" && activeLabel) {
    const stageProgress = activeProgress > 0 ? ` (${Math.round(activeProgress)}%)` : "";
    setProcessingStatus(`${activeLabel}${stageProgress}`, (completed + activeProgress / 100) / payload.steps.length * 100);
  } else if (payload.state === "completed") {
    setProcessingStatus("All six local processing stages are complete.", 100);
  } else if (payload.state === "failed") {
    setProcessingStatus("Processing stopped before all stages completed.", null, true);
  }
}

async function monitorProgress(requestId, isFinished, onProgress) {
  const update = async () => {
    const response = await fetch(`/api/progress/${requestId}`, { cache: "no-store" });
    if (response.status === 404) return;
    if (!response.ok) throw new Error(`Progress endpoint returned HTTP ${response.status}.`);
    onProgress(await response.json());
  };

  let hadPollingError = false;
  while (!isFinished()) {
    try {
      await update();
      hadPollingError = false;
    } catch (error) {
      if (!hadPollingError) {
        console.warn("Could not refresh local processing progress:", error);
        hadPollingError = true;
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 300));
  }

  try {
    await update();
  } catch (error) {
    console.warn("Could not read the final local processing progress:", error);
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
      element.querySelector(".step-status").textContent = "Issue";
      element.querySelector(".step-progress").textContent = "";
    }
  });
}

function showImage(file) {
  errorMessage.textContent = "";
  if (!file) return;

  if (!supportedTypes.has(file.type)) {
    errorMessage.textContent = "That file type isn't supported. Choose a JPG, PNG, GIF, or WebP image.";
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
    fileSize.textContent = `${(file.size / 1024).toFixed(0)} KB`;
    preview.hidden = false;
    enhancementPanel.hidden = false;
    dropZone.querySelector("strong").textContent = "Your picture is ready";
    dropZone.querySelector("p").textContent = "Want to try a different one?";
    setProcessingStatus(isProcessing ? "Finishing the previous photo first." : "");
  };
  image.onerror = () => {
    URL.revokeObjectURL(imageUrl);
    if (selectionToken === selectionVersion) {
      errorMessage.textContent = "We couldn't read that image. Try choosing a different picture.";
    }
  };
  image.src = imageUrl;
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error(`The browser could not create the ${type} download.`));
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
    if (!context) throw new Error("The browser could not prepare the PNG export.");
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
  return `The local service returned HTTP ${response.status}.`;
}

async function applyEnhancement() {
  if (!currentFile || isProcessing) return;
  const runVersion = selectionVersion;
  isProcessing = true;
  enhanceButton.disabled = true;
  comparison.hidden = true;
  processingSteps.hidden = false;
  resetProcessingSteps();
  setProcessingStatus("Starting all six enhancement stages locally...", "indeterminate");
  const temporaryUrls = [];
  const requestId = createRequestId();
  let requestFinished = false;
  const progressTask = monitorProgress(requestId, () => requestFinished, (payload) => {
    if (runVersion === selectionVersion) renderProcessingProgress(payload);
  });

  try {
    const formData = new FormData();
    formData.append("file", currentFile, currentFile.name);
    let response;
    try {
      response = await fetch("/api/enhance", {
        method: "POST",
        headers: { "X-Request-ID": requestId },
        body: formData,
      });
    } catch {
      throw new Error("Could not reach the local service. Start it and open http://127.0.0.1:8000.");
    } finally {
      requestFinished = true;
    }
    await progressTask;
    if (!response.ok) throw new Error(await readServiceError(response));
    if (!(response.headers.get("content-type") || "").startsWith("image/jpeg")) {
      throw new Error("The local service returned an unexpected image format.");
    }

    const meanChange = response.headers.get("X-Mean-Absolute-Pixel-Change");
    const changedPixels = response.headers.get("X-Changed-Pixels-Percent");
    const jpegBlob = await response.blob();
    if (runVersion !== selectionVersion) return;
    const jpegUrl = URL.createObjectURL(jpegBlob);
    temporaryUrls.push(jpegUrl);
    setProcessingStatus("Preparing PNG download...", "indeterminate");
    const pngBlob = await createPngBlob(jpegBlob);
    const pngUrl = URL.createObjectURL(pngBlob);
    temporaryUrls.push(pngUrl);
    if (runVersion !== selectionVersion) return;

    clearEnhancedOutput();
    enhancedImageUrl = jpegUrl;
    enhancedPngUrl = pngUrl;
    temporaryUrls.length = 0;
    const baseName = currentFile.name.replace(/\.[^.]+$/, "") || "picture";
    beforeImage.src = currentImageUrl;
    afterImage.src = enhancedImageUrl;
    downloadPngLink.href = enhancedPngUrl;
    downloadPngLink.download = `${baseName}-enhanced.png`;
    downloadJpegLink.href = enhancedImageUrl;
    downloadJpegLink.download = `${baseName}-enhanced.jpg`;
    comparison.hidden = false;
    const changeSummary = meanChange !== null && changedPixels !== null
      ? ` Mean pixel change: ${meanChange}/255; >2-level change in ${changedPixels}% of pixels. This measures difference, not quality.`
      : "";
    setProcessingStatus(`Processed locally (${requestId}). Original unchanged; both downloads are ready.${changeSummary}`);
  } catch (error) {
    if (runVersion === selectionVersion) {
      markRunningStepAsFailed();
      setProcessingStatus(`Couldn't enhance this photo: ${error.message}`, null, true);
    }
  } finally {
    requestFinished = true;
    await progressTask;
    for (const url of temporaryUrls) URL.revokeObjectURL(url);
    isProcessing = false;
    enhanceButton.disabled = !currentFile;
    if (runVersion !== selectionVersion && currentFile) setProcessingStatus("");
  }
}

chooseButton.addEventListener("click", openPicker);
changeButton.addEventListener("click", openPicker);
enhanceButton.addEventListener("click", applyEnhancement);
document.querySelectorAll(".image-open-button").forEach((button) => {
  button.addEventListener("click", () => openImageLightbox(button));
});
lightboxCloseButton.addEventListener("click", () => imageLightbox.close());
imageLightbox.addEventListener("click", (event) => {
  if (event.target === imageLightbox) imageLightbox.close();
});
imageLightbox.addEventListener("close", () => {
  lightboxImage.removeAttribute("src");
  lightboxImage.alt = "";
});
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
window.addEventListener("beforeunload", () => {
  if (currentImageUrl) URL.revokeObjectURL(currentImageUrl);
  if (enhancedImageUrl) URL.revokeObjectURL(enhancedImageUrl);
  if (enhancedPngUrl) URL.revokeObjectURL(enhancedPngUrl);
});
