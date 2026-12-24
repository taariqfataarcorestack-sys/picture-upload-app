import * as dom from "./js/dom.js";
import { createPngBlob, createWebpBlob, copyImageToClipboard, createComparisonCardBlob, computeHistogramMetrics, readServiceError } from "./js/export.js";
import { enhanceImageLocally } from "./js/localEngine.js";
import { apiUrl, hasBackendApi, isNativeApp } from "./js/runtime.js";
import {
  createRequestId, setProcessingStatus, resetProcessingSteps, renderProcessingProgress, monitorProgress, markRunningStepAsFailed } from "./js/progress.js";
import {
  getComparisonMode, getLightboxVersion, getLightboxZoom, setLightboxZoom, panLightboxBy, resetLightboxZoom, setSplitPosition, cancelRevealSweep, playRevealSweep, setComparisonView, setLightboxVersion, openImageLightbox, clearEnhancedOutput } from "./js/viewer.js";

if (isNativeApp()) {
  document.querySelectorAll("[data-web-only]").forEach((el) => {
    el.hidden = true;
  });
}

let currentImageUrl = null;
let enhancedImageUrl = null;
let enhancedPngUrl = null;
let enhancedWebpUrl = null;
let currentFile = null;
let currentBracketFiles = null;
let selectionVersion = 0;
let isProcessing = false;
let currentStyle = "auto";
let currentAdjustments = { clean: 0, sharpness: 0, shadows: 0, vibrance: 0, dehaze: 0, tone: 0, color: 0, undertone: 0 };
let currentSummaryText = "";
let autoDirectorEnabled = localStorage.getItem("ps_auto_director") === "1";
if (dom.autoDirectorToggle) dom.autoDirectorToggle.checked = autoDirectorEnabled;

const getUrls = () => ({ currentImageUrl, enhancedImageUrl });
const openPicker = () => dom.input.click();
const openCamera = () => (dom.cameraInput || dom.input).click();

function isSupportedImageFile(file) {
  if (!file) return false;
  const mime = String(file.type || "").toLowerCase();
  if (dom.supportedTypes.has(mime)) return true;
  if (mime.startsWith("image/")) return true;
  return mime === "" && dom.supportedExtRe.test(String(file.name || ""));
}

function revokeEnhancedUrls() {
  if (enhancedImageUrl) URL.revokeObjectURL(enhancedImageUrl);
  if (enhancedPngUrl) URL.revokeObjectURL(enhancedPngUrl);
  if (enhancedWebpUrl) URL.revokeObjectURL(enhancedWebpUrl);
  enhancedImageUrl = null;
  enhancedPngUrl = null;
  enhancedWebpUrl = null;
  currentEnhancedJpegBlob = null;
  currentEnhancedPngBlob = null;
  currentEnhancedWebpBlob = null;
}

function drawHistogramCanvas(metrics) {
  if (!dom.histogramCanvas || !metrics?.origHist || !metrics?.enhHist) return;
  const ctx = dom.histogramCanvas.getContext("2d");
  if (!ctx) return;
  const { width, height } = dom.histogramCanvas;
  ctx.clearRect(0, 0, width, height);

  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const x = (width * i) / 4;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }

  const drawCurve = (bins, stroke, fill) => {
    const step = width / Math.max(1, bins.length - 1);
    ctx.beginPath();
    ctx.moveTo(0, height);
    for (let i = 0; i < bins.length; i++) {
      const x = i * step;
      const y = height - (Math.max(0, Math.min(100, bins[i])) / 100) * (height - 8);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(width, height);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.6;
    ctx.stroke();
  };

  drawCurve(metrics.origHist, "rgba(147,152,168,0.85)", "rgba(147,152,168,0.16)");
  drawCurve(metrics.enhHist, "rgba(232,184,75,0.95)", "rgba(232,184,75,0.18)");
}

function renderAnalysisPanel(metrics, resolutionText) {
  if (!dom.analysisPanel || !dom.analysisMetricsGrid || !metrics) return;
  drawHistogramCanvas(metrics);
  const items = [];
  if (typeof metrics.origMean === "number" && typeof metrics.enhMean === "number") {
    const d = metrics.enhMean - metrics.origMean;
    items.push({ label: "Exposure", value: `${metrics.origMean} → ${metrics.enhMean}`, delta: `${d >= 0 ? "+" : ""}${d.toFixed(1)}` });
  }
  if (typeof metrics.origDR === "number" && typeof metrics.enhDR === "number") {
    const d = metrics.enhDR - metrics.origDR;
    items.push({ label: "Dynamic range", value: `${metrics.origDR} → ${metrics.enhDR}`, delta: `${d >= 0 ? "+" : ""}${d}` });
  }
  if (typeof metrics.origEdge === "number" && typeof metrics.enhEdge === "number" && metrics.origEdge > 0) {
    const pct = Math.round(((metrics.enhEdge - metrics.origEdge) / metrics.origEdge) * 100);
    items.push({ label: "Edge crispness", value: `${metrics.origEdge} → ${metrics.enhEdge}`, delta: `${pct >= 0 ? "+" : ""}${pct}%`, good: pct >= 0 });
  }
  if (typeof metrics.origNoise === "number" && typeof metrics.enhNoise === "number" && metrics.origNoise > 0) {
    const pct = Math.round(((metrics.enhNoise - metrics.origNoise) / metrics.origNoise) * 100);
    items.push({ label: "Flat noise", value: `${metrics.origNoise} → ${metrics.enhNoise}`, delta: `${pct >= 0 ? "+" : ""}${pct}%`, good: pct <= 0 });
  }
  if (typeof metrics.origHiClip === "number" && typeof metrics.enhHiClip === "number") {
    items.push({ label: "Highlight clip", value: `${metrics.origHiClip}% → ${metrics.enhHiClip}%`, good: metrics.enhHiClip <= metrics.origHiClip + 0.05 });
  }
  if (resolutionText) {
    items.push({ label: "Output", value: resolutionText });
  }
  dom.analysisMetricsGrid.replaceChildren(
    ...items.map((item) => {
      const card = document.createElement("div");
      card.className = "analysis-chip";
      const k = document.createElement("span");
      k.className = "analysis-chip-label";
      k.textContent = item.label;
      const v = document.createElement("span");
      v.className = "analysis-chip-value";
      v.textContent = item.value;
      card.append(k, v);
      if (item.delta) {
        const dEl = document.createElement("span");
        dEl.className = `analysis-chip-delta${item.good === true ? " is-good" : item.good === false ? " is-warn" : ""}`;
        dEl.textContent = item.delta;
        card.append(dEl);
      }
      return card;
    }),
  );
  dom.analysisPanel.hidden = false;
}

function syncStyleAndSliderUi() {
  dom.styleChips.forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.style === currentStyle ? "true" : "false");
  });
  for (const [key, inputEl] of Object.entries(dom.adjInputs)) {
    if (!inputEl) continue;
    inputEl.value = String(currentAdjustments[key] ?? 0);
    if (dom.adjOutputs[key]) dom.adjOutputs[key].textContent = String(currentAdjustments[key] ?? 0);
  }
  const tone = Number(currentAdjustments.tone) || 0;
  const color = Number(currentAdjustments.color) || 0;
  if (dom.stylePadDot) {
    const leftPct = 50 + (color / 100) * 44;
    const topPct = 50 - (tone / 100) * 44;
    dom.stylePadDot.style.left = `${leftPct}%`;
    dom.stylePadDot.style.top = `${topPct}%`;
  }
  if (dom.stylePadReadout) {
    dom.stylePadReadout.textContent = `Tone ${tone > 0 ? `+${tone}` : tone} · Color ${color > 0 ? `+${color}` : color}`;
  }
}

function showImage(file) {
  dom.errorMessage.textContent = "";
  if (!file) return;

  if (!isSupportedImageFile(file)) {
    dom.errorMessage.textContent = "Unsupported file type. Choose or capture a JPG, PNG, WebP, or HEIC/AVIF photo.";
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
    if (dom.directorNote) {
      dom.directorNote.hidden = true;
      dom.directorNote.textContent = "";
      dom.directorNote.classList.remove("is-error");
    }
    resetProcessingSteps();
    currentImageUrl = imageUrl;
    currentFile = file;
    currentBracketFiles = null;
    dom.previewImage.src = imageUrl;
    dom.fileName.textContent = file.name;
    const kb = Math.max(1, Math.round(file.size / 1024));
    const sizeText = kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb} KB`;
    dom.fileSize.textContent = `${image.naturalWidth} × ${image.naturalHeight} px · ${sizeText}`;
    dom.heroSplit.hidden = true;
    dom.preview.hidden = false;
    window.scrollTo({ top: 0, behavior: dom.reducedMotion ? "auto" : "smooth" });
    if (!isProcessing) {
      if (autoDirectorEnabled && hasBackendApi()) {
        runDirectorThenEnhance(selectionToken);
      } else {
        applyEnhancement({ scrollToResult: true });
      }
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

function handleFiles(fileList) {
  const valid = [...(fileList || [])].filter(isSupportedImageFile).slice(0, 5);
  if (valid.length === 0) {
    dom.errorMessage.textContent = "Unsupported file type. Choose JPG, PNG, WebP, HEIC/AVIF, or TIFF photos.";
    return;
  }
  if (valid.length === 1) {
    showImage(valid[0]);
    return;
  }
  if (!hasBackendApi()) {
    dom.errorMessage.textContent = "Multi-frame HDR fusion requires an online backend connection.";
    return;
  }
  dom.errorMessage.textContent = "";
  const selectionToken = ++selectionVersion;
  const lead = valid[0];
  const imageUrl = URL.createObjectURL(lead);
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
    currentFile = lead;
    currentBracketFiles = valid;
    dom.previewImage.src = imageUrl;
    dom.fileName.textContent = `${valid.length}-frame HDR stack (${lead.name})`;
    const totalMb = (valid.reduce((s, f) => s + f.size, 0) / (1024 * 1024)).toFixed(1);
    dom.fileSize.textContent = `${image.naturalWidth} × ${image.naturalHeight} px · ${valid.length} brackets · ${totalMb} MB`;
    dom.heroSplit.hidden = true;
    dom.preview.hidden = false;
    window.scrollTo({ top: 0, behavior: dom.reducedMotion ? "auto" : "smooth" });
    if (!isProcessing) applyEnhancement({ scrollToResult: true });
  };
  image.onerror = () => {
    URL.revokeObjectURL(imageUrl);
    if (selectionToken === selectionVersion) {
      dom.errorMessage.textContent = "Couldn't read the selected HDR bracket photos.";
    }
  };
  image.src = imageUrl;
}

async function runDirectorThenEnhance(runToken) {
  if (!currentFile || !hasBackendApi()) return;
  if (dom.directorNote) {
    dom.directorNote.textContent = "AI Director auto-tuning style & optics…";
    dom.directorNote.classList.remove("is-error");
    dom.directorNote.hidden = false;
  }
  try {
    const fd = new FormData();
    fd.append("file", currentFile, currentFile.name);
    const resp = await fetch(apiUrl("/api/direct"), { method: "POST", body: fd });
    if (resp.ok && runToken === selectionVersion) {
      const recipe = await resp.json();
      currentStyle = typeof recipe.style === "string" ? recipe.style : "auto";
      currentAdjustments = {
        clean: Number(recipe.adjustments?.clean) || 0,
        sharpness: Number(recipe.adjustments?.sharpness) || 0,
        shadows: Number(recipe.adjustments?.shadows) || 0,
        vibrance: Number(recipe.adjustments?.vibrance) || 0,
        dehaze: Number(recipe.adjustments?.dehaze) || 0,
        tone: currentAdjustments.tone || 0,
        color: currentAdjustments.color || 0,
        undertone: currentAdjustments.undertone || 0,
      };
      syncStyleAndSliderUi();
      if (dom.directorNote) {
        dom.directorNote.textContent = `AI Director (${recipe.styleLabel || "Auto HDR"}): ${recipe.reason || "Recipe applied."}`;
        dom.directorNote.hidden = false;
      }
    }
  } catch {
    if (runToken === selectionVersion && dom.directorNote) dom.directorNote.hidden = true;
  }
  if (runToken === selectionVersion && !isProcessing) {
    applyEnhancement({ scrollToResult: true });
  }
}

async function applyEnhancement({ scrollToResult = true } = {}) {
  if (!currentFile || isProcessing) return;
  const runVersion = selectionVersion;
  isProcessing = true;
  dom.stageFrame.classList.add("is-processing");
  if (scrollToResult) dom.comparison.hidden = true;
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
    let exifSummary = null;
    let imageMetrics = null;

    if (useBackend) {
      progressTask = monitorProgress(requestId, () => requestFinished, (payload) => {
        if (runVersion === selectionVersion) renderProcessingProgress(payload);
      });

      const isHdrStack = Array.isArray(currentBracketFiles) && currentBracketFiles.length >= 2;
      const formData = new FormData();
      if (isHdrStack) {
        for (const f of currentBracketFiles) formData.append("files", f, f.name);
        formData.append("ultraHdr", "1");
      } else {
        formData.append("file", currentFile, currentFile.name);
      }
      formData.append("adjustments", JSON.stringify(currentAdjustments));
      formData.append("style", currentStyle);

      let response = null;
      let networkFailed = false;
      try {
        response = await fetch(apiUrl(isHdrStack ? "/api/enhance-hdr" : "/api/enhance"), {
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
        const local = await enhanceImageLocally(
          currentFile,
          (payload) => {
            if (runVersion === selectionVersion) renderProcessingProgress(payload);
          },
          { style: currentStyle, adjustments: currentAdjustments },
        );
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
        exifSummary = response.headers.get("X-Exif-Summary");
        const rawMetrics = response.headers.get("X-Image-Metrics");
        if (rawMetrics) {
          try {
            imageMetrics = JSON.parse(rawMetrics);
          } catch {
            imageMetrics = null;
          }
        }
        jpegBlob = await response.blob();
      }
    } else {
      requestFinished = true;
      const local = await enhanceImageLocally(
        currentFile,
        (payload) => {
          if (runVersion === selectionVersion) renderProcessingProgress(payload);
        },
        { style: currentStyle, adjustments: currentAdjustments },
      );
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
    const [pngBlob, webpBlob] = await Promise.all([
      createPngBlob(jpegBlob),
      createWebpBlob(jpegBlob, 0.95).catch(() => null),
    ]);
    const pngUrl = URL.createObjectURL(pngBlob);
    temporaryUrls.push(pngUrl);
    const webpUrl = webpBlob ? URL.createObjectURL(webpBlob) : null;
    if (webpUrl) temporaryUrls.push(webpUrl);
    if (runVersion !== selectionVersion) return;

    clearEnhancedOutput(revokeEnhancedUrls);
    enhancedImageUrl = jpegUrl;
    enhancedPngUrl = pngUrl;
    enhancedWebpUrl = webpUrl;
    currentEnhancedJpegBlob = jpegBlob;
    currentEnhancedPngBlob = pngBlob;
    currentEnhancedWebpBlob = webpBlob;
    temporaryUrls.length = 0;

    const baseName = currentFile.name.replace(/\.[^.]+$/, "") || "picture";
    dom.beforeImage.src = currentImageUrl;
    dom.afterImage.src = enhancedImageUrl;
    dom.splitBeforeImage.src = currentImageUrl;
    dom.splitAfterImage.src = enhancedImageUrl;
    dom.finalEnhancedImage.src = enhancedImageUrl;

    if (scrollToResult) setComparisonView("split");
    dom.downloadPngLink.href = enhancedPngUrl;
    dom.downloadPngLink.download = `${baseName}-enhanced.png`;
    if (dom.downloadWebpLink && enhancedWebpUrl) {
      dom.downloadWebpLink.href = enhancedWebpUrl;
      dom.downloadWebpLink.download = `${baseName}-enhanced.webp`;
      dom.downloadWebpLink.hidden = false;
    } else if (dom.downloadWebpLink) {
      dom.downloadWebpLink.hidden = true;
    }
    dom.downloadJpegLink.href = enhancedImageUrl;
    dom.downloadJpegLink.download = `${baseName}-enhanced.jpg`;

    const resText =
      width && height
        ? outScale !== "1x" && origWidth && origHeight && (origWidth !== width || origHeight !== height)
          ? `${origWidth}×${origHeight} → ${width}×${height} px`
          : `${width} × ${height} px`
        : "";
    const parts = [];
    if (autoSummary) parts.push(autoSummary);
    if (exifSummary) parts.push(exifSummary);
    if (resText) parts.push(resText);
    if (meanChange !== null) parts.push(`Avg tone shift ${meanChange}/255`);
    if (changedPixels !== null) parts.push(`${changedPixels}% pixels refined`);
    currentSummaryText = parts.join(" · ");
    dom.resultMetrics.textContent = currentSummaryText;

    const finalMetrics = imageMetrics || (await computeHistogramMetrics(currentImageUrl, enhancedImageUrl).catch(() => null));
    if (runVersion === selectionVersion && finalMetrics) {
      renderAnalysisPanel(finalMetrics, resText);
    }

    dom.comparison.hidden = false;
    setProcessingStatus("Enhancement complete.", 100);

    requestAnimationFrame(() => {
      if (scrollToResult) {
        dom.comparison.scrollIntoView({ behavior: dom.reducedMotion ? "auto" : "smooth", block: "start" });
        if (getComparisonMode() === "split") {
          setTimeout(playRevealSweep, dom.reducedMotion ? 0 : 260);
        }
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
let currentEnhancedWebpBlob = null;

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
dom.cameraButton?.addEventListener("click", openCamera);
dom.stageCameraBtn?.addEventListener("click", openCamera);
dom.changeButton.addEventListener("click", openPicker);
dom.takeAnotherBtn?.addEventListener("click", openCamera);
dom.enhanceAnotherBtn.addEventListener("click", openPicker);

dom.downloadJpegLink.addEventListener("click", (event) => {
  handleNativeDownload(event, currentEnhancedJpegBlob, dom.downloadJpegLink.download || "picture-enhanced.jpg", "image/jpeg");
});
dom.downloadUhdrBtn?.addEventListener("click", async () => {
  if (!currentFile || !hasBackendApi() || isProcessing) return;
  const origText = dom.downloadUhdrBtn.textContent.trim();
  dom.downloadUhdrBtn.disabled = true;
  dom.downloadUhdrBtn.textContent = "Encoding HDR…";
  try {
    const isHdrStack = Array.isArray(currentBracketFiles) && currentBracketFiles.length >= 2;
    const fd = new FormData();
    if (isHdrStack) {
      for (const f of currentBracketFiles) fd.append("files", f, f.name);
    } else {
      fd.append("file", currentFile, currentFile.name);
    }
    fd.append("adjustments", JSON.stringify(currentAdjustments));
    fd.append("style", currentStyle);
    fd.append("ultraHdr", "1");
    const resp = await fetch(apiUrl(isHdrStack ? "/api/enhance-hdr" : "/api/enhance"), { method: "POST", body: fd });
    if (!resp.ok) throw new Error(await readServiceError(resp));
    const uhdrBlob = await resp.blob();
    const baseName = currentFile.name.replace(/\.[^.]+$/, "") || "picture";
    const fileName = `${baseName}-ultra-hdr.jpg`;
    const bridge = window.PictureStudioBridge;
    if (bridge && typeof bridge.saveImage === "function") {
      const dataUrl = await blobToDataUrl(uhdrBlob);
      const saved = bridge.saveImage(dataUrl, fileName, "image/jpeg");
      setProcessingStatus(saved ? `Saved ${fileName} to Gallery.` : "Couldn't save Ultra HDR photo.", saved ? 100 : null, !saved);
    } else {
      const url = URL.createObjectURL(uhdrBlob);
      const a = document.createElement("a");
      a.href = url;
      a.download = fileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      const gainMax = resp.headers.get("X-Gain-Map-Max");
      setProcessingStatus(`Saved ${fileName} (Ultra HDR Gain Map${gainMax ? ` +${gainMax} EV` : ""}).`, 100);
    }
  } catch (err) {
    setProcessingStatus(err?.message || "Could not export Ultra HDR JPEG.", null, true);
  } finally {
    dom.downloadUhdrBtn.disabled = false;
    dom.downloadUhdrBtn.textContent = origText;
  }
});
dom.autoDirectorToggle?.addEventListener("change", () => {
  autoDirectorEnabled = Boolean(dom.autoDirectorToggle.checked);
  localStorage.setItem("ps_auto_director", autoDirectorEnabled ? "1" : "0");
});
dom.downloadWebpLink?.addEventListener("click", (event) => {
  handleNativeDownload(event, currentEnhancedWebpBlob, dom.downloadWebpLink.download || "picture-enhanced.webp", "image/webp");
});
dom.downloadPngLink.addEventListener("click", (event) => {
  handleNativeDownload(event, currentEnhancedPngBlob, dom.downloadPngLink.download || "picture-enhanced.png", "image/png");
});

dom.copyImageBtn?.addEventListener("click", async () => {
  if (!currentEnhancedPngBlob) return;
  const origText = dom.copyImageBtn.textContent;
  try {
    await copyImageToClipboard(currentEnhancedPngBlob);
    dom.copyImageBtn.textContent = "Copied!";
    setProcessingStatus("Enhanced image copied to clipboard.", 100);
  } catch (err) {
    setProcessingStatus(err.message || "Couldn't copy image.", null, true);
  } finally {
    setTimeout(() => {
      dom.copyImageBtn.textContent = origText;
    }, 1800);
  }
});

dom.downloadCardBtn?.addEventListener("click", async () => {
  if (!currentImageUrl || !enhancedImageUrl) return;
  try {
    setProcessingStatus("Rendering side-by-side comparison card...", "indeterminate");
    const cardBlob = await createComparisonCardBlob(currentImageUrl, enhancedImageUrl, currentSummaryText);
    const baseName = currentFile?.name?.replace(/\.[^.]+$/, "") || "picture";
    const cardName = `${baseName}-comparison.jpg`;
    const bridge = window.PictureStudioBridge;
    if (bridge && typeof bridge.saveImage === "function") {
      const dataUrl = await blobToDataUrl(cardBlob);
      const saved = bridge.saveImage(dataUrl, cardName, "image/jpeg");
      setProcessingStatus(saved ? `Saved ${cardName} to Gallery.` : "Couldn't save comparison card.", saved ? 100 : null, !saved);
    } else {
      const url = URL.createObjectURL(cardBlob);
      const a = document.createElement("a");
      a.href = url;
      a.download = cardName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setProcessingStatus(`Saved ${cardName}.`, 100);
    }
  } catch (err) {
    setProcessingStatus(err.message || "Couldn't create comparison card.", null, true);
  }
});

dom.styleChips.forEach((btn) => {
  btn.addEventListener("click", () => {
    const next = btn.dataset.style || "auto";
    if (next === currentStyle || isProcessing || !currentFile) return;
    currentStyle = next;
    syncStyleAndSliderUi();
    applyEnhancement({ scrollToResult: false });
  });
});

for (const [key, inputEl] of Object.entries(dom.adjInputs)) {
  inputEl?.addEventListener("input", () => {
    if (dom.adjOutputs[key]) dom.adjOutputs[key].textContent = inputEl.value;
  });
}

let padDragging = false;
function updatePadFromPointer(e) {
  if (!dom.stylePad) return;
  const rect = dom.stylePad.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  currentAdjustments.color = Math.round(((nx - 0.5) * 2) * 100 / 5) * 5;
  currentAdjustments.tone = Math.round(((0.5 - ny) * 2) * 100 / 5) * 5;
  syncStyleAndSliderUi();
}
dom.stylePad?.addEventListener("pointerdown", (e) => {
  padDragging = true;
  dom.stylePad.setPointerCapture?.(e.pointerId);
  updatePadFromPointer(e);
});
dom.stylePad?.addEventListener("pointermove", (e) => {
  if (!padDragging) return;
  updatePadFromPointer(e);
});
dom.stylePad?.addEventListener("pointerup", () => { padDragging = false; });
dom.stylePad?.addEventListener("pointercancel", () => { padDragging = false; });
dom.stylePad?.addEventListener("dblclick", () => {
  currentAdjustments.tone = 0;
  currentAdjustments.color = 0;
  syncStyleAndSliderUi();
});
dom.stylePad?.addEventListener("keydown", (e) => {
  const step = e.shiftKey ? 20 : 10;
  if (e.key === "ArrowLeft") currentAdjustments.color = Math.max(-100, currentAdjustments.color - step);
  else if (e.key === "ArrowRight") currentAdjustments.color = Math.min(100, currentAdjustments.color + step);
  else if (e.key === "ArrowUp") currentAdjustments.tone = Math.min(100, currentAdjustments.tone + step);
  else if (e.key === "ArrowDown") currentAdjustments.tone = Math.max(-100, currentAdjustments.tone - step);
  else return;
  e.preventDefault();
  syncStyleAndSliderUi();
});

dom.proApplyBtn?.addEventListener("click", () => {
  if (isProcessing || !currentFile) return;
  for (const [key, inputEl] of Object.entries(dom.adjInputs)) {
    if (inputEl) currentAdjustments[key] = Number(inputEl.value) || 0;
  }
  applyEnhancement({ scrollToResult: false });
});

dom.aiDirectorBtn?.addEventListener("click", async () => {
  if (isProcessing || !currentFile || !hasBackendApi()) {
    if (!hasBackendApi() && dom.directorNote) {
      dom.directorNote.textContent = "AI Director requires an online backend connection.";
      dom.directorNote.classList.add("is-error");
      dom.directorNote.hidden = false;
    }
    return;
  }
  const runVersion = selectionVersion;
  const origLabel = dom.aiDirectorBtn.textContent;
  dom.aiDirectorBtn.disabled = true;
  dom.aiDirectorBtn.textContent = "Directing…";
  if (dom.directorNote) {
    dom.directorNote.textContent = "Inspecting subject, lighting, haze, blacks, and detail…";
    dom.directorNote.classList.remove("is-error");
    dom.directorNote.hidden = false;
  }

  try {
    const formData = new FormData();
    formData.append("file", currentFile, currentFile.name);
    const resp = await fetch(apiUrl("/api/direct"), { method: "POST", body: formData });
    if (!resp.ok) {
      throw new Error(await readServiceError(resp));
    }
    const recipe = await resp.json();
    if (runVersion !== selectionVersion) return;

    currentStyle = typeof recipe.style === "string" ? recipe.style : "auto";
    currentAdjustments = {
      clean: Number(recipe.adjustments?.clean) || 0,
      sharpness: Number(recipe.adjustments?.sharpness) || 0,
      shadows: Number(recipe.adjustments?.shadows) || 0,
      vibrance: Number(recipe.adjustments?.vibrance) || 0,
      dehaze: Number(recipe.adjustments?.dehaze) || 0,
      tone: currentAdjustments.tone || 0,
      color: currentAdjustments.color || 0,
      undertone: currentAdjustments.undertone || 0,
    };
    syncStyleAndSliderUi();
    if (dom.directorNote) {
      const styleLbl = recipe.styleLabel || "Auto HDR";
      dom.directorNote.textContent = `AI Director (${styleLbl}): ${recipe.reason || "Recipe applied."}`;
      dom.directorNote.classList.remove("is-error");
      dom.directorNote.hidden = false;
    }
    await applyEnhancement({ scrollToResult: false });
  } catch (err) {
    if (runVersion === selectionVersion && dom.directorNote) {
      dom.directorNote.textContent = err?.message || "AI Director could not analyze this photo.";
      dom.directorNote.classList.add("is-error");
      dom.directorNote.hidden = false;
    }
  } finally {
    dom.aiDirectorBtn.disabled = false;
    dom.aiDirectorBtn.textContent = origLabel;
  }
});

dom.proResetBtn?.addEventListener("click", () => {
  if (isProcessing || !currentFile) return;
  currentStyle = "auto";
  currentAdjustments = { clean: 0, sharpness: 0, shadows: 0, vibrance: 0, dehaze: 0, tone: 0, color: 0, undertone: 0 };
  syncStyleAndSliderUi();
  if (dom.directorNote) {
    dom.directorNote.hidden = true;
    dom.directorNote.textContent = "";
    dom.directorNote.classList.remove("is-error");
  }
  applyEnhancement({ scrollToResult: false });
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
dom.lightboxZoomBtns.forEach((btn) => {
  btn.addEventListener("click", () => setLightboxZoom(Number(btn.dataset.zoom) || 1));
});
dom.lightboxCloseButton.addEventListener("click", () => dom.imageLightbox.close());

let isDraggingZoom = false;
let dragLastX = 0;
let dragLastY = 0;
dom.lightboxStage?.addEventListener("pointerdown", (e) => {
  if (getLightboxZoom() <= 1) return;
  isDraggingZoom = true;
  dragLastX = e.clientX;
  dragLastY = e.clientY;
  dom.lightboxStage.setPointerCapture?.(e.pointerId);
});
dom.lightboxStage?.addEventListener("pointermove", (e) => {
  if (!isDraggingZoom) return;
  panLightboxBy(e.clientX - dragLastX, e.clientY - dragLastY);
  dragLastX = e.clientX;
  dragLastY = e.clientY;
});
dom.lightboxStage?.addEventListener("pointerup", () => { isDraggingZoom = false; });
dom.lightboxStage?.addEventListener("pointercancel", () => { isDraggingZoom = false; });
dom.lightboxStage?.addEventListener("dblclick", () => {
  setLightboxZoom(getLightboxZoom() === 1 ? 2 : 1);
});
dom.lightboxStage?.addEventListener("wheel", (e) => {
  if (!dom.imageLightbox.open) return;
  e.preventDefault();
  const z = getLightboxZoom();
  if (e.deltaY < 0) setLightboxZoom(z === 1 ? 2 : 4);
  else setLightboxZoom(z === 4 ? 2 : 1);
}, { passive: false });

window.addEventListener("keydown", (e) => {
  if (!dom.imageLightbox.open) return;
  if (e.code === "Space" && enhancedImageUrl) {
    e.preventDefault();
    setLightboxVersion(getLightboxVersion() === "enhanced" ? "original" : "enhanced", getUrls());
  }
});

dom.imageLightbox.addEventListener("click", (event) => {
  if (event.target === dom.imageLightbox || event.target === dom.lightboxStage) dom.imageLightbox.close();
});

dom.imageLightbox.addEventListener("close", () => {
  resetLightboxZoom();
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
  handleFiles(dom.input.files);
  dom.input.value = "";
});

dom.cameraInput?.addEventListener("change", () => {
  handleFiles(dom.cameraInput.files);
  dom.cameraInput.value = "";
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
  handleFiles(event.dataTransfer.files);
});

// Allow dropping a new photo (or 2-5 HDR brackets) anywhere over the dom.preview stage too
dom.stageFrame.addEventListener("dragover", (event) => event.preventDefault());
dom.stageFrame.addEventListener("drop", (event) => {
  event.preventDefault();
  handleFiles(event.dataTransfer.files);
});

window.addEventListener("beforeunload", () => {
  cancelRevealSweep();
  if (currentImageUrl) URL.revokeObjectURL(currentImageUrl);
  revokeEnhancedUrls();
});
