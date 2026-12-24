import {
  reducedMotion,
  comparison,
  resultMetrics,
  comparisonGrid,
  splitViewer,
  splitBeforeImage,
  splitAfterImage,
  splitAfterWrap,
  splitDivider,
  splitHandle,
  splitRange,
  viewSplitBtn,
  viewSideBtn,
  beforeImage,
  afterImage,
  finalEnhancedImage,
  downloadJpegLink,
  downloadWebpLink,
  downloadPngLink,
  analysisPanel,
  imageLightbox,
  lightboxStage,
  lightboxImage,
  lightboxCaption,
  lightboxToggle,
  lightboxOrigBtn,
  lightboxEnhBtn,
  lightboxZoomBtns,
} from "./dom.js";

let comparisonMode = "split";
let revealRafId = null;
let lightboxVersion = "enhanced";
let lightboxZoom = 1;
let panX = 0;
let panY = 0;

export function getComparisonMode() {
  return comparisonMode;
}

export function getLightboxVersion() {
  return lightboxVersion;
}

export function getLightboxZoom() {
  return lightboxZoom;
}

function applyLightboxTransform() {
  if (!lightboxImage) return;
  if (lightboxZoom <= 1) {
    panX = 0;
    panY = 0;
    lightboxImage.style.transform = "";
  } else {
    const limit = (lightboxZoom - 1) * 420;
    panX = Math.max(-limit, Math.min(limit, panX));
    panY = Math.max(-limit, Math.min(limit, panY));
    lightboxImage.style.transform = `translate(${panX}px, ${panY}px) scale(${lightboxZoom})`;
  }
  if (lightboxStage) {
    lightboxStage.classList.toggle("is-zoomed", lightboxZoom > 1);
  }
  lightboxZoomBtns.forEach((btn) => {
    btn.setAttribute("aria-pressed", Number(btn.dataset.zoom) === lightboxZoom ? "true" : "false");
  });
}

export function setLightboxZoom(level) {
  lightboxZoom = level >= 4 ? 4 : level >= 2 ? 2 : 1;
  applyLightboxTransform();
  updateLightboxCaption();
}

export function panLightboxBy(dx, dy) {
  if (lightboxZoom <= 1) return;
  panX += dx;
  panY += dy;
  applyLightboxTransform();
}

export function resetLightboxZoom() {
  lightboxZoom = 1;
  panX = 0;
  panY = 0;
  applyLightboxTransform();
}

function updateLightboxCaption() {
  const label = lightboxVersion === "enhanced" ? "Enhanced" : "Original";
  lightboxCaption.textContent = lightboxZoom > 1
    ? `${label} · ${lightboxZoom}× zoom (drag to pan · Space to compare)`
    : `${label} · press Space to flip · click 2× / 4× to inspect detail`;
}

export function setSplitPosition(percent) {
  const value = Math.max(0, Math.min(100, Number(percent) || 0));
  splitAfterWrap.style.clipPath = `inset(0 0 0 ${value}%)`;
  splitDivider.style.left = `${value}%`;
  splitHandle.style.left = `${value}%`;
  splitRange.value = String(value);
}

export function cancelRevealSweep() {
  if (revealRafId !== null) {
    cancelAnimationFrame(revealRafId);
    revealRafId = null;
  }
}

export function playRevealSweep() {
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

export function setComparisonView(mode) {
  comparisonMode = mode === "side" ? "side" : "split";
  const showSplit = comparisonMode === "split";
  splitViewer.hidden = !showSplit;
  comparisonGrid.hidden = showSplit;
  viewSplitBtn.setAttribute("aria-pressed", showSplit ? "true" : "false");
  viewSideBtn.setAttribute("aria-pressed", showSplit ? "false" : "true");
}

export function setLightboxVersion(version, { currentImageUrl, enhancedImageUrl }) {
  const showEnhanced = version === "enhanced" && Boolean(enhancedImageUrl);
  lightboxVersion = showEnhanced ? "enhanced" : "original";
  if (showEnhanced) {
    lightboxImage.src = enhancedImageUrl;
    lightboxImage.alt = "Enhanced photo";
  } else if (currentImageUrl) {
    lightboxImage.src = currentImageUrl;
    lightboxImage.alt = "Original photo";
  }
  lightboxOrigBtn.setAttribute("aria-pressed", showEnhanced ? "false" : "true");
  lightboxEnhBtn.setAttribute("aria-pressed", showEnhanced ? "true" : "false");
  updateLightboxCaption();
}

export function openImageLightbox(targetVersion, urls) {
  if (!urls.currentImageUrl && !urls.enhancedImageUrl) return;
  const initial = targetVersion === "enhanced" && urls.enhancedImageUrl ? "enhanced" : "original";
  lightboxToggle.hidden = !urls.enhancedImageUrl;
  resetLightboxZoom();
  setLightboxVersion(initial, urls);
  if (!imageLightbox.open) imageLightbox.showModal();
}

export function clearEnhancedOutput(revokeUrls) {
  cancelRevealSweep();
  revokeUrls();
  afterImage.removeAttribute("src");
  beforeImage.removeAttribute("src");
  splitAfterImage.removeAttribute("src");
  splitBeforeImage.removeAttribute("src");
  finalEnhancedImage.removeAttribute("src");
  downloadPngLink.removeAttribute("href");
  downloadPngLink.removeAttribute("download");
  if (downloadWebpLink) {
    downloadWebpLink.removeAttribute("href");
    downloadWebpLink.removeAttribute("download");
  }
  downloadJpegLink.removeAttribute("href");
  downloadJpegLink.removeAttribute("download");
  if (analysisPanel) analysisPanel.hidden = true;
  resultMetrics.textContent = "";
  comparison.hidden = true;
}
