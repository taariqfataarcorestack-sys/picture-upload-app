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
  downloadPngLink,
  imageLightbox,
  lightboxImage,
  lightboxCaption,
  lightboxToggle,
  lightboxOrigBtn,
  lightboxEnhBtn,
} from "./dom.js";

let comparisonMode = "split";
let revealRafId = null;

export function getComparisonMode() {
  return comparisonMode;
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

export function openImageLightbox(targetVersion, urls) {
  if (!urls.currentImageUrl && !urls.enhancedImageUrl) return;
  const initial = targetVersion === "enhanced" && urls.enhancedImageUrl ? "enhanced" : "original";
  lightboxToggle.hidden = !urls.enhancedImageUrl;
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
  downloadJpegLink.removeAttribute("href");
  downloadJpegLink.removeAttribute("download");
  resultMetrics.textContent = "";
  comparison.hidden = true;
}
