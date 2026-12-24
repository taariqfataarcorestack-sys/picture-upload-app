export const input = document.querySelector("#image-input");
export const cameraInput = document.querySelector("#camera-input");
export const headerUploadBtn = document.querySelector("#header-upload-btn");
export const chooseButton = document.querySelector("#choose-button");
export const cameraButton = document.querySelector("#camera-button");
export const stageCameraBtn = document.querySelector("#stage-camera-btn");
export const changeButton = document.querySelector("#change-button");
export const takeAnotherBtn = document.querySelector("#take-another-btn");
export const enhanceAnotherBtn = document.querySelector("#enhance-another-btn");
export const heroSplit = document.querySelector("#hero-split");
export const dropZone = document.querySelector("#drop-zone");
export const preview = document.querySelector("#preview");
export const stageFrame = document.querySelector("#stage-frame");
export const previewImage = document.querySelector("#preview-image");
export const fileName = document.querySelector("#file-name");
export const fileSize = document.querySelector("#file-size");
export const errorMessage = document.querySelector("#error-message");
export const processingStatus = document.querySelector("#processing-status");
export const processingProgress = document.querySelector("#processing-progress");
export const processingSteps = document.querySelector("#processing-steps");
export const processingStepElements = new Map(
  [...document.querySelectorAll(".processing-step")].map((el) => [el.dataset.step, el]),
);
export const comparison = document.querySelector("#comparison");
export const resultMetrics = document.querySelector("#result-metrics");
export const comparisonGrid = document.querySelector("#comparison-grid");
export const splitViewer = document.querySelector("#split-viewer");
export const splitBeforeImage = document.querySelector("#split-before-image");
export const splitAfterImage = document.querySelector("#split-after-image");
export const splitAfterWrap = document.querySelector("#split-after-wrap");
export const splitDivider = document.querySelector("#split-divider");
export const splitHandle = document.querySelector("#split-handle");
export const splitRange = document.querySelector("#split-range");
export const viewSplitBtn = document.querySelector("#view-split-btn");
export const viewSideBtn = document.querySelector("#view-side-btn");
export const beforeImage = document.querySelector("#before-image");
export const afterImage = document.querySelector("#after-image");
export const finalEnhancedImage = document.querySelector("#final-enhanced-image");
export const inspectFullBtn = document.querySelector("#inspect-full-btn");
export const downloadJpegLink = document.querySelector("#download-jpeg");
export const downloadUhdrBtn = document.querySelector("#download-uhdr");
export const downloadWebpLink = document.querySelector("#download-webp");
export const downloadPngLink = document.querySelector("#download-png");
export const copyImageBtn = document.querySelector("#copy-image-btn");
export const downloadCardBtn = document.querySelector("#download-card-btn");
export const styleChips = [...document.querySelectorAll(".style-chip[data-style]")];
export const aiDirectorBtn = document.querySelector("#ai-director-btn");
export const autoDirectorToggle = document.querySelector("#auto-director-toggle");
export const directorNote = document.querySelector("#director-note");
export const proDrawer = document.querySelector("#pro-drawer");
export const proApplyBtn = document.querySelector("#pro-apply-btn");
export const proResetBtn = document.querySelector("#pro-reset-btn");
export const stylePad = document.querySelector("#style-pad");
export const stylePadDot = document.querySelector("#style-pad-dot");
export const stylePadReadout = document.querySelector("#style-pad-readout");
export const adjInputs = {
  clean: document.querySelector("#adj-clean"),
  sharpness: document.querySelector("#adj-sharpness"),
  shadows: document.querySelector("#adj-shadows"),
  vibrance: document.querySelector("#adj-vibrance"),
  dehaze: document.querySelector("#adj-dehaze"),
  undertone: document.querySelector("#adj-undertone"),
};
export const adjOutputs = {
  clean: document.querySelector("#adj-clean-val"),
  sharpness: document.querySelector("#adj-sharpness-val"),
  shadows: document.querySelector("#adj-shadows-val"),
  vibrance: document.querySelector("#adj-vibrance-val"),
  dehaze: document.querySelector("#adj-dehaze-val"),
  undertone: document.querySelector("#adj-undertone-val"),
};
export const analysisPanel = document.querySelector("#analysis-panel");
export const histogramCanvas = document.querySelector("#histogram-canvas");
export const analysisMetricsGrid = document.querySelector("#analysis-metrics-grid");
export const imageLightbox = document.querySelector("#image-lightbox");
export const lightboxStage = document.querySelector("#lightbox-stage");
export const lightboxImage = document.querySelector("#lightbox-image");
export const lightboxCaption = document.querySelector("#lightbox-caption");
export const lightboxToggle = document.querySelector("#lightbox-toggle");
export const lightboxOrigBtn = document.querySelector("#lightbox-orig-btn");
export const lightboxEnhBtn = document.querySelector("#lightbox-enh-btn");
export const lightboxZoomBtns = [...document.querySelectorAll("[data-zoom]")];
export const lightboxCloseButton = document.querySelector("#lightbox-close");

export const supportedTypes = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/gif",
  "image/webp",
  "image/avif",
  "image/heic",
  "image/heif",
  "image/tiff",
]);
export const supportedExtRe = /\.(jpe?g|png|gif|webp|avif|heic|heif|tiff?)$/i;
export const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
