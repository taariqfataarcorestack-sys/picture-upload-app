import { PIPELINE_STAGES, CAPTURE_MODE_ROUTES, SAMPLE_SCENES } from "./data/pipelineData.js";
import { RECOMMENDED_UPGRADE_IDS } from "./utils/blueprintCalc.js";
import { IPHONE_DEFAULT_PARAMS, PIPELINE_PRESETS } from "./utils/imagePipeline.js";

export const ROUTE_TO_VIEW = new Map([
  ["/optics-lab", "pipeline"],
  ["/optics-lab/", "pipeline"],
  ["/optics-lab/pipeline", "pipeline"],
  ["/optics-lab/routing", "routing"],
  ["/optics-lab/lab", "lab"],
  ["/optics-lab/blueprint", "blueprint"],
]);

export const VIEW_TO_ROUTE = {
  pipeline: "/optics-lab/pipeline",
  routing: "/optics-lab/routing",
  lab: "/optics-lab/lab",
  blueprint: "/optics-lab/blueprint",
};

export const SLIDER_SPECS = [
  { key: "shadowLift", label: "Shadow Lift (Smart HDR)", min: 0, max: 100, step: 1, unit: "%" },
  { key: "highlightRolloff", label: "Highlight Roll-off (Filmic)", min: 0, max: 100, step: 1, unit: "%" },
  { key: "localContrast", label: "Local Contrast (LTM)", min: 0, max: 100, step: 1, unit: "%" },
  { key: "denoise", label: "Spatial Denoise", min: 0, max: 100, step: 1, unit: "%" },
  { key: "sharpening", label: "Edge Sharpening (USM)", min: 0, max: 100, step: 1, unit: "%" },
  { key: "haloSuppression", label: "Halo Suppression", min: 0, max: 100, step: 1, unit: "%" },
  { key: "filmGrain", label: "Monochrome Film Grain", min: 0, max: 100, step: 1, unit: "%" },
  { key: "highlightDesat", label: "Highlight Desaturation (AgX)", min: 0, max: 100, step: 1, unit: "%" },
  { key: "warmth", label: "White Balance Warmth", min: -50, max: 50, step: 1, unit: "" },
  { key: "saturation", label: "Global Saturation", min: -50, max: 50, step: 1, unit: "" },
];

export const UPGRADE_CATEGORIES = ["Capture & Raw", "Fusion & Denoise", "Tone & Color", "Output & UX"];

export const appRoot = document.getElementById("app-root");
export const exportDialog = document.getElementById("export-dialog");
export const exportPreview = document.getElementById("export-preview");
export const exportBtn = document.getElementById("export-spec-btn");
export const exportCloseBtn = document.getElementById("export-close-btn");
export const exportFmtMd = document.getElementById("export-fmt-md");
export const exportFmtJson = document.getElementById("export-fmt-json");
export const exportCopyBtn = document.getElementById("export-copy-btn");
export const exportDownloadBtn = document.getElementById("export-download-btn");

export const state = {
  view: ROUTE_TO_VIEW.get(window.location.pathname) || "pipeline",
  blockFilter: "All",
  selectedStageId: PIPELINE_STAGES[3].id, // Highlight Photonic Engine initially
  routeAId: "standard-24",
  routeBId: "custom-next-gen",
  enabledUpgradeIds: new Set(RECOMMENDED_UPGRADE_IDS),
  exportFormat: "md",
  // Live Lab state
  sceneId: SAMPLE_SCENES[0].id,
  uploadedScene: null, // { title, src, width, height }
  activePresetId: "natural-filmic",
  params: { ...PIPELINE_PRESETS[0].params },
  splitPct: 50,
  zebraOverlay: false,
  zoom200: false,
  // Cached decoded pixel buffers for current scene
  labCacheKey: null,
  labWidth: 0,
  labHeight: 0,
  labSrcBuf: null,
  labStockBuf: null,
  labStockMetrics: null,
  labCustomBuf: null,
  labCustomMetrics: null,
  labLoading: false,
  labError: null,
  // Real Picture Studio backend (/api/enhance) comparison state
  labRightSource: "engine", // "engine" | "custom"
  labLayout: "3up", // "split" | "3up"
  engineCache: new Map(), // sceneSrc -> { width, height, buf, rawBuf, metrics, meta }
  engineLoadingKey: null,
  engineError: null,
};

export function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function fmtSigned(num, suffix = "") {
  if (num > 0) return `+${num}${suffix}`;
  return `${num}${suffix}`;
}

export function syncNavTabs() {
  document.querySelectorAll("[data-route]").forEach((el) => {
    if (el.classList.contains("nav-tab")) {
      if (el.dataset.route === state.view) {
        el.setAttribute("aria-current", "page");
      } else {
        el.removeAttribute("aria-current");
      }
    }
  });
}

export function navigate(view, { push = true } = {}) {
  if (!VIEW_TO_ROUTE[view]) return;
  state.view = view;
  if (push && window.location.pathname !== VIEW_TO_ROUTE[view]) {
    window.history.pushState({ view }, "", VIEW_TO_ROUTE[view]);
  }
  syncNavTabs();
  triggerRender();
  window.scrollTo({ top: 0, behavior: "auto" });
}

/* -------------------------------------------------------------------------- */
/* View 1: Pipeline Flow                                                      */
/* -------------------------------------------------------------------------- */

export function setRenderer(fn) {
  renderCurrentViewRef = fn;
}
let renderCurrentViewRef = () => {};
export function triggerRender() {
  renderCurrentViewRef();
}
