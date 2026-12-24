import { SAMPLE_SCENES } from "../data/pipelineData.js";
import { processImageBuffer, computeImageMetrics, FLAGSHIP_PRO_PARAMS } from "../utils/imagePipeline.js";
import { resolveSceneSrc } from "../../js/runtime.js";
import { state, esc } from "../state.js";
import {
  applyZebra,
  getEngineEntry,
  getRightLabel,
  getRightBuffer,
  getRightMetrics,
  ensureEngineProcessed,
} from "./labEngine.js";

let pendingLabRaf = null;
let loadToken = 0;

// Persistent per-scene decoded & Flagship Pro buffer caches (0ms scene switching)
const sceneBufferCache = new Map(); // src -> { width, height, srcBuf, stockBuf, stockMetrics }
const offscreenPool = {
  orig: null,
  stock: null,
  right: null,
  decode: null,
};

function getPooledCanvas(slot, w, h) {
  if (!offscreenPool[slot]) offscreenPool[slot] = document.createElement("canvas");
  const c = offscreenPool[slot];
  if (c.width !== w) c.width = w;
  if (c.height !== h) c.height = h;
  return c;
}

export function getActiveScene() {
  if (state.sceneId === "__upload__" && state.uploadedScene) {
    return state.uploadedScene;
  }
  return SAMPLE_SCENES.find((s) => s.id === state.sceneId) || SAMPLE_SCENES[0];
}

export function buildHistogramSvg(stockMetrics, rightMetrics) {
  const label = getRightLabel();
  if (!stockMetrics || !rightMetrics) {
    const msg = state.labRightSource === "engine"
      ? "Loading pre-warmed Picture Studio cache…"
      : "Histogram calculates once the sample image decodes.";
    return `<div style="padding:28px;text-align:center;color:var(--ink-muted);font-size:0.84rem;">${esc(msg)}</div>`;
  }
  const w = 520;
  const h = 156;
  const padX = 16;
  const padT = 14;
  const padB = 24;
  const plotW = w - padX * 2;
  const plotH = h - padT - padB;
  const bins = stockMetrics.bins;
  const maxVal = Math.max(1, ...stockMetrics.lumHist, ...rightMetrics.lumHist);

  const toPath = (hist) =>
    hist
      .map((v, i) => {
        const x = padX + (i / (bins - 1)) * plotW;
        const y = padT + plotH - (v / maxVal) * plotH;
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const stockPath = toPath(stockMetrics.lumHist);
  const rightPath = toPath(rightMetrics.lumHist);
  const rightArea = `${rightPath} L${(padX + plotW).toFixed(1)},${padT + plotH} L${padX},${padT + plotH} Z`;

  return `<svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Dual-curve luminance histogram comparing Flagship Pro Reference and ${esc(label)}">
    <line x1="${padX}" y1="${padT + plotH}" x2="${padX + plotW}" y2="${padT + plotH}" stroke="rgba(255,255,255,0.16)" stroke-width="1" />
    <path d="${rightArea}" fill="rgba(232, 184, 75, 0.16)" />
    <path d="${stockPath}" fill="none" stroke="#9398A8" stroke-width="1.6" stroke-dasharray="4 3" />
    <path d="${rightPath}" fill="none" stroke="#E8B84B" stroke-width="2" />
    <text x="${padX}" y="${h - 6}" font-family="JetBrains Mono, monospace" font-size="10" fill="#9398A8">0 (Black)</text>
    <text x="${padX + plotW / 2}" y="${h - 6}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#9398A8">128 (Mid)</text>
    <text x="${padX + plotW}" y="${h - 6}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#9398A8">255 (White)</text>
  </svg>`;
}

function bufToPooledCanvas(slot, buf, w, h) {
  if (!buf || !w || !h || buf.length !== w * h * 4) return null;
  const off = getPooledCanvas(slot, w, h);
  off.getContext("2d").putImageData(new ImageData(buf, w, h), 0, 0);
  return off;
}

function drawCanvasFrame(canvas, slot, buf, bw, bh, outW = bw, outH = bh) {
  if (!canvas || !buf) return;
  if (canvas.width !== outW) canvas.width = outW;
  if (canvas.height !== outH) canvas.height = outH;
  const off = bufToPooledCanvas(slot, buf, bw, bh);
  if (!off) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, outW, outH);
  if (state.zoom200) {
    const sw = Math.round(bw / 2);
    const sh = Math.round(bh / 2);
    ctx.drawImage(off, Math.round((bw - sw) / 2), Math.round((bh - sh) / 2), sw, sh, 0, 0, outW, outH);
  } else {
    ctx.drawImage(off, 0, 0, bw, bh, 0, 0, outW, outH);
  }
}

export function drawSplitComposite() {
  const scene = getActiveScene();
  const w = state.labWidth;
  const h = state.labHeight;
  if (!w || !h || !state.labSrcBuf || !state.labStockBuf) return;

  const origBuf = state.zebraOverlay ? applyZebra(state.labSrcBuf, w, h) : state.labSrcBuf;
  const engineEntry = state.labRightSource === "engine" ? getEngineEntry(scene.src) : null;
  const rawRightBuf = getRightBuffer(scene.src);
  const validRight =
    rawRightBuf &&
    (engineEntry
      ? rawRightBuf.length === engineEntry.width * engineEntry.height * 4
      : rawRightBuf.length === w * h * 4);
  const rightBuf = validRight ? rawRightBuf : origBuf;
  const rw = validRight && engineEntry ? engineEntry.width : w;
  const rh = validRight && engineEntry ? engineEntry.height : h;

  if (state.labLayout === "3up") {
    drawCanvasFrame(document.getElementById("lab-canvas-orig"), "orig", origBuf, w, h, w, h);
    drawCanvasFrame(document.getElementById("lab-canvas-stock"), "stock", state.labStockBuf, w, h, w, h);
    drawCanvasFrame(document.getElementById("lab-canvas-right"), "right", rightBuf, rw, rh, w, h);
    return;
  }

  const canvas = document.getElementById("lab-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;

  const offStock = bufToPooledCanvas("stock", state.labStockBuf, w, h);
  const offRight = bufToPooledCanvas("right", rightBuf, rw, rh) || offStock;
  if (!offStock || !offRight) return;
  const splitX = Math.round((state.splitPct / 100) * w);

  ctx.clearRect(0, 0, w, h);
  if (state.zoom200) {
    const sw = Math.round(w / 2);
    const sh = Math.round(h / 2);
    const sx = Math.round((w - sw) / 2);
    const sy = Math.round((h - sh) / 2);
    const rsw = Math.round(rw / 2);
    const rsh = Math.round(rh / 2);
    const rsx = Math.round((rw - rsw) / 2);
    const rsy = Math.round((rh - rsh) / 2);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, h);
    ctx.clip();
    ctx.drawImage(offStock, sx, sy, sw, sh, 0, 0, w, h);
    ctx.restore();
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, w - splitX, h);
    ctx.clip();
    ctx.drawImage(offRight, rsx, rsy, rsw, rsh, 0, 0, w, h);
    ctx.restore();
  } else {
    ctx.drawImage(offStock, 0, 0, w, h, 0, 0, w, h);
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, w - splitX, h);
    ctx.clip();
    ctx.drawImage(offRight, 0, 0, rw, rh, 0, 0, w, h);
    ctx.restore();
  }

  ctx.fillStyle = "#F4F5F7";
  ctx.fillRect(Math.max(0, splitX - 1), 0, 2, h);
  ctx.fillStyle = "#E8B84B";
  ctx.beginPath();
  ctx.arc(splitX, h / 2, Math.max(8, Math.round(w * 0.018)), 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#F4F5F7";
  ctx.lineWidth = 2;
  ctx.stroke();
}

export function buildEngineBannerHtml(scene) {
  if (state.labRightSource !== "engine") return "";
  const entry = getEngineEntry(scene.src);
  if (state.engineLoadingKey === scene.src) {
    return `<div class="engine-bar"><span>Processing Picture Studio engine on <strong>${esc(scene.title)}</strong>…</span></div>`;
  }
  if (state.engineError) {
    return `<div class="engine-bar is-error"><span>Picture Studio error: ${esc(state.engineError)}</span><button type="button" class="btn btn-secondary btn-sm" id="lab-engine-retry">Retry</button></div>`;
  }
  if (!entry) return "";
  const m = entry.meta;
  const cacheTag = m.cacheHit ? "Cached" : "Fresh";
  const detailTag = m.upscaleDecision ? ` · ${m.upscaleDecision}` : "";
  const pctTag = m.changedPct ? ` · ${m.changedPct}% refined` : "";
  return `<div class="engine-bar">
    <span><strong>Picture Studio (${cacheTag}):</strong> ${esc(m.summary)}${esc(detailTag)} · <span class="mono">${esc(m.outputWidth)}×${esc(m.outputHeight)} px · Δ ${esc(m.meanShift)}/255${esc(pctTag)} · ${esc(m.elapsedMs)} ms</span></span>
    <button type="button" class="btn btn-ghost btn-sm" id="lab-engine-retry">Re-run</button>
  </div>`;
}

export function buildLabMetricsRows() {
  const s = state.labStockMetrics;
  const c = getRightMetrics(getActiveScene().src);
  if (!s || !c) {
    const msg = state.labRightSource === "engine" ? "Loading Picture Studio result…" : "Decoding image…";
    return `<tr><td colspan="4" style="color:var(--ink-muted);">${esc(msg)}</td></tr>`;
  }
  const rows = [
    ["Clipped Highlights (≥252)", s.clippedHighlightsPct, c.clippedHighlightsPct, "%", true],
    ["Crushed Shadows (≤3)", s.crushedShadowsPct, c.crushedShadowsPct, "%", false],
    ["Mean Luminance", s.meanLuminance, c.meanLuminance, "", null],
    ["Contrast Spread (σ)", s.contrastSpread, c.contrastSpread, "", null],
    ["Edge Halo Index", s.edgeHaloIndex, c.edgeHaloIndex, "", true],
    ["Texture Variance (Laplacian)", s.textureVariance, c.textureVariance, "", false],
  ];
  return rows
    .map(([label, sv, cv, unit, lowerBetter]) => {
      const diff = cv - sv;
      let cls = "";
      if (lowerBetter === true && Math.abs(diff) > 0.05) cls = diff < 0 ? "delta-pos" : "delta-warn";
      else if (lowerBetter === false && Math.abs(diff) > 0.05) cls = diff > 0 ? "delta-pos" : "";
      const decimals = label.includes("Texture") ? 0 : 2;
      return `<tr>
        <td>${esc(label)}</td>
        <td class="num">${sv.toFixed(decimals)}${unit}</td>
        <td class="num">${cv.toFixed(decimals)}${unit}</td>
        <td class="num ${cls}">${diff >= 0 ? "+" : ""}${diff.toFixed(decimals)}${unit}</td>
      </tr>`;
    })
    .join("");
}

export function updateLabOutputsOnly() {
  if (!state.labSrcBuf) return;
  const scene = getActiveScene();
  if (state.labRightSource === "custom") {
    const rawCustom = processImageBuffer(state.labSrcBuf, state.labWidth, state.labHeight, state.params, { zebraOverlay: false });
    state.labCustomBuf = state.zebraOverlay ? applyZebra(rawCustom, state.labWidth, state.labHeight) : rawCustom;
    state.labCustomMetrics = computeImageMetrics(rawCustom, state.labWidth, state.labHeight);
  }
  drawSplitComposite();

  const overlay = document.getElementById("lab-engine-overlay");
  if (overlay) overlay.hidden = !(state.labRightSource === "engine" && state.engineLoadingKey === scene.src);

  const histBox = document.getElementById("lab-histogram-box");
  if (histBox) histBox.innerHTML = buildHistogramSvg(state.labStockMetrics, getRightMetrics(scene.src));

  const histLegend = document.getElementById("lab-hist-right-legend");
  if (histLegend) histLegend.textContent = `— ${getRightLabel()}`;

  const tableCol = document.getElementById("lab-metrics-right-col");
  if (tableCol) tableCol.textContent = getRightLabel();

  const tableBody = document.getElementById("lab-metrics-tbody");
  if (tableBody) tableBody.innerHTML = buildLabMetricsRows();

  const banner = document.getElementById("lab-engine-banner");
  if (banner) {
    banner.innerHTML = buildEngineBannerHtml(scene);
    const retry = document.getElementById("lab-engine-retry");
    if (retry) {
      retry.addEventListener("click", () => {
        ensureEngineProcessed(scene, state.labWidth, state.labHeight, { force: true, onUpdate: updateLabOutputsOnly });
      });
    }
  }
}

export function scheduleLabRecompute() {
  if (pendingLabRaf !== null) cancelAnimationFrame(pendingLabRaf);
  pendingLabRaf = requestAnimationFrame(() => {
    pendingLabRaf = null;
    updateLabOutputsOnly();
  });
}

function hydrateFromCachedScene(scene, cached) {
  state.labCacheKey = scene.src;
  state.labWidth = cached.width;
  state.labHeight = cached.height;
  state.labSrcBuf = cached.srcBuf;
  state.labStockBuf = state.zebraOverlay
    ? applyZebra(cached.stockBuf, cached.width, cached.height)
    : cached.stockBuf;
  state.labStockMetrics = cached.stockMetrics;
  state.labLoading = false;
  updateLabOutputsOnly();
  if (!getEngineEntry(scene.src)) {
    ensureEngineProcessed(scene, cached.width, cached.height, { onUpdate: updateLabOutputsOnly });
  }
}

export async function ensureSceneLoaded() {
  const scene = getActiveScene();
  const cached = sceneBufferCache.get(scene.src);
  if (cached) {
    hydrateFromCachedScene(scene, cached);
    return;
  }

  const myToken = ++loadToken;
  state.labLoading = true;
  state.labError = null;
  try {
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("Could not decode image asset."));
      img.src = resolveSceneSrc(scene);
    });
    if (myToken !== loadToken) return;
    const scale = Math.min(1, 640 / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(32, Math.round(img.naturalWidth * scale));
    const h = Math.max(32, Math.round(img.naturalHeight * scale));
    const off = getPooledCanvas("decode", w, h);
    const ctx = off.getContext("2d", { willReadFrequently: true });
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    const srcBuf = new Uint8ClampedArray(ctx.getImageData(0, 0, w, h).data);
    // Single pass: compute clean Flagship Pro buffer once and reuse for metrics + zebra overlay
    const stockBuf = processImageBuffer(srcBuf, w, h, FLAGSHIP_PRO_PARAMS, { zebraOverlay: false });
    const stockMetrics = computeImageMetrics(stockBuf, w, h);
    const entry = { width: w, height: h, srcBuf, stockBuf, stockMetrics };
    // Don't permanently hoard huge numbers of blob URLs
    if (!scene.src.startsWith("blob:")) sceneBufferCache.set(scene.src, entry);
    hydrateFromCachedScene(scene, entry);
  } catch (err) {
    if (myToken !== loadToken) return;
    state.labLoading = false;
    state.labError = err.message || "Failed to load scene.";
    const box = document.getElementById("lab-stage-wrap");
    if (box) box.innerHTML = `<div style="padding:36px;color:#f8fafc;text-align:center;">${esc(state.labError)}</div>`;
  }
}

export function getCachedStockBuffer(src) {
  return sceneBufferCache.get(src)?.stockBuf || null;
}
