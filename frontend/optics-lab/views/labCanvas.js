import { SAMPLE_SCENES } from "../data/pipelineData.js";
import { processImageBuffer, computeImageMetrics, FLAGSHIP_PRO_PARAMS } from "../utils/imagePipeline.js";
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
      ? "Running Picture Studio engine to compute histogram…"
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

function bufToCanvas(buf, w, h) {
  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  off.getContext("2d").putImageData(new ImageData(buf, w, h), 0, 0);
  return off;
}

function drawCanvasFrame(canvas, buf, w, h) {
  if (!canvas || !buf) return;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const off = bufToCanvas(buf, w, h);
  ctx.clearRect(0, 0, w, h);
  if (state.zoom200) {
    const sw = Math.round(w / 2);
    const sh = Math.round(h / 2);
    ctx.drawImage(off, Math.round((w - sw) / 2), Math.round((h - sh) / 2), sw, sh, 0, 0, w, h);
  } else {
    ctx.drawImage(off, 0, 0);
  }
}

export function drawSplitComposite() {
  const scene = getActiveScene();
  const w = state.labWidth;
  const h = state.labHeight;
  if (!w || !h || !state.labSrcBuf || !state.labStockBuf) return;
  const rightBuf = getRightBuffer(scene.src);

  if (state.labLayout === "3up") {
    const origBuf = state.zebraOverlay ? applyZebra(state.labSrcBuf, w, h) : state.labSrcBuf;
    drawCanvasFrame(document.getElementById("lab-canvas-orig"), origBuf, w, h);
    drawCanvasFrame(document.getElementById("lab-canvas-stock"), state.labStockBuf, w, h);
    drawCanvasFrame(document.getElementById("lab-canvas-right"), rightBuf || state.labStockBuf, w, h);
    return;
  }

  const canvas = document.getElementById("lab-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  canvas.width = w;
  canvas.height = h;

  const offStock = bufToCanvas(state.labStockBuf, w, h);
  const offRight = bufToCanvas(rightBuf || state.labStockBuf, w, h);
  const splitX = Math.round((state.splitPct / 100) * w);

  ctx.clearRect(0, 0, w, h);
  if (state.zoom200) {
    const sw = Math.round(w / 2);
    const sh = Math.round(h / 2);
    const sx = Math.round((w - sw) / 2);
    const sy = Math.round((h - sh) / 2);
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
    ctx.drawImage(offRight, sx, sy, sw, sh, 0, 0, w, h);
    ctx.restore();
  } else {
    ctx.drawImage(offStock, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, w - splitX, h);
    ctx.clip();
    ctx.drawImage(offRight, 0, 0);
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
    return `<div class="engine-bar"><span>Running Picture Studio engine (<code>/api/enhance</code>) on <strong>${esc(scene.title)}</strong>…</span></div>`;
  }
  if (state.engineError) {
    return `<div class="engine-bar is-error"><span>Picture Studio error: ${esc(state.engineError)}</span><button type="button" class="btn btn-secondary btn-sm" id="lab-engine-retry">Retry</button></div>`;
  }
  if (!entry) return "";
  const m = entry.meta;
  return `<div class="engine-bar">
    <span><strong>Picture Studio:</strong> ${esc(m.summary)} · <span class="mono">${esc(m.outputWidth)}×${esc(m.outputHeight)} px · Δ ${esc(m.meanShift)}/255 · ${esc(m.elapsedMs)} ms</span></span>
    <button type="button" class="btn btn-ghost btn-sm" id="lab-engine-retry">Re-run</button>
  </div>`;
}

export function buildLabMetricsRows() {
  const s = state.labStockMetrics;
  const c = getRightMetrics(getActiveScene().src);
  if (!s || !c) {
    const msg = state.labRightSource === "engine" ? "Running Picture Studio engine…" : "Decoding image…";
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
    state.labCustomBuf = processImageBuffer(state.labSrcBuf, state.labWidth, state.labHeight, state.params, { zebraOverlay: state.zebraOverlay });
    state.labCustomMetrics = computeImageMetrics(
      processImageBuffer(state.labSrcBuf, state.labWidth, state.labHeight, state.params, { zebraOverlay: false }),
      state.labWidth,
      state.labHeight,
    );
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

export async function ensureSceneLoaded() {
  const scene = getActiveScene();
  if (state.labCacheKey === scene.src && state.labSrcBuf) {
    updateLabOutputsOnly();
    if (state.labRightSource === "engine" && !getEngineEntry(scene.src)) {
      ensureEngineProcessed(scene, state.labWidth, state.labHeight, { onUpdate: updateLabOutputsOnly });
    }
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
      img.src = scene.src;
    });
    if (myToken !== loadToken) return;
    const scale = Math.min(1, 640 / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(32, Math.round(img.naturalWidth * scale));
    const h = Math.max(32, Math.round(img.naturalHeight * scale));
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    state.labCacheKey = scene.src;
    state.labWidth = w;
    state.labHeight = h;
    state.labSrcBuf = new Uint8ClampedArray(ctx.getImageData(0, 0, w, h).data);
    state.labStockBuf = processImageBuffer(state.labSrcBuf, w, h, FLAGSHIP_PRO_PARAMS, { zebraOverlay: state.zebraOverlay });
    state.labStockMetrics = computeImageMetrics(
      processImageBuffer(state.labSrcBuf, w, h, FLAGSHIP_PRO_PARAMS, { zebraOverlay: false }),
      w,
      h,
    );
    state.labLoading = false;
    updateLabOutputsOnly();
    ensureEngineProcessed(scene, w, h, { onUpdate: updateLabOutputsOnly });
  } catch (err) {
    if (myToken !== loadToken) return;
    state.labLoading = false;
    state.labError = err.message || "Failed to load scene.";
    const box = document.getElementById("lab-stage-wrap");
    if (box) box.innerHTML = `<div style="padding:36px;color:#f8fafc;text-align:center;">${esc(state.labError)}</div>`;
  }
}
