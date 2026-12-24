import { SAMPLE_SCENES } from "../data/pipelineData.js";
import { PIPELINE_PRESETS, processImageBuffer, FLAGSHIP_PRO_PARAMS } from "../utils/imagePipeline.js";
import { resolveSceneThumb } from "../../js/runtime.js";
import { appRoot, state, SLIDER_SPECS, esc } from "../state.js";
import { getRightLabel, getRightMetrics, ensureEngineProcessed, applyZebra } from "./labEngine.js";
import {
  getActiveScene,
  buildHistogramSvg,
  buildEngineBannerHtml,
  drawSplitComposite,
  updateLabOutputsOnly,
  scheduleLabRecompute,
  buildLabMetricsRows,
  ensureSceneLoaded,
  getCachedStockBuffer,
} from "./labCanvas.js";

function switchToCustomMode() {
  if (state.labRightSource === "custom") return false;
  state.labRightSource = "custom";
  return true;
}

function buildStageHtml(activeScene) {
  const rightLabel = getRightLabel();
  const isEngineLoading = state.labRightSource === "engine" && state.engineLoadingKey === activeScene.src;
  const overlayHtml = `<div class="engine-overlay" id="lab-engine-overlay" ${isEngineLoading ? "" : "hidden"}>Processing via Picture Studio…</div>`;

  if (state.labLayout === "3up") {
    return `<div class="lab-3up-grid" id="lab-stage-wrap">
      <figure class="lab-tile">
        <div class="lab-tile-stage"><canvas id="lab-canvas-orig"></canvas></div>
        <figcaption class="lab-tile-cap">Original</figcaption>
      </figure>
      <figure class="lab-tile">
        <div class="lab-tile-stage"><canvas id="lab-canvas-stock"></canvas></div>
        <figcaption class="lab-tile-cap">Flagship Pro Ref</figcaption>
      </figure>
      <figure class="lab-tile is-accent">
        <div class="lab-tile-stage"><canvas id="lab-canvas-right"></canvas>${overlayHtml}</div>
        <figcaption class="lab-tile-cap is-accent">${esc(rightLabel)}</figcaption>
      </figure>
    </div>`;
  }

  return `<div id="lab-stage-wrap">
    <div class="canvas-stage" id="lab-canvas-stage">
      <canvas id="lab-canvas"></canvas>
      ${overlayHtml}
      <span class="canvas-badge-left">Flagship Pro Ref</span>
      <span class="canvas-badge-right">${esc(rightLabel)}</span>
    </div>
    <div class="canvas-slider-row">
      <label for="lab-split-range" style="white-space:nowrap;font-weight:500;">Split curtain</label>
      <input class="range-input" id="lab-split-range" type="range" min="0" max="100" value="${state.splitPct}" aria-label="Split curtain position">
      <span class="mono" id="lab-split-val" style="min-width:36px;text-align:right;">${Math.round(state.splitPct)}%</span>
    </div>
  </div>`;
}

export function renderLiveLabView() {
  const activeScene = getActiveScene();
  const rightLabel = getRightLabel();

  const sceneBtns = SAMPLE_SCENES.map(
    (s) => `<button type="button" class="scene-btn" data-scene-id="${esc(s.id)}" aria-pressed="${state.sceneId === s.id}">
      <img class="scene-thumb" src="${esc(resolveSceneThumb(s))}" alt="${esc(s.title)}" loading="eager" decoding="async" referrerpolicy="no-referrer">
      <span>
        <div class="scene-title">${esc(s.title)}</div>
        <div class="scene-sub">${esc(s.subtitle)}</div>
      </span>
    </button>`,
  ).join("");

  const presetBtns = PIPELINE_PRESETS.map(
    (p) => `<button type="button" class="preset-btn" data-preset-id="${esc(p.id)}" aria-pressed="${state.labRightSource === "custom" && state.activePresetId === p.id}">${esc(p.name)}</button>`,
  ).join("");

  const slidersHtml = SLIDER_SPECS.map((s) => {
    const val = state.params[s.key];
    return `<div class="slider-item">
      <div class="slider-item-head">
        <label class="slider-label" for="slider-${s.key}">${esc(s.label)}</label>
        <span class="slider-val" id="val-${s.key}">${val}${s.unit}</span>
      </div>
      <input class="range-input" id="slider-${s.key}" type="range" min="${s.min}" max="${s.max}" step="${s.step}" value="${val}" data-param-key="${s.key}" data-param-unit="${s.unit}">
    </div>`;
  }).join("");

  appRoot.innerHTML = `
    <div class="hero-block">
      <p class="kicker">Live Comparison Lab</p>
      <h1 class="page-title">Compare Original, Flagship Pro, and Picture Studio side by side.</h1>
      <p class="page-lead">
        Runs the real Picture Studio backend engine (<code>/api/enhance</code>) directly on each sample photo alongside
        a modern Flagship Pro reference (smooth roll-off, halo-clamped, natural chroma), or switch to Custom Sim.
      </p>
    </div>

    <div class="scene-strip">
      ${sceneBtns}
      <label class="upload-tile" for="lab-file-input">
        <span>Upload Photo</span>
        <span style="font-size:0.71rem;font-weight:400;color:var(--ink-muted);margin-top:2px;">Compare all 3</span>
        <input id="lab-file-input" type="file" accept="image/*" class="sr-only">
      </label>
    </div>

    <div class="lab-grid">
      <div>
        <div class="card" style="overflow:hidden;">
          <div class="canvas-toolbar">
            <div class="meta-inline">
              <strong>${esc(activeScene.title)}</strong>
              <span class="meta-sep">·</span>
              <span class="mono">640px metrics buffer</span>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button type="button" class="btn btn-sm ${state.labRightSource === "engine" ? "btn-active" : "btn-secondary"}" data-right-src="engine" aria-pressed="${state.labRightSource === "engine"}">Picture Studio</button>
              <button type="button" class="btn btn-sm ${state.labRightSource === "custom" ? "btn-active" : "btn-secondary"}" data-right-src="custom" aria-pressed="${state.labRightSource === "custom"}">Custom Sim</button>
              <button type="button" class="btn btn-sm ${state.labLayout === "3up" ? "btn-active" : "btn-secondary"}" data-layout="3up" aria-pressed="${state.labLayout === "3up"}">3-Up</button>
              <button type="button" class="btn btn-sm ${state.labLayout === "split" ? "btn-active" : "btn-secondary"}" data-layout="split" aria-pressed="${state.labLayout === "split"}">Split</button>
              <button type="button" class="btn btn-sm ${state.zebraOverlay ? "btn-active" : "btn-secondary"}" id="lab-zebra-btn" aria-pressed="${state.zebraOverlay}">Zebra</button>
              <button type="button" class="btn btn-sm ${state.zoom200 ? "btn-active" : "btn-secondary"}" id="lab-zoom-btn" aria-pressed="${state.zoom200}">200%</button>
            </div>
          </div>

          ${buildStageHtml(activeScene)}
          <div id="lab-engine-banner">${buildEngineBannerHtml(activeScene)}</div>
        </div>

        <div class="lab-lower-grid">
          <div class="card card-pad">
            <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:8px;">
              <h3 class="chart-title" style="margin:0;">Luminance histogram</h3>
              <span class="meta-inline"><span style="color:#9398A8;">--- Flagship</span><span class="meta-sep">·</span><span id="lab-hist-right-legend" style="color:#E8B84B;">— ${esc(rightLabel)}</span></span>
            </div>
            <div id="lab-histogram-box">${buildHistogramSvg(state.labStockMetrics, getRightMetrics(activeScene.src))}</div>
          </div>

          <div class="card" style="overflow:hidden;">
            <div style="padding:14px 16px 8px;">
              <h3 class="chart-title" style="margin:0;">Live pixel measurements</h3>
            </div>
            <table class="metrics-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th class="num">Flagship</th>
                  <th class="num" id="lab-metrics-right-col">${esc(rightLabel)}</th>
                  <th class="num">Delta</th>
                </tr>
              </thead>
              <tbody id="lab-metrics-tbody">${buildLabMetricsRows()}</tbody>
            </table>
          </div>
        </div>
      </div>

      <aside class="card card-pad">
        <h2 style="margin:0 0 6px;font-size:0.96rem;font-weight:700;">Custom Sim presets</h2>
        <p style="margin:0 0 10px;font-size:0.74rem;color:var(--ink-muted);">Selecting a preset or moving a slider switches comparison to the client-side simulator.</p>
        <div class="preset-row">${presetBtns}</div>

        <div style="display:flex;align-items:center;justify-content:space-between;margin:14px 0 10px;padding-top:14px;border-top:1px solid var(--border);">
          <h2 style="margin:0;font-size:0.96rem;font-weight:700;">Custom parameters</h2>
          <button type="button" class="btn btn-ghost btn-sm" id="lab-gainmap-btn" aria-pressed="${state.params.gainMapPreview}">
            Gain Map: ${state.params.gainMapPreview ? "On" : "Off"}
          </button>
        </div>

        <div class="slider-list">${slidersHtml}</div>
      </aside>
    </div>
  `;

  appRoot.querySelectorAll("[data-scene-id]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.sceneId = btn.dataset.sceneId;
      const sc = SAMPLE_SCENES.find((x) => x.id === state.sceneId);
      if (sc?.recommendedPreset) {
        const preset = PIPELINE_PRESETS.find((p) => p.id === sc.recommendedPreset);
        if (preset) {
          state.activePresetId = preset.id;
          state.params = { ...preset.params };
        }
      }
      renderLiveLabView();
    }),
  );

  appRoot.querySelectorAll("[data-right-src]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.labRightSource = btn.dataset.rightSrc;
      renderLiveLabView();
    }),
  );

  appRoot.querySelectorAll("[data-layout]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.labLayout = btn.dataset.layout;
      renderLiveLabView();
    }),
  );

  document.getElementById("lab-file-input").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (state.uploadedScene?.src?.startsWith("blob:")) URL.revokeObjectURL(state.uploadedScene.src);
    state.uploadedScene = { title: file.name, src: URL.createObjectURL(file) };
    state.sceneId = "__upload__";
    state.labRightSource = "engine";
    renderLiveLabView();
  });

  appRoot.querySelectorAll("[data-preset-id]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const preset = PIPELINE_PRESETS.find((p) => p.id === btn.dataset.presetId);
      if (!preset) return;
      state.labRightSource = "custom";
      state.activePresetId = preset.id;
      state.params = { ...preset.params };
      renderLiveLabView();
    }),
  );

  document.getElementById("lab-zebra-btn").addEventListener("click", () => {
    state.zebraOverlay = !state.zebraOverlay;
    if (state.labSrcBuf) {
      const baseStock =
        getCachedStockBuffer(activeScene.src) ||
        processImageBuffer(state.labSrcBuf, state.labWidth, state.labHeight, FLAGSHIP_PRO_PARAMS, { zebraOverlay: false });
      state.labStockBuf = state.zebraOverlay ? applyZebra(baseStock, state.labWidth, state.labHeight) : baseStock;
    }
    const btn = document.getElementById("lab-zebra-btn");
    btn.setAttribute("aria-pressed", String(state.zebraOverlay));
    btn.classList.toggle("btn-active", state.zebraOverlay);
    btn.classList.toggle("btn-secondary", !state.zebraOverlay);
    updateLabOutputsOnly();
  });

  document.getElementById("lab-zoom-btn").addEventListener("click", () => {
    state.zoom200 = !state.zoom200;
    const btn = document.getElementById("lab-zoom-btn");
    btn.setAttribute("aria-pressed", String(state.zoom200));
    btn.classList.toggle("btn-active", state.zoom200);
    btn.classList.toggle("btn-secondary", !state.zoom200);
    drawSplitComposite();
  });

  document.getElementById("lab-gainmap-btn").addEventListener("click", () => {
    state.params.gainMapPreview = !state.params.gainMapPreview;
    state.activePresetId = null;
    if (switchToCustomMode()) { renderLiveLabView(); return; }
    const btn = document.getElementById("lab-gainmap-btn");
    btn.setAttribute("aria-pressed", String(state.params.gainMapPreview));
    btn.textContent = `Gain Map: ${state.params.gainMapPreview ? "On" : "Off"}`;
    scheduleLabRecompute();
  });

  appRoot.querySelectorAll("[data-param-key]").forEach((inputEl) =>
    inputEl.addEventListener("input", () => {
      const key = inputEl.dataset.paramKey;
      const unit = inputEl.dataset.paramUnit || "";
      state.params[key] = Number(inputEl.value);
      state.activePresetId = null;
      const switched = switchToCustomMode();
      const valSpan = document.getElementById(`val-${key}`);
      if (valSpan) valSpan.textContent = `${inputEl.value}${unit}`;
      if (switched) renderLiveLabView();
      else scheduleLabRecompute();
    }),
  );

  const retryBtn = document.getElementById("lab-engine-retry");
  if (retryBtn) {
    retryBtn.addEventListener("click", () => ensureEngineProcessed(activeScene, state.labWidth, state.labHeight, { force: true, onUpdate: updateLabOutputsOnly }));
  }

  if (state.labLayout === "split") {
    const splitRange = document.getElementById("lab-split-range");
    const splitVal = document.getElementById("lab-split-val");
    const stageEl = document.getElementById("lab-canvas-stage");
    let dragging = false;
    const setPct = (pct) => {
      state.splitPct = pct;
      splitRange.value = String(Math.round(pct));
      splitVal.textContent = `${Math.round(pct)}%`;
      drawSplitComposite();
    };
    splitRange.addEventListener("input", () => setPct(Number(splitRange.value)));
    stageEl.addEventListener("pointerdown", (e) => { dragging = true; stageEl.setPointerCapture(e.pointerId); const r = stageEl.getBoundingClientRect(); setPct(Math.max(0, Math.min(100, ((e.clientX - r.left) / Math.max(1, r.width)) * 100))); });
    stageEl.addEventListener("pointermove", (e) => { if (!dragging) return; const r = stageEl.getBoundingClientRect(); setPct(Math.max(0, Math.min(100, ((e.clientX - r.left) / Math.max(1, r.width)) * 100))); });
    stageEl.addEventListener("pointerup", () => { dragging = false; });
    stageEl.addEventListener("pointercancel", () => { dragging = false; });
  }

  ensureSceneLoaded();
}
