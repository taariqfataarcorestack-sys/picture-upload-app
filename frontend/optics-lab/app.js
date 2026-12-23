import {
  ARCHITECTURE_UPGRADES,
  CAPTURE_MODE_ROUTES,
  PIPELINE_PHASES,
  PIPELINE_STAGES,
  SAMPLE_SCENES,
  SILICON_BLOCKS,
} from "./data/pipelineData.js";
import {
  IPHONE_DEFAULT_PARAMS,
  PIPELINE_PRESETS,
  computeImageMetrics,
  processImageBuffer,
} from "./utils/imagePipeline.js";
import {
  RADAR_AXES,
  RECOMMENDED_UPGRADE_IDS,
  STOCK_BASELINE,
  buildSpecJson,
  buildSpecMarkdown,
  calculateBlueprint,
} from "./utils/blueprintCalc.js";

const ROUTE_TO_VIEW = new Map([
  ["/optics-lab", "pipeline"],
  ["/optics-lab/", "pipeline"],
  ["/optics-lab/pipeline", "pipeline"],
  ["/optics-lab/routing", "routing"],
  ["/optics-lab/lab", "lab"],
  ["/optics-lab/blueprint", "blueprint"],
]);

const VIEW_TO_ROUTE = {
  pipeline: "/optics-lab/pipeline",
  routing: "/optics-lab/routing",
  lab: "/optics-lab/lab",
  blueprint: "/optics-lab/blueprint",
};

const SLIDER_SPECS = [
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

const UPGRADE_CATEGORIES = ["Capture & Raw", "Fusion & Denoise", "Tone & Color", "Output & UX"];

const appRoot = document.getElementById("app-root");
const exportDialog = document.getElementById("export-dialog");
const exportPreview = document.getElementById("export-preview");
const exportBtn = document.getElementById("export-spec-btn");
const exportCloseBtn = document.getElementById("export-close-btn");
const exportFmtMd = document.getElementById("export-fmt-md");
const exportFmtJson = document.getElementById("export-fmt-json");
const exportCopyBtn = document.getElementById("export-copy-btn");
const exportDownloadBtn = document.getElementById("export-download-btn");

const state = {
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
};

let pendingLabRaf = null;
let loadToken = 0;

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtSigned(num, suffix = "") {
  if (num > 0) return `+${num}${suffix}`;
  return `${num}${suffix}`;
}

function syncNavTabs() {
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

function navigate(view, { push = true } = {}) {
  if (!VIEW_TO_ROUTE[view]) return;
  state.view = view;
  if (push && window.location.pathname !== VIEW_TO_ROUTE[view]) {
    window.history.pushState({ view }, "", VIEW_TO_ROUTE[view]);
  }
  syncNavTabs();
  renderCurrentView();
  window.scrollTo({ top: 0, behavior: "auto" });
}

/* -------------------------------------------------------------------------- */
/* View 1: Pipeline Flow                                                      */
/* -------------------------------------------------------------------------- */

function buildLatencyChartSvg() {
  const w = 780;
  const h = 230;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 64;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxLat = 120;
  const barStep = plotW / PIPELINE_STAGES.length;
  const barW = Math.max(18, barStep * 0.64);

  const gridTicks = [0, 30, 60, 90, 120];
  const gridLines = gridTicks
    .map((tick) => {
      const y = padT + plotH - (tick / maxLat) * plotH;
      return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(255,255,255,0.08)" stroke-width="1" />
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#9398A8">${tick}</text>`;
    })
    .join("");

  const bars = PIPELINE_STAGES.map((stage, i) => {
    const x = padL + i * barStep + (barStep - barW) * 0.5;
    const bh = Math.max(2, (stage.latencyMs / maxLat) * plotH);
    const y = padT + plotH - bh;
    const isSel = stage.id === state.selectedStageId;
    const isDim = state.blockFilter !== "All" && stage.hardwareBlock !== state.blockFilter;
    const fill = isSel ? "#E8B84B" : isDim ? "#252936" : "#4A5268";
    const cx = x + barW / 2;
    return `<g data-pick-stage="${esc(stage.id)}" style="cursor:pointer;">
      <rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="3" fill="${fill}" />
      <text x="${cx}" y="${y - 4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="${isSel ? "#E8B84B" : "#9398A8"}">${stage.latencyMs}</text>
      <text x="${cx}" y="${padT + plotH + 14}" text-anchor="end" transform="rotate(-32 ${cx} ${padT + plotH + 14})" font-family="DM Sans, sans-serif" font-size="10" fill="${isSel ? "#F4F5F7" : "#9398A8"}" font-weight="${isSel ? "600" : "400"}">${String(stage.index).padStart(2, "0")}. ${esc(stage.shortName)}</text>
    </g>`;
  }).join("");

  return `<svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Estimated latency in milliseconds across all 14 pipeline stages">
    ${gridLines}
    ${bars}
    <text x="${padL}" y="12" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#9398A8">ms (est.)</text>
  </svg>`;
}

function renderPipelineFlowView() {
  const totalLatency = PIPELINE_STAGES.reduce((acc, s) => acc + s.latencyMs, 0);
  const selectedStage =
    PIPELINE_STAGES.find((s) => s.id === state.selectedStageId) || PIPELINE_STAGES[0];
  const selIdx = PIPELINE_STAGES.findIndex((s) => s.id === selectedStage.id);
  const prevStage = selIdx > 0 ? PIPELINE_STAGES[selIdx - 1] : null;
  const nextStage = selIdx < PIPELINE_STAGES.length - 1 ? PIPELINE_STAGES[selIdx + 1] : null;
  const linkedUpgrade = selectedStage.linkedUpgradeId
    ? ARCHITECTURE_UPGRADES.find((u) => u.id === selectedStage.linkedUpgradeId)
    : null;
  const upgradeActive = linkedUpgrade ? state.enabledUpgradeIds.has(linkedUpgrade.id) : false;

  const filterButtons = ["All", ...SILICON_BLOCKS]
    .map(
      (block) => `<button type="button" class="filter-btn" data-block-filter="${esc(block)}" aria-pressed="${state.blockFilter === block}">${esc(block)}</button>`,
    )
    .join("");

  const phasesHtml = PIPELINE_PHASES.map((phase) => {
    const stages = PIPELINE_STAGES.filter((s) => {
      if (s.phaseId !== phase.id) return false;
      if (state.blockFilter !== "All" && s.hardwareBlock !== state.blockFilter) return false;
      return true;
    });
    if (stages.length === 0) return "";
    const rows = stages
      .map((s) => {
        const active = s.id === selectedStage.id;
        return `<button type="button" class="stage-row ${active ? "is-selected" : ""}" data-pick-stage="${esc(s.id)}">
          <span class="stage-num">${String(s.index).padStart(2, "0")}</span>
          <span>
            <span class="stage-name">${esc(s.name)}</span>
            <span class="stage-sub">${esc(s.hardwareBlock)} · ${esc(s.bitDepth)}</span>
          </span>
          <span class="stage-metrics">
            <span>${s.latencyMs} ms</span>
            <span class="stage-mem">${s.memoryMb} MB</span>
          </span>
        </button>`;
      })
      .join("");

    return `<section class="phase-group">
      <div class="phase-header">
        <h2 class="phase-title">Phase ${esc(phase.roman)} — ${esc(phase.title)}</h2>
        <span class="phase-domain">${esc(phase.domain)}</span>
      </div>
      <p class="phase-desc">${esc(phase.description)}</p>
      <div class="stage-list">${rows}</div>
    </section>`;
  }).join("");

  appRoot.innerHTML = `
    <div class="hero-block">
      <p class="kicker">Computational Photography Architecture</p>
      <h1 class="page-title">Dissecting the iPhone camera pipeline, stage by stage.</h1>
      <p class="page-lead">
        Inspect every hardware and neural step from Zero-Shutter-Lag sensor buffering through the Photonic Engine,
        Deep Fusion, Smart HDR 5, Photographic Styles, and ISO 21496-1 gain-map encoding — then test pixel math live
        and architect a cleaner pipeline.
      </p>
      <div class="hero-actions">
        <button class="btn btn-primary" type="button" data-goto="lab">Open Live Lab</button>
        <button class="btn btn-secondary" type="button" data-goto="blueprint">View Blueprint (${state.enabledUpgradeIds.size}/11 upgrades)</button>
        <button class="btn btn-ghost" type="button" data-goto="routing">Compare Mode Routing</button>
      </div>
      <p class="estimate-note">Note: Latency (ms), DRAM buffer (MB), file size (MB), and quality indices are illustrative engineering estimates derived from public documentation and imaging standards — not proprietary Apple internal benchmarks.</p>
    </div>

    <div class="kpi-strip">
      <div class="kpi-cell">
        <div class="kpi-label">Pipeline Stages</div>
        <div class="kpi-value">14<span class="kpi-unit">stages</span></div>
        <div class="kpi-sub">Across 4 processing phases</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Est. 24MP Standard Latency</div>
        <div class="kpi-value">${totalLatency}<span class="kpi-unit">ms</span></div>
        <div class="kpi-sub">Stage sum (pipelined overlap lowers wall-clock)</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Peak Working DRAM</div>
        <div class="kpi-value">1,280<span class="kpi-unit">MB</span></div>
        <div class="kpi-sub">Concurrent unified memory burst + ANE</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Active Blueprint Upgrades</div>
        <div class="kpi-value">${state.enabledUpgradeIds.size}<span class="kpi-unit">/ ${ARCHITECTURE_UPGRADES.length}</span></div>
        <div class="kpi-sub">Syncs live with Export Spec</div>
      </div>
    </div>

    <div class="filter-bar" role="group" aria-label="Filter stages by silicon block">
      ${filterButtons}
    </div>

    <div class="flow-grid">
      <div>
        ${phasesHtml || `<div class="card card-pad">No stages match the selected silicon block filter.</div>`}
        <div class="card chart-card">
          <h3 class="chart-title">Stage-by-stage estimated latency budget</h3>
          <p class="chart-sub">Illustrative single-capture compute cost per stage (ms). Click any bar to inspect that stage.</p>
          ${buildLatencyChartSvg()}
        </div>
      </div>

      <aside class="card inspector" aria-label="Selected stage inspector">
        <div class="inspector-head">
          <div class="meta-inline">
            <span class="mono">Stage ${String(selectedStage.index).padStart(2, "0")} of 14</span>
            <span class="meta-sep" aria-hidden="true">·</span>
            <span>${esc(selectedStage.hardwareBlock)}</span>
            <span class="meta-sep" aria-hidden="true">·</span>
            <span class="mono">${selectedStage.latencyMs} ms / ${selectedStage.memoryMb} MB</span>
          </div>
          <h2 class="inspector-title">${esc(selectedStage.name)}</h2>
          <p style="margin:0;font-size:0.86rem;color:var(--ink-secondary);">${esc(selectedStage.summary)}</p>
        </div>

        <div class="inspector-body">
          <div class="inspector-io">
            <div>
              <div class="io-label">Input format</div>
              <div class="io-value">${esc(selectedStage.inputFormat)}</div>
            </div>
            <div>
              <div class="io-label">Output format</div>
              <div class="io-value">${esc(selectedStage.outputFormat)}</div>
            </div>
          </div>

          <div class="inspector-section">
            <h3 class="inspector-h">Mechanism</h3>
            <ul class="inspector-list">
              ${selectedStage.mechanism.map((m) => `<li>${esc(m)}</li>`).join("")}
            </ul>
          </div>

          <div class="inspector-section">
            <h3 class="inspector-h inspector-h-warn">Known iOS tradeoffs &amp; failure modes</h3>
            <ul class="inspector-list">
              ${selectedStage.appleTradeoffs.map((t) => `<li>${esc(t)}</li>`).join("")}
            </ul>
          </div>

          <div class="inspector-section">
            <div class="better-box">
              <div class="io-label" style="color:var(--accent-hover);font-weight:600;">How to build it better</div>
              <h4 class="better-title">${esc(selectedStage.betterApproach.title)}</h4>
              <p class="better-detail">${esc(selectedStage.betterApproach.detail)}</p>
              <div class="better-meta">
                <strong>Expected gain:</strong> ${esc(selectedStage.betterApproach.expectedGain)}<br>
                <strong>Cost:</strong> ${esc(selectedStage.betterApproach.cost)}
              </div>
              ${
                linkedUpgrade
                  ? `<button type="button" class="btn btn-sm ${upgradeActive ? "btn-active" : "btn-primary"}" data-toggle-upgrade="${esc(linkedUpgrade.id)}">
                      ${upgradeActive ? "In Blueprint (Click to Remove)" : "Add Upgrade to Blueprint"}
                    </button>`
                  : ""
              }
            </div>
          </div>
        </div>

        <div class="inspector-nav">
          <button type="button" class="btn btn-secondary btn-sm" ${prevStage ? `data-pick-stage="${esc(prevStage.id)}"` : "disabled"}>
            ${prevStage ? `← ${esc(prevStage.shortName)}` : "← Start"}
          </button>
          <button type="button" class="btn btn-secondary btn-sm" ${nextStage ? `data-pick-stage="${esc(nextStage.id)}"` : "disabled"}>
            ${nextStage ? `${esc(nextStage.shortName)} →` : "End →"}
          </button>
        </div>
      </aside>
    </div>
  `;

  appRoot.querySelectorAll("[data-goto]").forEach((btn) =>
    btn.addEventListener("click", () => navigate(btn.dataset.goto)),
  );
  appRoot.querySelectorAll("[data-block-filter]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.blockFilter = btn.dataset.blockFilter;
      renderPipelineFlowView();
    }),
  );
  appRoot.querySelectorAll("[data-pick-stage]").forEach((el) =>
    el.addEventListener("click", () => {
      state.selectedStageId = el.dataset.pickStage;
      renderPipelineFlowView();
    }),
  );
  appRoot.querySelectorAll("[data-toggle-upgrade]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const id = btn.dataset.toggleUpgrade;
      if (state.enabledUpgradeIds.has(id)) state.enabledUpgradeIds.delete(id);
      else state.enabledUpgradeIds.add(id);
      renderPipelineFlowView();
    }),
  );
}

/* -------------------------------------------------------------------------- */
/* View 2: Mode Routing                                                       */
/* -------------------------------------------------------------------------- */

function statusDisplay(status) {
  switch (status) {
    case "executed":
      return { glyph: "● Executed", cls: "status-exec" };
    case "modified":
      return { glyph: "◆ Modified", cls: "status-mod" };
    case "metadata":
      return { glyph: "◎ Metadata", cls: "status-meta" };
    default:
      return { glyph: "— Bypassed", cls: "status-bypass" };
  }
}

function buildModeLatencyChartSvg() {
  const w = 960;
  const h = 230;
  const padL = 160;
  const padR = 64;
  const padT = 14;
  const padB = 26;
  const plotW = w - padL - padR;
  const rowH = (h - padT - padB) / CAPTURE_MODE_ROUTES.length;
  const maxMs = Math.max(...CAPTURE_MODE_ROUTES.map((r) => r.totalLatencyMs));

  const ticks = [0, 500, 1000, 1500, 2000, 2500];
  const grid = ticks
    .filter((t) => t <= maxMs + 100)
    .map((t) => {
      const x = padL + (t / maxMs) * plotW;
      return `<line x1="${x}" y1="${padT}" x2="${x}" y2="${h - padB}" stroke="rgba(255,255,255,0.08)" stroke-width="1" />
        <text x="${x}" y="${h - 8}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#9398A8">${t} ms</text>`;
    })
    .join("");

  const bars = CAPTURE_MODE_ROUTES.map((mode, idx) => {
    const y = padT + idx * rowH + 5;
    const bh = Math.max(12, rowH - 10);
    const bw = Math.max(4, (mode.totalLatencyMs / maxMs) * plotW);
    const isA = mode.id === state.routeAId;
    const isB = mode.id === state.routeBId;
    const fill = isA ? "#E8B84B" : isB ? "#5E9CE6" : "#4A5268";
    return `<g>
      <text x="${padL - 10}" y="${y + bh * 0.68}" text-anchor="end" font-family="DM Sans, sans-serif" font-size="11.5" font-weight="${isA || isB ? "600" : "400"}" fill="${isA || isB ? "#F4F5F7" : "#C5C9D6"}">${esc(mode.shortName)}</text>
      <rect x="${padL}" y="${y}" width="${bw}" height="${bh}" rx="3" fill="${fill}" />
      <text x="${padL + bw + 8}" y="${y + bh * 0.68}" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#C5C9D6">${mode.totalLatencyMs} ms</text>
    </g>`;
  }).join("");

  return `<svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Linear-scale estimated total latency across all 7 capture modes">
    ${grid}
    ${bars}
  </svg>`;
}

function renderModeRoutingView() {
  const modeA = CAPTURE_MODE_ROUTES.find((m) => m.id === state.routeAId) || CAPTURE_MODE_ROUTES[0];
  const modeB = CAPTURE_MODE_ROUTES.find((m) => m.id === state.routeBId) || CAPTURE_MODE_ROUTES[6];

  const options = (selectedId) =>
    CAPTURE_MODE_ROUTES.map(
      (m) => `<option value="${esc(m.id)}" ${m.id === selectedId ? "selected" : ""}>${esc(m.name)}</option>`,
    ).join("");

  const renderModeCard = (mode, badge, color) => `
    <div class="card mode-card">
      <div class="meta-inline" style="margin-bottom:4px;">
        <span style="font-weight:700;color:${color};">${esc(badge)}</span>
        <span class="meta-sep" aria-hidden="true">·</span>
        <span class="mono">${esc(mode.outputSpec)}</span>
      </div>
      <h2 class="mode-card-title">${esc(mode.name)}</h2>
      <div class="mode-metrics-row">
        <div>
          <div class="mode-metric-val">${mode.totalLatencyMs} ms</div>
          <div class="mode-metric-lbl">Est. latency</div>
        </div>
        <div>
          <div class="mode-metric-val">${mode.peakRamMb} MB</div>
          <div class="mode-metric-lbl">Peak DRAM</div>
        </div>
        <div>
          <div class="mode-metric-val">${mode.fileSizeMb.toFixed(1)} MB</div>
          <div class="mode-metric-lbl">File size</div>
        </div>
      </div>
      <p class="mode-detail-line"><strong>Frame budget:</strong> ${esc(mode.frameBudget)} · <strong>DR:</strong> ${esc(mode.dynamicRangeStops)}</p>
      <p class="mode-detail-line"><strong>Philosophy:</strong> ${esc(mode.philosophy)}</p>
      <p class="mode-detail-line"><strong>Best for:</strong> ${esc(mode.bestFor)}</p>
      <p class="mode-detail-line"><strong>Weakness:</strong> ${esc(mode.weakness)}</p>
    </div>
  `;

  const matrixHeaders = CAPTURE_MODE_ROUTES.map((m) => {
    const cls = m.id === modeA.id ? "is-col-a" : m.id === modeB.id ? "is-col-b" : "";
    return `<th class="${cls}">${esc(m.shortName)}</th>`;
  }).join("");

  const matrixRows = PIPELINE_STAGES.map((stage) => {
    const cells = CAPTURE_MODE_ROUTES.map((m) => {
      const info = m.stages[stage.id];
      const disp = statusDisplay(info.status);
      return `<td>
        <span class="${disp.cls}">${disp.glyph}</span>
        <span class="status-note">${esc(info.note)}</span>
      </td>`;
    }).join("");
    return `<tr>
      <th style="min-width:190px;white-space:normal;">
        <span class="mono" style="color:var(--ink-muted);margin-right:6px;">${String(stage.index).padStart(2, "0")}</span>
        ${esc(stage.shortName)}
      </th>
      ${cells}
    </tr>`;
  }).join("");

  appRoot.innerHTML = `
    <div class="hero-block">
      <p class="kicker">Capture Mode Execution Matrix</p>
      <h1 class="page-title">Compare how seven camera modes route the same 14 stages.</h1>
      <p class="page-lead">
        Pick any two capture modes to inspect their frame budgets, memory tradeoffs, output containers,
        and stage-by-stage bypass or metadata behavior side by side.
      </p>
    </div>

    <div class="compare-controls">
      <div class="select-group">
        <label for="mode-select-a">Mode A (Sky highlight)</label>
        <select id="mode-select-a" class="select-input">${options(modeA.id)}</select>
      </div>
      <div class="select-group">
        <label for="mode-select-b">Mode B (Amber highlight)</label>
        <select id="mode-select-b" class="select-input">${options(modeB.id)}</select>
      </div>
    </div>

    <div class="mode-compare-grid">
      ${renderModeCard(modeA, "Mode A", "#E8B84B")}
      ${renderModeCard(modeB, "Mode B", "#5E9CE6")}
    </div>

    <div class="card card-pad" style="margin-bottom:24px;">
      <h3 class="chart-title">Linear-scale estimated total latency across all 7 modes</h3>
      <p class="chart-sub">Illustrative engineering estimates (ms). Note how Night Mode dominates due to multi-second exposure stacks.</p>
      ${buildModeLatencyChartSvg()}
    </div>

    <div style="margin-bottom:10px;display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
      <h2 style="margin:0;font-size:1.05rem;">Full 14-stage execution matrix</h2>
      <div class="meta-inline">
        <span class="status-exec">● Executed</span><span class="meta-sep">·</span>
        <span class="status-mod">◆ Modified</span><span class="meta-sep">·</span>
        <span class="status-meta">◎ Metadata</span><span class="meta-sep">·</span>
        <span class="status-bypass">— Bypassed</span>
      </div>
    </div>

    <div class="matrix-wrap">
      <table class="matrix-table">
        <thead>
          <tr>
            <th>Stage</th>
            ${matrixHeaders}
          </tr>
        </thead>
        <tbody>${matrixRows}</tbody>
      </table>
    </div>
  `;

  document.getElementById("mode-select-a").addEventListener("change", (e) => {
    state.routeAId = e.target.value;
    renderModeRoutingView();
  });
  document.getElementById("mode-select-b").addEventListener("change", (e) => {
    state.routeBId = e.target.value;
    renderModeRoutingView();
  });
}

/* -------------------------------------------------------------------------- */
/* View 3: Live Lab                                                           */
/* -------------------------------------------------------------------------- */

function getActiveScene() {
  if (state.sceneId === "__upload__" && state.uploadedScene) {
    return state.uploadedScene;
  }
  return SAMPLE_SCENES.find((s) => s.id === state.sceneId) || SAMPLE_SCENES[0];
}

function buildHistogramSvg(stockMetrics, customMetrics) {
  if (!stockMetrics || !customMetrics) {
    return `<div style="padding:28px;text-align:center;color:var(--ink-muted);font-size:0.84rem;">Histogram calculates once the sample image decodes.</div>`;
  }
  const w = 520;
  const h = 156;
  const padX = 16;
  const padT = 14;
  const padB = 24;
  const plotW = w - padX * 2;
  const plotH = h - padT - padB;
  const bins = stockMetrics.bins;
  const maxVal = Math.max(1, ...stockMetrics.lumHist, ...customMetrics.lumHist);

  const toPath = (hist) =>
    hist
      .map((v, i) => {
        const x = padX + (i / (bins - 1)) * plotW;
        const y = padT + plotH - (v / maxVal) * plotH;
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const stockPath = toPath(stockMetrics.lumHist);
  const customPath = toPath(customMetrics.lumHist);
  const customArea = `${customPath} L${(padX + plotW).toFixed(1)},${padT + plotH} L${padX},${padT + plotH} Z`;

  return `<svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Dual-curve luminance histogram comparing Stock iPhone and Custom pipeline">
    <line x1="${padX}" y1="${padT + plotH}" x2="${padX + plotW}" y2="${padT + plotH}" stroke="rgba(255,255,255,0.16)" stroke-width="1" />
    <path d="${customArea}" fill="rgba(232, 184, 75, 0.16)" />
    <path d="${stockPath}" fill="none" stroke="#9398A8" stroke-width="1.6" stroke-dasharray="4 3" />
    <path d="${customPath}" fill="none" stroke="#E8B84B" stroke-width="2" />
    <text x="${padX}" y="${h - 6}" font-family="JetBrains Mono, monospace" font-size="10" fill="#9398A8">0 (Black)</text>
    <text x="${padX + plotW / 2}" y="${h - 6}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#9398A8">128 (Mid)</text>
    <text x="${padX + plotW}" y="${h - 6}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#9398A8">255 (White)</text>
  </svg>`;
}

function drawSplitComposite() {
  const canvas = document.getElementById("lab-canvas");
  if (!canvas || !state.labStockBuf || !state.labCustomBuf) return;
  const ctx = canvas.getContext("2d");
  const w = state.labWidth;
  const h = state.labHeight;
  canvas.width = w;
  canvas.height = h;

  const offStock = document.createElement("canvas");
  offStock.width = w;
  offStock.height = h;
  offStock.getContext("2d").putImageData(new ImageData(state.labStockBuf, w, h), 0, 0);

  const offCustom = document.createElement("canvas");
  offCustom.width = w;
  offCustom.height = h;
  offCustom.getContext("2d").putImageData(new ImageData(state.labCustomBuf, w, h), 0, 0);

  const splitX = Math.round((state.splitPct / 100) * w);

  ctx.clearRect(0, 0, w, h);
  if (state.zoom200) {
    // Center 50% crop rendered to full canvas = 200% pixel inspection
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
    ctx.drawImage(offCustom, sx, sy, sw, sh, 0, 0, w, h);
    ctx.restore();
  } else {
    ctx.drawImage(offStock, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, w - splitX, h);
    ctx.clip();
    ctx.drawImage(offCustom, 0, 0);
    ctx.restore();
  }

  // Crisp split curtain line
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

function updateLabOutputsOnly() {
  if (!state.labSrcBuf) return;
  state.labCustomBuf = processImageBuffer(
    state.labSrcBuf,
    state.labWidth,
    state.labHeight,
    state.params,
    { zebraOverlay: state.zebraOverlay },
  );
  state.labCustomMetrics = computeImageMetrics(
    processImageBuffer(state.labSrcBuf, state.labWidth, state.labHeight, state.params, {
      zebraOverlay: false,
    }),
    state.labWidth,
    state.labHeight,
  );
  drawSplitComposite();

  const histBox = document.getElementById("lab-histogram-box");
  if (histBox) {
    histBox.innerHTML = buildHistogramSvg(state.labStockMetrics, state.labCustomMetrics);
  }
  const tableBody = document.getElementById("lab-metrics-tbody");
  if (tableBody) {
    tableBody.innerHTML = buildLabMetricsRows();
  }
}

function scheduleLabRecompute() {
  if (pendingLabRaf !== null) cancelAnimationFrame(pendingLabRaf);
  pendingLabRaf = requestAnimationFrame(() => {
    pendingLabRaf = null;
    updateLabOutputsOnly();
  });
}

function buildLabMetricsRows() {
  const s = state.labStockMetrics;
  const c = state.labCustomMetrics;
  if (!s || !c) {
    return `<tr><td colspan="4" style="color:var(--ink-muted);">Decoding image…</td></tr>`;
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

async function ensureSceneLoaded() {
  const scene = getActiveScene();
  if (state.labCacheKey === scene.src && state.labSrcBuf) {
    updateLabOutputsOnly();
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

    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(32, Math.round(img.naturalWidth * scale));
    const h = Math.max(32, Math.round(img.naturalHeight * scale));

    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);

    state.labCacheKey = scene.src;
    state.labWidth = w;
    state.labHeight = h;
    state.labSrcBuf = new Uint8ClampedArray(imgData.data);
    state.labStockBuf = processImageBuffer(state.labSrcBuf, w, h, IPHONE_DEFAULT_PARAMS, {
      zebraOverlay: state.zebraOverlay,
    });
    state.labStockMetrics = computeImageMetrics(
      processImageBuffer(state.labSrcBuf, w, h, IPHONE_DEFAULT_PARAMS, { zebraOverlay: false }),
      w,
      h,
    );
    state.labLoading = false;
    updateLabOutputsOnly();
  } catch (err) {
    if (myToken !== loadToken) return;
    state.labLoading = false;
    state.labError = err.message || "Failed to load scene.";
    const box = document.getElementById("lab-canvas-stage");
    if (box) {
      box.innerHTML = `<div style="padding:36px;color:#f8fafc;text-align:center;">${esc(state.labError)}</div>`;
    }
  }
}

function renderLiveLabView() {
  const activeScene = getActiveScene();

  const sceneBtns = SAMPLE_SCENES.map(
    (s) => `<button type="button" class="scene-btn" data-scene-id="${esc(s.id)}" aria-pressed="${state.sceneId === s.id}">
      <img class="scene-thumb" src="${esc(s.src)}" alt="${esc(s.title)}" referrerpolicy="no-referrer">
      <span>
        <div class="scene-title">${esc(s.title)}</div>
        <div class="scene-sub">${esc(s.subtitle)}</div>
      </span>
    </button>`,
  ).join("");

  const presetBtns = PIPELINE_PRESETS.map(
    (p) => `<button type="button" class="preset-btn" data-preset-id="${esc(p.id)}" aria-pressed="${state.activePresetId === p.id}">${esc(p.name)}</button>`,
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
      <p class="kicker">Live Pixel-Math Simulator</p>
      <h1 class="page-title">Compare Stock iPhone processing against your custom curve in real time.</h1>
      <p class="page-lead">
        Runs pure JavaScript pixel math (separable box blurs, tone curve, local contrast, USM ringing vs. clamp,
        monochrome grain, AgX highlight desaturation, and clipping zebra) directly on 640px canvas buffers.
      </p>
    </div>

    <div class="scene-strip">
      ${sceneBtns}
      <label class="upload-tile" for="lab-file-input">
        <span>Upload Photo</span>
        <span style="font-size:0.71rem;font-weight:400;color:var(--ink-muted);margin-top:2px;">Local only</span>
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
              <span class="mono">Max 640px preview</span>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              <button type="button" class="btn btn-sm ${state.zebraOverlay ? "btn-active" : "btn-secondary"}" id="lab-zebra-btn" aria-pressed="${state.zebraOverlay}">Clipping Zebra</button>
              <button type="button" class="btn btn-sm ${state.zoom200 ? "btn-active" : "btn-secondary"}" id="lab-zoom-btn" aria-pressed="${state.zoom200}">200% Detail</button>
            </div>
          </div>

          <div class="canvas-stage" id="lab-canvas-stage">
            <canvas id="lab-canvas"></canvas>
            <span class="canvas-badge-left">Stock iPhone Ref</span>
            <span class="canvas-badge-right">Custom Pipeline</span>
          </div>

          <div class="canvas-slider-row">
            <label for="lab-split-range" style="white-space:nowrap;font-weight:500;">Split curtain</label>
            <input class="range-input" id="lab-split-range" type="range" min="0" max="100" value="${state.splitPct}" aria-label="Split curtain position">
            <span class="mono" id="lab-split-val" style="min-width:36px;text-align:right;">${Math.round(state.splitPct)}%</span>
          </div>
        </div>

        <div class="lab-lower-grid">
          <div class="card card-pad">
            <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:8px;">
              <h3 class="chart-title" style="margin:0;">Luminance histogram</h3>
              <span class="meta-inline"><span style="color:#9398A8;">--- Stock</span><span class="meta-sep">·</span><span style="color:#E8B84B;">— Custom</span></span>
            </div>
            <div id="lab-histogram-box">${buildHistogramSvg(state.labStockMetrics, state.labCustomMetrics)}</div>
          </div>

          <div class="card" style="overflow:hidden;">
            <div style="padding:14px 16px 8px;">
              <h3 class="chart-title" style="margin:0;">Live pixel measurements</h3>
            </div>
            <table class="metrics-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th class="num">Stock</th>
                  <th class="num">Custom</th>
                  <th class="num">Delta</th>
                </tr>
              </thead>
              <tbody id="lab-metrics-tbody">${buildLabMetricsRows()}</tbody>
            </table>
          </div>
        </div>
      </div>

      <aside class="card card-pad">
        <h2 style="margin:0 0 10px;font-size:0.96rem;font-weight:700;">Pipeline presets</h2>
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

  document.getElementById("lab-file-input").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (state.uploadedScene?.src?.startsWith("blob:")) {
      URL.revokeObjectURL(state.uploadedScene.src);
    }
    const url = URL.createObjectURL(file);
    state.uploadedScene = { title: file.name, src: url };
    state.sceneId = "__upload__";
    renderLiveLabView();
  });

  appRoot.querySelectorAll("[data-preset-id]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const preset = PIPELINE_PRESETS.find((p) => p.id === btn.dataset.presetId);
      if (!preset) return;
      state.activePresetId = preset.id;
      state.params = { ...preset.params };
      renderLiveLabView();
    }),
  );

  document.getElementById("lab-zebra-btn").addEventListener("click", () => {
    state.zebraOverlay = !state.zebraOverlay;
    if (state.labSrcBuf) {
      state.labStockBuf = processImageBuffer(
        state.labSrcBuf,
        state.labWidth,
        state.labHeight,
        IPHONE_DEFAULT_PARAMS,
        { zebraOverlay: state.zebraOverlay },
      );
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
      const valSpan = document.getElementById(`val-${key}`);
      if (valSpan) valSpan.textContent = `${inputEl.value}${unit}`;
      scheduleLabRecompute();
    }),
  );

  const splitRange = document.getElementById("lab-split-range");
  const splitVal = document.getElementById("lab-split-val");
  splitRange.addEventListener("input", () => {
    state.splitPct = Number(splitRange.value);
    splitVal.textContent = `${Math.round(state.splitPct)}%`;
    drawSplitComposite();
  });

  const stageEl = document.getElementById("lab-canvas-stage");
  let dragging = false;
  const updateFromPointer = (clientX) => {
    const rect = stageEl.getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / Math.max(1, rect.width)) * 100));
    state.splitPct = pct;
    splitRange.value = String(Math.round(pct));
    splitVal.textContent = `${Math.round(pct)}%`;
    drawSplitComposite();
  };
  stageEl.addEventListener("pointerdown", (e) => {
    dragging = true;
    stageEl.setPointerCapture(e.pointerId);
    updateFromPointer(e.clientX);
  });
  stageEl.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    updateFromPointer(e.clientX);
  });
  stageEl.addEventListener("pointerup", () => {
    dragging = false;
  });
  stageEl.addEventListener("pointercancel", () => {
    dragging = false;
  });

  ensureSceneLoaded();
}

/* -------------------------------------------------------------------------- */
/* View 4: Blueprint                                                          */
/* -------------------------------------------------------------------------- */

function buildRadarChartSvg(calc) {
  const w = 540;
  const h = 390;
  const cx = w / 2;
  const cy = h / 2 + 4;
  const radius = 128;
  const n = RADAR_AXES.length;

  const pointAt = (idx, value) => {
    const angle = -Math.PI / 2 + (idx * 2 * Math.PI) / n;
    const r = (value / 100) * radius;
    return [cx + Math.cos(angle) * r, cy + Math.sin(angle) * r];
  };

  const rings = [25, 50, 75, 100]
    .map((pct) => {
      const pts = RADAR_AXES.map((_, i) => pointAt(i, pct).map((v) => v.toFixed(1)).join(",")).join(" ");
      return `<polygon points="${pts}" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="1" />`;
    })
    .join("");

  const spokes = RADAR_AXES.map((_, i) => {
    const [x, y] = pointAt(i, 100);
    return `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="rgba(255,255,255,0.1)" stroke-width="1" />`;
  }).join("");

  const stockPts = RADAR_AXES.map((a, i) => pointAt(i, STOCK_BASELINE[a.key]).map((v) => v.toFixed(1)).join(",")).join(" ");
  const customPts = RADAR_AXES.map((a, i) => pointAt(i, calc.scores[a.key]).map((v) => v.toFixed(1)).join(",")).join(" ");

  const labels = RADAR_AXES.map((a, i) => {
    const [x, y] = pointAt(i, 118);
    let anchor = "middle";
    if (x < cx - 18) anchor = "end";
    else if (x > cx + 18) anchor = "start";
    const dy = y < cy - 60 ? -4 : y > cy + 60 ? 12 : 4;
    return `<text x="${x.toFixed(1)}" y="${(y + dy).toFixed(1)}" text-anchor="${anchor}" font-family="DM Sans, sans-serif" font-size="11.5" font-weight="600" fill="#F4F5F7">${esc(a.label)}</text>
      <text x="${x.toFixed(1)}" y="${(y + dy + 14).toFixed(1)}" text-anchor="${anchor}" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#E8B84B">${calc.scores[a.key]} (${fmtSigned(calc.deltas[a.key])})</text>`;
  }).join("");

  return `<svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="6-axis relative engineering index radar chart comparing Stock iPhone and Custom Blueprint">
    ${rings}
    ${spokes}
    <polygon points="${stockPts}" fill="rgba(147, 152, 168, 0.14)" stroke="#9398A8" stroke-width="1.8" stroke-dasharray="5 4" />
    <polygon points="${customPts}" fill="rgba(232, 184, 75, 0.18)" stroke="#E8B84B" stroke-width="2.2" />
    ${labels}
  </svg>`;
}

function renderBlueprintView() {
  const calc = calculateBlueprint(Array.from(state.enabledUpgradeIds));

  const deltaRows = RADAR_AXES.map((a) => {
    const d = calc.deltas[a.key];
    return `<tr>
      <td>${esc(a.label)}</td>
      <td class="num">${STOCK_BASELINE[a.key]}</td>
      <td class="num" style="font-weight:600;">${calc.scores[a.key]}</td>
      <td class="num ${d > 0 ? "delta-pos" : d < 0 ? "delta-neg" : ""}">${fmtSigned(d)}</td>
    </tr>`;
  }).join("");

  const traceRows = calc.stageTrace
    .map(
      (t) => `<tr>
        <td class="mono" style="color:var(--ink-muted);width:36px;">${String(t.index).padStart(2, "0")}</td>
        <td><strong>${esc(t.name)}</strong><div style="font-size:0.73rem;color:var(--ink-muted);">${esc(t.hardwareBlock)}</div></td>
        <td>
          ${
            t.status === "upgraded"
              ? `<span class="status-mod">◆ Upgraded</span><div class="status-note">${t.upgrades.map((u) => esc(u.title)).join("; ")}</div>`
              : `<span class="status-bypass">— Stock baseline</span>`
          }
        </td>
      </tr>`,
    )
    .join("");

  const categoriesHtml = UPGRADE_CATEGORIES.map((cat) => {
    const items = ARCHITECTURE_UPGRADES.filter((u) => u.category === cat);
    const rows = items
      .map((u) => {
        const checked = state.enabledUpgradeIds.has(u.id);
        return `<label class="toggle-row">
          <input type="checkbox" data-bp-toggle="${esc(u.id)}" ${checked ? "checked" : ""}>
          <div>
            <div class="upgrade-title">${esc(u.title)}</div>
            <div class="upgrade-ref">${esc(u.reference)}</div>
            <div class="upgrade-body"><strong>Solves:</strong> ${esc(u.problemSolved)}<br><strong>How:</strong> ${esc(u.solution)}</div>
            <div class="upgrade-deltas">
              Latency ${fmtSigned(u.deltas.latencyMs, "ms")} · DRAM ${fmtSigned(u.deltas.ramMb, "MB")} · Battery ${fmtSigned(u.deltas.batteryPct, "%")} · File ${fmtSigned(u.deltas.fileSizeMb, "MB")}
            </div>
          </div>
        </label>`;
      })
      .join("");
    return `<div class="upgrade-category">
      <h3 class="upgrade-cat-title">${esc(cat)}</h3>
      <div class="upgrade-list">${rows}</div>
    </div>`;
  }).join("");

  appRoot.innerHTML = `
    <div class="section-header">
      <div>
        <p class="kicker">Custom Pipeline Architect</p>
        <h1 class="page-title">Build and export a better computational pipeline.</h1>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button type="button" class="btn btn-secondary btn-sm" id="bp-recommended-btn">Recommended Set</button>
        <button type="button" class="btn btn-secondary btn-sm" id="bp-all-btn">Enable All</button>
        <button type="button" class="btn btn-secondary btn-sm" id="bp-stock-btn">Stock Baseline</button>
        <button type="button" class="btn btn-primary btn-sm" id="bp-export-btn">Export Spec</button>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi-cell">
        <div class="kpi-label">Estimated Latency</div>
        <div class="kpi-value">${calc.budget.latencyMs}<span class="kpi-unit">ms</span></div>
        <div class="kpi-sub">${fmtSigned(calc.deltas.latencyMs, " ms")} vs stock</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Peak Working DRAM</div>
        <div class="kpi-value">${calc.budget.ramMb}<span class="kpi-unit">MB</span></div>
        <div class="kpi-sub">${fmtSigned(calc.deltas.ramMb, " MB")} vs stock</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Avg. Output File Size</div>
        <div class="kpi-value">${calc.budget.fileSizeMb.toFixed(1)}<span class="kpi-unit">MB</span></div>
        <div class="kpi-sub">${fmtSigned(calc.deltas.fileSizeMb, " MB")} vs 24MP HEIF</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Relative Battery Delta</div>
        <div class="kpi-value">${fmtSigned(calc.budget.batteryDeltaPct)}<span class="kpi-unit">%</span></div>
        <div class="kpi-sub">${calc.activeUpgrades.length} of ${ARCHITECTURE_UPGRADES.length} upgrades enabled</div>
      </div>
    </div>

    <div class="blueprint-grid">
      <div class="radar-sticky">
        <div class="card card-pad" style="margin-bottom:20px;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:6px;">
            <h3 class="chart-title" style="margin:0;">Relative engineering indices</h3>
            <span class="meta-inline"><span style="color:#9398A8;">--- Stock</span><span class="meta-sep">·</span><span style="color:#E8B84B;">— Custom</span></span>
          </div>
          <p class="chart-sub">Illustrative relative indices (0–100 scale), not proprietary Apple benchmarks.</p>
          ${buildRadarChartSvg(calc)}
        </div>

        <div class="card" style="overflow:hidden;">
          <table class="metrics-table">
            <thead>
              <tr>
                <th>Axis</th>
                <th class="num">Stock</th>
                <th class="num">Custom</th>
                <th class="num">Delta</th>
              </tr>
            </thead>
            <tbody>${deltaRows}</tbody>
          </table>
        </div>
      </div>

      <div>
        ${categoriesHtml}

        <div class="card" style="overflow:hidden;margin-top:8px;">
          <div style="padding:14px 16px 8px;">
            <h3 class="chart-title" style="margin:0;">14-stage execution trace</h3>
            <p class="chart-sub" style="margin-bottom:0;">Stages upgraded by your active blueprint selection.</p>
          </div>
          <table class="metrics-table">
            <tbody>${traceRows}</tbody>
          </table>
        </div>
      </div>
    </div>
  `;

  document.getElementById("bp-recommended-btn").addEventListener("click", () => {
    state.enabledUpgradeIds = new Set(RECOMMENDED_UPGRADE_IDS);
    renderBlueprintView();
  });
  document.getElementById("bp-all-btn").addEventListener("click", () => {
    state.enabledUpgradeIds = new Set(ARCHITECTURE_UPGRADES.map((u) => u.id));
    renderBlueprintView();
  });
  document.getElementById("bp-stock-btn").addEventListener("click", () => {
    state.enabledUpgradeIds = new Set();
    renderBlueprintView();
  });
  document.getElementById("bp-export-btn").addEventListener("click", openExportModal);

  appRoot.querySelectorAll("[data-bp-toggle]").forEach((cb) =>
    cb.addEventListener("change", () => {
      const id = cb.dataset.bpToggle;
      if (cb.checked) state.enabledUpgradeIds.add(id);
      else state.enabledUpgradeIds.delete(id);
      renderBlueprintView();
    }),
  );
}

/* -------------------------------------------------------------------------- */
/* Export Modal                                                               */
/* -------------------------------------------------------------------------- */

function getExportContent() {
  const ids = Array.from(state.enabledUpgradeIds);
  return state.exportFormat === "json" ? buildSpecJson(ids) : buildSpecMarkdown(ids);
}

function updateExportModal() {
  exportFmtMd.setAttribute("aria-pressed", String(state.exportFormat === "md"));
  exportFmtJson.setAttribute("aria-pressed", String(state.exportFormat === "json"));
  exportPreview.textContent = getExportContent();
}

function openExportModal() {
  updateExportModal();
  if (!exportDialog.open) exportDialog.showModal();
}

exportBtn.addEventListener("click", openExportModal);
exportCloseBtn.addEventListener("click", () => exportDialog.close());
exportDialog.addEventListener("click", (e) => {
  if (e.target === exportDialog) exportDialog.close();
});
exportFmtMd.addEventListener("click", () => {
  state.exportFormat = "md";
  updateExportModal();
});
exportFmtJson.addEventListener("click", () => {
  state.exportFormat = "json";
  updateExportModal();
});
exportCopyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(getExportContent());
    const orig = exportCopyBtn.textContent;
    exportCopyBtn.textContent = "Copied!";
    setTimeout(() => {
      exportCopyBtn.textContent = orig;
    }, 1500);
  } catch {
    exportCopyBtn.textContent = "Copy unavailable";
  }
});
exportDownloadBtn.addEventListener("click", () => {
  const content = getExportContent();
  const isJson = state.exportFormat === "json";
  const blob = new Blob([content], { type: isJson ? "application/json" : "text/markdown" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = isJson ? "optics-lab-pipeline-spec.json" : "optics-lab-pipeline-brief.md";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
});

/* -------------------------------------------------------------------------- */
/* Router Boot                                                                */
/* -------------------------------------------------------------------------- */

function renderCurrentView() {
  switch (state.view) {
    case "routing":
      renderModeRoutingView();
      break;
    case "lab":
      renderLiveLabView();
      break;
    case "blueprint":
      renderBlueprintView();
      break;
    default:
      renderPipelineFlowView();
      break;
  }
}

document.querySelectorAll("[data-route]").forEach((el) => {
  el.addEventListener("click", (e) => {
    e.preventDefault();
    navigate(el.dataset.route);
  });
});

window.addEventListener("popstate", () => {
  state.view = ROUTE_TO_VIEW.get(window.location.pathname) || "pipeline";
  syncNavTabs();
  renderCurrentView();
});

syncNavTabs();
renderCurrentView();
