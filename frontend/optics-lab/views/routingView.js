import { PIPELINE_STAGES, CAPTURE_MODE_ROUTES } from "../data/pipelineData.js";
import { appRoot, state, esc, navigate } from "../state.js";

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

export function renderModeRoutingView() {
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
