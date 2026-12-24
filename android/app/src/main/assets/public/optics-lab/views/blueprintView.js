import { ARCHITECTURE_UPGRADES } from "../data/pipelineData.js";
import {
  RADAR_AXES,
  STOCK_BASELINE,
  RECOMMENDED_UPGRADE_IDS,
  calculateBlueprint,
} from "../utils/blueprintCalc.js";
import { appRoot, state, UPGRADE_CATEGORIES, esc, fmtSigned } from "../state.js";
import { openExportModal } from "./exportModal.js";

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

export function renderBlueprintView() {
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
