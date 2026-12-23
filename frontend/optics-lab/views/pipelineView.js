import { SILICON_BLOCKS, PIPELINE_PHASES, PIPELINE_STAGES, ARCHITECTURE_UPGRADES } from "../data/pipelineData.js";
import { appRoot, state, esc, navigate } from "../state.js";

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

export function renderPipelineFlowView() {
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
