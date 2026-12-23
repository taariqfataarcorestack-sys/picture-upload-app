/**
 * Optics Lab — Blueprint Architecture Calculator & Spec Exporter
 *
 * All scores and hardware deltas are illustrative engineering indices derived
 * from architectural tradeoffs — not proprietary Apple internal benchmarks.
 */

import {
  ARCHITECTURE_UPGRADES,
  PIPELINE_PHASES,
  PIPELINE_STAGES,
} from "../data/pipelineData.js";

export const RADAR_AXES = [
  { key: "naturalTexture", label: "Natural Texture" },
  { key: "highlightRolloff", label: "Highlight Roll-off" },
  { key: "dynamicRange", label: "Dynamic Range" },
  { key: "haloControl", label: "Halo Control" },
  { key: "colorFidelity", label: "Color Fidelity" },
  { key: "openness", label: "Format Openness" },
];

export const STOCK_BASELINE = {
  naturalTexture: 58,
  highlightRolloff: 54,
  dynamicRange: 72,
  haloControl: 50,
  colorFidelity: 64,
  openness: 46,
  latencyMs: 416,
  ramMb: 1280,
  batteryPct: 100,
  fileSizeMb: 2.8,
};

export const RECOMMENDED_UPGRADE_IDS = ARCHITECTURE_UPGRADES
  .filter((u) => u.defaultEnabled)
  .map((u) => u.id);

function clampScore(v) {
  return Math.max(0, Math.min(100, Math.round(v)));
}

/**
 * Calculates combined quality radar indices and hardware budgets for the given enabled upgrade IDs.
 */
export function calculateBlueprint(enabledIds = []) {
  const idSet = new Set(enabledIds);
  const activeUpgrades = ARCHITECTURE_UPGRADES.filter((u) => idSet.has(u.id));

  const totals = {
    naturalTexture: STOCK_BASELINE.naturalTexture,
    highlightRolloff: STOCK_BASELINE.highlightRolloff,
    dynamicRange: STOCK_BASELINE.dynamicRange,
    haloControl: STOCK_BASELINE.haloControl,
    colorFidelity: STOCK_BASELINE.colorFidelity,
    openness: STOCK_BASELINE.openness,
    latencyMs: STOCK_BASELINE.latencyMs,
    ramMb: STOCK_BASELINE.ramMb,
    batteryPct: STOCK_BASELINE.batteryPct,
    fileSizeMb: STOCK_BASELINE.fileSizeMb,
  };

  for (const upg of activeUpgrades) {
    const d = upg.deltas;
    totals.naturalTexture += d.naturalTexture;
    totals.highlightRolloff += d.highlightRolloff;
    totals.dynamicRange += d.dynamicRange;
    totals.haloControl += d.haloControl;
    totals.colorFidelity += d.colorFidelity;
    totals.openness += d.openness;
    totals.latencyMs += d.latencyMs;
    totals.ramMb += d.ramMb;
    totals.batteryPct += d.batteryPct;
    totals.fileSizeMb += d.fileSizeMb;
  }

  // Gentle saturation curve keeps the recommended 9-upgrade polygon distinct (non-flat)
  const scaleIndex = (raw, base) => {
    const delta = raw - base;
    if (delta <= 0) return clampScore(raw);
    return clampScore(base + Math.round(delta * 0.84));
  };

  const scores = {
    naturalTexture: scaleIndex(totals.naturalTexture, STOCK_BASELINE.naturalTexture),
    highlightRolloff: scaleIndex(totals.highlightRolloff, STOCK_BASELINE.highlightRolloff),
    dynamicRange: scaleIndex(totals.dynamicRange, STOCK_BASELINE.dynamicRange),
    haloControl: scaleIndex(totals.haloControl, STOCK_BASELINE.haloControl),
    colorFidelity: scaleIndex(totals.colorFidelity, STOCK_BASELINE.colorFidelity),
    openness: clampScore(totals.openness),
  };

  const budget = {
    latencyMs: Math.max(60, Math.round(totals.latencyMs)),
    ramMb: Math.max(200, Math.round(totals.ramMb)),
    batteryDeltaPct: Math.round(totals.batteryPct - STOCK_BASELINE.batteryPct),
    fileSizeMb: Math.max(1.2, Math.round(totals.fileSizeMb * 10) / 10),
  };

  const deltas = {
    naturalTexture: scores.naturalTexture - STOCK_BASELINE.naturalTexture,
    highlightRolloff: scores.highlightRolloff - STOCK_BASELINE.highlightRolloff,
    dynamicRange: scores.dynamicRange - STOCK_BASELINE.dynamicRange,
    haloControl: scores.haloControl - STOCK_BASELINE.haloControl,
    colorFidelity: scores.colorFidelity - STOCK_BASELINE.colorFidelity,
    openness: scores.openness - STOCK_BASELINE.openness,
    latencyMs: budget.latencyMs - STOCK_BASELINE.latencyMs,
    ramMb: budget.ramMb - STOCK_BASELINE.ramMb,
    batteryDeltaPct: budget.batteryDeltaPct,
    fileSizeMb: Math.round((budget.fileSizeMb - STOCK_BASELINE.fileSizeMb) * 10) / 10,
  };

  // Map which upgrades touch each of the 14 stages
  const stageTrace = PIPELINE_STAGES.map((stage) => {
    const applied = activeUpgrades.filter((u) => u.linkedStageIds.includes(stage.id));
    return {
      stageId: stage.id,
      index: stage.index,
      name: stage.name,
      hardwareBlock: stage.hardwareBlock,
      status: applied.length > 0 ? "upgraded" : "stock",
      upgrades: applied.map((u) => ({ id: u.id, title: u.title, reference: u.reference })),
    };
  });

  return {
    enabledIds: Array.from(idSet),
    activeUpgrades,
    baseline: STOCK_BASELINE,
    scores,
    budget,
    deltas,
    stageTrace,
  };
}

/**
 * Generates structured JSON engineering spec exporting all 14 stages and enabled upgrades.
 */
export function buildSpecJson(enabledIds = []) {
  const result = calculateBlueprint(enabledIds);
  const spec = {
    title: "Optics Lab — Custom Computational Photography Pipeline Specification",
    disclaimer:
      "Illustrative engineering estimates derived from public optical/ISP literature and standards — not proprietary Apple internal benchmarks.",
    generatedAt: new Date().toISOString(),
    summary: {
      activeUpgradeCount: result.activeUpgrades.length,
      totalUpgradeOptions: ARCHITECTURE_UPGRADES.length,
      qualityIndices: result.scores,
      baselineIndices: {
        naturalTexture: STOCK_BASELINE.naturalTexture,
        highlightRolloff: STOCK_BASELINE.highlightRolloff,
        dynamicRange: STOCK_BASELINE.dynamicRange,
        haloControl: STOCK_BASELINE.haloControl,
        colorFidelity: STOCK_BASELINE.colorFidelity,
        openness: STOCK_BASELINE.openness,
      },
      hardwareBudget: result.budget,
      hardwareDeltas: {
        latencyMs: result.deltas.latencyMs,
        ramMb: result.deltas.ramMb,
        batteryDeltaPct: result.deltas.batteryDeltaPct,
        fileSizeMb: result.deltas.fileSizeMb,
      },
    },
    phases: PIPELINE_PHASES.map((p) => ({
      id: p.id,
      roman: p.roman,
      title: p.title,
      domain: p.domain,
    })),
    stages: PIPELINE_STAGES.map((stage) => {
      const trace = result.stageTrace.find((t) => t.stageId === stage.id);
      return {
        index: stage.index,
        id: stage.id,
        phaseId: stage.phaseId,
        name: stage.name,
        hardwareBlock: stage.hardwareBlock,
        inputFormat: stage.inputFormat,
        outputFormat: stage.outputFormat,
        bitDepth: stage.bitDepth,
        baselineLatencyMs: stage.latencyMs,
        baselineMemoryMb: stage.memoryMb,
        mode: trace?.status ?? "stock",
        appliedUpgrades: trace?.upgrades ?? [],
        appleTradeoffs: stage.appleTradeoffs,
        recommendedChange: stage.betterApproach,
      };
    }),
  };
  return JSON.stringify(spec, null, 2);
}

/**
 * Generates a readable Markdown engineering brief exporting all 14 stages.
 */
export function buildSpecMarkdown(enabledIds = []) {
  const result = calculateBlueprint(enabledIds);
  const lines = [];
  lines.push("# Optics Lab — Custom Computational Photography Pipeline Brief");
  lines.push("");
  lines.push("> Note: Latency, DRAM, file size, and radar indices are illustrative engineering estimates derived from public computational photography literature — not proprietary Apple internal benchmarks.");
  lines.push("");
  lines.push("## Summary & Hardware Budget");
  lines.push("");
  lines.push(`- **Active Upgrades**: ${result.activeUpgrades.length} of ${ARCHITECTURE_UPGRADES.length}`);
  lines.push(`- **Estimated Latency**: ${result.budget.latencyMs} ms (${result.deltas.latencyMs >= 0 ? "+" : ""}${result.deltas.latencyMs} ms vs stock)`);
  lines.push(`- **Peak Working DRAM**: ${result.budget.ramMb} MB (${result.deltas.ramMb >= 0 ? "+" : ""}${result.deltas.ramMb} MB vs stock)`);
  lines.push(`- **Output File Size**: ${result.budget.fileSizeMb.toFixed(1)} MB (${result.deltas.fileSizeMb >= 0 ? "+" : ""}${result.deltas.fileSizeMb.toFixed(1)} MB vs stock)`);
  lines.push(`- **Relative Battery Cost**: ${result.deltas.batteryDeltaPct >= 0 ? "+" : ""}${result.deltas.batteryDeltaPct}% vs stock`);
  lines.push("");
  lines.push("## Relative Engineering Indices (0–100)");
  lines.push("");
  lines.push("| Axis | Stock iPhone | Custom Blueprint | Delta |");
  lines.push("| :--- | :---: | :---: | :---: |");
  for (const axis of RADAR_AXES) {
    const d = result.deltas[axis.key];
    lines.push(`| ${axis.label} | ${STOCK_BASELINE[axis.key]} | ${result.scores[axis.key]} | ${d >= 0 ? "+" : ""}${d} |`);
  }
  lines.push("");
  lines.push("## 14-Stage Execution Specification");
  lines.push("");
  for (const stage of PIPELINE_STAGES) {
    const trace = result.stageTrace.find((t) => t.stageId === stage.id);
    const statusLabel = trace?.status === "upgraded" ? "Upgraded" : "Stock Baseline";
    lines.push(`### ${String(stage.index).padStart(2, "0")}. ${stage.name} (${statusLabel})`);
    lines.push(`- **Silicon Block**: ${stage.hardwareBlock} · ${stage.bitDepth}`);
    lines.push(`- **I/O**: ${stage.inputFormat} -> ${stage.outputFormat}`);
    lines.push(`- **Baseline Est.**: ${stage.latencyMs} ms · ${stage.memoryMb} MB DRAM`);
    if (trace && trace.upgrades.length > 0) {
      lines.push(`- **Active Upgrades**: ${trace.upgrades.map((u) => `${u.title} (${u.reference})`).join("; ")}`);
    } else {
      lines.push(`- **Summary**: ${stage.summary}`);
    }
    lines.push("");
  }
  return lines.join("\n");
}
