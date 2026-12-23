import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  PIPELINE_STAGES,
  CAPTURE_MODE_ROUTES,
  ARCHITECTURE_UPGRADES,
} from "../data/pipelineData.js";
import {
  IPHONE_DEFAULT_PARAMS,
  PIPELINE_PRESETS,
  applyToneCurve,
  computeImageMetrics,
  processImageBuffer,
} from "./imagePipeline.js";
import {
  RECOMMENDED_UPGRADE_IDS,
  STOCK_BASELINE,
  buildSpecJson,
  buildSpecMarkdown,
  calculateBlueprint,
} from "./blueprintCalc.js";

function makeSyntheticBuffer(width, height) {
  const buf = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const grad = Math.round((x / Math.max(1, width - 1)) * 255);
      // Include a high-contrast vertical edge and extreme highlight/shadow stripes
      const edge = x > width * 0.5 ? 24 : -24;
      const v = Math.max(0, Math.min(255, grad + (y % 4 === 0 ? edge : 0)));
      buf[i] = Math.min(255, v + (x > width * 0.85 ? 20 : 0));
      buf[i + 1] = v;
      buf[i + 2] = Math.max(0, v - (x < width * 0.15 ? 20 : 0));
      buf[i + 3] = 255;
    }
  }
  return buf;
}

describe("Optics Lab dataset integrity", () => {
  it("contains 14 stages, 7 capture mode routes, and 11 architecture upgrades", () => {
    assert.equal(PIPELINE_STAGES.length, 14);
    assert.equal(CAPTURE_MODE_ROUTES.length, 7);
    assert.equal(ARCHITECTURE_UPGRADES.length, 11);
    assert.equal(RECOMMENDED_UPGRADE_IDS.length, 9);
    for (const route of CAPTURE_MODE_ROUTES) {
      for (const stage of PIPELINE_STAGES) {
        assert.ok(route.stages[stage.id], `Missing stage ${stage.id} in route ${route.id}`);
      }
    }
  });
});

describe("imagePipeline pure pixel math", () => {
  it("lifts shadows when shadowLift increases", () => {
    const low = applyToneCurve(0.15, 10, 50, false);
    const high = applyToneCurve(0.15, 80, 50, false);
    assert.ok(high > low, `Expected high shadow lift (${high}) > low (${low})`);
  });

  it("rolls off bright highlights more smoothly with high highlightRolloff", () => {
    const steep = applyToneCurve(0.95, 20, 10, false);
    const filmic = applyToneCurve(0.95, 20, 90, false);
    assert.ok(filmic < steep, `Expected filmic shoulder (${filmic}) < steep (${steep})`);
  });

  it("preserves histogram sum equality with pixel count", () => {
    const w = 48;
    const h = 36;
    const src = makeSyntheticBuffer(w, h);
    const metrics = computeImageMetrics(src, w, h, 64);
    const lumSum = metrics.lumHist.reduce((a, b) => a + b, 0);
    const rSum = metrics.rHist.reduce((a, b) => a + b, 0);
    const gSum = metrics.gHist.reduce((a, b) => a + b, 0);
    const bSum = metrics.bHist.reduce((a, b) => a + b, 0);
    assert.equal(lumSum, w * h);
    assert.equal(rSum, w * h);
    assert.equal(gSum, w * h);
    assert.equal(bSum, w * h);
  });

  it("reduces highlight clipping under Natural Filmic preset vs Stock iPhone", () => {
    const w = 64;
    const h = 48;
    const src = makeSyntheticBuffer(w, h);
    const filmicPreset = PIPELINE_PRESETS.find((p) => p.id === "natural-filmic");
    const stockBuf = processImageBuffer(src, w, h, IPHONE_DEFAULT_PARAMS);
    const filmicBuf = processImageBuffer(src, w, h, filmicPreset.params);
    const stockMetrics = computeImageMetrics(stockBuf, w, h);
    const filmicMetrics = computeImageMetrics(filmicBuf, w, h);
    assert.ok(
      filmicMetrics.clippedHighlightsPct <= stockMetrics.clippedHighlightsPct,
      `Expected filmic clipping (${filmicMetrics.clippedHighlightsPct}) <= stock (${stockMetrics.clippedHighlightsPct})`,
    );
  });
});

describe("blueprintCalc & exporters", () => {
  it("matches STOCK_BASELINE when no upgrades are enabled", () => {
    const res = calculateBlueprint([]);
    assert.equal(res.scores.naturalTexture, STOCK_BASELINE.naturalTexture);
    assert.equal(res.scores.highlightRolloff, STOCK_BASELINE.highlightRolloff);
    assert.equal(res.budget.latencyMs, STOCK_BASELINE.latencyMs);
    assert.equal(res.budget.ramMb, STOCK_BASELINE.ramMb);
  });

  it("improves quality scores for recommended 9-upgrade blueprint", () => {
    const res = calculateBlueprint(RECOMMENDED_UPGRADE_IDS);
    assert.ok(res.scores.naturalTexture > STOCK_BASELINE.naturalTexture);
    assert.ok(res.scores.highlightRolloff > STOCK_BASELINE.highlightRolloff);
    assert.ok(res.scores.haloControl > STOCK_BASELINE.haloControl);
    assert.ok(res.scores.colorFidelity > STOCK_BASELINE.colorFidelity);
    assert.equal(res.stageTrace.length, 14);
  });

  it("exports all 14 stages in JSON and Markdown specs", () => {
    const jsonStr = buildSpecJson(RECOMMENDED_UPGRADE_IDS);
    const parsed = JSON.parse(jsonStr);
    assert.equal(parsed.stages.length, 14);
    assert.equal(parsed.summary.activeUpgradeCount, 9);

    const md = buildSpecMarkdown(RECOMMENDED_UPGRADE_IDS);
    for (const stage of PIPELINE_STAGES) {
      assert.ok(md.includes(stage.name), `Markdown missing stage ${stage.name}`);
    }
  });
});
