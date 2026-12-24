import { clamp, clamp01, smoothstep } from "./color.js";
import { guidedFilterGray, boxBlur1DPass } from "./filters.js";

export const VALID_STYLES = new Set(["auto", "natural", "crisp", "portrait", "night", "vivid"]);

export const STYLE_LABELS = {
  auto: "Auto HDR",
  natural: "Natural",
  crisp: "Crisp Detail",
  portrait: "Rich Portrait",
  night: "Night Clean",
  vivid: "Vibrant Cinema",
};

/**
 * Strictly validates and clamps optional photographic style & Pro adjustment controls.
 * Defaults preserve 100% automatic zero-friction behavior.
 */
export function normalizeEnhanceOptions(raw = {}) {
  const safeRaw = raw && typeof raw === "object" ? raw : {};
  const styleKey = typeof safeRaw.style === "string" ? safeRaw.style.trim().toLowerCase() : "auto";
  const style = VALID_STYLES.has(styleKey) ? styleKey : "auto";

  const rawAdj = safeRaw.adjustments && typeof safeRaw.adjustments === "object" ? safeRaw.adjustments : {};
  const clampAdj = (v) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return 0;
    return Math.round(clamp(n, -100, 100));
  };

  const adjustments = {
    clean: clampAdj(rawAdj.clean),
    sharpness: clampAdj(rawAdj.sharpness),
    shadows: clampAdj(rawAdj.shadows),
    vibrance: clampAdj(rawAdj.vibrance),
    dehaze: clampAdj(rawAdj.dehaze),
    tone: clampAdj(rawAdj.tone),
    color: clampAdj(rawAdj.color),
    undertone: clampAdj(rawAdj.undertone),
  };

  const hasCustomAdjustments = Object.values(adjustments).some((v) => v !== 0);
  return {
    style,
    styleLabel: STYLE_LABELS[style],
    adjustments,
    hasCustomAdjustments,
  };
}

/**
 * Stage 1b: Adaptive Dark Channel Prior (DCP) atmospheric dehazing +
 * lateral chromatic aberration (purple/green fringe) suppression.
 */
export function applyDehazeAndDefringe(rgbFloat, width, height, scene, options = null) {
  const opts = options || normalizeEnhanceOptions();
  const userDehaze = opts.adjustments.dehaze / 100; // -1..1
  const pixelCount = width * height;
  let dehazeApplied = false;
  let defringedPixels = 0;

  // --- 1. Adaptive Dark Channel Prior atmospheric dehaze ---
  const isNight = scene.sceneProfile === "low_light_night" || scene.sceneProfile === "low_light_neon";
  const isHighKey = scene.sceneProfile === "high_key_daylight";
  const isHazyCandidate =
    !isNight &&
    !isHighKey &&
    scene.dynamicRange < 152 &&
    scene.p10 > 26 &&
    scene.p02 > 18 &&
    scene.p90 < 236;

  let autoHazeStrength = 0;
  if (isHazyCandidate || userDehaze > 0.01) {
    const sampleStride = Math.max(1, Math.floor(pixelCount / 40_000));
    let darkSum = 0;
    let darkLowCount = 0;
    let sampleTotal = 0;
    for (let i = 0; i < pixelCount; i += sampleStride) {
      const idx = i * 3;
      const d = Math.min(rgbFloat[idx], rgbFloat[idx + 1], rgbFloat[idx + 2]);
      darkSum += d;
      if (d < 0.08) darkLowCount++;
      sampleTotal++;
    }
    const meanDark = darkSum / Math.max(1, sampleTotal);
    const darkAnchorPct = darkLowCount / Math.max(1, sampleTotal);
    if (isHazyCandidate && meanDark > 0.17 && darkAnchorPct < 0.06) {
      autoHazeStrength = clamp((meanDark - 0.15) * 1.15, 0, 0.22);
    }
  }

  const styleDehaze = opts.style === "crisp" ? 0.12 : opts.style === "vivid" ? 0.08 : 0;
  const effectiveOmega = clamp(autoHazeStrength + styleDehaze + userDehaze * 0.65, 0, 0.76);

  if (effectiveOmega > 0.05 && width >= 16 && height >= 16) {
    const dark = new Float32Array(pixelCount);
    const lum = new Float32Array(pixelCount);
    const darkPatch = new Float32Array(pixelCount);
    const patchTmp = new Float32Array(pixelCount);

    for (let i = 0; i < pixelCount; i++) {
      const idx = i * 3;
      const r = rgbFloat[idx];
      const g = rgbFloat[idx + 1];
      const b = rgbFloat[idx + 2];
      dark[i] = Math.min(r, g, b);
      lum[i] = r * 0.2126 + g * 0.7152 + b * 0.0722;
    }

    const pr = clamp(Math.round(Math.min(width, height) / 140), 2, 4);
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        let m = 1.0;
        const x0 = Math.max(0, x - pr);
        const x1 = Math.min(width - 1, x + pr);
        for (let xx = x0; xx <= x1; xx++) {
          const v = dark[row + xx];
          if (v < m) m = v;
        }
        patchTmp[row + x] = m;
      }
    }
    for (let y = 0; y < height; y++) {
      const y0 = Math.max(0, y - pr);
      const y1 = Math.min(height - 1, y + pr);
      for (let x = 0; x < width; x++) {
        let m = 1.0;
        for (let yy = y0; yy <= y1; yy++) {
          const v = patchTmp[yy * width + x];
          if (v < m) m = v;
        }
        darkPatch[y * width + x] = m;
      }
    }

    const hist = new Uint32Array(256);
    const step = Math.max(1, Math.floor(pixelCount / 60_000));
    let count = 0;
    for (let i = 0; i < pixelCount; i += step) {
      hist[clamp(Math.round(darkPatch[i] * 255), 0, 255)]++;
      count++;
    }
    let acc = 0;
    let threshBin = 255;
    const topTarget = Math.max(1, Math.round(count * 0.005));
    for (let b = 255; b >= 0; b--) {
      acc += hist[b];
      if (acc >= topTarget) {
        threshBin = b;
        break;
      }
    }
    const darkThresh = threshBin / 255;
    let aR = 0;
    let aG = 0;
    let aB = 0;
    let aCount = 0;
    for (let i = 0; i < pixelCount; i += step) {
      if (darkPatch[i] >= darkThresh) {
        const idx = i * 3;
        aR += rgbFloat[idx];
        aG += rgbFloat[idx + 1];
        aB += rgbFloat[idx + 2];
        aCount++;
      }
    }
    const rawAr = aCount > 0 ? aR / aCount : 0.92;
    const rawAg = aCount > 0 ? aG / aCount : 0.92;
    const rawAb = aCount > 0 ? aB / aCount : 0.92;
    const aMean = clamp((rawAr + rawAg + rawAb) / 3, 0.72, 0.98);
    const atmoR = clamp(rawAr * 0.35 + aMean * 0.65, 0.72, 0.99);
    const atmoG = clamp(rawAg * 0.35 + aMean * 0.65, 0.72, 0.99);
    const atmoB = clamp(rawAb * 0.35 + aMean * 0.65, 0.72, 0.99);

    const trans = new Float32Array(pixelCount);
    const minDim = Math.min(width, height);
    for (let i = 0; i < pixelCount; i++) {
      const idx = i * 3;
      const normDark = Math.min(
        rgbFloat[idx] / atmoR,
        rgbFloat[idx + 1] / atmoG,
        rgbFloat[idx + 2] / atmoB,
      );
      trans[i] = clamp(1 - effectiveOmega * normDark, 0.38, 1.0);
    }
    const refineR = clamp(Math.round(minDim / 60), 4, 18);
    const smoothT = guidedFilterGray(trans, lum, width, height, refineR, 0.018);

    for (let i = 0; i < pixelCount; i++) {
      const idx = i * 3;
      const l = lum[i];
      const highlightGuard = 1 - smoothstep(0.80, 0.98, l) * 0.76;
      const t = clamp(1 - (1 - smoothT[i]) * highlightGuard, 0.40, 1.0);
      if (t >= 0.995) continue;
      const invT = 1 / t;
      rgbFloat[idx] = clamp01((rgbFloat[idx] - atmoR) * invT + atmoR);
      rgbFloat[idx + 1] = clamp01((rgbFloat[idx + 1] - atmoG) * invT + atmoG);
      rgbFloat[idx + 2] = clamp01((rgbFloat[idx + 2] - atmoB) * invT + atmoB);
    }
    dehazeApplied = true;
  }

  // --- 2. Lateral Chromatic Aberration (purple/magenta & green fringe) suppression ---
  const lumPlane = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    lumPlane[i] = rgbFloat[idx] * 0.2126 + rgbFloat[idx + 1] * 0.7152 + rgbFloat[idx + 2] * 0.0722;
  }
  const brightNearby = new Float32Array(pixelCount);
  boxBlur1DPass(lumPlane, brightNearby, width, height, 2);

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const p = row + x;
      const idx = p * 3;
      const r = rgbFloat[idx];
      const g = rgbFloat[idx + 1];
      const b = rgbFloat[idx + 2];

      const gx = lumPlane[p + 1] - lumPlane[p - 1];
      const gy = lumPlane[p + width] - lumPlane[p - width];
      const grad = Math.hypot(gx, gy);
      if (grad < 0.09) continue;

      const localMaxL = Math.max(
        lumPlane[p],
        lumPlane[p - 1],
        lumPlane[p + 1],
        lumPlane[p - width],
        lumPlane[p + width],
        brightNearby[p],
      );
      if (localMaxL < 0.62) continue;

      const edgeWeight = smoothstep(0.09, 0.26, grad) * smoothstep(0.62, 0.88, localMaxL);
      const purpleExcess = Math.min(r, b) - g;
      const greenExcess = g - Math.max(r, b);

      if (purpleExcess > 0.045 && r > g * 1.12 && b > g * 1.10) {
        const w = clamp01(smoothstep(0.045, 0.16, purpleExcess) * edgeWeight * 0.82);
        const l = lumPlane[p];
        const neutralPull = Math.min(l, g + purpleExcess * 0.22);
        rgbFloat[idx] = r * (1 - w) + neutralPull * w;
        rgbFloat[idx + 2] = b * (1 - w) + neutralPull * w;
        defringedPixels++;
      } else if (greenExcess > 0.055 && g > r * 1.15 && g > b * 1.15) {
        const w = clamp01(smoothstep(0.055, 0.18, greenExcess) * edgeWeight * 0.68);
        const avgRB = (r + b) * 0.5;
        rgbFloat[idx + 1] = g * (1 - w) + (avgRB + greenExcess * 0.18) * w;
        defringedPixels++;
      }
    }
  }

  return { dehazeApplied, effectiveOmega, defringedPixels };
}

/**
 * Computes honest, measured before/after quality metrics and 64-bin luminance histograms.
 */
export function computeImageMetrics(origRgb, enhRgb, width, height) {
  const n = width * height;
  const stride = n > 200_000 ? Math.floor(n / 120_000) : 1;
  const bins = 64;
  const origHist = new Uint32Array(bins);
  const enhHist = new Uint32Array(bins);
  const orig256 = new Uint32Array(256);
  const enh256 = new Uint32Array(256);

  let origSum = 0;
  let enhSum = 0;
  let origHiClip = 0;
  let enhHiClip = 0;
  let origLoClip = 0;
  let enhLoClip = 0;
  let total = 0;

  for (let i = 0; i < n; i += stride) {
    const idx = i * 3;
    const oL = origRgb[idx] * 0.2126 + origRgb[idx + 1] * 0.7152 + origRgb[idx + 2] * 0.0722;
    const eL = enhRgb[idx] * 0.2126 + enhRgb[idx + 1] * 0.7152 + enhRgb[idx + 2] * 0.0722;
    origSum += oL;
    enhSum += eL;
    const o8 = clamp(Math.round(oL), 0, 255);
    const e8 = clamp(Math.round(eL), 0, 255);
    orig256[o8]++;
    enh256[e8]++;
    origHist[o8 >> 2]++;
    enhHist[e8 >> 2]++;
    if (o8 >= 252) origHiClip++;
    if (e8 >= 252) enhHiClip++;
    if (o8 <= 4) origLoClip++;
    if (e8 <= 4) enhLoClip++;
    total++;
  }

  const pct = (hist, q) => {
    const target = total * q;
    let acc = 0;
    for (let i = 0; i < 256; i++) {
      acc += hist[i];
      if (acc >= target) return i;
    }
    return 255;
  };

  const stepY = Math.max(1, Math.floor(height / 180));
  const stepX = Math.max(1, Math.floor(width / 180));
  const lAt = (buf, x, y) => {
    const idx = (y * width + x) * 3;
    return buf[idx] * 0.2126 + buf[idx + 1] * 0.7152 + buf[idx + 2] * 0.0722;
  };

  let origEdgeSum = 0;
  let enhEdgeSum = 0;
  let edgeCount = 0;
  let origFlatNoise = 0;
  let enhFlatNoise = 0;
  let flatCount = 0;

  for (let y = 1; y < height - 1; y += stepY) {
    for (let x = 1; x < width - 1; x += stepX) {
      const oc = lAt(origRgb, x, y);
      const ec = lAt(enhRgb, x, y);
      const og = (Math.abs(lAt(origRgb, x + 1, y) - lAt(origRgb, x - 1, y)) + Math.abs(lAt(origRgb, x, y + 1) - lAt(origRgb, x, y - 1))) * 0.5;
      const eg = (Math.abs(lAt(enhRgb, x + 1, y) - lAt(enhRgb, x - 1, y)) + Math.abs(lAt(enhRgb, x, y + 1) - lAt(enhRgb, x, y - 1))) * 0.5;
      origEdgeSum += og;
      enhEdgeSum += eg;
      edgeCount++;
      if (og < 4.5) {
        origFlatNoise += Math.abs(4 * oc - lAt(origRgb, x - 1, y) - lAt(origRgb, x + 1, y) - lAt(origRgb, x, y - 1) - lAt(origRgb, x, y + 1));
        enhFlatNoise += Math.abs(4 * ec - lAt(enhRgb, x - 1, y) - lAt(enhRgb, x + 1, y) - lAt(enhRgb, x, y - 1) - lAt(enhRgb, x, y + 1));
        flatCount++;
      }
    }
  }

  let maxBin = 1;
  for (let i = 0; i < bins; i++) {
    if (origHist[i] > maxBin) maxBin = origHist[i];
    if (enhHist[i] > maxBin) maxBin = enhHist[i];
  }
  const normOrigHist = Array.from(origHist, (v) => Math.round((v / maxBin) * 100));
  const normEnhHist = Array.from(enhHist, (v) => Math.round((v / maxBin) * 100));

  const safeDiv = (a, b) => (b > 0 ? a / b : 0);
  return {
    origMean: Number(safeDiv(origSum, total).toFixed(1)),
    enhMean: Number(safeDiv(enhSum, total).toFixed(1)),
    origDR: pct(orig256, 0.90) - pct(orig256, 0.10),
    enhDR: pct(enh256, 0.90) - pct(enh256, 0.10),
    origEdge: Number(safeDiv(origEdgeSum, edgeCount).toFixed(1)),
    enhEdge: Number(safeDiv(enhEdgeSum, edgeCount).toFixed(1)),
    origNoise: Number((flatCount > 12 ? origFlatNoise / flatCount : 0).toFixed(2)),
    enhNoise: Number((flatCount > 12 ? enhFlatNoise / flatCount : 0).toFixed(2)),
    origHiClip: Number((safeDiv(origHiClip, total) * 100).toFixed(2)),
    enhHiClip: Number((safeDiv(enhHiClip, total) * 100).toFixed(2)),
    origLoClip: Number((safeDiv(origLoClip, total) * 100).toFixed(2)),
    enhLoClip: Number((safeDiv(enhLoClip, total) * 100).toFixed(2)),
    origHist: normOrigHist,
    enhHist: normEnhHist,
  };
}
