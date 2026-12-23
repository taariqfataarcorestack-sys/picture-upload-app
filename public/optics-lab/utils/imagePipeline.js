/**
 * Optics Lab — Pure Browser/Node Pixel-Math Pipeline
 *
 * Operates directly on Uint8ClampedArray RGBA buffers with zero DOM dependencies
 * so it runs identically in browser workers/canvas and Node.js unit tests.
 */

export const IPHONE_DEFAULT_PARAMS = {
  shadowLift: 68,          // 0..100 — Smart HDR aggressive shadow elevation
  highlightRolloff: 32,    // 0..100 — Steep shoulder vs filmic roll-off
  localContrast: 56,       // 0..100 — Mid-radius LTM / clarity push
  denoise: 62,             // 0..100 — Texture-thresholded spatial smoothing
  sharpening: 68,          // 0..100 — Capture USM sharpening strength
  haloSuppression: 20,     // 0..100 — Low = visible roofline/hair USM ringing
  filmGrain: 0,            // 0..100 — Organic monochrome dither grain
  highlightDesat: 18,      // 0..100 — AgX/OkLab highlight desaturation
  warmth: -8,              // -50..50 — Neutral/cool bias vs golden warmth
  saturation: 18,          // -50..50 — Global chroma push
  gainMapPreview: false,   // boolean — Simulates ISO 21496-1 specular boost
};

export const PIPELINE_PRESETS = [
  {
    id: "natural-filmic",
    name: "Natural Filmic (Better)",
    description: "Balanced black anchor, filmic highlight roll-off, halo-clamped sharpening, AgX desaturation.",
    params: {
      shadowLift: 28,
      highlightRolloff: 76,
      localContrast: 24,
      denoise: 22,
      sharpening: 34,
      haloSuppression: 88,
      filmGrain: 18,
      highlightDesat: 78,
      warmth: 10,
      saturation: 4,
      gainMapPreview: false,
    },
  },
  {
    id: "project-indigo",
    name: "Project Indigo Style",
    description: "Subtle Local Laplacian depth, restrained denoising, natural colors with preserved ambient light.",
    params: {
      shadowLift: 36,
      highlightRolloff: 84,
      localContrast: 34,
      denoise: 18,
      sharpening: 26,
      haloSuppression: 94,
      filmGrain: 12,
      highlightDesat: 86,
      warmth: 6,
      saturation: -2,
      gainMapPreview: false,
    },
  },
  {
    id: "process-zero",
    name: "Process Zero (Raw Analog)",
    description: "Single-frame honesty: minimal shadow lift, zero smoothing, gentle analog grain, no halos.",
    params: {
      shadowLift: 8,
      highlightRolloff: 62,
      localContrast: 6,
      denoise: 0,
      sharpening: 10,
      haloSuppression: 100,
      filmGrain: 34,
      highlightDesat: 52,
      warmth: 4,
      saturation: -4,
      gainMapPreview: false,
    },
  },
  {
    id: "stock-iphone",
    name: "Stock iPhone Reference",
    description: "Aggressive Smart HDR lift, heavy noise smoothing, steep highlight shoulder, strong USM halos.",
    params: { ...IPHONE_DEFAULT_PARAMS },
  },
];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Separable 1D box blur operating on a single Float32Array luminance plane.
 * Uses sliding window O(W*H) accumulation independent of kernel radius.
 */
export function separableBoxBlur(src, width, height, radius) {
  const r = Math.max(1, Math.min(Math.floor(Math.min(width, height) / 2), Math.floor(radius)));
  const count = width * height;
  const tmp = new Float32Array(count);
  const dst = new Float32Array(count);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    let sum = 0;
    let n = 0;
    for (let x = 0; x <= r && x < width; x++) {
      sum += src[rowOff + x];
      n++;
    }
    for (let x = 0; x < width; x++) {
      tmp[rowOff + x] = sum / n;
      const removeIdx = x - r;
      const addIdx = x + r + 1;
      if (removeIdx >= 0) {
        sum -= src[rowOff + removeIdx];
        n--;
      }
      if (addIdx < width) {
        sum += src[rowOff + addIdx];
        n++;
      }
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let sum = 0;
    let n = 0;
    for (let y = 0; y <= r && y < height; y++) {
      sum += tmp[y * width + x];
      n++;
    }
    for (let y = 0; y < height; y++) {
      dst[y * width + x] = sum / n;
      const removeIdx = y - r;
      const addIdx = y + r + 1;
      if (removeIdx >= 0) {
        sum -= tmp[removeIdx * width + x];
        n--;
      }
      if (addIdx < height) {
        sum += tmp[addIdx * width + x];
        n++;
      }
    }
  }

  return dst;
}

/**
 * Deterministic spatial hash in [-1, 1] for reproducible monochrome film grain.
 */
function deterministicGrain(x, y) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  n = n ^ (n >>> 16);
  return ((n >>> 0) / 4294967295) * 2 - 1;
}

/**
 * Perceptual tone curve combining Smart HDR shadow lift, black-point anchor,
 * AgX-inspired filmic highlight shoulder roll-off, and optional gain-map preview.
 */
export function applyToneCurve(luma01, shadowLift = 0, highlightRolloff = 50, gainMapPreview = false) {
  const x = clamp(luma01, 0, 1);
  const s = clamp(shadowLift, 0, 100) / 100;
  const h = clamp(highlightRolloff, 0, 100) / 100;

  // Smart HDR-style shadow elevation that falls off smoothly above midtones
  const shadowWeight = Math.pow(1 - x, 2.2);
  let y = x + s * 0.34 * shadowWeight * Math.sqrt(Math.max(x, 0.0001));

  // Keep a clean black anchor when shadow lift is low (filmic depth)
  const blackAnchor = (1 - s) * 0.032 * Math.pow(1 - x, 4.0);
  y = Math.max(0, y - blackAnchor);

  // Highlight shoulder roll-off (low rolloff -> harsh linear clip; high -> gentle filmic shoulder)
  const knee = 0.62 - h * 0.14;
  if (y > knee) {
    const excess = y - knee;
    const span = 1 - knee;
    const softK = 1.15 + h * 1.65;
    const compressed = span * (1 - Math.exp(-(excess / span) * softK));
    const hardClipped = Math.min(span, excess * (1 + (1 - h) * 0.55));
    y = knee + hardClipped * (1 - h) + compressed * h;
  }

  // Optional ISO 21496-1 specular gain-map preview boost above 0.72
  if (gainMapPreview && y > 0.68) {
    const spec = (y - 0.68) / 0.32;
    y += spec * spec * 0.16;
  }

  return clamp(y, 0, 1);
}

/**
 * Processes an RGBA Uint8ClampedArray through the simulated camera pipeline.
 * Returns a brand new Uint8ClampedArray without mutating `src`.
 */
export function processImageBuffer(src, width, height, params = IPHONE_DEFAULT_PARAMS, options = {}) {
  const { zebraOverlay = false } = options;
  const count = width * height;
  const out = new Uint8ClampedArray(count * 4);

  const luma = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const o = i * 4;
    luma[i] = (src[o] * 0.2126 + src[o + 1] * 0.7152 + src[o + 2] * 0.0722) / 255;
  }

  const fineBlur = separableBoxBlur(luma, width, height, 1);
  const coarseRadius = Math.max(2, Math.round(Math.min(width, height) / 48));
  const coarseBlur = separableBoxBlur(luma, width, height, coarseRadius);

  const denoiseAmt = clamp(params.denoise ?? 0, 0, 100) / 100;
  const clarityAmt = clamp(params.localContrast ?? 0, 0, 100) / 100;
  const sharpenAmt = clamp(params.sharpening ?? 0, 0, 100) / 100;
  const haloSupp = clamp(params.haloSuppression ?? 100, 0, 100) / 100;
  const grainAmt = clamp(params.filmGrain ?? 0, 0, 100) / 100;
  const desatAmt = clamp(params.highlightDesat ?? 0, 0, 100) / 100;
  const warmthShift = clamp(params.warmth ?? 0, -50, 50) / 50;
  const satScale = 1 + clamp(params.saturation ?? 0, -50, 50) / 100;
  const shadowLift = params.shadowLift ?? 0;
  const highlightRolloff = params.highlightRolloff ?? 50;
  const gainMapPreview = Boolean(params.gainMapPreview);

  const denoiseThreshold = 0.015 + denoiseAmt * 0.085;
  const ringingFactor = (1 - haloSupp) * sharpenAmt;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const i = rowOff + x;
      const o = i * 4;

      const r0 = src[o] / 255;
      const g0 = src[o + 1] / 255;
      const b0 = src[o + 2] / 255;
      const lum = luma[i];
      const lumFine = fineBlur[i];
      const lumCoarse = coarseBlur[i];

      // 1. Texture-thresholded spatial denoise (smooths flat low-variance patches)
      const fineDiff = lum - lumFine;
      let targetLum = lum;
      if (denoiseAmt > 0) {
        const edgeFactor = Math.min(1, Math.abs(fineDiff) / denoiseThreshold);
        const smoothMix = denoiseAmt * 0.72 * (1 - edgeFactor);
        targetLum = lum * (1 - smoothMix) + lumFine * smoothMix;
      }

      // 2. Local contrast / LTM micro-elevation
      const localDelta = lum - lumCoarse;
      targetLum += localDelta * clarityAmt * 0.48;

      // 3. Tone curve (shadow lift + filmic shoulder + gain-map boost)
      const curvedLum = applyToneCurve(targetLum, shadowLift, highlightRolloff, gainMapPreview);

      // 4. Edge sharpening + optional medium-radius USM ringing when haloSuppression is low
      let sharpDelta = fineDiff * sharpenAmt * 1.45;
      if (ringingFactor > 0.01) {
        // Unclamped medium-radius unsharp mask simulates phone roofline/hair halos
        sharpDelta += localDelta * ringingFactor * 0.85;
      }

      // Overshoot clamping proportional to haloSuppression
      const maxOvershoot = 0.28 - haloSupp * 0.205; // 0.28 unclamped -> 0.075 tight clamp
      sharpDelta = clamp(sharpDelta, -maxOvershoot, maxOvershoot);

      let finalLum = clamp(curvedLum + sharpDelta, 0, 1);

      // 5. Deterministic monochrome film grain (strongest in midtones/shadows)
      if (grainAmt > 0) {
        const midMask = 0.35 + 0.65 * Math.sin(clamp(finalLum, 0, 1) * Math.PI);
        finalLum = clamp(finalLum + deterministicGrain(x, y) * grainAmt * 0.055 * midMask, 0, 1);
      }

      // Reapply chroma proportional to luminance shift
      const ratio = lum > 0.002 ? finalLum / lum : 0;
      let r = lum > 0.002 ? r0 * ratio : finalLum;
      let g = lum > 0.002 ? g0 * ratio : finalLum;
      let b = lum > 0.002 ? b0 * ratio : finalLum;

      // 6. Warmth balance (amber vs cool cyan shift)
      if (warmthShift !== 0) {
        const midWarm = 0.3 + 0.7 * Math.sin(clamp(finalLum, 0, 1) * Math.PI);
        r += warmthShift * 0.075 * midWarm;
        g += warmthShift * 0.015 * midWarm;
        b -= warmthShift * 0.072 * midWarm;
      }

      // 7. Global saturation + AgX/OkLab perceptual highlight desaturation
      const postLum = clamp(r * 0.2126 + g * 0.7152 + b * 0.0722, 0, 1);
      let effectiveSat = satScale;
      if (desatAmt > 0 && postLum > 0.58) {
        const hiT = clamp((postLum - 0.58) / 0.42, 0, 1);
        effectiveSat *= 1 - hiT * hiT * desatAmt * 0.88;
      }
      r = postLum + (r - postLum) * effectiveSat;
      g = postLum + (g - postLum) * effectiveSat;
      b = postLum + (b - postLum) * effectiveSat;

      let rr = Math.round(clamp(r, 0, 1) * 255);
      let gg = Math.round(clamp(g, 0, 1) * 255);
      let bb = Math.round(clamp(b, 0, 1) * 255);

      // 8. Optional diagonal zebra clipping warning (>=252 highlight red, <=3 shadow blue)
      if (zebraOverlay) {
        const stripe = ((x + y) >> 2) & 1;
        if (rr >= 252 || gg >= 252 || bb >= 252) {
          if (stripe === 0) {
            rr = 239;
            gg = 68;
            bb = 68;
          }
        } else if (rr <= 3 && gg <= 3 && bb <= 3) {
          if (stripe === 0) {
            rr = 14;
            gg = 165;
            bb = 233;
          }
        }
      }

      out[o] = rr;
      out[o + 1] = gg;
      out[o + 2] = bb;
      out[o + 3] = src[o + 3];
    }
  }

  return out;
}

/**
 * Computes luminance & RGB histograms plus objective image quality metrics.
 */
export function computeImageMetrics(buf, width, height, bins = 64) {
  const count = width * height;
  const lumHist = new Uint32Array(bins);
  const rHist = new Uint32Array(bins);
  const gHist = new Uint32Array(bins);
  const bHist = new Uint32Array(bins);

  let sumLum = 0;
  let sumLumSq = 0;
  let clipped = 0;
  let crushed = 0;

  const luma = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const o = i * 4;
    const r = buf[o];
    const g = buf[o + 1];
    const b = buf[o + 2];
    const l = r * 0.2126 + g * 0.7152 + b * 0.0722;
    luma[i] = l;
    sumLum += l;
    sumLumSq += l * l;

    if (r >= 252 || g >= 252 || b >= 252) clipped++;
    if (r <= 3 && g <= 3 && b <= 3) crushed++;

    const bi = Math.min(bins - 1, Math.floor((l / 256) * bins));
    const ri = Math.min(bins - 1, Math.floor((r / 256) * bins));
    const gi = Math.min(bins - 1, Math.floor((g / 256) * bins));
    const bl = Math.min(bins - 1, Math.floor((b / 256) * bins));
    lumHist[bi]++;
    rHist[ri]++;
    gHist[gi]++;
    bHist[bl]++;
  }

  const meanLuminance = count > 0 ? sumLum / count : 0;
  const variance = count > 0 ? Math.max(0, sumLumSq / count - meanLuminance * meanLuminance) : 0;
  const contrastSpread = Math.sqrt(variance);

  // Laplacian texture variance + edge halo index across interior pixels
  let lapSum = 0;
  let lapSq = 0;
  let haloSum = 0;
  let interior = 0;

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const i = row + x;
      const c = luma[i];
      const n = luma[i - width];
      const s = luma[i + width];
      const w = luma[i - 1];
      const e = luma[i + 1];
      const lap = 4 * c - n - s - w - e;
      lapSum += lap;
      lapSq += lap * lap;

      // Halo overshoot proxy: pixel strictly higher/lower than all 4 immediate neighbors at strong gradients
      const maxNbr = Math.max(n, s, w, e);
      const minNbr = Math.min(n, s, w, e);
      const localRange = maxNbr - minNbr;
      if (localRange > 14) {
        if (c > maxNbr) haloSum += c - maxNbr;
        else if (c < minNbr) haloSum += minNbr - c;
      }
      interior++;
    }
  }

  const lapMean = interior > 0 ? lapSum / interior : 0;
  const textureVariance = interior > 0 ? Math.max(0, lapSq / interior - lapMean * lapMean) : 0;
  const edgeHaloIndex = interior > 0 ? haloSum / interior : 0;

  return {
    bins,
    pixelCount: count,
    lumHist: Array.from(lumHist),
    rHist: Array.from(rHist),
    gHist: Array.from(gHist),
    bHist: Array.from(bHist),
    clippedHighlightsPct: count > 0 ? (clipped / count) * 100 : 0,
    crushedShadowsPct: count > 0 ? (crushed / count) * 100 : 0,
    meanLuminance,
    contrastSpread,
    edgeHaloIndex,
    textureVariance,
  };
}
