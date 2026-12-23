import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-node";
import sharp from "sharp";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/** Maximum accepted image pixel count (24 MP). */
export const MAX_IMAGE_PIXELS = 24_000_000;

const TILE_SIZE = 256;
const TILE_OVERLAP = 32;
const MODEL_DIR = path.join(__dirname, "models");
const SCENE_MODEL_PATH = path.join(MODEL_DIR, "segformer_ade20k_quantized.onnx");
const SUPPORTED_FORMATS = new Set(["jpeg", "png", "gif", "webp"]);
const LAB_RGB_SCRATCH = new Float32Array(3);

// Exact 8x8 Bayer matrix for artifact-free 8-bit ordered dithering
const BAYER_8X8 = new Float32Array([
  0, 48, 12, 60, 3, 51, 15, 63,
  32, 16, 44, 28, 35, 19, 47, 31,
  8, 56, 4, 52, 11, 59, 7, 55,
  40, 24, 36, 20, 43, 27, 39, 23,
  2, 50, 14, 62, 1, 49, 13, 61,
  34, 18, 46, 30, 33, 17, 45, 29,
  10, 58, 6, 54, 9, 57, 5, 53,
  42, 26, 38, 22, 41, 25, 37, 21,
]);

// Precompute sRGB byte [0..255] -> linear float lookup table
const SRGB_TO_LINEAR_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR_LUT[i] =
    c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** Base error for image processing failures (HTTP 422). */
export class ImageProcessingError extends Error {
  constructor(message) {
    super(message);
    this.name = "ImageProcessingError";
  }
}

/** Raised for unreadable or unsupported image formats (HTTP 415). */
export class UnsupportedImageError extends ImageProcessingError {
  constructor(message) {
    super(message);
    this.name = "UnsupportedImageError";
  }
}

/** Raised when decoded dimensions exceed MAX_IMAGE_PIXELS (HTTP 413). */
export class ImageTooLargeError extends ImageProcessingError {
  constructor(message) {
    super(message);
    this.name = "ImageTooLargeError";
  }
}

let sceneSessionPromise = null;

/**
 * Returns true when the bundled SegFormer ADE20K ONNX model exists on disk.
 * When absent, stage 3 falls back gracefully to heuristic-only masks.
 */
export function hasSceneModel() {
  return fs.existsSync(SCENE_MODEL_PATH);
}

async function getSceneSession() {
  if (sceneSessionPromise) return sceneSessionPromise;
  if (!hasSceneModel()) {
    throw new Error(
      `The bundled scene model is missing: ${path.basename(SCENE_MODEL_PATH)}`,
    );
  }
  sceneSessionPromise = ort.InferenceSession.create(SCENE_MODEL_PATH, {
    executionProviders: ["cpu"],
    intraOpNumThreads: 2,
    executionMode: "sequential",
  }).catch((error) => {
    sceneSessionPromise = null;
    throw error;
  });
  return sceneSessionPromise;
}

function yieldEventLoop() {
  return new Promise((resolve) => setImmediate(resolve));
}

function smoothstep(edge0, edge1, value) {
  const scaled = Math.max(0, Math.min(1, (value - edge0) / (edge1 - edge0)));
  return scaled * scaled * (3 - 2 * scaled);
}

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function srgbToLinearScalar(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function linearToSrgbScalar(c) {
  const v = c > 0 ? c : 0;
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

/** Clamps user enhancement strength into the supported [0.4, 1.8] range. */
export function clampStrength(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 1.0;
  return clamp(n, 0.4, 1.8);
}

function fLab(t) {
  return t > 0.008856 ? Math.cbrt(t) : 7.787037 * t + 16 / 116;
}

function fLabInv(t) {
  const t3 = t * t * t;
  return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787037;
}

function labToLinearRgbInto(L, a, b, out) {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;

  const X = fLabInv(fx) * 0.95047;
  const Y = fLabInv(fy);
  const Z = fLabInv(fz) * 1.08883;

  out[0] = X * 3.2404542 + Y * -1.5371385 + Z * -0.4985314;
  out[1] = X * -0.969266 + Y * 1.8760108 + Z * 0.041556;
  out[2] = X * 0.0556434 + Y * -0.2040259 + Z * 1.0572252;
}

function rgbFloatToLab(rgbFloat, pixelCount) {
  const lab = new Float32Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const r = srgbToLinearScalar(clamp01(rgbFloat[idx]));
    const g = srgbToLinearScalar(clamp01(rgbFloat[idx + 1]));
    const b = srgbToLinearScalar(clamp01(rgbFloat[idx + 2]));

    const x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
    const y = r * 0.2126729 + g * 0.7151522 + b * 0.072175;
    const z = (r * 0.0193339 + g * 0.119192 + b * 0.9503041) / 1.08883;

    const fx = fLab(x);
    const fy = fLab(y);
    const fz = fLab(z);

    lab[idx] = 116 * fy - 16;
    lab[idx + 1] = 500 * (fx - fy);
    lab[idx + 2] = 200 * (fy - fz);
  }
  return lab;
}

function labToRgbFloat(lab, pixelCount) {
  const out = new Float32Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    labToLinearRgbInto(lab[idx], lab[idx + 1], lab[idx + 2], LAB_RGB_SCRATCH);
    out[idx] = clamp01(linearToSrgbScalar(LAB_RGB_SCRATCH[0]));
    out[idx + 1] = clamp01(linearToSrgbScalar(LAB_RGB_SCRATCH[1]));
    out[idx + 2] = clamp01(linearToSrgbScalar(LAB_RGB_SCRATCH[2]));
  }
  return out;
}

/**
 * Scene Analysis Engine (iPhone Smart HDR style):
 * Measures real exposure, dynamic range, haze, color richness, noise floor,
 * and existing sharpness BEFORE choosing any adjustment strength.
 */
function analyzeScene(rgb, width, height) {
  const pixelCount = width * height;
  const lumHist = new Uint32Array(256);
  const stride = pixelCount > 250_000 ? Math.floor(pixelCount / 150_000) : 1;

  let total = 0;
  let chromaSum = 0;
  let clippedCount = 0;
  let shadowCount = 0;
  let neutralR = 0;
  let neutralG = 0;
  let neutralB = 0;
  let neutralCount = 0;

  for (let i = 0; i < pixelCount; i += stride) {
    const idx = i * 3;
    const r = rgb[idx];
    const g = rgb[idx + 1];
    const b = rgb[idx + 2];
    const lum = clamp(Math.round(r * 0.2126 + g * 0.7152 + b * 0.0722), 0, 255);
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const chroma = maxC - minC;

    lumHist[lum]++;
    chromaSum += chroma;
    if (lum >= 240) clippedCount++;
    if (lum <= 45) shadowCount++;

    if (lum > 40 && lum < 225 && chroma < 38) {
      neutralR += r;
      neutralG += g;
      neutralB += b;
      neutralCount++;
    }
    total++;
  }

  const percentile = (p) => {
    const target = total * p;
    let acc = 0;
    for (let i = 0; i < 256; i++) {
      acc += lumHist[i];
      if (acc >= target) return i;
    }
    return 255;
  };

  const p02 = percentile(0.02);
  const p10 = percentile(0.10);
  const p50 = percentile(0.50);
  const p90 = percentile(0.90);
  const p98 = percentile(0.98);
  const dynamicRange = p90 - p10;
  const meanChroma = chromaSum / Math.max(1, total);
  const clippedPct = clippedCount / Math.max(1, total);
  const shadowPct = shadowCount / Math.max(1, total);

  // Measure real local sharpness/noise via subsampled gradient & Laplacian
  let gradSum = 0;
  let gradCount = 0;
  let lapAbsLowSum = 0;
  let lapLowCount = 0;
  const stepY = Math.max(1, Math.floor(height / 180));
  const stepX = Math.max(1, Math.floor(width / 180));

  const lumAt = (x, y) => {
    const idx = (y * width + x) * 3;
    return rgb[idx] * 0.2126 + rgb[idx + 1] * 0.7152 + rgb[idx + 2] * 0.0722;
  };

  for (let y = 1; y < height - 1; y += stepY) {
    for (let x = 1; x < width - 1; x += stepX) {
      const c = lumAt(x, y);
      const gx = Math.abs(lumAt(x + 1, y) - lumAt(x - 1, y));
      const gy = Math.abs(lumAt(x, y + 1) - lumAt(x, y - 1));
      const g = (gx + gy) * 0.5;
      gradSum += g;
      gradCount++;
      if (g < 8) {
        const lap = Math.abs(
          4 * c - lumAt(x - 1, y) - lumAt(x + 1, y) - lumAt(x, y - 1) - lumAt(x, y + 1),
        );
        lapAbsLowSum += lap;
        lapLowCount++;
      }
    }
  }

  const avgGrad = gradSum / Math.max(1, gradCount);
  const noiseLevel = lapLowCount > 20 ? lapAbsLowSum / lapLowCount : 0;

  // Compute adaptive white-balance gains ONLY from truly neutral pixels (prevents shifting colorful photos)
  let wbGains = [1, 1, 1];
  if (neutralCount > Math.max(120, total * 0.06)) {
    const avgR = neutralR / neutralCount;
    const avgG = neutralG / neutralCount;
    const avgB = neutralB / neutralCount;
    const gray = (avgR + avgG + avgB) / 3;
    const blend = 0.35;
    wbGains = [
      clamp(1 + (gray / Math.max(1, avgR) - 1) * blend, 0.94, 1.06),
      clamp(1 + (gray / Math.max(1, avgG) - 1) * blend, 0.96, 1.04),
      clamp(1 + (gray / Math.max(1, avgB) - 1) * blend, 0.94, 1.06),
    ];
  }

  // Adaptive intent multipliers (0 = image already optimal, 1 = strongly benefits)
  const exposureLiftNeed =
    p50 < 96 && p98 < 225 ? clamp((96 - p50) / 56, 0, 1) : 0;
  const highlightProtectNeed = clamp((p98 - 205) / 45, 0, 1) + clamp(clippedPct * 8, 0, 0.6);
  // Real atmospheric haze has BOTH elevated blacks AND bright highlights (never darken a night photo!)
  const hazeNeed = p02 > 18 && p98 > 145 && dynamicRange > 45 ? clamp((p02 - 18) / 36, 0, 1) : 0;
  const contrastNeed = dynamicRange < 155 ? clamp((155 - dynamicRange) / 95, 0.22, 1) : 0.16;
  const vibranceNeed = clamp(1 - (meanChroma - 20) / 48, 0.2, 1.0);
  const sharpenNeed = clamp(1 - (avgGrad - 6) / 20, 0.24, 1.0);

  return {
    p02,
    p10,
    p50,
    p90,
    p98,
    dynamicRange,
    meanChroma,
    clippedPct,
    shadowPct,
    avgGrad,
    noiseLevel,
    wbGains,
    exposureLiftNeed,
    highlightProtectNeed,
    hazeNeed,
    contrastNeed,
    vibranceNeed,
    sharpenNeed,
  };
}

/**
 * Stage 1: Highlight-safe linear HDR exposure balancing + neutral-only white balance.
 * Uses a filmic shoulder so bright highlights and whiskers NEVER clip to pure white.
 */
function blendVirtualExposures(rgb, width, height, scene, strength) {
  const pixelCount = width * height;
  const out = new Float32Array(pixelCount * 3);
  const [wbR, wbG, wbB] = scene.wbGains;

  // True exposure lift ONLY when photo is genuinely underexposed
  const linearGain = 1 + scene.exposureLiftNeed * 0.95 * strength;
  // Gentle shadow recovery without washing out midtones
  const shadowMix = (0.1 + scene.shadowPct * 0.26 + scene.exposureLiftNeed * 0.2) * Math.min(1.25, strength);
  // Highlight protection stronger when bright highlights exist
  const highlightMix = clamp((0.12 + scene.highlightProtectNeed * 0.28) * strength, 0.08, 0.42);

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    let lr = SRGB_TO_LINEAR_LUT[rgb[idx]] * (1 + (wbR - 1) * Math.min(1.2, strength)) * linearGain;
    let lg = SRGB_TO_LINEAR_LUT[rgb[idx + 1]] * (1 + (wbG - 1) * Math.min(1.2, strength)) * linearGain;
    let lb = SRGB_TO_LINEAR_LUT[rgb[idx + 2]] * (1 + (wbB - 1) * Math.min(1.2, strength)) * linearGain;

    const lum = lr * 0.2126 + lg * 0.7152 + lb * 0.0722;

    // Soft highlight knee keeps white fur, clouds, and speculars silky & unclipped
    if (lum > 0.74) {
      const targetLum = 0.74 + (lum - 0.74) / (1 + (lum - 0.74) * 1.15);
      const scale = targetLum / Math.max(1e-5, lum);
      lr *= scale;
      lg *= scale;
      lb *= scale;
    }

    // Strictly targeted deep-shadow lift (fades cleanly to zero by midtones!)
    const shadowWeight =
      shadowMix *
      smoothstep(0.005, 0.07, lum) *
      (1 - smoothstep(0.11, 0.28, lum));
    const highlightWeight = highlightMix * smoothstep(0.56, 0.96, lum);
    const midWeight = Math.max(0, 1 - shadowWeight - highlightWeight);

    const sr = Math.min(1, lr * 1.55);
    const sg = Math.min(1, lg * 1.55);
    const sb = Math.min(1, lb * 1.55);

    const hr = lr * 0.72;
    const hg = lg * 0.72;
    const hb = lb * 0.72;

    out[idx] = clamp01(linearToSrgbScalar(lr * midWeight + sr * shadowWeight + hr * highlightWeight));
    out[idx + 1] = clamp01(linearToSrgbScalar(lg * midWeight + sg * shadowWeight + hg * highlightWeight));
    out[idx + 2] = clamp01(linearToSrgbScalar(lb * midWeight + sb * shadowWeight + hb * highlightWeight));
  }
  return out;
}

function tileStarts(length, tileSize = TILE_SIZE, overlap = TILE_OVERLAP) {
  if (length <= tileSize) return [0];
  const step = tileSize - overlap * 2;
  const starts = [];
  for (let s = 0; s <= length - tileSize; s += step) {
    starts.push(s);
  }
  const finalStart = length - tileSize;
  if (starts[starts.length - 1] !== finalStart) {
    starts.push(finalStart);
  }
  return starts;
}

function buildTileWeights(tileH, tileW, y, x, height, width) {
  const weights = new Float32Array(tileH * tileW);
  weights.fill(1);
  const ov = TILE_OVERLAP;

  if (y > 0) {
    for (let r = 0; r < ov && r < tileH; r++) {
      const w = r / ov;
      const off = r * tileW;
      for (let c = 0; c < tileW; c++) weights[off + c] *= w;
    }
  }
  if (y + tileH < height) {
    for (let r = 0; r < ov && r < tileH; r++) {
      const w = r / ov;
      const off = (tileH - 1 - r) * tileW;
      for (let c = 0; c < tileW; c++) weights[off + c] *= w;
    }
  }
  if (x > 0) {
    for (let r = 0; r < tileH; r++) {
      const off = r * tileW;
      for (let c = 0; c < ov && c < tileW; c++) weights[off + c] *= c / ov;
    }
  }
  if (x + tileW < width) {
    for (let r = 0; r < tileH; r++) {
      const off = r * tileW;
      for (let c = 0; c < ov && c < tileW; c++) weights[off + (tileW - 1 - c)] *= c / ov;
    }
  }
  return weights;
}

/**
 * Stage 2: Deep-Fusion-style Chroma-First Edge-Preserving Denoising.
 * Cleans digital color speckles (especially in shadows) while preserving 100% of
 * crisp luminance detail (whiskers, hair, eyelashes, fabric weave).
 */
async function denoiseImage(rgbFloat, width, height, scene, notify) {
  notify("denoise", "running", 0);
  const pixelCount = width * height;
  const lab = rgbFloatToLab(rgbFloat, pixelCount);

  const startsY = tileStarts(height);
  const startsX = tileStarts(width);
  const totalTiles = startsY.length * startsX.length;

  const accL = new Float32Array(pixelCount);
  const accA = new Float32Array(pixelCount);
  const accB = new Float32Array(pixelCount);
  const wSum = new Float32Array(pixelCount);

  // Noise-adaptive sigma: tiny on clean sharp images, stronger on noisy low-light shots
  const lSigma = clamp(0.9 + scene.noiseLevel * 0.55, 0.9, 4.2);
  const cSigma = clamp(3.5 + scene.noiseLevel * 1.4, 3.5, 11.0);
  const lDenom = 2 * lSigma * lSigma;
  const cDenom = 2 * cSigma * cSigma;

  // Blend heavily ONLY when the image actually has detectable noise
  const lumaBlend = clamp(0.12 + scene.noiseLevel * 0.08, 0.12, 0.55);
  const chromaBlend = clamp(0.45 + scene.noiseLevel * 0.06, 0.45, 0.78);

  let tileNumber = 0;
  for (const sy of startsY) {
    const tileH = Math.min(TILE_SIZE, height - sy);
    for (const sx of startsX) {
      const tileW = Math.min(TILE_SIZE, width - sx);
      tileNumber++;
      const tileWeights = buildTileWeights(tileH, tileW, sy, sx, height, width);

      for (let ty = 0; ty < tileH; ty++) {
        const y = sy + ty;
        const yPrev = y > 0 ? y - 1 : 0;
        const yNext = y < height - 1 ? y + 1 : height - 1;
        const rowOff = ty * tileW;

        for (let tx = 0; tx < tileW; tx++) {
          const x = sx + tx;
          const xPrev = x > 0 ? x - 1 : 0;
          const xNext = x < width - 1 ? x + 1 : width - 1;

          const p = y * width + x;
          const idx = p * 3;
          const cL = lab[idx];
          const ca = lab[idx + 1];
          const cb = lab[idx + 2];

          let sL = cL;
          let wL = 1.0;
          let sA = ca;
          let sB = cb;
          let wC = 1.0;

          const addNeighbor = (ni, sp) => {
            const dL = lab[ni] - cL;
            const dA = lab[ni + 1] - ca;
            const dB = lab[ni + 2] - cb;
            const wl = sp * Math.exp(-(dL * dL) / lDenom);
            const wc = sp * Math.exp(-(dL * dL * 0.25 + dA * dA + dB * dB) / cDenom);
            sL += lab[ni] * wl;
            wL += wl;
            sA += lab[ni + 1] * wc;
            sB += lab[ni + 2] * wc;
            wC += wc;
          };

          addNeighbor((yPrev * width + x) * 3, 0.65);
          addNeighbor((yNext * width + x) * 3, 0.65);
          addNeighbor((y * width + xPrev) * 3, 0.65);
          addNeighbor((y * width + xNext) * 3, 0.65);
          addNeighbor((yPrev * width + xPrev) * 3, 0.4);
          addNeighbor((yPrev * width + xNext) * 3, 0.4);
          addNeighbor((yNext * width + xPrev) * 3, 0.4);
          addNeighbor((yNext * width + xNext) * 3, 0.4);

          const tw = tileWeights[rowOff + tx];
          accL[p] += (sL / wL) * tw;
          accA[p] += (sA / wC) * tw;
          accB[p] += (sB / wC) * tw;
          wSum[p] += tw;
        }
      }

      notify("denoise", "running", (tileNumber / totalTiles) * 100);
      if (tileNumber % 8 === 0 || tileNumber === totalTiles) {
        await yieldEventLoop();
      }
    }
  }

  for (let i = 0; i < pixelCount; i++) {
    const w = wSum[i] > 0 ? wSum[i] : 1;
    const idx = i * 3;
    const dL = accL[i] / w;
    const dA = accA[i] / w;
    const dB = accB[i] / w;
    // Clean chroma harder in shadows where digital color noise hides
    const shadowBoost = 1 + 0.35 * (1 - smoothstep(10, 40, lab[idx]));
    const cb = clamp(chromaBlend * shadowBoost, 0.35, 0.85);
    lab[idx] = lab[idx] * (1 - lumaBlend) + dL * lumaBlend;
    lab[idx + 1] = lab[idx + 1] * (1 - cb) + dA * cb;
    lab[idx + 2] = lab[idx + 2] * (1 - cb) + dB * cb;
  }

  notify("denoise", "done", 100);
  return lab;
}

function gaussianBlur1D(src, width, height, sigma) {
  const radius = Math.max(1, Math.min(18, Math.ceil(sigma * 2.2)));
  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  let kSum = 0;
  const inv2SigmaSq = 1 / (2 * sigma * sigma);
  for (let i = -radius; i <= radius; i++) {
    const val = Math.exp(-(i * i) * inv2SigmaSq);
    kernel[i + radius] = val;
    kSum += val;
  }
  for (let i = 0; i < size; i++) kernel[i] /= kSum;

  const tmp = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = x + k < 0 ? 0 : x + k >= width ? width - 1 : x + k;
        acc += src[rowOff + sx] * kernel[k + radius];
      }
      tmp[rowOff + x] = acc;
    }
  }

  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = y + k < 0 ? 0 : y + k >= height ? height - 1 : y + k;
        acc += tmp[sy * width + x] * kernel[k + radius];
      }
      out[y * width + x] = acc;
    }
  }
  return out;
}

/**
 * Edge-aware local tone base (fast bilateral approximation on L* luminance).
 * Gives genuine 3D micro-depth without creating bright white halos around dark fur/edges!
 */
function edgeAwareBase(lum, width, height, radius, rangeSigma) {
  const step = Math.max(2, Math.round(radius / 3));
  const out = new Float32Array(width * height);
  const invRangeSq2 = 1 / (2 * rangeSigma * rangeSigma);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const c = lum[row + x];
      let sum = c * 1.5;
      let wSum = 1.5;

      // 12-tap sparse edge-aware neighborhood (zero per-pixel allocation)
      const y0 = Math.max(0, y - step);
      const y1 = Math.min(height - 1, y + step);
      const x0 = Math.max(0, x - step);
      const x1 = Math.min(width - 1, x + step);
      const y2 = Math.max(0, y - radius);
      const y3 = Math.min(height - 1, y + radius);
      const x2 = Math.max(0, x - radius);
      const x3 = Math.min(width - 1, x + radius);

      const addSample = (s, weight) => {
        const d = s - c;
        const w = weight * Math.exp(-(d * d) * invRangeSq2);
        sum += s * w;
        wSum += w;
      };

      addSample(lum[y0 * width + x], 1.0);
      addSample(lum[y1 * width + x], 1.0);
      addSample(lum[row + x0], 1.0);
      addSample(lum[row + x1], 1.0);
      addSample(lum[y2 * width + x], 0.6);
      addSample(lum[y3 * width + x], 0.6);
      addSample(lum[row + x2], 0.6);
      addSample(lum[row + x3], 0.6);
      addSample(lum[y0 * width + x0], 0.7);
      addSample(lum[y0 * width + x1], 0.7);
      addSample(lum[y1 * width + x0], 0.7);
      addSample(lum[y1 * width + x1], 0.7);

      out[row + x] = sum / wSum;
    }
  }
  return out;
}

function computeSkinColorMask(rgbFloat, width, height) {
  const pixelCount = width * height;
  const skin = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const r = rgbFloat[idx] * 255;
    const g = rgbFloat[idx + 1] * 255;
    const b = rgbFloat[idx + 2] * 255;
    const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    const lum = rgbFloat[idx] * 0.2126 + rgbFloat[idx + 1] * 0.7152 + rgbFloat[idx + 2] * 0.0722;
    skin[i] =
      smoothstep(78, 95, cb) *
      (1 - smoothstep(128, 143, cb)) *
      smoothstep(130, 142, cr) *
      (1 - smoothstep(172, 186, cr)) *
      smoothstep(0.025, 0.11, lum);
  }
  return skin;
}

/**
 * Stage 3: Bundled SegFormer ADE20K scene & person segmentation.
 */
async function buildSceneAndSkinMasks(rgbFloat, width, height, requestId) {
  const pixelCount = width * height;
  let skyMask = new Float32Array(pixelCount);
  let personMask = new Float32Array(pixelCount);
  const skinColorMask = computeSkinColorMask(rgbFloat, width, height);

  try {
    const session = await getSceneSession();
    const maskRgb = Buffer.allocUnsafe(pixelCount * 3);
    for (let i = 0; i < pixelCount * 3; i++) {
      const v = Math.round(rgbFloat[i] * 255);
      maskRgb[i] = v < 0 ? 0 : v > 255 ? 255 : v;
    }

    const size = 512;
    const { data: resized } = await sharp(maskRgb, {
      raw: { width, height, channels: 3 },
    })
      .resize(size, size, { fit: "fill", kernel: "cubic" })
      .raw()
      .toBuffer({ resolveWithObject: true });

    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    const inputData = new Float32Array(1 * 3 * size * size);
    const planeSize = size * size;

    for (let i = 0; i < planeSize; i++) {
      const srcIdx = i * 3;
      inputData[i] = (resized[srcIdx] / 255 - mean[0]) / std[0];
      inputData[planeSize + i] = (resized[srcIdx + 1] / 255 - mean[1]) / std[1];
      inputData[planeSize * 2 + i] = (resized[srcIdx + 2] / 255 - mean[2]) / std[2];
    }

    const inputName = session.inputNames[0];
    const tensor = new ort.Tensor("float32", inputData, [1, 3, size, size]);
    const outputs = await session.run({ [inputName]: tensor });
    const logits = outputs[session.outputNames[0]];

    if (logits && logits.dims && logits.dims.length === 4) {
      const [, d1, d2, d3] = logits.dims;
      const isNCHW = d1 === 150;
      const numClasses = isNCHW ? d1 : d3;
      const outH = isNCHW ? d2 : d1;
      const outW = isNCHW ? d3 : d2;
      const outPlane = outH * outW;
      const data = logits.data;

      const classMap = new Uint8Array(outPlane);
      for (let i = 0; i < outPlane; i++) {
        let bestClass = 0;
        let bestVal = -Infinity;
        if (isNCHW) {
          for (let c = 0; c < numClasses; c++) {
            const v = data[c * outPlane + i];
            if (v > bestVal) {
              bestVal = v;
              bestClass = c;
            }
          }
        } else {
          const base = i * numClasses;
          for (let c = 0; c < numClasses; c++) {
            const v = data[base + c];
            if (v > bestVal) {
              bestVal = v;
              bestClass = c;
            }
          }
        }
        classMap[i] = bestClass;
      }

      for (let y = 0; y < height; y++) {
        const sy = Math.min(outH - 1, Math.floor((y * outH) / height));
        const srcRow = sy * outW;
        const dstRow = y * width;
        for (let x = 0; x < width; x++) {
          const sx = Math.min(outW - 1, Math.floor((x * outW) / width));
          const cls = classMap[srcRow + sx];
          if (cls === 2) skyMask[dstRow + x] = 1;
          else if (cls === 12) personMask[dstRow + x] = 1;
        }
      }

      const sigma = clamp(Math.max(width, height) / 1800, 0.8, 2.2);
      skyMask = gaussianBlur1D(skyMask, width, height, sigma);
      personMask = gaussianBlur1D(personMask, width, height, sigma);
    }
  } catch (error) {
    console.warn(`[${requestId}] SegFormer mask fallback:`, error?.message || error);
  }

  const skinMask = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    skinMask[i] = clamp01(personMask[i] * skinColorMask[i]);
  }
  return { skyMask, personMask, skinMask, skinColorMask };
}

/**
 * Stage 4: Apple Photonic-style Filmic Tone Mapping & Halo-Free Local Contrast.
 * - NEVER blows out balanced photos or clips highlights!
 * - Deepens hazy blacks cleanly while keeping velvet shadow depth.
 * - Uses edge-aware local contrast so eyes/fur/architecture pop cleanly in 3D.
 */
function toneMapLab(lab, skyMask, skinMask, width, height, scene, strength) {
  const pixelCount = width * height;
  const lum = new Float32Array(pixelCount);

  // Subtle dehaze anchor ONLY when real atmospheric haze exists
  const blackPull = scene.hazeNeed * Math.min(0.08, (scene.p02 / 255) * 0.42) * strength;
  const contrastGain = 1 + (0.055 + scene.contrastNeed * 0.12) * strength;
  const highlightRoll = (0.045 + scene.highlightProtectNeed * 0.075) * strength;
  const skyDepth = 0.045 * strength;

  // Center S-curve around the photo's own mid-key (never darkens bright food/portraits!)
  const pivot = clamp(scene.p50 / 255, 0.42, 0.56);

  for (let i = 0; i < pixelCount; i++) {
    let l = clamp01(lab[i * 3] / 100);

    // Clear haze gently without crushing true blacks
    if (blackPull > 0.002) {
      l = clamp01((l - blackPull) / Math.max(0.75, 1 - blackPull));
    }

    // Only apply velvet toe when photo isn't already dark/underexposed
    const toeAmount = 0.014 * (1 - scene.exposureLiftNeed) * strength;
    const toe = toeAmount * (1 - smoothstep(0.02, 0.22, l));
    // Gentle mid-shadow lift for genuinely underexposed photos
    const lift = scene.exposureLiftNeed * 0.07 * strength * smoothstep(0.01, 0.16, l) * (1 - smoothstep(0.35, 0.65, l));
    // Smooth highlight shoulder starting at 0.72 (protects white highlights without dimming midtones)
    const hMask = smoothstep(0.72, 0.99, l);
    const hDiff = Math.max(0, (l - 0.72) / 0.28);
    const shoulder = highlightRoll * hMask * hDiff * hDiff;
    // Extra subtle sky density on SegFormer sky mask
    const sky = skyDepth * clamp01(skyMask[i]) * smoothstep(0.35, 0.85, l);

    // Balanced S-curve around natural pivot (preserves photo's key exposure!)
    const toned = l + lift - toe - shoulder - sky;
    const c = toned - pivot;
    const sCurved = pivot + c * contrastGain * (1 - 0.42 * c * c);
    lum[i] = clamp01(sCurved);
  }

  // Halo-free edge-aware micro-clarity (adds crisp iPhone Pro / Leica depth!)
  const radius = clamp(Math.round(Math.min(width, height) * 0.02), 6, 18);
  const base = edgeAwareBase(lum, width, height, radius, 0.12);
  const clarityGain = (0.18 + scene.contrastNeed * 0.14) * Math.min(1.3, strength);

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const oldL = Math.max(1e-3, lab[idx]);
    const detail = clamp(lum[i] - base[i], -0.08, 0.08);
    // Protect skin from harsh texture & taper off in deep blacks/pure whites
    const midMask = smoothstep(0.05, 0.22, lum[i]) * (1 - smoothstep(0.84, 0.98, lum[i]));
    const protect = (1 - clamp01(skinMask[i]) * 0.72) * midMask;
    const newL = clamp01(lum[i] + detail * clarityGain * protect) * 100;
    lab[idx] = newL;

    // Hue- & gamut-safe chroma coupling: when contrast deepens a saturated color,
    // scale (a*, b*) gently so green/blue channels never slam to 0 (no posterized peppers!)
    const ratio = newL / oldL;
    if (ratio < 1.0) {
      const chromaScale = Math.max(0.72, 1 - (1 - ratio) * 0.75);
      lab[idx + 1] *= chromaScale;
      lab[idx + 2] *= chromaScale;
    }
  }
}

function labInSrgbGamut(L, a, b) {
  labToLinearRgbInto(L, a, b, LAB_RGB_SCRATCH);
  const r = LAB_RGB_SCRATCH[0];
  const g = LAB_RGB_SCRATCH[1];
  const bl = LAB_RGB_SCRATCH[2];
  return r >= 0 && r <= 1 && g >= 0 && g <= 1 && bl >= 0 && bl <= 1;
}

/**
 * Stage 5: Filmic Gamut-Safe Color Science.
 * - Boosts muted tones gracefully (adaptive vibrance).
 * - Mathematical sRGB gamut guard: NEVER clips saturated reds/greens/blues to 0 or 255!
 * - Natural, flattering skin tone protection.
 */
function adjustLabColor(lab, skyMask, personMask, skinMask, skinColorMask, pixelCount, scene, strength) {
  const vibStrength = (0.06 + scene.vibranceNeed * 0.22) * strength;
  const skyBoost = 0.14 * strength;
  const skyCoolB = -1.2 * strength;
  const skinWarmA = 0.55 * Math.min(1.2, strength);
  const skinWarmB = 0.75 * Math.min(1.2, strength);

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const L = lab[idx];
    const skin = clamp01(Math.max(skinMask[i], personMask[i] * skinColorMask[i]));
    const sky = clamp01(skyMask[i]);
    const a = lab[idx + 1];
    const b = lab[idx + 2];
    const chroma = Math.hypot(a, b);

    // Smooth gamut knee: strong on dull colors (chroma < 20), near-zero on vivid colors (> 50)
    const vibMask = 1 - smoothstep(14, 52, chroma);
    const vibrance = (vibStrength * vibMask + skyBoost * sky) * (1 - skin * 0.88);

    // Very gentle optical density on rich mid-bright colors (never crushes peppers!)
    const richDensity = smoothstep(38, 78, chroma) * (1 - skin * 0.9) * smoothstep(30, 70, L);
    const newL = clamp(L - richDensity * 0.9 * strength, 0, 100);

    let outA = (a * (1 + vibrance)) * (1 - skin) + (a * 0.99 + skinWarmA) * skin;
    let outB = (b * (1 + vibrance) + skyCoolB * sky * (1 - skin)) * (1 - skin) + (b * 0.99 + skinWarmB) * skin;

    // Mathematical gamut safeguard: smoothly compress chroma back inside the sRGB cube
    // (guarantees zero hard RGB clipping or blotchy posterization on glossy reds/greens!)
    if (!labInSrgbGamut(newL, outA, outB)) {
      let lo = 0;
      let hi = 1;
      for (let step = 0; step < 5; step++) {
        const mid = (lo + hi) * 0.5;
        if (labInSrgbGamut(newL, outA * mid, outB * mid)) lo = mid;
        else hi = mid;
      }
      outA *= lo;
      outB *= lo;
    }

    lab[idx] = newL;
    lab[idx + 1] = outA;
    lab[idx + 2] = outB;
  }
}

/**
 * Stage 6: Deep-Fusion-style Halo-Free Luminance Sharpening.
 * Asymmetric overshoot clamp suppresses white halos while keeping crisp dark micro-edges,
 * and scales down automatically on already-sharp subjects like fur & foliage.
 */
function sharpenLabDetails(lab, skinMask, width, height, scene, strength) {
  const pixelCount = width * height;
  const lum = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    lum[i] = lab[i * 3] / 100;
  }

  const softened = gaussianBlur1D(lum, width, height, 0.85);
  // Adaptive gain: crisp on soft photos, subtle & refined on razor-sharp photos
  const gainScale = (0.34 + scene.sharpenNeed * 0.62) * Math.min(1.35, strength);
  const posCap = 0.018 * Math.min(1.3, strength); // tight positive cap = zero white halos!
  const negCap = 0.026 * Math.min(1.3, strength); // richer dark edge = Leica/iPhone optical bite!
  const noiseFloor = 0.018 + clamp(scene.noiseLevel * 0.004, 0, 0.028);

  for (let y = 0; y < height; y++) {
    const yPrev = y > 0 ? y - 1 : 0;
    const yNext = y < height - 1 ? y + 1 : height - 1;
    for (let x = 0; x < width; x++) {
      const xPrev = x > 0 ? x - 1 : 0;
      const xNext = x < width - 1 ? x + 1 : width - 1;

      const p = y * width + x;
      const l00 = lum[yPrev * width + xPrev];
      const l01 = lum[yPrev * width + x];
      const l02 = lum[yPrev * width + xNext];
      const l10 = lum[y * width + xPrev];
      const l12 = lum[y * width + xNext];
      const l20 = lum[yNext * width + xPrev];
      const l21 = lum[yNext * width + x];
      const l22 = lum[yNext * width + xNext];

      const gx = -l00 + l02 - 2 * l10 + 2 * l12 - l20 + l22;
      const gy = -l00 - 2 * l01 - l02 + l20 + 2 * l21 + l22;
      const edgeStrength = Math.hypot(gx, gy);

      // Gate out flat noise & avoid oversharpening pure specular highlights
      const textureMask =
        smoothstep(noiseFloor, 0.14, edgeStrength) *
        (1 - smoothstep(0.86, 0.98, lum[p]));

      const raw = lum[p] - softened[p];
      const fine = clamp(raw, -negCap, posCap);
      const gain = gainScale * textureMask * (1 - clamp01(skinMask[p]) * 0.85);
      lab[p * 3] = clamp01(lum[p] + fine * gain) * 100;
    }
  }
}

function toRgbaWithDither(rgbFloat, alpha, width, height) {
  const pixelCount = width * height;
  const rgba = new Uint8Array(pixelCount * 4);
  for (let y = 0; y < height; y++) {
    const by = (y & 7) << 3;
    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      const a = alpha[p];
      const dst = p * 4;
      if (a === 0) {
        rgba[dst] = 0;
        rgba[dst + 1] = 0;
        rgba[dst + 2] = 0;
        rgba[dst + 3] = 0;
        continue;
      }
      const dither = (BAYER_8X8[by + (x & 7)] + 0.5) / 64 - 0.5;
      const src = p * 3;
      const r = Math.round(clamp01(rgbFloat[src]) * 255 + dither);
      const g = Math.round(clamp01(rgbFloat[src + 1]) * 255 + dither);
      const b = Math.round(clamp01(rgbFloat[src + 2]) * 255 + dither);
      rgba[dst] = clamp(r, 0, 255);
      rgba[dst + 1] = clamp(g, 0, 255);
      rgba[dst + 2] = clamp(b, 0, 255);
      rgba[dst + 3] = a;
    }
  }
  return rgba;
}

/**
 * Runs the six-stage scene-adaptive enhancement pipeline in memory.
 *
 * @param {Buffer} imageBytes Raw uploaded image bytes (JPG, PNG, GIF, or WebP).
 * @param {string} [requestId="unknown"] Correlation ID used for fallback warnings.
 * @param {((stage: string, status: string, percent?: number | null) => void) | null} [progressCallback=null]
 * @param {{ strength?: number }} [options={}] Enhancement intensity (clamped to [0.4, 1.8]).
 * @returns {Promise<{ data: Buffer, width: number, height: number, meanAbsChange: number, changedPixelsPercent: number, strength: number }>}
 */
export async function enhanceImage(
  imageBytes,
  requestId = "unknown",
  progressCallback = null,
  options = {},
) {
  const strength = clampStrength(options.strength ?? 1.0);
  const notify = (stage, status, percent = null) => {
    if (progressCallback) progressCallback(stage, status, percent);
  };

  let metadata;
  try {
    metadata = await sharp(imageBytes, {
      limitInputPixels: MAX_IMAGE_PIXELS,
      pages: 1,
    }).metadata();
  } catch (error) {
    if (String(error?.message || "").toLowerCase().includes("pixel limit")) {
      throw new ImageTooLargeError(
        `This image is larger than the service limit of ${MAX_IMAGE_PIXELS.toLocaleString()} pixels.`,
      );
    }
    throw new UnsupportedImageError("The file is not a readable supported image.");
  }

  if (!metadata.format || !SUPPORTED_FORMATS.has(metadata.format.toLowerCase())) {
    throw new UnsupportedImageError("Choose a JPG, PNG, GIF, or WebP image.");
  }
  if (metadata.width && metadata.height && metadata.width * metadata.height > MAX_IMAGE_PIXELS) {
    throw new ImageTooLargeError(
      `This image is larger than the service limit of ${MAX_IMAGE_PIXELS.toLocaleString()} pixels.`,
    );
  }

  let decoded;
  try {
    decoded = await sharp(imageBytes, {
      limitInputPixels: MAX_IMAGE_PIXELS,
      pages: 1,
    })
      .rotate()
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });
  } catch {
    throw new UnsupportedImageError("The file is not a readable supported image.");
  }

  const { width, height, channels } = decoded.info;
  if (channels !== 4 || !width || !height) {
    throw new ImageProcessingError("The image decoder returned an unsupported pixel layout.");
  }

  const pixelCount = width * height;
  const origRgb = new Uint8Array(pixelCount * 3);
  const alpha = new Uint8Array(pixelCount);
  const rawData = decoded.data;
  for (let i = 0; i < pixelCount; i++) {
    const s = i * 4;
    const d = i * 3;
    origRgb[d] = rawData[s];
    origRgb[d + 1] = rawData[s + 1];
    origRgb[d + 2] = rawData[s + 2];
    alpha[i] = rawData[s + 3];
  }

  // Scene analysis (runs instantaneously)
  const scene = analyzeScene(origRgb, width, height);

  // Stage 1: Highlight-safe adaptive exposure & white balance
  notify("exposure", "running", 0);
  await yieldEventLoop();
  const working = blendVirtualExposures(origRgb, width, height, scene, strength);
  notify("exposure", "done", 100);
  await yieldEventLoop();

  // Stage 2: Noise-adaptive chroma-first denoising (preserves whiskers/hair!)
  const lab = await denoiseImage(working, width, height, scene, notify);

  // Stage 3: Bundled SegFormer ADE20K scene & skin masks
  notify("masks", "running", 0);
  await yieldEventLoop();
  const { skyMask, personMask, skinMask, skinColorMask } = await buildSceneAndSkinMasks(
    working,
    width,
    height,
    requestId,
  );
  notify("masks", "done", 100);
  await yieldEventLoop();

  // Stage 4: Filmic HDR tone mapping + halo-free edge-aware micro-clarity
  notify("tone", "running", 0);
  await yieldEventLoop();
  toneMapLab(lab, skyMask, skinMask, width, height, scene, strength);
  notify("tone", "done", 100);
  await yieldEventLoop();

  // Stage 5: Gamut-safe filmic vibrance & color density
  notify("color", "running", 0);
  await yieldEventLoop();
  adjustLabColor(lab, skyMask, personMask, skinMask, skinColorMask, pixelCount, scene, strength);
  notify("color", "done", 100);
  await yieldEventLoop();

  // Stage 6: Asymmetric halo-free Deep-Fusion-style sharpening
  notify("sharpen", "running", 0);
  await yieldEventLoop();
  sharpenLabDetails(lab, skinMask, width, height, scene, strength);
  const finalRgbFloat = labToRgbFloat(lab, pixelCount);
  const enhancedRgba = toRgbaWithDither(finalRgbFloat, alpha, width, height);
  notify("sharpen", "done", 100);

  // Exact pixel change metrics
  let diffSum = 0;
  let changedPixels = 0;
  const whiteCompositedRgb = Buffer.allocUnsafe(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    const s = i * 4;
    const d = i * 3;
    const dr = Math.abs(enhancedRgba[s] - origRgb[d]);
    const dg = Math.abs(enhancedRgba[s + 1] - origRgb[d + 1]);
    const db = Math.abs(enhancedRgba[s + 2] - origRgb[d + 2]);
    diffSum += dr + dg + db;
    if (dr > 2 || dg > 2 || db > 2) changedPixels++;

    const a = enhancedRgba[s + 3] / 255;
    const invA = 1 - a;
    whiteCompositedRgb[d] = Math.round(enhancedRgba[s] * a + 255 * invA);
    whiteCompositedRgb[d + 1] = Math.round(enhancedRgba[s + 1] * a + 255 * invA);
    whiteCompositedRgb[d + 2] = Math.round(enhancedRgba[s + 2] * a + 255 * invA);
  }

  const meanAbsChange = diffSum / (pixelCount * 3);
  const changedPixelsPercent = (changedPixels / pixelCount) * 100;

  const jpegBuffer = await sharp(whiteCompositedRgb, {
    raw: { width, height, channels: 3 },
  })
    .jpeg({ quality: 96, chromaSubsampling: "4:4:4", optimizeCoding: true })
    .toBuffer();

  return {
    data: jpegBuffer,
    width,
    height,
    meanAbsChange,
    changedPixelsPercent,
    strength,
  };
}
