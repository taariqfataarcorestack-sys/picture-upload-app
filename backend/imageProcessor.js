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
const ESR_TILE_SIZE = 192;
const ESR_TILE_OVERLAP = 16;
const ESR_MAX_WORKING_SIDE = 960;
const MAX_4K_SIDE = 3840;
const RETINEX_BORDER_PAD = 8;

const MODEL_DIR = path.join(__dirname, "..", "models");
const ZERO_DCE_MODEL_PATH = path.join(MODEL_DIR, "zero-dce-pp.onnx");
const RETINEX_MODEL_PATH = path.join(MODEL_DIR, "retinexformer.onnx");
const SCENE_MODEL_PATH = path.join(MODEL_DIR, "segformer_ade20k_quantized.onnx");
const DETAIL_MODEL_PATH = path.join(MODEL_DIR, "realesr-general-x4v3.onnx");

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

// Singleton lazy-loaded ONNX sessions (cached in memory across requests).
const sessionPromises = new Map();

function loadSession(modelPath) {
  if (sessionPromises.has(modelPath)) return sessionPromises.get(modelPath);
  if (!fs.existsSync(modelPath)) {
    return Promise.reject(new Error(`Missing model file: ${path.basename(modelPath)}`));
  }
  const promise = ort.InferenceSession.create(modelPath, {
    executionProviders: ["cpu"],
    intraOpNumThreads: 2,
    executionMode: "sequential",
  }).catch((error) => {
    sessionPromises.delete(modelPath);
    modelHealthCache.set(modelPath, false);
    throw error;
  });
  sessionPromises.set(modelPath, promise);
  return promise;
}

const modelHealthCache = new Map();

/** Returns availability flags for all local ONNX models. */
export function getModelAvailability() {
  const check = (p) => fs.existsSync(p) && modelHealthCache.get(p) !== false;
  return {
    zeroDce: check(ZERO_DCE_MODEL_PATH),
    retinexformer: check(RETINEX_MODEL_PATH),
    segformer: check(SCENE_MODEL_PATH),
    realEsrgan: check(DETAIL_MODEL_PATH),
  };
}

/** Returns true when at least the primary Retinexformer model or SegFormer is bundled. */
export function hasSceneModel() {
  const isOk = (p) => fs.existsSync(p) && modelHealthCache.get(p) !== false;
  return isOk(SCENE_MODEL_PATH) || isOk(RETINEX_MODEL_PATH);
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

function labInSrgbGamut(L, a, b) {
  labToLinearRgbInto(L, a, b, LAB_RGB_SCRATCH);
  const r = LAB_RGB_SCRATCH[0];
  const g = LAB_RGB_SCRATCH[1];
  const bl = LAB_RGB_SCRATCH[2];
  return r >= 0 && r <= 1 && g >= 0 && g <= 1 && bl >= 0 && bl <= 1;
}

function rgbFloatToBytes(rgbFloat, pixelCount) {
  const out = Buffer.allocUnsafe(pixelCount * 3);
  for (let i = 0; i < pixelCount * 3; i++) {
    const v = Math.round(clamp01(rgbFloat[i]) * 255);
    out[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return out;
}

/**
 * Resizes an RGB image to an NCHW float32 tensor in [0, 1] with optional replicate/extend
 * border padding (eliminates edge/magenta transformer fringes) and dimensions snapped
 * to multiples of `align` so U-Net / Transformer skip connections match cleanly.
 */
async function runRgbNetResized(
  modelPath,
  rgbBytes,
  width,
  height,
  maxSide,
  align = 16,
  pad = 0,
) {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const innerW = Math.max(align, Math.round((width * scale) / align) * align);
  const innerH = Math.max(align, Math.round((height * scale) / align) * align);
  const rw = innerW + pad * 2;
  const rh = innerH + pad * 2;

  const { data: resized } = await sharp(rgbBytes, {
    raw: { width, height, channels: 3 },
  })
    .resize(innerW, innerH, { fit: "fill", kernel: "lanczos3" })
    .raw()
    .toBuffer({ resolveWithObject: true });

  let padded = resized;
  if (pad > 0) {
    padded = await sharp(resized, {
      raw: { width: innerW, height: innerH, channels: 3 },
    })
      .extend({
        top: pad,
        bottom: pad,
        left: pad,
        right: pad,
        extendWith: "mirror",
      })
      .raw()
      .toBuffer();
  }

  const plane = rw * rh;
  const input = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const s = i * 3;
    input[i] = padded[s] / 255;
    input[plane + i] = padded[s + 1] / 255;
    input[plane * 2 + i] = padded[s + 2] / 255;
  }

  const session = await loadSession(modelPath);
  const outputs = await session.run({
    [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, rh, rw]),
  });
  const tensor = outputs[session.outputNames[0]];
  const [, , ohFull, owFull] = tensor.dims;
  const outPlaneFull = ohFull * owFull;
  const outData = tensor.data;

  // Crop padding back off so only clean interior pixels are returned.
  const outRgb = Buffer.allocUnsafe(innerW * innerH * 3);
  for (let y = 0; y < innerH; y++) {
    const sy = y + pad;
    const srcRow = sy * owFull + pad;
    const dstRow = y * innerW;
    for (let x = 0; x < innerW; x++) {
      const sp = srcRow + x;
      const d = (dstRow + x) * 3;
      outRgb[d] = Math.round(clamp01(outData[sp]) * 255);
      outRgb[d + 1] = Math.round(clamp01(outData[outPlaneFull + sp]) * 255);
      outRgb[d + 2] = Math.round(clamp01(outData[outPlaneFull * 2 + sp]) * 255);
    }
  }

  return { inputRgb: resized, outputRgb: outRgb, rw: innerW, rh: innerH, ow: innerW, oh: innerH };
}

/**
 * Transfers a neural model's low-frequency RGB residual (`output - input`)
 * smoothly onto the FULL-resolution image so 100% of native sharpness is kept.
 * Supports exposure-anchoring (keeps learned local contrast/color without blasting
 * already well-exposed photos brighter) and chroma/highlight protection.
 */
async function applyResidualAtFullRes(
  workingFloat,
  width,
  height,
  modelResult,
  blend,
  { anchorExposure = 0, protectSaturated = false } = {},
) {
  if (blend <= 0.001) return;
  const pixelCount = width * height;
  const { inputRgb, outputRgb, rw, rh, ow, oh } = modelResult;

  // Measure the model's global luminance lift so well-exposed photos stay rich & unclipped.
  let lumShift = 0;
  if (anchorExposure > 0) {
    const n = rw * rh;
    let inSum = 0;
    let outSum = 0;
    for (let i = 0; i < n * 3; i += 3) {
      inSum += inputRgb[i] * 0.2126 + inputRgb[i + 1] * 0.7152 + inputRgb[i + 2] * 0.0722;
      outSum += outputRgb[i] * 0.2126 + outputRgb[i + 1] * 0.7152 + outputRgb[i + 2] * 0.0722;
    }
    const rawLift = (outSum - inSum) / (n * 255);
    if (rawLift > 0) {
      lumShift = rawLift * anchorExposure;
    }
  }

  const [inUp, outUp] = await Promise.all([
    sharp(inputRgb, { raw: { width: rw, height: rh, channels: 3 } })
      .resize(width, height, { fit: "fill", kernel: "cubic" })
      .raw()
      .toBuffer(),
    sharp(outputRgb, { raw: { width: ow, height: oh, channels: 3 } })
      .resize(width, height, { fit: "fill", kernel: "cubic" })
      .raw()
      .toBuffer(),
  ]);

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const r0 = workingFloat[idx];
    const g0 = workingFloat[idx + 1];
    const b0 = workingFloat[idx + 2];

    let dr = (outUp[idx] - inUp[idx]) / 255 - lumShift;
    let dg = (outUp[idx + 1] - inUp[idx + 1]) / 255 - lumShift;
    let db = (outUp[idx + 2] - inUp[idx + 2]) / 255 - lumShift;

    let localBlend = blend;
    if (protectSaturated) {
      const maxC = Math.max(r0, g0, b0);
      const minC = Math.min(r0, g0, b0);
      const lum = r0 * 0.2126 + g0 * 0.7152 + b0 * 0.0722;
      const chroma = maxC - minC;
      // Strictly protect already-bright highlights (wedding dresses, skin speculars, glossy peppers)
      const hiGuard = 1 - smoothstep(0.54, 0.88, maxC) * 0.84;
      const satGuard = 1 - smoothstep(0.36, 0.82, chroma) * 0.45;
      const dLum = dr * 0.2126 + dg * 0.7152 + db * 0.0722;
      if (dLum > 0) {
        localBlend *= hiGuard * satGuard;
      }
      // Keep deep blacks rich without crushing suits/hair into pure black
      if (lum < 0.14 && dLum < 0) {
        localBlend *= smoothstep(0.02, 0.14, lum) * 0.45;
      }
      // Compress extreme positive push so glossy reds/greens stay jewel-toned
      dr = dr > 0 ? dr * (1 - smoothstep(0.10, 0.35, dr) * 0.55) : dr;
      dg = dg > 0 ? dg * (1 - smoothstep(0.10, 0.35, dg) * 0.55) : dg;
      db = db > 0 ? db * (1 - smoothstep(0.10, 0.35, db) * 0.55) : db;
    }

    workingFloat[idx] = clamp01(r0 + dr * localBlend);
    workingFloat[idx + 1] = clamp01(g0 + dg * localBlend);
    workingFloat[idx + 2] = clamp01(b0 + db * localBlend);
  }
}

/**
 * Stage 1 helper: scene exposure, dynamic range, neutral cast, noise & sharpness metrics.
 */
function analyzeScene(rgb, width, height) {
  const pixelCount = width * height;
  const lumHist = new Uint32Array(256);
  const stride = pixelCount > 250_000 ? Math.floor(pixelCount / 150_000) : 1;

  let total = 0;
  let chromaSum = 0;
  let neutralR = 0;
  let neutralG = 0;
  let neutralB = 0;
  let neutralCount = 0;
  let clippedCount = 0;

  for (let i = 0; i < pixelCount; i += stride) {
    const idx = i * 3;
    const r = rgb[idx];
    const g = rgb[idx + 1];
    const b = rgb[idx + 2];
    const lum = clamp(Math.round(r * 0.2126 + g * 0.7152 + b * 0.0722), 0, 255);
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);

    lumHist[lum]++;
    chromaSum += chroma;
    if (lum >= 242) clippedCount++;
    if (lum > 40 && lum < 225 && chroma < 34) {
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
  const meanChroma = chromaSum / Math.max(1, total);
  const clippedPct = clippedCount / Math.max(1, total);

  // Subsampled gradient & flat-region Laplacian noise estimate
  let gradSum = 0;
  let gradCount = 0;
  let lapSum = 0;
  let lapCount = 0;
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
        lapSum += Math.abs(
          4 * c - lumAt(x - 1, y) - lumAt(x + 1, y) - lumAt(x, y - 1) - lumAt(x, y + 1),
        );
        lapCount++;
      }
    }
  }

  const noiseLevel = lapCount > 20 ? lapSum / lapCount : 0;
  const avgGrad = gradSum / Math.max(1, gradCount);

  // Measure warm/golden ambiance and neon/specular saturated highlights
  let warmSum = 0;
  let neonCount = 0;
  let crushedCount = 0;
  for (let i = 0; i < pixelCount; i += stride) {
    const idx = i * 3;
    const r = rgb[idx];
    const g = rgb[idx + 1];
    const b = rgb[idx + 2];
    const lum = r * 0.2126 + g * 0.7152 + b * 0.0722;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    if (lum > 45 && lum < 210) warmSum += r - b;
    if (lum > 185 && chroma > 58) neonCount++;
    if (lum <= 10) crushedCount++;
  }
  const warmBias = warmSum / Math.max(1, total);
  const neonPct = neonCount / Math.max(1, total);
  const crushedPct = crushedCount / Math.max(1, total);

  // Illuminant-intent white balance: neutralizes green/magenta cast while preserving
  // ~35% of authentic golden-hour or warm tungsten atmosphere (Optics Lab upgrade).
  let wbGains = [1, 1, 1];
  let ambientWarmthPreserved = false;
  if (neutralCount > Math.max(120, total * 0.08)) {
    const avgR = neutralR / neutralCount;
    const avgG = neutralG / neutralCount;
    const avgB = neutralB / neutralCount;
    const gray = (avgR + avgG + avgB) / 3;
    const isWarmScene = warmBias > 9 || avgR > avgB * 1.09;
    ambientWarmthPreserved = isWarmScene;
    const rbBlend = isWarmScene ? 0.14 : 0.28; // keep natural amber warmth intact
    const gBlend = 0.34; // always clean ugly fluorescent green/magenta tint
    wbGains = [
      clamp(1 + (gray / Math.max(1, avgR) - 1) * rbBlend, 0.96, 1.05),
      clamp(1 + (gray / Math.max(1, avgG) - 1) * gBlend, 0.96, 1.04),
      clamp(1 + (gray / Math.max(1, avgB) - 1) * rbBlend, 0.95, 1.05),
    ];
  }

  // Zero-DCE++ is strictly gated to genuinely dark/underexposed images
  const lowLightNeed = p50 < 88 ? clamp((88 - p50) / 56, 0, 1) : 0;
  const vibranceNeed = clamp(1 - (meanChroma - 22) / 52, 0.12, 0.85);
  const sharpenNeed = clamp(1 - (avgGrad - 6) / 22, 0.18, 0.88);
  const p25 = percentile(0.25);
  const p75 = percentile(0.75);
  const longSide = Math.max(width, height);

  // Automatic scene classification (no manual user presets required)
  let sceneProfile = "balanced_scene";
  let profileLabel = "Balanced Daylight";
  if (lowLightNeed > 0.28 || p50 < 72) {
    sceneProfile = neonPct > 0.008 ? "low_light_neon" : "low_light_night";
    profileLabel = neonPct > 0.008 ? "Night Neon" : "Low-Light Scene";
  } else if (p98 > 235 && p10 < 34 && (p90 - p10) > 155) {
    sceneProfile = "high_contrast_hdr";
    profileLabel = "High-Contrast HDR";
  } else if (meanChroma > 54) {
    sceneProfile = "vivid_subject";
    profileLabel = "Vivid Color Scene";
  } else if (p50 > 156 && crushedPct < 0.02) {
    sceneProfile = "high_key_daylight";
    profileLabel = "Bright Daylight";
  }

  // Dynamic enhancement strength calibrated conservatively per scene so well-exposed photos
  // never over-process into chalky highlights, and night scenes keep moody cinematic depth.
  let autoStrength = 0.72;
  if (sceneProfile === "low_light_night" || sceneProfile === "low_light_neon") autoStrength = 0.88;
  else if (sceneProfile === "high_contrast_hdr") autoStrength = 0.82;
  else if (sceneProfile === "vivid_subject") autoStrength = 0.56;
  else if (sceneProfile === "high_key_daylight") autoStrength = 0.52;

  // Automatic Real-ESRGAN resolution & detail restoration policy:
  // Only upscale genuinely small images (<= 900px, below ESR_MAX_WORKING_SIDE so we NEVER
  // downsample real optical pixels before SR) or genuinely soft/blurry inputs (avgGrad < 8.5).
  const canUseEsrgan =
    fs.existsSync(DETAIL_MODEL_PATH) && modelHealthCache.get(DETAIL_MODEL_PATH) !== false;
  let autoOutputScale = "1x";
  let autoDetailBoost = false;
  let upscaleDecision = "Native optical resolution preserved";
  if (canUseEsrgan && longSide <= 900 && width * height * 4 <= MAX_IMAGE_PIXELS) {
    autoOutputScale = "2x";
    autoDetailBoost = true;
    upscaleDecision = "Auto 2x Real-ESRGAN restoration (low-res input)";
  } else if (canUseEsrgan && avgGrad < 8.5 && longSide <= 1600) {
    autoOutputScale = "1x";
    autoDetailBoost = true;
    upscaleDecision = "Auto 1x Real-ESRGAN detail recovery (soft input)";
  }

  return {
    p02,
    p10,
    p25,
    p50,
    p75,
    p90,
    p98,
    dynamicRange: p90 - p10,
    meanChroma,
    warmBias,
    neonPct,
    clippedPct,
    crushedPct,
    noiseLevel,
    avgGrad,
    longSide,
    wbGains,
    ambientWarmthPreserved,
    lowLightNeed,
    vibranceNeed,
    sharpenNeed,
    sceneProfile,
    profileLabel,
    autoStrength,
    autoOutputScale,
    autoDetailBoost,
    upscaleDecision,
  };
}

/**
 * Stage 1: Zero-DCE++ neural low-light curve recovery + gentle neutral WB.
 * On well-exposed photos, skips Zero-DCE++ so bright scenes never turn milky.
 */
async function runLowLightStage(origRgb, workingFloat, width, height, scene, strength, requestId) {
  const [wbR, wbG, wbB] = scene.wbGains;
  const wbStrength = Math.min(1.15, strength);
  const pixelCount = width * height;

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    workingFloat[idx] = clamp01((origRgb[idx] / 255) * (1 + (wbR - 1) * wbStrength));
    workingFloat[idx + 1] = clamp01((origRgb[idx + 1] / 255) * (1 + (wbG - 1) * wbStrength));
    workingFloat[idx + 2] = clamp01((origRgb[idx + 2] / 255) * (1 + (wbB - 1) * wbStrength));
  }

  if (scene.lowLightNeed > 0.05 && fs.existsSync(ZERO_DCE_MODEL_PATH)) {
    try {
      const wbBytes = rgbFloatToBytes(workingFloat, pixelCount);
      const res = await runRgbNetResized(ZERO_DCE_MODEL_PATH, wbBytes, width, height, 384, 16);
      // Keep blend restrained (max ~0.42) so shadows open cleanly without milking blacks
      const dceBlend = clamp(scene.lowLightNeed * 0.34 * strength, 0, 0.45);
      await applyResidualAtFullRes(workingFloat, width, height, res, dceBlend);
    } catch (error) {
      console.warn(`[${requestId}] Zero-DCE++ fallback:`, error?.message || error);
    }
  }
}

function tileStarts(length, tileSize = TILE_SIZE, overlap = TILE_OVERLAP) {
  if (length <= tileSize) return [0];
  const step = tileSize - overlap * 2;
  const starts = [];
  for (let s = 0; s <= length - tileSize; s += step) {
    starts.push(s);
  }
  const finalStart = length - tileSize;
  if (starts[starts.length - 1] !== finalStart) starts.push(finalStart);
  return starts;
}

function buildTileWeights(tileH, tileW, y, x, height, width, overlap = TILE_OVERLAP) {
  const weights = new Float32Array(tileH * tileW);
  weights.fill(1);
  if (y > 0) {
    for (let r = 0; r < overlap && r < tileH; r++) {
      const w = r / overlap;
      const off = r * tileW;
      for (let c = 0; c < tileW; c++) weights[off + c] *= w;
    }
  }
  if (y + tileH < height) {
    for (let r = 0; r < overlap && r < tileH; r++) {
      const w = r / overlap;
      const off = (tileH - 1 - r) * tileW;
      for (let c = 0; c < tileW; c++) weights[off + c] *= w;
    }
  }
  if (x > 0) {
    for (let r = 0; r < tileH; r++) {
      const off = r * tileW;
      for (let c = 0; c < overlap && c < tileW; c++) weights[off + c] *= c / overlap;
    }
  }
  if (x + tileW < width) {
    for (let r = 0; r < tileH; r++) {
      const off = r * tileW;
      for (let c = 0; c < overlap && c < tileW; c++) weights[off + (tileW - 1 - c)] *= c / overlap;
    }
  }
  return weights;
}

/**
 * Stage 2: Fast chroma-first edge-preserving denoiser (overlapped 256px tiles).
 * Strips color noise speckles in shadows while keeping crisp luminance detail intact.
 */
async function denoiseChromaFirst(rgbFloat, width, height, scene, notify) {
  notify("denoise", "running", 0);
  const pixelCount = width * height;
  const lab = rgbFloatToLab(rgbFloat, pixelCount);

  const startsY = tileStarts(height);
  const startsX = tileStarts(width);
  const totalTiles = startsY.length * startsX.length;

  const accA = new Float32Array(pixelCount);
  const accB = new Float32Array(pixelCount);
  const wSum = new Float32Array(pixelCount);

  const cSigma = clamp(3.2 + scene.noiseLevel * 1.4, 3.2, 10.5);
  const cDenom = 2 * cSigma * cSigma;
  const chromaBlend = clamp(0.32 + scene.noiseLevel * 0.08, 0.32, 0.78);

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

          let sA = ca;
          let sB = cb;
          let wC = 1.0;

          const addNeighbor = (ni, sp) => {
            const dL = lab[ni] - cL;
            const dA = lab[ni + 1] - ca;
            const dB = lab[ni + 2] - cb;
            const wc = sp * Math.exp(-(dL * dL * 0.25 + dA * dA + dB * dB) / cDenom);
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
    const shadowBoost = 1 + 0.3 * (1 - smoothstep(10, 42, lab[idx]));
    const cb = clamp(chromaBlend * shadowBoost, 0.25, 0.82);
    lab[idx + 1] = lab[idx + 1] * (1 - cb) + (accA[i] / w) * cb;
    lab[idx + 2] = lab[idx + 2] * (1 - cb) + (accB[i] / w) * cb;
  }

  const cleanFloat = labToRgbFloat(lab, pixelCount);
  notify("denoise", "done", 100);
  return cleanFloat;
}

/**
 * Stage 3: Retinexformer FiveK neural retouching (Apache-2.0, MIT-Adobe FiveK).
 * Mirror-pads edges to avoid border fringes, then transfers its learned local
 * tone & color residual onto the FULL-resolution photo while exposure-anchoring
 * already-bright images so glossy colors stay deep, rich, and never blown out.
 */
async function runRetinexformerStage(workingFloat, width, height, scene, strength, requestId) {
  if (!fs.existsSync(RETINEX_MODEL_PATH)) {
    return { applied: false };
  }
  try {
    const pixelCount = width * height;
    const inBytes = rgbFloatToBytes(workingFloat, pixelCount);
    const res = await runRgbNetResized(
      RETINEX_MODEL_PATH,
      inBytes,
      width,
      height,
      384,
      16,
      RETINEX_BORDER_PAD,
    );

    // Dark photos (p50 < 85) get substantial FiveK shadow lift (anchorExposure ~ 0).
    // Well-exposed/bright photos (p50 >= 115) fully anchor exposure (1.0) and dial back blend
    // so skin, white fabric, and glossy reds/greens stay rich and unclipped.
    const wellExposed = smoothstep(82, 118, scene.p50);
    const anchorExposure = wellExposed * 1.0;
    const satSceneFactor = 1 - smoothstep(38, 82, scene.meanChroma) * 0.34;
    const expBlendFactor = 1 - wellExposed * 0.32;
    const blend = clamp(strength * 0.68 * satSceneFactor * expBlendFactor, 0.22, 0.78);

    await applyResidualAtFullRes(workingFloat, width, height, res, blend, {
      anchorExposure,
      protectSaturated: true,
    });
    return { applied: true, blend };
  } catch (error) {
    console.warn(`[${requestId}] Retinexformer fallback:`, error?.message || error);
    return { applied: false };
  }
}

/**
 * Stage 3b: True linear-light, dual-scale monotonic tone mapping + semantic relighting.
 * - Operates in linear RGB luminance (no gamma hue twist or chalky skin blow-out).
 * - Automatically expands flat/hazy photos to velvety blacks & clean highlights.
 * - Uses a TRUE C1-continuous hyperbolic highlight shoulder (slope <= 1.0 everywhere).
 * - When SegFormer detects a backlit portrait, independently lifts the subject (+EV)
 *   and gently tucks down the bright background/sky so faces look lit by a reflector.
 * - Applies dual-scale halo-clamped local contrast (fine + macro) for 3D glass pop.
 */
function applyLocalLaplacianToneMap(
  workingFloat,
  width,
  height,
  scene,
  strength,
  { skyMask = null, personMask = null, sceneStats = null } = {},
) {
  const pixelCount = width * height;
  const linR = new Float32Array(pixelCount);
  const linG = new Float32Array(pixelCount);
  const linB = new Float32Array(pixelCount);
  const lum = new Float32Array(pixelCount);

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const r = srgbToLinearScalar(clamp01(workingFloat[idx]));
    const g = srgbToLinearScalar(clamp01(workingFloat[idx + 1]));
    const b = srgbToLinearScalar(clamp01(workingFloat[idx + 2]));
    linR[i] = r;
    linG[i] = g;
    linB[i] = b;
    lum[i] = r * 0.2126 + g * 0.7152 + b * 0.0722;
  }

  // Dual-scale edge-preserving luminance decomposition (macro tone + micro texture)
  const macroSigma = clamp(Math.min(width, height) / 42, 4.0, 18.0);
  const microSigma = clamp(Math.min(width, height) / 170, 1.4, 6.0);
  const macroBase = gaussianBlur1D(lum, width, height, macroSigma);
  const microBase = gaussianBlur1D(lum, width, height, microSigma);

  // Measure linear-light percentiles to auto-balance flat vs. high-contrast scenes
  const isFlatHazy = scene.dynamicRange < 150 && scene.p10 > 24 && scene.p90 < 228;
  const isBacklit = Boolean(sceneStats?.isBacklitPortrait);
  const shadowLiftEV = clamp(
    (scene.lowLightNeed * 0.62 + (scene.dynamicRange > 160 ? 0.30 : 0.08) + (isBacklit ? 0.28 : 0)) *
      Math.min(1.0, strength),
    0.04,
    0.78,
  );
  // Subtle black anchor to remove hazy veil while keeping dark suits/night shadows velvety
  const isNight = scene.sceneProfile === "low_light_night" || scene.sceneProfile === "low_light_neon";
  const blackFloor = isFlatHazy
    ? clamp((scene.p02 / 255) * 0.32, 0.0, 0.024)
    : isNight
      ? 0.008
      : 0.003;
  const highlightRolloff = clamp(0.32 + scene.clippedPct * 5.2 + scene.neonPct * 8.5, 0.30, 0.90);

  // C1-continuous filmic knee in linear luminance (1.0 == display white)
  const knee = scene.lowLightNeed > 0.25 ? 0.50 : 0.58;
  const span = 1 - knee;
  const shoulderK = 0.60 + highlightRolloff * 1.15;

  // Dual-scale local contrast gains (clamped strictly against white/black edge halos)
  const macroClarity = clamp((isFlatHazy ? 0.22 : 0.16) * Math.min(1.05, strength), 0.08, 0.26);
  const microClarity = clamp((isFlatHazy ? 0.19 : 0.15) * Math.min(1.05, strength), 0.07, 0.22);

  // Gentle S-contrast pivot around middle gray (0.18 linear) for Leica/Hasselblad dimensional pop
  const contrastPower = isFlatHazy ? 1.12 : isNight ? 1.07 : scene.dynamicRange > 185 ? 0.99 : 1.06;
  const midPivot = 0.18;

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const origL = lum[i];
    if (origL <= 1e-5) continue;

    const bMacro = Math.max(macroBase[i], 0.0015);
    const bMicro = Math.max(microBase[i], 0.0015);

    // Gentle shadow lift in linear space
    const shadowMask = Math.pow(1 - clamp01(bMacro / 0.55), 2.2);
    let mapped = bMacro * Math.pow(2, shadowLiftEV * 0.45 * shadowMask);

    // Semantic backlit portrait relighting: lift subject, pull back bright sky/background
    if (isBacklit && personMask) {
      const p = clamp01(personMask[i]);
      const subjectLiftEV = 0.36 * p * (1 - smoothstep(0.45, 0.85, bMacro));
      mapped *= Math.pow(2, subjectLiftEV);
      if (skyMask) {
        const s = clamp01(skyMask[i]);
        const skyPullEV = -0.22 * s * smoothstep(0.28, 0.85, bMacro);
        mapped *= Math.pow(2, skyPullEV);
      }
    } else if (skyMask && scene.clippedPct > 0.008) {
      const s = clamp01(skyMask[i]);
      const skyPullEV = -0.14 * s * smoothstep(0.40, 0.90, bMacro);
      mapped *= Math.pow(2, skyPullEV);
    }

    // Subtle filmic black floor expansion (removes hazy veil cleanly)
    if (blackFloor > 0.001) {
      mapped = Math.max(0, (mapped - blackFloor * 0.35) / (1 - blackFloor * 0.35));
    }

    // Gentle linear contrast around 18% middle gray (gives Leica/Hasselblad presence)
    const pivotScale = Math.pow(Math.max(mapped, 1e-6) / midPivot, contrastPower) * midPivot;
    mapped = mapped * 0.65 + pivotScale * 0.35;

    // Preserve 100% of native edge contrast via multiplicative ratios (no erased leaf/neon edges!)
    const personAmt = personMask ? clamp01(personMask[i]) : 0;
    const microWeight = 1 - personAmt * 0.35;
    const macroBaseRatio = bMicro / bMacro;
    const microBaseRatio = origL / bMicro;
    const macroBoost = clamp(
      Math.pow(clamp(macroBaseRatio, 0.35, 2.8), macroClarity * (1 - personAmt * 0.25)),
      0.86,
      1.16,
    );
    const microBoost = clamp(
      Math.pow(clamp(microBaseRatio, 0.35, 2.8), microClarity * microWeight),
      0.84,
      1.18,
    );

    let newL = mapped * macroBaseRatio * macroBoost * microBaseRatio * microBoost;

    // TRUE C1-continuous filmic highlight shoulder applied AFTER detail restoration:
    // slope <= 1.0 everywhere, ZERO clipped highlights, ZERO erased sharp edges!
    if (newL > knee) {
      const excess = newL - knee;
      newL = knee + (span * Math.tanh((excess * shoulderK) / span)) / shoulderK;
    }
    newL = clamp01(newL);

    const ratio = clamp(newL / origL, 0.62, 1.85);
    // Preserve hue & avoid over-saturating lifted shadows by mixing slightly toward luminance gain
    const gain = 1 + (ratio - 1) * 0.92;
    const outR = clamp01(linR[i] * gain);
    const outG = clamp01(linG[i] * gain);
    const outB = clamp01(linB[i] * gain);

    workingFloat[idx] = linearToSrgbScalar(outR);
    workingFloat[idx + 1] = linearToSrgbScalar(outG);
    workingFloat[idx + 2] = linearToSrgbScalar(outB);
  }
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
 * Joint-edge guided mask softener: smooths mask edges while respecting native luminance
 * boundaries so backlit hair strands and architectural rooflines never produce glow halos.
 */
function edgeGuidedMaskSmooth(mask, lumGuide, width, height) {
  const out = new Float32Array(width * height);
  const sigmaSpace = 1 / (2 * 1.4 * 1.4);
  const sigmaRange = 1 / (2 * 0.065 * 0.065);
  for (let y = 0; y < height; y++) {
    const y0 = y > 0 ? y - 1 : 0;
    const y1 = y < height - 1 ? y + 1 : height - 1;
    for (let x = 0; x < width; x++) {
      const x0 = x > 0 ? x - 1 : 0;
      const x1 = x < width - 1 ? x + 1 : width - 1;
      const p = y * width + x;
      const cL = lumGuide[p];
      let acc = mask[p];
      let wSum = 1.0;

      const add = (ni, d2) => {
        const dl = lumGuide[ni] - cL;
        const w = Math.exp(-d2 * sigmaSpace - dl * dl * sigmaRange);
        acc += mask[ni] * w;
        wSum += w;
      };

      add(y0 * width + x, 1);
      add(y1 * width + x, 1);
      add(y * width + x0, 1);
      add(y * width + x1, 1);
      add(y0 * width + x0, 2);
      add(y0 * width + x1, 2);
      add(y1 * width + x0, 2);
      add(y1 * width + x1, 2);
      out[p] = acc / wSum;
    }
  }
  return out;
}

/**
 * Stage 4: Bundled SegFormer ADE20K scene, foliage & person segmentation with
 * joint-edge guided matting (eliminates backlit hair halos and crunchy oil-painting leaves).
 */
async function buildSceneAndSkinMasks(rgbFloat, width, height, requestId) {
  const pixelCount = width * height;
  let skyMask = new Float32Array(pixelCount);
  let personMask = new Float32Array(pixelCount);
  let foliageMask = new Float32Array(pixelCount);
  const skinColorMask = computeSkinColorMask(rgbFloat, width, height);

  const lumGuide = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    lumGuide[i] = rgbFloat[idx] * 0.2126 + rgbFloat[idx + 1] * 0.7152 + rgbFloat[idx + 2] * 0.0722;
  }

  try {
    const session = await loadSession(SCENE_MODEL_PATH);
    const maskRgb = rgbFloatToBytes(rgbFloat, pixelCount);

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

    const outputs = await session.run({
      [session.inputNames[0]]: new ort.Tensor("float32", inputData, [1, 3, size, size]),
    });
    const logits = outputs[session.outputNames[0]];

    if (logits?.dims?.length === 4) {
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
          else if (cls === 4 || cls === 9 || cls === 17 || cls === 66 || cls === 72) {
            foliageMask[dstRow + x] = 1;
          }
        }
      }

      const sigma = clamp(Math.max(width, height) / 1800, 0.8, 2.0);
      skyMask = edgeGuidedMaskSmooth(gaussianBlur1D(skyMask, width, height, sigma), lumGuide, width, height);
      personMask = edgeGuidedMaskSmooth(gaussianBlur1D(personMask, width, height, sigma), lumGuide, width, height);
      foliageMask = gaussianBlur1D(foliageMask, width, height, sigma);
    }
  } catch (error) {
    console.warn(`[${requestId}] SegFormer mask fallback:`, error?.message || error);
  }

  const skinMask = new Float32Array(pixelCount);
  let personLumSum = 0;
  let personCount = 0;
  let bgLumSum = 0;
  let bgCount = 0;
  let foliageCount = 0;
  let skyCount = 0;

  for (let i = 0; i < pixelCount; i++) {
    skinMask[i] = clamp01(personMask[i] * skinColorMask[i]);
    if (personMask[i] > 0.5) {
      personLumSum += lumGuide[i];
      personCount++;
    } else {
      bgLumSum += lumGuide[i];
      bgCount++;
    }
    if (foliageMask[i] > 0.5) foliageCount++;
    if (skyMask[i] > 0.5) skyCount++;
  }

  const personCoverage = personCount / Math.max(1, pixelCount);
  const foliageCoverage = foliageCount / Math.max(1, pixelCount);
  const skyCoverage = skyCount / Math.max(1, pixelCount);
  const personMeanLum = personCount > 0 ? personLumSum / personCount : 0;
  const bgMeanLum = bgCount > 0 ? bgLumSum / bgCount : 0;
  const isBacklitPortrait =
    personCoverage > 0.04 && bgMeanLum - personMeanLum > 0.11 && skyCoverage > 0.05;

  return {
    skyMask,
    personMask,
    skinMask,
    foliageMask,
    skinColorMask,
    sceneStats: { personCoverage, foliageCoverage, skyCoverage, isBacklitPortrait },
  };
}

/** Computes target output dimensions for `1x` or `2x` (max 3840px long side, <= 24 MP). */
function computeTargetDimensions(width, height, outputScale) {
  const longSide = Math.max(width, height);
  let targetW = width;
  let targetH = height;

  if (outputScale === "2x") {
    const scale = Math.min(2, MAX_4K_SIDE / longSide);
    targetW = Math.round(width * scale);
    targetH = Math.round(height * scale);
  }

  // Always enforce the 24 MP memory safety ceiling
  if (targetW * targetH > MAX_IMAGE_PIXELS) {
    const capScale = Math.sqrt(MAX_IMAGE_PIXELS / (targetW * targetH));
    targetW = Math.max(1, Math.floor(targetW * capScale));
    targetH = Math.max(1, Math.floor(targetH * capScale));
  }
  return { targetW, targetH };
}

/**
 * Stage 5: Compact Real-ESRGAN General v3 tiled neural detail restoration & upscaling.
 * Runs 4x super-resolution on overlapping tiles (capped working resolution for CPU speed),
 * then blends photorealistically onto the target dimensions (`1x` or `2x`).
 */
async function runDetailRestoreStage(
  workingFloat,
  skinMask,
  width,
  height,
  targetW,
  targetH,
  strength,
  notify,
  requestId,
) {
  if (!fs.existsSync(DETAIL_MODEL_PATH)) {
    return null;
  }
  try {
    const session = await loadSession(DETAIL_MODEL_PATH);
    const inBytes = rgbFloatToBytes(workingFloat, width * height);

    const scale = Math.min(1, ESR_MAX_WORKING_SIDE / Math.max(width, height));
    const rw = Math.max(32, Math.round(width * scale));
    const rh = Math.max(32, Math.round(height * scale));
    const { data: src } = await sharp(inBytes, { raw: { width, height, channels: 3 } })
      .resize(rw, rh, { fit: "fill", kernel: "lanczos3" })
      .raw()
      .toBuffer({ resolveWithObject: true });

    const outW = rw * 4;
    const outH = rh * 4;
    const accR = new Float32Array(outW * outH);
    const accG = new Float32Array(outW * outH);
    const accB = new Float32Array(outW * outH);
    const wSum = new Float32Array(outW * outH);

    const startsY = tileStarts(rh, ESR_TILE_SIZE, ESR_TILE_OVERLAP);
    const startsX = tileStarts(rw, ESR_TILE_SIZE, ESR_TILE_OVERLAP);
    const totalTiles = startsY.length * startsX.length;
    let tileNumber = 0;

    for (const sy of startsY) {
      const tileH = Math.min(ESR_TILE_SIZE, rh - sy);
      for (const sx of startsX) {
        const tileW = Math.min(ESR_TILE_SIZE, rw - sx);
        tileNumber++;

        const plane = tileW * tileH;
        const tileInp = new Float32Array(3 * plane);
        for (let ty = 0; ty < tileH; ty++) {
          const srcRow = ((sy + ty) * rw + sx) * 3;
          const dstRow = ty * tileW;
          for (let tx = 0; tx < tileW; tx++) {
            const s = srcRow + tx * 3;
            const d = dstRow + tx;
            tileInp[d] = src[s] / 255;
            tileInp[plane + d] = src[s + 1] / 255;
            tileInp[plane * 2 + d] = src[s + 2] / 255;
          }
        }

        const outputs = await session.run({
          [session.inputNames[0]]: new ort.Tensor("float32", tileInp, [1, 3, tileH, tileW]),
        });
        const outData = outputs[session.outputNames[0]].data;

        const oTileW = tileW * 4;
        const oTileH = tileH * 4;
        const oPlane = oTileW * oTileH;
        const oSy = sy * 4;
        const oSx = sx * 4;
        const tileWeights = buildTileWeights(oTileH, oTileW, oSy, oSx, outH, outW, ESR_TILE_OVERLAP * 4);

        for (let ty = 0; ty < oTileH; ty++) {
          const gy = oSy + ty;
          const gRow = gy * outW + oSx;
          const tRow = ty * oTileW;
          for (let tx = 0; tx < oTileW; tx++) {
            const p = gRow + tx;
            const tp = tRow + tx;
            const tw = tileWeights[tp];
            accR[p] += clamp01(outData[tp]) * tw;
            accG[p] += clamp01(outData[oPlane + tp]) * tw;
            accB[p] += clamp01(outData[oPlane * 2 + tp]) * tw;
            wSum[p] += tw;
          }
        }

        notify("detail", "running", (tileNumber / totalTiles) * 100);
        await yieldEventLoop();
      }
    }

    const upRgb = Buffer.allocUnsafe(outW * outH * 3);
    for (let i = 0; i < outW * outH; i++) {
      const w = wSum[i] > 0 ? wSum[i] : 1;
      const d = i * 3;
      upRgb[d] = Math.round(clamp01(accR[i] / w) * 255);
      upRgb[d + 1] = Math.round(clamp01(accG[i] / w) * 255);
      upRgb[d + 2] = Math.round(clamp01(accB[i] / w) * 255);
    }

    const isUpscale = targetW !== width || targetH !== height;
    const [restored, lanczosBase] = await Promise.all([
      sharp(upRgb, { raw: { width: outW, height: outH, channels: 3 } })
        .resize(targetW, targetH, { fit: "fill", kernel: "lanczos3" })
        .raw()
        .toBuffer(),
      isUpscale
        ? sharp(inBytes, { raw: { width, height, channels: 3 } })
            .resize(targetW, targetH, { fit: "fill", kernel: "lanczos3" })
            .raw()
            .toBuffer()
        : Promise.resolve(inBytes),
    ]);

    // Clean neural blend when upscaling genuinely small photos; avoid waxy skin
    const baseBlend = isUpscale
      ? clamp(0.54 + strength * 0.12, 0.56, 0.78)
      : clamp(0.28 + strength * 0.20, 0.32, 0.60);
    const outFloat = new Float32Array(targetW * targetH * 3);
    for (let y = 0; y < targetH; y++) {
      const sy = Math.min(height - 1, Math.floor((y * height) / targetH));
      for (let x = 0; x < targetW; x++) {
        const sx = Math.min(width - 1, Math.floor((x * width) / targetW));
        const b = baseBlend * (1 - clamp01(skinMask[sy * width + sx]) * 0.38);
        const invB = 1 - b;
        const d = (y * targetW + x) * 3;
        outFloat[d] = clamp01((lanczosBase[d] / 255) * invB + (restored[d] / 255) * b);
        outFloat[d + 1] = clamp01((lanczosBase[d + 1] / 255) * invB + (restored[d + 1] / 255) * b);
        outFloat[d + 2] = clamp01((lanczosBase[d + 2] / 255) * invB + (restored[d + 2] / 255) * b);
      }
    }
    return outFloat;
  } catch (error) {
    console.warn(`[${requestId}] Real-ESRGAN fallback:`, error?.message || error);
    return null;
  }
}

function deterministicMicroGrain(x, y) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  n = n ^ (n >>> 16);
  return ((n >>> 0) / 4294967295) * 2 - 1;
}

/**
 * Stage 6: OkLab/AgX perceptual highlight desaturation + sky/skin/foliage-safe finish,
 * overshoot-clamped optical sharpening, calibrated natural micro-grain, and 8×8 Bayer dither.
 */
function finishLabAndDither(
  workingFloat,
  alpha,
  skyMask,
  personMask,
  skinMask,
  foliageMask,
  skinColorMask,
  width,
  height,
  scene,
  strength,
  detailBoostApplied,
) {
  const pixelCount = width * height;

  // Step 6a: OkLab / AgX-inspired perceptual highlight desaturation — engages ONLY near
  // specular/clipped/neon highlights so bright peppers, skin, and dresses stay rich & glossy.
  const hasHotHighlights = scene.neonPct > 0.005 || scene.clippedPct > 0.015;
  const okStart = hasHotHighlights ? 0.74 : 0.83;
  const okSpan = 1 - okStart;
  const desatStrength = clamp(0.08 + scene.neonPct * 18 + scene.clippedPct * 5.0, 0.08, 0.78);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const r = srgbToLinearScalar(clamp01(workingFloat[idx]));
    const g = srgbToLinearScalar(clamp01(workingFloat[idx + 1]));
    const b = srgbToLinearScalar(clamp01(workingFloat[idx + 2]));

    // RGB -> LMS -> OkLab cube roots (Björn Ottosson exact matrices)
    const l = Math.cbrt(Math.max(0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b));
    const m = Math.cbrt(Math.max(0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b));
    const s = Math.cbrt(Math.max(0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b));

    const okL = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    let okA = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    let okB = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;

    if (okL > okStart) {
      const hiT = clamp((okL - okStart) / okSpan, 0, 1);
      const roll = 1 - hiT * hiT * desatStrength * 0.65;
      okA *= roll;
      okB *= roll;

      const l2 = okL + 0.3963377774 * okA + 0.2158037573 * okB;
      const m2 = okL - 0.1055613458 * okA - 0.0638541728 * okB;
      const s2 = okL - 0.0894841775 * okA - 1.2914855480 * okB;
      const l3 = l2 * l2 * l2;
      const m3 = m2 * m2 * m2;
      const s3 = s2 * s2 * s2;

      workingFloat[idx] = clamp01(linearToSrgbScalar(4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3));
      workingFloat[idx + 1] = clamp01(linearToSrgbScalar(-1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3));
      workingFloat[idx + 2] = clamp01(linearToSrgbScalar(-0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3));
    }
  }

  // Step 6b: Hasselblad/Leica-inspired semantic color science & subtractive film density
  const lab = rgbFloatToLab(workingFloat, pixelCount);
  const strC = Math.min(1.1, strength);
  const skyDepth = 0.048 * strC;
  const skyBoost = 0.14 * strC;
  const skyCoolB = -1.15 * strC;
  const vibBoost = (0.045 + scene.vibranceNeed * 0.085) * strC;
  const skinWarmA = 0.42 * strC;
  const skinWarmB = 0.56 * strC;
  const hasPortrait = Boolean(personMask) && scene.sceneProfile === "backlit_portrait";

  // Subtle editorial vignette center (gentle 4-6% edge falloff mimicking fast prime glass)
  const vigCx = width * 0.5;
  const vigCy = height * (hasPortrait ? 0.44 : 0.48);
  const vigMaxDistSq = vigCx * vigCx + vigCy * vigCy;
  const vigStrength = scene.lowLightNeed > 0.35 ? 0.035 : 0.055;

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const L = lab[idx];
    const a = lab[idx + 1];
    const b = lab[idx + 2];
    const sky = clamp01(skyMask[i]);
    const skin = clamp01(Math.max(skinMask[i], personMask[i] * skinColorMask[i]));
    const foliage = clamp01(foliageMask[i]);
    const chroma = Math.hypot(a, b);

    // 1. Polarizer-style sky density ONLY on cool/neutral sky (keeps golden sunsets pure gold!)
    const coolSkyGate = 1 - smoothstep(4, 18, b);
    const skyActive = sky * coolSkyGate;
    const skyDarken = skyDepth * skyActive * smoothstep(34, 86, L) * 100;

    // 2. Subtractive color density (film-like depth): richer colors get slightly deeper, never neon
    const richColorMask = smoothstep(20, 62, chroma) * (1 - skin * 0.72) * (1 - smoothstep(82, 96, L));
    const filmDensity = richColorMask * 2.1 * strC;

    // 3. Subtle prime-lens edge vignette (draws the eye naturally to the subject)
    const py = Math.floor(i / width);
    const px = i - py * width;
    const dx = px - vigCx;
    const dy = py - vigCy;
    const r2 = (dx * dx + dy * dy) / vigMaxDistSq;
    const vignette = Math.pow(clamp01(r2), 1.65) * vigStrength * 100 * (1 - skin * 0.85);

    // 4. Gentle portrait glow: micro-lift shadow-side skin while keeping bright ivory dresses pure
    const skinLumaLift = skin * smoothstep(18, 62, L) * (1 - smoothstep(72, 90, L)) * 1.45 * strC;
    const newL = clamp(L - skyDarken - filmDensity - vignette + skinLumaLift, 0, 100);

    // 5. Color richness: gentle muted-tone vibrance + lush cinema emerald foliage + clean skin
    const vibMask = 1 - smoothstep(18, 52, chroma);
    const vib = (vibBoost * vibMask + skyBoost * skyActive) * (1 - skin * 0.88) * (1 - foliage * 0.58);

    // Shift radioactive yellow-green foliage slightly cooler & deeper (cinema glass look)
    const foliageShiftA = -1.25 * foliage * smoothstep(8, 28, chroma) * strC;
    const foliageShiftB = -1.1 * foliage * smoothstep(12, 36, b) * strC;

    // Subtle filmic split: ultra-clean cool-neutral deep shadows, clean warm-neutral mid-highs
    const shadowSplit = smoothstep(32, 8, L) * (1 - skin) * 0.35 * strC;
    const highlightSplit = smoothstep(66, 90, L) * (1 - skyActive) * (1 - smoothstep(92, 99, L)) * 0.25 * strC;

    let outA =
      a * (1 + vib) * (1 - skin) +
      (a * 0.985 + skinWarmA) * skin +
      foliageShiftA;
    let outB =
      (b * (1 + vib) + skyCoolB * skyActive * (1 - skin)) * (1 - skin) +
      (b * 0.985 + skinWarmB) * skin +
      foliageShiftB -
      shadowSplit +
      highlightSplit;

    if (!labInSrgbGamut(newL, outA, outB)) {
      let lo = 0;
      let hi = 1;
      for (let step = 0; step < 6; step++) {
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

  // Step 6c: Dual-frequency overshoot-clamped optical capture sharpening (PSF-inspired glass bite)
  if (!detailBoostApplied) {
    const lum = new Float32Array(pixelCount);
    for (let i = 0; i < pixelCount; i++) lum[i] = lab[i * 3] / 100;
    const fineBlur = gaussianBlur1D(lum, width, height, 0.65);
    const microBlur = gaussianBlur1D(lum, width, height, 1.85);
    const fineGain = (0.28 + scene.sharpenNeed * 0.34) * Math.min(1.08, strength);
    const microGain = 0.14 * Math.min(1.08, strength);
    const posCap = 0.012 * Math.min(1.05, strength); // crisp eyelashes/lace without white halos
    const negCap = 0.016 * Math.min(1.05, strength);
    const noiseFloor = 0.018 + clamp(scene.noiseLevel * 0.0045, 0, 0.032);

    for (let y = 0; y < height; y++) {
      const yPrev = y > 0 ? y - 1 : 0;
      const yNext = y < height - 1 ? y + 1 : height - 1;
      for (let x = 0; x < width; x++) {
        const xPrev = x > 0 ? x - 1 : 0;
        const xNext = x < width - 1 ? x + 1 : width - 1;
        const p = y * width + x;
        const gx =
          -lum[yPrev * width + xPrev] + lum[yPrev * width + xNext] -
          2 * lum[y * width + xPrev] + 2 * lum[y * width + xNext] -
          lum[yNext * width + xPrev] + lum[yNext * width + xNext];
        const gy =
          -lum[yPrev * width + xPrev] - 2 * lum[yPrev * width + x] - lum[yPrev * width + xNext] +
          lum[yNext * width + xPrev] + 2 * lum[yNext * width + x] + lum[yNext * width + xNext];
        const mask =
          smoothstep(noiseFloor, 0.14, Math.hypot(gx, gy)) *
          (1 - smoothstep(0.84, 0.96, lum[p])) *
          (1 - clamp01(skinMask[p]) * 0.86) *
          (1 - clamp01(foliageMask[p]) * 0.54) *
          (1 - clamp01(skyMask[p]) * 0.92);
        const fine = clamp(lum[p] - fineBlur[p], -negCap, posCap);
        const micro = clamp(fineBlur[p] - microBlur[p], -negCap * 0.8, posCap * 0.8);
        lab[p * 3] = clamp01(lum[p] + (fine * fineGain + micro * microGain) * mask) * 100;
      }
    }
  }

  // Step 6d: Calibrated monochrome film grain floor (prevents waxy shadows) + 8x8 Bayer dither
  const grainAmp = scene.noiseLevel > 2.4 ? clamp((scene.noiseLevel - 2.0) * 0.30, 0.35, 1.25) : 0.32;
  const finalRgbFloat = labToRgbFloat(lab, pixelCount);
  const rgba = new Uint8Array(pixelCount * 4);
  for (let y = 0; y < height; y++) {
    const by = (y & 7) << 3;
    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      const a = alpha[p];
      const dst = p * 4;
      if (a === 0) {
        rgba[dst + 3] = 0;
        continue;
      }
      const dither = (BAYER_8X8[by + (x & 7)] + 0.5) / 64 - 0.5;
      const grain = deterministicMicroGrain(x, y) * grainAmp;
      const src = p * 3;
      rgba[dst] = clamp(Math.round(clamp01(finalRgbFloat[src]) * 255 + dither + grain), 0, 255);
      rgba[dst + 1] = clamp(Math.round(clamp01(finalRgbFloat[src + 1]) * 255 + dither + grain), 0, 255);
      rgba[dst + 2] = clamp(Math.round(clamp01(finalRgbFloat[src + 2]) * 255 + dither + grain), 0, 255);
      rgba[dst + 3] = a;
    }
  }
  return rgba;
}

/**
 * Runs the six-stage local neural photo enhancement pipeline in memory.
 *
 * Stages:
 *  1. `exposure` — Scene analysis, neutral white balance & Zero-DCE++ low-light curves
 *  2. `denoise`  — Chroma-first edge-preserving noise cleanup (256px tiles)
 *  3. `retinex`  — Retinexformer MIT-Adobe FiveK neural retouch (residual transfer)
 *  4. `masks`    — SegFormer ADE20K sky/person + YCbCr skin masks
 *  5. `detail`   — Autonomous Real-ESRGAN General v3 detail/2x gating
 *  6. `finish`   — OkLab/AgX highlight roll-off, clamped sharpening, grain/dither & 4:4:4 JPEG
 *
 * @param {Buffer} imageBytes Raw uploaded image bytes (JPG, PNG, GIF, or WebP).
 * @param {string} [requestId="unknown"] Correlation ID used for fallback warnings.
 * @param {((stage: string, status: string, percent?: number | null) => void) | null} [progressCallback=null]
 */
export async function enhanceImage(
  imageBytes,
  requestId = "unknown",
  progressCallback = null,
) {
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
      .toColorspace("srgb")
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

  const scene = analyzeScene(origRgb, width, height);
  const strength = scene.autoStrength;
  const outputScale = scene.autoOutputScale;
  const detailBoost = scene.autoDetailBoost;
  const { targetW, targetH } = computeTargetDimensions(width, height, outputScale);
  const workingFloat = new Float32Array(pixelCount * 3);

  // Stage 1: Scene diagnosis, illuminant-intent WB & Zero-DCE++ (dark scenes only)
  notify("exposure", "running", 0);
  await yieldEventLoop();
  await runLowLightStage(origRgb, workingFloat, width, height, scene, strength, requestId);
  notify("exposure", "done", 100);
  await yieldEventLoop();

  // Stage 2: Chroma-first edge-preserving denoise
  const cleanFloat = await denoiseChromaFirst(workingFloat, width, height, scene, notify);

  // Stage 3a: Retinexformer FiveK exposure-anchored residual transfer
  notify("retinex", "running", 0);
  await yieldEventLoop();
  await runRetinexformerStage(cleanFloat, width, height, scene, strength, requestId);

  // Stage 4: SegFormer ADE20K masks BEFORE final tone map so lighting relights subjects semantically
  notify("masks", "running", 0);
  await yieldEventLoop();
  let { skyMask, personMask, skinMask, foliageMask, skinColorMask, sceneStats } =
    await buildSceneAndSkinMasks(cleanFloat, width, height, requestId);
  if (sceneStats.isBacklitPortrait) {
    scene.sceneProfile = "backlit_portrait";
    scene.profileLabel = "Backlit Portrait";
  } else if (sceneStats.foliageCoverage > 0.2 && sceneStats.skyCoverage > 0.1) {
    scene.sceneProfile = "architecture_foliage";
    scene.profileLabel = "Landscape & Foliage";
  }
  notify("masks", "done", 100);
  await yieldEventLoop();

  // Stage 3b: Linear-light dual-scale filmic tone mapping + semantic backlit portrait relighting
  applyLocalLaplacianToneMap(cleanFloat, width, height, scene, strength, {
    skyMask,
    personMask,
    sceneStats,
  });
  notify("retinex", "done", 100);
  await yieldEventLoop();

  // Stage 5: Automatic Real-ESRGAN detail restoration / smart 2× scaling (only when needed)
  notify("detail", "running", 0);
  await yieldEventLoop();
  let detailBoostApplied = false;
  let finalFloat = cleanFloat;
  let outWidth = width;
  let outHeight = height;
  let outAlpha = alpha;

  if (detailBoost) {
    const restored = await runDetailRestoreStage(
      cleanFloat,
      skinMask,
      width,
      height,
      targetW,
      targetH,
      strength,
      notify,
      requestId,
    );
    if (restored) {
      detailBoostApplied = true;
      finalFloat = restored;
      outWidth = targetW;
      outHeight = targetH;
    } else {
      // Never upscale low-res inputs with plain Lanczos if Real-ESRGAN is unavailable/corrupted
      modelHealthCache.set(DETAIL_MODEL_PATH, false);
      scene.autoOutputScale = "1x";
      scene.autoDetailBoost = false;
      scene.upscaleDecision = "Native optical resolution preserved (ESRGAN unavailable)";
    }
  }

  const effectiveTargetW = detailBoostApplied ? targetW : width;
  const effectiveTargetH = detailBoostApplied ? targetH : height;
  if (outWidth !== effectiveTargetW || outHeight !== effectiveTargetH) {
    const resized = await sharp(rgbFloatToBytes(finalFloat, pixelCount), {
      raw: { width, height, channels: 3 },
    })
      .resize(effectiveTargetW, effectiveTargetH, { fit: "fill", kernel: "lanczos3" })
      .raw()
      .toBuffer();
    finalFloat = new Float32Array(effectiveTargetW * effectiveTargetH * 3);
    for (let i = 0; i < finalFloat.length; i++) finalFloat[i] = resized[i] / 255;
    outWidth = effectiveTargetW;
    outHeight = effectiveTargetH;
  }

  if (outWidth !== width || outHeight !== height) {
    const upscaleMask = (mask) => {
      const dst = new Float32Array(outWidth * outHeight);
      for (let y = 0; y < outHeight; y++) {
        const sy = Math.min(height - 1, Math.floor((y * height) / outHeight));
        const sRow = sy * width;
        const dRow = y * outWidth;
        for (let x = 0; x < outWidth; x++) {
          dst[dRow + x] = mask[sRow + Math.min(width - 1, Math.floor((x * width) / outWidth))];
        }
      }
      return dst;
    };
    const newAlpha = new Uint8Array(outWidth * outHeight);
    for (let y = 0; y < outHeight; y++) {
      const sy = Math.min(height - 1, Math.floor((y * height) / outHeight));
      const sRow = sy * width;
      const dRow = y * outWidth;
      for (let x = 0; x < outWidth; x++) {
        newAlpha[dRow + x] = alpha[sRow + Math.min(width - 1, Math.floor((x * width) / outWidth))];
      }
    }
    skyMask = upscaleMask(skyMask);
    personMask = upscaleMask(personMask);
    skinMask = upscaleMask(skinMask);
    foliageMask = upscaleMask(foliageMask);
    skinColorMask = upscaleMask(skinColorMask);
    outAlpha = newAlpha;
  }
  notify("detail", "done", 100);
  await yieldEventLoop();

  // Stage 6: OkLab/AgX highlight roll-off, halo-free sharpening, micro-grain & 4:4:4 JPEG
  notify("finish", "running", 0);
  await yieldEventLoop();
  const enhancedRgba = finishLabAndDither(
    finalFloat,
    outAlpha,
    skyMask,
    personMask,
    skinMask,
    foliageMask,
    skinColorMask,
    outWidth,
    outHeight,
    scene,
    strength,
    detailBoostApplied,
  );
  notify("finish", "done", 100);

  const outPixelCount = outWidth * outHeight;
  let diffSum = 0;
  let changedPixels = 0;
  const whiteCompositedRgb = Buffer.allocUnsafe(outPixelCount * 3);
  for (let i = 0; i < outPixelCount; i++) {
    const s = i * 4;
    const d = i * 3;
    const a = enhancedRgba[s + 3] / 255;
    const invA = 1 - a;
    whiteCompositedRgb[d] = Math.round(enhancedRgba[s] * a + 255 * invA);
    whiteCompositedRgb[d + 1] = Math.round(enhancedRgba[s + 1] * a + 255 * invA);
    whiteCompositedRgb[d + 2] = Math.round(enhancedRgba[s + 2] * a + 255 * invA);
  }

  let compareRgba = enhancedRgba;
  if (outWidth !== width || outHeight !== height) {
    compareRgba = await sharp(whiteCompositedRgb, {
      raw: { width: outWidth, height: outHeight, channels: 3 },
    })
      .resize(width, height, { fit: "fill", kernel: "lanczos3" })
      .ensureAlpha()
      .raw()
      .toBuffer();
  }
  for (let i = 0; i < pixelCount; i++) {
    const s = i * 4;
    const d = i * 3;
    const dr = Math.abs(compareRgba[s] - origRgb[d]);
    const dg = Math.abs(compareRgba[s + 1] - origRgb[d + 1]);
    const db = Math.abs(compareRgba[s + 2] - origRgb[d + 2]);
    diffSum += dr + dg + db;
    if (dr > 2 || dg > 2 || db > 2) changedPixels++;
  }

  const meanAbsChange = diffSum / (pixelCount * 3);
  const changedPixelsPercent = (changedPixels / pixelCount) * 100;

  const jpegBuffer = await sharp(whiteCompositedRgb, {
    raw: { width: outWidth, height: outHeight, channels: 3 },
  })
    .jpeg({ quality: 96, chromaSubsampling: "4:4:4", optimizeCoding: true })
    .toBuffer();

  const summaryParts = [
    scene.profileLabel,
    scene.ambientWarmthPreserved ? "Ambient WB kept" : "Neutral WB",
    "Local Laplacian + AgX OkLab",
    scene.autoOutputScale !== "1x" && detailBoostApplied
      ? "Auto 2x restored"
      : detailBoostApplied
        ? "Detail restored"
        : "Native optical",
  ];

  return {
    data: jpegBuffer,
    width: outWidth,
    height: outHeight,
    origWidth: width,
    origHeight: height,
    outputScale: scene.autoOutputScale,
    meanAbsChange,
    changedPixelsPercent,
    strength,
    detailBoostApplied,
    sceneProfile: scene.sceneProfile,
    profileLabel: scene.profileLabel,
    upscaleDecision: scene.upscaleDecision,
    autoSummary: summaryParts.join(" | "),
  };
}
