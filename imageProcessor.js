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

const MODEL_DIR = path.join(__dirname, "models");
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
    throw error;
  });
  sessionPromises.set(modelPath, promise);
  return promise;
}

/** Returns availability flags for all local ONNX models. */
export function getModelAvailability() {
  return {
    zeroDce: fs.existsSync(ZERO_DCE_MODEL_PATH),
    retinexformer: fs.existsSync(RETINEX_MODEL_PATH),
    segformer: fs.existsSync(SCENE_MODEL_PATH),
    realEsrgan: fs.existsSync(DETAIL_MODEL_PATH),
  };
}

/** Returns true when at least the primary Retinexformer model or SegFormer is bundled. */
export function hasSceneModel() {
  return fs.existsSync(SCENE_MODEL_PATH) || fs.existsSync(RETINEX_MODEL_PATH);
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

/** Clamps user enhancement strength into the supported [0.4, 1.8] range. */
export function clampStrength(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 1.0;
  return clamp(n, 0.4, 1.8);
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
      // Gently tame positive lift in already-bright highlights & neon-saturated colors
      const hiGuard = 1 - smoothstep(0.62, 0.94, maxC) * 0.58;
      const satGuard = 1 - smoothstep(0.38, 0.85, chroma) * 0.35;
      const dLum = dr * 0.2126 + dg * 0.7152 + db * 0.0722;
      if (dLum > 0) {
        localBlend *= hiGuard * satGuard;
      }
      // Keep deep blacks silky without muddying them
      if (lum < 0.08 && dLum < 0) {
        localBlend *= 0.5;
      }
      // Compress extreme positive push so glossy reds/greens stay jewel-toned
      dr = dr > 0 ? dr * (1 - smoothstep(0.14, 0.42, dr) * 0.4) : dr;
      dg = dg > 0 ? dg * (1 - smoothstep(0.14, 0.42, dg) * 0.4) : dg;
      db = db > 0 ? db * (1 - smoothstep(0.14, 0.42, db) * 0.4) : db;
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

  // Dynamic enhancement strength calibrated automatically per image
  let autoStrength = 0.95;
  if (sceneProfile === "low_light_night" || sceneProfile === "low_light_neon") autoStrength = 1.12;
  else if (sceneProfile === "high_contrast_hdr") autoStrength = 0.96;
  else if (sceneProfile === "vivid_subject") autoStrength = 0.78;
  else if (sceneProfile === "high_key_daylight") autoStrength = 0.82;

  // Automatic Real-ESRGAN resolution & detail restoration policy
  let autoOutputScale = "1x";
  let autoDetailBoost = false;
  let upscaleDecision = "Native optical resolution preserved";
  if (longSide < 1280 && width * height * 4 <= MAX_IMAGE_PIXELS) {
    autoOutputScale = "2x";
    autoDetailBoost = true;
    upscaleDecision = "Auto 2x Real-ESRGAN restoration (low-res input)";
  } else if (avgGrad < 10.5 && longSide <= 2200) {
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

    // Dark photos (p50 < 92) get full shadow lift (anchorExposure = 0).
    // Well-exposed/bright photos (p50 >= 95) anchor exposure so we keep local
    // contrast, richness, and color depth WITHOUT turning glossy peppers neon!
    const wellExposed = smoothstep(82, 128, scene.p50);
    const anchorExposure = wellExposed * 0.88;
    const satSceneFactor = 1 - smoothstep(42, 88, scene.meanChroma) * 0.22;
    const blend = clamp(strength * 0.72 * satSceneFactor, 0.3, 0.92);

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
 * Multi-scale monotonic Local Laplacian-inspired tone mapping (Paris et al. / Indigo style).
 * Anchors deep blacks so images never look flat, gently lifts crushed shadows proportionally
 * to dynamic range, compresses bright highlights with a filmic shoulder, and clamps local
 * gradient reversals to eliminate roofline / hair HDR halos.
 */
function applyLocalLaplacianToneMap(workingFloat, width, height, scene, strength) {
  const pixelCount = width * height;
  const lum = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    lum[i] = workingFloat[idx] * 0.2126 + workingFloat[idx + 1] * 0.7152 + workingFloat[idx + 2] * 0.0722;
  }

  const sigma = clamp(Math.min(width, height) / 68, 3.0, 14.0);
  const base = gaussianBlur1D(lum, width, height, sigma);

  // Adaptive shadow lift: restrained so dimensional contrast stays rich
  const shadowLift = clamp(
    (scene.lowLightNeed * 0.28 + (scene.dynamicRange > 155 ? 0.14 : 0.05)) * Math.min(1.2, strength),
    0.04,
    0.34,
  );
  // Stronger filmic shoulder whenever highlights or neon signs risk clipping
  const highlightRolloff = clamp(0.58 + scene.clippedPct * 4.5 + scene.neonPct * 8.0, 0.56, 0.92);
  const clarityGain = clamp((0.12 + (1 - clamp(scene.dynamicRange / 200, 0, 1)) * 0.14) * strength, 0.08, 0.24);

  const knee = 0.60 - highlightRolloff * 0.12;
  const span = 1 - knee;
  const softK = 1.2 + highlightRolloff * 1.45;

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const origL = lum[i];
    const bL = base[i];
    const detail = origL - bL;

    // Monotonic gradient-reversal clamp prevents bright white/dark halos on edges
    const clampedDetail = clamp(detail, -0.095, 0.095);

    // Shadow lift on smooth base luminance + clean black anchor
    const shadowWeight = Math.pow(1 - clamp01(bL), 2.3);
    let mappedBase = bL + shadowLift * 0.28 * shadowWeight * Math.sqrt(Math.max(bL, 0.0001));
    const blackAnchor = (1 - shadowLift) * 0.022 * Math.pow(1 - clamp01(bL), 4.0);
    mappedBase = Math.max(0, mappedBase - blackAnchor);

    // Filmic shoulder roll-off on base illumination
    if (mappedBase > knee) {
      const excess = mappedBase - knee;
      const compressed = span * (1 - Math.exp(-(excess / span) * softK));
      mappedBase = knee + compressed;
    }

    const newL = clamp01(mappedBase + clampedDetail * (1 + clarityGain));
    if (origL > 0.002) {
      const ratio = clamp(newL / origL, 0.65, 1.55);
      // Mix slightly toward linear luminance preservation to avoid over-saturating lifted shadows
      const gain = 1 + (ratio - 1) * 0.88;
      workingFloat[idx] = clamp01(workingFloat[idx] * gain);
      workingFloat[idx + 1] = clamp01(workingFloat[idx + 1] * gain);
      workingFloat[idx + 2] = clamp01(workingFloat[idx + 2] * gain);
    }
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

/** Computes target output dimensions for `1x`, `2x`, or `4k` (max 3840px long side, <= 24 MP). */
function computeTargetDimensions(width, height, outputScale) {
  const longSide = Math.max(width, height);
  let targetW = width;
  let targetH = height;

  if (outputScale === "2x") {
    const scale = Math.min(2, MAX_4K_SIDE / longSide);
    targetW = Math.round(width * scale);
    targetH = Math.round(height * scale);
  } else if (outputScale === "4k") {
    const targetLong = Math.min(MAX_4K_SIDE, Math.max(longSide, longSide * 4));
    const scale = Math.max(1, targetLong / longSide);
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
 * Runs 4× super-resolution on overlapping tiles (capped working resolution for CPU speed),
 * then blends photorealistically onto the target dimensions (`1x`, `2x`, or true `4K`).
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

    // Slightly stronger neural blend when upscaling so edges are genuinely razor-sharp
    const baseBlend = isUpscale
      ? clamp(0.62 + strength * 0.14, 0.65, 0.86)
      : clamp(0.32 + strength * 0.22, 0.35, 0.68);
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

  // Step 6a: OkLab / AgX-inspired perceptual highlight desaturation (eliminates neon skew!)
  const desatStrength = clamp(0.42 + scene.neonPct * 12 + scene.clippedPct * 4.2, 0.42, 0.86);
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

    if (okL > 0.66) {
      const hiT = clamp((okL - 0.66) / 0.34, 0, 1);
      const roll = 1 - hiT * hiT * desatStrength * 0.68;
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

  // Step 6b: Gentle sky depth, skin protection, muted vibrance, and exact sRGB gamut guard
  const lab = rgbFloatToLab(workingFloat, pixelCount);
  const skyDepth = 0.032 * Math.min(1.2, strength);
  const skyBoost = 0.08 * Math.min(1.2, strength);
  const skyCoolB = -0.65 * Math.min(1.2, strength);
  const vibBoost = (0.025 + scene.vibranceNeed * 0.07) * Math.min(1.2, strength);
  const skinWarmA = 0.32 * Math.min(1.15, strength);
  const skinWarmB = 0.42 * Math.min(1.15, strength);

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const L = lab[idx];
    const a = lab[idx + 1];
    const b = lab[idx + 2];
    const sky = clamp01(skyMask[i]);
    const skin = clamp01(Math.max(skinMask[i], personMask[i] * skinColorMask[i]));
    const foliage = clamp01(foliageMask[i]);
    const chroma = Math.hypot(a, b);

    // Subtle sky density on edge-guided sky mask (capped so hair/roof edges stay halo-free)
    const skyDarken = skyDepth * sky * smoothstep(38, 86, L) * 100;
    const newL = clamp(L - skyDarken, 0, 100);

    // Keep grass/olive foliage organic (do not push chroma neon)
    const vibMask = 1 - smoothstep(16, 48, chroma);
    const vib = (vibBoost * vibMask + skyBoost * sky) * (1 - skin * 0.85) * (1 - foliage * 0.52);
    let outA = a * (1 + vib) * (1 - skin) + (a * 0.995 + skinWarmA) * skin;
    let outB =
      (b * (1 + vib) + skyCoolB * sky * (1 - skin)) * (1 - skin) +
      (b * 0.995 + skinWarmB) * skin;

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

  // Step 6c: Overshoot-clamped optical capture sharpening (PSF-inspired, halo-free on foliage/rooflines)
  if (!detailBoostApplied) {
    const lum = new Float32Array(pixelCount);
    for (let i = 0; i < pixelCount; i++) lum[i] = lab[i * 3] / 100;
    const softened = gaussianBlur1D(lum, width, height, 0.72);
    const gainScale = (0.24 + scene.sharpenNeed * 0.36) * Math.min(1.15, strength);
    const posCap = 0.011 * Math.min(1.15, strength); // tight overshoot clamp eliminates white edge halos
    const negCap = 0.016 * Math.min(1.15, strength);
    const noiseFloor = 0.02 + clamp(scene.noiseLevel * 0.0045, 0, 0.03);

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
          (1 - clamp01(skinMask[p]) * 0.88) *
          (1 - clamp01(foliageMask[p]) * 0.62) * // stops crunchy oil-painting leaves!
          (1 - clamp01(skyMask[p]) * 0.92);
        const fine = clamp(lum[p] - softened[p], -negCap, posCap);
        lab[p * 3] = clamp01(lum[p] + fine * gainScale * mask) * 100;
      }
    }
  }

  // Step 6d: Subtle calibrated monochrome grain floor (prevents waxy denoised shadows) + Bayer dither
  const grainAmp = scene.noiseLevel > 2.4 ? clamp((scene.noiseLevel - 2.0) * 0.32, 0.4, 1.35) : 0.35;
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
 *  5. `detail`   — Optional Real-ESRGAN General v3 tiled detail restoration
 *  6. `finish`   — Skin-safe gamut finish, sky depth, dithering & quality-96 JPEG
 *
 * @param {Buffer} imageBytes Raw uploaded image bytes (JPG, PNG, GIF, or WebP).
 * @param {string} [requestId="unknown"] Correlation ID used for fallback warnings.
 * @param {((stage: string, status: string, percent?: number | null) => void) | null} [progressCallback=null]
 * @param {{ strength?: number, detailBoost?: boolean }} [options={}]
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

  // Stage 3: Retinexformer FiveK + monotonic Local Laplacian-inspired tone mapping
  notify("retinex", "running", 0);
  await yieldEventLoop();
  await runRetinexformerStage(cleanFloat, width, height, scene, strength, requestId);
  applyLocalLaplacianToneMap(cleanFloat, width, height, scene, strength);
  notify("retinex", "done", 100);
  await yieldEventLoop();

  // Stage 4: SegFormer ADE20K sky/person/foliage masking + edge-guided matting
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
    }
  }

  if (outWidth !== targetW || outHeight !== targetH) {
    const resized = await sharp(rgbFloatToBytes(finalFloat, pixelCount), {
      raw: { width, height, channels: 3 },
    })
      .resize(targetW, targetH, { fit: "fill", kernel: "lanczos3" })
      .raw()
      .toBuffer();
    finalFloat = new Float32Array(targetW * targetH * 3);
    for (let i = 0; i < finalFloat.length; i++) finalFloat[i] = resized[i] / 255;
    outWidth = targetW;
    outHeight = targetH;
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
    outputScale !== "1x" ? "Auto 2x restored" : detailBoostApplied ? "Detail restored" : "Native optical",
  ];

  return {
    data: jpegBuffer,
    width: outWidth,
    height: outHeight,
    origWidth: width,
    origHeight: height,
    outputScale,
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
