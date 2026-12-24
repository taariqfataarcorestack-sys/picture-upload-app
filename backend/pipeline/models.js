import fs from "node:fs";
import path from "node:path";
import * as ort from "onnxruntime-node";
import sharp from "sharp";
import {
  ZERO_DCE_MODEL_PATH,
  RETINEX_MODEL_PATH,
  SCENE_MODEL_PATH,
  DETAIL_MODEL_PATH,
} from "./config.js";
import { clamp01, smoothstep } from "./color.js";

const sessionPromises = new Map();
const modelHealthCache = new Map();

export function loadSession(modelPath) {
  if (modelHealthCache.get(modelPath) === false) {
    return Promise.reject(new Error(`Model unavailable: ${path.basename(modelPath)}`));
  }
  if (sessionPromises.has(modelPath)) return sessionPromises.get(modelPath);
  if (!fs.existsSync(modelPath)) {
    modelHealthCache.set(modelPath, false);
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

/** Preloads healthy bundled ONNX sessions during server startup without blocking requests. */
export async function warmupModels() {
  const candidates = [
    ["Zero-DCE++", ZERO_DCE_MODEL_PATH],
    ["Retinexformer", RETINEX_MODEL_PATH],
    ["SegFormer", SCENE_MODEL_PATH],
    ["Real-ESRGAN", DETAIL_MODEL_PATH],
  ];
  const results = {};
  for (const [label, modelPath] of candidates) {
    if (!fs.existsSync(modelPath)) {
      results[label] = false;
      continue;
    }
    try {
      await loadSession(modelPath);
      results[label] = true;
    } catch (error) {
      modelHealthCache.set(modelPath, false);
      results[label] = false;
      console.warn(`[warmup] ${label} unavailable (${error?.message || error}); using optical fallback.`);
    }
  }
  return results;
}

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

export const markModelUnavailable = (modelPath) => {
  modelHealthCache.set(modelPath, false);
};

export async function runRgbNetResized(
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
export async function applyResidualAtFullRes(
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

  // Measure the model's global luminance lift so well-exposed photos stay rich & unclipped
  // without ever subtracting too much and darkening healthy midtones.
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
      // Anchor up to 78% of excessive mean lift so midtones stay vibrant and never go darker
      lumShift = Math.min(rawLift * 0.78, 0.085) * anchorExposure;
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
      // Strictly protect bright highlights (wedding dresses, skin speculars, glossy peppers)
      const hiGuard = 1 - smoothstep(0.58, 0.90, maxC) * 0.80;
      const satGuard = 1 - smoothstep(0.38, 0.84, chroma) * 0.42;
      const dLum = dr * 0.2126 + dg * 0.7152 + db * 0.0722;
      if (dLum > 0) {
        localBlend *= hiGuard * satGuard;
      } else {
        // Prevent Retinexformer anchoring from darkening healthy midtones or crushing deep blacks
        const midDarkGuard = 1 - smoothstep(0.18, 0.56, lum) * 0.65;
        const blackGuard = smoothstep(0.02, 0.16, lum);
        localBlend *= Math.min(midDarkGuard, blackGuard);
      }
      // Compress extreme positive push so glossy reds/greens stay jewel-toned and never clip
      dr = dr > 0 ? dr * (1 - smoothstep(0.10, 0.32, dr) * 0.52) : dr;
      dg = dg > 0 ? dg * (1 - smoothstep(0.10, 0.32, dg) * 0.52) : dg;
      db = db > 0 ? db * (1 - smoothstep(0.10, 0.32, db) * 0.52) : db;
      // Softly preserve neutral hue balance on neural color shifts
      const meanD = (dr + dg + db) / 3;
      const chromaDamp = smoothstep(0.28, 0.68, chroma) * 0.38;
      dr = meanD + (dr - meanD) * (1 - chromaDamp);
      dg = meanD + (dg - meanD) * (1 - chromaDamp);
      db = meanD + (db - meanD) * (1 - chromaDamp);
    }
    workingFloat[idx] = clamp01(r0 + dr * localBlend);
    workingFloat[idx + 1] = clamp01(g0 + dg * localBlend);
    workingFloat[idx + 2] = clamp01(b0 + db * localBlend);
  }
}
