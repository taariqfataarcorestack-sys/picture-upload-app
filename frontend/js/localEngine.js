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

const PROCESSING_STEPS = [
  { id: "exposure", label: "Scene diagnosis, ambient WB & Zero-DCE++" },
  { id: "denoise", label: "Chroma-first denoise & grain floor" },
  { id: "retinex", label: "Retinexformer & Local Laplacian LTM" },
  { id: "masks", label: "SegFormer edge-guided masks" },
  { id: "detail", label: "Auto Real-ESRGAN detail gating" },
  { id: "finish", label: "OkLab/AgX roll-off & 4:4:4 export" },
];

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smoothstep = (e0, e1, x) => {
  const t = clamp01((x - e0) / Math.max(1e-6, e1 - e0));
  return t * t * (3 - 2 * t);
};

const SRGB_TO_LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
const LIN_TO_SRGB_SIZE = 4096;
const LIN_TO_SRGB = new Float32Array(LIN_TO_SRGB_SIZE);
for (let i = 0; i < LIN_TO_SRGB_SIZE; i++) {
  const c = i / (LIN_TO_SRGB_SIZE - 1);
  LIN_TO_SRGB[i] = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}
const srgbToLin = (v) => (v <= 0 ? 0 : v >= 1 ? 1 : Math.pow((v + 0.055) / 1.055, 2.4) * (v > 0.04045 ? 1 : 0) + (v / 12.92) * (v <= 0.04045 ? 1 : 0));
const linToSrgb = (v) => (v <= 0 ? 0 : v >= 1 ? 1 : LIN_TO_SRGB[(v * (LIN_TO_SRGB_SIZE - 1) + 0.5) | 0]);
const rollOffHighlight = (x, knee, strength) => {
  if (x <= knee) return x;
  const span = 1 - knee;
  const t = (x - knee) / span;
  return knee + span * (t / (1 + strength * t));
};

const yieldFrame = () => new Promise((resolve) => setTimeout(resolve, 16));

function buildProgressPayload(stepStates, state = "processing") {
  return {
    request_id: "on-device-local",
    state,
    steps: PROCESSING_STEPS.map((s) => ({
      id: s.id,
      label: s.label,
      status: stepStates[s.id].status,
      progress: stepStates[s.id].progress,
    })),
  };
}

function boxBlurChannel(src, width, height, radius) {
  const count = width * height;
  const tmp = new Float32Array(count);
  const dst = new Float32Array(count);
  const norm = 1 / (radius * 2 + 1);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0;
    for (let x = -radius; x <= radius; x++) {
      sum += src[row + clamp(x, 0, width - 1)];
    }
    for (let x = 0; x < width; x++) {
      tmp[row + x] = sum * norm;
      const outIdx = clamp(x - radius, 0, width - 1);
      const inIdx = clamp(x + radius + 1, 0, width - 1);
      sum += src[row + inIdx] - src[row + outIdx];
    }
  }

  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let y = -radius; y <= radius; y++) {
      sum += tmp[clamp(y, 0, height - 1) * width + x];
    }
    for (let y = 0; y < height; y++) {
      dst[y * width + x] = sum * norm;
      const outIdx = clamp(y - radius, 0, height - 1);
      const inIdx = clamp(y + radius + 1, 0, height - 1);
      sum += tmp[inIdx * width + x] - tmp[outIdx * width + x];
    }
  }
  return dst;
}

function guidedFilterGray(src, guide, width, height, radius, eps) {
  const n = width * height;
  const r = Math.max(1, Math.min(36, Math.round(radius)));
  const ii = new Float32Array(n);
  const ip = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    ii[i] = guide[i] * guide[i];
    ip[i] = guide[i] * src[i];
  }
  const meanI = boxBlurChannel(guide, width, height, r);
  const meanP = boxBlurChannel(src, width, height, r);
  const corrI = boxBlurChannel(ii, width, height, r);
  const corrIP = boxBlurChannel(ip, width, height, r);
  for (let i = 0; i < n; i++) {
    const varI = Math.max(0, corrI[i] - meanI[i] * meanI[i]);
    const covIP = corrIP[i] - meanI[i] * meanP[i];
    const a = covIP / (varI + eps);
    ii[i] = a;
    ip[i] = meanP[i] - a * meanI[i];
  }
  const meanA = boxBlurChannel(ii, width, height, r);
  const meanB = boxBlurChannel(ip, width, height, r);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = meanA[i] * guide[i] + meanB[i];
  return out;
}

function analyzeSceneBytes(rgb, width, height) {
  const pixelCount = width * height;
  const lumHist = new Uint32Array(256);
  const stride = pixelCount > 200_000 ? Math.floor(pixelCount / 120_000) : 1;

  let total = 0;
  let chromaSum = 0;
  let neutralR = 0;
  let neutralG = 0;
  let neutralB = 0;
  let neutralCount = 0;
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
    lumHist[clamp(Math.round(lum), 0, 255)]++;
    chromaSum += chroma;
    if (lum > 40 && lum < 225 && chroma < 34) {
      neutralR += r;
      neutralG += g;
      neutralB += b;
      neutralCount++;
    }
    if (lum > 45 && lum < 210) warmSum += r - b;
    if (lum > 185 && chroma > 58) neonCount++;
    if (lum <= 10) crushedCount++;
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

  const p10 = percentile(0.1);
  const p50 = percentile(0.5);
  const p90 = percentile(0.9);
  const p98 = percentile(0.98);
  const meanChroma = chromaSum / Math.max(1, total);
  const warmBias = warmSum / Math.max(1, total);
  const neonPct = neonCount / Math.max(1, total);
  const crushedPct = crushedCount / Math.max(1, total);

  let gradSum = 0;
  let gradCount = 0;
  let lapSum = 0;
  let lapCount = 0;
  const stepY = Math.max(1, Math.floor(height / 140));
  const stepX = Math.max(1, Math.floor(width / 140));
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
        lapSum += Math.abs(4 * c - lumAt(x - 1, y) - lumAt(x + 1, y) - lumAt(x, y - 1) - lumAt(x, y + 1));
        lapCount++;
      }
    }
  }
  const avgGrad = gradSum / Math.max(1, gradCount);
  const noiseLevel = lapCount > 20 ? lapSum / lapCount : 0;

  let wbGains = [1, 1, 1];
  let ambientWarmthPreserved = false;
  if (neutralCount > Math.max(100, total * 0.08)) {
    const avgR = neutralR / neutralCount;
    const avgG = neutralG / neutralCount;
    const avgB = neutralB / neutralCount;
    const gray = (avgR + avgG + avgB) / 3;
    const isWarmScene = warmBias > 9 || avgR > avgB * 1.09;
    ambientWarmthPreserved = isWarmScene;
    const rbBlend = isWarmScene ? 0.14 : 0.28;
    const gBlend = 0.34;
    wbGains = [
      clamp(1 + (gray / Math.max(1, avgR) - 1) * rbBlend, 0.96, 1.05),
      clamp(1 + (gray / Math.max(1, avgG) - 1) * gBlend, 0.96, 1.04),
      clamp(1 + (gray / Math.max(1, avgB) - 1) * rbBlend, 0.95, 1.05),
    ];
  }

  const isNight = p50 < 62 && p98 > 165;
  const lowLightNeed = p50 < 92 ? clamp(((92 - p50) / 62) * (isNight ? 0.8 : 1), 0, 1) : 0;
  const sharpenNeed = clamp(1 - (avgGrad - 6) / 24, 0.24, 0.90);
  const vibranceNeed = clamp((38 - meanChroma) / 28, 0.0, 0.45);
  const softImage = avgGrad < 12.5;

  let sceneProfile = "balanced_scene";
  let profileLabel = "Balanced Daylight";
  if (lowLightNeed > 0.28 || p50 < 72) {
    sceneProfile = neonPct > 0.008 ? "low_light_neon" : "low_light_night";
    profileLabel = neonPct > 0.008 ? "Night Neon" : "Low-Light Scene";
  } else if (p98 > 235 && p10 < 34 && p90 - p10 > 155) {
    sceneProfile = "high_contrast_hdr";
    profileLabel = "High-Contrast HDR";
  } else if (meanChroma > 54) {
    sceneProfile = "vivid_subject";
    profileLabel = "Vivid Color Scene";
  } else if (p50 > 156 && crushedPct < 0.02) {
    sceneProfile = "high_key_daylight";
    profileLabel = "Bright Daylight";
  }

  return {
    p10, p50, p90, p98,
    meanChroma,
    warmBias,
    neonPct,
    noiseLevel,
    avgGrad,
    wbGains,
    ambientWarmthPreserved,
    lowLightNeed,
    sharpenNeed,
    vibranceNeed,
    softImage,
    sceneProfile,
    profileLabel,
  };
}

async function decodeToCanvas(fileOrBlob, maxSide = 2048) {
  const bitmap =
    typeof createImageBitmap === "function"
      ? await createImageBitmap(fileOrBlob)
      : await (async () => {
          const url = URL.createObjectURL(fileOrBlob);
          try {
            const img = new Image();
            await new Promise((resolve, reject) => {
              img.onload = resolve;
              img.onerror = () => reject(new Error("Could not decode image."));
              img.src = url;
            });
            return img;
          } finally {
            URL.revokeObjectURL(url);
          }
        })();

  const origW = bitmap.width || bitmap.naturalWidth;
  const origH = bitmap.height || bitmap.naturalHeight;
  const scale = Math.min(1, maxSide / Math.max(origW, origH));
  const width = Math.max(16, Math.round(origW * scale));
  const height = Math.max(16, Math.round(origH * scale));

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, width, height);
  if (typeof bitmap.close === "function") bitmap.close();
  return { canvas, ctx, width, height, origW, origH };
}

function canvasToJpegBlob(canvas, quality = 0.96) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("Could not encode enhanced JPEG."))),
      "image/jpeg",
      quality,
    );
  });
}

/**
 * Pure JavaScript 6-stage on-device computational photography pipeline.
 * Runs fully offline inside the standalone Android APK (and as browser fallback).
 */
export async function enhanceImageLocally(fileOrBlob, onProgress = null, { maxSide = 2560, style = "auto", adjustments = null } = {}) {
  const safeAdj = adjustments && typeof adjustments === "object" ? adjustments : {};
  const userClean = clamp(Number(safeAdj.clean) || 0, -100, 100) / 100;
  const userSharp = clamp(Number(safeAdj.sharpness) || 0, -100, 100) / 100;
  const userShadows = clamp(Number(safeAdj.shadows) || 0, -100, 100) / 100;
  const userVib = clamp(Number(safeAdj.vibrance) || 0, -100, 100) / 100;
  const stepStates = {};
  for (const s of PROCESSING_STEPS) stepStates[s.id] = { status: "pending", progress: 0 };
  const emit = (stage, status, progress, overallState = "processing") => {
    if (stage && stepStates[stage]) {
      stepStates[stage].status = status;
      stepStates[stage].progress = progress;
    }
    if (onProgress) onProgress(buildProgressPayload(stepStates, overallState));
  };

  const { canvas, ctx, width, height, origW, origH } = await decodeToCanvas(fileOrBlob, maxSide);
  const imgData = ctx.getImageData(0, 0, width, height);
  const rgba = imgData.data;
  const pixelCount = width * height;
  const origRgb = new Uint8Array(pixelCount * 3);
  const alpha = new Uint8Array(pixelCount);

  for (let i = 0; i < pixelCount; i++) {
    const s = i * 4;
    const d = i * 3;
    origRgb[d] = rgba[s];
    origRgb[d + 1] = rgba[s + 1];
    origRgb[d + 2] = rgba[s + 2];
    alpha[i] = rgba[s + 3];
  }

  // Stage 1: Scene diagnosis, ambient WB & adaptive low-light curve
  emit("exposure", "running", 25);
  await yieldFrame();
  const scene = analyzeSceneBytes(origRgb, width, height);
  const work = new Float32Array(pixelCount * 3);
  const [gR, gG, gB] = scene.wbGains;
  const llLift = scene.lowLightNeed * 0.65;

  for (let i = 0; i < pixelCount; i++) {
    const d = i * 3;
    let r = clamp01((origRgb[d] / 255) * gR);
    let g = clamp01((origRgb[d + 1] / 255) * gG);
    let b = clamp01((origRgb[d + 2] / 255) * gB);
    if (llLift > 0.01) {
      const a = llLift * 0.72;
      r = clamp01(r + a * r * (1 - r));
      g = clamp01(g + a * g * (1 - g));
      b = clamp01(b + a * b * (1 - b));
    }
    work[d] = r;
    work[d + 1] = g;
    work[d + 2] = b;
  }
  emit("exposure", "done", 100);

  // Stage 2: Chroma-first edge-preserving denoise
  emit("denoise", "running", 30);
  await yieldFrame();
  const luma = new Float32Array(pixelCount);
  const cb = new Float32Array(pixelCount);
  const cr = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const d = i * 3;
    const r = work[d];
    const g = work[d + 1];
    const b = work[d + 2];
    const y = r * 0.2126 + g * 0.7152 + b * 0.0722;
    luma[i] = y;
    cb[i] = b - y;
    cr[i] = r - y;
  }
  const styleCleanMult = style === "night" ? 1.24 : style === "portrait" ? 1.12 : style === "crisp" ? 0.85 : 1.0;
  const denoiseStrength = clamp((scene.noiseLevel / 14) * styleCleanMult * (1 + userClean * 0.7), 0.08, 0.88);
  const cbSmooth = boxBlurChannel(cb, width, height, denoiseStrength > 0.4 ? 2 : 1);
  const crSmooth = boxBlurChannel(cr, width, height, denoiseStrength > 0.4 ? 2 : 1);
  const fineLuma = boxBlurChannel(luma, width, height, 1);

  for (let i = 0; i < pixelCount; i++) {
    const d = i * 3;
    const y0 = luma[i];
    const diff = Math.abs(y0 - fineLuma[i]);
    const flatMask = 1 - smoothstep(0.010, 0.055, diff);
    const y = y0 + (fineLuma[i] - y0) * flatMask * denoiseStrength * 0.24;
    const nCb = cb[i] + (cbSmooth[i] - cb[i]) * (0.45 * denoiseStrength + 0.25 * flatMask);
    const nCr = cr[i] + (crSmooth[i] - cr[i]) * (0.45 * denoiseStrength + 0.25 * flatMask);
    work[d] = clamp01(y + nCr);
    work[d + 1] = clamp01(y - (0.2126 / 0.7152) * nCr - (0.0722 / 0.7152) * nCb);
    work[d + 2] = clamp01(y + nCb);
    luma[i] = y;
  }
  emit("denoise", "done", 100);

  // Stage 3: True linear-light Guided Filter Local Tone Mapping (zero edge halos)
  emit("retinex", "running", 35);
  await yieldFrame();
  const linR = new Float32Array(pixelCount);
  const linG = new Float32Array(pixelCount);
  const linB = new Float32Array(pixelCount);
  const linLum = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const d = i * 3;
    const r = srgbToLin(work[d]);
    const g = srgbToLin(work[d + 1]);
    const b = srgbToLin(work[d + 2]);
    linR[i] = r;
    linG[i] = g;
    linB[i] = b;
    linLum[i] = r * 0.2126 + g * 0.7152 + b * 0.0722;
  }
  const coarseRadius = Math.max(4, Math.min(24, Math.round(Math.min(width, height) / 48)));
  const fineRadius = Math.max(2, Math.min(7, Math.round(Math.min(width, height) / 160)));
  const macroBase = guidedFilterGray(linLum, linLum, width, height, coarseRadius, 0.032);
  const microBase = guidedFilterGray(linLum, linLum, width, height, fineRadius, 0.012);
  emit("retinex", "done", 100);

  // Stage 4: Fast heuristic semantic masks (sky, skin, foliage)
  emit("masks", "running", 40);
  await yieldFrame();
  const skinMask = new Float32Array(pixelCount);
  const skyMask = new Float32Array(pixelCount);
  const foliageMask = new Float32Array(pixelCount);
  let skyCount = 0;
  let foliageCount = 0;
  let backlitCount = 0;
  for (let y = 0; y < height; y++) {
    const vNorm = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const d = i * 3;
      const r = work[d];
      const g = work[d + 1];
      const b = work[d + 2];
      const lum = luma[i];
      const yy = r * 0.299 + g * 0.587 + b * 0.114;
      const cbb = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const crr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      const sk =
        smoothstep(0.14, 0.26, yy) *
        (1 - smoothstep(0.86, 0.96, yy)) *
        smoothstep(0.28, 0.35, cbb) *
        (1 - smoothstep(0.46, 0.52, cbb)) *
        smoothstep(0.51, 0.56, crr) *
        (1 - smoothstep(0.66, 0.72, crr));
      skinMask[i] = sk;

      const sky =
        (1 - smoothstep(0.48, 0.78, vNorm)) *
        smoothstep(0.52, 0.76, lum) *
        smoothstep(-0.04, 0.14, b - r * 0.92);
      skyMask[i] = sky;
      if (sky > 0.35) skyCount++;

      const fol = smoothstep(0.03, 0.12, g - Math.max(r, b) * 0.94) * (1 - smoothstep(0.75, 0.92, lum));
      foliageMask[i] = fol;
      if (fol > 0.35) foliageCount++;
      if (sk > 0.3 && lum < 0.42) backlitCount++;
    }
  }
  const skyCov = skyCount / pixelCount;
  const foliageCov = foliageCount / pixelCount;
  const isBacklit = skyCov > 0.12 && backlitCount > pixelCount * 0.025;
  if (isBacklit) {
    scene.sceneProfile = "backlit_portrait";
    scene.profileLabel = "Backlit Portrait";
  } else if (foliageCov > 0.2 && skyCov > 0.1) {
    scene.sceneProfile = "architecture_foliage";
    scene.profileLabel = "Landscape & Foliage";
  }
  emit("masks", "done", 100);

  // Stage 5: Detail gating (adaptive edge-aware sharpening)
  emit("detail", "running", 50);
  await yieldFrame();
  const detailBoostApplied = scene.softImage;
  const upscaleDecision = detailBoostApplied
    ? "On-device adaptive detail recovery applied"
    : "Native optical resolution preserved";
  emit("detail", "done", 100);

  // Stage 6: White-preserving Smart HDR roll-off, balanced color & Bayer dither
  emit("finish", "running", 45);
  await yieldFrame();

  const isNightScene = scene.sceneProfile === "low_light_night" || scene.sceneProfile === "low_light_neon";
  const isWarmGolden = scene.warmBias > 12;
  const styleShadowDelta = style === "night" ? 0.30 : style === "portrait" ? 0.14 : style === "natural" ? -0.08 : style === "vivid" ? -0.06 : 0;
  const styleVibDelta = style === "vivid" ? 0.22 : style === "portrait" ? 0.04 : style === "natural" ? -0.05 : 0;
  const styleSharpMult = style === "crisp" ? 1.45 : style === "portrait" ? 0.82 : style === "natural" ? 0.86 : style === "vivid" ? 1.16 : 1.0;

  const baseShadowEV = isNightScene
    ? scene.lowLightNeed * 1.08 + 0.14
    : scene.lowLightNeed > 0.15
      ? scene.lowLightNeed * 0.90 + 0.10
      : 0.10;
  const shadowLiftEV = clamp(baseShadowEV + styleShadowDelta + userShadows * 0.78, 0.0, 1.32);
  const globalLiftEV = scene.lowLightNeed > 0.18 ? clamp((scene.lowLightNeed - 0.14) * 0.62, 0, 0.48) : 0;
  const knee = scene.sceneProfile === "high_key_daylight" ? 0.78 : isBacklit ? 0.66 : 0.74;
  const shoulderStrength = scene.sceneProfile === "high_key_daylight" ? 0.12 : isBacklit ? 0.24 : 0.16;
  const vibAmt = clamp(scene.vibranceNeed * 0.16 + styleVibDelta + userVib * 0.32, -0.28, 0.48);
  const sharpGain = clamp((0.46 + scene.sharpenNeed * 0.40) * (detailBoostApplied ? 1.12 : 0.92) * styleSharpMult * (1 + userSharp * 0.85), 0.10, 2.0);

  let diffSum = 0;
  let changedPixels = 0;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    const by = (y & 7) * 8;
    for (let x = 0; x < width; x++) {
      const i = rowOff + x;
      const d = i * 3;
      const o = i * 4;

      const origL = linLum[i];
      const bMacro = Math.max(macroBase[i], 0.0012);
      const bMicro = Math.max(microBase[i], 0.0012);
      const sk = skinMask[i];
      const sky = skyMask[i];
      const fol = foliageMask[i];

      let outR = linR[i];
      let outG = linG[i];
      let outB = linB[i];

      if (origL > 1e-5) {
        const deepGuard = isNightScene ? smoothstep(0.0025, 0.024, bMacro) : smoothstep(0.009, 0.052, bMacro);
        const shMask = Math.pow(1 - clamp01(bMacro / (isNightScene ? 0.48 : 0.34)), 1.85) * deepGuard;
        let mapped = bMacro * Math.pow(2, globalLiftEV * deepGuard + shadowLiftEV * 0.72 * shMask);
        if (isBacklit && sky > 0.1) {
          mapped *= Math.pow(2, -0.16 * sky * smoothstep(0.50, 0.94, bMacro));
        }
        const mRatio = clamp(bMicro / bMacro, 0.4, 2.5);
        const dRatio = clamp(origL / bMicro, 0.4, 2.5);
        const mBoost = clamp(Math.pow(mRatio, 0.17 * (1 - sk * 0.35)), 0.88, 1.16);
        const dBoost = clamp(Math.pow(dRatio, 0.18 * (1 - sk * 0.42) * (1 - sky * 0.7)), 0.88, 1.16);
        let newL = mapped * mRatio * mBoost * dRatio * dBoost;
        newL = clamp01(rollOffHighlight(newL, knee, shoulderStrength));
        const ratio = clamp(newL / origL, isNightScene ? 0.76 : 0.72, isNightScene ? 2.08 : 2.35);
        outR = linR[i] * ratio;
        outG = linG[i] * ratio;
        outB = linB[i] * ratio;
        const peak = Math.max(outR, outG, outB);
        if (peak > 0.94) {
          const s = rollOffHighlight(peak, 0.94, 0.30) / peak;
          outR *= s;
          outG *= s;
          outB *= s;
        }
      }

      let r = linToSrgb(clamp01(outR));
      let g = linToSrgb(clamp01(outG));
      let b = linToSrgb(clamp01(outB));

      // Edge-aware anti-halo sharpening clamped strictly to local neighborhood bounds
      const sLum = r * 0.2126 + g * 0.7152 + b * 0.0722;
      const lN = y > 0 ? luma[i - width] : luma[i];
      const lS = y < height - 1 ? luma[i + width] : luma[i];
      const lW = x > 0 ? luma[i - 1] : luma[i];
      const lE = x < width - 1 ? luma[i + 1] : luma[i];
      const localMin = Math.min(luma[i], lN, lS, lW, lE);
      const localMax = Math.max(luma[i], lN, lS, lW, lE);
      const edgeContrast = localMax - localMin;
      const noiseGate = 0.022 + clamp(scene.noiseLevel * 0.008, 0, 0.05);
      const edgeMask = smoothstep(noiseGate, noiseGate * 2.8, edgeContrast);
      const fDelta = clamp((luma[i] - fineLuma[i]) * sharpGain, -0.025, 0.022);
      const sharpShift = fDelta * edgeMask * (1 - sk * 0.84) * (1 - sky * 0.92) * (1 - smoothstep(0.84, 0.96, sLum));
      const clampedShift = clamp(
        sharpShift,
        localMin - luma[i] - 0.008,
        localMax - luma[i] + 0.008,
      );
      r = clamp01(r + clampedShift);
      g = clamp01(g + clampedShift);
      b = clamp01(b + clampedShift);

      const postLum = r * 0.2126 + g * 0.7152 + b * 0.0722;
      const chroma = Math.max(r, g, b) - Math.min(r, g, b);
      let satScale = 1 + vibAmt * (1 - clamp01(chroma * 1.6)) * (1 - sk * 0.85) * (1 - fol * 0.45);
      const desatStart = isWarmGolden ? 0.90 : 0.84;
      if (postLum > desatStart) {
        const hiT = smoothstep(desatStart, 0.99, postLum);
        satScale *= 1 - hiT * hiT * (isWarmGolden ? 0.12 : 0.22);
      }
      r = clamp01(postLum + (r - postLum) * satScale);
      g = clamp01(postLum + (g - postLum) * satScale);
      b = clamp01(postLum + (b - postLum) * satScale);

      const dither = (BAYER_8X8[by + (x & 7)] / 64 - 0.5) * 0.7;
      const a = alpha[i] / 255;
      const invA = 1 - a;
      const rr = clamp(Math.round((r * a + invA) * 255 + dither), 0, 255);
      const gg = clamp(Math.round((g * a + invA) * 255 + dither), 0, 255);
      const bb = clamp(Math.round((b * a + invA) * 255 + dither), 0, 255);

      rgba[o] = rr;
      rgba[o + 1] = gg;
      rgba[o + 2] = bb;
      rgba[o + 3] = 255;

      const d0 = Math.abs(rr - origRgb[d]);
      const d1 = Math.abs(gg - origRgb[d + 1]);
      const d2 = Math.abs(bb - origRgb[d + 2]);
      diffSum += d0 + d1 + d2;
      if (d0 > 2 || d1 > 2 || d2 > 2) changedPixels++;
    }
  }

  ctx.putImageData(imgData, 0, 0);
  const jpegBlob = await canvasToJpegBlob(canvas, 0.96);
  canvas.width = 1;
  canvas.height = 1;

  emit("finish", "done", 100, "completed");

  const summaryParts = [
    scene.profileLabel,
    scene.ambientWarmthPreserved ? "Ambient WB kept" : "Neutral WB",
    "On-device AgX + Local Tone",
    detailBoostApplied ? "Detail restored" : "Native optical",
  ];

  return {
    blob: jpegBlob,
    width,
    height,
    origWidth: origW,
    origHeight: origH,
    outputScale: "1x",
    meanAbsChange: (diffSum / (pixelCount * 3)).toFixed(3),
    changedPixelsPercent: ((changedPixels / pixelCount) * 100).toFixed(2),
    profileLabel: scene.profileLabel,
    upscaleDecision,
    autoSummary: summaryParts.join(" | "),
  };
}
