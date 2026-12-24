import fs from "node:fs";
import { MAX_IMAGE_PIXELS, DETAIL_MODEL_PATH } from "./config.js";
import { clamp } from "./color.js";
import { getModelAvailability } from "./models.js";


/**
 * Stage 1 helper: scene exposure, dynamic range, neutral cast, noise & sharpness metrics.
 */
export function analyzeScene(rgb, width, height) {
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
  const gradSamples = [];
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
      gradSamples.push(g);
      if (g < 5.5) {
        lapSum += Math.abs(
          4 * c - lumAt(x - 1, y) - lumAt(x + 1, y) - lumAt(x, y - 1) - lumAt(x, y + 1),
        );
        lapCount++;
      }
    }
  }

  gradSamples.sort((a, b) => a - b);
  const p99Grad = gradSamples.length > 0 ? gradSamples[Math.floor(gradSamples.length * 0.99)] : 0;
  const noiseLevel = lapCount > 24 ? lapSum / lapCount : 0;
  const avgGrad = gradSum / Math.max(1, gradCount);

  // Measure warm/golden ambiance, neon/specular saturated highlights, and linear midtone energy
  let warmSum = 0;
  let neonCount = 0;
  let crushedCount = 0;
  let linSum = 0;
  for (let i = 0; i < pixelCount; i += stride) {
    const idx = i * 3;
    const r = rgb[idx];
    const g = rgb[idx + 1];
    const b = rgb[idx + 2];
    const lum = r * 0.2126 + g * 0.7152 + b * 0.0722;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    const l01 = lum / 255;
    linSum += l01 <= 0.04045 ? l01 / 12.92 : Math.pow((l01 + 0.055) / 1.055, 2.4);
    if (lum > 45 && lum < 210) warmSum += r - b;
    if (lum > 185 && chroma > 58) neonCount++;
    if (lum <= 10) crushedCount++;
  }
  const warmBias = warmSum / Math.max(1, total);
  const neonPct = neonCount / Math.max(1, total);
  const crushedPct = crushedCount / Math.max(1, total);
  const meanLinear = linSum / Math.max(1, total);

  // Illuminant-intent white balance: neutralizes green/magenta cast while preserving
  // authentic golden-hour or warm tungsten atmosphere.
  let wbGains = [1, 1, 1];
  let ambientWarmthPreserved = false;
  if (neutralCount > Math.max(120, total * 0.08)) {
    const avgR = neutralR / neutralCount;
    const avgG = neutralG / neutralCount;
    const avgB = neutralB / neutralCount;
    const gray = (avgR + avgG + avgB) / 3;
    const isWarmScene = warmBias > 8 || avgR > avgB * 1.08;
    ambientWarmthPreserved = isWarmScene;
    const rbBlend = isWarmScene ? 0.12 : 0.24; // keep natural amber warmth intact
    const gBlend = 0.30; // clean subtle fluorescent green/magenta tint
    wbGains = [
      clamp(1 + (gray / Math.max(1, avgR) - 1) * rbBlend, 0.96, 1.05),
      clamp(1 + (gray / Math.max(1, avgG) - 1) * gBlend, 0.96, 1.04),
      clamp(1 + (gray / Math.max(1, avgB) - 1) * rbBlend, 0.95, 1.05),
    ];
  }

  // Distinguish intentional moody night scenes (bright practical lights/neon + deep shadows)
  // from genuinely flat underexposed scenes so night skies never wash out to daylight gray.
  const isIntentionalNight = p50 < 68 && p98 > 145;
  const lowLightNeed =
    p50 < 82
      ? clamp(((82 - p50) / 56) * (isIntentionalNight ? 0.56 : 1.0), 0, isIntentionalNight ? 0.48 : 1.0)
      : 0;
  const highlightNeed = clamp(clippedPct * 4.5 + (p98 > 236 ? (p98 - 236) / 28 : 0), 0, 1);
  const vibranceNeed = clamp(1 - (meanChroma - 20) / 40, 0.0, 0.65);
  const sharpenNeed = clamp(1 - (avgGrad - 5) / 26, 0.32, 0.95);
  const p25 = percentile(0.25);
  const p75 = percentile(0.75);
  const longSide = Math.max(width, height);

  // Automatic scene classification (no manual user presets required)
  let sceneProfile = "balanced_scene";
  let profileLabel = "Balanced Daylight";
  if (lowLightNeed > 0.22 || p50 < 72) {
    sceneProfile = neonPct > 0.008 || isIntentionalNight ? "low_light_neon" : "low_light_night";
    profileLabel = neonPct > 0.008 ? "Night Neon" : "Low-Light Scene";
  } else if (p98 > 235 && p10 < 34 && (p90 - p10) > 155) {
    sceneProfile = "high_contrast_hdr";
    profileLabel = "High-Contrast HDR";
  } else if (meanChroma > 50) {
    sceneProfile = "vivid_subject";
    profileLabel = "Vivid Color Scene";
  } else if (p50 > 156 && crushedPct < 0.02) {
    sceneProfile = "high_key_daylight";
    profileLabel = "Bright Daylight";
  }

  // Dynamic enhancement strength calibrated per scene for crisp medium-format depth
  // without chalky highlights, darkened midtones, or waxy smoothing.
  let autoStrength = 0.80;
  if (sceneProfile === "low_light_night" || sceneProfile === "low_light_neon") autoStrength = 0.74;
  else if (sceneProfile === "high_contrast_hdr") autoStrength = 0.86;
  else if (sceneProfile === "vivid_subject") autoStrength = 0.72;
  else if (sceneProfile === "high_key_daylight") autoStrength = 0.66;

  // Automatic Real-ESRGAN resolution & detail restoration policy:
  // Only upscale genuinely small images (<= 900px) when the model is verified healthy.
  const canUseEsrgan = getModelAvailability().realEsrgan && fs.existsSync(DETAIL_MODEL_PATH);
  let autoOutputScale = "1x";
  let autoDetailBoost = false;
  let upscaleDecision = "Native optical resolution preserved";
  if (canUseEsrgan && longSide <= 900 && width * height * 4 <= MAX_IMAGE_PIXELS) {
    autoOutputScale = "2x";
    autoDetailBoost = true;
    upscaleDecision = "Auto 2x Real-ESRGAN restoration (low-res input)";
  } else if (canUseEsrgan && avgGrad < 6.5 && p99Grad < 24 && longSide <= 1600) {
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
    meanLinear,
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
    isIntentionalNight,
    highlightNeed,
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
