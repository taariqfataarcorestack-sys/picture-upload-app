import { clamp, clamp01, smoothstep, srgbToLinearScalar, linearToSrgbScalar } from "./color.js";
import { guidedFilterGray } from "./filters.js";

/**
 * C1-continuous rational highlight roll-off whose slope is 1.0 at the knee and
 * asymptotically approaches 1.0 (never capping bright whites into muddy gray).
 */
function rollOffHighlight(x, knee, strength) {
  if (x <= knee) return x;
  const span = 1 - knee;
  const t = (x - knee) / span;
  return knee + span * (t / (1 + strength * t));
}

function downsample2x(src, w, h) {
  const dw = Math.max(1, (w + 1) >> 1);
  const dh = Math.max(1, (h + 1) >> 1);
  const dst = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const sy0 = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, sy0 + 1);
    const r0 = sy0 * w;
    const r1 = sy1 * w;
    const dr = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx0 = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, sx0 + 1);
      dst[dr + x] = (src[r0 + sx0] + src[r0 + sx1] + src[r1 + sx0] + src[r1 + sx1]) * 0.25;
    }
  }
  return { data: dst, w: dw, h: dh };
}

function upsampleBilinear(src, sw, sh, dw, dh) {
  const dst = new Float32Array(dw * dh);
  const scaleX = sw / dw;
  const scaleY = sh / dh;
  for (let y = 0; y < dh; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = clamp(Math.floor(fy), 0, sh - 1);
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = clamp01(fy - y0);
    const wy0 = 1 - wy;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    const dr = y * dw;
    for (let x = 0; x < dw; x++) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = clamp(Math.floor(fx), 0, sw - 1);
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = clamp01(fx - x0);
      const top = src[r0 + x0] * (1 - wx) + src[r0 + x1] * wx;
      const bot = src[r1 + x0] * (1 - wx) + src[r1 + x1] * wx;
      dst[dr + x] = top * wy0 + bot * wy;
    }
  }
  return dst;
}

/**
 * Edge-aware Local Laplacian remapping curve (Paris / Aubry fast approximation):
 * Smoothly amplifies medium/fine texture details while leaving large step edges
 * untouched — creating crisp 3D depth with ZERO dark or bright halos!
 */
function remapDetail(d, alpha, sigmaEdge, noiseGate) {
  const ad = Math.abs(d);
  if (ad <= noiseGate) return d;
  const sign = d >= 0 ? 1 : -1;
  // Soft fade in above noise floor and fade back to 1.0 past strong structural edges
  const noiseFade = smoothstep(noiseGate, noiseGate * 2.4, ad);
  const edgeKeep = 1 - smoothstep(sigmaEdge * 0.55, sigmaEdge * 1.65, ad);
  const gain = 1 + (alpha - 1) * noiseFade * edgeKeep;
  return sign * ad * gain;
}

/**
 * Stage 3b: True Multi-Scale Local Laplacian Pyramid Tone Mapping (4 levels)
 * paired with Guided Filter macro base illumination for halo-free Smart HDR depth.
 * - Macro level: balanced shadow lift & sky highlight roll-off without milky blacks.
 * - Mid / Fine / Micro Laplacian bands: edge-aware detail shaping across 3 octaves.
 * - Supports Photographic Styles `tone` (-100..100: Moody/Rich <-> Airy/Bright).
 */
export function applyLocalLaplacianToneMap(
  workingFloat,
  width,
  height,
  scene,
  strength,
  { skyMask = null, personMask = null, sceneStats = null, options = null } = {},
) {
  const pixelCount = width * height;
  const linR = new Float32Array(pixelCount);
  const linG = new Float32Array(pixelCount);
  const linB = new Float32Array(pixelCount);
  const lum = new Float32Array(pixelCount);
  const logLum = new Float32Array(pixelCount);
  const LOG_EPS = 0.0025;

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const r = srgbToLinearScalar(clamp01(workingFloat[idx]));
    const g = srgbToLinearScalar(clamp01(workingFloat[idx + 1]));
    const b = srgbToLinearScalar(clamp01(workingFloat[idx + 2]));
    linR[i] = r;
    linG[i] = g;
    linB[i] = b;
    const y = r * 0.2126 + g * 0.7152 + b * 0.0722;
    lum[i] = y;
    logLum[i] = Math.log(y + LOG_EPS);
  }

  // Build 4-level Gaussian pyramid in log-luminance domain for perceptually uniform stops
  const minDim = Math.min(width, height);
  const macroR = clamp(Math.round(minDim / 48), 4, 24);
  const macroBase = guidedFilterGray(lum, lum, width, height, macroR, 0.032);

  const g0 = { data: logLum, w: width, h: height };
  const g1 = downsample2x(g0.data, g0.w, g0.h);
  const g2 = downsample2x(g1.data, g1.w, g1.h);
  const g3 = downsample2x(g2.data, g2.w, g2.h);

  // Build corresponding Laplacian detail bands (L0=fine, L1=mid, L2=broad)
  const u1 = upsampleBilinear(g1.data, g1.w, g1.h, g0.w, g0.h);
  const u2 = upsampleBilinear(g2.data, g2.w, g2.h, g1.w, g1.h);
  const u3 = upsampleBilinear(g3.data, g3.w, g3.h, g2.w, g2.h);

  const l0 = new Float32Array(g0.w * g0.h);
  const l1 = new Float32Array(g1.w * g1.h);
  const l2 = new Float32Array(g2.w * g2.h);
  for (let i = 0; i < l0.length; i++) l0[i] = g0.data[i] - u1[i];
  for (let i = 0; i < l1.length; i++) l1[i] = g1.data[i] - u2[i];
  for (let i = 0; i < l2.length; i++) l2[i] = g2.data[i] - u3[i];

  const isFlatHazy = scene.dynamicRange < 145 && scene.p10 > 28 && scene.p90 < 224;
  const isBacklit = Boolean(sceneStats?.isBacklitPortrait);
  const isNight = scene.sceneProfile === "low_light_night" || scene.sceneProfile === "low_light_neon";
  const isHighKey = scene.sceneProfile === "high_key_daylight";

  const style = options?.style || "auto";
  const userShadows = (options?.adjustments?.shadows || 0) / 100;
  const userTone = (options?.adjustments?.tone || 0) / 100; // -1 Moody/Rich .. +1 Airy/Bright
  const styleShadowDelta =
    style === "night" ? 0.30 : style === "portrait" ? 0.14 : style === "natural" ? -0.06 : style === "vivid" ? -0.04 : 0;
  const styleClarityMult =
    style === "crisp" ? 1.28 : style === "vivid" ? 1.14 : style === "portrait" ? 0.80 : style === "natural" ? 0.88 : 1.0;

  // Remap multi-scale Laplacian detail bands in log-stop space (halo-free!)
  const strC = Math.min(1.0, strength);
  const noiseStop = 0.045 + clamp(scene.noiseLevel * 0.015, 0, 0.12);
  const alphaFine = 1 + clamp((isFlatHazy ? 0.22 : 0.18) * styleClarityMult * strC, 0.04, 0.34);
  const alphaMid = 1 + clamp((isFlatHazy ? 0.26 : 0.20) * styleClarityMult * strC, 0.05, 0.36);
  const alphaBroad = 1 + clamp((isFlatHazy ? 0.20 : 0.14) * styleClarityMult * strC, 0.03, 0.28);

  const l0r = new Float32Array(l0.length);
  const l1r = new Float32Array(l1.length);
  const l2r = new Float32Array(l2.length);
  for (let i = 0; i < l0.length; i++) l0r[i] = remapDetail(l0[i], alphaFine, 0.36, noiseStop);
  for (let i = 0; i < l1.length; i++) l1r[i] = remapDetail(l1[i], alphaMid, 0.44, noiseStop * 0.72);
  for (let i = 0; i < l2.length; i++) l2r[i] = remapDetail(l2[i], alphaBroad, 0.56, noiseStop * 0.50);

  // Reconstruct just the delta added by the Laplacian remapping across all 3 octaves
  const d2 = new Float32Array(l2.length);
  for (let i = 0; i < d2.length; i++) d2[i] = l2r[i] - l2[i];
  const d2Up = upsampleBilinear(d2, g2.w, g2.h, g1.w, g1.h);
  const d1 = new Float32Array(l1.length);
  for (let i = 0; i < d1.length; i++) d1[i] = d2Up[i] + (l1r[i] - l1[i]);
  const d1Up = upsampleBilinear(d1, g1.w, g1.h, g0.w, g0.h);
  const lapDeltaLog = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) lapDeltaLog[i] = d1Up[i] + (l0r[i] - l0[i]);

  // Base exposure & shadow lift (restrained on daylight/portraits so Retinexformer + Laplacian shine cleanly)
  const isPortraitHDR = isBacklit || scene.sceneProfile === "backlit_portrait";
  const baseShadowEV = isNight
    ? scene.lowLightNeed * 0.88 + 0.12
    : scene.lowLightNeed > 0.15
      ? scene.lowLightNeed * 1.00 + (scene.dynamicRange > 160 ? 0.28 : 0.20)
      : isPortraitHDR
        ? (sceneStats?.faceTrulyDark ? 0.34 : 0.24)
        : scene.dynamicRange > 160
          ? 0.36
          : 0.22;
  const shadowLiftEV = clamp(
    (baseShadowEV + styleShadowDelta + userShadows * 0.78 + userTone * 0.42) * Math.min(1.05, strength),
    -0.30,
    1.45,
  );

  const globalLiftEV =
    scene.lowLightNeed > 0.18
      ? clamp((scene.lowLightNeed - 0.14) * (isNight ? 0.36 : 0.62), 0, isNight ? 0.34 : 0.48)
      : 0;
  const toneMidEV = userTone * 0.44;
  const toneGamma = 1 - userTone * 0.14; // moody (<0) adds gentle rich curve, airy (>0) opens midtones

  const blackFloor = isFlatHazy && scene.p02 > 22 ? clamp((scene.p02 / 255) * 0.18, 0, 0.012) : 0;

  const knee = isHighKey ? 0.78 : isPortraitHDR ? 0.64 : scene.clippedPct > 0.03 ? 0.68 : 0.74;
  const shoulderStrength = clamp(
    (isPortraitHDR ? 0.20 : 0.08) + scene.clippedPct * 0.85 + scene.neonPct * 1.4,
    0.08,
    isHighKey ? 0.16 : 0.36,
  );

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const origL = lum[i];
    if (origL <= 1e-5) continue;

    const bMacro = Math.max(macroBase[i], 0.0012);
    const deepBlackGuard = isNight
      ? smoothstep(0.005, 0.040, bMacro)
      : smoothstep(0.0028, 0.020, bMacro);
    const shadowMask = Math.pow(1 - clamp01(bMacro / (isNight ? 0.42 : 0.48)), isNight ? 1.90 : 1.55) * deepBlackGuard;

    let mapped = bMacro * Math.pow(2, (globalLiftEV + toneMidEV) * deepBlackGuard + shadowLiftEV * (isNight ? 0.70 : 0.86) * shadowMask);
    if (Math.abs(userTone) > 0.01) {
      mapped = Math.pow(Math.max(1e-5, mapped), toneGamma);
    }

    if (isBacklit && sceneStats?.faceTrulyDark && personMask) {
      const p = clamp01(personMask[i]);
      const subjectLiftEV = 0.20 * p * smoothstep(0.015, 0.06, bMacro) * (1 - smoothstep(0.14, 0.34, bMacro));
      mapped *= Math.pow(2, subjectLiftEV);
    }
    if (skyMask && (isBacklit || scene.clippedPct > 0.01)) {
      const s = clamp01(skyMask[i]);
      const skyPullEV = (isBacklit ? -0.26 : -0.14) * s * smoothstep(0.46, 0.92, bMacro);
      mapped *= Math.pow(2, skyPullEV);
    }

    if (blackFloor > 0.001) {
      mapped = Math.max(0, (mapped - blackFloor * 0.30) / (1 - blackFloor * 0.30));
    }

    // Recombine macro tone ratio with multi-scale Local Laplacian detail boost (shadow-protected!)
    const personAmt = personMask ? clamp01(personMask[i]) : 0;
    const detailWeight = (1 - personAmt * 0.28) * (0.35 + 0.65 * smoothstep(0.008, 0.08, bMacro));
    // Asymmetric negative clamp so deep pine needles & shadows never collapse under Laplacian remapping
    let dLog = lapDeltaLog[i] * detailWeight;
    if (dLog < 0) dLog *= 0.38 + 0.62 * smoothstep(0.012, 0.14, bMacro);
    dLog = clamp(dLog, -0.22, 0.26);

    const macroRatio = origL / bMacro;
    let newL = mapped * macroRatio * Math.exp(dLog);
    newL = clamp01(rollOffHighlight(newL, knee, shoulderStrength));

    const edgeDiff = Math.abs(origL - bMacro);
    const haloGuard = isNight ? 1 - smoothstep(0.08, 0.34, edgeDiff) * 0.24 : 1.0;
    const maxRatio = (isNight ? 2.02 : 2.55) * haloGuard + (1 - haloGuard) * 1.15;
    const ratio = clamp(newL / origL, isNight ? 0.80 : 0.86, maxRatio);
    let outR = linR[i] * ratio;
    let outG = linG[i] * ratio;
    let outB = linB[i] * ratio;

    const peak = Math.max(outR, outG, outB);
    if (peak > 0.94) {
      const targetPeak = rollOffHighlight(peak, 0.94, 0.32);
      const s = targetPeak / peak;
      outR *= s;
      outG *= s;
      outB *= s;
    }

    workingFloat[idx] = linearToSrgbScalar(clamp01(outR));
    workingFloat[idx + 1] = linearToSrgbScalar(clamp01(outG));
    workingFloat[idx + 2] = linearToSrgbScalar(clamp01(outB));
  }
}
