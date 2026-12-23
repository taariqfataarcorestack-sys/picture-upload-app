import { clamp, clamp01, smoothstep, srgbToLinearScalar, linearToSrgbScalar } from "./color.js";
import { gaussianBlur1D } from "./filters.js";

/**
 * Stage 3b: True linear-light, dual-scale monotonic tone mapping + semantic relighting.
 * - Operates in linear RGB luminance (no gamma hue twist or chalky skin blow-out).
 * - Automatically expands flat/hazy photos to velvety blacks & clean highlights.
 * - Uses a TRUE C1-continuous hyperbolic highlight shoulder (slope <= 1.0 everywhere).
 * - When SegFormer detects a backlit portrait, independently lifts the subject (+EV)
 *   and gently tucks down the bright background/sky so faces look lit by a reflector.
 * - Applies dual-scale halo-clamped local contrast (fine + macro) for 3D glass pop.
 */
export function applyLocalLaplacianToneMap(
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
  const isNight = scene.sceneProfile === "low_light_night" || scene.sceneProfile === "low_light_neon";
  const shadowLiftEV = clamp(
    (scene.lowLightNeed * 0.44 + (scene.dynamicRange > 160 ? 0.36 : 0.10) + (isBacklit ? 0.34 : 0)) *
      Math.min(1.0, strength),
    0.06,
    0.84,
  );
  // Only anchor blacks on genuinely hazy photos — never crush already-true shadows (< 3/255)
  const blackFloor = isFlatHazy && scene.p02 > 14 ? clamp((scene.p02 / 255) * 0.28, 0.0, 0.020) : 0;
  const highlightRolloff = clamp(0.28 + scene.clippedPct * 5.4 + scene.neonPct * 8.5, 0.28, 0.90);

  // C1-continuous filmic knee in linear luminance (shoulderK > 1 guarantees asymptote strictly < 1.0)
  const knee = scene.lowLightNeed > 0.25 ? 0.52 : scene.clippedPct > 0.01 ? 0.58 : 0.66;
  const span = 1 - knee;
  const shoulderK = 1.08 + highlightRolloff * 0.72;

  // Dual-scale local contrast gains (clamped strictly against white/black edge halos)
  const macroClarity = clamp((isFlatHazy ? 0.28 : 0.22) * Math.min(1.08, strength), 0.12, 0.30);
  const microClarity = clamp((isFlatHazy ? 0.26 : 0.22) * Math.min(1.08, strength), 0.12, 0.29);

  // Calibrated S-contrast pivot around middle gray (0.18 linear) for medium-format depth
  const contrastPower = isFlatHazy ? 1.13 : isNight ? 1.07 : scene.dynamicRange > 185 ? 1.01 : 1.06;
  const midPivot = 0.18;

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const origL = lum[i];
    if (origL <= 1e-5) continue;

    const bMacro = Math.max(macroBase[i], 0.0015);
    const bMicro = Math.max(microBase[i], 0.0015);

    // Gentle shadow lift in linear space (preserves velvety fabric, doorway, tuxedo, and brick texture)
    const shadowMask = Math.pow(1 - clamp01(bMacro / 0.56), 1.85);
    let mapped = bMacro * Math.pow(2, shadowLiftEV * 0.58 * shadowMask);

    // Semantic backlit portrait relighting: lift subject, pull back bright sky/background
    if (isBacklit && personMask) {
      const p = clamp01(personMask[i]);
      const subjectLiftEV = 0.44 * p * (1 - smoothstep(0.46, 0.86, bMacro));
      mapped *= Math.pow(2, subjectLiftEV);
      if (skyMask) {
        const s = clamp01(skyMask[i]);
        const skyPullEV = -0.28 * s * smoothstep(0.26, 0.84, bMacro);
        mapped *= Math.pow(2, skyPullEV);
      }
    } else if (skyMask && scene.clippedPct > 0.005) {
      const s = clamp01(skyMask[i]);
      const skyPullEV = -0.18 * s * smoothstep(0.36, 0.88, bMacro);
      mapped *= Math.pow(2, skyPullEV);
    }

    // Subtle filmic black floor expansion (removes hazy veil cleanly)
    if (blackFloor > 0.001) {
      mapped = Math.max(0, (mapped - blackFloor * 0.38) / (1 - blackFloor * 0.38));
    }

    // Gentle linear contrast around 18% middle gray (gives Leica/Hasselblad presence)
    const pivotScale = Math.pow(Math.max(mapped, 1e-6) / midPivot, contrastPower) * midPivot;
    mapped = mapped * 0.58 + pivotScale * 0.42;

    // Preserve 100% of native edge contrast via multiplicative ratios (no erased leaf/fur/neon edges)
    const personAmt = personMask ? clamp01(personMask[i]) : 0;
    const microWeight = 1 - personAmt * 0.32;
    const macroBaseRatio = bMicro / bMacro;
    const microBaseRatio = origL / bMicro;
    const macroBoost = clamp(
      Math.pow(clamp(macroBaseRatio, 0.35, 2.8), macroClarity * (1 - personAmt * 0.22)),
      0.84,
      1.19,
    );
    const microBoost = clamp(
      Math.pow(clamp(microBaseRatio, 0.35, 2.8), microClarity * microWeight),
      0.82,
      1.21,
    );

    let newL = mapped * macroBaseRatio * macroBoost * microBaseRatio * microBoost;

    // TRUE C1-continuous filmic highlight shoulder applied AFTER detail restoration:
    // slope <= 1.0 everywhere, zero clipped highlights, zero erased sharp edges!
    if (newL > knee) {
      const excess = newL - knee;
      newL = knee + (span * Math.tanh((excess * shoulderK) / span)) / shoulderK;
    }
    newL = clamp01(newL);

    const ratio = clamp(newL / origL, 0.60, 1.92);
    // Preserve hue & prevent single-channel warm highlights (limestone, peppers, lace, neon) from clipping
    const gain = 1 + (ratio - 1) * 0.94;
    let outR = linR[i] * gain;
    let outG = linG[i] * gain;
    let outB = linB[i] * gain;
    const peak = Math.max(outR, outG, outB);
    if (peak > 0.84) {
      const targetPeak = 0.84 + 0.132 * Math.tanh((peak - 0.84) / 0.16);
      const s = targetPeak / peak;
      outR *= s;
      outG *= s;
      outB *= s;
    }
    outR = clamp01(outR);
    outG = clamp01(outG);
    outB = clamp01(outB);

    workingFloat[idx] = linearToSrgbScalar(outR);
    workingFloat[idx + 1] = linearToSrgbScalar(outG);
    workingFloat[idx + 2] = linearToSrgbScalar(outB);
  }
}
