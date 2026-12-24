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

/**
 * Stage 3b: True linear-light, edge-preserving Guided Filter Local Tone Mapping
 * + semantic backlit relighting modeled on Smart HDR.
 * - Eliminates Gaussian edge halos around hair, rooflines, and bright windows.
 * - Keeps whites luminous (no gray ceiling) while preserving highlight gradation.
 * - Opens shadow readability cleanly on dark & backlit scenes without crushing blacks
 *   or darkening well-exposed midtones.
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

  // Dual-scale edge-preserving Guided Filter (halo-free illumination vs. texture)
  const minDim = Math.min(width, height);
  const macroR = clamp(Math.round(minDim / 48), 4, 24);
  const microR = clamp(Math.round(minDim / 160), 2, 7);
  const macroBase = guidedFilterGray(lum, lum, width, height, macroR, 0.032);
  const microBase = guidedFilterGray(lum, lum, width, height, microR, 0.012);

  const isFlatHazy = scene.dynamicRange < 145 && scene.p10 > 28 && scene.p90 < 224;
  const isBacklit = Boolean(sceneStats?.isBacklitPortrait);
  const isNight = scene.sceneProfile === "low_light_night" || scene.sceneProfile === "low_light_neon";
  const isHighKey = scene.sceneProfile === "high_key_daylight";

  const style = options?.style || "auto";
  const userShadows = (options?.adjustments?.shadows || 0) / 100;
  const styleShadowDelta =
    style === "night" ? 0.30 : style === "portrait" ? 0.14 : style === "natural" ? -0.08 : style === "vivid" ? -0.06 : 0;
  const styleClarityMult =
    style === "crisp" ? 1.32 : style === "vivid" ? 1.18 : style === "portrait" ? 0.80 : style === "natural" ? 0.86 : 1.0;

  // Restrained daylight/portrait shadow lift (Retinexformer already balances faces!)
  // Strong lift strictly reserved for genuinely underexposed / night scenes.
  const isPortraitHDR = isBacklit || scene.sceneProfile === "backlit_portrait";
  const baseShadowEV = isNight
    ? scene.lowLightNeed * 0.88 + 0.12
    : scene.lowLightNeed > 0.15
      ? scene.lowLightNeed * 1.02 + (scene.dynamicRange > 160 ? 0.30 : 0.22)
      : isPortraitHDR
        ? (sceneStats?.faceTrulyDark ? 0.34 : 0.24)
        : scene.dynamicRange > 160
          ? 0.38
          : 0.22;
  const shadowLiftEV = clamp(
    (baseShadowEV + styleShadowDelta + userShadows * 0.78) * Math.min(1.05, strength),
    0.0,
    1.45,
  );

  const globalLiftEV =
    scene.lowLightNeed > 0.18
      ? clamp((scene.lowLightNeed - 0.14) * (isNight ? 0.36 : 0.65), 0, isNight ? 0.34 : 0.50)
      : 0;

  const blackFloor = isFlatHazy && scene.p02 > 22 ? clamp((scene.p02 / 255) * 0.18, 0, 0.012) : 0;

  const knee = isHighKey ? 0.78 : isPortraitHDR ? 0.64 : scene.clippedPct > 0.03 ? 0.68 : 0.74;
  const shoulderStrength = clamp(
    (isPortraitHDR ? 0.20 : 0.08) + scene.clippedPct * 0.85 + scene.neonPct * 1.4,
    0.08,
    isHighKey ? 0.16 : 0.36,
  );

  const macroClarity = clamp((isFlatHazy ? 0.24 : 0.22) * styleClarityMult * Math.min(1.0, strength), 0.06, 0.36);
  const microClarity = clamp((isFlatHazy ? 0.24 : 0.23) * styleClarityMult * Math.min(1.0, strength), 0.06, 0.35);

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const origL = lum[i];
    if (origL <= 1e-5) continue;

    const bMacro = Math.max(macroBase[i], 0.0012);
    const bMicro = Math.max(microBase[i], 0.0012);

    // Anchor ONLY true near-blacks (sRGB ~0-16) so dark trees, leaves, and hair curls stay open and readable
    const deepBlackGuard = isNight
      ? smoothstep(0.005, 0.040, bMacro)
      : smoothstep(0.0028, 0.020, bMacro);
    const shadowMask = Math.pow(1 - clamp01(bMacro / (isNight ? 0.42 : 0.48)), isNight ? 1.90 : 1.55) * deepBlackGuard;

    let mapped = bMacro * Math.pow(2, globalLiftEV * deepBlackGuard + shadowLiftEV * (isNight ? 0.70 : 0.86) * shadowMask);

    // NO hard personMask EV step (prevents glowing shoulder halos & milky lifted jackets!).
    // Only apply gentle recovery when actual detected face/skin is truly dark.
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

    const personAmt = personMask ? clamp01(personMask[i]) : 0;
    const microWeight = 1 - personAmt * 0.16;
    const macroBaseRatio = bMicro / bMacro;
    const microBaseRatio = origL / bMicro;
    const noiseGate = 0.020 + clamp(scene.noiseLevel * 0.009, 0, 0.072);
    const microEnergy = smoothstep(noiseGate, noiseGate * 2.6, Math.abs(microBaseRatio - 1));
    const macroEnergy = smoothstep(noiseGate * 0.7, noiseGate * 2.2, Math.abs(macroBaseRatio - 1));
    const shadowNoiseDamp = (isNight ? 0.55 : 0.74) + (isNight ? 0.45 : 0.26) * smoothstep(0.012, 0.12, bMacro);
    const macroBoost = clamp(
      Math.pow(clamp(macroBaseRatio, 0.45, 2.2), macroClarity * macroEnergy * (1 - personAmt * 0.14) * (isNight ? shadowNoiseDamp : 1)),
      isNight ? 0.92 : 0.90,
      isNight ? 1.12 : 1.19,
    );
    const microBoost = clamp(
      Math.pow(clamp(microBaseRatio, 0.45, 2.2), microClarity * microEnergy * microWeight * shadowNoiseDamp),
      isNight ? 0.93 : 0.90,
      isNight ? 1.11 : 1.19,
    );

    let newL = mapped * macroBaseRatio * macroBoost * microBaseRatio * microBoost;
    newL = clamp01(rollOffHighlight(newL, knee, shoulderStrength));

    const edgeDiff = Math.abs(origL - bMacro);
    const haloGuard = isNight ? 1 - smoothstep(0.08, 0.34, edgeDiff) * 0.24 : 1.0;
    const maxRatio = (isNight ? 2.02 : 2.55) * haloGuard + (1 - haloGuard) * 1.15;
    const ratio = clamp(newL / origL, isNight ? 0.80 : 0.84, maxRatio);
    let outR = linR[i] * ratio;
    let outG = linG[i] * ratio;
    let outB = linB[i] * ratio;

    // Only softly compress channels actually above 0.94 so whites stay crisp 250-254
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
