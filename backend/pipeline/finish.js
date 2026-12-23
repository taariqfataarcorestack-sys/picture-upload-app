import { BAYER_8X8 } from "./config.js";
import {
  clamp,
  clamp01,
  smoothstep,
  srgbToLinearScalar,
  linearToSrgbScalar,
  rgbFloatToLab,
  labToRgbFloat,
  labInSrgbGamut,
  deterministicMicroGrain,
} from "./color.js";
import { gaussianBlur1D } from "./filters.js";

/**
 */
export function finishLabAndDither(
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

    // 1. Polarizer-style sky density ONLY on bright cool/neutral daylight sky (keeps night & sunsets natural)
    const coolSkyGate = (1 - smoothstep(4, 18, b)) * smoothstep(26, 52, L);
    const skyActive = sky * coolSkyGate;
    const skyDarken = skyDepth * skyActive * smoothstep(34, 86, L) * 100;

    // 2. Subtractive color density (film-like depth): protects deep shadows so nothing crushes to 0
    const deepShadowProtect = smoothstep(8, 28, L);
    const richColorMask =
      smoothstep(20, 62, chroma) * (1 - skin * 0.72) * (1 - smoothstep(82, 96, L)) * deepShadowProtect;
    const filmDensity = richColorMask * 1.9 * strC;

    // 3. Subtle prime-lens edge vignette (draws the eye naturally without crushing dark corners)
    const py = Math.floor(i / width);
    const px = i - py * width;
    const dx = px - vigCx;
    const dy = py - vigCy;
    const r2 = (dx * dx + dy * dy) / vigMaxDistSq;
    const vignette = Math.pow(clamp01(r2), 1.65) * vigStrength * 100 * (1 - skin * 0.85) * deepShadowProtect;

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
    const fineGain = (0.34 + scene.sharpenNeed * 0.36) * Math.min(1.08, strength);
    const microGain = 0.16 * Math.min(1.08, strength);
    const posCap = 0.016 * Math.min(1.05, strength); // crisp glass bite without white halos
    const negCap = 0.019 * Math.min(1.05, strength);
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
          (1 - smoothstep(0.78, 0.92, lum[p])) *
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
