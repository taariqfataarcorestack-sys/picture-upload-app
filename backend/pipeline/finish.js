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
  options = null,
) {
  const pixelCount = width * height;
  const style = options?.style || "auto";
  const userVib = (options?.adjustments?.vibrance || 0) / 100;
  const userSharp = (options?.adjustments?.sharpness || 0) / 100;

  // Step 6a: OkLab / AgX-inspired highlight desaturation — protects neon/blown speculars
  // while keeping warm golden-hour peach/amber clouds rich and never chalky gray.
  const isWarmGolden = scene.warmBias > 12;
  const hasHotHighlights = scene.neonPct > 0.008 || scene.clippedPct > 0.03;
  const okStart = isWarmGolden ? 0.90 : hasHotHighlights ? 0.84 : 0.89;
  const okSpan = 1 - okStart;
  const desatStrength = clamp(
    (isWarmGolden ? 0.04 : 0.06) + scene.neonPct * 14 + scene.clippedPct * (isWarmGolden ? 1.2 : 2.5),
    0.04,
    isWarmGolden ? 0.28 : 0.56,
  );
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
      const roll = 1 - hiT * hiT * desatStrength * 0.55;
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

  // Step 6b: Clean Smart HDR semantic color balance (no muddy darkening or orange/yellow cast)
  const lab = rgbFloatToLab(workingFloat, pixelCount);
  const strC = Math.min(1.0, strength);
  const styleVibDelta = style === "vivid" ? 0.22 : style === "portrait" ? 0.04 : style === "natural" ? -0.05 : 0;
  const skyDepth = (style === "vivid" ? 0.036 : 0.022) * strC;
  const skyBoost = (style === "vivid" ? 0.16 : 0.09) * strC;
  const skyCoolB = (style === "vivid" ? -1.2 : -0.85) * strC;
  const vibBoost = clamp(scene.vibranceNeed * 0.12 * strC + styleVibDelta + userVib * 0.34, -0.28, 0.50);
  const skinWarmA = (style === "portrait" ? 0.28 : 0.16) * strC;
  const skinWarmB = (style === "portrait" ? 0.26 : 0.18) * strC;
  const hasPortrait = style === "portrait" || (Boolean(personMask) && scene.sceneProfile === "backlit_portrait");

  const vigCx = width * 0.5;
  const vigCy = height * (hasPortrait ? 0.44 : 0.48);
  const vigMaxDistSq = vigCx * vigCx + vigCy * vigCy;
  const vigStrength = hasPortrait ? 0.010 : scene.lowLightNeed > 0.35 ? 0.010 : 0.018;

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const L = lab[idx];
    const a = lab[idx + 1];
    const b = lab[idx + 2];
    const sky = clamp01(skyMask[i]);
    const skin = clamp01(Math.max(skinMask[i], personMask[i] * skinColorMask[i]));
    const foliage = clamp01(foliageMask[i]);
    const chroma = Math.hypot(a, b);

    const coolSkyGate = (1 - smoothstep(2, 14, b)) * smoothstep(28, 56, L);
    const skyActive = sky * coolSkyGate;
    const skyDarken = skyDepth * skyActive * smoothstep(42, 86, L) * 100;

    // Gentle subtractive depth on vivid midtones for filmic richness
    const deepShadowProtect = smoothstep(16, 40, L);
    const richColorMask =
      smoothstep(24, 64, chroma) * (1 - skin * 0.85) * (1 - smoothstep(78, 92, L)) * deepShadowProtect;
    const filmDensity = richColorMask * (isWarmGolden ? 0.72 : 0.52) * strC;

    const py = Math.floor(i / width);
    const px = i - py * width;
    const dx = px - vigCx;
    const dy = py - vigCy;
    const r2 = (dx * dx + dy * dy) / vigMaxDistSq;
    const vignette = Math.pow(clamp01(r2), 1.9) * vigStrength * 100 * (1 - skin * 0.9) * deepShadowProtect;

    // Only nudge genuinely shadowy skin (L < 46) — NEVER wash out sculpted faces!
    const skinLumaLift = skin * smoothstep(12, 26, L) * (1 - smoothstep(32, 48, L)) * 0.9 * strC;
    const newL = clamp(L - skyDarken - filmDensity - vignette + skinLumaLift, 0, 100);

    // 5. Restrained vibrance on muted tones + clean natural emerald foliage + true neutral skin
    const vibMask = 1 - smoothstep(16, 46, chroma);
    const vib = (vibBoost * vibMask + skyBoost * skyActive) * (1 - skin * 0.90) * (1 - foliage * 0.60);

    const foliageShiftA = -0.85 * foliage * smoothstep(10, 30, chroma) * strC;
    const foliageShiftB = -0.65 * foliage * smoothstep(14, 38, b) * strC;

    let outA =
      a * (1 + vib) * (1 - skin) +
      (a * 0.99 + skinWarmA) * skin +
      foliageShiftA;
    let outB =
      (b * (1 + vib) + skyCoolB * skyActive * (1 - skin)) * (1 - skin) +
      (b * 0.99 + skinWarmB) * skin +
      foliageShiftB;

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

  // Step 6c: Lens-PSF Clamped Richardson-Lucy Deconvolution + micro-definition
  // Inverts mild optical lens MTF blur strictly within 3x3 local min/max bounds (ZERO halos!).
  const lum = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) lum[i] = lab[i * 3] / 100;

  const psfSigma = detailBoostApplied ? 0.72 : 0.80;
  const styleSharpMult =
    style === "crisp" ? 1.48 : style === "portrait" ? 0.82 : style === "natural" ? 0.86 : style === "vivid" ? 1.18 : 1.0;
  const sharpScale = clamp(styleSharpMult * (1 + userSharp * 0.85), 0.12, 2.2);

  // Fast 2-iteration multiplicative Richardson-Lucy estimate on luminance plane
  const est = new Float32Array(lum);
  const ratioBuf = new Float32Array(pixelCount);
  const rlWeight = clamp((detailBoostApplied ? 0.44 : 0.36 + scene.sharpenNeed * 0.24) * Math.min(1.05, strength) * sharpScale, 0.08, 0.82);
  for (let iter = 0; iter < 2; iter++) {
    const conv = gaussianBlur1D(est, width, height, psfSigma);
    for (let i = 0; i < pixelCount; i++) {
      ratioBuf[i] = clamp((lum[i] + 0.018) / (conv[i] + 0.018), 0.72, 1.38);
    }
    const corr = gaussianBlur1D(ratioBuf, width, height, psfSigma);
    for (let i = 0; i < pixelCount; i++) {
      est[i] = clamp01(est[i] * corr[i]);
    }
  }

  const fineBlur = gaussianBlur1D(lum, width, height, detailBoostApplied ? 0.65 : 0.72);
  const microBlur = gaussianBlur1D(lum, width, height, 1.85);
  const fineGain = (detailBoostApplied ? 0.36 : 0.30 + scene.sharpenNeed * 0.28) * Math.min(1.05, strength) * sharpScale;
  const microGain = (detailBoostApplied ? 0.18 : 0.16) * Math.min(1.05, strength) * sharpScale;
  const posCap = (detailBoostApplied ? 0.032 : 0.026) * Math.min(1.05, strength) * Math.max(1, sharpScale * 0.75);
  const negCap = (detailBoostApplied ? 0.034 : 0.028) * Math.min(1.05, strength) * Math.max(1, sharpScale * 0.75);
  const baseNoiseFloor = detailBoostApplied ? 0.030 : 0.020;
  const noiseFloor = baseNoiseFloor + clamp(scene.noiseLevel * 0.0075, 0, 0.048);

  for (let y = 0; y < height; y++) {
    const yPrev = y > 0 ? y - 1 : 0;
    const yNext = y < height - 1 ? y + 1 : height - 1;
    for (let x = 0; x < width; x++) {
      const xPrev = x > 0 ? x - 1 : 0;
      const xNext = x < width - 1 ? x + 1 : width - 1;
      const p = y * width + x;
      const c = lum[p];
      const nTL = lum[yPrev * width + xPrev];
      const nT = lum[yPrev * width + x];
      const nTR = lum[yPrev * width + xNext];
      const nL = lum[y * width + xPrev];
      const nR = lum[y * width + xNext];
      const nBL = lum[yNext * width + xPrev];
      const nB = lum[yNext * width + x];
      const nBR = lum[yNext * width + xNext];

      const gx = -nTL + nTR - 2 * nL + 2 * nR - nBL + nBR;
      const gy = -nTL - 2 * nT - nTR + nBL + 2 * nB + nBR;
      const grad = Math.hypot(gx, gy);

      const localMin = Math.min(c, nTL, nT, nTR, nL, nR, nBL, nB, nBR);
      const localMax = Math.max(c, nTL, nT, nTR, nL, nR, nBL, nB, nBR);
      const edgeContrast = localMax - localMin;

      const shadowCore = 0.45 + 0.55 * smoothstep(0.08, 0.30, c);
      const mask =
        smoothstep(noiseFloor, noiseFloor * 2.4, grad) *
        smoothstep(noiseFloor * 0.40, noiseFloor * 1.25, edgeContrast) *
        shadowCore *
        (1 - smoothstep(0.86, 0.97, c)) *
        (1 - clamp01(skinMask[p]) * 0.72) *
        (1 - clamp01(foliageMask[p]) * 0.30) *
        (1 - clamp01(skyMask[p]) * 0.94);

      const psfDelta = clamp(est[p] - c, -negCap, posCap);
      const fine = clamp(c - fineBlur[p], -negCap, posCap);
      const micro = clamp(fineBlur[p] - microBlur[p], -negCap * 0.8, posCap * 0.8);
      const rawSharp = c + (psfDelta * rlWeight + fine * fineGain + micro * microGain) * mask;
      const margin = 0.010;
      lab[p * 3] = clamp01(clamp(rawSharp, Math.max(0, localMin - margin), Math.min(1, localMax + margin))) * 100;
    }
  }

  // Step 6d: Clean 8x8 Bayer anti-banding dither (zero added sensor noise on clean skies & skin)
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
      const dither = ((BAYER_8X8[by + (x & 7)] + 0.5) / 64 - 0.5) * 0.55;
      const src = p * 3;
      rgba[dst] = clamp(Math.round(clamp01(finalRgbFloat[src]) * 255 + dither), 0, 255);
      rgba[dst + 1] = clamp(Math.round(clamp01(finalRgbFloat[src + 1]) * 255 + dither), 0, 255);
      rgba[dst + 2] = clamp(Math.round(clamp01(finalRgbFloat[src + 2]) * 255 + dither), 0, 255);
      rgba[dst + 3] = a;
    }
  }
  return rgba;
}
