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
  featureMasks = null,
) {
  const hairMask = featureMasks?.hairMask || null;
  const eyeBrowMask = featureMasks?.eyeBrowMask || null;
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

  // Step 6b: Multi-Zone White Balance (sky / shadow / skin) + clean Smart HDR color balance
  const lab = rgbFloatToLab(workingFloat, pixelCount);
  const strC = Math.min(1.0, strength);
  const userColor = (options?.adjustments?.color || 0) / 100; // -1 Muted .. +1 Rich
  const userUndertone = (options?.adjustments?.undertone || 0) / 100; // -1 Cool/Rose .. +1 Amber/Golden
  const styleVibDelta = style === "vivid" ? 0.22 : style === "portrait" ? 0.04 : style === "natural" ? -0.05 : 0;
  const skyDepth = (style === "vivid" ? 0.036 : 0.022) * strC;
  const skyBoost = (style === "vivid" ? 0.16 : 0.09) * strC;
  const skyCoolB = (style === "vivid" ? -1.2 : -0.85) * strC;
  const vibBoost = clamp(scene.vibranceNeed * 0.12 * strC + styleVibDelta + userVib * 0.34 + userColor * 0.38, -0.52, 0.62);
  const skinWarmA = (style === "portrait" ? 0.28 : 0.16) * strC;
  const skinWarmB = (style === "portrait" ? 0.26 : 0.18) * strC;
  const hasPortrait = style === "portrait" || (Boolean(personMask) && scene.sceneProfile === "backlit_portrait");

  // Measure per-zone color casts independently (multi-illuminant WB)
  const zoneStride = Math.max(1, Math.floor(pixelCount / 36_000));
  let skyBsum = 0, skyCnt = 0;
  let shAsum = 0, shBsum = 0, shCnt = 0;
  let skAsum = 0, skCnt = 0;
  for (let i = 0; i < pixelCount; i += zoneStride) {
    const idx = i * 3;
    const L = lab[idx], a = lab[idx + 1], b = lab[idx + 2];
    const ch = Math.hypot(a, b);
    const sky = skyMask[i];
    const fol = foliageMask[i];
    const sk = Math.max(skinMask[i], personMask[i] * skinColorMask[i]);
    if (sky > 0.45 && L > 45 && ch < 16) {
      skyBsum += b;
      skyCnt++;
    } else if (L > 6 && L < 38 && sky < 0.25 && fol < 0.25 && sk < 0.25 && ch < 16) {
      shAsum += a;
      shBsum += b;
      shCnt++;
    } else if (sk > 0.45 && L > 22 && L < 88) {
      skAsum += a;
      skCnt++;
    }
  }
  const isNightCool = scene.sceneProfile === "low_light_night" || scene.sceneProfile === "low_light_neon";
  const skyNeutralB = !isWarmGolden && skyCnt > 60 && (skyBsum / skyCnt) > 1.4
    ? -clamp(((skyBsum / skyCnt) - 1.0) * 0.52, 0, 3.0) * strC
    : 0;
  const shMeanA = shCnt > 80 ? shAsum / shCnt : 0;
  const shMeanB = shCnt > 80 ? shBsum / shCnt : 0;
  const shadowCorrA = !isNightCool && shMeanA < -2.2 ? clamp((-shMeanA - 1.4) * 0.35, 0, 2.0) * strC : 0;
  const shadowCorrB = !isNightCool && shMeanB < -2.8 ? clamp((-shMeanB - 1.8) * 0.35, 0, 2.4) * strC : 0;
  const skinCorrA = skCnt > 40 && (skAsum / skCnt) < 5.0 ? clamp((5.0 - (skAsum / skCnt)) * 0.28, 0, 1.5) * strC : 0;

  // Photographic Style Undertone (keeps blacks anchored, shifts midtones/skin smoothly)
  const utA = userUndertone * 1.4;
  const utB = userUndertone * 4.2;

  const vigCx = width * 0.5;
  const vigCy = height * (hasPortrait ? 0.44 : 0.48);
  const vigMaxDistSq = vigCx * vigCx + vigCy * vigCy;
  const vigStrength = hasPortrait ? 0.005 : scene.lowLightNeed > 0.35 ? 0.006 : 0.006;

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

    // Gentle subtractive depth ONLY on bright vivid non-foliage midtones
    const deepShadowProtect = smoothstep(30, 60, L);
    const richColorMask =
      smoothstep(24, 64, chroma) * (1 - skin * 0.85) * (1 - foliage * 0.85) * (1 - smoothstep(78, 92, L)) * deepShadowProtect;
    const filmDensity = richColorMask * (isWarmGolden ? 0.56 : 0.36) * strC;

    const py = Math.floor(i / width);
    const px = i - py * width;
    const dx = px - vigCx;
    const dy = py - vigCy;
    const r2 = (dx * dx + dy * dy) / vigMaxDistSq;
    const vignette = Math.pow(clamp01(r2), 2.0) * vigStrength * 100 * (1 - skin * 0.9) * (1 - foliage * 0.85) * deepShadowProtect;

    // Gently open shadowed trees/leaves and genuinely shadowy skin so foliage & hair stay legible
    const foliageLift = foliage * smoothstep(1.5, 9, L) * (1 - smoothstep(38, 68, L)) * 5.8 * strC;
    const skinLumaLift = skin * smoothstep(12, 26, L) * (1 - smoothstep(32, 48, L)) * 1.1 * strC;
    const newL = clamp(L - skyDarken - filmDensity - vignette + foliageLift + skinLumaLift, 0, 100);

    // 5. Restrained vibrance on muted tones + natural evergreen/olive foliage + true neutral skin
    const vibMask = 1 - smoothstep(16, 46, chroma);
    const vib = (vibBoost * vibMask + skyBoost * skyActive) * (1 - skin * 0.90) * (1 - foliage * 0.62);

    const foliageShiftA = -0.20 * foliage * smoothstep(12, 34, chroma) * strC;
    const foliageShiftB = -0.08 * foliage * smoothstep(16, 42, b) * strC;

    // Multi-zone WB weights (smooth transitions, zero hard boundaries)
    const neutralSkyW = sky * smoothstep(42, 68, L) * (1 - smoothstep(10, 22, chroma));
    const shadowZoneW = smoothstep(6, 18, L) * (1 - smoothstep(28, 46, L)) * (1 - sky) * (1 - foliage * 0.75) * (1 - skin);
    const utWeight = smoothstep(10, 32, L) * (1 - smoothstep(82, 97, L)) * (0.65 + 0.35 * skin);

    const colorScale = clamp(1 + userColor * 0.24 * (1 - skin * 0.65), 0.52, 1.38);
    let outA =
      (a * (1 + vib) * colorScale) * (1 - skin) +
      (a * 0.99 + skinWarmA + skinCorrA) * skin +
      foliageShiftA +
      shadowCorrA * shadowZoneW +
      utA * utWeight;
    let outB =
      (b * (1 + vib) * colorScale + skyCoolB * skyActive * (1 - skin)) * (1 - skin) +
      (b * 0.99 + skinWarmB) * skin +
      foliageShiftB +
      skyNeutralB * neutralSkyW +
      shadowCorrB * shadowZoneW +
      utB * utWeight;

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

  // Step 6c: Lens-PSF Clamped Richardson-Lucy Deconvolution + shadow-safe optical micro-definition
  // Balanced with Stage 3b linear-light Guided Filter LTM so edges stay crisp without crunching dark foliage.
  const lum = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) lum[i] = lab[i * 3] / 100;

  const psfSigma = detailBoostApplied ? 0.68 : 0.72;
  const styleSharpMult =
    style === "crisp" ? 1.38 : style === "portrait" ? 0.80 : style === "natural" ? 0.82 : style === "vivid" ? 1.12 : 1.0;
  const exifSharpBias = scene?.exif?.sharpenBias || 1.0;
  const sharpScale = clamp(styleSharpMult * exifSharpBias * (1 + userSharp * 0.85), 0.12, 2.1);

  // Fast 2-iteration multiplicative Richardson-Lucy estimate on luminance plane
  const est = new Float32Array(lum);
  const ratioBuf = new Float32Array(pixelCount);
  const rlWeight = clamp((detailBoostApplied ? 0.30 : 0.34 + scene.sharpenNeed * 0.14) * Math.min(1.0, strength) * sharpScale, 0.08, 0.68);
  for (let iter = 0; iter < 2; iter++) {
    const conv = gaussianBlur1D(est, width, height, psfSigma);
    for (let i = 0; i < pixelCount; i++) {
      ratioBuf[i] = clamp((lum[i] + 0.025) / (conv[i] + 0.025), 0.82, 1.24);
    }
    const corr = gaussianBlur1D(ratioBuf, width, height, psfSigma);
    for (let i = 0; i < pixelCount; i++) {
      est[i] = clamp01(est[i] * corr[i]);
    }
  }

  const fineBlur = gaussianBlur1D(lum, width, height, detailBoostApplied ? 0.64 : 0.72);
  const microBlur = gaussianBlur1D(lum, width, height, 2.0);
  const clarityBlur = gaussianBlur1D(lum, width, height, detailBoostApplied ? 5.6 : 4.6);
  const fineGain = (detailBoostApplied ? 0.38 : 0.42 + scene.sharpenNeed * 0.22) * Math.min(1.0, strength) * sharpScale;
  const microGain = (detailBoostApplied ? 0.20 : 0.22) * Math.min(1.0, strength) * sharpScale;
  const clarityGain = (detailBoostApplied ? 0.09 : 0.11) * Math.min(1.0, strength) * Math.min(1.15, sharpScale);
  const posCap = (detailBoostApplied ? 0.044 : 0.048) * Math.min(1.0, strength) * Math.max(1, sharpScale * 0.78);
  const negCap = (detailBoostApplied ? 0.036 : 0.040) * Math.min(1.0, strength) * Math.max(1, sharpScale * 0.78);
  const baseNoiseFloor = detailBoostApplied ? 0.011 : 0.009;
  const noiseFloor = baseNoiseFloor + clamp(scene.noiseLevel * 0.0044, 0, 0.028);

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

      // Gently taper sharpening in deep shadows so dark pine needles & rocks stay airy and detailed, never black-crushed
      const shadowCore = 0.36 + 0.64 * smoothstep(0.06, 0.28, c);
      const darkNegDamp = 0.22 + 0.78 * smoothstep(0.08, 0.30, c);
      const hairAmt = hairMask ? clamp01(hairMask[p]) : 0;
      const eyeAmt = eyeBrowMask ? clamp01(eyeBrowMask[p]) : 0;
      const folAmt = clamp01(foliageMask[p]);
      // Only quiet flat skin patches; keep freckles, pores, eyes, brows, lashes, and hair crisp
      const smoothSkinProtect = clamp01(skinMask[p]) * (1 - smoothstep(0.03, 0.10, grad)) * (1 - eyeAmt * 0.95);
      // Controlled 3-band detail lift: crisp foliage, hair & eyes without harsh black/neon clumping
      const waveletBoost = 1 + folAmt * 0.14 + hairAmt * 0.16 + eyeAmt * 0.20;
      const mask =
        smoothstep(noiseFloor, noiseFloor * 2.0, grad) *
        smoothstep(noiseFloor * 0.28, noiseFloor * 0.95, edgeContrast) *
        shadowCore *
        waveletBoost *
        (1 - smoothstep(0.88, 0.98, c)) *
        (1 - smoothSkinProtect * 0.65) *
        (1 - clamp01(skyMask[p]) * 0.95);

      const psfDelta = clamp(est[p] - c, -negCap, posCap);
      const fine = clamp(c - fineBlur[p], -negCap, posCap);
      const micro = clamp(fineBlur[p] - microBlur[p], -negCap * 0.75, posCap * 0.80);
      const clarity = clamp(microBlur[p] - clarityBlur[p], -negCap * 0.55, posCap * 0.60);
      const clarityMask = shadowCore * (1 - clamp01(skyMask[p]) * 0.92) * (1 - clamp01(skinMask[p]) * 0.72 * (1 - eyeAmt));
      // Subtle catchlight pop on bright specular eye reflections inside eyeBrowMask
      const eyeCatchlight = eyeAmt * smoothstep(0.55, 0.88, c) * 0.022 * Math.min(1, strength);

      let delta = (psfDelta * rlWeight + fine * fineGain + micro * microGain) * mask + clarity * clarityGain * clarityMask;
      // Asymmetric overshoot protection: negative sharpening deltas cannot crush dark tones
      if (delta < 0) delta *= darkNegDamp;
      const negMargin = 0.004 * smoothstep(0.12, 0.36, c);
      const posMargin = 0.010;
      const newL = clamp01(
        clamp(c + delta + eyeCatchlight, Math.max(0, localMin - negMargin), Math.min(1, localMax + posMargin)),
      ) * 100;

      const p3 = p * 3;
      lab[p3] = newL;
      // Gamut-clamp chroma after luminance sharpening so dark greens never clip R/B to 0 (acid-lime halos)
      const sa = lab[p3 + 1];
      const sb = lab[p3 + 2];
      if (!labInSrgbGamut(newL, sa, sb)) {
        let lo = 0;
        let hi = 1;
        for (let step = 0; step < 5; step++) {
          const mid = (lo + hi) * 0.5;
          if (labInSrgbGamut(newL, sa * mid, sb * mid)) lo = mid;
          else hi = mid;
        }
        lab[p3 + 1] = sa * lo;
        lab[p3 + 2] = sb * lo;
      }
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
