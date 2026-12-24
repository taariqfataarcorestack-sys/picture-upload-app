import sharp from "sharp";
import { MAX_IMAGE_PIXELS, UnsupportedImageError, ImageTooLargeError } from "./config.js";
import { clamp, clamp01, smoothstep } from "./color.js";
import { boxBlur1DPass } from "./filters.js";

function computeMedianAndNoise(lum) {
  const hist = new Uint32Array(256);
  const stride = Math.max(1, Math.floor(lum.length / 60_000));
  let total = 0;
  for (let i = 0; i < lum.length; i += stride) {
    hist[clamp(Math.round(lum[i] * 255), 0, 255)]++;
    total++;
  }
  const half = total * 0.5;
  let acc = 0;
  let med = 128;
  for (let b = 0; b < 256; b++) {
    acc += hist[b];
    if (acc >= half) {
      med = b;
      break;
    }
  }
  return med / 255;
}

function downsampleGray2x(src, w, h) {
  const dw = Math.max(1, w >> 1);
  const dh = Math.max(1, h >> 1);
  const dst = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, sy + 1);
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, sx + 1);
      dst[y * dw + x] = (src[sy * w + sx] + src[sy * w + sx1] + src[sy1 * w + sx] + src[sy1 * w + sx1]) * 0.25;
    }
  }
  return { data: dst, w: dw, h: dh };
}

function buildMtb(lum, med, tol = 4 / 255) {
  const n = lum.length;
  const tb = new Uint8Array(n);
  const eb = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const v = lum[i];
    tb[i] = v > med ? 1 : 0;
    eb[i] = Math.abs(v - med) > tol ? 1 : 0;
  }
  return { tb, eb };
}

/**
 * Greg Ward's Median Threshold Bitmap (MTB) multi-scale pyramid translation alignment.
 * Immune to large ±2–4 EV exposure differences between handheld bracketed frames.
 */
function findMtbOffset(refLum, movLum, width, height, maxLevels = 5) {
  const refPyr = [{ data: refLum, w: width, h: height }];
  const movPyr = [{ data: movLum, w: width, h: height }];
  for (let l = 1; l < maxLevels; l++) {
    const prevR = refPyr[l - 1];
    const prevM = movPyr[l - 1];
    if (prevR.w < 32 || prevR.h < 32) break;
    refPyr.push(downsampleGray2x(prevR.data, prevR.w, prevR.h));
    movPyr.push(downsampleGray2x(prevM.data, prevM.w, prevM.h));
  }

  let dx = 0;
  let dy = 0;
  const levels = refPyr.length;
  for (let l = levels - 1; l >= 0; l--) {
    dx *= 2;
    dy *= 2;
    const rL = refPyr[l];
    const mL = movPyr[l];
    const rMed = computeMedianAndNoise(rL.data);
    const mMed = computeMedianAndNoise(mL.data);
    const rMtb = buildMtb(rL.data, rMed);
    const mMtb = buildMtb(mL.data, mMed);

    let bestErr = Infinity;
    let bestDx = dx;
    let bestDy = dy;
    const margin = Math.max(2, Math.round(Math.min(rL.w, rL.h) * 0.04));
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        const cx = dx + ox;
        const cy = dy + oy;
        let err = 0;
        let valid = 0;
        const step = rL.w > 400 ? 2 : 1;
        for (let y = margin; y < rL.h - margin; y += step) {
          const my = y - cy;
          if (my < 0 || my >= rL.h) continue;
          const rRow = y * rL.w;
          const mRow = my * rL.w;
          for (let x = margin; x < rL.w - margin; x += step) {
            const mx = x - cx;
            if (mx < 0 || mx >= rL.w) continue;
            const ri = rRow + x;
            const mi = mRow + mx;
            const mask = rMtb.eb[ri] & mMtb.eb[mi];
            if (!mask) continue;
            err += rMtb.tb[ri] ^ mMtb.tb[mi];
            valid++;
          }
        }
        const normErr = valid > 32 ? err / valid : 1.0;
        if (normErr < bestErr) {
          bestErr = normErr;
          bestDx = cx;
          bestDy = cy;
        }
      }
    }
    dx = bestDx;
    dy = bestDy;
  }

  // Guard against absurd outlier jumps on blank/uniform frames
  const maxShift = Math.max(16, Math.round(Math.min(width, height) * 0.08));
  return {
    dx: clamp(dx, -maxShift, maxShift),
    dy: clamp(dy, -maxShift, maxShift),
  };
}

function shiftFrameRgb(src, width, height, dx, dy) {
  if (dx === 0 && dy === 0) return src;
  const out = Buffer.allocUnsafe(src.length);
  for (let y = 0; y < height; y++) {
    const sy = clamp(y - dy, 0, height - 1);
    const dstRow = y * width;
    const srcRow = sy * width;
    for (let x = 0; x < width; x++) {
      const sx = clamp(x - dx, 0, width - 1);
      const d = (dstRow + x) * 3;
      const s = (srcRow + sx) * 3;
      out[d] = src[s];
      out[d + 1] = src[s + 1];
      out[d + 2] = src[s + 2];
    }
  }
  return out;
}

function computeNormalizedLum(rgb, count) {
  const lum = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const d = i * 3;
    lum[i] = (rgb[d] * 0.2126 + rgb[d + 1] * 0.7152 + rgb[d + 2] * 0.0722) / 255;
  }
  return lum;
}

function computeEdgeMag(lum, width, height) {
  const grad = new Float32Array(width * height);
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const p = row + x;
      const gx = lum[p + 1] - lum[p - 1];
      const gy = lum[p + width] - lum[p - width];
      grad[p] = Math.hypot(gx, gy);
    }
  }
  return grad;
}

/**
 * Multi-frame Mertens Exposure Fusion for 2–5 handheld exposure-bracketed photographs.
 * Includes:
 *   1. Automatic reference-frame selection (median closest to mid-gray 0.5).
 *   2. Multi-scale Median Threshold Bitmap (MTB) alignment (exposure-invariant translation correction).
 *   3. Structure- & exposure-normalized motion deghosting (prevents double-edges on moving leaves/people).
 *
 * Returns a crisp high-bit-depth 16-bit PNG Buffer ready for `enhanceImage()`.
 */
export async function fuseExposureBrackets(buffers) {
  if (!Array.isArray(buffers) || buffers.length < 2) {
    throw new UnsupportedImageError("Upload 2 to 5 exposure-bracketed photos to fuse HDR.");
  }

  const metas = await Promise.all(
    buffers.slice(0, 5).map(async (buf) => {
      try {
        return await sharp(buf, { limitInputPixels: MAX_IMAGE_PIXELS, pages: 1 }).metadata();
      } catch {
        throw new UnsupportedImageError("One of the bracketed files could not be read.");
      }
    }),
  );

  const refMeta = metas[0];
  let targetW = refMeta.width || 0;
  let targetH = refMeta.height || 0;
  if (!targetW || !targetH) {
    throw new UnsupportedImageError("Bracketed image dimensions could not be determined.");
  }
  if (targetW * targetH > MAX_IMAGE_PIXELS) {
    throw new ImageTooLargeError(
      `This image is larger than the service limit of ${MAX_IMAGE_PIXELS.toLocaleString()} pixels.`,
    );
  }
  if (refMeta.orientation && refMeta.orientation >= 5 && refMeta.orientation <= 8) {
    [targetW, targetH] = [targetH, targetW];
  }

  const count = targetW * targetH;
  const rawFrames = [];
  const rawLums = [];
  const medians = [];
  for (let i = 0; i < Math.min(buffers.length, 5); i++) {
    const raw = await sharp(buffers[i], { limitInputPixels: MAX_IMAGE_PIXELS, pages: 1 })
      .rotate()
      .toColorspace("srgb")
      .resize(targetW, targetH, { fit: "fill", kernel: "lanczos3" })
      .removeAlpha()
      .raw()
      .toBuffer();
    const lum = computeNormalizedLum(raw, count);
    rawFrames.push(raw);
    rawLums.push(lum);
    medians.push(computeMedianAndNoise(lum));
  }

  // Pick the best-exposed frame (median closest to 0.48) as geometric & motion reference
  let refIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < medians.length; i++) {
    const dist = Math.abs(medians[i] - 0.48);
    if (dist < bestDist) {
      bestDist = dist;
      refIdx = i;
    }
  }

  const refLum = rawLums[refIdx];
  const refMed = Math.max(0.05, medians[refIdx]);
  const refGrad = computeEdgeMag(refLum, targetW, targetH);

  // Align every other frame to refIdx via multi-scale MTB pyramid
  const alignedFrames = [];
  const alignedLums = [];
  const alignedOffsets = [];
  for (let f = 0; f < rawFrames.length; f++) {
    if (f === refIdx) {
      alignedFrames.push(rawFrames[f]);
      alignedLums.push(refLum);
      alignedOffsets.push({ dx: 0, dy: 0 });
    } else {
      const { dx, dy } = findMtbOffset(refLum, rawLums[f], targetW, targetH);
      const shifted = shiftFrameRgb(rawFrames[f], targetW, targetH, dx, dy);
      const shiftedLum = dx === 0 && dy === 0 ? rawLums[f] : computeNormalizedLum(shifted, count);
      alignedFrames.push(shifted);
      alignedLums.push(shiftedLum);
      alignedOffsets.push({ dx, dy });
    }
  }

  const weightSum = new Float32Array(count);
  const accR = new Float32Array(count);
  const accG = new Float32Array(count);
  const accB = new Float32Array(count);
  const inv2SigSq = 1 / (2 * 0.23 * 0.23);
  const blurRadius = Math.max(4, Math.min(20, Math.round(Math.min(targetW, targetH) / 72)));
  const ghostBlurR = Math.max(2, Math.min(8, Math.round(Math.min(targetW, targetH) / 160)));

  const wRaw = new Float32Array(count);
  const wSmooth = new Float32Array(count);
  const ghostRaw = new Float32Array(count);
  const ghostSmooth = new Float32Array(count);
  let ghostPixelAccum = 0;
  let ghostFrameComparisons = 0;

  for (let f = 0; f < alignedFrames.length; f++) {
    const src = alignedFrames[f];
    const lum = alignedLums[f];
    const fMed = Math.max(0.05, medians[f]);
    const isRef = f === refIdx;

    if (!isRef) {
      // Exposure-normalized luminance + edge-gradient disagreement detects moving objects (ghosts)
      const fGrad = computeEdgeMag(lum, targetW, targetH);
      const evGain = refMed / fMed;
      ghostFrameComparisons++;
      for (let i = 0; i < count; i++) {
        const rL = refLum[i];
        const mL = lum[i];
        // Ignore saturated/crushed pixels where one bracket naturally holds detail the other lost
        const bothReliable = rL > 0.04 && rL < 0.94 && mL > 0.04 && mL < 0.94;
        if (!bothReliable) {
          ghostRaw[i] = 0;
          continue;
        }
        const scaledM = clamp01(Math.pow(mL, 2.2) * Math.pow(evGain, 2.2));
        const linR = Math.pow(rL, 2.2);
        const lDiff = Math.abs(Math.pow(scaledM, 1 / 2.2) - Math.pow(linR, 1 / 2.2));
        const gDiff = Math.abs(fGrad[i] - refGrad[i]);
        const motionScore = clamp01(smoothstep(0.14, 0.34, lDiff) * 0.72 + smoothstep(0.08, 0.24, gDiff) * 0.55);
        ghostRaw[i] = motionScore;
      }
      boxBlur1DPass(ghostRaw, ghostSmooth, targetW, targetH, ghostBlurR);
    }

    for (let y = 0; y < targetH; y++) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y < targetH - 1 ? y + 1 : targetH - 1;
      for (let x = 0; x < targetW; x++) {
        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x < targetW - 1 ? x + 1 : targetW - 1;
        const i = y * targetW + x;
        const d = i * 3;
        const r = src[d] / 255;
        const g = src[d + 1] / 255;
        const b = src[d + 2] / 255;

        const eR = Math.exp(-((r - 0.5) * (r - 0.5)) * inv2SigSq);
        const eG = Math.exp(-((g - 0.5) * (g - 0.5)) * inv2SigSq);
        const eB = Math.exp(-((b - 0.5) * (b - 0.5)) * inv2SigSq);
        const wExp = eR * eG * eB;

        const c = lum[i];
        const lap = Math.abs(4 * c - lum[y0 * targetW + x] - lum[y1 * targetW + x] - lum[y * targetW + x0] - lum[y * targetW + x1]);
        const wCon = 0.25 + Math.min(1.0, lap * 4.0);

        const mean = (r + g + b) / 3;
        const sat = Math.sqrt(((r - mean) ** 2 + (g - mean) ** 2 + (b - mean) ** 2) / 3);
        const wSat = 0.20 + Math.min(1.0, sat * 2.4);

        let deghost = 1.0;
        if (!isRef) {
          const gVal = ghostSmooth[i];
          if (gVal > 0.35) ghostPixelAccum++;
          deghost = 1 - gVal * 0.96;
        }
        wRaw[i] = Math.max(1e-5, wExp * wCon * wSat * deghost);
      }
    }

    boxBlur1DPass(wRaw, wSmooth, targetW, targetH, blurRadius);

    for (let i = 0; i < count; i++) {
      const w = Math.max(1e-5, wSmooth[i]);
      const d = i * 3;
      accR[i] += (src[d] / 255) * w;
      accG[i] += (src[d + 1] / 255) * w;
      accB[i] += (src[d + 2] / 255) * w;
      weightSum[i] += w;
    }
  }

  const fused16 = new Uint16Array(count * 3);
  for (let i = 0; i < count; i++) {
    const inv = weightSum[i] > 0 ? 1 / weightSum[i] : 1;
    const d = i * 3;
    fused16[d] = Math.round(clamp01(accR[i] * inv) * 65535);
    fused16[d + 1] = Math.round(clamp01(accG[i] * inv) * 65535);
    fused16[d + 2] = Math.round(clamp01(accB[i] * inv) * 65535);
  }

  const png16 = await sharp(Buffer.from(fused16.buffer), {
    raw: { width: targetW, height: targetH, channels: 3, depth: "ushort" },
  })
    .png({ compressionLevel: 2 })
    .toBuffer();

  const deghostPct = ghostFrameComparisons > 0
    ? Number(((ghostPixelAccum / (count * ghostFrameComparisons)) * 100).toFixed(1))
    : 0;

  return {
    buffer: png16,
    frameCount: alignedFrames.length,
    refFrameIndex: refIdx,
    alignedOffsets,
    deghostPct,
    width: targetW,
    height: targetH,
  };
}
