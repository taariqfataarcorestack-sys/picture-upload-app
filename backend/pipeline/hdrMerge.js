import sharp from "sharp";
import { MAX_IMAGE_PIXELS, UnsupportedImageError, ImageTooLargeError } from "./config.js";
import { clamp01 } from "./color.js";
import { boxBlur1DPass } from "./filters.js";

/**
 * Multi-frame Mertens Exposure Fusion for 2–5 exposure-bracketed photographs.
 * Uses local Laplacian contrast, saturation, and Gaussian well-exposedness weights
 * smoothed spatially to eliminate fusion seams and halos.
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

  // Use the middle-resolution frame dimensions capped safely at MAX_IMAGE_PIXELS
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
  // Respect EXIF orientation 5-8 swaps
  if (refMeta.orientation && refMeta.orientation >= 5 && refMeta.orientation <= 8) {
    [targetW, targetH] = [targetH, targetW];
  }

  const count = targetW * targetH;
  const frames = [];
  for (let i = 0; i < Math.min(buffers.length, 5); i++) {
    const raw = await sharp(buffers[i], { limitInputPixels: MAX_IMAGE_PIXELS, pages: 1 })
      .rotate()
      .toColorspace("srgb")
      .resize(targetW, targetH, { fit: "fill", kernel: "lanczos3" })
      .removeAlpha()
      .raw()
      .toBuffer();
    frames.push(raw);
  }

  const weightSum = new Float32Array(count);
  const accR = new Float32Array(count);
  const accG = new Float32Array(count);
  const accB = new Float32Array(count);
  const inv2SigSq = 1 / (2 * 0.22 * 0.22);
  const blurRadius = Math.max(4, Math.min(20, Math.round(Math.min(targetW, targetH) / 72)));

  const lum = new Float32Array(count);
  const wRaw = new Float32Array(count);
  const wSmooth = new Float32Array(count);

  for (let f = 0; f < frames.length; f++) {
    const src = frames[f];
    for (let i = 0; i < count; i++) {
      const d = i * 3;
      lum[i] = (src[d] * 0.2126 + src[d + 1] * 0.7152 + src[d + 2] * 0.0722) / 255;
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

        // Well-exposedness around 0.5 mid-gray (favors clean unclipped pixels per channel)
        const eR = Math.exp(-((r - 0.5) * (r - 0.5)) * inv2SigSq);
        const eG = Math.exp(-((g - 0.5) * (g - 0.5)) * inv2SigSq);
        const eB = Math.exp(-((b - 0.5) * (b - 0.5)) * inv2SigSq);
        const wExp = eR * eG * eB;

        // Local Laplacian edge contrast
        const c = lum[i];
        const lap = Math.abs(4 * c - lum[y0 * targetW + x] - lum[y1 * targetW + x] - lum[y * targetW + x0] - lum[y * targetW + x1]);
        const wCon = 0.25 + Math.min(1.0, lap * 4.0);

        // Local saturation weight
        const mean = (r + g + b) / 3;
        const sat = Math.sqrt(((r - mean) ** 2 + (g - mean) ** 2 + (b - mean) ** 2) / 3);
        const wSat = 0.20 + Math.min(1.0, sat * 2.4);

        wRaw[i] = Math.max(1e-4, wExp * wCon * wSat);
      }
    }

    // Smooth per-frame weights to avoid halo seams along sky/shadow transitions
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

  // Output 16-bit PNG so the downstream pipeline retains smooth HDR tonal precision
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

  return {
    buffer: png16,
    frameCount: frames.length,
    width: targetW,
    height: targetH,
  };
}
