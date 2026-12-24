import fs from "node:fs";
import sharp from "sharp";
import * as ort from "onnxruntime-node";
import {
  MAX_IMAGE_PIXELS,
  MAX_4K_SIDE,
  ESR_TILE_SIZE,
  ESR_TILE_OVERLAP,
  ESR_MAX_WORKING_SIDE,
  DETAIL_MODEL_PATH,
} from "./config.js";
import { clamp, clamp01, rgbFloatToBytes, yieldEventLoop } from "./color.js";
import { tileStarts, buildTileWeights, boxBlur1DPass } from "./filters.js";
import { loadSession } from "./models.js";

/** Computes target output dimensions for `1x` or `2x` (max 3840px long side, <= 24 MP). */
export function computeTargetDimensions(width, height, outputScale) {
  const longSide = Math.max(width, height);
  let targetW = width;
  let targetH = height;

  if (outputScale === "2x") {
    const scale = Math.min(2, MAX_4K_SIDE / longSide);
    targetW = Math.round(width * scale);
    targetH = Math.round(height * scale);
  }

  // Always enforce the 24 MP memory safety ceiling
  if (targetW * targetH > MAX_IMAGE_PIXELS) {
    const capScale = Math.sqrt(MAX_IMAGE_PIXELS / (targetW * targetH));
    targetW = Math.max(1, Math.floor(targetW * capScale));
    targetH = Math.max(1, Math.floor(targetH * capScale));
  }
  return { targetW, targetH };
}

/**
 * Stage 5: Compact Real-ESRGAN General v3 tiled neural detail restoration & upscaling.
 * Runs 4x super-resolution on overlapping tiles (capped working resolution for CPU speed),
 * then transfers ONLY its neural detail (tone-locked via frequency separation) onto the
 * calibrated Lanczos base so shadows, dark foliage, and colors are NEVER crushed darker.
 */
export async function runDetailRestoreStage(
  workingFloat,
  skinMask,
  width,
  height,
  targetW,
  targetH,
  strength,
  notify,
  requestId,
) {
  if (!fs.existsSync(DETAIL_MODEL_PATH)) {
    return null;
  }
  try {
    const session = await loadSession(DETAIL_MODEL_PATH);
    const inBytes = rgbFloatToBytes(workingFloat, width * height);

    const scale = Math.min(1, ESR_MAX_WORKING_SIDE / Math.max(width, height));
    const rw = Math.max(32, Math.round(width * scale));
    const rh = Math.max(32, Math.round(height * scale));
    const { data: src } = await sharp(inBytes, { raw: { width, height, channels: 3 } })
      .resize(rw, rh, { fit: "fill", kernel: "lanczos3" })
      .raw()
      .toBuffer({ resolveWithObject: true });

    const outW = rw * 4;
    const outH = rh * 4;
    const accR = new Float32Array(outW * outH);
    const accG = new Float32Array(outW * outH);
    const accB = new Float32Array(outW * outH);
    const wSum = new Float32Array(outW * outH);

    const startsY = tileStarts(rh, ESR_TILE_SIZE, ESR_TILE_OVERLAP);
    const startsX = tileStarts(rw, ESR_TILE_SIZE, ESR_TILE_OVERLAP);
    const totalTiles = startsY.length * startsX.length;
    let tileNumber = 0;

    for (const sy of startsY) {
      const tileH = Math.min(ESR_TILE_SIZE, rh - sy);
      for (const sx of startsX) {
        const tileW = Math.min(ESR_TILE_SIZE, rw - sx);
        tileNumber++;

        const plane = tileW * tileH;
        const tileInp = new Float32Array(3 * plane);
        for (let ty = 0; ty < tileH; ty++) {
          const srcRow = ((sy + ty) * rw + sx) * 3;
          const dstRow = ty * tileW;
          for (let tx = 0; tx < tileW; tx++) {
            const s = srcRow + tx * 3;
            const d = dstRow + tx;
            tileInp[d] = src[s] / 255;
            tileInp[plane + d] = src[s + 1] / 255;
            tileInp[plane * 2 + d] = src[s + 2] / 255;
          }
        }

        const outputs = await session.run({
          [session.inputNames[0]]: new ort.Tensor("float32", tileInp, [1, 3, tileH, tileW]),
        });
        const outData = outputs[session.outputNames[0]].data;

        const oTileW = tileW * 4;
        const oTileH = tileH * 4;
        const oPlane = oTileW * oTileH;
        const oSy = sy * 4;
        const oSx = sx * 4;
        const tileWeights = buildTileWeights(oTileH, oTileW, oSy, oSx, outH, outW, ESR_TILE_OVERLAP * 4);

        for (let ty = 0; ty < oTileH; ty++) {
          const gy = oSy + ty;
          const gRow = gy * outW + oSx;
          const tRow = ty * oTileW;
          for (let tx = 0; tx < oTileW; tx++) {
            const p = gRow + tx;
            const tp = tRow + tx;
            const tw = tileWeights[tp];
            accR[p] += clamp01(outData[tp]) * tw;
            accG[p] += clamp01(outData[oPlane + tp]) * tw;
            accB[p] += clamp01(outData[oPlane * 2 + tp]) * tw;
            wSum[p] += tw;
          }
        }

        notify("detail", "running", (tileNumber / totalTiles) * 100);
        await yieldEventLoop();
      }
    }

    const upRgb = Buffer.allocUnsafe(outW * outH * 3);
    for (let i = 0; i < outW * outH; i++) {
      const w = wSum[i] > 0 ? wSum[i] : 1;
      const d = i * 3;
      upRgb[d] = Math.round(clamp01(accR[i] / w) * 255);
      upRgb[d + 1] = Math.round(clamp01(accG[i] / w) * 255);
      upRgb[d + 2] = Math.round(clamp01(accB[i] / w) * 255);
    }

    const isUpscale = targetW !== width || targetH !== height;
    const [restored, lanczosBase] = await Promise.all([
      sharp(upRgb, { raw: { width: outW, height: outH, channels: 3 } })
        .resize(targetW, targetH, { fit: "fill", kernel: "lanczos3" })
        .raw()
        .toBuffer(),
      isUpscale
        ? sharp(inBytes, { raw: { width, height, channels: 3 } })
            .resize(targetW, targetH, { fit: "fill", kernel: "lanczos3" })
            .raw()
            .toBuffer()
        : Promise.resolve(inBytes),
    ]);

    // Frequency-separated tone lock: removes Real-ESRGAN's shadow/foliage-crushing bias
    // while keeping 100% of its neural edge crispness on hair, leaves, faces, and textures.
    const outN = targetW * targetH;
    const baseL = new Float32Array(outN);
    const restL = new Float32Array(outN);
    for (let i = 0; i < outN; i++) {
      const d = i * 3;
      baseL[i] = (lanczosBase[d] * 0.2126 + lanczosBase[d + 1] * 0.7152 + lanczosBase[d + 2] * 0.0722) / 255;
      restL[i] = (restored[d] * 0.2126 + restored[d + 1] * 0.7152 + restored[d + 2] * 0.0722) / 255;
    }
    const baseLow = new Float32Array(outN);
    const restLow = new Float32Array(outN);
    const lockRadius = clamp(Math.round(Math.min(targetW, targetH) / 140), 4, 10);
    boxBlur1DPass(baseL, baseLow, targetW, targetH, lockRadius);
    boxBlur1DPass(restL, restLow, targetW, targetH, lockRadius);

    // Skin-safe, edge-directed, tone-locked blend:
    // Keeps natural freckles, skin pores, hair flyaways, linen weave, and wing scales from Lanczos3
    // while transferring Real-ESRGAN's anti-aliased edge clarity only where structural edges benefit.
    const baseFlatBlend = isUpscale
      ? clamp(0.16 + strength * 0.08, 0.16, 0.28)
      : clamp(0.12 + strength * 0.08, 0.12, 0.24);
    const edgeExtraBlend = isUpscale ? 0.30 : 0.24;
    const outFloat = new Float32Array(outN * 3);
    for (let y = 0; y < targetH; y++) {
      const sy = Math.min(height - 1, Math.floor((y * height) / targetH));
      const yPrev = y > 0 ? y - 1 : 0;
      const yNext = y < targetH - 1 ? y + 1 : targetH - 1;
      for (let x = 0; x < targetW; x++) {
        const sx = Math.min(width - 1, Math.floor((x * width) / targetW));
        const xPrev = x > 0 ? x - 1 : 0;
        const xNext = x < targetW - 1 ? x + 1 : targetW - 1;
        const p = y * targetW + x;
        const d = p * 3;
        const skinAmt = clamp01(skinMask[sy * width + sx]);

        const gx = baseL[y * targetW + xNext] - baseL[y * targetW + xPrev];
        const gy = baseL[yNext * targetW + x] - baseL[yPrev * targetW + x];
        const grad = Math.hypot(gx, gy);
        const edgeT = clamp01((grad - 0.04) / 0.14);

        const b = (baseFlatBlend + edgeExtraBlend * edgeT) * (1 - skinAmt * 0.92);

        const r0 = lanczosBase[d] / 255;
        const g0 = lanczosBase[d + 1] / 255;
        const b0 = lanczosBase[d + 2] / 255;

        // Add back the exact local macro luminance offset so dark trees & shadows NEVER crush
        const toneRestore = baseLow[p] - restLow[p];
        const rr = clamp01(restored[d] / 255 + toneRestore);
        const rg = clamp01(restored[d + 1] / 255 + toneRestore);
        const rb = clamp01(restored[d + 2] / 255 + toneRestore);

        outFloat[d] = clamp01(r0 * (1 - b) + rr * b);
        outFloat[d + 1] = clamp01(g0 * (1 - b) + rg * b);
        outFloat[d + 2] = clamp01(b0 * (1 - b) + rb * b);
      }
    }
    return outFloat;
  } catch (error) {
    console.warn(`[${requestId}] Real-ESRGAN fallback:`, error?.message || error);
    return null;
  }
}

/**
 * Clean 2x optical super-resolution fallback (Lanczos3 + edge-directed anti-ringing sharpening)
 * for low-res photos when Real-ESRGAN ONNX cannot load.
 */
export async function runOpticalSuperRes(workingFloat, width, height, targetW, targetH, notify) {
  const inBytes = rgbFloatToBytes(workingFloat, width * height);
  notify("detail", "running", 40);
  await yieldEventLoop();
  const upBuf = await sharp(inBytes, { raw: { width, height, channels: 3 } })
    .resize(targetW, targetH, { fit: "fill", kernel: "lanczos3" })
    .raw()
    .toBuffer();

  const outFloat = new Float32Array(targetW * targetH * 3);
  for (let i = 0; i < outFloat.length; i++) outFloat[i] = upBuf[i] / 255;

  // Mild 3x3 luminance edge-tightening clamped strictly to local bounds (zero halo ringing)
  const n = targetW * targetH;
  const lum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = i * 3;
    lum[i] = outFloat[d] * 0.2126 + outFloat[d + 1] * 0.7152 + outFloat[d + 2] * 0.0722;
  }
  for (let y = 1; y < targetH - 1; y++) {
    for (let x = 1; x < targetW - 1; x++) {
      const p = y * targetW + x;
      const c = lum[p];
      const avg =
        (lum[p - 1] + lum[p + 1] + lum[p - targetW] + lum[p + targetW]) * 0.25;
      const diff = c - avg;
      if (Math.abs(diff) < 0.008) continue;
      const localMin = Math.min(c, lum[p - 1], lum[p + 1], lum[p - targetW], lum[p + targetW]);
      const localMax = Math.max(c, lum[p - 1], lum[p + 1], lum[p - targetW], lum[p + targetW]);
      const targetL = clamp(c + diff * 0.42, localMin, localMax);
      const shift = targetL - c;
      const d = p * 3;
      outFloat[d] = clamp01(outFloat[d] + shift);
      outFloat[d + 1] = clamp01(outFloat[d + 1] + shift);
      outFloat[d + 2] = clamp01(outFloat[d + 2] + shift);
    }
  }
  notify("detail", "running", 100);
  return outFloat;
}
