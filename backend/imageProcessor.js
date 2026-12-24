import sharp from "sharp";
import {
  MAX_IMAGE_PIXELS,
  SUPPORTED_FORMATS,
  DETAIL_MODEL_PATH,
  ImageProcessingError,
  UnsupportedImageError,
  ImageTooLargeError,
} from "./pipeline/config.js";
import { rgbFloatToBytes, yieldEventLoop } from "./pipeline/color.js";
import { getModelAvailability, hasSceneModel, markModelUnavailable, warmupModels } from "./pipeline/models.js";
import { analyzeScene } from "./pipeline/analyze.js";
import { runLowLightStage, denoiseChromaFirst, runRetinexformerStage } from "./pipeline/exposure.js";
import { applyLocalLaplacianToneMap } from "./pipeline/toneMap.js";
import { buildSceneAndSkinMasks } from "./pipeline/masks.js";
import { computeTargetDimensions, runDetailRestoreStage, runOpticalSuperRes } from "./pipeline/detail.js";
import { finishLabAndDither } from "./pipeline/finish.js";
import { normalizeEnhanceOptions, applyDehazeAndDefringe, computeImageMetrics } from "./pipeline/dehaze.js";
import { parseExifProfile } from "./pipeline/exif.js";
import { encodeUltraHdrJpeg } from "./pipeline/gainMap.js";

export {
  MAX_IMAGE_PIXELS,
  ImageProcessingError,
  UnsupportedImageError,
  ImageTooLargeError,
  getModelAvailability,
  hasSceneModel,
  warmupModels,
};

function upscaleMaskNearest(mask, width, height, outWidth, outHeight) {
  const dst = new Float32Array(outWidth * outHeight);
  for (let y = 0; y < outHeight; y++) {
    const sy = Math.min(height - 1, Math.floor((y * height) / outHeight));
    const sRow = sy * width;
    const dRow = y * outWidth;
    for (let x = 0; x < outWidth; x++) {
      dst[dRow + x] = mask[sRow + Math.min(width - 1, Math.floor((x * width) / outWidth))];
    }
  }
  return dst;
}

function upscaleAlphaNearest(alpha, width, height, outWidth, outHeight) {
  const dst = new Uint8Array(outWidth * outHeight);
  for (let y = 0; y < outHeight; y++) {
    const sy = Math.min(height - 1, Math.floor((y * height) / outHeight));
    const sRow = sy * width;
    const dRow = y * outWidth;
    for (let x = 0; x < outWidth; x++) {
      dst[dRow + x] = alpha[sRow + Math.min(width - 1, Math.floor((x * width) / outWidth))];
    }
  }
  return dst;
}

async function decodeUploadedImage(imageBytes) {
  let metadata;
  try {
    metadata = await sharp(imageBytes, { limitInputPixels: MAX_IMAGE_PIXELS, pages: 1 }).metadata();
  } catch (error) {
    if (String(error?.message || "").toLowerCase().includes("pixel limit")) {
      throw new ImageTooLargeError(
        `This image is larger than the service limit of ${MAX_IMAGE_PIXELS.toLocaleString()} pixels.`,
      );
    }
    throw new UnsupportedImageError("The file is not a readable supported image.");
  }

  if (!metadata.format || !SUPPORTED_FORMATS.has(metadata.format.toLowerCase())) {
    throw new UnsupportedImageError("Choose a JPG, PNG, GIF, or WebP image.");
  }
  if (metadata.width && metadata.height && metadata.width * metadata.height > MAX_IMAGE_PIXELS) {
    throw new ImageTooLargeError(
      `This image is larger than the service limit of ${MAX_IMAGE_PIXELS.toLocaleString()} pixels.`,
    );
  }

  let decoded;
  try {
    decoded = await sharp(imageBytes, { limitInputPixels: MAX_IMAGE_PIXELS, pages: 1 })
      .rotate()
      .toColorspace("srgb")
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });
  } catch {
    throw new UnsupportedImageError("The file is not a readable supported image.");
  }

  const { width, height, channels } = decoded.info;
  if (channels !== 4 || !width || !height) {
    throw new ImageProcessingError("The image decoder returned an unsupported pixel layout.");
  }

  const pixelCount = width * height;
  const origRgb = new Uint8Array(pixelCount * 3);
  const alpha = new Uint8Array(pixelCount);
  const rawData = decoded.data;
  for (let i = 0; i < pixelCount; i++) {
    const s = i * 4;
    const d = i * 3;
    origRgb[d] = rawData[s];
    origRgb[d + 1] = rawData[s + 1];
    origRgb[d + 2] = rawData[s + 2];
    alpha[i] = rawData[s + 3];
  }
  const exif = parseExifProfile(metadata.exif);
  return { origRgb, alpha, width, height, pixelCount, exif };
}

/**
 * Runs the autonomous six-stage local neural photo enhancement pipeline in memory.
 */
export async function enhanceImage(imageBytes, requestId = "unknown", progressCallback = null, rawOptions = null) {
  const notify = (stage, status, percent = null) => {
    if (progressCallback) progressCallback(stage, status, percent);
  };
  const options = normalizeEnhanceOptions(rawOptions || {});
  const wantUltraHdr = Boolean(rawOptions?.ultraHdr);

  const { origRgb, alpha, width, height, pixelCount, exif } = await decodeUploadedImage(imageBytes);
  const scene = analyzeScene(origRgb, width, height);
  scene.exif = exif;
  const strength = scene.autoStrength;
  const { targetW, targetH } = computeTargetDimensions(width, height, scene.autoOutputScale);
  const workingFloat = new Float32Array(pixelCount * 3);

  notify("exposure", "running", 0);
  await yieldEventLoop();
  await runLowLightStage(origRgb, workingFloat, width, height, scene, strength, requestId);
  const dehazeInfo = applyDehazeAndDefringe(workingFloat, width, height, scene, options);
  notify("exposure", "done", 100);
  await yieldEventLoop();

  const cleanFloat = await denoiseChromaFirst(workingFloat, width, height, scene, notify, options);

  notify("retinex", "running", 0);
  await yieldEventLoop();
  await runRetinexformerStage(cleanFloat, width, height, scene, strength, requestId);

  notify("masks", "running", 0);
  await yieldEventLoop();
  let { skyMask, personMask, skinMask, hairMask, eyeBrowMask, foliageMask, skinColorMask, sceneStats } =
    await buildSceneAndSkinMasks(cleanFloat, width, height, requestId);
  if (sceneStats.isBacklitPortrait) {
    scene.sceneProfile = "backlit_portrait";
    scene.profileLabel = "Backlit Portrait";
  } else if (sceneStats.foliageCoverage > 0.2 && sceneStats.skyCoverage > 0.1) {
    scene.sceneProfile = "architecture_foliage";
    scene.profileLabel = "Landscape & Foliage";
  }
  notify("masks", "done", 100);
  await yieldEventLoop();

  applyLocalLaplacianToneMap(cleanFloat, width, height, scene, strength, {
    skyMask,
    personMask,
    sceneStats,
    options,
  });
  notify("retinex", "done", 100);
  await yieldEventLoop();

  // Stage 5: Automatic Real-ESRGAN detail restoration / smart 2x scaling (only when needed)
  notify("detail", "running", 0);
  await yieldEventLoop();
  let detailBoostApplied = false;
  let finalFloat = cleanFloat;
  let outWidth = width;
  let outHeight = height;
  let outAlpha = alpha;

  if (scene.autoDetailBoost) {
    const canTryEsrgan = getModelAvailability().realEsrgan;
    const restored = canTryEsrgan
      ? await runDetailRestoreStage(
          cleanFloat, skinMask, width, height, targetW, targetH, strength, notify, requestId,
        )
      : null;
    if (restored) {
      detailBoostApplied = true;
      finalFloat = restored;
      outWidth = targetW;
      outHeight = targetH;
    } else if (scene.autoOutputScale === "2x") {
      if (canTryEsrgan) markModelUnavailable(DETAIL_MODEL_PATH);
      finalFloat = await runOpticalSuperRes(cleanFloat, width, height, targetW, targetH, notify);
      detailBoostApplied = true;
      outWidth = targetW;
      outHeight = targetH;
      scene.upscaleDecision = "Auto 2x Optical Super-Res (low-res input)";
    } else {
      markModelUnavailable(DETAIL_MODEL_PATH);
      scene.autoOutputScale = "1x";
      scene.autoDetailBoost = false;
      scene.upscaleDecision = "Native optical resolution preserved (ESRGAN unavailable)";
    }
  }

  const effectiveTargetW = detailBoostApplied ? targetW : width;
  const effectiveTargetH = detailBoostApplied ? targetH : height;
  if (outWidth !== effectiveTargetW || outHeight !== effectiveTargetH) {
    const resized = await sharp(rgbFloatToBytes(finalFloat, pixelCount), {
      raw: { width, height, channels: 3 },
    })
      .resize(effectiveTargetW, effectiveTargetH, { fit: "fill", kernel: "lanczos3" })
      .raw()
      .toBuffer();
    finalFloat = new Float32Array(effectiveTargetW * effectiveTargetH * 3);
    for (let i = 0; i < finalFloat.length; i++) finalFloat[i] = resized[i] / 255;
    outWidth = effectiveTargetW;
    outHeight = effectiveTargetH;
  }

  if (outWidth !== width || outHeight !== height) {
    skyMask = upscaleMaskNearest(skyMask, width, height, outWidth, outHeight);
    personMask = upscaleMaskNearest(personMask, width, height, outWidth, outHeight);
    skinMask = upscaleMaskNearest(skinMask, width, height, outWidth, outHeight);
    hairMask = upscaleMaskNearest(hairMask, width, height, outWidth, outHeight);
    eyeBrowMask = upscaleMaskNearest(eyeBrowMask, width, height, outWidth, outHeight);
    foliageMask = upscaleMaskNearest(foliageMask, width, height, outWidth, outHeight);
    skinColorMask = upscaleMaskNearest(skinColorMask, width, height, outWidth, outHeight);
    outAlpha = upscaleAlphaNearest(alpha, width, height, outWidth, outHeight);
  }
  notify("detail", "done", 100);
  await yieldEventLoop();

  // Stage 6: OkLab/AgX roll-off, cinema color science, dual-freq wavelet sharpening & 4:4:4 JPEG
  notify("finish", "running", 0);
  await yieldEventLoop();
  const enhancedRgba = finishLabAndDither(
    finalFloat, outAlpha, skyMask, personMask, skinMask, foliageMask, skinColorMask,
    outWidth, outHeight, scene, strength, detailBoostApplied, options,
    { hairMask, eyeBrowMask },
  );
  notify("finish", "done", 100);

  const outPixelCount = outWidth * outHeight;
  const whiteCompositedRgb = Buffer.allocUnsafe(outPixelCount * 3);
  for (let i = 0; i < outPixelCount; i++) {
    const s = i * 4;
    const d = i * 3;
    const a = enhancedRgba[s + 3] / 255;
    const invA = 1 - a;
    whiteCompositedRgb[d] = Math.round(enhancedRgba[s] * a + 255 * invA);
    whiteCompositedRgb[d + 1] = Math.round(enhancedRgba[s + 1] * a + 255 * invA);
    whiteCompositedRgb[d + 2] = Math.round(enhancedRgba[s + 2] * a + 255 * invA);
  }

  const compareRgba =
    outWidth !== width || outHeight !== height
      ? await sharp(whiteCompositedRgb, { raw: { width: outWidth, height: outHeight, channels: 3 } })
          .resize(width, height, { fit: "fill", kernel: "lanczos3" })
          .ensureAlpha()
          .raw()
          .toBuffer()
      : enhancedRgba;

  const compareRgb = new Uint8Array(pixelCount * 3);
  let diffSum = 0;
  let changedPixels = 0;
  for (let i = 0; i < pixelCount; i++) {
    const r = compareRgba[i * 4];
    const g = compareRgba[i * 4 + 1];
    const b = compareRgba[i * 4 + 2];
    compareRgb[i * 3] = r;
    compareRgb[i * 3 + 1] = g;
    compareRgb[i * 3 + 2] = b;
    const d0 = Math.abs(r - origRgb[i * 3]);
    const d1 = Math.abs(g - origRgb[i * 3 + 1]);
    const d2 = Math.abs(b - origRgb[i * 3 + 2]);
    diffSum += d0 + d1 + d2;
    if (d0 > 2 || d1 > 2 || d2 > 2) changedPixels++;
  }

  const metrics = computeImageMetrics(origRgb, compareRgb, width, height);

  const baseJpegBuffer = await sharp(whiteCompositedRgb, {
    raw: { width: outWidth, height: outHeight, channels: 3 },
  })
    .jpeg({ quality: 96, chromaSubsampling: "4:4:4", optimizeCoding: true })
    .toBuffer();

  let jpegBuffer = baseJpegBuffer;
  let ultraHdrInfo = { isUltraHdr: false, gainMapMaxLog2: 0 };
  if (wantUltraHdr) {
    try {
      const uhdr = await encodeUltraHdrJpeg(baseJpegBuffer, whiteCompositedRgb, outWidth, outHeight, scene);
      jpegBuffer = uhdr.buffer;
      ultraHdrInfo = { isUltraHdr: uhdr.isUltraHdr, gainMapMaxLog2: uhdr.gainMapMaxLog2 };
    } catch (err) {
      console.warn(`[${requestId}] Ultra HDR gain map fallback:`, err?.message || err);
    }
  }

  const summaryParts = [
    scene.profileLabel,
    options.style !== "auto" ? options.styleLabel : scene.ambientWarmthPreserved ? "Ambient WB kept" : "Multi-zone WB",
    dehazeInfo.dehazeApplied ? "Dehaze + Laplacian LTM + PSF" : "Laplacian LTM + PSF + AgX",
    scene.autoOutputScale !== "1x" && detailBoostApplied
      ? "Auto 2x restored"
      : detailBoostApplied
        ? "Detail restored"
        : "Native optical",
  ];
  if (ultraHdrInfo.isUltraHdr) summaryParts.push("Ultra HDR");

  return {
    data: jpegBuffer,
    width: outWidth,
    height: outHeight,
    origWidth: width,
    origHeight: height,
    outputScale: scene.autoOutputScale,
    meanAbsChange: diffSum / (pixelCount * 3),
    changedPixelsPercent: (changedPixels / pixelCount) * 100,
    strength,
    detailBoostApplied,
    sceneProfile: scene.sceneProfile,
    profileLabel: scene.profileLabel,
    style: options.style,
    styleLabel: options.styleLabel,
    dehazeApplied: dehazeInfo.dehazeApplied,
    defringedPixels: dehazeInfo.defringedPixels,
    upscaleDecision: scene.upscaleDecision,
    autoSummary: summaryParts.join(" | "),
    exif,
    ultraHdr: ultraHdrInfo,
    metrics,
  };
}
