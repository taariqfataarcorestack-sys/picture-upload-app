import sharp from "sharp";
import * as ort from "onnxruntime-node";
import { SCENE_MODEL_PATH } from "./config.js";
import { clamp, clamp01, smoothstep, rgbFloatToBytes } from "./color.js";
import { gaussianBlur1D, edgeGuidedMaskSmooth } from "./filters.js";
import { loadSession } from "./models.js";

export function computeSkinColorMask(rgbFloat, width, height) {
  const pixelCount = width * height;
  const skin = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const r = rgbFloat[idx] * 255;
    const g = rgbFloat[idx + 1] * 255;
    const b = rgbFloat[idx + 2] * 255;
    const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    const lum = rgbFloat[idx] * 0.2126 + rgbFloat[idx + 1] * 0.7152 + rgbFloat[idx + 2] * 0.0722;
    skin[i] =
      smoothstep(78, 95, cb) *
      (1 - smoothstep(128, 143, cb)) *
      smoothstep(130, 142, cr) *
      (1 - smoothstep(172, 186, cr)) *
      smoothstep(0.025, 0.11, lum);
  }
  return skin;
}

/**
 * Joint-edge guided mask softener: smooths mask edges while respecting native luminance
 * boundaries so backlit hair strands and architectural rooflines never produce glow halos.

 */
export async function buildSceneAndSkinMasks(rgbFloat, width, height, requestId) {
  const pixelCount = width * height;
  let skyMask = new Float32Array(pixelCount);
  let personMask = new Float32Array(pixelCount);
  let foliageMask = new Float32Array(pixelCount);
  const skinColorMask = computeSkinColorMask(rgbFloat, width, height);

  const lumGuide = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    lumGuide[i] = rgbFloat[idx] * 0.2126 + rgbFloat[idx + 1] * 0.7152 + rgbFloat[idx + 2] * 0.0722;
  }

  try {
    const session = await loadSession(SCENE_MODEL_PATH);
    const maskRgb = rgbFloatToBytes(rgbFloat, pixelCount);

    const size = 512;
    const { data: resized } = await sharp(maskRgb, {
      raw: { width, height, channels: 3 },
    })
      .resize(size, size, { fit: "fill", kernel: "cubic" })
      .raw()
      .toBuffer({ resolveWithObject: true });

    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    const inputData = new Float32Array(1 * 3 * size * size);
    const planeSize = size * size;

    for (let i = 0; i < planeSize; i++) {
      const srcIdx = i * 3;
      inputData[i] = (resized[srcIdx] / 255 - mean[0]) / std[0];
      inputData[planeSize + i] = (resized[srcIdx + 1] / 255 - mean[1]) / std[1];
      inputData[planeSize * 2 + i] = (resized[srcIdx + 2] / 255 - mean[2]) / std[2];
    }

    const outputs = await session.run({
      [session.inputNames[0]]: new ort.Tensor("float32", inputData, [1, 3, size, size]),
    });
    const logits = outputs[session.outputNames[0]];

    if (logits?.dims?.length === 4) {
      const [, d1, d2, d3] = logits.dims;
      const isNCHW = d1 === 150;
      const numClasses = isNCHW ? d1 : d3;
      const outH = isNCHW ? d2 : d1;
      const outW = isNCHW ? d3 : d2;
      const outPlane = outH * outW;
      const data = logits.data;

      const classMap = new Uint8Array(outPlane);
      for (let i = 0; i < outPlane; i++) {
        let bestClass = 0;
        let bestVal = -Infinity;
        if (isNCHW) {
          for (let c = 0; c < numClasses; c++) {
            const v = data[c * outPlane + i];
            if (v > bestVal) {
              bestVal = v;
              bestClass = c;
            }
          }
        } else {
          const base = i * numClasses;
          for (let c = 0; c < numClasses; c++) {
            const v = data[base + c];
            if (v > bestVal) {
              bestVal = v;
              bestClass = c;
            }
          }
        }
        classMap[i] = bestClass;
      }

      for (let y = 0; y < height; y++) {
        const sy = Math.min(outH - 1, Math.floor((y * outH) / height));
        const srcRow = sy * outW;
        const dstRow = y * width;
        for (let x = 0; x < width; x++) {
          const sx = Math.min(outW - 1, Math.floor((x * outW) / width));
          const cls = classMap[srcRow + sx];
          if (cls === 2) skyMask[dstRow + x] = 1;
          else if (cls === 12) personMask[dstRow + x] = 1;
          else if (cls === 4 || cls === 9 || cls === 17 || cls === 66 || cls === 72) {
            foliageMask[dstRow + x] = 1;
          }
        }
      }

      const sigma = clamp(Math.max(width, height) / 1800, 0.8, 2.0);
      skyMask = edgeGuidedMaskSmooth(gaussianBlur1D(skyMask, width, height, sigma), lumGuide, width, height);
      personMask = edgeGuidedMaskSmooth(gaussianBlur1D(personMask, width, height, sigma), lumGuide, width, height);
      foliageMask = gaussianBlur1D(foliageMask, width, height, sigma);
    }
  } catch (error) {
    console.warn(`[${requestId}] SegFormer mask fallback:`, error?.message || error);
  }

  const skinMask = new Float32Array(pixelCount);
  const hairMask = new Float32Array(pixelCount);
  const eyeBrowMask = new Float32Array(pixelCount);
  let personLumSum = 0;
  let personCount = 0;
  let skinLumSum = 0;
  let skinCount = 0;
  let bgLumSum = 0;
  let bgCount = 0;
  let foliageCount = 0;
  let skyCount = 0;

  let skinMinX = width;
  let skinMaxX = 0;
  let skinMinY = height;
  let skinMaxY = 0;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const i = rowOff + x;
      const sm = clamp01(personMask[i] * skinColorMask[i]);
      skinMask[i] = sm;
      if (sm > 0.45) {
        if (x < skinMinX) skinMinX = x;
        if (x > skinMaxX) skinMaxX = x;
        if (y < skinMinY) skinMinY = y;
        if (y > skinMaxY) skinMaxY = y;
        skinLumSum += lumGuide[i];
        skinCount++;
      }
      if (personMask[i] > 0.5) {
        personLumSum += lumGuide[i];
        personCount++;
      } else {
        bgLumSum += lumGuide[i];
        bgCount++;
      }
      if (foliageMask[i] > 0.5) foliageCount++;
      if (skyMask[i] > 0.5) skyCount++;
    }
  }

  // Derive hair & eye/brow/lash sub-masks when a clear person/face is present
  const hasFaceRegion = skinCount > Math.max(80, pixelCount * 0.005) && skinMaxY > skinMinY + 12 && skinMaxX > skinMinX + 12;
  if (hasFaceRegion) {
    const faceH = skinMaxY - skinMinY;
    const faceW = skinMaxX - skinMinX;
    const hairMaxY = Math.min(height - 1, Math.round(skinMaxY + faceH * 0.35));
    const eyeMinY = Math.max(0, Math.round(skinMinY + faceH * 0.08));
    const eyeMaxY = Math.min(height - 1, Math.round(skinMinY + faceH * 0.56));
    const eyeMinX = Math.max(0, Math.round(skinMinX + faceW * 0.05));
    const eyeMaxX = Math.min(width - 1, Math.round(skinMaxX - faceW * 0.05));
    const meanSkinL = skinCount > 0 ? skinLumSum / skinCount : 0.45;

    for (let y = 0; y < height; y++) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y < height - 1 ? y + 1 : height - 1;
      const rowOff = y * width;
      for (let x = 0; x < width; x++) {
        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x < width - 1 ? x + 1 : width - 1;
        const i = rowOff + x;
        const pAmt = personMask[i];
        if (pAmt < 0.25) continue;

        const cL = lumGuide[i];
        const gx = lumGuide[rowOff + x1] - lumGuide[rowOff + x0];
        const gy = lumGuide[y1 * width + x] - lumGuide[y0 * width + x];
        const grad = Math.hypot(gx, gy);

        // Hair: textured non-skin pixels inside the upper person silhouette (crown, curls, rim-lit flyaways)
        if (y <= hairMaxY) {
          const nonSkin = clamp01(1 - skinMask[i] * 1.4);
          const texturedOrDark = Math.max(smoothstep(0.025, 0.09, grad), 1 - smoothstep(0.28, 0.52, cL));
          hairMask[i] = clamp01(pAmt * nonSkin * texturedOrDark);
        }

        // Eyes / brows / lashes: dark high-contrast detail strictly inside upper-mid face zone
        if (y >= eyeMinY && y <= eyeMaxY && x >= eyeMinX && x <= eyeMaxX) {
          const darkerThanSkin = smoothstep(0.04, 0.22, meanSkinL - cL);
          const contrastEdge = smoothstep(0.025, 0.11, grad);
          const nearSkin = smoothstep(0.08, 0.42, personMask[i]);
          eyeBrowMask[i] = clamp01(nearSkin * darkerThanSkin * contrastEdge);
        }
      }
    }
  }

  const personCoverage = personCount / Math.max(1, pixelCount);
  const foliageCoverage = foliageCount / Math.max(1, pixelCount);
  const skyCoverage = skyCount / Math.max(1, pixelCount);
  const personMeanLum = personCount > 0 ? personLumSum / personCount : 0;
  const skinMeanLum = skinCount > 40 ? skinLumSum / skinCount : personMeanLum;
  const bgMeanLum = bgCount > 0 ? bgLumSum / bgCount : 0;
  const isBacklitPortrait =
    personCoverage > 0.04 && bgMeanLum - personMeanLum > 0.11 && skyCoverage > 0.05;
  const faceTrulyDark = skinMeanLum < 0.28 && bgMeanLum - skinMeanLum > 0.14;

  return {
    skyMask,
    personMask,
    skinMask,
    hairMask,
    eyeBrowMask,
    foliageMask,
    skinColorMask,
    sceneStats: {
      personCoverage,
      foliageCoverage,
      skyCoverage,
      personMeanLum,
      skinMeanLum,
      bgMeanLum,
      isBacklitPortrait,
      faceTrulyDark,
      hasFaceRegion,
    },
  };
}
