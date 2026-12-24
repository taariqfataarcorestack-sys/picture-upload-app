import fs from "node:fs";
import {
  TILE_SIZE,
  TILE_OVERLAP,
  RETINEX_BORDER_PAD,
  ZERO_DCE_MODEL_PATH,
  RETINEX_MODEL_PATH,
} from "./config.js";
import {
  clamp,
  clamp01,
  smoothstep,
  rgbFloatToLab,
  labToRgbFloat,
  rgbFloatToBytes,
  yieldEventLoop,
} from "./color.js";
import { tileStarts, buildTileWeights } from "./filters.js";
import { runRgbNetResized, applyResidualAtFullRes } from "./models.js";


/**
 * Stage 1: Zero-DCE++ neural low-light curve recovery + gentle neutral WB.
 * On well-exposed photos, skips Zero-DCE++ so bright scenes never turn milky.
 */
export async function runLowLightStage(origRgb, workingFloat, width, height, scene, strength, requestId) {
  const [wbR, wbG, wbB] = scene.wbGains;
  const wbStrength = Math.min(1.15, strength);
  const pixelCount = width * height;

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    workingFloat[idx] = clamp01((origRgb[idx] / 255) * (1 + (wbR - 1) * wbStrength));
    workingFloat[idx + 1] = clamp01((origRgb[idx + 1] / 255) * (1 + (wbG - 1) * wbStrength));
    workingFloat[idx + 2] = clamp01((origRgb[idx + 2] / 255) * (1 + (wbB - 1) * wbStrength));
  }

  if (scene.lowLightNeed > 0.08 && fs.existsSync(ZERO_DCE_MODEL_PATH)) {
    try {
      const wbBytes = rgbFloatToBytes(workingFloat, pixelCount);
      const res = await runRgbNetResized(ZERO_DCE_MODEL_PATH, wbBytes, width, height, 384, 16);
      // Restrained curve lift: keeps moody rainy-night skies & dark coats velvety deep
      const nightCap = scene.isIntentionalNight ? 0.15 : 0.28;
      const dceBlend = clamp(scene.lowLightNeed * 0.20 * strength, 0, nightCap);
      await applyResidualAtFullRes(workingFloat, width, height, res, dceBlend, {
        anchorExposure: scene.isIntentionalNight ? 0.42 : 0.15,
        protectSaturated: true,
      });
    } catch (error) {
      console.warn(`[${requestId}] Zero-DCE++ fallback:`, error?.message || error);
    }
  }
}

export async function denoiseChromaFirst(rgbFloat, width, height, scene, notify) {
  notify("denoise", "running", 0);
  const pixelCount = width * height;
  const lab = rgbFloatToLab(rgbFloat, pixelCount);

  const startsY = tileStarts(height);
  const startsX = tileStarts(width);
  const totalTiles = startsY.length * startsX.length;

  const accA = new Float32Array(pixelCount);
  const accB = new Float32Array(pixelCount);
  const wSum = new Float32Array(pixelCount);

  const cSigma = clamp(2.6 + scene.noiseLevel * 1.15, 2.6, 9.2);
  const cDenom = 2 * cSigma * cSigma;
  const chromaBlend = clamp(0.18 + scene.noiseLevel * 0.075, 0.18, 0.72);

  let tileNumber = 0;
  for (const sy of startsY) {
    const tileH = Math.min(TILE_SIZE, height - sy);
    for (const sx of startsX) {
      const tileW = Math.min(TILE_SIZE, width - sx);
      tileNumber++;
      const tileWeights = buildTileWeights(tileH, tileW, sy, sx, height, width);

      for (let ty = 0; ty < tileH; ty++) {
        const y = sy + ty;
        const yPrev = y > 0 ? y - 1 : 0;
        const yNext = y < height - 1 ? y + 1 : height - 1;
        const rowOff = ty * tileW;

        for (let tx = 0; tx < tileW; tx++) {
          const x = sx + tx;
          const xPrev = x > 0 ? x - 1 : 0;
          const xNext = x < width - 1 ? x + 1 : width - 1;

          const p = y * width + x;
          const idx = p * 3;
          const cL = lab[idx];
          const ca = lab[idx + 1];
          const cb = lab[idx + 2];

          let sA = ca;
          let sB = cb;
          let wC = 1.0;

          const addNeighbor = (ni, sp) => {
            const dL = lab[ni] - cL;
            const dA = lab[ni + 1] - ca;
            const dB = lab[ni + 2] - cb;
            const wc = sp * Math.exp(-(dL * dL * 0.25 + dA * dA + dB * dB) / cDenom);
            sA += lab[ni + 1] * wc;
            sB += lab[ni + 2] * wc;
            wC += wc;
          };

          addNeighbor((yPrev * width + x) * 3, 0.65);
          addNeighbor((yNext * width + x) * 3, 0.65);
          addNeighbor((y * width + xPrev) * 3, 0.65);
          addNeighbor((y * width + xNext) * 3, 0.65);
          addNeighbor((yPrev * width + xPrev) * 3, 0.4);
          addNeighbor((yPrev * width + xNext) * 3, 0.4);
          addNeighbor((yNext * width + xPrev) * 3, 0.4);
          addNeighbor((yNext * width + xNext) * 3, 0.4);

          const tw = tileWeights[rowOff + tx];
          accA[p] += (sA / wC) * tw;
          accB[p] += (sB / wC) * tw;
          wSum[p] += tw;
        }
      }

      notify("denoise", "running", (tileNumber / totalTiles) * 100);
      if (tileNumber % 8 === 0 || tileNumber === totalTiles) {
        await yieldEventLoop();
      }
    }
  }

  for (let i = 0; i < pixelCount; i++) {
    const w = wSum[i] > 0 ? wSum[i] : 1;
    const idx = i * 3;
    const shadowBoost = 1 + 0.3 * (1 - smoothstep(10, 42, lab[idx]));
    const cb = clamp(chromaBlend * shadowBoost, 0.25, 0.82);
    lab[idx + 1] = lab[idx + 1] * (1 - cb) + (accA[i] / w) * cb;
    lab[idx + 2] = lab[idx + 2] * (1 - cb) + (accB[i] / w) * cb;
  }

  const cleanFloat = labToRgbFloat(lab, pixelCount);
  notify("denoise", "done", 100);
  return cleanFloat;
}

/**
 * Stage 3: Retinexformer FiveK neural retouching (Apache-2.0, MIT-Adobe FiveK).
 * Mirror-pads edges to avoid border fringes, then transfers its learned local
 * tone & color residual onto the FULL-resolution photo while exposure-anchoring
 * already-bright images so glossy colors stay deep, rich, and never blown out.
 */
export async function runRetinexformerStage(workingFloat, width, height, scene, strength, requestId) {
  if (!fs.existsSync(RETINEX_MODEL_PATH)) {
    return { applied: false };
  }
  try {
    const pixelCount = width * height;
    const inBytes = rgbFloatToBytes(workingFloat, pixelCount);
    const res = await runRgbNetResized(
      RETINEX_MODEL_PATH,
      inBytes,
      width,
      height,
      384,
      16,
      RETINEX_BORDER_PAD,
    );

    // Dark underexposed photos get substantial shadow lift; intentional night/neon scenes keep deep blacks.
    // Well-exposed/bright photos anchor excessive lift gently so midtones never go darker.
    const wellExposed = smoothstep(80, 114, scene.p50);
    const anchorExposure = scene.isIntentionalNight ? 0.68 : wellExposed * 0.76;
    const satSceneFactor = 1 - smoothstep(40, 82, scene.meanChroma) * 0.42;
    const expBlendFactor = scene.isIntentionalNight ? 0.56 : 1 - wellExposed * 0.30;
    const blend = clamp(strength * 0.64 * satSceneFactor * expBlendFactor, 0.20, 0.70);

    await applyResidualAtFullRes(workingFloat, width, height, res, blend, {
      anchorExposure,
      protectSaturated: true,
    });
    return { applied: true, blend };
  } catch (error) {
    console.warn(`[${requestId}] Retinexformer fallback:`, error?.message || error);
    return { applied: false };
  }
}
