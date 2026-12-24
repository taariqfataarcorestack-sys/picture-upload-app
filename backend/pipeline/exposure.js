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
      const nightCap = scene.isIntentionalNight ? 0.28 : 0.38;
      const dceBlend = clamp(scene.lowLightNeed * 0.34 * strength, 0, nightCap);
      await applyResidualAtFullRes(workingFloat, width, height, res, dceBlend, {
        anchorExposure: scene.isIntentionalNight ? 0.22 : 0.05,
        protectSaturated: true,
      });
    } catch (error) {
      console.warn(`[${requestId}] Zero-DCE++ fallback:`, error?.message || error);
    }
  }
}

export async function denoiseChromaFirst(rgbFloat, width, height, scene, notify, options = null) {
  notify("denoise", "running", 0);
  const pixelCount = width * height;
  const lab = rgbFloatToLab(rgbFloat, pixelCount);
  const style = options?.style || "auto";
  const userClean = (options?.adjustments?.clean || 0) / 100;
  const styleCleanMult = style === "night" ? 1.24 : style === "portrait" ? 1.12 : style === "crisp" ? 0.85 : 1.0;
  const exifDenoiseBias = scene?.exif?.denoiseBias || 1.0;
  const cleanScale = clamp(styleCleanMult * exifDenoiseBias * (1 + userClean * 0.72), 0.15, 1.95);

  const startsY = tileStarts(height);
  const startsX = tileStarts(width);
  const totalTiles = startsY.length * startsX.length;

  const accL = new Float32Array(pixelCount);
  const accA = new Float32Array(pixelCount);
  const accB = new Float32Array(pixelCount);
  const localStd = new Float32Array(pixelCount);
  const wSum = new Float32Array(pixelCount);

  const cSigma = clamp((2.8 + scene.noiseLevel * 1.15) * (0.7 + 0.3 * cleanScale), 2.0, 12.5);
  const cDenom = 2 * cSigma * cSigma;
  const chromaBlend = clamp((0.24 + scene.noiseLevel * 0.08) * cleanScale, 0.12, 0.90);

  // Edge-preserving bilateral luma denoise: cleans grain & JPEG blocks in flat skies,
  // skin, and lifted night shadows while strictly locking sharp textures and edges.
  const lSigma = clamp((1.35 + scene.noiseLevel * 0.50) * (0.65 + 0.35 * cleanScale), 1.1, 5.4);
  const lDenom = 2 * lSigma * lSigma;
  const lumaBaseBlend = clamp((0.08 + scene.noiseLevel * 0.045) * cleanScale, 0.05, 0.62);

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
        const yPrev2 = y > 1 ? y - 2 : 0;
        const yNext2 = y < height - 2 ? y + 2 : height - 1;
        const rowOff = ty * tileW;

        for (let tx = 0; tx < tileW; tx++) {
          const x = sx + tx;
          const xPrev = x > 0 ? x - 1 : 0;
          const xNext = x < width - 1 ? x + 1 : width - 1;
          const xPrev2 = x > 1 ? x - 2 : 0;
          const xNext2 = x < width - 2 ? x + 2 : width - 1;

          const p = y * width + x;
          const idx = p * 3;
          const cL = lab[idx];
          const ca = lab[idx + 1];
          const cb = lab[idx + 2];

          let sL = cL;
          let sA = ca;
          let sB = cb;
          let wL = 1.0;
          let wC = 1.0;
          let sumL = cL;
          let sumL2 = cL * cL;
          let nCnt = 1;

          const addNeighbor = (ni, sp, countForVar = false) => {
            const nL = lab[ni];
            const dL = nL - cL;
            const dA = lab[ni + 1] - ca;
            const dB = lab[ni + 2] - cb;
            const wc = sp * Math.exp(-(dL * dL * 0.25 + dA * dA + dB * dB) / cDenom);
            const wl = sp * Math.exp(-(dL * dL) / lDenom);
            sL += nL * wl;
            sA += lab[ni + 1] * wc;
            sB += lab[ni + 2] * wc;
            wL += wl;
            wC += wc;
            if (countForVar) {
              sumL += nL;
              sumL2 += nL * nL;
              nCnt++;
            }
          };

          addNeighbor((yPrev * width + x) * 3, 0.72, true);
          addNeighbor((yNext * width + x) * 3, 0.72, true);
          addNeighbor((y * width + xPrev) * 3, 0.72, true);
          addNeighbor((y * width + xNext) * 3, 0.72, true);
          addNeighbor((yPrev * width + xPrev) * 3, 0.45, true);
          addNeighbor((yPrev * width + xNext) * 3, 0.45, true);
          addNeighbor((yNext * width + xPrev) * 3, 0.45, true);
          addNeighbor((yNext * width + xNext) * 3, 0.45, true);
          if (scene.noiseLevel > 4.2 || cL < 18 || userClean > 0.25) {
            addNeighbor((yPrev2 * width + x) * 3, 0.28, false);
            addNeighbor((yNext2 * width + x) * 3, 0.28, false);
            addNeighbor((y * width + xPrev2) * 3, 0.28, false);
            addNeighbor((y * width + xNext2) * 3, 0.28, false);
          }

          const meanN = sumL / nCnt;
          const stdN = Math.sqrt(Math.max(0, sumL2 / nCnt - meanN * meanN));
          const tw = tileWeights[rowOff + tx];
          accL[p] += (sL / wL) * tw;
          accA[p] += (sA / wC) * tw;
          accB[p] += (sB / wC) * tw;
          localStd[p] += stdN * tw;
          wSum[p] += tw;
        }
      }

      notify("denoise", "running", (tileNumber / totalTiles) * 100);
      if (tileNumber % 8 === 0 || tileNumber === totalTiles) {
        await yieldEventLoop();
      }
    }
  }

  // Tight variance thresholds: protect crisp freckles, fur, hair & stone while deeply cleaning flat noise
  const texLo = clamp(0.88 + scene.noiseLevel * 0.22, 0.88, 3.2);
  const texHi = texLo * 1.95;

  for (let i = 0; i < pixelCount; i++) {
    const w = wSum[i] > 0 ? wSum[i] : 1;
    const idx = i * 3;
    const shadowBoost = 1 + 0.42 * (1 - smoothstep(10, 48, lab[idx]));
    const cb = clamp(chromaBlend * shadowBoost, 0.14, 0.90);
    const lb = clamp(lumaBaseBlend * (1 + 0.32 * (1 - smoothstep(12, 36, lab[idx]))), 0.05, 0.68);
    const cleanL = accL[i] / w;
    const stdL = localStd[i] / w;
    const edgeProtect = 1 - smoothstep(lSigma * 0.40, lSigma * 1.15, Math.abs(cleanL - lab[idx]));
    const textureProtect = 1 - smoothstep(texLo, texHi, stdL) * 0.95;
    const lMix = lb * edgeProtect * textureProtect;
    lab[idx] = lab[idx] * (1 - lMix) + cleanL * lMix;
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

    // Dark underexposed photos get strong shadow lift; well-exposed photos keep natural brightness.
    const wellExposed = smoothstep(88, 122, scene.p50);
    const anchorExposure = scene.isIntentionalNight ? 0.34 : wellExposed * 0.48;
    const satSceneFactor = 1 - smoothstep(42, 84, scene.meanChroma) * 0.46;
    const expBlendFactor = scene.isIntentionalNight ? 0.72 : 1 - wellExposed * 0.28;
    const blend = clamp(strength * 0.62 * satSceneFactor * expBlendFactor, 0.18, 0.72);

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
