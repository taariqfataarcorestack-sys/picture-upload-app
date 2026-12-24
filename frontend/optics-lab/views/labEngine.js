import { enhanceImageLocally } from "../../js/localEngine.js";
import { apiUrl, hasBackendApi, resolveSceneSrc } from "../../js/runtime.js";
import { enhanceImageLocally } from "../../js/localEngine.js";
import { apiUrl, hasBackendApi, resolveSceneSrc } from "../../js/runtime.js";
import { computeImageMetrics } from "../utils/imagePipeline.js";
import { SAMPLE_SCENES } from "../data/pipelineData.js";
import { state } from "../state.js";

const engineInFlight = new Map();
let activeUploadController = null;
let decodeCanvas = null;
let prefetchStarted = false;

export function abortEngineRequests() {
  if (activeUploadController) {
    activeUploadController.abort();
    activeUploadController = null;
  }
  if (state.engineLoadingKey && state.engineLoadingKey.startsWith("blob:")) {
    state.engineLoadingKey = null;
  }
}

export function applyZebra(buf, width, height) {
  const out = new Uint8ClampedArray(buf);
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const o = (rowOff + x) * 4;
      const rr = out[o];
      const gg = out[o + 1];
      const bb = out[o + 2];
      const stripe = ((x + y) >> 2) & 1;
      if (stripe !== 0) continue;
      if (rr >= 252 || gg >= 252 || bb >= 252) {
        out[o] = 239;
        out[o + 1] = 68;
        out[o + 2] = 68;
      } else if (rr <= 3 && gg <= 3 && bb <= 3) {
        out[o] = 14;
        out[o + 1] = 165;
        out[o + 2] = 233;
      }
    }
  }
  return out;
}

export function getEngineEntry(sceneSrc) {
  return sceneSrc ? state.engineCache.get(sceneSrc) || null : null;
}

export function getRightLabel() {
  return state.labRightSource === "engine" ? "Picture Studio" : "Custom Sim";
}

export function getRightBuffer(sceneSrc) {
  if (state.labRightSource === "engine") {
    const entry = getEngineEntry(sceneSrc);
    if (!entry) return null;
    if (state.zebraOverlay) return applyZebra(entry.rawBuf, entry.width, entry.height);
    return entry.rawBuf;
  }
  return state.labCustomBuf;
}

export function getRightMetrics(sceneSrc) {
  if (state.labRightSource === "engine") {
    return getEngineEntry(sceneSrc)?.metrics || null;
  }
  return state.labCustomMetrics;
}

async function decodeBlobToSize(blob, width, height) {
  const bitmap =
    typeof createImageBitmap === "function"
      ? await createImageBitmap(blob)
      : await (async () => {
          const url = URL.createObjectURL(blob);
          try {
            const img = new Image();
            await new Promise((resolve, reject) => {
              img.onload = resolve;
              img.onerror = () => reject(new Error("Could not decode enhanced image."));
              img.src = url;
            });
            return img;
          } finally {
            URL.revokeObjectURL(url);
          }
        })();

  try {
    if (!decodeCanvas) decodeCanvas = document.createElement("canvas");
    if (decodeCanvas.width !== width) decodeCanvas.width = width;
    if (decodeCanvas.height !== height) decodeCanvas.height = height;
    const ctx = decodeCanvas.getContext("2d", { willReadFrequently: true });
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(bitmap, 0, 0, width, height);
    return new Uint8ClampedArray(ctx.getImageData(0, 0, width, height).data);
  } finally {
    if (typeof bitmap.close === "function") bitmap.close();
  }
}

export async function ensureEngineProcessed(
  scene,
  width,
  height,
  { force = false, background = false, onUpdate = () => {} } = {},
) {
  if (!scene?.src) return null;
  const key = scene.src;
  const isSampleScene = scene.id && scene.id !== "__upload__";

  if (!force) {
    const cached = state.engineCache.get(key);
    if (cached && (!width || (cached.width === width && cached.height === height))) {
      if (!background) state.engineError = null;
      return cached;
    }
    if (engineInFlight.has(key)) {
      return engineInFlight.get(key);
    }
  }

  let controller = null;
  if (!isSampleScene && !background) {
    if (activeUploadController) activeUploadController.abort();
    controller = new AbortController();
    activeUploadController = controller;
  }

  if (!background) {
    state.engineLoadingKey = key;
    state.engineError = null;
    onUpdate();
  }

  const task = (async () => {
    const t0 = performance.now();
    const useBackend = hasBackendApi();
    let enhancedBlob = null;
    let enhanceRes = null;
    let localMeta = null;

    if (useBackend) {
      try {
        if (isSampleScene) {
          const url = apiUrl(`/api/lab/scene/${encodeURIComponent(scene.id)}?preview=1${force ? "&force=1" : ""}`);
          enhanceRes = await fetch(url, { cache: force ? "no-store" : "default" });
        } else {
          const imgRes = await fetch(scene.src, { signal: controller?.signal });
          if (!imgRes.ok) throw new Error("Failed to read sample image.");
          const srcBlob = await imgRes.blob();
          const ext = srcBlob.type.includes("png") ? "png" : srcBlob.type.includes("webp") ? "webp" : "jpg";
          const form = new FormData();
          form.append("file", srcBlob, `optics-scene.${ext}`);
          enhanceRes = await fetch(apiUrl("/api/enhance"), { method: "POST", body: form, signal: controller?.signal });
        }
      } catch (err) {
        if (err?.name === "AbortError") throw err;
        enhanceRes = null;
      }
    }

    if (enhanceRes) {
      if (!enhanceRes.ok) {
        let detail = `Enhancer returned HTTP ${enhanceRes.status}`;
        try {
          const body = await enhanceRes.json();
          if (body?.detail) detail = body.detail;
        } catch {
          // Keep status message
        }
        throw new Error(detail);
      }
      enhancedBlob = await enhanceRes.blob();
    } else {
      // Standalone APK or offline fallback: run pure-JS 6-stage engine on the bundled image
      const srcRes = await fetch(resolveSceneSrc(scene), { signal: controller?.signal });
      if (!srcRes.ok) throw new Error("Failed to read sample image.");
      const srcBlob = await srcRes.blob();
      const local = await enhanceImageLocally(srcBlob, null, { maxSide: 640 });
      enhancedBlob = local.blob;
      localMeta = local;
    }

    let targetW = width;
    let targetH = height;
    if (!targetW || !targetH) {
      const headerW = localMeta ? localMeta.width : Number(enhanceRes.headers.get("X-Image-Width")) || 0;
      const headerH = localMeta ? localMeta.height : Number(enhanceRes.headers.get("X-Image-Height")) || 0;
      const scale = headerW && headerH ? Math.min(1, 640 / Math.max(headerW, headerH)) : 1;
      targetW = headerW ? Math.max(32, Math.round(headerW * scale)) : 640;
      targetH = headerH ? Math.max(32, Math.round(headerH * scale)) : 480;
    }

    const rawBuf = await decodeBlobToSize(enhancedBlob, targetW, targetH);
    const metrics = computeImageMetrics(rawBuf, targetW, targetH);
    const elapsedMs = Math.round(performance.now() - t0);
    const cacheStatus = enhanceRes ? enhanceRes.headers.get("X-Cache") || "MISS" : "LOCAL";

    const entry = {
      width: targetW,
      height: targetH,
      rawBuf,
      metrics,
      meta: localMeta
        ? {
            summary: localMeta.autoSummary,
            profileLabel: localMeta.profileLabel,
            upscaleDecision: localMeta.upscaleDecision,
            outputWidth: String(localMeta.width),
            outputHeight: String(localMeta.height),
            meanShift: localMeta.meanAbsChange,
            changedPct: localMeta.changedPixelsPercent,
            elapsedMs,
            cacheHit: false,
          }
        : {
            summary: enhanceRes.headers.get("X-Auto-Summary") || "Enhanced via Picture Studio",
            profileLabel: enhanceRes.headers.get("X-Profile-Label") || "",
            upscaleDecision: enhanceRes.headers.get("X-Upscale-Decision") || "",
            outputWidth: enhanceRes.headers.get("X-Image-Width") || String(targetW),
            outputHeight: enhanceRes.headers.get("X-Image-Height") || String(targetH),
            meanShift: enhanceRes.headers.get("X-Mean-Absolute-Pixel-Change") || "",
            changedPct: enhanceRes.headers.get("X-Changed-Pixels-Percent") || "",
            elapsedMs,
            cacheHit: cacheStatus === "HIT",
          },
    };
    state.engineCache.set(key, entry);
    return entry;
  })();

  engineInFlight.set(key, task);
  try {
    const entry = await task;
    if (controller && activeUploadController === controller) activeUploadController = null;
    if (state.engineLoadingKey === key) state.engineLoadingKey = null;
    onUpdate();
    return entry;
  } catch (err) {
    if (controller && activeUploadController === controller) activeUploadController = null;
    if (state.engineLoadingKey === key) state.engineLoadingKey = null;
    if (err?.name === "AbortError") {
      onUpdate();
      return null;
    }
    if (!background) state.engineError = err.message || "Picture Studio processing failed.";
    onUpdate();
    return null;
  } finally {
    engineInFlight.delete(key);
  }
}

/**
 * Quietly pulls already-warmed server cache entries into browser memory in the background
 * so switching scenes inside Live Lab is instantaneous.
 */
export function prefetchAllLabScenes() {
  if (prefetchStarted || !hasBackendApi()) return;
  prefetchStarted = true;

  const run = async () => {
    try {
      const res = await fetch(apiUrl("/api/lab/cache"), { cache: "no-store" });
      if (!res.ok) return;
      const status = await res.json();
      for (const scene of SAMPLE_SCENES) {
        if (state.engineCache.has(scene.src)) continue;
        // Prefetch ready scenes first; server cache returns in <5ms
        if (status.scenes?.[scene.id]?.status === "ready") {
          await ensureEngineProcessed(scene, 0, 0, { background: true });
        }
      }
      // If server warmup is still running, check once more shortly
      if (status.warmupRunning && !status.warmupDone) {
        prefetchStarted = false;
        setTimeout(() => {
          prefetchAllLabScenes();
        }, 4500);
      }
    } catch {
      prefetchStarted = false;
    }
  };

  if (typeof requestIdleCallback === "function") {
    requestIdleCallback(() => run(), { timeout: 1500 });
  } else {
    setTimeout(run, 300);
  }
}
