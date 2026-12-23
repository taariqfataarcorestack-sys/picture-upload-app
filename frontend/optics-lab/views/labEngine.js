import { computeImageMetrics } from "../utils/imagePipeline.js";
import { state } from "../state.js";

const engineInFlight = new Map();
let activeController = null;

export function abortEngineRequests() {
  if (activeController) {
    activeController.abort();
    activeController = null;
  }
  state.engineLoadingKey = null;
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
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("Could not decode enhanced image."));
      img.src = url;
    });
    const off = document.createElement("canvas");
    off.width = width;
    off.height = height;
    const ctx = off.getContext("2d");
    ctx.drawImage(img, 0, 0, width, height);
    return new Uint8ClampedArray(ctx.getImageData(0, 0, width, height).data);
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function ensureEngineProcessed(scene, width, height, { force = false, onUpdate = () => {} } = {}) {
  if (!scene?.src || !width || !height) return null;
  const key = scene.src;
  if (!force) {
    const cached = state.engineCache.get(key);
    if (cached && cached.width === width && cached.height === height) {
      state.engineError = null;
      return cached;
    }
    if (engineInFlight.has(key)) {
      return engineInFlight.get(key);
    }
  }

  if (activeController) {
    activeController.abort();
  }
  const controller = new AbortController();
  activeController = controller;
  state.engineLoadingKey = key;
  state.engineError = null;
  onUpdate();

  const task = (async () => {
    const t0 = performance.now();
    const imgRes = await fetch(scene.src, { signal: controller.signal });
    if (!imgRes.ok) throw new Error("Failed to read sample image.");
    const srcBlob = await imgRes.blob();
    const ext = srcBlob.type.includes("png") ? "png" : srcBlob.type.includes("webp") ? "webp" : "jpg";

    const form = new FormData();
    form.append("file", srcBlob, `optics-scene.${ext}`);

    const enhanceRes = await fetch("/api/enhance", { method: "POST", body: form, signal: controller.signal });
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

    const enhancedBlob = await enhanceRes.blob();
    const rawBuf = await decodeBlobToSize(enhancedBlob, width, height);
    const metrics = computeImageMetrics(rawBuf, width, height);
    const elapsedMs = Math.round(performance.now() - t0);

    const entry = {
      width,
      height,
      rawBuf,
      metrics,
      meta: {
        summary: enhanceRes.headers.get("X-Auto-Summary") || "Enhanced via /api/enhance",
        profileLabel: enhanceRes.headers.get("X-Profile-Label") || "",
        upscaleDecision: enhanceRes.headers.get("X-Upscale-Decision") || "",
        outputWidth: enhanceRes.headers.get("X-Image-Width") || "",
        outputHeight: enhanceRes.headers.get("X-Image-Height") || "",
        meanShift: enhanceRes.headers.get("X-Mean-Absolute-Pixel-Change") || "",
        changedPct: enhanceRes.headers.get("X-Changed-Pixels-Percent") || "",
        elapsedMs,
      },
    };
    state.engineCache.set(key, entry);
    return entry;
  })();

  engineInFlight.set(key, task);
  try {
    const entry = await task;
    if (activeController === controller) activeController = null;
    if (state.engineLoadingKey === key) state.engineLoadingKey = null;
    onUpdate();
    return entry;
  } catch (err) {
    if (activeController === controller) activeController = null;
    if (state.engineLoadingKey === key) state.engineLoadingKey = null;
    if (err?.name === "AbortError") {
      onUpdate();
      return null;
    }
    state.engineError = err.message || "Picture Studio processing failed.";
    onUpdate();
    return null;
  } finally {
    engineInFlight.delete(key);
  }
}
