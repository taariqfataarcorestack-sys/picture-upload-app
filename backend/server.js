import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import express from "express";
import multer from "multer";
import sharp from "sharp";
import {
  ImageProcessingError,
  ImageTooLargeError,
  MAX_IMAGE_PIXELS,
  UnsupportedImageError,
  enhanceImage,
  getModelAvailability,
  hasSceneModel,
  warmupModels,
} from "./imageProcessor.js";
import { LAB_SCENES, LAB_SCENE_BY_ID } from "./labScenes.js";
import { analyzePhotoWithDirector, DirectorApiError, DirectorConfigError } from "./pipeline/director.js";
import { fuseExposureBrackets } from "./pipeline/hdrMerge.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = "0.0.0.0";
const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
const PROGRESS_RETENTION_MS = 1800 * 1000;
const MAX_PROGRESS_RECORDS = 32;
const REQUEST_ID_RE = /^[a-fA-F0-9]{32}$/;
const LAB_PREVIEW_MAX_SIDE = 640;
const LAB_THUMB_WIDTH = 160;
const SERVER_BOOT_VERSION = Date.now().toString(36);

const PROCESSING_STEPS = [
  { id: "exposure", label: "Scene diagnosis, ambient WB & Zero-DCE++" },
  { id: "denoise", label: "Chroma-first denoise & grain floor" },
  { id: "retinex", label: "Retinexformer & Local Laplacian LTM" },
  { id: "masks", label: "SegFormer edge-guided masks" },
  { id: "detail", label: "Auto Real-ESRGAN detail gating" },
  { id: "finish", label: "OkLab/AgX roll-off & 4:4:4 export" },
];

const progressRecords = new Map();

function pruneProgressRecords(now = Date.now()) {
  for (const [id, record] of progressRecords.entries()) {
    if (now - record.updatedAt > PROGRESS_RETENTION_MS) {
      progressRecords.delete(id);
    }
  }
  while (progressRecords.size > MAX_PROGRESS_RECORDS) {
    let oldestKey = null;
    let oldestTime = Infinity;
    for (const [id, record] of progressRecords.entries()) {
      if (record.updatedAt < oldestTime) {
        oldestTime = record.updatedAt;
        oldestKey = id;
      }
    }
    if (oldestKey === null) break;
    progressRecords.delete(oldestKey);
  }
}

function startProgressRecord(requestId) {
  const now = Date.now();
  pruneProgressRecords(now);
  const steps = {};
  for (const step of PROCESSING_STEPS) {
    steps[step.id] = { label: step.label, status: "pending", progress: 0 };
  }
  progressRecords.set(requestId, {
    state: "queued",
    updatedAt: now,
    steps,
  });
  pruneProgressRecords(now);
}

function updateProgress(requestId, { stage = null, status = null, percent = null, state = null } = {}) {
  const record = progressRecords.get(requestId);
  if (!record) return;
  if (stage !== null && Object.hasOwn(record.steps, stage)) {
    const step = record.steps[stage];
    step.status = status;
    if (percent !== null && Number.isFinite(percent)) {
      step.progress = Math.round(Math.max(0, Math.min(100, percent)) * 10) / 10;
    } else if (status === "done") {
      step.progress = 100;
    }
  }
  if (state !== null) {
    record.state = state;
  }
  record.updatedAt = Date.now();
}

function readProgress(requestId) {
  const record = progressRecords.get(requestId);
  if (!record) return null;
  return {
    request_id: requestId,
    state: record.state,
    steps: PROCESSING_STEPS.map((step) => ({
      id: step.id,
      ...record.steps[step.id],
    })),
  };
}

// Serialize image jobs in a single-slot queue to bound peak memory usage.
// Interactive user requests take priority over background startup warmup.
let processingChain = Promise.resolve();
let activeUserJobs = 0;

function runInProcessingSlot(fn, { isBackground = false } = {}) {
  if (!isBackground) activeUserJobs++;
  const next = processingChain.then(
    async () => {
      try {
        return await fn();
      } finally {
        if (!isBackground) activeUserJobs = Math.max(0, activeUserJobs - 1);
      }
    },
    async () => {
      try {
        return await fn();
      } finally {
        if (!isBackground) activeUserJobs = Math.max(0, activeUserJobs - 1);
      }
    },
  );
  processingChain = next.catch(() => {});
  return next;
}

/* -------------------------------------------------------------------------- */
/* In-memory startup precompute & asset cache for Live Lab                    */
/* -------------------------------------------------------------------------- */
const labThumbCache = new Map(); // sceneId -> Buffer
const labOrigPreviewCache = new Map(); // sceneId -> Buffer (<= 640px crisp JPEG)
const labEnhancedCache = new Map(); // sceneId -> { fullBuf, previewBuf, headers, meta, elapsedMs }
const labInFlight = new Map(); // sceneId -> Promise
let warmupRunning = false;
let warmupDone = false;

function buildEnhanceHeaders(result, requestId, cacheState = "MISS") {
  const headers = {
    "Content-Type": "image/jpeg",
    "X-Cache": cacheState,
    "X-Image-Width": String(result.width),
    "X-Image-Height": String(result.height),
    "X-Original-Width": String(result.origWidth),
    "X-Original-Height": String(result.origHeight),
    "X-Output-Scale": result.outputScale,
    "X-Max-Image-Pixels": String(MAX_IMAGE_PIXELS),
    "X-Processing-Location": "on-device",
    "X-Request-ID": requestId,
    "X-Mean-Absolute-Pixel-Change": result.meanAbsChange.toFixed(3),
    "X-Changed-Pixels-Percent": result.changedPixelsPercent.toFixed(2),
    "X-Enhancement-Strength": result.strength.toFixed(2),
    "X-Detail-Boost-Applied": result.detailBoostApplied ? "true" : "false",
    "X-Scene-Profile": result.sceneProfile,
    "X-Profile-Label": result.profileLabel,
    "X-Style-Profile": result.style || "auto",
    "X-Style-Label": result.styleLabel || "Auto HDR",
    "X-Upscale-Decision": result.upscaleDecision,
    "X-Auto-Summary": result.autoSummary,
    "X-Ultra-HDR": result.ultraHdr?.isUltraHdr ? "true" : "false",
    "X-Gain-Map-Max": result.ultraHdr?.gainMapMaxLog2 ? result.ultraHdr.gainMapMaxLog2.toFixed(2) : "0",
  };
  if (result.exif?.summary) {
    headers["X-Exif-Summary"] = result.exif.summary;
  }
  if (result.hdrFrames && result.hdrFrames > 1) {
    headers["X-HDR-Frames"] = String(result.hdrFrames);
  }
  if (result.metrics) {
    headers["X-Image-Metrics"] = JSON.stringify(result.metrics);
  }
  return headers;
}

async function ensureLabThumb(scene) {
  if (labThumbCache.has(scene.id)) return labThumbCache.get(scene.id);
  const buf = await sharp(scene.filePath)
    .rotate()
    .resize(LAB_THUMB_WIDTH, LAB_THUMB_WIDTH, { fit: "cover" })
    .jpeg({ quality: 82, mozjpeg: true })
    .toBuffer();
  labThumbCache.set(scene.id, buf);
  return buf;
}

async function ensureLabOrigPreview(scene) {
  if (labOrigPreviewCache.has(scene.id)) return labOrigPreviewCache.get(scene.id);
  const buf = await sharp(scene.filePath)
    .rotate()
    .resize(LAB_PREVIEW_MAX_SIDE, LAB_PREVIEW_MAX_SIDE, { fit: "inside", withoutEnlargement: true })
    .jpeg({ quality: 92, chromaSubsampling: "4:4:4" })
    .toBuffer();
  labOrigPreviewCache.set(scene.id, buf);
  return buf;
}

async function ensureLabEnhanced(scene, { force = false, isBackground = false } = {}) {
  if (!force && labEnhancedCache.has(scene.id)) {
    return { entry: labEnhancedCache.get(scene.id), hit: true };
  }
  if (!force && labInFlight.has(scene.id)) {
    const entry = await labInFlight.get(scene.id);
    return { entry, hit: true };
  }

  const task = runInProcessingSlot(
    async () => {
      if (!force && labEnhancedCache.has(scene.id)) return labEnhancedCache.get(scene.id);
      const t0 = Date.now();
      const requestId = crypto.createHash("md5").update(`lab-${scene.id}-${force ? t0 : "warm"}`).digest("hex");
      const srcBuf = await ensureLabOrigPreview(scene);
      const result = await enhanceImage(srcBuf, requestId);
      const elapsedMs = Date.now() - t0;
      const previewBuf =
        Math.max(result.width, result.height) > LAB_PREVIEW_MAX_SIDE
          ? await sharp(result.data)
              .resize(LAB_PREVIEW_MAX_SIDE, LAB_PREVIEW_MAX_SIDE, { fit: "inside", withoutEnlargement: true })
              .jpeg({ quality: 94, chromaSubsampling: "4:4:4" })
              .toBuffer()
          : result.data;
      const headers = buildEnhanceHeaders(result, requestId, "HIT");
      const entry = {
        fullBuf: result.data,
        previewBuf,
        headers,
        elapsedMs,
        meta: {
          summary: result.autoSummary,
          profileLabel: result.profileLabel,
          upscaleDecision: result.upscaleDecision,
          outputWidth: String(result.width),
          outputHeight: String(result.height),
          meanShift: result.meanAbsChange.toFixed(3),
          changedPct: result.changedPixelsPercent.toFixed(2),
          elapsedMs,
        },
      };
      labEnhancedCache.set(scene.id, entry);
      return entry;
    },
    { isBackground },
  );

  labInFlight.set(scene.id, task);
  try {
    const entry = await task;
    return { entry, hit: false };
  } finally {
    labInFlight.delete(scene.id);
  }
}

async function startBackgroundWarmup() {
  if (warmupRunning || warmupDone) return;
  warmupRunning = true;
  const startAll = Date.now();
  try {
    await warmupModels();

    // Generate all lightweight thumbnails & 640px display previews first (~200ms total)
    await Promise.all(
      LAB_SCENES.map(async (scene) => {
        if (!fs.existsSync(scene.filePath)) return;
        try {
          await Promise.all([ensureLabThumb(scene), ensureLabOrigPreview(scene)]);
        } catch (err) {
          console.warn(`[warmup] thumb/preview failed for ${scene.id}:`, err?.message || err);
        }
      }),
    );

    // Pre-process all 7 Live Lab scenes sequentially in the background
    for (const scene of LAB_SCENES) {
      if (!fs.existsSync(scene.filePath) || labEnhancedCache.has(scene.id)) continue;
      // Give priority to any interactive user photo enhancement in progress
      while (activeUserJobs > 0) {
        await new Promise((r) => setTimeout(r, 250));
      }
      try {
        const { entry } = await ensureLabEnhanced(scene, { isBackground: true });
        console.log(`[warmup] cached ${scene.id} in ${entry.elapsedMs}ms (${entry.meta.profileLabel})`);
      } catch (err) {
        console.warn(`[warmup] enhance failed for ${scene.id}:`, err?.message || err);
      }
    }
    warmupDone = true;
    console.log(`[warmup] all ${labEnhancedCache.size}/${LAB_SCENES.length} Live Lab scenes ready in ${Date.now() - startAll}ms`);
  } finally {
    warmupRunning = false;
  }
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1,
  },
});

const uploadHdr = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 5,
  },
});

const app = express();
app.disable("x-powered-by");

// Lightweight gzip compression for HTML/CSS/JS/JSON (zero extra deps)
app.use((req, res, next) => {
  const accept = req.headers["accept-encoding"] || "";
  if (!accept.includes("gzip") || req.method === "HEAD") return next();
  const origSend = res.send.bind(res);
  res.send = (body) => {
    const contentType = String(res.getHeader("Content-Type") || "");
    const isCompressible =
      /(text\/|application\/javascript|application\/json|image\/svg\+xml)/i.test(contentType);
    const buf = Buffer.isBuffer(body)
      ? body
      : typeof body === "string"
        ? Buffer.from(body)
        : null;
    if (isCompressible && buf && buf.length > 1024 && !res.getHeader("Content-Encoding")) {
      const zipped = zlib.gzipSync(buf, { level: 6 });
      res.setHeader("Content-Encoding", "gzip");
      res.setHeader("Vary", "Accept-Encoding");
      res.setHeader("Content-Length", String(zipped.length));
      return origSend(zipped);
    }
    return origSend(body);
  };
  next();
});

const FRONTEND_DIR = path.join(__dirname, "..", "frontend");
const OPTICS_LAB_DIR = path.join(FRONTEND_DIR, "optics-lab");
const ASSETS_DIR = path.join(FRONTEND_DIR, "assets");
const AISTUDIO_ASSETS_DIR = path.join(__dirname, "..", "public", "assets", "aistudio");
const staticOpts = {
  maxAge: 0,
  etag: true,
  setHeaders: (res) => res.setHeader("Cache-Control", "no-cache"),
};

app.get("/", (_req, res) => {
  res.set("Cache-Control", "no-cache");
  res.sendFile(path.join(FRONTEND_DIR, "index.html"));
});

app.get("/frontend.js", (_req, res) => {
  res.type("text/javascript").set("Cache-Control", "no-cache").sendFile(path.join(FRONTEND_DIR, "frontend.js"));
});

app.use("/assets/aistudio", express.static(AISTUDIO_ASSETS_DIR, { maxAge: "1d", etag: true }));
app.use("/assets", express.static(ASSETS_DIR, staticOpts));
app.use("/styles", express.static(path.join(FRONTEND_DIR, "styles"), staticOpts));
app.use("/js", express.static(path.join(FRONTEND_DIR, "js"), staticOpts));
app.use("/optics-lab", express.static(OPTICS_LAB_DIR, { ...staticOpts, index: false }));

const APK_FILE_PATH = path.join(__dirname, "..", "PictureStudio.apk");

app.get("/download/PictureStudio.apk", (_req, res) => {
  if (!fs.existsSync(APK_FILE_PATH)) {
    return res.status(404).json({
      detail: "PictureStudio.apk has not been built yet. Run npm run build:apk or download from GitHub Releases.",
    });
  }
  res.set({
    "Content-Type": "application/vnd.android.package-archive",
    "Cache-Control": "no-cache",
  });
  return res.download(APK_FILE_PATH, "PictureStudio.apk");
});

app.get(
  ["/optics-lab", "/optics-lab/", "/optics-lab/pipeline", "/optics-lab/routing", "/optics-lab/lab", "/optics-lab/blueprint"],
  (_req, res) => {
    res.set("Cache-Control", "no-cache");
    res.sendFile(path.join(OPTICS_LAB_DIR, "index.html"));
  },
);

app.get("/api/health", (_req, res) => {
  res.json({
    status: "ok",
    processing: "on-device",
    models: hasSceneModel() ? "bundled" : "heuristic-fallback",
    stack: getModelAvailability(),
    director: Boolean((process.env.GEMINI_API_KEY || "").trim()),
    version: SERVER_BOOT_VERSION,
    warmup: {
      running: warmupRunning,
      done: warmupDone,
      readyCount: labEnhancedCache.size,
      totalCount: LAB_SCENES.length,
    },
  });
});

app.get("/api/lab/cache", (_req, res) => {
  const scenes = {};
  for (const s of LAB_SCENES) {
    const cached = labEnhancedCache.get(s.id);
    scenes[s.id] = cached
      ? { status: "ready", meta: cached.meta }
      : { status: labInFlight.has(s.id) ? "processing" : "pending" };
  }
  res.set("Cache-Control", "no-store").json({
    warmupRunning,
    warmupDone,
    readyCount: labEnhancedCache.size,
    totalCount: LAB_SCENES.length,
    scenes,
  });
});

app.get("/api/lab/thumb/:sceneId", async (req, res) => {
  const scene = LAB_SCENE_BY_ID.get(req.params.sceneId);
  if (!scene || !fs.existsSync(scene.filePath)) {
    return res.status(404).json({ detail: "Scene not found." });
  }
  try {
    const buf = await ensureLabThumb(scene);
    res.set({ "Content-Type": "image/jpeg", "Cache-Control": "public, max-age=86400" }).send(buf);
  } catch (err) {
    console.error(`[thumb:${scene.id}]`, err);
    res.status(500).json({ detail: "Could not build thumbnail." });
  }
});

app.get("/api/lab/orig/:sceneId", async (req, res) => {
  const scene = LAB_SCENE_BY_ID.get(req.params.sceneId);
  if (!scene || !fs.existsSync(scene.filePath)) {
    return res.status(404).json({ detail: "Scene not found." });
  }
  try {
    const buf = await ensureLabOrigPreview(scene);
    res.set({ "Content-Type": "image/jpeg", "Cache-Control": "public, max-age=86400" }).send(buf);
  } catch (err) {
    console.error(`[orig:${scene.id}]`, err);
    res.status(500).json({ detail: "Could not build scene preview." });
  }
});

app.get("/api/lab/scene/:sceneId", async (req, res) => {
  const scene = LAB_SCENE_BY_ID.get(req.params.sceneId);
  if (!scene || !fs.existsSync(scene.filePath)) {
    return res.status(404).json({ detail: "Scene not found." });
  }
  const force = req.query.force === "1";
  const wantPreview = req.query.preview === "1";
  try {
    const { entry, hit } = await ensureLabEnhanced(scene, { force, isBackground: false });
    res.set({
      ...entry.headers,
      "X-Cache": hit ? "HIT" : "MISS",
      "X-Pipeline-Boot": SERVER_BOOT_VERSION,
      "Cache-Control": "no-store",
    });
    return res.send(wantPreview ? entry.previewBuf : entry.fullBuf);
  } catch (error) {
    console.error(`[lab:${scene.id}] Failed to process scene:`, error);
    return res.status(500).json({ detail: "Could not process sample scene." });
  }
});

app.get("/api/progress/:requestId", (req, res) => {
  const { requestId } = req.params;
  if (!REQUEST_ID_RE.test(requestId)) {
    return res.status(400).json({ detail: "Invalid processing request ID." });
  }
  const progress = readProgress(requestId.toLowerCase());
  if (!progress) {
    return res.status(404).json({ detail: "Processing request not found." });
  }
  return res.set("Cache-Control", "no-store").json(progress);
});

app.post("/api/enhance", (req, res) => {
  const headerRequestId = req.header("X-Request-ID");
  const requestId =
    headerRequestId && REQUEST_ID_RE.test(headerRequestId)
      ? headerRequestId.toLowerCase()
      : crypto.randomBytes(16).toString("hex");

  startProgressRecord(requestId);

  upload.single("file")(req, res, async (uploadErr) => {
    if (uploadErr) {
      updateProgress(requestId, { state: "failed" });
      if (uploadErr.code === "LIMIT_FILE_SIZE") {
        return res
          .status(413)
          .json({ detail: "The image is too large. Choose a file under 50 MB." });
      }
      return res.status(400).json({ detail: "Choose a supported image file." });
    }

    const file = req.file;
    if (!file || !file.buffer || file.buffer.length === 0) {
      updateProgress(requestId, { state: "failed" });
      return res.status(400).json({ detail: "Choose a supported image file." });
    }

    if (file.mimetype && !file.mimetype.toLowerCase().startsWith("image/")) {
      updateProgress(requestId, { state: "failed" });
      return res.status(415).json({ detail: "Choose a supported image file." });
    }

    let rawOptions = {};
    if (req.body?.ultraHdr === "1" || req.body?.ultraHdr === "true") {
      rawOptions.ultraHdr = true;
    }
    if (typeof req.body?.style === "string" && req.body.style.length <= 32) {
      rawOptions.style = req.body.style;
    }
    if (typeof req.body?.adjustments === "string" && req.body.adjustments.length <= 512) {
      try {
        const parsed = JSON.parse(req.body.adjustments);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          rawOptions.adjustments = parsed;
        }
      } catch {
        // Ignore malformed adjustments JSON and safely keep neutral defaults
      }
    }

    try {
      const result = await runInProcessingSlot(
        async () => {
          updateProgress(requestId, { state: "processing" });
          return enhanceImage(
            file.buffer,
            requestId,
            (stage, status, percent = null) => {
              updateProgress(requestId, { stage, status, percent });
            },
            rawOptions,
          );
        },
        { isBackground: false },
      );

      updateProgress(requestId, { state: "completed" });
      res.set({
        ...buildEnhanceHeaders(result, requestId, "MISS"),
        "Cache-Control": "no-store",
      });
      return res.send(result.data);
    } catch (error) {
      updateProgress(requestId, { state: "failed" });
      if (error instanceof UnsupportedImageError) {
        return res.status(415).json({ detail: error.message });
      }
      if (error instanceof ImageTooLargeError) {
        return res.status(413).json({ detail: error.message });
      }
      if (error instanceof ImageProcessingError) {
        console.error(`[${requestId}] Image processing error:`, error);
        return res.status(422).json({ detail: error.message });
      }
      console.error(`[${requestId}] Unexpected image processing failure:`, error);
      return res
        .status(500)
        .json({ detail: "The local service could not process this image." });
    }
  });
});

app.post("/api/enhance-hdr", (req, res) => {
  const headerRequestId = req.header("X-Request-ID");
  const requestId =
    headerRequestId && REQUEST_ID_RE.test(headerRequestId)
      ? headerRequestId.toLowerCase()
      : crypto.randomBytes(16).toString("hex");

  startProgressRecord(requestId);

  uploadHdr.array("files", 5)(req, res, async (uploadErr) => {
    if (uploadErr) {
      updateProgress(requestId, { state: "failed" });
      if (uploadErr.code === "LIMIT_FILE_SIZE") {
        return res.status(413).json({ detail: "One of the bracketed photos exceeds 50 MB." });
      }
      return res.status(400).json({ detail: "Choose 2 to 5 supported image files." });
    }

    const files = Array.isArray(req.files) ? req.files : [];
    if (files.length < 2) {
      updateProgress(requestId, { state: "failed" });
      return res.status(400).json({ detail: "Upload 2 to 5 exposure-bracketed photos to fuse HDR." });
    }

    let rawOptions = { ultraHdr: req.body?.ultraHdr !== "0" };
    if (typeof req.body?.style === "string" && req.body.style.length <= 32) {
      rawOptions.style = req.body.style;
    }
    if (typeof req.body?.adjustments === "string" && req.body.adjustments.length <= 768) {
      try {
        const parsed = JSON.parse(req.body.adjustments);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          rawOptions.adjustments = parsed;
        }
      } catch {
        // Ignore malformed adjustments JSON
      }
    }

    try {
      const result = await runInProcessingSlot(
        async () => {
          updateProgress(requestId, { state: "processing", stage: "exposure", status: "running", percent: 15 });
          const fused = await fuseExposureBrackets(files.map((f) => f.buffer));
          const enhanced = await enhanceImage(
            fused.buffer,
            requestId,
            (stage, status, percent = null) => {
              updateProgress(requestId, { stage, status, percent });
            },
            rawOptions,
          );
          enhanced.hdrFrames = fused.frameCount;
          const deghostTag = fused.deghostPct > 0.2 ? ` · ${fused.deghostPct}% deghosted` : "";
          enhanced.autoSummary = `HDR ${fused.frameCount}-frame MTB aligned${deghostTag} | ${enhanced.autoSummary}`;
          return enhanced;
        },
        { isBackground: false },
      );

      updateProgress(requestId, { state: "completed" });
      res.set({
        ...buildEnhanceHeaders(result, requestId, "MISS"),
        "Cache-Control": "no-store",
      });
      return res.send(result.data);
    } catch (error) {
      updateProgress(requestId, { state: "failed" });
      if (error instanceof UnsupportedImageError) {
        return res.status(415).json({ detail: error.message });
      }
      if (error instanceof ImageTooLargeError) {
        return res.status(413).json({ detail: error.message });
      }
      console.error(`[${requestId}] HDR fusion failure:`, error);
      return res.status(500).json({ detail: "Could not fuse these bracketed exposures." });
    }
  });
});

app.post("/api/direct", (req, res) => {
  upload.single("file")(req, res, async (uploadErr) => {
    if (uploadErr) {
      if (uploadErr.code === "LIMIT_FILE_SIZE") {
        return res
          .status(413)
          .json({ detail: "The image is too large. Choose a file under 50 MB." });
      }
      return res.status(400).json({ detail: "Choose a supported image file." });
    }

    const file = req.file;
    if (!file || !file.buffer || file.buffer.length === 0) {
      return res.status(400).json({ detail: "Choose a supported image file." });
    }
    if (file.mimetype && !file.mimetype.toLowerCase().startsWith("image/")) {
      return res.status(415).json({ detail: "Choose a supported image file." });
    }

    try {
      const recipe = await analyzePhotoWithDirector(file.buffer);
      return res.set("Cache-Control", "no-store").json(recipe);
    } catch (error) {
      if (error instanceof DirectorConfigError) {
        return res.status(503).json({ detail: error.message });
      }
      if (error instanceof DirectorApiError) {
        return res.status(error.status).json({ detail: error.message });
      }
      console.error("[director] Unexpected failure:", error);
      return res.status(500).json({ detail: "AI Director could not analyze this photo." });
    }
  });
});

app.listen(PORT, HOST, () => {
  console.log(`Picture Studio listening on http://${HOST}:${PORT}`);
  // Kick off non-blocking background warmup & precompute for all Live Lab scenes
  setImmediate(() => {
    startBackgroundWarmup().catch((err) => {
      console.error("[warmup] unexpected error:", err);
    });
  });
});
