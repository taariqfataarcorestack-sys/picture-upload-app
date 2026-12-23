import crypto from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import multer from "multer";
import {
  ImageProcessingError,
  ImageTooLargeError,
  MAX_IMAGE_PIXELS,
  UnsupportedImageError,
  enhanceImage,
  getModelAvailability,
  hasSceneModel,
} from "./imageProcessor.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = "0.0.0.0";
const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
const PROGRESS_RETENTION_MS = 1800 * 1000;
const MAX_PROGRESS_RECORDS = 32;
const REQUEST_ID_RE = /^[a-fA-F0-9]{32}$/;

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
let processingChain = Promise.resolve();
function runInProcessingSlot(fn) {
  const next = processingChain.then(fn, fn);
  processingChain = next.catch(() => {});
  return next;
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1,
  },
});

const app = express();
app.disable("x-powered-by");

const FRONTEND_DIR = path.join(__dirname, "..", "frontend");
const OPTICS_LAB_DIR = path.join(FRONTEND_DIR, "optics-lab");
const ASSETS_DIR = path.join(FRONTEND_DIR, "assets");

app.get("/", (_req, res) => {
  res.sendFile(path.join(FRONTEND_DIR, "index.html"));
});

app.get("/frontend.js", (_req, res) => {
  res.type("text/javascript").sendFile(path.join(FRONTEND_DIR, "frontend.js"));
});

app.use("/assets", express.static(ASSETS_DIR));
app.use("/styles", express.static(path.join(FRONTEND_DIR, "styles")));
app.use("/js", express.static(path.join(FRONTEND_DIR, "js")));
app.use("/optics-lab", express.static(OPTICS_LAB_DIR, { index: false }));

app.get(
  ["/optics-lab", "/optics-lab/", "/optics-lab/pipeline", "/optics-lab/routing", "/optics-lab/lab", "/optics-lab/blueprint"],
  (_req, res) => {
    res.sendFile(path.join(OPTICS_LAB_DIR, "index.html"));
  },
);

app.get("/api/health", (_req, res) => {
  res.json({
    status: "ok",
    processing: "on-device",
    models: hasSceneModel() ? "bundled" : "heuristic-fallback",
    stack: getModelAvailability(),
  });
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

    try {
      const result = await runInProcessingSlot(async () => {
        updateProgress(requestId, { state: "processing" });
        return enhanceImage(
          file.buffer,
          requestId,
          (stage, status, percent = null) => {
            updateProgress(requestId, { stage, status, percent });
          },
        );
      });

      updateProgress(requestId, { state: "completed" });
      res.set({
        "Content-Type": "image/jpeg",
        "Cache-Control": "no-store",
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
        "X-Upscale-Decision": result.upscaleDecision,
        "X-Auto-Summary": result.autoSummary,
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

app.listen(PORT, HOST, () => {
  console.log(`Picture Studio listening on http://${HOST}:${PORT}`);
});
