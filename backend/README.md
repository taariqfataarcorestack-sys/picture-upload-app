# Backend (`backend/`)

The backend is a pure ES-module **Node.js + Express 5** service responsible for:
1. Serving the **Picture Studio** UI (`/`), **Optics Lab** SPA (`/optics-lab/*`), and static sample assets (`/assets/*`).
2. Accepting single-image uploads strictly **in memory** with strict format, size, and pixel ceilings.
3. Serializing CPU-intensive neural enhancement jobs through a single-slot FIFO queue to bound peak RAM.
4. Tracking and exposing real-time per-stage progress over HTTP.
5. Executing the **autonomous 6-stage computational photography pipeline** using `sharp` and `onnxruntime-node`.

---

## Directory contents

| File | Responsibility |
| --- | --- |
| `server.js` | Express 5 HTTP server, static file routing, Multer memory uploads, request correlation IDs, FIFO processing queue, progress state machine, response headers, and structured error mapping. |
| `imageProcessor.js` | Image decode/validation, `analyzeScene()` autonomous diagnostics, ONNX session loader with singleton caching, all 6 pipeline stages, CIE LAB / OkLab color science, mask smoothing, sharpening, micro-grain, dithering, and `4:4:4` MozJPEG encoding. |

External dependency directory used by the backend:
- `../models/*.onnx` — read locally on first demand via `path.join(__dirname, "..", "models")`.
- `../frontend/*` — served statically without exposing `frontend/README.md`.

---

## Server architecture (`server.js`)

### Configuration constants

| Constant | Value | Purpose |
| --- | --- | --- |
| `PORT` | `Number(process.env.PORT) \|\| 3000` | Listening port. |
| `HOST` | `"0.0.0.0"` | Bind address (container/iFrame compatible). |
| `MAX_UPLOAD_BYTES` | `50 * 1024 * 1024` (50 MB) | Multer hard upload limit. |
| `PROGRESS_RETENTION_MS` | `1800 * 1000` (30 min) | TTL before completed/old progress records are evicted. |
| `MAX_PROGRESS_RECORDS` | `32` | Hard cap on in-memory progress map size (oldest evicted first). |
| `REQUEST_ID_RE` | `/^[a-fA-F0-9]{32}$/` | Strict validation pattern for `X-Request-ID` and `:requestId`. |

### Route map

```text
GET  /                      -> ../frontend/index.html
GET  /frontend.js           -> ../frontend/frontend.js (text/javascript)
USE  /assets                -> express.static(../frontend/assets)
USE  /optics-lab            -> express.static(../frontend/optics-lab, { index: false })
GET  /optics-lab            -> ../frontend/optics-lab/index.html
GET  /optics-lab/           -> ../frontend/optics-lab/index.html
GET  /optics-lab/pipeline   -> ../frontend/optics-lab/index.html
GET  /optics-lab/routing    -> ../frontend/optics-lab/index.html
GET  /optics-lab/lab        -> ../frontend/optics-lab/index.html
GET  /optics-lab/blueprint  -> ../frontend/optics-lab/index.html
GET  /api/health            -> JSON readiness & model availability flags
GET  /api/progress/:id      -> JSON 6-stage progress snapshot (Cache-Control: no-store)
POST /api/enhance           -> multipart/form-data (`file`) -> image/jpeg + X-* metadata headers
```

> **Static boundary note**: `express.static` is intentionally scoped to `frontend/assets` and `frontend/optics-lab` rather than all of `frontend/`. That guarantees `frontend/README.md` is not exposed over HTTP, and `{ index: false }` lets Express handle clean SPA routing across all `/optics-lab/*` views.

### Single-slot processing queue

ONNX Runtime inference and large float32 image buffers can spike memory if multiple photos run simultaneously. `server.js` chains every job onto a single promise tail:

```js
let processingChain = Promise.resolve();
function runInProcessingSlot(fn) {
  const next = processingChain.then(fn, fn);
  processingChain = next.catch(() => {});
  return next;
}
```

- While job #1 is running, job #2 remains in `state: "queued"` inside `progressRecords`.
- Swallowing rejections on the internal chain tail (`next.catch(() => {})`) ensures a failed photo never poisons or halts future requests, while the caller still receives the real rejected promise and HTTP error code.

### Progress record lifecycle

```text
POST /api/enhance arrives
  └─▶ startProgressRecord(requestId)  [state = "queued", all 6 steps "pending" at 0%]
        └─▶ upload error / empty / bad MIME  ──▶ state = "failed"
        └─▶ enters runInProcessingSlot()     ──▶ state = "processing"
              └─▶ progressCallback(stage, status, percent)
                    updates step status ("running" | "done" | "error") & clamps percent [0, 100]
              └─▶ success                    ──▶ state = "completed"
              └─▶ exception                  ──▶ state = "failed"
```

Records are pruned on every new upload (`pruneProgressRecords()`):
1. Any entry older than `30 minutes` is removed.
2. If more than `32` entries exist, the entry with the smallest `updatedAt` is evicted until `size <= 32`.

### Security & HTTP hardening

- `app.disable("x-powered-by")` removes the Express fingerprint header.
- `X-Request-ID` is accepted only if it matches 32 hex chars; otherwise a fresh `crypto.randomBytes(16).toString("hex")` ID is generated.
- Non-ASCII characters are excluded from all custom response headers (`X-Upscale-Decision`, `X-Auto-Summary`, `X-Profile-Label`) so values serialize cleanly across ISO-8859-1 / UTF-8 HTTP boundaries without garbling (`x` and `|` instead of `×` and `·`).
- `Cache-Control: no-store` is set on `/api/progress/:requestId` and `/api/enhance` responses.
- Upload buffers live strictly in RAM (`multer.memoryStorage()`) and are garbage-collected after the response finishes.

---

## Image processing engine (`imageProcessor.js`)

### Public exports

| Export | Type | Description |
| --- | --- | --- |
| `MAX_IMAGE_PIXELS` | `number` (`24_000_000`) | Hard pixel ceiling enforced on both decoded input and computed output dimensions. |
| `getModelAvailability()` | `() => { zeroDce, retinexformer, segformer, realEsrgan }` | Checks on-disk presence of each `.onnx` file under `../models/`. |
| `hasSceneModel()` | `() => boolean` | Returns `true` if `segformer_ade20k_quantized.onnx` exists. |
| `enhanceImage(imageBytes, requestId?, progressCallback?)` | `async Function` | Main autonomous enhancement entry point; returns `{ data, width, height, origWidth, origHeight, outputScale, meanAbsChange, changedPixelsPercent, strength, detailBoostApplied, sceneProfile, profileLabel, upscaleDecision, autoSummary }`. |

### Error classes & HTTP status mapping

| Error class | HTTP status | Trigger |
| --- | --- | --- |
| `UnsupportedImageError` | `415` | Sharp cannot decode the buffer or format is not in `{ jpeg, png, gif, webp }`. |
| `ImageTooLargeError` | `413` | Decoded `width * height > 24_000_000` (checked before allocating float buffers). |
| `ImageProcessingError` | `422` | Sharp raw output returned an unexpected byte length / channel count. |
| Unexpected `Error` | `500` | Unhandled runtime error (logged with `[requestId]`). |

### Internal module map

`imageProcessor.js` is organized sequentially from foundational utilities down to orchestration:

1. **Constants & lookup tables** (`TILE_SIZE = 256`, `TILE_OVERLAP = 32`, `ESR_TILE_SIZE = 192`, `ESR_TILE_OVERLAP = 16`, `ESR_MAX_WORKING_SIDE = 960`, `MAX_4K_SIDE = 3840`, `RETINEX_BORDER_PAD = 8`, `BAYER_8X8` ordered dither matrix).
2. **ONNX session singleton cache** (`loadSession(modelPath)`): memoizes `Promise<ort.InferenceSession>` in a `Map` using `executionProviders: ["cpu"]` and `graphOptimizationLevel: "all"`. Failed loads delete their map entry so future calls can retry.
3. **Color-space & math helpers**:
   - `smoothstep`, `clamp01`, `clamp`
   - `srgbToLinearScalar`, `linearToSrgbScalar`
   - `fLab`, `fLabInv`, `labToLinearRgbInto`, `rgbFloatToLab`, `labToRgbFloat`, `labInSrgbGamut`
   - `rgbFloatToBytes`, `yieldEventLoop` (keeps Express responsive during tiled CPU loops)
4. **Generic neural inference helpers**:
   - `runRgbNetResized()` — aspect-preserving resize aligned to a multiple of `align` (e.g. `16`), optional mirror padding (`padPx`) to eliminate transformer border fringes, NCHW `float32` tensor conversion, ONNX inference, border crop-back.
   - `applyResidualAtFullRes()` — computes low-frequency `output - input` residual, resamples via Sharp cubic interpolation to full native resolution, optionally anchors global positive exposure lift (`anchorExposure`) and damps high-saturation boosts (`protectSaturated`).
5. **Scene diagnosis** (`analyzeScene`): computes luminance percentiles (`p02`, `p10`, `p25`, `p50`, `p75`, `p90`, `p98`), dynamic range, `meanChroma`, `warmBias`, `neonPct`, `clippedPct`, `crushedPct`, subsampled gradient sharpness (`avgGrad`), flat-region Laplacian noise floor (`noiseLevel`), **illuminant-intent WB gains**, automatic `sceneProfile`, `autoStrength`, and **Real-ESRGAN gating** (`autoOutputScale`, `autoDetailBoost`).
6. **Stage implementations**:
   - Stage 1 (`runLowLightStage`): applies WB gains and strictly gates `zero-dce-pp.onnx` to underexposed scenes (`lowLightNeed > 0.05`).
   - Stage 2 (`denoiseChromaFirst`): overlapped `256×256` tiled CIE LAB chroma-first denoising with smooth cosine-blended tile weights (`buildTileWeights`).
   - Stage 3 (`runRetinexformerStage` + `applyLocalLaplacianToneMap`): FiveK neural retouch residual with exposure anchoring, followed by multi-scale monotonic Local Laplacian-style tone mapping with gradient-reversal clamping (`[-0.095, 0.095]`) and filmic highlight shoulder.
   - Stage 4 (`buildSceneAndSkinMasks` + `edgeGuidedMaskSmooth` + `computeSkinColorMask`): SegFormer ADE20K `512×512` segmentation extracting **sky** (`class 2`), **person** (`class 12`), and **foliage** (`classes 4, 9, 17, 66, 72`), combined with YCbCr skin probabilities and joint luminance-edge-guided smoothing to prevent haloing on hair/roof edges. Also detects `backlit_portrait` and `architecture_foliage` profile overrides.
   - Stage 5 (`computeTargetDimensions` + `runDetailRestoreStage`): autonomous `Real-ESRGAN General v3` tiled `4x` super-resolution (working side capped at `960px`, tiles `192×192`, overlap `16px`) resampled via `lanczos3` onto target `1x` or `2x` dimensions and blended with skin attenuation.
   - Stage 6 (`deterministicMicroGrain` + `finishLabAndDither`): Björn Ottosson **OkLab / AgX** highlight desaturation (`okL > 0.66`), sky/skin/foliage-safe LAB vibrance with 5-step binary-search **sRGB gamut guard**, overshoot-clamped Sobel-masked sharpening (when Real-ESRGAN didn't run), calibrated monochrome grain floor, and `8×8` Bayer ordered dithering.
7. **Orchestrator** (`enhanceImage`): decodes EXIF-rotated sRGB first frame, enforces pixel ceiling, runs Stages 1–6 while reporting percentages, composites alpha over `#FFFFFF`, encodes MozJPEG (`quality: 96, chromaSubsampling: "4:4:4", optimizeCoding: true`), and calculates diff metrics (`meanAbsChange`, `changedPixelsPercent`).

### Graceful ONNX fallback behavior

Every single ONNX model is optional at runtime; the server logs a `[requestId]` warning and degrades cleanly if a file is missing or fails inference:

| Model missing / error | Fallback behavior |
| --- | --- |
| `zero-dce-pp.onnx` | White balance still runs; Stage 1 skips neural curve lift. |
| `retinexformer.onnx` | Stage 3 skips FiveK residual; `applyLocalLaplacianToneMap()` still runs. |
| `segformer_ade20k_quantized.onnx` | `/api/health` reports `models: "heuristic-fallback"`; sky/person/foliage masks fall back to heuristic/empty + YCbCr skin color mask. |
| `realesr-general-x4v3.onnx` | Stage 5 falls back cleanly to Sharp `lanczos3` resampling at target dimensions (`detailBoostApplied = false`). |

---

## Extending the backend

- **Adding a new API endpoint**: register it inside `backend/server.js` above `app.listen()`. Follow the existing JSON error shape (`{ detail: "..." }`).
- **Adjusting scene classification or auto-strength**: edit the thresholds inside `analyzeScene()` in `backend/imageProcessor.js` (lines ~499–534). Keep `profileLabel`, `upscaleDecision`, and `autoSummary` strictly ASCII for safe HTTP headers.
- **Tuning color/sharpness**: Stage 6 parameters live together in `finishLabAndDither()`.
- **Always validate after changes**:
  ```bash
  npm run build && npm test
  ```
