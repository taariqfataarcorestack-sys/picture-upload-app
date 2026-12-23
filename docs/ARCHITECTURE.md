# System Architecture & Data Flows

Picture Studio is a modular, build-step-free, local-first web application split cleanly into three runtime layers: **Frontend (`frontend/`)**, **Backend (`backend/`)**, and **Bundled ML Assets (`models/`)**.

---

## 1. High-level topology

```text
+-------------------------------------------------------------------+
|                        Browser (Zero Build)                       |
|                                                                   |
|  +---------------------------+   +-----------------------------+  |
|  | Picture Studio (/)        |   | Optics Lab (/optics-lab/*)  |  |
|  |  - frontend/index.html    |   |  - index.html + styles.css  |  |
|  |  - frontend/frontend.js   |   |  - app.js (4-view router)   |  |
|  |  - Auto-upload on drop    |   |  - data/pipelineData.js     |  |
|  |  - Progress poller (260ms)|   |  - utils/imagePipeline.js   |  |
|  |  - Split / Side / Dialog  |   |  - utils/blueprintCalc.js   |  |
|  |  - Canvas PNG converter   |   |  - Local canvas pixel math  |  |
|  +-------------+-------------+   +--------------+--------------+  |
|                |                                |                 |
+----------------|--------------------------------|-----------------+
                 | HTTP (POST /api/enhance,       | GET /assets/*
                 |       GET  /api/progress/:id,  | GET /optics-lab/*
                 |       GET  /api/health)        |
                 v                                v
+-------------------------------------------------------------------+
|                   Backend: Node.js + Express 5                    |
|                                                                   |
|  backend/server.js                                                |
|   ├── Static router  -> ../frontend (scoped to optics-lab/assets) |
|   ├── Multer RAM     -> memoryStorage(), 50 MB max, 1 file        |
|   ├── Progress Map   -> TTL 30 min, max 32 records                |
|   └── FIFO Queue     -> runInProcessingSlot() (concurrency = 1)   |
|              │                                                    |
|              v                                                    |
|  backend/imageProcessor.js                                        |
|   ├── Sharp decode   -> EXIF rotate, sRGB, first frame, <= 24 MP  |
|   ├── analyzeScene() -> percentiles, WB, profile, ESRGAN gating   |
|   ├── Stage 1: exposure  (Illuminant-intent WB + Zero-DCE++)      |
|   ├── Stage 2: denoise   (256px tiled LAB chroma-first)           |
|   ├── Stage 3: retinex   (FiveK residual + Local Laplacian LTM)   |
|   ├── Stage 4: masks     (SegFormer + YCbCr skin + edge smooth)   |
|   ├── Stage 5: detail    (Auto Real-ESRGAN 1x/2x or lanczos3)     |
|   ├── Stage 6: finish    (OkLab/AgX + gamut + sharpen + dither)   |
|   └── Sharp encode   -> white alpha composite + 4:4:4 JPEG Q96    |
+-----------------------------+-------------------------------------+
                              | Lazy singleton InferenceSession
                              v (CPU execution provider)
+-------------------------------------------------------------------+
|                    models/ (~16.1 MB on disk)                     |
|  - zero-dce-pp.onnx                 (52 KB,  MIT)                 |
|  - retinexformer.onnx               (6.8 MB, Apache-2.0)          |
|  - segformer_ade20k_quantized.onnx  (4.4 MB, NVIDIA SegFormer)    |
|  - realesr-general-x4v3.onnx        (4.9 MB, BSD-3-Clause)        |
+-------------------------------------------------------------------+
```

---

## 2. Module boundaries & responsibilities

| Layer | Directory | May depend on | Must NOT depend on |
| --- | --- | --- | --- |
| **Studio Frontend** | `frontend/index.html`, `frontend/frontend.js` | HTTP API (`/api/*`), browser Canvas/Blob/Dialog APIs | Node built-ins, `models/`, internal file paths |
| **Optics Lab UI** | `frontend/optics-lab/app.js`, `index.html`, `styles.css` | `data/pipelineData.js`, `utils/*`, `/assets/optics-lab/*` | Backend `/api/enhance` (runs 100% client-side) |
| **Optics Lab Core** | `frontend/optics-lab/utils/imagePipeline.js`, `blueprintCalc.js`, `data/pipelineData.js` | Pure JS ES modules only (zero DOM) | `window`, `document`, `fetch`, Node built-ins |
| **HTTP Server** | `backend/server.js` | Express, Multer, `node:crypto`, `node:path`, `backend/imageProcessor.js` | Direct ONNX tensor code, frontend DOM logic |
| **Imaging Engine** | `backend/imageProcessor.js` | `sharp`, `onnxruntime-node`, `node:fs`, `node:path`, `../models/*` | Express `req`/`res`, Multer, browser APIs |
| **Model Weights** | `models/` | Static ONNX binaries + license files | Executable code |

This strict separation lets:
- Optics Lab pixel math and blueprint calculators run directly in `node --test` with zero browser mocks.
- `imageProcessor.js` remain testable and callable from CLI scripts or other Node services without spinning up HTTP.
- Static serving expose only `frontend/index.html`, `frontend/frontend.js`, `frontend/optics-lab/`, and `frontend/assets/`—never internal READMEs, `backend/`, or `models/`.

---

## 3. End-to-end Picture Studio request flow

```text
User              Browser (frontend.js)          server.js                   imageProcessor.js
 │                         │                         │                              │
 │── drop/pick image ─────▶│                         │                              │
 │                         │── validate MIME type    │                              │
 │                         │── ObjectURL + <img>     │                              │
 │                         │   (read W×H, preview)   │                              │
 │                         │── requestId = 32-hex    │                              │
 │                         │                         │                              │
 │                         ├── POST /api/enhance ───▶│                              │
 │                         │   (X-Request-ID + file) │── startProgressRecord()      │
 │                         │                         │   state = "queued"           │
 │                         │                         │── multer.single("file")      │
 │                         │                         │   (RAM buffer, <= 50 MB)     │
 │                         │                         │── enqueue processingSlot ───▶│
 │                         │                         │   state = "processing"       │
 │                         ├── GET /api/progress/:id ▶                              │
 │                         │◀── 200 { steps[...] } ──│   (polled every 260 ms)      │
 │                         │   (updates 6-stage UI)  │◀── progressCallback(...) ────│
 │                         │                         │    1. exposure               │
 │                         │                         │    2. denoise                │
 │                         │                         │    3. retinex                │
 │                         │                         │    4. masks                  │
 │                         │                         │    5. detail                 │
 │                         │                         │    6. finish                 │
 │                         │                         │                              │
 │                         │                         │◀── { data: jpegBuf, meta } ──│
 │                         │                         │── state = "completed"        │
 │                         │◀── 200 image/jpeg ──────│                              │
 │                         │    + X-* headers        │                              │
 │                         │── finalize progress poll│                              │
 │                         │── Blob -> Canvas -> PNG │                              │
 │                         │── populate slider/side/ │                              │
 │                         │   final/lightbox/links  │                              │
 │◀── wipe reveal + ready ─│                         │                              │
```

### Key behavioral invariants

1. **Zero manual parameters**: `POST /api/enhance` receives only `file`. Scene classification, strength, white balance intent, tone curve, sharpening suppression, and Real-ESRGAN gating are all computed deterministically from the image pixels.
2. **Stale-selection immunity**: `selectionVersion` increments on every file selection. If a user drops photo B while photo A is decoding or converting to PNG, photo A's callbacks exit immediately and revoke their ObjectURLs.
3. **Header ASCII safety**: all custom headers (`X-Scene-Profile`, `X-Profile-Label`, `X-Upscale-Decision`, `X-Auto-Summary`) use pure ASCII characters so proxies, `curl`, and browsers decode them identically without ISO-8859-1 replacement characters.

---

## 4. Concurrency, performance & memory model

### Why a single-slot queue?
A 24 MP photo decoded to `Float32Array` RGB uses `24e6 * 3 * 4 ≈ 288 MB`, plus CIE LAB (`~288 MB`) and masks (`~96 MB` per mask), plus ONNX Runtime CPU tensors. Running two 24 MP jobs concurrently could OOM a small container.

`runInProcessingSlot()` in `backend/server.js` enforces **concurrency = 1**:
- Requests execute strictly FIFO.
- Waiting clients immediately receive valid `state: "queued"` snapshots from `/api/progress/:requestId`.
- If a job throws, `processingChain` catches on the internal link so subsequent jobs continue unimpeded.

### Event-loop responsiveness
CPU-bound tile loops in `denoiseChromaFirst()` and `runDetailRestoreStage()` call `yieldEventLoop()` (`setImmediate`) periodically between tiles. That keeps `/api/health` and `/api/progress/:requestId` polling snappy even while heavy neural inference runs on the same Node.js thread.

### Bounded working resolutions
- `Zero-DCE++` and `Retinexformer`: run at an aspect-preserving working size with longest side capped at `384px` (multiple of 16), then transfer their **low-frequency residual (`output - input`)** back to the full native resolution via cubic interpolation so native sharpness is never blurred.
- `SegFormer ADE20K`: runs at `512×512` and upsamples soft masks with joint luminance-edge-guided smoothing (`edgeGuidedMaskSmooth()`).
- `Real-ESRGAN General v3`: caps working longest side at `960px` (`ESR_MAX_WORKING_SIDE`), runs `192×192` overlapping tiles (`16px` overlap) for `4x` super-resolution, then resamples down/across to the exact target (`1x` or `2x`, max `3840px` long side and `<= 24 MP`).

---

## 5. Optics Lab client-side data flow

Optics Lab shares zero runtime processing with `/api/enhance`. All four views run instantaneously in the browser:

```text
frontend/optics-lab/data/pipelineData.js
  (4 phases, 14 stages, 7 mode routes, 11 upgrades, 3 sample scenes)
        │
        ├──▶ Pipeline Flow view  ──▶ latency bar chart SVG + stage inspector
        ├──▶ Mode Routing view   ──▶ 14×7 status matrix + latency compare SVG
        ├──▶ Live Pixel Lab view ──▶ loads /assets/optics-lab/*.jpg onto offscreen canvas
        │                            └──▶ utils/imagePipeline.js (pure Uint8ClampedArray)
        │                                 ├──▶ split-compare canvas composite
        │                                 └──▶ luminance histogram SVG + metrics
        └──▶ Blueprint view      ──▶ utils/blueprintCalc.js (0.84 scaling curve)
                                     ├──▶ 6-axis radar chart SVG (illustrative indices)
                                     └──▶ Export Modal (JSON / Markdown download & copy)
```

---

## 6. Security & privacy boundaries

- **Zero persistence**: uploads live solely in `multer.memoryStorage()` buffers and are never written to disk, logs, or external APIs.
- **Strict input validation**:
  - Client checks MIME allowlist (`image/jpeg`, `image/png`, `image/gif`, `image/webp`).
  - Server enforces Multer `fileSize <= 50 MB`, `files: 1`, and MIME prefix `image/*`.
  - Sharp verifies real binary container format against `SUPPORTED_FORMATS` and rejects images exceeding `24,000,000` pixels before allocating float arrays.
  - Request IDs are strictly validated against `/^[a-fA-F0-9]{32}$/`.
- **Minimal attack surface**:
  - `x-powered-by` disabled.
  - `express.static` scoped strictly to `frontend/optics-lab` and `frontend/assets`; `backend/`, `models/`, and markdown docs are unreachable over HTTP.
  - `Cache-Control: no-store` on enhanced photo payloads and progress snapshots.
  - No `eval`, no external API keys, no runtime weight downloads, and zero user-supplied shell/file paths.

---

## 7. Key design decisions & trade-offs

| Decision | Why chosen | Trade-off |
| --- | --- | --- |
| **Plain ES modules (no Vite/bundler)** | Instant startup, zero build failures, direct debugging, matches original repo stack. | Manual DOM manipulation in `frontend.js` and `app.js` instead of reactive JSX. |
| **Residual neural transfer** | Lets compact `384px` models run quickly on CPU while keeping 100% of native high-res texture. | Cannot synthesize sub-pixel detail outside Stage 5 (`Real-ESRGAN`). |
| **Autonomous zero-option UI** | Prevents bad slider combinations and ensures consistent computational photography output. | Power users cannot manually override WB warmth, strength, or `2x` gating. |
| **Single-slot FIFO queue** | Predictable peak RAM on CPU containers with 24 MP safety ceiling. | Concurrent uploads wait sequentially instead of running in parallel. |
| **HTTP polling (260 ms)** | Works through any proxy/iFrame without WebSocket upgrade issues or sticky sessions. | Slight polling overhead during active jobs (typically < 15 s). |
| **4:4:4 MozJPEG Q96 export** | Eliminates 4:2:0 color bleeding on neon signs, reds, and fine foliage edges while keeping file sizes practical. | Larger files than standard 4:2:0 Q85 JPEGs. |
| **Pure ASCII custom headers** | Avoids Latin-1/UTF-8 mojibake across Node, browsers, proxies, and CLI tools. | Uses `x` and `|` instead of typographic `×` and `·` on the wire. |
