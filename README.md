# Picture Studio

Picture Studio is a self-contained Node.js + Express computational photography web app that enhances uploaded photos **automatically** using a **100% local, zero-cloud, six-stage neural and optical pipeline** (~16.1 MB of bundled ONNX weights), paired with **Optics Lab**—an interactive engineering explorer dissecting the iPhone camera pipeline and its alternatives.

There are **zero manual enhancement sliders or resolution presets** in the Studio UI. Drop a photo and the backend diagnoses its lighting, warmth, dynamic range, noise floor, semantic regions, and optical sharpness, then executes the right combination of neural models and computational photography math in memory.

---

## Highlights

- **Autonomous darkroom enhancer (`/`)**
  - Drag-and-drop or pick a photo and processing begins immediately.
  - Real-time 6-stage progress polling (`GET /api/progress/:requestId`).
  - Automatic scene diagnosis (`Backlit Portrait`, `Landscape & Foliage`, `Night Neon`, `Low-Light Scene`, `High-Contrast HDR`, `Vivid Color Scene`, `Bright Daylight`, or `Balanced Daylight`).
  - Automatic **Real-ESRGAN General v3** gating (`2x` restoration on low-res inputs, `1x` detail recovery on soft inputs, or native optical preservation).
  - Interactive **Split Slider** with smooth reveal sweep, **Side-by-Side** compare, standalone final showcase, and full-screen Original/Enhanced lightbox.
  - Dual download exports: server-encoded **4:4:4 JPEG (quality 96)** and client-side lossless **PNG** conversion.
- **Integrated Optics Lab (`/optics-lab/*`)**
  - **Pipeline Flow**: 4 phases and 14 stages of the modern computational camera pipeline with latency breakdowns and trade-offs.
  - **Mode Routing**: matrix comparing how 7 capture modes (`24MP Standard`, `48MP HEIF Max`, `ProRAW`, `Night Mode`, `Portrait`, `Single-Shot RAW`, `Next-Gen Custom`) execute or bypass each stage.
  - **Live Pixel Lab**: real-time browser-side pixel-math simulator running on 3 bundled 4:3 editorial test scenes (`backlit-portrait.jpg`, `limestone-courtyard.jpg`, `rain-street.jpg`) with live split compare and luminance histograms.
  - **Architecture Blueprint**: interactive upgrade selector (11 upgrades across 4 categories) computing relative engineering indices and exporting **JSON** or **Markdown** specs.
- **Strict local privacy**: uploaded photos stay strictly in RAM (`multer.memoryStorage()`), are never written to disk, and are never transmitted to any external API.

---

## Download Android APK

Picture Studio ships as both a **web browser app** and a **standalone Android APK** (`PictureStudio.apk`) powered by Capacitor 8 and an on-device six-stage computational photography pipeline.

- **GitHub Releases (Latest)**: [`Download PictureStudio.apk`](https://github.com/taariqfataarcorestack-sys/picture-upload-app/releases/latest/download/PictureStudio.apk)
- **Local server download**: When running this server locally, open <http://localhost:3000/download/PictureStudio.apk> (or tap **Download Android APK** in the web app footer).
- **Works standalone & offline**: The APK bundles the full Picture Studio UI, Optics Lab (all 4 views + sample scenes), a pure-JS 6-stage on-device photo enhancer, and native Android `MediaStore` saving to **Pictures/Picture Studio**.
- **Automated CI builds**: `.github/workflows/build-android-apk.yml` builds and publishes `PictureStudio.apk` on pushes to `main` (and via manual `workflow_dispatch`) using Node.js 22, Java 21 (Temurin), and Android SDK 36.

To install on Android: download `PictureStudio.apk`, open it on your phone, allow **Install unknown apps** if prompted, and launch **Picture Studio**.

---

## Quick start

Requires **Node.js 20+** (native bindings for `sharp` and `onnxruntime-node` install via `npm install`).

```bash
# 1. Install dependencies
npm install

# 2. Validate syntax across backend, frontend, and Optics Lab modules
npm run build

# 3. Run unit tests (Optics Lab dataset integrity, pixel math, blueprint calculator)
npm test

# 4. Start the server
npm start
```

Open <http://localhost:3000> (or set `PORT=8080 npm start`).

Quick health check:

```bash
curl -s http://localhost:3000/api/health
```

### Scripts

| Script | Command | Purpose |
| --- | --- | --- |
| `npm run dev` | `node backend/server.js` | Starts the Express 5 server on `0.0.0.0:${PORT:-3000}`. |
| `npm start` | `node backend/server.js` | Same production entry point. |
| `npm run build` | `node --check ...` | Syntax-validates all backend, frontend, and Optics Lab JS modules. |
| `npm run lint` | `node --check ...` | Runs the same JS syntax validation check. |
| `npm test` | `node --test frontend/optics-lab/utils/pipeline.test.js` | Runs the Node built-in test suite (8 tests across 3 suites). |

### Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `3000` | TCP port the HTTP server binds to on `0.0.0.0`. |

---

## Project structure

```text
.
├── backend/                          # Node.js + Express 5 API & computational pipeline
│   ├── README.md                     # Deep-dive backend documentation
│   ├── server.js                     # HTTP server, single-slot queue, progress store, static routes
│   └── imageProcessor.js             # Autonomous scene diagnosis & 6-stage ONNX/optical pipeline
├── frontend/                         # Browser UIs, client controllers, Optics Lab & assets
│   ├── README.md                     # Deep-dive frontend documentation
│   ├── index.html                    # Picture Studio UI & Obsidian Darkroom styles
│   ├── frontend.js                   # Auto-upload flow, progress polling, compare & download logic
│   ├── optics-lab/                   # Integrated 4-view computational photography explorer
│   │   ├── index.html                # Optics Lab shell & export modal
│   │   ├── styles.css                # Darkroom styles unified with Picture Studio
│   │   ├── app.js                    # SPA router, 4 views, canvas renderer & SVG charts
│   │   ├── data/
│   │   │   └── pipelineData.js       # 4 phases, 14 stages, 7 mode routes, 11 upgrades, 3 scenes
│   │   └── utils/
│   │       ├── imagePipeline.js      # Pure DOM-free pixel math simulator
│   │       ├── blueprintCalc.js      # Score scaling, radar axes, JSON/Markdown exporters
│   │       └── pipeline.test.js      # Automated unit tests (node:test)
│   └── assets/
│       └── optics-lab/               # Bundled 4:3 editorial sample scenes
│           ├── backlit-portrait.jpg
│           ├── limestone-courtyard.jpg
│           └── rain-street.jpg
├── models/                           # Bundled local ONNX weights (~16.1 MB) & licenses
│   ├── README.md                     # Model inventory, SHA-256 hashes & license restrictions
│   ├── zero-dce-pp.onnx              # 52 KB (MIT) — low-light curve recovery
│   ├── retinexformer.onnx            # 6.8 MB (Apache-2.0) — FiveK illumination/color retouch
│   ├── segformer_ade20k_quantized.onnx # 4.4 MB (NVIDIA SegFormer) — sky/person/foliage masks
│   ├── realesr-general-x4v3.onnx     # 4.9 MB (BSD-3-Clause) — tiled detail/2x restoration
│   ├── APACHE-2.0_LICENSE.txt
│   ├── MIT_LICENSE.txt
│   └── SEGFORMER_LICENSE.txt
├── docs/                             # Comprehensive technical documentation
│   ├── README.md                     # Documentation index & reading guide
│   ├── ARCHITECTURE.md               # System topology, request flows, concurrency & design decisions
│   ├── API.md                        # HTTP API contract, headers, progress schema & error matrix
│   └── PIPELINE.md                   # Exact math, thresholds, gating rules & color science
├── metadata.json                     # App name and description
├── package.json                      # Dependencies and npm scripts
└── README.md                         # This file
```

---

## Limits & privacy

| Constraint | Limit | Where enforced |
| --- | --- | --- |
| Supported image types | JPEG, PNG, GIF (first frame), WebP | Client (`frontend.js`), MIME check (`server.js`), decoder check (`imageProcessor.js`) |
| Max upload size | **50 MB** | Multer `limits.fileSize` in `backend/server.js` |
| Max decoded resolution | **24,000,000 px** (24 MP) | `MAX_IMAGE_PIXELS` in `backend/imageProcessor.js` (Sharp + output cap) |
| Max `2x` output long side | **3,840 px** | `MAX_4K_SIDE` in `backend/imageProcessor.js` |
| Concurrent image jobs | **1** (FIFO queue) | `runInProcessingSlot()` in `backend/server.js` |
| Progress retention | **30 min / max 32 records** | `pruneProgressRecords()` in `backend/server.js` |
| Alpha transparency | Composited onto white `#FFFFFF` | Stage 6 export in `backend/imageProcessor.js` |
| Disk / cloud persistence | **None** (100% in-memory) | Both `backend/` and `frontend/` |

---

## Documentation

- **[Documentation Index](docs/README.md)**
- **[System Architecture & Data Flows](docs/ARCHITECTURE.md)**
- **[HTTP API Reference](docs/API.md)**
- **[Autonomous Enhancement Pipeline Specification](docs/PIPELINE.md)**
- **[Backend Guide (`backend/`)](backend/README.md)**
- **[Frontend Guide (`frontend/`)](frontend/README.md)**
- **[Bundled ONNX Models & Licenses (`models/`)](models/README.md)**

---

## Model licensing notice

The bundled `models/segformer_ade20k_quantized.onnx` weights derive from NVIDIA SegFormer. Per `models/SEGFORMER_LICENSE.txt`, use is restricted to **non-commercial research or evaluation** unless separate authorization is obtained from NVIDIA. See [`models/README.md`](models/README.md) for SHA-256 checksums, source repositories, and full licensing terms.
