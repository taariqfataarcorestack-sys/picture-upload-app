# Frontend (`frontend/`)

The frontend requires **zero build step** (native browser ES modules + hand-crafted CSS) and houses two tightly integrated darkroom experiences sharing the exact same **Obsidian Darkroom** design tokens, ambient optical orbs, and topbar navigation:

1. **Picture Studio (`/`)** — zero-option autonomous photo enhancer.
2. **Optics Lab (`/optics-lab/*`)** — 4-view interactive engineering explorer and live browser-side pixel-math simulator.

---

## Directory contents

```text
frontend/
├── README.md                          # This guide
├── index.html                         # Picture Studio markup & darkroom CSS
├── frontend.js                        # Picture Studio controller (auto-upload, poll, compare, export)
├── optics-lab/
│   ├── index.html                     # Optics Lab shell, topbar & Export modal
│   ├── styles.css                     # Unified darkroom design system for Optics Lab
│   ├── app.js                         # 4-view client router, canvas renderer, SVG charts & modal
│   ├── data/
│   │   └── pipelineData.js            # Canonical dataset: 4 phases, 14 stages, 7 routes, 11 upgrades, 3 scenes
│   └── utils/
│       ├── imagePipeline.js           # Pure DOM-free Uint8ClampedArray pixel-math simulator
│       ├── blueprintCalc.js           # Engineering index scaling & JSON/Markdown spec exporters
│       └── pipeline.test.js           # node:test automated test suite (8 tests)
└── assets/
    └── optics-lab/                    # Bundled 4:3 editorial test scenes served at /assets/optics-lab/*
        ├── backlit-portrait.jpg       # Backlit skin/hair halo & warmth drift test
        ├── limestone-courtyard.jpg    # Foliage oil-painting, roofline halo & sky cyan test
        └── rain-street.jpg            # Low-light neon core skew & shadow smear test
```

> **Serving boundary**: Express serves `index.html` at `/`, `frontend.js` at `/frontend.js`, `frontend/optics-lab` at `/optics-lab`, and `frontend/assets` at `/assets`. `frontend/README.md` is intentionally not exposed over HTTP.

---

## Shared visual design system

Both Studio and Optics Lab share the same darkroom palette and typography:

| Token | Value | Role |
| --- | --- | --- |
| `--bg` | `#0A0B0E` | Primary darkroom canvas. |
| `--surface` | `#12141A` | Primary card and workspace surface. |
| `--surface-elevated` | `#171A22` | Modals, elevated headers, active states. |
| `--line` / `--line-strong` | `rgba(255,255,255,0.08)` / `0.16` | Hairline structural borders. |
| `--ink` / `--ink-muted` / `--ink-soft` | `#F4F5F7` / `#9398A8` / `#6C7283` | Text hierarchy. |
| `--amber` / `--amber-hover` | `#E8B84B` / `#F2C762` | Primary darkroom safelight accent. |
| `--emerald` / `--danger` | `#4AC996` / `#F06A78` | Success / error states. |
| Display font | `Bricolage Grotesque` | Headings and wordmark. |
| Editorial accent | `Fraunces` (italic) | Hero optical emphasis. |
| Body font | `DM Sans` | Controls, summaries, prose. |
| Mono font | `JetBrains Mono` | Metrics, technical formats, bit depths, JSON exports. |

### Shared navigation contract

Every page uses the same single-row sticky topbar (`68px`):
- **Left**: `Picture Studio` wordmark linking back to `/`.
- **Center**: navigation tabs (`Studio`, `Pipeline`, `Routing`, `Live Lab`, `Blueprint`) with an active indicator.
- **Right**: context action (`Upload photo` on Studio; `Export Spec` on Optics Lab).
- Mobile viewports receive a synchronized horizontal tab strip so all routes remain reachable without clutter.

---

## 1. Picture Studio (`index.html` + `frontend.js`)

### Zero-option autonomous UX

Unlike traditional photo editors, Picture Studio exposes **no strength sliders, no resolution pickers, and no manual Enhance button**. Dropping or picking a supported photo immediately runs the backend's scene-adaptive 6-stage pipeline and scrolls smoothly into the reveal showcase once complete.

### User flow & state machine

```text
Idle (heroSplit visible, preview hidden, comparison hidden)
  │
  ▼ drop / pick file (JPEG, PNG, GIF, or WebP)
showImage(file)
  ├── Validate MIME type in supportedTypes
  ├── Increment selectionVersion (guards against stale async races)
  ├── Decode via ObjectURL + <img> to read naturalWidth/Height
  ├── Revoke prior ObjectURLs & reset 6-stage tracker
  ├── Hide heroSplit, show preview stage
  └── Auto-call applyEnhancement({ scrollToResult: true })
        │
        ▼ parallel async execution
        ├── Generate 32-hex crypto requestId
        ├── Start monitorProgress(requestId) polling GET /api/progress/:id every 260 ms
        ├── POST /api/enhance (FormData: `file`, Header: `X-Request-ID`)
        ├── Validate Content-Type: image/jpeg
        ├── Read X-Auto-Summary, dimensions, scale & pixel-diff headers
        ├── Create JPEG ObjectURL + convert Blob -> Canvas -> PNG ObjectURL
        ├── Populate split slider, side-by-side grid, final showcase & download links
        ├── Reveal comparison section & run eased 950 ms wipe sweep (skipped if prefers-reduced-motion)
        └── Cleanup temporary ObjectURLs & release isProcessing lock
```

### Interactive controls retained

- **Comparison mode toggle**: `Slider` (clip-path reveal with keyboard-accessible `<input type="range">`) vs. `Side by side`.
- **Full-screen lightbox (`<dialog>`)**: inspect original or enhanced photo at full viewport with backdrop click/Escape close and `Original`/`Enhanced` toggle.
- **Dual export downloads**:
  - `Download JPEG` — direct server output (`4:4:4`, quality 96).
  - `Download PNG` — browser-side `<canvas>` lossless conversion from the enhanced JPEG blob.
- **Photo replacement**: `Change photo`, `Enhance another`, header `Upload photo`, or dropping another image directly onto the stage frame.

### Memory & race-condition safety

- `selectionVersion` integer token is captured on every load and checked after `img.onload`, `response.blob()`, and `createPngBlob()` so rapid file switching never displays stale imagery.
- All ObjectURLs are explicitly revoked on clear, replacement, and `beforeunload` (`revokeEnhancedUrls()` and `currentImageUrl`).
- Temporary URLs created during an aborted/errored run are tracked in `temporaryUrls[]` and revoked inside `finally`.
- PNG export canvas is reset to `1×1` and `bitmap.close()` is called immediately in `finally` to release GPU/RAM backing stores.

---

## 2. Optics Lab (`optics-lab/`)

Optics Lab is an ES-module single-page application using History API routing across four views:

| Route | Renderer | What it shows |
| --- | --- | --- |
| `/optics-lab/pipeline` | `renderPipelineFlowView()` | Interactive 14-stage map across 4 hardware phases (`Capture & ZSL`, `Raw ISP & Photonic Engine`, `Demosaic/Fusion/Semantic`, `Tone/Styles/Container`), stage inspector, latency bar chart SVG, trade-offs, and proposed better approaches. |
| `/optics-lab/routing` | `renderModeRoutingView()` | Matrix showing which of the 14 stages are `executed`, `modified`, `metadata`, or `bypassed` across 7 capture modes, plus relative latency comparison SVG and mode philosophy cards. |
| `/optics-lab/lab` | `renderLiveLabView()` | Real browser-side pixel-math simulator running on the 3 bundled editorial photos with interactive split slider, 4 presets, real-time parameter sliders, dual luminance histogram SVG, and image telemetry rows. |
| `/optics-lab/blueprint` | `renderBlueprintView()` | Interactive architecture configurator with 11 upgrades across 4 categories (`Capture & Raw`, `Fusion & Denoise`, `Tone & Color`, `Output & UX`), 6-axis radar chart SVG (illustrative relative engineering indices), delta metrics, and Export Modal. |

### Pure pixel-math engine (`utils/imagePipeline.js`)

Deliberately kept **100% DOM-free** so it runs identically in browser Web/main threads and in Node.js unit tests:

- `IPHONE_DEFAULT_PARAMS` & `PIPELINE_PRESETS` (4 presets: Stock iPhone-like baseline, Natural Filmic, High-Clarity Pro, etc.).
- `separableBoxBlur(src, width, height, radius)` — fast horizontal + vertical sliding-window blur.
- `applyToneCurve(luma01, shadowLift, highlightRolloff, gainMapPreview)` — parametric shadow lift + filmic shoulder curve.
- `processImageBuffer(src, width, height, params, options)` — processes raw `Uint8ClampedArray` RGBA buffers and returns processed pixels.
- `computeImageMetrics(buf, width, height, bins = 64)` — builds normalized luminance histogram and summary metrics (`sum === width * height`).

### Blueprint calculator & exporters (`utils/blueprintCalc.js`)

- `RADAR_AXES` (6 axes), `STOCK_BASELINE`, `RECOMMENDED_UPGRADE_IDS` (9 default-enabled upgrades).
- `calculateBlueprint(enabledIds)` — sums per-upgrade quality/cost deltas with diminishing-returns scaling (`0.84` curve) and clamps to display ranges.
- `buildSpecJson(enabledIds)` — generates machine-readable spec containing all 14 stages, enabled upgrades, and estimated deltas.
- `buildSpecMarkdown(enabledIds)` — generates shareable architecture report Markdown.

### Unit tests (`utils/pipeline.test.js`)

Run with Node's built-in test runner (no test framework dependencies required):

```bash
npm test
```

Covers 3 suites / 8 tests:
1. **Dataset integrity**: verifies 14 stages, 7 capture mode routes, and 11 upgrades.
2. **Pixel math**: shadow lift increases mid-low luminance; high highlight roll-off smooths peaks; histogram bin sum equals pixel count; Natural Filmic reduces highlight clipping vs. stock.
3. **Blueprint & exporters**: zero upgrades matches `STOCK_BASELINE`; recommended 9-upgrade blueprint improves scores; JSON and Markdown exports contain all 14 stages.

---

## Extending the frontend

- **Modifying Studio UX**: edit `frontend/index.html` and `frontend/frontend.js`. Keep the zero-option autonomous flow intact—do not re-introduce manual backend knobs unless intentionally changing the API contract.
- **Adding a sample scene to Optics Lab**: drop the 4:3 image into `frontend/assets/optics-lab/`, reference it under `/assets/optics-lab/<name>.jpg` in `frontend/optics-lab/data/pipelineData.js`, and verify in Live Lab.
- **Updating pure math or blueprint data**: update `utils/imagePipeline.js` or `utils/blueprintCalc.js` and always re-run `npm run build && npm test`.
