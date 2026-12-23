# Picture Studio

Picture Studio is a Node.js and Express web app for uploading, enhancing, comparing, and downloading photos using a **100% free, local, six-stage neural photo enhancement pipeline** (~16.1 MB total ONNX weights). Uploaded images are processed in memory and are never written to disk or sent to any cloud API.

## Features

- **Darkroom editing workspace** with drag-and-drop upload, live scanning progress across all six stages, and reduced-motion support.
- **Interactive comparison & final showcase**: switch between Before/After split slider and side-by-side views, inspect a standalone final enhanced photo, or flip Original/Enhanced in the full-screen lightbox.
- **Instant preset & 2× / 4K upscale re-processing**: toggle between **Subtle** (`0.65`), **Balanced** (`1.0`), and **Vivid** (`1.4`), and switch **Original** (`1×`), **2× Crisp**, or **4K Ultra** (Real-ESRGAN General v3 tiled neural super-resolution, up to `3840px` longest side) directly in the Results header.
- **High-quality downloads**: server returns a `4:4:4` quality-96 JPEG; the browser also offers a client-side PNG export converted from the enhanced output.
- **Four local Hugging Face ONNX models**: `Zero-DCE++` (low-light curves), `Retinexformer FiveK` (exposure-anchored tone/color retouching), `SegFormer ADE20K` (sky & person masking), and `Real-ESRGAN General v3` (detail restoration & `2×`/`4K` upscaling).

## Build & run

Requires **Node.js 20+**. Because the app uses plain ES modules and serves `index.html` and `frontend.js` directly from Express, there is no separate bundler step—`npm run build` validates all server, processor, and client modules.

```bash
# 1. Install dependencies (includes native Sharp and ONNX Runtime bindings)
npm install

# 2. Validate / build check
npm run build

# 3. Run the server
npm start
```

Open <http://localhost:3000>. To run on a different port:

```bash
PORT=8080 npm start
```

For local development or a quick health check:

```bash
npm run dev
curl http://localhost:3000/api/health
```

### Scripts

| Script | Command | Purpose |
| --- | --- | --- |
| `npm run dev` | `node server.js` | Starts the Express server on `0.0.0.0:${PORT:-3000}`. |
| `npm start` | `node server.js` | Same production entry point. |
| `npm run build` | `node --check server.js && node --check imageProcessor.js && node --check frontend.js` | Syntax-checks server, processor, and client modules. |
| `npm run lint` | `node --check server.js && node --check imageProcessor.js && node --check frontend.js` | Same syntax validation check. |

### Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `3000` | TCP port the HTTP server listens on. |

## Limits & privacy

- Supported formats: **JPG, PNG, GIF (first frame), and WebP**.
- Max upload size: **50 MB** (enforced by Multer).
- Max decoded resolution: **24,000,000 pixels** (24 MP, enforced by Sharp).
- Jobs are serialized through a single-slot processing queue to bound peak memory usage.
- Transparency is composited onto a white background before JPEG encoding.
- No images or filenames are saved on disk or sent to external services.

## Project structure

```text
.
├── server.js              # Express API, single-slot queue, progress store, static routes
├── imageProcessor.js      # Scene analysis & 6-stage enhancement pipeline (Sharp + ONNX Runtime)
├── frontend.js            # Upload flow, progress polling, presets, slider/lightbox, exports
├── index.html             # Single-page UI and styles (Obsidian Darkroom theme)
├── models/                # Bundled SegFormer ADE20K ONNX weights and license notices
├── docs/
│   ├── API.md             # HTTP endpoints, headers, strength range, and error responses
│   └── PIPELINE.md        # Scene analysis metrics, 6 processing stages, and gamut protection
├── metadata.json          # App name and description
└── package.json           # Dependencies and npm scripts
```

## Documentation

- [API reference](docs/API.md)
- [Image processing pipeline](docs/PIPELINE.md)
- [Bundled model & license notes](models/README.md)

## Model licensing notice

The bundled `models/segformer_ade20k_quantized.onnx` weights derive from NVIDIA SegFormer. As stated in `models/SEGFORMER_LICENSE.txt`, use is restricted to **non-commercial research or evaluation** unless separate authorization is obtained from NVIDIA. See `models/README.md` for full license details and attribution.
