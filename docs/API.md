# HTTP API Reference

Picture Studio exposes a minimal JSON + binary HTTP API served by `backend/server.js` alongside the **Picture Studio** and **Optics Lab** frontend routes.

Base URL (default): `http://localhost:3000`

---

## Static & SPA routes

| Method | Path | Serves |
| --- | --- | --- |
| `GET` | `/` | `frontend/index.html` (Picture Studio) |
| `GET` | `/frontend.js` | `frontend/frontend.js` (`text/javascript`) |
| `GET` | `/assets/*` | Static files inside `frontend/assets/` (e.g., `/assets/optics-lab/backlit-portrait.jpg`) |
| `GET` | `/optics-lab/*` (assets) | Static CSS/JS modules inside `frontend/optics-lab/` (`index: false`) |
| `GET` | `/optics-lab`, `/optics-lab/`, `/optics-lab/pipeline`, `/optics-lab/routing`, `/optics-lab/lab`, `/optics-lab/blueprint` | `frontend/optics-lab/index.html` (SPA shell) |

> `backend/`, `models/`, `docs/`, `frontend/README.md`, and root metadata files are **not** served over HTTP.

---

## API endpoints

### `GET /api/health`

Checks server readiness and whether each local ONNX model file is present under `models/`.

**Response `200 OK`** (`application/json`)

```json
{
  "status": "ok",
  "processing": "on-device",
  "models": "bundled",
  "stack": {
    "zeroDce": true,
    "retinexformer": true,
    "segformer": true,
    "realEsrgan": true
  }
}
```

| Field | Type | Description |
| --- | --- | --- |
| `status` | `string` | Always `"ok"` when the HTTP server is up. |
| `processing` | `string` | Always `"on-device"` (no external APIs). |
| `models` | `"bundled" \| "heuristic-fallback"` | `"bundled"` when `segformer_ade20k_quantized.onnx` is present on disk. |
| `stack.*` | `boolean` | Per-model on-disk availability flags for all 4 ONNX models. |

---

### `POST /api/enhance`

Runs the **autonomous 6-stage computational photography pipeline** in memory on a single uploaded image and returns a `4:4:4`, quality-96 MozJPEG.

There are **no manual strength, preset, or scale form fields**—all decisions are derived dynamically from the uploaded photo.

**Request**

- `Content-Type`: `multipart/form-data`
- Form field:
  - `file` *(required)*: single image file (`image/jpeg`, `image/png`, `image/gif`, or `image/webp`).
    - Max upload size: **50 MB** (`52,428,800` bytes).
    - Max decoded resolution: **24,000,000 pixels** (24 MP).
    - Animated GIFs use the first frame; EXIF orientation is auto-applied.
- Optional request header:
  - `X-Request-ID`: 32-character hexadecimal string (`/^[a-fA-F0-9]{32}$/`) used to correlate live polling on `/api/progress/:requestId`. If omitted or invalid, the server generates one automatically.

**Response `200 OK`**

- `Content-Type`: `image/jpeg`
- `Cache-Control`: `no-store`
- Body: raw JPEG bytes (`4:4:4` chroma subsampling, quality `96`, `optimizeCoding: true`)
- Metadata headers (all pure ASCII):

| Header | Example | Description |
| --- | --- | --- |
| `X-Image-Width` | `2400` | Output image width in pixels. |
| `X-Image-Height` | `1792` | Output image height in pixels. |
| `X-Original-Width` | `1200` | Decoded input width in pixels. |
| `X-Original-Height` | `896` | Decoded input height in pixels. |
| `X-Output-Scale` | `2x` | Applied scale (`"1x"` or `"2x"`). |
| `X-Max-Image-Pixels` | `24000000` | Configured memory safety pixel ceiling. |
| `X-Processing-Location` | `on-device` | Confirms local in-memory execution. |
| `X-Request-ID` | `3d149abd...` | 32-hex correlation ID matching `/api/progress/:requestId`. |
| `X-Mean-Absolute-Pixel-Change` | `13.785` | Mean per-channel absolute difference (`0–255`) vs. original. |
| `X-Changed-Pixels-Percent` | `98.63` | Percentage of pixels changed by `> 2` in any RGB channel. |
| `X-Enhancement-Strength` | `0.96` | Automatically selected pipeline strength factor. |
| `X-Detail-Boost-Applied` | `true` \| `false` | `"true"` when 1x Real-ESRGAN detail recovery ran successfully. |
| `X-Scene-Profile` | `backlit_portrait` | Machine-readable profile (`balanced_scene`, `low_light_night`, `low_light_neon`, `high_contrast_hdr`, `vivid_subject`, `high_key_daylight`, `backlit_portrait`, `architecture_foliage`). |
| `X-Profile-Label` | `Backlit Portrait` | Human-readable scene profile label. |
| `X-Upscale-Decision` | `Auto 2x Real-ESRGAN restoration (low-res input)` | Plain-language explanation of the automatic resolution/detail decision. |
| `X-Auto-Summary` | `Backlit Portrait \| Neutral WB \| Local Laplacian + AgX OkLab \| Auto 2x restored` | Pipe-delimited one-line autonomous pipeline summary shown in the UI results bar. |

**Error responses**

All errors return JSON `{ "detail": "<human-readable message>" }`.

| Status | Cause | Example `detail` |
| --- | --- | --- |
| `400` | Missing `file` field or malformed multipart payload. | `"Choose a supported image file."` |
| `413` | File exceeds 50 MB (Multer) or decoded pixels exceed 24 MP (Sharp). | `"The image is too large. Choose a file under 50 MB."` |
| `415` | Non-image MIME type or unsupported/unreadable format. | `"Choose a supported image file."` |
| `422` | Image decoder returned an unexpected raw layout/channel count. | Error message from `ImageProcessingError`. |
| `500` | Unexpected processing failure (details logged server-side with `[requestId]`). | `"The local service could not process this image."` |

---

### `GET /api/progress/:requestId`

Returns the live per-stage progress snapshot for an upload started with `POST /api/enhance`.

- `requestId` must match `/^[a-fA-F0-9]{32}$/`.
- Response sets `Cache-Control: no-store`.
- Records are kept in RAM for up to **30 minutes** (hard cap of **32** records; oldest evicted first).

**Response `200 OK`** (`application/json`)

```json
{
  "request_id": "3d149abd1e214351f324128d33a2bc46",
  "state": "processing",
  "steps": [
    { "id": "exposure", "label": "Scene diagnosis, ambient WB & Zero-DCE++", "status": "done", "progress": 100 },
    { "id": "denoise", "label": "Chroma-first denoise & grain floor", "status": "done", "progress": 100 },
    { "id": "retinex", "label": "Retinexformer & Local Laplacian LTM", "status": "running", "progress": 0 },
    { "id": "masks", "label": "SegFormer edge-guided masks", "status": "pending", "progress": 0 },
    { "id": "detail", "label": "Auto Real-ESRGAN detail gating", "status": "pending", "progress": 0 },
    { "id": "finish", "label": "OkLab/AgX roll-off & 4:4:4 export", "status": "pending", "progress": 0 }
  ]
}
```

- `state`: `"queued" | "processing" | "completed" | "failed"`
- `steps[].status`: `"pending" | "running" | "done" | "error"`
- `steps[].progress`: number clamped to `[0, 100]` (rounded to 1 decimal place).

**Error responses**

| Status | Cause |
| --- | --- |
| `400` | `requestId` does not match 32 hex chars. |
| `404` | Record unknown, never started, or evicted/expired. |

---

## `curl` recipes

Check health:

```bash
curl -s http://127.0.0.1:3000/api/health
```

Enhance a bundled sample image and inspect all response headers:

```bash
curl -sS -D - -o enhanced.jpg \
  -F "file=@frontend/assets/optics-lab/backlit-portrait.jpg;type=image/jpeg" \
  http://127.0.0.1:3000/api/enhance
```

Start with an explicit `X-Request-ID` and poll progress from another terminal:

```bash
REQ_ID="0123456789abcdef0123456789abcdef"
curl -sS -o enhanced.jpg -H "X-Request-ID: $REQ_ID" \
  -F "file=@frontend/assets/optics-lab/rain-street.jpg;type=image/jpeg" \
  http://127.0.0.1:3000/api/enhance &
sleep 1
curl -s http://127.0.0.1:3000/api/progress/$REQ_ID
```
