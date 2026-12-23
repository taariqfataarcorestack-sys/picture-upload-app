# API Reference

Picture Studio exposes a minimal HTTP API served by `server.js` alongside the static UI (`/` and `/frontend.js`).

## Endpoints

### `GET /api/health`

Returns service readiness and whether the bundled SegFormer ONNX model is present on disk.

**Response `200 OK`**

```json
{
  "status": "ok",
  "processing": "on-device",
  "models": "bundled"
}
```

`models` is `"bundled"` when `models/segformer_ade20k_quantized.onnx` exists, or `"heuristic-fallback"` otherwise.

---

### `POST /api/enhance`

Enhances a single uploaded photo in memory and returns a quality-96 (`4:4:4`) JPEG.

**Request**

- Content-Type: `multipart/form-data`
- Fields:
  - `file` (required): image file (`image/jpeg`, `image/png`, `image/gif`, or `image/webp`). Max size **50 MB**, max resolution **24,000,000 pixels**.
  - `strength` (optional): numeric intensity clamped to `[0.4, 1.8]` (defaults to `1.0`). UI presets send:
    - Subtle: `0.65`
    - Balanced: `1.0`
    - Vivid: `1.4`
- Optional header:
  - `X-Request-ID`: 32-character hexadecimal string used to correlate progress polling. If omitted or invalid, the server generates one.

**Response `200 OK`**

- Content-Type: `image/jpeg`
- Cache-Control: `no-store`
- Body: raw JPEG bytes
- Headers:

| Header | Example | Description |
| --- | --- | --- |
| `X-Image-Width` | `1200` | Decoded output width in pixels. |
| `X-Image-Height` | `800` | Decoded output height in pixels. |
| `X-Max-Image-Pixels` | `24000000` | Configured pixel safety limit. |
| `X-Processing-Location` | `on-device` | Indicates local in-memory processing. |
| `X-Request-ID` | `9f8c...` | 32-hex correlation ID for `/api/progress/:requestId`. |
| `X-Mean-Absolute-Pixel-Change` | `5.98` | Mean per-channel absolute difference (`0–255`). |
| `X-Changed-Pixels-Percent` | `91.42` | Percentage of pixels changed by > 2 in any RGB channel. |
| `X-Enhancement-Strength` | `1.00` | Clamped strength actually applied. |

**Error responses**

All errors return JSON `{ "detail": "..." }`.

| Status | Cause |
| --- | --- |
| `400` | Missing upload or invalid multipart request. |
| `413` | File exceeds 50 MB or decoded image exceeds 24 MP. |
| `415` | Non-image MIME type or unsupported/unreadable format. |
| `422` | Image decoder returned an unexpected pixel layout. |
| `500` | Unexpected processing failure. |

---

### `GET /api/progress/:requestId`

Returns live per-stage progress for a request initiated with `POST /api/enhance`.

- `requestId` must match `/^[a-fA-F0-9]{32}$/`.
- Response has `Cache-Control: no-store`.
- Records are retained in memory for up to 30 minutes (capped at 32 records, evicting oldest first).

**Response `200 OK`**

```json
{
  "request_id": "0123456789abcdef0123456789abcdef",
  "state": "processing",
  "steps": [
    { "id": "exposure", "label": "Exposure & white balance", "status": "done", "progress": 100 },
    { "id": "denoise", "label": "Edge-preserving denoise", "status": "running", "progress": 62.5 },
    { "id": "masks", "label": "Scene & skin masks", "status": "pending", "progress": 0 },
    { "id": "tone", "label": "Tone mapping & clarity", "status": "pending", "progress": 0 },
    { "id": "color", "label": "Skin-aware color tuning", "status": "pending", "progress": 0 },
    { "id": "sharpen", "label": "Edge-guided sharpening", "status": "pending", "progress": 0 }
  ]
}
```

`state` is one of `queued`, `processing`, `completed`, or `failed`. Step `status` is one of `pending`, `running`, `done`, or `error`.

**Error responses**: `400` for a malformed ID, `404` when the record is unknown or expired.
