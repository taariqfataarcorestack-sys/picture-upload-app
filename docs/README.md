# Documentation Index

Welcome to the **Picture Studio** engineering documentation. Use the guide below to jump straight to the layer you need.

| Document | Audience | Contents |
| --- | --- | --- |
| **[System Architecture (`ARCHITECTURE.md`)](ARCHITECTURE.md)** | Engineers & architects | Full topology, module boundaries, end-to-end upload-to-download sequence diagram, concurrency & RAM model, ONNX fallback design, Optics Lab data flow, security boundaries, and design trade-offs. |
| **[HTTP API Reference (`API.md`)](API.md)** | Integrators & frontend devs | Complete contract for `/api/health`, `/api/enhance`, `/api/progress/:requestId`, HTML/static routes, all 16 `X-*` response headers, error codes, and `curl` recipes. |
| **[Enhancement Pipeline (`PIPELINE.md`)](PIPELINE.md)** | Imaging & ML engineers | Exact math, thresholds, scene profiles, illuminant-intent WB, neural residual transfers, Local Laplacian tone mapping, SegFormer masks, Real-ESRGAN gating, OkLab/AgX desaturation, sharpening, grain, and 4:4:4 export. |
| **[Backend Guide (`../backend/README.md`)](../backend/README.md)** | Backend devs | Express 5 server internals, single-slot queue, progress store eviction, Multer config, `imageProcessor.js` function map, and extension guide. |
| **[Frontend Guide (`../frontend/README.md`)](../frontend/README.md)** | Frontend devs | Picture Studio zero-option state machine, Blob/ObjectURL lifecycle, darkroom CSS tokens, Optics Lab SPA views, pure pixel-math engine, blueprint calculator, and unit tests. |
| **[Models & Licensing (`../models/README.md`)](../models/README.md)** | Compliance & ML ops | Inventory, sizes, SHA-256 hashes, upstream repos, and license notices (including NVIDIA SegFormer non-commercial restriction). |

## Recommended reading order

- **New to the project?** Start with the root [`README.md`](../README.md), then [`ARCHITECTURE.md`](ARCHITECTURE.md).
- **Working on photo quality or ONNX models?** Read [`PIPELINE.md`](PIPELINE.md) and [`../models/README.md`](../models/README.md).
- **Calling or integrating the backend?** Read [`API.md`](API.md) and [`../backend/README.md`](../backend/README.md).
- **Editing the UI or Optics Lab?** Read [`../frontend/README.md`](../frontend/README.md).
