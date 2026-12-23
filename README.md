# Picture Studio

Picture Studio is a local web app with a Python backend in `backend\`. The browser handles upload, preview, comparison, and downloads. Image analysis and enhancement run on this PC; uploaded photos are processed in memory and are not saved by the service.

The required model weights are bundled in `backend\models\`; the running service does not contact Hugging Face, require a token, or send photos to a cloud service. The model directory includes source revisions, checksums, and license notices.

## Run locally

Use Python 3.11 or newer. From the project root, create an environment and install backend dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --log-level debug --access-log
```

Open <http://127.0.0.1:8000>. Keep the terminal open while using the app. The first enhancement may take longer while the local models are initialized. The service accepts images up to 50 MB and 24 megapixels and processes one image at a time. Logs are printed and saved as UTF-8 in `backend\service.log` (rotated at 5 MB); they include request IDs, dimensions, providers, stage timings, pixel-change measurements, and exception details, but never image contents or filenames. The six-step checklist reflects processing callbacks from the backend; NAFNet tile progress is reported as tiles complete.

The API returns the processed image as a quality-96 JPEG. The frontend displays that JPEG and can also create a PNG download from it.

## Bundled models and memory notes

The three weights total about 144.8 MB (138.1 MiB), excluding Python and runtime libraries:

- `nafnet_sidd_width32_fp16.onnx` — about 124 MB; MIT. Local NAFNet-SIDD model, CPU inference, 256×256 RGB float32 tiles with overlap.
- `segformer_ade20k_quantized.onnx` — about 4.4 MB; derived from NVIDIA SegFormer, whose included license limits use to non-commercial research or evaluation.
- `selfie_multiclass_256x256.tflite` — about 16.4 MB; Apache-2.0. MediaPipe Selfie Multiclass provides hair, body-skin, face-skin, clothes, and other-person masks.

The NAFNet file is used with input/output shape `[1, 3, 256, 256]`, RGB values in `[0, 1]`, and NCHW layout. The ONNX and TFLite weights were downloaded from pinned Hugging Face revisions; SHA-256 values and license files are included in `backend\models\`. NAFNet runs on CPU; SegFormer can use an available ONNX Runtime GPU provider; MediaPipe uses its local task runtime. Peak memory has not been benchmarked on a 24-megapixel image, so the pixel limit is a safety bound, not a measured guarantee for every PC.

## Processing pipeline and quality limits

1. Convert to float32 and blend virtual shadow/midtone/highlight exposures in linear light.
2. Denoise with NAFNet-SIDD using overlapping tiles and a 75% model-output blend.
3. Build scene, person, and skin masks with local SegFormer and MediaPipe models.
4. Adjust LAB luminance with restrained shadow lift, highlight roll-off, and midtone contrast.
5. Tune LAB color with restrained non-skin vibrance and a subtle skin warmth adjustment.
6. Apply capped fine-luminance sharpening with skin protection.

Virtual exposures are derived from one uploaded photo; they cannot recover clipped data or reproduce multi-frame capture. NAFNet-SIDD is a denoiser, not a deblurring or super-resolution model, and sharpening cannot recreate detail lost to blur. This is a phone-inspired local pipeline, not Apple's or Samsung's proprietary processing, and no comparable-photo benchmark has established that it exceeds either phone. GIFs are processed from their first frame.

This is a phone-inspired enhancement, not Apple's or Samsung's proprietary pipeline. It has not been benchmarked against those phones. A real quality comparison requires representative source photos and phone-processed results under consistent conditions.

## Optional GPU runtime

The default `onnxruntime` package uses the CPU. For a compatible NVIDIA or DirectML GPU, replace it with the matching ONNX Runtime package supported by that device and driver. The service detects available ONNX Runtime providers at startup.
