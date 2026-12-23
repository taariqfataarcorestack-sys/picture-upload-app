# Bundled image models

Picture Studio runs local ONNX inference for scene masking and does not download model weights at runtime.

## Present in this repository

| File | Source / pinned revision | Size | SHA-256 | License |
| --- | --- | ---: | --- | --- |
| `segformer_ade20k_quantized.onnx` | [Xenova/segformer-b0-finetuned-ade-512-512](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/tree/d3e5499fa8701ff0453ca940a8dfeae39b2f1504) | 4,418,863 bytes | `9a98d6daf3d926869ab8cc4c2ed7374a2bc23b889bb7ca3b0915d15e3c4756bb` | NVIDIA Source Code License for SegFormer |

`segformer_ade20k_quantized.onnx` runs on CPU via `onnxruntime-node` using a `[1, 3, 512, 512]` ImageNet-normalized RGB input tensor. Output logits are decoded into ADE20K classes to produce soft **sky** (class `2`) and **person** (class `12`) masks. If the model file is missing or fails to load, stage 3 falls back gracefully to heuristic-only masks.

## Removed / not bundled from upstream

- `nafnet_sidd_width32_fp16.onnx` (MIT) was only a 134-byte Git LFS pointer in the imported repository and was removed during the Node.js migration. Stage 2 uses a built-in, overlapped 256×256 tile chroma-first bilateral denoiser instead.
- `selfie_multiclass_256x256.tflite` (Apache-2.0) was not present in the imported repository. Skin masking combines the SegFormer person mask with a YCbCr skin-tone detector.

## License notices

**Important:** The SegFormer weights derive from NVIDIA's SegFormer model. Its license restricts use of the work and derivative works to non-commercial research or evaluation. See `SEGFORMER_LICENSE.txt`; do not use or redistribute this model for commercial purposes unless you have obtained separate authorization.

Included license texts:
- `SEGFORMER_LICENSE.txt` (active bundled model)
- `MIT_LICENSE.txt` (upstream NAFNet attribution retained)
- `APACHE-2.0_LICENSE.txt` (upstream MediaPipe attribution retained)
