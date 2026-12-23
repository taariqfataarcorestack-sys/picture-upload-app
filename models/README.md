# Bundled local ONNX models

All four models run locally on CPU via `onnxruntime-node`. The service does not download weights at runtime, require any API key, or send images to any external service.

Total model size: **~16.1 MB**.

## Active models

| File | Source repository | Size | SHA-256 | License | Role |
| --- | --- | ---: | --- | --- | --- |
| `zero-dce-pp.onnx` | [Hawkynt/photomanager-models](https://huggingface.co/Hawkynt/photomanager-models) | 51,927 bytes | `f864fc8fb14ab1f75dc90a06d5f716a77c4c3dc8742f363316e637f13b61c37b` | MIT | Low-light curve recovery (strictly gated to dark images) |
| `retinexformer.onnx` | [bihanikeshav/selects-onnx](https://huggingface.co/bihanikeshav/selects-onnx) | 6,793,447 bytes | `8c97db427312fa39ccda654dfd1605df3005eb0767e0ddf7dc7749ceb2de57f0` | Apache-2.0 | MIT-Adobe FiveK neural exposure, tone & color retouching |
| `segformer_ade20k_quantized.onnx` | [Xenova/segformer-b0-finetuned-ade-512-512](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/tree/d3e5499fa8701ff0453ca940a8dfeae39b2f1504) | 4,418,863 bytes | `9a98d6daf3d926869ab8cc4c2ed7374a2bc23b889bb7ca3b0915d15e3c4756bb` | NVIDIA Source Code License for SegFormer | Soft sky (`class 2`) and person (`class 12`) segmentation |
| `realesr-general-x4v3.onnx` | [CoderViking/realesr-general-x4v3-onnx](https://huggingface.co/CoderViking/realesr-general-x4v3-onnx) | 4,866,417 bytes | `1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112` | BSD-3-Clause | Optional tiled 4× supersampled detail restoration (`Detail+`) |

## License notices

**Important:** The SegFormer weights derive from NVIDIA's SegFormer model. Its license restricts use of the work and derivative works to non-commercial research or evaluation. See `SEGFORMER_LICENSE.txt`; do not use or redistribute `segformer_ade20k_quantized.onnx` for commercial purposes unless you have obtained separate authorization.

Included license files:
- `SEGFORMER_LICENSE.txt` (`segformer_ade20k_quantized.onnx`)
- `APACHE-2.0_LICENSE.txt` (Apache-2.0 notice, including `retinexformer.onnx`)
- `MIT_LICENSE.txt` (MIT notice, including `zero-dce-pp.onnx`)
