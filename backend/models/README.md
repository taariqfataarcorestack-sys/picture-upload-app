# Bundled image models

All weights are run locally. The service does not download model files at runtime.

| File | Source / pinned revision | Size | SHA-256 | License |
| --- | --- | ---: | --- | --- |
| `nafnet_sidd_width32_fp16.onnx` | [mlboydaisuke/NAFNet-SIDD-width32-OpenVINO](https://huggingface.co/mlboydaisuke/NAFNet-SIDD-width32-OpenVINO/tree/ccea65867e9e54460335054c81eea25524edac4d) | 123,972,868 bytes | `a9ca266868fad47ce1d19ae2677809e8e69a3c131afbe54ba24c431fe0dc069a` | MIT |
| `segformer_ade20k_quantized.onnx` | [Xenova/segformer-b0-finetuned-ade-512-512](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/tree/d3e5499fa8701ff0453ca940a8dfeae39b2f1504) | 4,418,863 bytes | `9a98d6daf3d926869ab8cc4c2ed7374a2bc23b889bb7ca3b0915d15e3c4756bb` | NVIDIA Source Code License for SegFormer |
| `selfie_multiclass_256x256.tflite` | [litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass/tree/c7b7e9e0f1e73c10a12114379077b5257e60c25c) | 16,371,837 bytes | `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0` | Apache-2.0 |

NAFNet is consumed as RGB float32 NCHW input/output `[1, 3, 256, 256]` in the `[0, 1]` range. Its output is blended with the input at 75%. The included MIT notice retains the NAFNet copyright attribution. Model artifacts and notices are redistributed under their included license terms.

**Important:** The SegFormer weights derive from NVIDIA's SegFormer model. Its license restricts use of the work and derivative works to non-commercial research or evaluation. See `SEGFORMER_LICENSE.txt`; do not use or redistribute this model for commercial purposes unless you have obtained separate authorization.

License texts: `MIT_LICENSE.txt`, `APACHE-2.0_LICENSE.txt`, and `SEGFORMER_LICENSE.txt`.
