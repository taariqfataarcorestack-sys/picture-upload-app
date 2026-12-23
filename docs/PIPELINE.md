# Neural Enhancement Pipeline

`imageProcessor.js` runs a six-stage, 100% free local neural stack (~16.1 MB of Hugging Face ONNX weights) in memory on the EXIF-rotated, sRGB-normalized first frame of every uploaded photo.

## Controls

- **Strength presets**: `Subtle` (`0.65`), `Balanced` (`1.0`), `Vivid` (`1.4`), clamped server-side to `[0.4, 1.8]`.
- **Output resolution (`outputScale`)**: `Original` (`1x`, default fast path), `2× Crisp` (`2x`), or `4K Ultra` (`4k`, authentic `4×` neural upscaling capped at `3840px` longest side and `24 MP`). Legacy `detailBoost` is still supported at `1x`.

## Six stages

### 1. Zero-DCE++ low-light & white balance (`exposure`)
- Measures luminance percentiles, dynamic range, neutral cast, gradient strength, and noise floor (`analyzeScene`).
- Applies gentle neutral-only white balance (only when ≥ 8% and > 120 pixels are neutral).
- Runs `zero-dce-pp.onnx` (`52 KB`, MIT) **only on genuinely dark photos (`p50 < 82`)**, transferring its low-frequency RGB residual (`output - input`) onto the full-resolution image so daylight photos never wash out.

### 2. Chroma-first denoise (`denoise`)
- Processes overlapped `256×256` tiles (`32px` overlap) in CIE LAB, cleaning digital color speckles harder in shadows while leaving crisp luminance texture (hair, whiskers, fabric) untouched.

### 3. Retinexformer FiveK retouch (`retinex`)
- Runs `retinexformer.onnx` (`6.8 MB`, Apache-2.0, trained on **MIT-Adobe FiveK** pro photographer retouches) at an adaptive working size (up to `384px`, aligned to multiples of 16) with **8 px mirror padding** cropped back off to eliminate transformer border fringes.
- Transfers the learned illumination and color **residual** smoothly onto the **full-resolution** image via cubic upsampling so native sharpness is 100% preserved.
- On already well-exposed photos (`p50` ramping `82 → 128`), **exposure-anchoring** subtracts unwanted global positive lift and damps bright/saturated push so glossy colors stay rich instead of blowing out.

### 4. SegFormer scene & skin masks (`masks`)
- Runs `segformer_ade20k_quantized.onnx` (`4.4 MB`) at `512×512` to extract Gaussian-feathered **sky** (`class 2`) and **person** (`class 12`) masks.
- Combines the person mask with a YCbCr skin detector to protect portrait skin tones.

### 5. Real-ESRGAN restore / upscale (`detail`) — *opt-in / `2×` / `4K`*
- Runs `realesr-general-x4v3.onnx` (`4.87 MB`, BSD-3) in overlapped `192×192` tiles (`16px` overlap, working side capped at `960px` for predictable CPU runtime).
- Resamples the `4×` neural output directly onto the target dimensions (`1x`, `2x`, or up to `3840px` `4K`) using `lanczos3` and blends photorealistically against a `lanczos3` base (attenuated by 38% on skin). Falls back cleanly to `lanczos3` if the model file is unavailable.

### 6. Gamut-safe finish & export (`finish`)
- Deepens sky slightly and applies mild muted-tone polish with skin warmth protection.
- Uses a 5-step binary-search **sRGB gamut guard** (`labInSrgbGamut`) to prevent channel clipping or posterization on glossy reds/greens/blues.
- Adds light halo-free sharpening when Real-ESRGAN didn't run, applies exact `8×8` Bayer ordered dithering, composites alpha onto white, and encodes quality-96 `4:4:4` JPEG.
