# Enhancement Pipeline

`imageProcessor.js` runs a six-stage, scene-adaptive pipeline in memory on the EXIF-rotated, decoded first frame of an uploaded image. Every stage scales gently with both the user's `strength` value (`0.4–1.8`) and measured scene characteristics so well-exposed or highly saturated photos are refined without clipping or posterization.

## Presets

| UI preset | `strength` | Behavior |
| --- | ---: | --- |
| Subtle | `0.65` | Light polish preserving original mood. |
| Balanced | `1.0` | Default scene-adaptive enhancement. |
| Vivid | `1.4` | Stronger micro-clarity, contrast, and sky depth while staying gamut-safe. |

## Scene analysis

Before stage 1 runs, `analyzeScene()` samples the image to compute:

- **Luminance percentiles** (`p02`, `p10`, `p50`, `p90`, `p98`), dynamic range (`p90 - p10`), shadow share (`lum <= 45`), and clipped highlight share (`lum >= 240`).
- **Color & neutral cast**: mean chroma and neutral-pixel RGB averages (used for white balance only when at least 6% and > 120 pixels are neutral, preventing color shifts on saturated subjects).
- **Texture & noise floor**: subsampled Sobel gradient average and flat-region Laplacian magnitude.
- **Adaptive intent multipliers**: `exposureLiftNeed` (only triggers when `p50 < 96 && p98 < 225`), `highlightProtectNeed`, `hazeNeed` (requires both lifted blacks `p02 > 18` and bright highlights `p98 > 145` so dark/night photos are never crushed), `contrastNeed`, `vibranceNeed`, and `sharpenNeed`.

## Stages

### 1. Exposure & white balance (`exposure`)
- Converts sRGB bytes to linear light via a precomputed 256-entry LUT.
- Applies capped neutral-only white-balance gains and exposure lift only on genuinely underexposed images.
- Applies a soft highlight knee above `0.74` luminance and targeted deep-shadow recovery that fades out before midtones.

### 2. Edge-preserving denoise (`denoise`)
- Converts the working frame to CIE LAB and processes overlapped `256×256` tiles (`32px` feather overlap) using a chroma-first bilateral filter with zero per-pixel array allocations.
- Cleans digital color speckles harder in shadows while using a tight luminance sigma and low luma blend on clean images so fine detail (hair, fur, fabric) stays crisp.
- Reports tile completion progress back to `/api/progress/:requestId`.

### 3. Scene & skin masks (`masks`)
- Runs the bundled `segformer_ade20k_quantized.onnx` model at `512×512` (CPU, `onnxruntime-node`) to extract soft, Gaussian-feathered masks for **sky** (ADE20K class `2`) and **person** (class `12`).
- Intersects the person mask with a YCbCr skin-tone detector to form a protective **skin** mask.
- Falls back gracefully to heuristic-only masks if the model cannot be loaded.

### 4. Tone mapping & clarity (`tone`)
- Centers a balanced S-curve around the photo's own mid-key pivot (`clamp(p50 / 255, 0.42, 0.56)`), avoiding dimming of bright scenes.
- Applies dehaze black-point pull only when real haze is detected, subtle highlight shoulder starting at `0.72`, and gentle sky darkening on the SegFormer sky mask.
- Adds halo-free local micro-clarity using a sparse 12-tap edge-aware bilateral base (tapered on skin, deep blacks, and pure whites).
- Scales `(a*, b*)` chroma slightly when contrast darkens a pixel to avoid driving saturated channels to zero.

### 5. Skin-aware color tuning (`color`)
- Applies adaptive vibrance strongest on muted tones (`chroma < 14`) and tapering toward zero on vivid tones (`chroma > 52`).
- Deepens and subtly cools SegFormer sky regions while protecting skin with gentle warmth.
- Uses a 5-step binary-search **sRGB gamut guard** (`labInSrgbGamut`) to smoothly pull out-of-gamut `(a*, b*)` colors back inside `[0, 1]` linear sRGB, eliminating hard clipping and blotchy posterization.

### 6. Edge-guided sharpening (`sharpen`)
- Computes an unsharp luminance detail layer (`gaussianBlur1D` sigma `0.85`) gated by Sobel edge strength above an adaptive noise floor and protected against skin and specular highlights.
- Uses **asymmetric overshoot caps** (tighter positive cap `0.018` than negative cap `0.026` scaled by strength) to suppress white halos while keeping crisp dark micro-edges.
- Converts LAB back to sRGB, applies exact 8×8 Bayer ordered dithering during 8-bit quantization, composites alpha onto white, and encodes as quality-96 `4:4:4` JPEG.
