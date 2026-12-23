# Autonomous Enhancement Pipeline Specification

`backend/imageProcessor.js` executes a **fully autonomous, six-stage computational photography and neural pipeline** (~16.1 MB of local ONNX weights) strictly in memory on the EXIF-rotated, sRGB-normalized first frame of every uploaded photo.

No manual sliders or presets are exposed. Every gain, neural blend, mask weight, tone curve, sharpening limit, and Real-ESRGAN decision is derived automatically from the image's pixel statistics and semantic content.

---

## Pre-flight decoding & safety checks

1. Sharp reads the raw buffer (`limitInputPixels: MAX_IMAGE_PIXELS`, `failOn: "error"`).
2. Validates format ∈ `{ "jpeg", "png", "gif", "webp" }` (else throws `UnsupportedImageError` → HTTP `415`).
3. Enforces `width * height <= 24,000,000` (else throws `ImageTooLargeError` → HTTP `413`).
4. Auto-rotates via EXIF orientation, normalizes colorspace to `sRGB`, extracts RGB + alpha channels, and verifies raw byte length (else throws `ImageProcessingError` → HTTP `422`).

---

## Stage 0 — Autonomous Scene Diagnosis (`analyzeScene`)

Before Stage 1 runs, the image is subsampled to measure:

- **Luminance percentiles** (Rec. 709 luma): `p02`, `p10`, `p25`, `p50`, `p75`, `p90`, `p98`, and `dynamicRange = p90 - p10`.
- **Chroma & saturation**: `meanChroma` (`max - min`), `clippedPct` (`lum >= 242`), `crushedPct` (`lum <= 10`).
- **Warm ambiance & neon highlights**: `warmBias` (mean `r - b` in midtones `45 < lum < 210`), `neonPct` (`lum > 185 && chroma > 58`).
- **Optical sharpness & noise floor**: subsampled Sobel-like gradient average (`avgGrad`) and flat-region (`g < 8`) 4-neighbor Laplacian magnitude (`noiseLevel`).

### Automatic scene profile & strength table

Profiles are classified in priority order (Stage 4 may override to `backlit_portrait` or `architecture_foliage` once SegFormer masks are available):

| `sceneProfile` | `profileLabel` | Trigger condition | `autoStrength` |
| --- | --- | --- | :---: |
| `low_light_neon` | `Night Neon` | `(lowLightNeed > 0.28 \|\| p50 < 72) && neonPct > 0.008` | `1.12` |
| `low_light_night` | `Low-Light Scene` | `lowLightNeed > 0.28 \|\| p50 < 72` | `1.12` |
| `high_contrast_hdr` | `High-Contrast HDR` | `p98 > 235 && p10 < 34 && dynamicRange > 155` | `0.96` |
| `vivid_subject` | `Vivid Color Scene` | `meanChroma > 54` | `0.78` |
| `high_key_daylight` | `Bright Daylight` | `p50 > 156 && crushedPct < 0.02` | `0.82` |
| `balanced_scene` | `Balanced Daylight` | Default fallback | `0.95` |
| `backlit_portrait` *(Stage 4 override)* | `Backlit Portrait` | SegFormer person mask + backlit luminance ratio | `scene.autoStrength` |
| `architecture_foliage` *(Stage 4 override)* | `Landscape & Foliage` | High SegFormer foliage coverage | `scene.autoStrength` |

### Illuminant-intent white balance

Measured strictly on neutral midtone pixels (`40 < lum < 225`, `chroma < 34`, requiring `> max(120, total * 0.08)` samples):

- Detects warm/golden/tungsten lighting when `warmBias > 9 || avgR > avgB * 1.09` (`ambientWarmthPreserved = true`).
- **Red/Blue blend**: `0.14` on warm scenes (preserving ~35% of authentic golden-hour warmth) vs. `0.28` on neutral scenes.
- **Green/Magenta blend**: always `0.34` to neutralize unpleasant fluorescent casts.
- Channel gains are tightly clamped (`R: [0.96, 1.05]`, `G: [0.96, 1.04]`, `B: [0.95, 1.05]`).

### Automatic Real-ESRGAN gating

| Condition | `autoOutputScale` | `autoDetailBoost` | `upscaleDecision` |
| --- | :---: | :---: | --- |
| `longSide < 1280 && W * H * 4 <= 24 MP` | `"2x"` | `true` | `Auto 2x Real-ESRGAN restoration (low-res input)` |
| `avgGrad < 10.5 && longSide <= 2200` | `"1x"` | `true` | `Auto 1x Real-ESRGAN detail recovery (soft input)` |
| Otherwise | `"1x"` | `false` | `Native optical resolution preserved` |

---

## Stage 1 — Ambient WB & Zero-DCE++ (`exposure`)

- Applies illuminant-intent WB gains (`wbStrength = min(1.15, strength)`) into the working `Float32Array` buffer.
- Computes `lowLightNeed = p50 < 88 ? clamp((88 - p50) / 56, 0, 1) : 0`.
- Runs **`zero-dce-pp.onnx`** (`52 KB`, MIT) at max `384px` (multiple of `16`) **only when `lowLightNeed > 0.05`**.
- Transfers the low-frequency RGB residual (`output - input`) back onto full native resolution with restrained blend `clamp(lowLightNeed * 0.34 * strength, 0, 0.45)` so dark shadows open cleanly without milking blacks.

---

## Stage 2 — Chroma-first denoise (`denoise`)

- Converts overlapping **`256×256` tiles (`32px` overlap)** into CIE LAB.
- Smoothly cosine-blends tile boundaries (`buildTileWeights()`).
- Targets digital color speckles aggressively in shadow `a`/`b` channels while preserving crisp luminance texture (hair, whiskers, fabric, foliage).
- Periodically calls `yieldEventLoop()` between tiles so progress polling stays responsive.

---

## Stage 3 — Retinexformer & Local Laplacian LTM (`retinex`)

Two sequential steps prevent both flat HDR looks and blown-out glossy colors:

### 3a. Retinexformer FiveK residual (`runRetinexformerStage`)
- Runs **`retinexformer.onnx`** (`6.8 MB`, Apache-2.0, trained on **MIT-Adobe FiveK**) at max `384px` (multiple of `16`) with **`8px` mirror padding** (`RETINEX_BORDER_PAD`) cropped back off after inference to eliminate transformer border fringes.
- Computes **exposure anchoring**:
  - `wellExposed = smoothstep(82, 128, scene.p50)`
  - `anchorExposure = wellExposed * 0.88` (dark scenes get full lift; well-exposed photos preserve depth and rich color without clipping).
  - High-chroma scenes automatically attenuate blend via `satSceneFactor = 1 - smoothstep(42, 88, meanChroma) * 0.22`.
- Transfers the learned illumination/color residual onto **full native resolution** with `protectSaturated: true`.

### 3b. Monotonic Local Laplacian-inspired tone map (`applyLocalLaplacianToneMap`)
- Splits Rec. 709 luminance into smooth base illumination `bL` (separable Gaussian blur, `sigma = clamp(min(W, H) / 68, 3, 14)`) and local detail `origL - bL`.
- **Gradient-reversal halo clamp**: restricts local detail strictly to `[-0.095, 0.095]`, eliminating bright white/dark halos on rooflines and backlit hair.
- **Shadow lift + black anchor**:
  - Adaptive `shadowLift = clamp((lowLightNeed * 0.28 + (dynamicRange > 155 ? 0.14 : 0.05)) * min(1.2, strength), 0.04, 0.34)`.
  - Gently anchors deep shadows (`blackAnchor = (1 - shadowLift) * 0.022 * (1 - bL)^4`) so images remain dimensional.
- **Filmic exponential highlight shoulder**:
  - `highlightRolloff = clamp(0.58 + clippedPct * 4.5 + neonPct * 8.0, 0.56, 0.92)`.
  - Softly compresses values above `knee = 0.60 - highlightRolloff * 0.12` using `span * (1 - exp(-(excess / span) * softK))`.
- Mixes `88%` luminance ratio scaling back onto RGB to prevent over-saturating lifted shadows.

---

## Stage 4 — SegFormer edge-guided masks (`masks`)

- Runs **`segformer_ade20k_quantized.onnx`** (`4.4 MB`, NVIDIA SegFormer) at `512×512`.
- Extracts soft masks for:
  - **Sky** (`ADE20K class 2`)
  - **Person** (`ADE20K class 12`)
  - **Foliage** (`ADE20K classes 4, 9, 17, 66, 72` — tree, grass, plant, flower, palm)
- Combines the person mask with a **YCbCr skin-color detector** (`computeSkinColorMask`) for accurate portrait skin protection.
- Applies **joint luminance-edge-guided smoothing** (`edgeGuidedMaskSmooth`) onto sky and person masks so semantic edits snap cleanly to hair strands and rooflines without glowing halos.
- Computes scene coverage stats (`personCoverage`, `foliageCoverage`, `skyCoverage`, `isBacklitPortrait`) and promotes `sceneProfile` to `backlit_portrait` or `architecture_foliage` when matched.

---

## Stage 5 — Auto Real-ESRGAN detail gating (`detail`)

Triggered only when `scene.autoDetailBoost` is `true`:

- Target dimensions computed by `computeTargetDimensions()` (`1x` or `2x`, hard-capped at `MAX_4K_SIDE = 3840` longest side and `MAX_IMAGE_PIXELS = 24,000,000`).
- Runs **`realesr-general-x4v3.onnx`** (`4.9 MB`, BSD-3-Clause) on overlapping **`192×192` tiles (`16px` overlap)** with working longest side capped at `960px` (`ESR_MAX_WORKING_SIDE`) for predictable CPU runtime.
- Resamples the `4x` neural output onto target dimensions using Sharp `lanczos3` and blends photorealistically against a `lanczos3` base (attenuated by `38%` on skin to avoid waxy/synthetic pores).
- Falls back cleanly to Sharp `lanczos3` if the model file is missing or inference throws.

---

## Stage 6 — OkLab/AgX roll-off, optical sharpening & 4:4:4 export (`finish`)

Executed in `finishLabAndDither()` across four tightly coupled sub-steps:

### 6a. OkLab / AgX perceptual highlight desaturation
- Converts linear sRGB to **OkLab** using Björn Ottosson's exact RGB→LMS→OkLab matrices.
- Above `okL > 0.66`, smoothly rolls off chroma (`okA`, `okB`) by `1 - hiT^2 * desatStrength * 0.68`, where `desatStrength = clamp(0.42 + neonPct * 12 + clippedPct * 4.2, 0.42, 0.86)`.
- Eliminates hue skew on clipped streetlights, neon signage, and specular highlights.

### 6b. Semantic LAB finish & sRGB gamut guard
- Adds restrained sky density (`skyDepth = 0.032 * min(1.2, strength)`) and subtle cool bias (`skyCoolB = -0.65`) strictly inside the edge-guided sky mask.
- Applies muted-tone vibrance masked against high chroma (`1 - smoothstep(16, 48, chroma)`), heavily attenuated on **skin (`-85%`)** and **foliage (`-52%`)** so grass and leaves stay organic rather than neon green.
- Protects skin tones with gentle warmth anchoring (`skinWarmA = 0.32`, `skinWarmB = 0.42`).
- Runs a **5-step binary-search sRGB gamut guard** (`labInSrgbGamut`) whenever a modified pixel leaves the sRGB cube—shrinking chroma smoothly along constant lightness to prevent clipping and posterization.

### 6c. Overshoot-clamped optical capture sharpening
- Runs only when Stage 5 Real-ESRGAN did **not** run (`!detailBoostApplied`).
- Unsharp mask (`sigma = 0.72`) tightly clamped against halos (`posCap = 0.011`, `negCap = 0.016`, scaled by `min(1.15, strength)`).
- Weighted by Sobel edge energy above the adaptive `noiseFloor`, suppressed in bright highlights (`smoothstep(0.84, 0.96, lum)`), and attenuated heavily on:
  - **Skin**: `-88%`
  - **Foliage**: `-62%` (prevents crunchy "oil-painting" leaves)
  - **Sky**: `-92%`

### 6d. Calibrated micro-grain floor, 8×8 Bayer dither & 4:4:4 JPEG
- Adds subtle deterministic monochrome film grain (`grainAmp = 0.35`, scaling up to `1.35` on noisy scenes) so denoised shadows never look plastic or waxy.
- Applies an exact **`8×8` Bayer ordered dither** (`[-0.5, +0.5)` LSB) before quantizing to 8-bit RGBA to eradicate sky/gradient banding.
- Composites alpha transparency onto `#FFFFFF` and encodes via Sharp MozJPEG:
  ```js
  .jpeg({ quality: 96, chromaSubsampling: "4:4:4", optimizeCoding: true })
  ```
- Computes and returns `meanAbsChange` (`0–255`) and `changedPixelsPercent` (`%` of pixels changed by `> 2` in any channel) for display in the Studio results bar.
