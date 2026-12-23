/**
 * Optics Lab — Pure Browser/Node Pixel-Math Pipeline
 *
 * Operates directly on Uint8ClampedArray RGBA buffers with zero DOM dependencies
 * so it runs identically in browser workers/canvas and Node.js unit tests.
 */

export const IPHONE_DEFAULT_PARAMS = {
  shadowLift: 68,          // 0..100 — Smart HDR aggressive shadow elevation
  highlightRolloff: 32,    // 0..100 — Steep shoulder vs filmic roll-off
  localContrast: 56,       // 0..100 — Mid-radius LTM / clarity push
  denoise: 62,             // 0..100 — Texture-thresholded spatial smoothing
  sharpening: 68,          // 0..100 — Capture USM sharpening strength
  haloSuppression: 20,     // 0..100 — Low = visible roofline/hair USM ringing
  filmGrain: 0,            // 0..100 — Organic monochrome dither grain
  highlightDesat: 18,      // 0..100 — AgX/OkLab highlight desaturation
  warmth: -8,              // -50..50 — Neutral/cool bias vs golden warmth
  saturation: 18,          // -50..50 — Global chroma push
  gainMapPreview: false,   // boolean — Simulates ISO 21496-1 specular boost
};

/** Modern flagship baseline (iPhone 16 Pro / 24MP Fusion + Natural style / Indigo-caliber). */
export const FLAGSHIP_PRO_PARAMS = {
  shadowLift: 34,
  highlightRolloff: 82,
  localContrast: 26,
  denoise: 20,
  sharpening: 28,
  haloSuppression: 88,
  filmGrain: 8,
  highlightDesat: 82,
  warmth: 4,
  saturation: 2,
  gainMapPreview: false,
};

export const PIPELINE_PRESETS = [
  {
    id: "natural-filmic",
    name: "Natural Filmic (Better)",
    description: "Balanced black anchor, filmic highlight roll-off, halo-clamped sharpening, AgX desaturation.",
    params: {
      shadowLift: 28,
      highlightRolloff: 76,
      localContrast: 24,
      denoise: 22,
      sharpening: 34,
      haloSuppression: 88,
      filmGrain: 18,
      highlightDesat: 78,
      warmth: 10,
      saturation: 4,
      gainMapPreview: false,
    },
  },
  {
    id: "project-indigo",
    name: "Project Indigo Style",
    description: "Subtle Local Laplacian depth, restrained denoising, natural colors with preserved ambient light.",
    params: {
      shadowLift: 36,
      highlightRolloff: 84,
      localContrast: 34,
      denoise: 18,
      sharpening: 26,
      haloSuppression: 94,
      filmGrain: 12,
      highlightDesat: 86,
      warmth: 6,
      saturation: -2,
      gainMapPreview: false,
    },
  },
  {
    id: "process-zero",
    name: "Process Zero (Raw Analog)",
    description: "Single-frame honesty: minimal shadow lift, zero smoothing, gentle analog grain, no halos.",
    params: {
      shadowLift: 8,
      highlightRolloff: 62,
      localContrast: 6,
      denoise: 0,
      sharpening: 10,
      haloSuppression: 100,
      filmGrain: 34,
      highlightDesat: 52,
      warmth: 4,
      saturation: -4,
      gainMapPreview: false,
    },
  },
  {
    id: "flagship-pro",
    name: "Flagship Pro Reference",
    description: "Modern flagship baseline: smooth highlight roll-off, tight halo clamp, natural chroma, subtle LTM.",
    params: { ...FLAGSHIP_PRO_PARAMS },
  },
  {
    id: "stock-iphone",
    name: "Legacy Harsh HDR",
    description: "Exaggerated Smart HDR lift, heavy noise smoothing, steep highlight shoulder, strong USM halos.",
    params: { ...IPHONE_DEFAULT_PARAMS },
  },
];
