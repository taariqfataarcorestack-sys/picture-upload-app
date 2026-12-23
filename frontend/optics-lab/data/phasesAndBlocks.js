export const SILICON_BLOCKS = [
  "Sensor / Optics",
  "Hardware ISP",
  "ISP + ANE",
  "Neural Engine",
  "GPU / Metal",
  "Media Engine"
];

export const PIPELINE_PHASES = [
  {
    "id": "phase-1",
    "roman": "I",
    "title": "Capture & Zero-Shutter-Lag Buffering",
    "domain": "Optical / Electron Domain",
    "description": "Continuously samples raw exposures before the shutter press using gyro/OIS motion telemetry, selecting reference and bracket frames to balance highlight safety and motion blur."
  },
  {
    "id": "phase-2",
    "roman": "II",
    "title": "Raw-Domain Hardware ISP & Photonic Engine",
    "domain": "Linear Mosaic",
    "description": "Corrects fixed-pattern sensor defects in linear space and merges aligned uncompressed RAW buffers prior to demosaicing, avoiding cross-channel color bleed."
  },
  {
    "id": "phase-3",
    "roman": "III",
    "title": "Demosaic, Fusion & Semantic Scene Engine",
    "domain": "Linear RGB + Neural Masks",
    "description": "Reconstructs full-resolution RGB, runs multi-scale texture synthesis and segmentation masks, and derives adaptive exposure guidance from scene semantics."
  },
  {
    "id": "phase-4",
    "roman": "IV",
    "title": "Tone Mapping, Styles & Container Encoding",
    "domain": "Display-Referred + HDR Gain Map",
    "description": "Compresses high dynamic range to display primaries, applies semantic color/tone transforms, sharpens edges, embeds ISO 21496-1 gain maps, and serializes HEIF or DNG."
  }
];
