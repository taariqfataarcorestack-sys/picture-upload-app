const LAB_RGB_SCRATCH = new Float32Array(3);

export function yieldEventLoop() {
  return new Promise((resolve) => setImmediate(resolve));
}

export function smoothstep(edge0, edge1, value) {
  const scaled = Math.max(0, Math.min(1, (value - edge0) / (edge1 - edge0)));
  return scaled * scaled * (3 - 2 * scaled);
}

export function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

const SRGB_TO_LIN_SIZE = 4096;
const SRGB_TO_LIN_MAX = SRGB_TO_LIN_SIZE - 1;
const SRGB_TO_LIN_LUT = new Float32Array(SRGB_TO_LIN_SIZE);
for (let i = 0; i < SRGB_TO_LIN_SIZE; i++) {
  const c = i / SRGB_TO_LIN_MAX;
  SRGB_TO_LIN_LUT[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

const LIN_TO_SRGB_SIZE = 8192;
const LIN_TO_SRGB_MAX = LIN_TO_SRGB_SIZE - 1;
const LIN_TO_SRGB_LUT = new Float32Array(LIN_TO_SRGB_SIZE);
for (let i = 0; i < LIN_TO_SRGB_SIZE; i++) {
  const c = i / LIN_TO_SRGB_MAX;
  LIN_TO_SRGB_LUT[i] = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

export function srgbToLinearScalar(c) {
  if (c <= 0) return 0;
  if (c >= 1) return 1;
  return SRGB_TO_LIN_LUT[(c * SRGB_TO_LIN_MAX + 0.5) | 0];
}

export function linearToSrgbScalar(c) {
  if (c <= 0) return 0;
  if (c >= 1) return 1;
  return LIN_TO_SRGB_LUT[(c * LIN_TO_SRGB_MAX + 0.5) | 0];
}

export function fLab(t) {
  return t > 0.008856 ? Math.cbrt(t) : 7.787037 * t + 16 / 116;
}

export function fLabInv(t) {
  const t3 = t * t * t;
  return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787037;
}

export function labToLinearRgbInto(L, a, b, out) {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;

  const X = fLabInv(fx) * 0.95047;
  const Y = fLabInv(fy);
  const Z = fLabInv(fz) * 1.08883;

  out[0] = X * 3.2404542 + Y * -1.5371385 + Z * -0.4985314;
  out[1] = X * -0.969266 + Y * 1.8760108 + Z * 0.041556;
  out[2] = X * 0.0556434 + Y * -0.2040259 + Z * 1.0572252;
}

export function rgbFloatToLab(rgbFloat, pixelCount) {
  const lab = new Float32Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    const r = srgbToLinearScalar(clamp01(rgbFloat[idx]));
    const g = srgbToLinearScalar(clamp01(rgbFloat[idx + 1]));
    const b = srgbToLinearScalar(clamp01(rgbFloat[idx + 2]));

    const x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
    const y = r * 0.2126729 + g * 0.7151522 + b * 0.072175;
    const z = (r * 0.0193339 + g * 0.119192 + b * 0.9503041) / 1.08883;

    const fx = fLab(x);
    const fy = fLab(y);
    const fz = fLab(z);

    lab[idx] = 116 * fy - 16;
    lab[idx + 1] = 500 * (fx - fy);
    lab[idx + 2] = 200 * (fy - fz);
  }
  return lab;
}

export function labToRgbFloat(lab, pixelCount) {
  const out = new Float32Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 3;
    labToLinearRgbInto(lab[idx], lab[idx + 1], lab[idx + 2], LAB_RGB_SCRATCH);
    out[idx] = clamp01(linearToSrgbScalar(LAB_RGB_SCRATCH[0]));
    out[idx + 1] = clamp01(linearToSrgbScalar(LAB_RGB_SCRATCH[1]));
    out[idx + 2] = clamp01(linearToSrgbScalar(LAB_RGB_SCRATCH[2]));
  }
  return out;
}

export function labInSrgbGamut(L, a, b) {
  labToLinearRgbInto(L, a, b, LAB_RGB_SCRATCH);
  const r = LAB_RGB_SCRATCH[0];
  const g = LAB_RGB_SCRATCH[1];
  const bl = LAB_RGB_SCRATCH[2];
  return r >= 0 && r <= 1 && g >= 0 && g <= 1 && bl >= 0 && bl <= 1;
}

export function rgbFloatToBytes(rgbFloat, pixelCount) {
  const out = Buffer.allocUnsafe(pixelCount * 3);
  for (let i = 0; i < pixelCount * 3; i++) {
    const v = Math.round(clamp01(rgbFloat[i]) * 255);
    out[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return out;
}

/** Deterministic integer-hash monochrome micro-grain in [-1, 1]. */
export function deterministicMicroGrain(x, y) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  n = n ^ (n >>> 16);
  return ((n >>> 0) / 4294967295) * 2 - 1;
}

