/** Clamps numeric value into [lo, hi]. */
export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Fast separable sliding-window box blur on a single-channel Float32Array plane.
 */
export function separableBoxBlur(src, width, height, radius) {
  const r = Math.max(0, Math.round(radius));
  if (r <= 0) return new Float32Array(src);

  const tmp = new Float32Array(width * height);
  const dst = new Float32Array(width * height);
  const win = r * 2 + 1;

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = src[row] * (r + 1);
    for (let i = 1; i <= r; i++) {
      sum += src[row + Math.min(width - 1, i)];
    }
    for (let x = 0; x < width; x++) {
      tmp[row + x] = sum / win;
      const removeIdx = Math.max(0, x - r);
      const addIdx = Math.min(width - 1, x + r + 1);
      sum += src[row + addIdx] - src[row + removeIdx];
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let sum = tmp[x] * (r + 1);
    for (let i = 1; i <= r; i++) {
      sum += tmp[Math.min(height - 1, i) * width + x];
    }
    for (let y = 0; y < height; y++) {
      dst[y * width + x] = sum / win;
      const removeY = Math.max(0, y - r);
      const addY = Math.min(height - 1, y + r + 1);
      sum += tmp[addY * width + x] - tmp[removeY * width + x];
    }
  }

  return dst;
}

/** Deterministic monochrome micro-grain hash in [-1, 1]. */
export function deterministicGrain(x, y) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  n = n ^ (n >>> 16);
  return ((n >>> 0) / 4294967295) * 2 - 1;
}

/**
 * Evaluates the parametric tone curve for a normalized luminance sample in [0, 1].
 * Supports adaptive shadow lifting, smooth C1 filmic highlight roll-off, and optional
 * gain-map boost preview.
 */
export function applyToneCurve(luma01, shadowLift = 0, highlightRolloff = 50, gainMapPreview = false) {
  const x = clamp(luma01, 0, 1);
  const sAmt = clamp(shadowLift / 100, 0, 1);
  const hAmt = clamp(highlightRolloff / 100, 0, 1);

  // Lift shadows smoothly while preserving deep blacks when shadowLift is low
  const shadowWeight = Math.pow(1 - x, 2.35);
  let y = x + sAmt * 0.28 * shadowWeight * Math.sqrt(Math.max(x, 0.0001));

  // Filmic shoulder roll-off above knee (slope <= 1.0 everywhere)
  const knee = 0.72 - hAmt * 0.16;
  if (y > knee) {
    const span = 1 - knee;
    const excess = y - knee;
    const k = 0.45 + hAmt * 1.4;
    y = knee + (span * Math.tanh((excess * k) / span)) / k;
  }

  if (gainMapPreview) {
    const boost = 1 + 0.18 * Math.pow(clamp((x - 0.55) / 0.45, 0, 1), 1.6);
    y = y * boost;
  }

  return clamp(y, 0, 1);
}
