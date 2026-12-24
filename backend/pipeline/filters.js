import { TILE_SIZE, TILE_OVERLAP } from "./config.js";
import { clamp } from "./color.js";

/** Computes overlapping tile start offsets covering [0, length). */
export function tileStarts(length, tileSize = TILE_SIZE, overlap = TILE_OVERLAP) {
  if (length <= tileSize) return [0];
  const step = tileSize - overlap * 2;
  const starts = [];
  for (let s = 0; s <= length - tileSize; s += step) {
    starts.push(s);
  }
  const finalStart = length - tileSize;
  if (starts[starts.length - 1] !== finalStart) starts.push(finalStart);
  return starts;
}

/** Builds cosine-feathered tile blend weights to hide seam boundaries. */
export function buildTileWeights(tileH, tileW, y, x, height, width, overlap = TILE_OVERLAP) {
  const wy = new Float32Array(tileH);
  const wx = new Float32Array(tileW);
  const hasTop = y > 0;
  const hasBottom = y + tileH < height;
  const hasLeft = x > 0;
  const hasRight = x + tileW < width;
  const fade = Math.max(1, overlap * 2);

  for (let i = 0; i < tileH; i++) {
    let w = 1;
    if (hasTop && i < fade) w = Math.min(w, 0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / fade));
    if (hasBottom && i >= tileH - fade) {
      w = Math.min(w, 0.5 - 0.5 * Math.cos((Math.PI * (tileH - i - 0.5)) / fade));
    }
    wy[i] = w;
  }

  for (let i = 0; i < tileW; i++) {
    let w = 1;
    if (hasLeft && i < fade) w = Math.min(w, 0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / fade));
    if (hasRight && i >= tileW - fade) {
      w = Math.min(w, 0.5 - 0.5 * Math.cos((Math.PI * (tileW - i - 0.5)) / fade));
    }
    wx[i] = w;
  }

  const out = new Float32Array(tileH * tileW);
  for (let r = 0; r < tileH; r++) {
    const rowOff = r * tileW;
    const yr = wy[r];
    for (let c = 0; c < tileW; c++) {
      out[rowOff + c] = yr * wx[c];
    }
  }
  return out;
}

export function boxBlur1DPass(src, dst, width, height, radius) {
  const r = Math.max(1, radius | 0);
  const win = r * 2 + 1;
  const inv = 1 / win;
  const tmp = new Float32Array(width * height);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = src[row] * (r + 1);
    for (let i = 1; i <= r; i++) sum += src[row + (i < width ? i : width - 1)];
    for (let x = 0; x < width; x++) {
      tmp[row + x] = sum * inv;
      const rem = x - r;
      const add = x + r + 1;
      sum += src[row + (add < width ? add : width - 1)] - src[row + (rem > 0 ? rem : 0)];
    }
  }

  for (let x = 0; x < width; x++) {
    let sum = tmp[x] * (r + 1);
    for (let i = 1; i <= r; i++) sum += tmp[(i < height ? i : height - 1) * width + x];
    for (let y = 0; y < height; y++) {
      dst[y * width + x] = sum * inv;
      const rem = y - r;
      const add = y + r + 1;
      sum += tmp[(add < height ? add : height - 1) * width + x] - tmp[(rem > 0 ? rem : 0) * width + x];
    }
  }
}

/** Separable 1D Gaussian blur over a single-channel Float32Array plane (O(1) box-approx for large radii). */
export function gaussianBlur1D(src, width, height, sigma) {
  const radius = Math.max(1, Math.min(18, Math.ceil(sigma * 2.2)));
  if (radius >= 5 && width * height > 250_000) {
    // 2-pass sliding-window box blur approximates Gaussian accurately in O(N) independent of radius
    const boxR = Math.max(1, Math.round(Math.sqrt((6 * sigma * sigma) / 2 + 0.25) - 0.5));
    const bufA = new Float32Array(width * height);
    const bufB = new Float32Array(width * height);
    boxBlur1DPass(src, bufA, width, height, boxR);
    boxBlur1DPass(bufA, bufB, width, height, boxR);
    return bufB;
  }

  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  let kSum = 0;
  const inv2SigmaSq = 1 / (2 * sigma * sigma);
  for (let i = -radius; i <= radius; i++) {
    const val = Math.exp(-(i * i) * inv2SigmaSq);
    kernel[i + radius] = val;
    kSum += val;
  }
  for (let i = 0; i < size; i++) kernel[i] /= kSum;

  const tmp = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        acc += src[rowOff + clamp(x + k, 0, width - 1)] * kernel[k + radius];
      }
      tmp[rowOff + x] = acc;
    }
  }

  const dst = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        acc += tmp[clamp(y + k, 0, height - 1) * width + x] * kernel[k + radius];
      }
      dst[y * width + x] = acc;
    }
  }
  return dst;
}

/** Joint luminance-edge-guided smoothing so semantic masks hug hair & roofline edges. */
export function edgeGuidedMaskSmooth(mask, lumGuide, width, height) {
  const out = new Float32Array(width * height);
  const sigmaSpace = 1 / (2 * 1.4 * 1.4);
  const sigmaRange = 1 / (2 * 0.08 * 0.08);
  for (let y = 0; y < height; y++) {
    const y0 = y > 0 ? y - 1 : 0;
    const y1 = y < height - 1 ? y + 1 : height - 1;
    for (let x = 0; x < width; x++) {
      const x0 = x > 0 ? x - 1 : 0;
      const x1 = x < width - 1 ? x + 1 : width - 1;
      const p = y * width + x;
      const cL = lumGuide[p];
      let acc = mask[p];
      let wSum = 1.0;

      const add = (ni, d2) => {
        const dl = lumGuide[ni] - cL;
        const w = Math.exp(-d2 * sigmaSpace - dl * dl * sigmaRange);
        acc += mask[ni] * w;
        wSum += w;
      };

      add(y0 * width + x, 1);
      add(y1 * width + x, 1);
      add(y * width + x0, 1);
      add(y * width + x1, 1);
      add(y0 * width + x0, 2);
      add(y0 * width + x1, 2);
      add(y1 * width + x0, 2);
      add(y1 * width + x1, 2);
      out[p] = acc / wSum;
    }
  }
  return out;
}

/**
 * Fast O(N) edge-preserving Guided Filter (He, Sun & Tang) on single-channel Float32Array planes.
 * Separates illumination/base from texture WITHOUT Gaussian halos across strong edges.
 */
export function guidedFilterGray(src, guide, width, height, radius, eps) {
  const n = width * height;
  const r = Math.max(1, Math.min(48, Math.round(radius)));

  const meanI = new Float32Array(n);
  const meanP = new Float32Array(n);
  const corrI = new Float32Array(n);
  const corrIP = new Float32Array(n);
  const ii = new Float32Array(n);
  const ip = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const g = guide[i];
    const p = src[i];
    ii[i] = g * g;
    ip[i] = g * p;
  }

  boxBlur1DPass(guide, meanI, width, height, r);
  boxBlur1DPass(src, meanP, width, height, r);
  boxBlur1DPass(ii, corrI, width, height, r);
  boxBlur1DPass(ip, corrIP, width, height, r);

  const aBuf = ii; // reuse buffers to cut peak allocations
  const bBuf = ip;
  for (let i = 0; i < n; i++) {
    const mI = meanI[i];
    const mP = meanP[i];
    const varI = Math.max(0, corrI[i] - mI * mI);
    const covIP = corrIP[i] - mI * mP;
    const a = covIP / (varI + eps);
    aBuf[i] = a;
    bBuf[i] = mP - a * mI;
  }

  boxBlur1DPass(aBuf, meanI, width, height, r);
  boxBlur1DPass(bBuf, meanP, width, height, r);

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = meanI[i] * guide[i] + meanP[i];
  }
  return out;
}
