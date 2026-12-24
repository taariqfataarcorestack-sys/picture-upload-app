export function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error(`Could not create ${type} export.`));
    }, type, quality);
  });
}

export async function createPngBlob(jpegBlob) {
  const bitmap = await createImageBitmap(jpegBlob);
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  try {
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not prepare PNG export.");
    context.drawImage(bitmap, 0, 0);
    return await canvasToBlob(canvas, "image/png");
  } finally {
    bitmap.close();
    canvas.width = 1;
    canvas.height = 1;
  }
}

export async function createWebpBlob(jpegBlob, quality = 0.95) {
  const bitmap = await createImageBitmap(jpegBlob);
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  try {
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not prepare WebP export.");
    context.drawImage(bitmap, 0, 0);
    return await canvasToBlob(canvas, "image/webp", quality);
  } finally {
    bitmap.close();
    canvas.width = 1;
    canvas.height = 1;
  }
}

export async function copyImageToClipboard(pngBlob) {
  if (!navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
    throw new Error("Clipboard image copy isn't supported in this browser.");
  }
  await navigator.clipboard.write([new ClipboardItem({ "image/png": pngBlob })]);
}

export async function createComparisonCardBlob(origUrl, enhUrl, subtitle = "") {
  const loadImg = (url) =>
    new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not load image for comparison card."));
      img.src = url;
    });
  const [origImg, enhImg] = await Promise.all([loadImg(origUrl), loadImg(enhUrl)]);
  const maxPanelW = 960;
  const aspect = enhImg.naturalHeight / Math.max(1, enhImg.naturalWidth);
  const panelW = Math.min(maxPanelW, Math.max(480, enhImg.naturalWidth));
  const panelH = Math.round(panelW * aspect);
  const pad = 28;
  const gap = 16;
  const headerH = 56;
  const footerH = 40;
  const canvas = document.createElement("canvas");
  canvas.width = panelW * 2 + pad * 2 + gap;
  canvas.height = panelH + headerH + footerH;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Could not render comparison card.");

  ctx.fillStyle = "#0A0B0E";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.fillStyle = "#F4F5F7";
  ctx.font = '700 22px system-ui, -apple-system, sans-serif';
  ctx.fillText("Picture Studio", pad, 36);

  if (subtitle) {
    ctx.fillStyle = "#9398A8";
    ctx.font = '500 14px ui-monospace, monospace';
    ctx.textAlign = "right";
    ctx.fillText(subtitle.slice(0, 96), canvas.width - pad, 35);
    ctx.textAlign = "left";
  }

  ctx.drawImage(origImg, pad, headerH, panelW, panelH);
  ctx.drawImage(enhImg, pad + panelW + gap, headerH, panelW, panelH);

  ctx.fillStyle = "#9398A8";
  ctx.font = '600 14px system-ui, -apple-system, sans-serif';
  ctx.fillText("Original", pad + 6, headerH + panelH + 26);

  ctx.fillStyle = "#E8B84B";
  ctx.fillText("Enhanced", pad + panelW + gap + 6, headerH + panelH + 26);

  try {
    return await canvasToBlob(canvas, "image/jpeg", 0.94);
  } finally {
    canvas.width = 1;
    canvas.height = 1;
  }
}

export async function computeHistogramMetrics(origUrl, enhUrl) {
  const load = (url) =>
    new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not sample image."));
      img.src = url;
    });
  const [oImg, eImg] = await Promise.all([load(origUrl), load(enhUrl)]);
  const w = Math.min(256, Math.max(64, oImg.naturalWidth));
  const h = Math.max(48, Math.round((w * oImg.naturalHeight) / Math.max(1, oImg.naturalWidth)));
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;

  ctx.drawImage(oImg, 0, 0, w, h);
  const oData = ctx.getImageData(0, 0, w, h).data;
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(eImg, 0, 0, w, h);
  const eData = ctx.getImageData(0, 0, w, h).data;
  c.width = 1;
  c.height = 1;

  const n = w * h;
  const origHist = new Uint32Array(64);
  const enhHist = new Uint32Array(64);
  const o256 = new Uint32Array(256);
  const e256 = new Uint32Array(256);
  let oSum = 0;
  let eSum = 0;
  let oHi = 0;
  let eHi = 0;
  for (let i = 0; i < n; i++) {
    const s = i * 4;
    const oL = 0.2126 * oData[s] + 0.7152 * oData[s + 1] + 0.0722 * oData[s + 2];
    const eL = 0.2126 * eData[s] + 0.7152 * eData[s + 1] + 0.0722 * eData[s + 2];
    const o8 = Math.max(0, Math.min(255, Math.round(oL)));
    const e8 = Math.max(0, Math.min(255, Math.round(eL)));
    oSum += oL;
    eSum += eL;
    o256[o8]++;
    e256[e8]++;
    origHist[o8 >> 2]++;
    enhHist[e8 >> 2]++;
    if (o8 >= 252) oHi++;
    if (e8 >= 252) eHi++;
  }
  const pct = (hist, q) => {
    const t = n * q;
    let acc = 0;
    for (let i = 0; i < 256; i++) {
      acc += hist[i];
      if (acc >= t) return i;
    }
    return 255;
  };
  let maxBin = 1;
  for (let i = 0; i < 64; i++) {
    if (origHist[i] > maxBin) maxBin = origHist[i];
    if (enhHist[i] > maxBin) maxBin = enhHist[i];
  }
  return {
    origMean: Number((oSum / n).toFixed(1)),
    enhMean: Number((eSum / n).toFixed(1)),
    origDR: pct(o256, 0.9) - pct(o256, 0.1),
    enhDR: pct(e256, 0.9) - pct(e256, 0.1),
    origHiClip: Number(((oHi / n) * 100).toFixed(2)),
    enhHiClip: Number(((eHi / n) * 100).toFixed(2)),
    origHist: Array.from(origHist, (v) => Math.round((v / maxBin) * 100)),
    enhHist: Array.from(enhHist, (v) => Math.round((v / maxBin) * 100)),
  };
}

export async function readServiceError(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const payload = await response.json();
    if (typeof payload.detail === "string") return payload.detail;
  }
  return `Service returned HTTP ${response.status}.`;
}
