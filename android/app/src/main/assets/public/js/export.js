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

export async function readServiceError(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const payload = await response.json();
    if (typeof payload.detail === "string") return payload.detail;
  }
  return `Service returned HTTP ${response.status}.`;
}
