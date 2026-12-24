/**
 * Lightweight zero-dependency EXIF TIFF/IFD parser for `sharp().metadata().exif`.
 * Extracts camera make/model, focal length, aperture, shutter speed, ISO, and
 * derives sensor-calibrated denoise & optical sharpening bias multipliers.
 */

function readU16(buf, off, le) {
  if (off < 0 || off + 2 > buf.length) return 0;
  return le ? buf.readUInt16LE(off) : buf.readUInt16BE(off);
}

function readU32(buf, off, le) {
  if (off < 0 || off + 4 > buf.length) return 0;
  return le ? buf.readUInt32LE(off) : buf.readUInt32BE(off);
}

function readRational(buf, off, le) {
  const num = readU32(buf, off, le);
  const den = readU32(buf, off + 4, le);
  if (!den) return null;
  return num / den;
}

function readAscii(buf, off, count) {
  if (off < 0 || count <= 0 || off + count > buf.length) return "";
  return buf
    .subarray(off, off + count)
    .toString("utf8")
    .replace(/\0+$/g, "")
    .trim();
}

function parseIfd(buf, tiffBase, ifdOffset, le, out, isExifSub = false) {
  if (ifdOffset <= 0 || tiffBase + ifdOffset + 2 > buf.length) return;
  const count = Math.min(256, readU16(buf, tiffBase + ifdOffset, le));
  for (let i = 0; i < count; i++) {
    const entry = tiffBase + ifdOffset + 2 + i * 12;
    if (entry + 12 > buf.length) break;
    const tag = readU16(buf, entry, le);
    const type = readU16(buf, entry + 2, le);
    const numValues = readU32(buf, entry + 4, le);
    const valOffField = entry + 8;
    const valOffset = tiffBase + readU32(buf, valOffField, le);

    if (!isExifSub) {
      if (tag === 0x010f && type === 2) out.make = readAscii(buf, numValues <= 4 ? valOffField : valOffset, numValues);
      else if (tag === 0x0110 && type === 2) out.model = readAscii(buf, numValues <= 4 ? valOffField : valOffset, numValues);
      else if (tag === 0x8769) {
        const subOff = readU32(buf, valOffField, le);
        parseIfd(buf, tiffBase, subOff, le, out, true);
      }
    } else {
      if (tag === 0x829a && type === 5) out.exposureTime = readRational(buf, valOffset, le);
      else if (tag === 0x829d && type === 5) out.fNumber = readRational(buf, valOffset, le);
      else if ((tag === 0x8827 || tag === 0x8832) && type === 3) {
        out.iso = readU16(buf, valOffField, le) || out.iso;
      } else if (tag === 0x8827 && type === 4) {
        out.iso = readU32(buf, valOffField, le) || out.iso;
      } else if (tag === 0x920a && type === 5) out.focalLength = readRational(buf, valOffset, le);
      else if (tag === 0xa434 && type === 2) {
        out.lensModel = readAscii(buf, numValues <= 4 ? valOffField : valOffset, numValues);
      }
    }
  }
}

function formatShutter(sec) {
  if (!Number.isFinite(sec) || sec <= 0) return null;
  if (sec >= 0.5) return `${sec.toFixed(sec >= 10 ? 0 : 1)}s`;
  return `1/${Math.max(1, Math.round(1 / sec))}s`;
}

/**
 * Parses `metadata.exif` Buffer (with or without leading `Exif\0\0` header).
 */
export function parseExifProfile(exifBuf) {
  const empty = {
    present: false,
    make: null,
    model: null,
    lensModel: null,
    iso: null,
    fNumber: null,
    exposureTime: null,
    focalLength: null,
    summary: null,
    denoiseBias: 1.0,
    sharpenBias: 1.0,
    isHighIso: false,
    isLowIsoDaylight: false,
  };
  if (!exifBuf || !Buffer.isBuffer(exifBuf) || exifBuf.length < 14) return empty;

  let tiffBase = 0;
  if (exifBuf.subarray(0, 6).toString("ascii") === "Exif\0\0") {
    tiffBase = 6;
  }
  if (tiffBase + 8 > exifBuf.length) return empty;

  const endian = exifBuf.subarray(tiffBase, tiffBase + 2).toString("ascii");
  if (endian !== "II" && endian !== "MM") return empty;
  const le = endian === "II";
  if (readU16(exifBuf, tiffBase + 2, le) !== 42) return empty;

  const firstIfd = readU32(exifBuf, tiffBase + 4, le);
  const parsed = {};
  parseIfd(exifBuf, tiffBase, firstIfd, le, parsed, false);

  const iso = Number.isFinite(parsed.iso) && parsed.iso > 0 ? Math.round(parsed.iso) : null;
  const fNumber = Number.isFinite(parsed.fNumber) && parsed.fNumber > 0 ? parsed.fNumber : null;
  const focalLength = Number.isFinite(parsed.focalLength) && parsed.focalLength > 0 ? parsed.focalLength : null;
  const exposureTime = Number.isFinite(parsed.exposureTime) && parsed.exposureTime > 0 ? parsed.exposureTime : null;
  const model = parsed.model || null;
  const make = parsed.make || null;
  const lensModel = parsed.lensModel || null;

  const parts = [];
  if (model) parts.push(model);
  else if (make) parts.push(make);
  if (focalLength) parts.push(`${Math.round(focalLength)}mm`);
  if (fNumber) parts.push(`f/${fNumber.toFixed(1).replace(/\.0$/, "")}`);
  const shutter = formatShutter(exposureTime);
  if (shutter) parts.push(shutter);
  if (iso) parts.push(`ISO ${iso}`);

  // Sensor-aware denoise & optical sharpening calibration:
  // - ISO <= 125: crisp daylight sensor — preserve micro-grain, freckles & leaves
  // - ISO >= 800: noisy real sensor — gently reinforce chroma/luma denoise floor
  let denoiseBias = 1.0;
  let sharpenBias = 1.0;
  let isHighIso = false;
  let isLowIsoDaylight = false;
  if (iso !== null) {
    if (iso <= 125) {
      isLowIsoDaylight = true;
      denoiseBias = 0.72;
      sharpenBias = 1.08;
    } else if (iso <= 400) {
      denoiseBias = 0.90;
      sharpenBias = 1.03;
    } else if (iso >= 3200) {
      isHighIso = true;
      denoiseBias = 1.38;
      sharpenBias = 0.88;
    } else if (iso >= 800) {
      isHighIso = true;
      denoiseBias = 1.20;
      sharpenBias = 0.94;
    }
  }
  // Wide apertures (f/1.4 - f/2.0) often have slightly softer corner MTF
  if (fNumber !== null && fNumber <= 2.0) {
    sharpenBias *= 1.04;
  }

  const present = parts.length > 0;
  return {
    present,
    make,
    model,
    lensModel,
    iso,
    fNumber,
    exposureTime,
    focalLength,
    summary: present ? parts.join(" · ") : null,
    denoiseBias,
    sharpenBias,
    isHighIso,
    isLowIsoDaylight,
  };
}
