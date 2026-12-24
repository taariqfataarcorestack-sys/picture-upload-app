import sharp from "sharp";
import { clamp01, smoothstep } from "./color.js";
import { boxBlur1DPass } from "./filters.js";

/**
 * Builds an Ultra HDR / ISO 21496-1 style JPEG containing:
 *  - Standard SDR base JPEG (compatible everywhere)
 *  - Adobe HDR Gain Map XMP metadata (`hdrgm:Version="1.0"`, `hdrgm:GainMapMax`)
 *  - Multi-Picture Format (MPF) APP2 directory pointing to the appended grayscale gain map
 *
 * Highlights (clouds, sunlight, neon, water speculars) genuinely glow above SDR white
 * on HDR/OLED displays (Chrome, iOS Safari, Android Ultra HDR) while remaining faithful on SDR.
 */
function buildSegment(markerByte, payload) {
  const len = payload.length + 2;
  const out = Buffer.allocUnsafe(4 + payload.length);
  out[0] = 0xff;
  out[1] = markerByte;
  out.writeUInt16BE(len, 2);
  payload.copy(out, 4);
  return out;
}

function buildXmpSegment(gainMapMaxLog2, hdrCapacityMaxLog2) {
  const ns = Buffer.from("http://ns.adobe.com/xap/1.0/\0", "ascii");
  const xml = `<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>` +
    `<x:xmpmeta xmlns:x="adobe:ns:meta/">` +
    `<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">` +
    `<rdf:Description rdf:about="" ` +
    `xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" ` +
    `xmlns:Container="http://ns.google.com/photos/1.0/container/" ` +
    `xmlns:Item="http://ns.google.com/photos/1.0/container/item/" ` +
    `hdrgm:Version="1.0" ` +
    `hdrgm:GainMapMin="0.0" ` +
    `hdrgm:GainMapMax="${gainMapMaxLog2.toFixed(3)}" ` +
    `hdrgm:Gamma="1.0" ` +
    `hdrgm:OffsetSDR="0.015625" ` +
    `hdrgm:OffsetHDR="0.015625" ` +
    `hdrgm:HDRCapacityMin="0.0" ` +
    `hdrgm:HDRCapacityMax="${hdrCapacityMaxLog2.toFixed(3)}" ` +
    `hdrgm:BaseRenditionIsHDR="False">` +
    `<Container:Directory><rdf:Seq>` +
    `<rdf:li rdf:parseType="Resource"><Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/></rdf:li>` +
    `<rdf:li rdf:parseType="Resource"><Container:Item Item:Semantic="GainMap" Item:Mime="image/jpeg" Item:Length="__GM_LEN__"/></rdf:li>` +
    `</rdf:Seq></Container:Directory>` +
    `</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>`;
  return { ns, xml };
}

function buildMpfSegment(primarySize, gainMapSize, gmOffsetFromMpHeader) {
  // Big-endian TIFF-like MPF APP2 payload ("MPF\0" + 8-byte header + MP Index IFD)
  const payload = Buffer.alloc(88, 0);
  payload.write("MPF\0", 0, "ascii");
  const tiff = 4;
  payload.write("MM", tiff, "ascii");
  payload.writeUInt16BE(0x002a, tiff + 2);
  payload.writeUInt32BE(8, tiff + 4); // IFD0 offset

  const ifd = tiff + 8;
  payload.writeUInt16BE(3, ifd); // 3 entries

  // Tag 0xB000: MPFVersion "0100"
  const e0 = ifd + 2;
  payload.writeUInt16BE(0xb000, e0);
  payload.writeUInt16BE(7, e0 + 2); // UNDEFINED
  payload.writeUInt32BE(4, e0 + 4);
  payload.write("0100", e0 + 8, "ascii");

  // Tag 0xB001: NumberOfImages = 2
  const e1 = e0 + 12;
  payload.writeUInt16BE(0xb001, e1);
  payload.writeUInt16BE(4, e1 + 2); // LONG
  payload.writeUInt32BE(1, e1 + 4);
  payload.writeUInt32BE(2, e1 + 8);

  // Tag 0xB002: MPEntry (2 * 16 = 32 bytes)
  const mpEntryOff = ifd + 2 + 36 + 4; // offset relative to tiff start
  const e2 = e1 + 12;
  payload.writeUInt16BE(0xb002, e2);
  payload.writeUInt16BE(7, e2 + 2); // UNDEFINED
  payload.writeUInt32BE(32, e2 + 4);
  payload.writeUInt32BE(mpEntryOff - tiff, e2 + 8);

  // Next IFD = 0
  payload.writeUInt32BE(0, e2 + 12);

  // Image 1 (Primary): Baseline JPEG
  payload.writeUInt32BE(0x20030000, mpEntryOff); // attribute
  payload.writeUInt32BE(primarySize, mpEntryOff + 4);
  payload.writeUInt32BE(0, mpEntryOff + 8); // primary offset = 0

  // Image 2 (GainMap)
  payload.writeUInt32BE(0x00000000, mpEntryOff + 16);
  payload.writeUInt32BE(gainMapSize, mpEntryOff + 20);
  payload.writeUInt32BE(gmOffsetFromMpHeader, mpEntryOff + 24);

  return buildSegment(0xe2, payload);
}

/**
 * Injects an HDR Gain Map into an SDR JPEG derived from the enhanced RGB pixels.
 */
export async function encodeUltraHdrJpeg(baseJpegBuf, enhancedRgbBuf, width, height, scene = {}) {
  const n = width * height;
  const lum = new Float32Array(n);
  const gmRaw = new Float32Array(n);

  // Choose peak HDR headroom (stops above SDR white) tailored to scene type:
  // Neon / sunlit HDR / bright daylight glow naturally up to ~1.6-2.0 stops.
  const gainMapMaxLog2 = scene.isIntentionalNight ? 1.8 : scene.sceneProfile === "high_contrast_hdr" ? 1.7 : 1.35;
  const hdrCapacityMaxLog2 = gainMapMaxLog2;

  for (let i = 0; i < n; i++) {
    const d = i * 3;
    const r = enhancedRgbBuf[d] / 255;
    const g = enhancedRgbBuf[d + 1] / 255;
    const b = enhancedRgbBuf[d + 2] / 255;
    const l = r * 0.2126 + g * 0.7152 + b * 0.0722;
    const maxC = Math.max(r, g, b);
    const sat = maxC > 0.01 ? (maxC - Math.min(r, g, b)) / maxC : 0;
    lum[i] = l;

    // Emphasize bright highlights, clouds, sunlit speculars & saturated neon signs
    const specular = smoothstep(0.60, 0.98, l);
    const neonGlow = smoothstep(0.50, 0.92, maxC) * smoothstep(0.45, 0.90, sat) * (scene.isIntentionalNight ? 1.0 : 0.45);
    gmRaw[i] = clamp01(Math.max(specular * specular * 0.95, neonGlow * 0.88));
  }

  // Softly blur gain map so HDR glow transitions smoothly without banding or halo seams
  const gmBlur = new Float32Array(n);
  const blurR = Math.max(2, Math.min(8, Math.round(Math.min(width, height) / 140)));
  boxBlur1DPass(gmRaw, gmBlur, width, height, blurR);

  const gmBytes = Buffer.allocUnsafe(n);
  for (let i = 0; i < n; i++) {
    gmBytes[i] = Math.round(clamp01(gmBlur[i]) * 255);
  }

  // Half-resolution grayscale gain-map JPEG keeps file size compact (~8-15% overhead)
  const gmW = Math.max(16, Math.round(width / 2));
  const gmH = Math.max(16, Math.round(height / 2));
  const gainMapJpeg = await sharp(gmBytes, { raw: { width, height, channels: 1 } })
    .resize(gmW, gmH, { fit: "fill", kernel: "cubic" })
    .jpeg({ quality: 88 })
    .toBuffer();

  // Verify base JPEG starts with SOI (FF D8)
  if (!baseJpegBuf || baseJpegBuf.length < 4 || baseJpegBuf[0] !== 0xff || baseJpegBuf[1] !== 0xd8) {
    return { buffer: baseJpegBuf, isUltraHdr: false, gainMapMaxLog2: 0 };
  }

  // Build XMP segment with exact gain-map length
  const { ns, xml } = buildXmpSegment(gainMapMaxLog2, hdrCapacityMaxLog2);
  const finalXml = Buffer.from(xml.replace("__GM_LEN__", String(gainMapJpeg.length)), "utf8");
  const xmpSeg = buildSegment(0xe1, Buffer.concat([ns, finalXml]));

  // Compute MPF offsets precisely relative to MPF payload start ("MPF\0" + 4 = tiffBase)
  const restOfBase = baseJpegBuf.subarray(2);
  const mpfPlaceholderLen = 92; // 4 header + 88 payload
  const primarySize = 2 + xmpSeg.length + mpfPlaceholderLen + restOfBase.length;
  const gmOffsetFromMpHeader = mpfPlaceholderLen - 8 + restOfBase.length; // offset from TIFF header in APP2
  const mpfSeg = buildMpfSegment(primarySize, gainMapJpeg.length, gmOffsetFromMpHeader);

  const combined = Buffer.concat([
    baseJpegBuf.subarray(0, 2),
    xmpSeg,
    mpfSeg,
    restOfBase,
    gainMapJpeg,
  ]);

  return {
    buffer: combined,
    isUltraHdr: true,
    gainMapMaxLog2,
    gainMapBytes: gainMapJpeg.length,
  };
}
