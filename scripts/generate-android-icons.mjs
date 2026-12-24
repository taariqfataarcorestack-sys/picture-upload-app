import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";

const ROOT = process.cwd();
const RES_DIR = path.join(ROOT, "android", "app", "src", "main", "res");

function buildIconSvg(size, { round = false, foreground = false } = {}) {
  const cx = size / 2;
  const cy = size / 2;
  const outerR = foreground ? size * 0.28 : size * 0.36;
  const innerR = outerR * 0.66;
  const stroke = Math.max(2, Math.round(size * 0.032));
  const tickLen = outerR * 0.24;
  const clip = round
    ? `<clipPath id="c"><circle cx="${cx}" cy="${cy}" r="${size / 2}"/></clipPath>`
    : `<clipPath id="c"><rect width="${size}" height="${size}" rx="${Math.round(size * 0.22)}"/></clipPath>`;

  const bg = foreground
    ? ""
    : `<rect width="${size}" height="${size}" fill="#0A0B0E"/>
       <radialGradient id="g" cx="50%" cy="42%" r="60%">
         <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.28"/>
         <stop offset="100%" stop-color="#0A0B0E" stop-opacity="0"/>
       </radialGradient>
       <rect width="${size}" height="${size}" fill="url(#g)"/>`;

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
    <defs>${clip}</defs>
    <g clip-path="${foreground ? "" : "url(#c)"}">
      ${bg}
      <circle cx="${cx}" cy="${cy}" r="${outerR}" fill="none" stroke="#F59E0B" stroke-width="${stroke}" stroke-dasharray="${Math.round(outerR * 0.42)} ${Math.round(outerR * 0.2)}" opacity="0.95"/>
      <circle cx="${cx}" cy="${cy}" r="${innerR}" fill="none" stroke="#F8FAFC" stroke-width="${Math.max(1.5, stroke * 0.68)}" opacity="0.72"/>
      <circle cx="${cx}" cy="${cy}" r="${innerR * 0.36}" fill="#F59E0B"/>
      <line x1="${cx}" y1="${cy - outerR - tickLen * 0.55}" x2="${cx}" y2="${cy - outerR + tickLen * 0.35}" stroke="#F8FAFC" stroke-width="${stroke * 0.65}" stroke-linecap="round"/>
      <line x1="${cx}" y1="${cy + outerR - tickLen * 0.35}" x2="${cx}" y2="${cy + outerR + tickLen * 0.55}" stroke="#F8FAFC" stroke-width="${stroke * 0.65}" stroke-linecap="round"/>
      <line x1="${cx - outerR - tickLen * 0.55}" y1="${cy}" x2="${cx - outerR + tickLen * 0.35}" y2="${cy}" stroke="#F8FAFC" stroke-width="${stroke * 0.65}" stroke-linecap="round"/>
      <line x1="${cx + outerR - tickLen * 0.35}" y1="${cy}" x2="${cx + outerR + tickLen * 0.55}" y2="${cy}" stroke="#F8FAFC" stroke-width="${stroke * 0.65}" stroke-linecap="round"/>
    </g>
  </svg>`;
}

const DENSITIES = [
  ["mipmap-mdpi", 48, 108],
  ["mipmap-hdpi", 72, 162],
  ["mipmap-xhdpi", 96, 216],
  ["mipmap-xxhdpi", 144, 324],
  ["mipmap-xxxhdpi", 192, 432],
];

for (const [dir, iconSize, fgSize] of DENSITIES) {
  const outDir = path.join(RES_DIR, dir);
  fs.mkdirSync(outDir, { recursive: true });
  await sharp(Buffer.from(buildIconSvg(iconSize)))
    .png()
    .toFile(path.join(outDir, "ic_launcher.png"));
  await sharp(Buffer.from(buildIconSvg(iconSize, { round: true })))
    .png()
    .toFile(path.join(outDir, "ic_launcher_round.png"));
  await sharp(Buffer.from(buildIconSvg(fgSize, { foreground: true })))
    .png()
    .toFile(path.join(outDir, "ic_launcher_foreground.png"));
}

const bgXmlPath = path.join(RES_DIR, "values", "ic_launcher_background.xml");
fs.writeFileSync(
  bgXmlPath,
  `<?xml version="1.0" encoding="utf-8"?>\n<resources>\n    <color name="ic_launcher_background">#0A0B0E</color>\n</resources>\n`,
  "utf8",
);

console.log("Generated Picture Studio Android launcher icons.");
