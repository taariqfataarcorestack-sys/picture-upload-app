import { GoogleGenAI } from "@google/genai";
import sharp from "sharp";
import { normalizeEnhanceOptions } from "./dehaze.js";

const DIRECTOR_MODEL = "gemini-helium";
const DIRECTOR_MAX_SIDE = 512;

export class DirectorConfigError extends Error {
  constructor(message) {
    super(message);
    this.name = "DirectorConfigError";
  }
}

export class DirectorApiError extends Error {
  constructor(message, status = 502) {
    super(message);
    this.name = "DirectorApiError";
    this.status = status;
  }
}

let cachedClient = null;
let cachedKey = "";

function getGeminiClient() {
  const apiKey = (process.env.GEMINI_API_KEY || "").trim();
  if (!apiKey) {
    throw new DirectorConfigError(
      "AI Director requires a Gemini API key configured in Settings > Secrets.",
    );
  }
  if (!cachedClient || cachedKey !== apiKey) {
    cachedClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { "User-Agent": "aistudio-build" } },
    });
    cachedKey = apiKey;
  }
  return cachedClient;
}

const DIRECTOR_SYSTEM_INSTRUCTION = `You are a master computational photographer and darkroom colorist reviewing a photo before it enters a deterministic, non-generative enhancement pipeline.
Choose the single best preset style and fine slider recipe so the output looks authentically better than a modern flagship smartphone photo:
- Keep true blacks deep and velvety (never lift night walls, black shirts, or dark shadows into pale gray haze).
- On backlit portraits or golden-hour scenes, preserve warm sunset ambiance and avoid over-brightening faces.
- On macro shots with smooth bokeh backgrounds, avoid positive dehaze (keep bokeh airy and luminous).
- Only use positive dehaze (>10) when genuine atmospheric fog, mist, or washed-out distance haze is visible.
- Keep noise clean positive on grainy/night photos, modest/zero on clean daylight photos, and negative only if the photo is very crisp and filmic grain should stay intact.
- Keep sharpness positive on slightly soft fur, feathers, architecture, or macro subjects; keep low/zero on portraits with prominent skin or noisy night shots.
- Keep vibrance restrained (-15 to +25 usually) so skin stays natural and neon signs never clip.
- Return a concise 1-sentence reason (under 130 characters) explaining the visual decision in plain English.`;

const DIRECTOR_RESPONSE_SCHEMA = {
  type: "object",
  properties: {
    style: {
      type: "string",
      enum: ["auto", "natural", "crisp", "portrait", "night", "vivid"],
      description: "Best photographic style preset for this image.",
    },
    clean: {
      type: "integer",
      description: "Noise clean adjustment from -100 to 100.",
    },
    sharpness: {
      type: "integer",
      description: "Lens PSF sharpening adjustment from -100 to 100.",
    },
    shadows: {
      type: "integer",
      description: "Shadow lift/anchor adjustment from -100 to 100. Use negative values to deepen muddy/hazy blacks.",
    },
    vibrance: {
      type: "integer",
      description: "Natural vibrance adjustment from -100 to 100.",
    },
    dehaze: {
      type: "integer",
      description: "Atmospheric dehaze adjustment from -100 to 100. Keep 0 for clean scenes or macro bokeh.",
    },
    reason: {
      type: "string",
      description: "One short plain-English sentence explaining what you saw and why you chose these settings.",
    },
  },
  required: ["style", "clean", "sharpness", "shadows", "vibrance", "dehaze", "reason"],
};

function sanitizeReason(raw) {
  if (typeof raw !== "string") return "Balanced tone, contrast, and detail for this scene.";
  const cleaned = raw.replace(/\s+/g, " ").trim();
  if (!cleaned) return "Balanced tone, contrast, and detail for this scene.";
  return cleaned.length > 150 ? `${cleaned.slice(0, 147)}...` : cleaned;
}

function mapUpstreamError(err) {
  const status = Number(err?.status || err?.statusCode || 0);
  const msg = String(err?.message || "");
  if (status === 403 || /PERMISSION_DENIED/i.test(msg)) {
    return new DirectorApiError(
      "AI Director could not access the Gemini API. Check the API key in Settings > Secrets.",
      403,
    );
  }
  if (status === 400 && /API_KEY_INVALID/i.test(msg)) {
    return new DirectorApiError(
      "The configured Gemini API key is invalid. Check it in Settings > Secrets.",
      400,
    );
  }
  if (status === 429 || /RESOURCE_EXHAUSTED/i.test(msg)) {
    return new DirectorApiError(
      "AI Director quota was reached. Try again shortly or upgrade the API key tier in Settings > Secrets.",
      429,
    );
  }
  return new DirectorApiError(
    "AI Director could not analyze this photo right now. Please try again.",
    status >= 400 && status < 600 ? status : 502,
  );
}

/**
 * Inspects a compact preview of the photo with Gemini Vision (server-side)
 * and returns strictly validated enhancement preset + slider parameters.
 */
export async function analyzePhotoWithDirector(imageBytes) {
  const ai = getGeminiClient();

  const thumbBuf = await sharp(imageBytes, { limitInputPixels: 24_000_000, pages: 1 })
    .rotate()
    .toColorspace("srgb")
    .resize(DIRECTOR_MAX_SIDE, DIRECTOR_MAX_SIDE, { fit: "inside", withoutEnlargement: true })
    .jpeg({ quality: 84, chromaSubsampling: "4:2:0" })
    .toBuffer();

  const base64Image = thumbBuf.toString("base64");

  let interaction;
  let lastErr = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      interaction = await ai.interactions.create({
        model: DIRECTOR_MODEL,
        store: false,
        system_instruction: DIRECTOR_SYSTEM_INSTRUCTION,
        generation_config: { thinking_level: "low" },
        input: [
          {
            type: "image",
            mime_type: "image/jpeg",
            data: base64Image,
          },
          {
            type: "text",
            text: "Inspect this photograph and return the optimal non-generative enhancement recipe JSON.",
          },
        ],
        response_format: {
          type: "text",
          mime_type: "application/json",
          schema: DIRECTOR_RESPONSE_SCHEMA,
        },
      });
      lastErr = null;
      break;
    } catch (err) {
      lastErr = err;
      const status = Number(err?.status || err?.statusCode || 0);
      const retryable = status === 503 || status === 500 || status === 504;
      if (!retryable || attempt === 1) break;
      await new Promise((r) => setTimeout(r, 450 * (attempt + 1)));
    }
  }

  if (lastErr) {
    throw mapUpstreamError(lastErr);
  }

  const rawText = interaction?.output_text?.trim();
  if (!rawText) {
    throw new DirectorApiError("AI Director returned an empty response.", 502);
  }

  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    throw new DirectorApiError("AI Director returned unreadable settings.", 502);
  }

  const normalized = normalizeEnhanceOptions({
    style: parsed.style,
    adjustments: {
      clean: parsed.clean,
      sharpness: parsed.sharpness,
      shadows: parsed.shadows,
      vibrance: parsed.vibrance,
      dehaze: parsed.dehaze,
    },
  });

  return {
    style: normalized.style,
    styleLabel: normalized.styleLabel,
    adjustments: normalized.adjustments,
    reason: sanitizeReason(parsed.reason),
    model: DIRECTOR_MODEL,
  };
}
