import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/** Maximum accepted image pixel count (24 MP). */
export const MAX_IMAGE_PIXELS = 24_000_000;

const TILE_SIZE = 256;
const TILE_OVERLAP = 32;
const ESR_TILE_SIZE = 192;
const ESR_TILE_OVERLAP = 16;
const ESR_MAX_WORKING_SIDE = 960;
const MAX_4K_SIDE = 3840;
const RETINEX_BORDER_PAD = 8;


const MODEL_DIR = path.join(__dirname, "..", "..", "models");
export const ZERO_DCE_MODEL_PATH = path.join(MODEL_DIR, "zero-dce-pp.onnx");
export const RETINEX_MODEL_PATH = path.join(MODEL_DIR, "retinexformer.onnx");
export const SCENE_MODEL_PATH = path.join(MODEL_DIR, "segformer_ade20k_quantized.onnx");
export const DETAIL_MODEL_PATH = path.join(MODEL_DIR, "realesr-general-x4v3.onnx");

export const SUPPORTED_FORMATS = new Set(["jpeg", "png", "gif", "webp", "avif", "heif", "tiff", "tif"]);
export const BAYER_8X8 = new Float32Array([
  0, 48, 12, 60, 3, 51, 15, 63,
  32, 16, 44, 28, 35, 19, 47, 31,
  8, 56, 4, 52, 11, 59, 7, 55,
  40, 24, 36, 20, 43, 27, 39, 23,
  2, 50, 14, 62, 1, 49, 13, 61,
  34, 18, 46, 30, 33, 17, 45, 29,
  10, 58, 6, 54, 9, 57, 5, 53,
  42, 26, 38, 22, 41, 25, 37, 21,
]);


export {
  TILE_SIZE,
  TILE_OVERLAP,
  ESR_TILE_SIZE,
  ESR_TILE_OVERLAP,
  ESR_MAX_WORKING_SIDE,
  MAX_4K_SIDE,
  RETINEX_BORDER_PAD,
};

export class ImageProcessingError extends Error {
  constructor(message) {
    super(message);
    this.name = "ImageProcessingError";
  }
}

/** Raised for unreadable or unsupported image formats (HTTP 415). */
export class UnsupportedImageError extends ImageProcessingError {
  constructor(message) {
    super(message);
    this.name = "UnsupportedImageError";
  }
}

/** Raised when decoded dimensions exceed MAX_IMAGE_PIXELS (HTTP 413). */
export class ImageTooLargeError extends ImageProcessingError {
  constructor(message) {
    super(message);
    this.name = "ImageTooLargeError";
  }
}

