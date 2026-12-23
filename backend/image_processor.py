from dataclasses import dataclass
from io import BytesIO
import logging
import os
from pathlib import Path
import threading
import time
from typing import Callable

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_PIXELS = 24_000_000
MODEL_DIR = Path(__file__).resolve().parent / "models"
SCENE_MODEL_PATH = MODEL_DIR / "segformer_ade20k_quantized.onnx"
PERSON_MODEL_PATH = MODEL_DIR / "selfie_multiclass_256x256.tflite"
DENOISE_MODEL_PATH = MODEL_DIR / "nafnet_sidd_width32_fp16.onnx"
SUPPORTED_FORMATS = {"JPEG", "PNG", "GIF", "WEBP"}
NAFNET_TILE_SIZE = 256
NAFNET_TILE_OVERLAP = 32
logger = logging.getLogger("picture_service.processor")
ProgressCallback = Callable[[str, str, float | None], None]


class ImageProcessingError(Exception):
    """An image is readable but cannot be processed safely."""


class UnsupportedImageError(ImageProcessingError):
    """The uploaded image format is not supported."""


class ImageTooLargeError(ImageProcessingError):
    """The decoded image exceeds the service's pixel limit."""


class ImageModelError(ImageProcessingError):
    """A bundled local image model could not be loaded or run."""


@dataclass(frozen=True)
class ProcessedImage:
    data: bytes
    width: int
    height: int
    mean_abs_change: float
    changed_pixels_percent: float


_scene_session = None
_scene_session_lock = threading.Lock()
_denoise_session = None
_denoise_session_lock = threading.Lock()
_person_segmenter = None
_person_segmenter_lock = threading.Lock()


def _notify(progress_callback, stage, status, percent=None):
    if progress_callback is not None:
        progress_callback(stage, status, percent)


def _runtime_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return options


def _get_scene_session():
    global _scene_session
    if _scene_session is not None:
        return _scene_session

    with _scene_session_lock:
        if _scene_session is not None:
            return _scene_session
        if not SCENE_MODEL_PATH.is_file():
            raise ImageModelError(f"The bundled scene model is missing: {SCENE_MODEL_PATH.name}")
        try:
            logger.info("Loading bundled scene model %s", SCENE_MODEL_PATH.name)
            available = set(ort.get_available_providers())
            providers = [
                provider
                for provider in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                if provider in available
            ]
            if not providers:
                raise RuntimeError("ONNX Runtime has no usable execution provider.")
            _scene_session = ort.InferenceSession(
                str(SCENE_MODEL_PATH),
                sess_options=_runtime_options(),
                providers=providers,
            )
            logger.info(
                "Scene model ready: providers=%s input=%s outputs=%s",
                _scene_session.get_providers(),
                [(item.name, item.shape, item.type) for item in _scene_session.get_inputs()],
                [(item.name, item.shape, item.type) for item in _scene_session.get_outputs()],
            )
        except ImageModelError:
            raise
        except Exception as error:
            logger.exception("Failed to load the bundled scene model")
            raise ImageModelError("Could not load the bundled scene model.") from error
    return _scene_session


def _get_denoise_session():
    global _denoise_session
    if _denoise_session is not None:
        return _denoise_session

    with _denoise_session_lock:
        if _denoise_session is not None:
            return _denoise_session
        if not DENOISE_MODEL_PATH.is_file():
            raise ImageModelError(f"The bundled denoising model is missing: {DENOISE_MODEL_PATH.name}")
        try:
            logger.info("Loading bundled NAFNet-SIDD denoiser %s", DENOISE_MODEL_PATH.name)
            _denoise_session = ort.InferenceSession(
                str(DENOISE_MODEL_PATH),
                sess_options=_runtime_options(),
                providers=["CPUExecutionProvider"],
            )
            inputs = _denoise_session.get_inputs()
            outputs = _denoise_session.get_outputs()
            if (
                len(inputs) != 1
                or len(outputs) != 1
                or inputs[0].shape != [1, 3, NAFNET_TILE_SIZE, NAFNET_TILE_SIZE]
                or outputs[0].shape != [1, 3, NAFNET_TILE_SIZE, NAFNET_TILE_SIZE]
            ):
                raise RuntimeError("The bundled NAFNet model has unexpected input or output dimensions.")
            logger.info(
                "NAFNet-SIDD ready: providers=%s input=%s output=%s",
                _denoise_session.get_providers(),
                (inputs[0].name, inputs[0].shape, inputs[0].type),
                (outputs[0].name, outputs[0].shape, outputs[0].type),
            )
        except ImageModelError:
            raise
        except Exception as error:
            logger.exception("Failed to load the bundled NAFNet-SIDD model")
            raise ImageModelError("Could not load the bundled local denoising model.") from error
    return _denoise_session


def _get_person_segmenter():
    global _person_segmenter
    if _person_segmenter is not None:
        return _person_segmenter

    with _person_segmenter_lock:
        if _person_segmenter is not None:
            return _person_segmenter
        if not PERSON_MODEL_PATH.is_file():
            raise ImageModelError(f"The bundled skin/person model is missing: {PERSON_MODEL_PATH.name}")
        try:
            logger.info("Loading bundled MediaPipe skin/person model %s", PERSON_MODEL_PATH.name)
            base_options = mp.tasks.BaseOptions(model_asset_path=str(PERSON_MODEL_PATH))
            options = vision.ImageSegmenterOptions(
                base_options=base_options,
                output_confidence_masks=True,
            )
            _person_segmenter = vision.ImageSegmenter.create_from_options(options)
            logger.info("MediaPipe skin/person model ready")
        except Exception as error:
            logger.exception("Failed to load the bundled MediaPipe skin/person model")
            raise ImageModelError("Could not load the bundled local skin/person model.") from error
    return _person_segmenter


def _smoothstep(edge0, edge1, values):
    scaled = np.clip((values - edge0) / (edge1 - edge0), 0.0, 1.0)
    return scaled * scaled * (3.0 - 2.0 * scaled)


def _srgb_to_linear(rgb):
    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        np.power((rgb + 0.055) / 1.055, 2.4),
    ).astype(np.float32, copy=False)


def _linear_to_srgb(rgb):
    return np.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * np.power(np.maximum(rgb, 0.0), 1.0 / 2.4) - 0.055,
    ).astype(np.float32, copy=False)


def blend_virtual_exposures(rgb):
    """Blend synthetic exposures in linear-light float32; no sensor data is recreated."""
    source = rgb.astype(np.float32) / 255.0
    linear = _srgb_to_linear(source)
    luminance = (
        linear[:, :, 0] * 0.2126
        + linear[:, :, 1] * 0.7152
        + linear[:, :, 2] * 0.0722
    )
    shadow_weight = (
        0.24
        * _smoothstep(0.01, 0.16, luminance)
        * (1.0 - _smoothstep(0.27, 0.58, luminance))
    )
    highlight_weight = 0.25 * _smoothstep(0.72, 0.98, luminance)
    shadow_exposure = np.clip(linear * 1.65, 0.0, 1.0)
    highlight_exposure = np.clip(linear * 0.66, 0.0, 1.0)
    blended = (
        linear * (1.0 - shadow_weight - highlight_weight)[:, :, np.newaxis]
        + shadow_exposure * shadow_weight[:, :, np.newaxis]
        + highlight_exposure * highlight_weight[:, :, np.newaxis]
    )
    return np.clip(_linear_to_srgb(blended), 0.0, 1.0)


def _tile_starts(length, tile_size=NAFNET_TILE_SIZE, overlap=NAFNET_TILE_OVERLAP):
    if length <= tile_size:
        return [0]
    step = tile_size - overlap * 2
    starts = list(range(0, length - tile_size + 1, step))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _tile_weights(tile_height, tile_width, y, x, height, width):
    weights = np.ones((tile_height, tile_width), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, NAFNET_TILE_OVERLAP, endpoint=False, dtype=np.float32)
    if y > 0:
        weights[:NAFNET_TILE_OVERLAP, :] *= ramp[:, np.newaxis]
    if y + tile_height < height:
        weights[-NAFNET_TILE_OVERLAP:, :] *= ramp[::-1, np.newaxis]
    if x > 0:
        weights[:, :NAFNET_TILE_OVERLAP] *= ramp[np.newaxis, :]
    if x + tile_width < width:
        weights[:, -NAFNET_TILE_OVERLAP:] *= ramp[::-1][np.newaxis, :]
    return weights


def denoise_image(rgb_float, request_id="unknown", progress_callback=None):
    """Run the bundled NAFNet-SIDD model on overlapped 256px tiles and blend at 75%."""
    _notify(progress_callback, "denoise", "running", 0.0)
    session = _get_denoise_session()
    height, width = rgb_float.shape[:2]
    starts_y = _tile_starts(height)
    starts_x = _tile_starts(width)
    total_tiles = len(starts_y) * len(starts_x)
    accumulator = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    input_name = session.get_inputs()[0].name
    started = time.perf_counter()
    tile_number = 0

    for y in starts_y:
        for x in starts_x:
            tile_number += 1
            tile = rgb_float[y:min(y + NAFNET_TILE_SIZE, height), x:min(x + NAFNET_TILE_SIZE, width)]
            tile_height, tile_width = tile.shape[:2]
            if tile_height != NAFNET_TILE_SIZE or tile_width != NAFNET_TILE_SIZE:
                pad_bottom = NAFNET_TILE_SIZE - tile_height
                pad_right = NAFNET_TILE_SIZE - tile_width
                border = cv2.BORDER_REFLECT_101 if min(tile_height, tile_width) > 1 else cv2.BORDER_REPLICATE
                tile = cv2.copyMakeBorder(tile, 0, pad_bottom, 0, pad_right, border)
            tensor = np.transpose(tile, (2, 0, 1))[np.newaxis, ...].astype(np.float32, copy=False)
            try:
                denoised_tile = session.run(None, {input_name: tensor})[0][0]
            except Exception as error:
                logger.exception(
                    "[%s] NAFNet inference failed on tile %d/%d",
                    request_id,
                    tile_number,
                    total_tiles,
                )
                raise ImageModelError("The bundled local denoising model failed on this image.") from error
            denoised_tile = np.transpose(denoised_tile, (1, 2, 0))[:tile_height, :tile_width]
            weights = _tile_weights(tile_height, tile_width, y, x, height, width)
            accumulator[y:y + tile_height, x:x + tile_width] += denoised_tile * weights[:, :, np.newaxis]
            weight_sum[y:y + tile_height, x:x + tile_width] += weights
            _notify(progress_callback, "denoise", "running", tile_number / total_tiles * 100.0)

    if np.any(weight_sum <= 0):
        raise ImageModelError("The local denoiser did not cover the complete image.")
    model_result = accumulator / weight_sum[:, :, np.newaxis]
    blended = rgb_float * 0.25 + np.clip(model_result, 0.0, 1.0) * 0.75
    logger.info(
        "[%s] NAFNet-SIDD processed %d overlapped tiles at 75%% blend in %.2fs",
        request_id,
        total_tiles,
        time.perf_counter() - started,
    )
    _notify(progress_callback, "denoise", "done", 100.0)
    return np.clip(blended, 0.0, 1.0)


def _scene_masks(rgb, request_id):
    session = _get_scene_session()
    height, width = rgb.shape[:2]
    resized = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    standard_deviation = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normalized = (normalized - mean) / standard_deviation
    input_tensor = np.transpose(normalized, (2, 0, 1))[np.newaxis, ...].astype(np.float32, copy=False)

    inference_started = time.perf_counter()
    try:
        outputs = session.run(None, {session.get_inputs()[0].name: input_tensor})
    except Exception as error:
        logger.exception("[%s] Scene model inference failed for %dx%d image", request_id, width, height)
        raise ImageModelError("The bundled scene model failed while analyzing this image.") from error

    logits = next(
        (output for output in outputs if output.ndim == 4 and (output.shape[1] == 150 or output.shape[-1] == 150)),
        None,
    )
    if logits is None:
        raise ImageModelError("The bundled scene model returned an unsupported result.")
    class_map = np.argmax(logits[0], axis=0 if logits.shape[1] == 150 else -1).astype(np.uint8)
    class_map = cv2.resize(class_map, (width, height), interpolation=cv2.INTER_NEAREST)

    sigma = max(0.8, min(2.0, max(width, height) / 2000.0))
    sky = cv2.GaussianBlur((class_map == 2).astype(np.float32), (0, 0), sigmaX=sigma)
    person = cv2.GaussianBlur((class_map == 12).astype(np.float32), (0, 0), sigmaX=sigma)
    logger.info(
        "[%s] Scene masks ready in %.2fs: sky=%.2f%% person=%.2f%%",
        request_id,
        time.perf_counter() - inference_started,
        float(np.mean(sky) * 100.0),
        float(np.mean(person) * 100.0),
    )
    return np.clip(sky, 0.0, 1.0), np.clip(person, 0.0, 1.0)


def _mediapipe_person_masks(rgb, request_id):
    segmenter = _get_person_segmenter()
    height, width = rgb.shape[:2]
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb),
    )
    inference_started = time.perf_counter()
    try:
        result = segmenter.segment(mp_image)
    except Exception as error:
        logger.exception("[%s] MediaPipe person segmentation failed for %dx%d image", request_id, width, height)
        raise ImageModelError("The bundled skin/person model failed while analyzing this image.") from error

    if not result.confidence_masks or len(result.confidence_masks) < 6:
        raise ImageModelError("The bundled skin/person model returned an unsupported result.")

    masks = [
        cv2.resize(
            np.squeeze(mask.numpy_view()).astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        for mask in result.confidence_masks
    ]
    person = np.maximum.reduce(masks[1:5])
    skin = np.maximum(masks[2], masks[3])
    logger.info(
        "[%s] MediaPipe masks ready in %.2fs: person=%.2f%% skin=%.2f%%",
        request_id,
        time.perf_counter() - inference_started,
        float(np.mean(person) * 100.0),
        float(np.mean(skin) * 100.0),
    )
    return np.clip(person, 0.0, 1.0), np.clip(skin, 0.0, 1.0)


def tone_map_lab(rgb_float):
    lab = cv2.cvtColor(np.clip(rgb_float, 0.0, 1.0), cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0] / 100.0
    shadow_lift = (
        0.055
        * _smoothstep(0.015, 0.28, luminance)
        * (1.0 - _smoothstep(0.43, 0.78, luminance))
        * np.square(1.0 - luminance)
    )
    highlight_amount = _smoothstep(0.75, 0.995, luminance)
    highlight_compression = 0.07 * highlight_amount * np.square(
        np.maximum(0.0, (luminance - 0.75) / 0.25)
    )
    balanced = 0.5 + (luminance + shadow_lift - highlight_compression - 0.5) * 1.04
    lab[:, :, 0] = np.clip(balanced, 0.0, 1.0) * 100.0
    return lab


def adjust_lab_color(lab, rgb_float, sky_mask, person_mask, skin_mask):
    source = np.clip(rgb_float, 0.0, 1.0)
    red = source[:, :, 0] * 255.0
    green = source[:, :, 1] * 255.0
    blue = source[:, :, 2] * 255.0
    cb = 128.0 - 0.168736 * red - 0.331264 * green + 0.5 * blue
    cr = 128.0 + 0.5 * red - 0.418688 * green - 0.081312 * blue
    luminance = (
        source[:, :, 0] * 0.2126
        + source[:, :, 1] * 0.7152
        + source[:, :, 2] * 0.0722
    )
    skin_color = (
        _smoothstep(78, 95, cb)
        * (1.0 - _smoothstep(128, 143, cb))
        * _smoothstep(130, 142, cr)
        * (1.0 - _smoothstep(172, 186, cr))
        * _smoothstep(0.018, 0.09, luminance)
    )
    skin = np.clip(np.maximum(np.clip(skin_mask, 0.0, 1.0), person_mask * skin_color), 0.0, 1.0)

    a = lab[:, :, 1].copy()
    b = lab[:, :, 2].copy()
    chroma = np.hypot(a, b)
    vibrance = (
        0.065 * (1.0 - _smoothstep(10.0, 55.0, chroma))
        + 0.025 * np.clip(sky_mask, 0.0, 1.0)
    ) * (1.0 - skin * 0.95)
    vivid_a = a * (1.0 + vibrance)
    vivid_b = b * (1.0 + vibrance)
    skin_a = a * 0.97 + 0.35
    skin_b = b * 0.97 + 0.6
    lab[:, :, 1] = vivid_a * (1.0 - skin) + skin_a * skin
    lab[:, :, 2] = vivid_b * (1.0 - skin) + skin_b * skin
    return lab


def sharpen_lab_details(lab, skin_mask):
    luminance = lab[:, :, 0] / 100.0
    softened = cv2.GaussianBlur(luminance, (0, 0), sigmaX=0.85)
    fine_detail = np.clip(luminance - softened, -0.022, 0.022)
    gradient_x = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=3)
    edge_strength = cv2.magnitude(gradient_x, gradient_y)
    edge_mask = _smoothstep(0.025, 0.18, edge_strength)
    gain = (0.42 + 0.18 * edge_mask) * (1.0 - np.clip(skin_mask, 0.0, 1.0) * 0.92)
    lab[:, :, 0] = np.clip(luminance + fine_detail * gain, 0.0, 1.0) * 100.0
    return lab


def enhance_pixels(rgb, alpha, sky_mask, person_mask, skin_mask=None, denoised_rgb=None):
    """Run the float, tone, color and detail stages using already-computed masks."""
    working = blend_virtual_exposures(rgb)
    if denoised_rgb is not None:
        working = np.clip(denoised_rgb, 0.0, 1.0)
    lab = tone_map_lab(working)
    masks = np.zeros(rgb.shape[:2], dtype=np.float32)
    skin = masks if skin_mask is None else skin_mask
    lab = adjust_lab_color(lab, working, sky_mask, person_mask, skin)
    lab = sharpen_lab_details(lab, skin)
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return _to_rgba(result, alpha)


def _to_rgba(rgb_float, alpha):
    height, width = alpha.shape
    rgb = np.clip(np.rint(rgb_float * 255.0), 0, 255).astype(np.uint8)
    pattern = np.tile(
        np.array(
            [
                [0, 48, 12, 60, 3, 51, 15, 63],
                [32, 16, 44, 28, 35, 19, 47, 31],
                [8, 56, 4, 52, 11, 59, 7, 55],
                [40, 24, 36, 20, 43, 27, 39, 23],
                [2, 50, 14, 62, 1, 49, 13, 61],
                [34, 18, 46, 30, 33, 19, 47, 31],
                [10, 58, 6, 54, 9, 57, 5, 53],
                [42, 26, 38, 22, 41, 27, 39, 23],
            ],
            dtype=np.float32,
        ),
        ((height + 7) // 8, (width + 7) // 8),
    )[:height, :width]
    dither = (pattern + 0.5) / 64.0 - 0.5
    rgb = np.clip(np.rint(rgb.astype(np.float32) + dither[:, :, np.newaxis]), 0, 255).astype(np.uint8)
    rgb[alpha == 0] = 0
    return np.dstack((rgb, alpha))


def enhance_image(image_bytes, request_id="unknown", progress_callback=None):
    decode_started = time.perf_counter()
    try:
        with Image.open(BytesIO(image_bytes)) as probe:
            if probe.format not in SUPPORTED_FORMATS:
                raise UnsupportedImageError("Choose a JPG, PNG, GIF, or WebP image.")
            source_format = probe.format
            if probe.width * probe.height > MAX_IMAGE_PIXELS:
                raise ImageTooLargeError(
                    f"This image is larger than the local service limit of {MAX_IMAGE_PIXELS:,} pixels."
                )
            probe.verify()

        with Image.open(BytesIO(image_bytes)) as opened:
            opened.seek(0)
            oriented = ImageOps.exif_transpose(opened)
            source_mode = oriented.mode
            rgba = np.asarray(oriented.convert("RGBA"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise UnsupportedImageError("The file is not a readable supported image.") from error

    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ImageProcessingError("The image decoder returned an unsupported pixel layout.")
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    height, width = rgb.shape[:2]
    logger.info(
        "[%s] Decoded image: %dx%d, source_format=%s, mode=%s, decode=%.2fs",
        request_id,
        width,
        height,
        source_format,
        source_mode,
        time.perf_counter() - decode_started,
    )

    stage_started = time.perf_counter()
    _notify(progress_callback, "exposure", "running")
    working = blend_virtual_exposures(rgb)
    logger.info("[%s] Stage 1/6 virtual-exposure blend completed in %.2fs", request_id, time.perf_counter() - stage_started)
    _notify(progress_callback, "exposure", "done", 100.0)

    stage_started = time.perf_counter()
    working = denoise_image(working, request_id, progress_callback)
    logger.info("[%s] Stage 2/6 NAFNet-SIDD denoising completed in %.2fs", request_id, time.perf_counter() - stage_started)

    stage_started = time.perf_counter()
    _notify(progress_callback, "masks", "running")
    mask_rgb = np.clip(np.rint(working * 255.0), 0, 255).astype(np.uint8)
    sky_mask, person_mask = _scene_masks(mask_rgb, request_id)
    media_person_mask, skin_mask = _mediapipe_person_masks(mask_rgb, request_id)
    person_mask = np.maximum(person_mask, media_person_mask)
    logger.info("[%s] Stage 3/6 scene and skin masks completed in %.2fs", request_id, time.perf_counter() - stage_started)
    _notify(progress_callback, "masks", "done", 100.0)

    stage_started = time.perf_counter()
    _notify(progress_callback, "tone", "running")
    lab = tone_map_lab(working)
    logger.info("[%s] Stage 4/6 LAB HDR tone mapping completed in %.2fs", request_id, time.perf_counter() - stage_started)
    _notify(progress_callback, "tone", "done", 100.0)

    stage_started = time.perf_counter()
    _notify(progress_callback, "color", "running")
    lab = adjust_lab_color(lab, working, sky_mask, person_mask, skin_mask)
    logger.info("[%s] Stage 5/6 skin-aware color completed in %.2fs", request_id, time.perf_counter() - stage_started)
    _notify(progress_callback, "color", "done", 100.0)

    stage_started = time.perf_counter()
    _notify(progress_callback, "sharpen", "running")
    lab = sharpen_lab_details(lab, skin_mask)
    enhanced = _to_rgba(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), alpha)
    logger.info("[%s] Stage 6/6 skin-safe detail sharpening completed in %.2fs", request_id, time.perf_counter() - stage_started)
    _notify(progress_callback, "sharpen", "done", 100.0)

    enhanced_luminance_diff_sum = 0
    changed_pixels = 0
    for top in range(0, height, 512):
        original_chunk = rgb[top:top + 512].astype(np.int16)
        enhanced_chunk = enhanced[top:top + 512, :, :3].astype(np.int16)
        difference = np.abs(enhanced_chunk - original_chunk)
        enhanced_luminance_diff_sum += int(np.sum(difference, dtype=np.int64))
        changed_pixels += int(np.count_nonzero(np.any(difference > 2, axis=2)))
    mean_abs_change = enhanced_luminance_diff_sum / (height * width * 3)
    changed_pixels_percent = changed_pixels / (height * width) * 100.0
    logger.info(
        "[%s] Six-stage enhancement completed: mean absolute change=%.3f/255, "
        "pixels changed by >2 levels=%.2f%%",
        request_id,
        mean_abs_change,
        changed_pixels_percent,
    )

    rgba_output = Image.fromarray(enhanced)
    output = Image.new("RGB", rgba_output.size, (255, 255, 255))
    output.paste(rgba_output, mask=rgba_output.getchannel("A"))
    buffer = BytesIO()
    encode_started = time.perf_counter()
    output.save(buffer, format="JPEG", quality=96, subsampling=0, optimize=True)
    logger.info("[%s] JPEG encoded in %.2fs", request_id, time.perf_counter() - encode_started)
    return ProcessedImage(
        data=buffer.getvalue(),
        width=width,
        height=height,
        mean_abs_change=mean_abs_change,
        changed_pixels_percent=changed_pixels_percent,
    )
