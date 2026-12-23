from io import BytesIO
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from backend.image_processor import (
    NAFNET_TILE_SIZE,
    _tile_starts,
    denoise_image,
    enhance_image,
    enhance_pixels,
)


class EnhancePixelsTests(unittest.TestCase):
    def test_adjusts_pixels_without_changing_shape_or_alpha(self):
        height, width = 32, 48
        gradient = np.linspace(0, 180, width, dtype=np.uint8)
        rgb = np.broadcast_to(gradient[None, :, None], (height, width, 3)).copy()
        alpha = np.full((height, width), 255, dtype=np.uint8)
        sky = np.zeros((height, width), dtype=np.float32)
        person = np.zeros((height, width), dtype=np.float32)

        output = enhance_pixels(rgb, alpha, sky, person)

        self.assertEqual(output.shape, (height, width, 4))
        self.assertEqual(output.dtype, np.uint8)
        self.assertTrue(np.array_equal(output[:, :, 3], alpha))
        self.assertGreater(np.mean(np.abs(output[:, :, :3].astype(np.int16) - rgb)), 0)

    def test_preserves_fully_transparent_pixels(self):
        rgb = np.full((4, 5, 3), 100, dtype=np.uint8)
        alpha = np.zeros((4, 5), dtype=np.uint8)
        mask = np.zeros((4, 5), dtype=np.float32)

        output = enhance_pixels(rgb, alpha, mask, mask)

        self.assertTrue(np.all(output[:, :, 3] == 0))
        self.assertTrue(np.all(output[:, :, :3] == 0))

    def test_increases_contrast_at_a_blurred_edge(self):
        edge = np.zeros((64, 64), dtype=np.uint8)
        edge[:, 32:] = 255
        blurred_edge = cv2.GaussianBlur(edge, (0, 0), sigmaX=2.0)
        rgb = np.repeat(blurred_edge[:, :, np.newaxis], 3, axis=2)
        alpha = np.full((64, 64), 255, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.float32)

        output = enhance_pixels(rgb, alpha, mask, mask)

        source_edge_contrast = np.mean(np.abs(
            rgb[:, 32, 0].astype(np.int16) - rgb[:, 31, 0].astype(np.int16)
        ))
        enhanced_edge_contrast = np.mean(np.abs(
            output[:, 32, 0].astype(np.int16) - output[:, 31, 0].astype(np.int16)
        ))
        self.assertGreater(enhanced_edge_contrast, source_edge_contrast)

    def test_input_is_not_modified(self):
        rgb = np.full((8, 8, 3), 120, dtype=np.uint8)
        original = rgb.copy()
        alpha = np.full((8, 8), 255, dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=np.float32)

        enhance_pixels(rgb, alpha, mask, mask)

        self.assertTrue(np.array_equal(rgb, original))

    def test_image_response_is_jpeg_and_reports_pixel_change(self):
        height, width = 16, 20
        gradient = np.linspace(24, 220, width, dtype=np.uint8)
        rgb = np.broadcast_to(gradient[None, :, None], (height, width, 3)).copy()
        image_buffer = BytesIO()
        Image.fromarray(rgb).save(image_buffer, format="PNG")
        empty_mask = np.zeros((height, width), dtype=np.float32)

        with (
            patch("backend.image_processor._scene_masks", return_value=(empty_mask, empty_mask)),
            patch(
                "backend.image_processor._mediapipe_person_masks",
                return_value=(empty_mask, empty_mask),
            ),
        ):
            progress_events = []

            def report_progress(stage, status, percent=None):
                progress_events.append((stage, status, percent))

            result = enhance_image(
                image_buffer.getvalue(),
                request_id="unit-test",
                progress_callback=report_progress,
            )

        output = Image.open(BytesIO(result.data))
        self.assertEqual(output.format, "JPEG")
        self.assertEqual(output.size, (width, height))
        self.assertGreater(result.mean_abs_change, 0)
        self.assertGreaterEqual(result.changed_pixels_percent, 0)
        started_stages = []
        completed_stages = []
        for stage, status, _ in progress_events:
            if status == "running" and stage not in started_stages:
                started_stages.append(stage)
            if status == "done":
                completed_stages.append(stage)
        expected_stages = ["exposure", "denoise", "masks", "tone", "color", "sharpen"]
        self.assertEqual(started_stages, expected_stages)
        self.assertEqual(completed_stages, expected_stages)


class DenoiserTileTests(unittest.TestCase):
    def test_tile_starts_cover_small_exact_and_overlapping_dimensions(self):
        for length in (1, NAFNET_TILE_SIZE - 1, NAFNET_TILE_SIZE, 257, 355, 768):
            covered = np.zeros(length, dtype=bool)
            for start in _tile_starts(length):
                covered[start:min(start + NAFNET_TILE_SIZE, length)] = True
            self.assertTrue(np.all(covered), f"uncovered pixels at dimension {length}")

    def test_overlapped_tiles_have_no_dark_or_uncovered_outer_edges(self):
        class ConstantDenoiser:
            def get_inputs(self):
                return [SimpleNamespace(name="image")]

            def run(self, _outputs, feed):
                return [np.full_like(feed["image"], 0.6)]

        rgb = np.full((270, 355, 3), 0.2, dtype=np.float32)
        with patch("backend.image_processor._get_denoise_session", return_value=ConstantDenoiser()):
            output = denoise_image(rgb, request_id="tile-test")

        self.assertEqual(output.shape, rgb.shape)
        self.assertTrue(np.all(np.isfinite(output)))
        self.assertTrue(np.allclose(output, 0.5, atol=1e-6))


class BackendProgressTests(unittest.TestCase):
    def test_progress_endpoint_returns_real_stage_states(self):
        from fastapi import HTTPException

        from backend.app import _start_progress_record, _update_progress, enhancement_progress

        request_id = "a" * 32
        _start_progress_record(request_id)
        _update_progress(request_id, state="processing")
        _update_progress(request_id, stage="exposure", status="done", percent=100)
        _update_progress(request_id, stage="denoise", status="running", percent=50)

        payload = asyncio.run(enhancement_progress(request_id))

        self.assertEqual(payload["state"], "processing")
        self.assertEqual(payload["steps"][0]["status"], "done")
        self.assertEqual(payload["steps"][1]["status"], "running")
        self.assertEqual(payload["steps"][1]["progress"], 50)
        self.assertEqual(len(payload["steps"]), 6)
        with self.assertRaises(HTTPException) as error:
            asyncio.run(enhancement_progress("not-an-id"))
        self.assertEqual(error.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
