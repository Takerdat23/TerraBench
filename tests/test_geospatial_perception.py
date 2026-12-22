from __future__ import annotations

import json
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from terra_agent.tools.climate.geospatial_perception import detect_change, ground_objects, segment_objects


class GeospatialPerceptionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _image(self, name: str, array: np.ndarray) -> Path:
        path = self.root / name
        Image.fromarray(array.astype(np.uint8), mode="RGB").save(path)
        return path

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio is not installed")
    def test_narrow_geotiff_preserves_explicit_band_axis(self):
        import rasterio
        from rasterio.transform import from_origin
        from terra_agent.tools.climate.geospatial_perception import _load_image

        for width in (1, 2, 3):
            path = self.root / f"narrow_{width}.tif"
            rgb = np.zeros((3, 24, width), dtype=np.uint8)
            rgb[0], rgb[1], rgb[2] = 10, 100, 200
            with rasterio.open(path, "w", driver="GTiff", width=width, height=24,
                               count=3, dtype="uint8", crs="EPSG:4326",
                               transform=from_origin(10, 10, 0.01, 0.01)) as dataset:
                dataset.write(rgb)
            context = _load_image(path)
            self.assertEqual(context.rgb.shape, (24, width, 3))
            self.assertEqual(context.valid_mask.shape, (24, width))
            np.testing.assert_array_equal(context.rgb[0, 0], [10, 100, 200])

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio is not installed")
    def test_reprojection_excludes_invalid_fill_from_rgb_interpolation(self):
        from dataclasses import replace
        from rasterio.transform import from_origin
        from terra_agent.tools.climate.geospatial_perception import (
            ImageContext, _align_after_to_before,
        )

        rgb = np.full((4, 8, 3), 100, dtype=np.uint8)
        rgb[:, 4:] = 0
        valid = np.ones((4, 8), dtype=bool)
        valid[:, 4:] = False
        after = ImageContext(self.root / "after.tif", Image.fromarray(rgb), rgb, 8, 4,
                             crs="EPSG:3857", transform=from_origin(0, 4, 1, 1),
                             valid_mask=valid)
        before = replace(after, transform=from_origin(0.25, 4, 1, 1))
        aligned, support = _align_after_to_before(before, after)
        self.assertTrue(support[:, :4].all())
        self.assertFalse(support[:, 4:].any())
        np.testing.assert_array_equal(aligned[support], 100)

    def test_segmentation_parameter_changes_preserve_prior_artifacts(self):
        path = self._image("scene.png", np.full((24, 24, 3), 100, dtype=np.uint8))
        mask = np.zeros((24, 24), dtype=bool)
        mask[5:15, 5:15] = True
        common = {"points": [[10, 10]], "output_dir": str(self.root / "out")}
        with patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"), \
                patch("terra_agent.tools.climate.geospatial_perception._run_sam2", return_value=([mask], [0.9])):
            responses = [segment_objects(str(path), **common, **settings).metadata for settings in (
                {"point_labels": [1]}, {"point_labels": [0]},
                {"point_labels": [1], "sam2_model_id": "another-model"},
                {"point_labels": [1], "min_region_pixels": 2},
            )]
        self.assertTrue(all("error" not in response for response in responses))
        self.assertEqual(len({response["raster_path"] for response in responses}), 4)
        self.assertTrue(all(Path(response["raster_path"]).is_file() for response in responses))

    def test_detect_change_without_models_materializes_artifacts(self) -> None:
        before = np.zeros((48, 64, 3), dtype=np.uint8)
        after = before.copy()
        after[12:36, 20:50] = [230, 120, 20]
        before_path = self._image("before.png", before)
        after_path = self._image("after.png", after)

        response = detect_change(
            str(before_path),
            str(after_path),
            threshold=0.2,
            min_region_pixels=20,
            morphology_radius=0,
            refine_with_sam2=False,
            output_dir=str(self.root / "outputs"),
        )

        metadata = response.metadata or {}
        self.assertNotIn("error", metadata)
        self.assertGreater(metadata["pixel_count"], 0)
        self.assertGreater(metadata["pixel_fraction"], 0)
        self.assertEqual(metadata["artifact_type"], "pixel_mask")
        self.assertFalse(metadata["georeferenced"])
        self.assertEqual(metadata["method"], "training_free_color_vector_change_with_optional_grounding_sam2")
        for key in ("raster_path", "vector_path", "overlay_path", "magnitude_path"):
            self.assertTrue(Path(metadata[key]).is_file(), key)

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio is not installed")
    def test_geotiff_change_preserves_grid_and_reports_area(self) -> None:
        import rasterio
        from rasterio.transform import from_origin

        before = np.zeros((3, 24, 32), dtype=np.uint8)
        after = before.copy()
        after[:, 6:18, 10:25] = np.asarray([220, 100, 40], dtype=np.uint8)[:, None, None]
        profile = {
            "driver": "GTiff",
            "height": 24,
            "width": 32,
            "count": 3,
            "dtype": "uint8",
            "crs": "EPSG:3857",
            "transform": from_origin(500_000, 3_000_000, 10, 10),
        }
        paths = []
        for name, data in (("before.tif", before), ("after.tif", after)):
            path = self.root / name
            with rasterio.open(path, "w", **profile) as destination:
                destination.write(data)
            paths.append(path)

        response = detect_change(
            str(paths[0]),
            str(paths[1]),
            threshold=0.2,
            min_region_pixels=10,
            morphology_radius=0,
            refine_with_sam2=False,
            output_dir=str(self.root / "outputs"),
        )
        metadata = response.metadata or {}
        self.assertNotIn("error", metadata)
        self.assertTrue(metadata["georeferenced"])
        self.assertEqual(metadata["artifact_type"], "geospatial_mask")
        self.assertEqual(metadata["crs"], "EPSG:3857")
        self.assertAlmostEqual(metadata["area_m2"], metadata["pixel_count"] * 100.0, places=3)
        with rasterio.open(metadata["raster_path"]) as result:
            self.assertEqual(result.crs.to_string(), "EPSG:3857")
            self.assertEqual(result.transform, profile["transform"])
            self.assertIsNone(result.nodata)
            self.assertEqual(result.read(1, masked=True).count(), 24 * 32)

    def test_segment_objects_uses_point_prompt_and_writes_mask(self) -> None:
        image = np.full((32, 40, 3), 80, dtype=np.uint8)
        image_path = self._image("segment.png", image)
        predicted = np.zeros((1, 32, 40), dtype=bool)
        predicted[0, 5:20, 8:25] = True

        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_sam2", return_value=(predicted, [0.91])) as run_sam2,
        ):
            response = segment_objects(
                str(image_path),
                points=[[12, 10], [6, 5]],
                point_labels=[1, 0],
                output_dir=str(self.root / "outputs"),
            )

        metadata = response.metadata or {}
        self.assertNotIn("error", metadata)
        self.assertEqual(metadata["num_masks"], 1)
        self.assertEqual(metadata["mask_scores"], [0.91])
        self.assertEqual(metadata["prompt_points"], [[12.0, 10.0], [6.0, 5.0]])
        self.assertEqual(run_sam2.call_args.kwargs["point_labels"], [1, 0])
        self.assertTrue(Path(metadata["raster_path"]).is_file())

    def test_ground_objects_records_per_object_detection_and_boxes_mask(self) -> None:
        image = np.full((30, 50, 3), 120, dtype=np.uint8)
        image_path = self._image("ground.png", image)
        detections = [
            {"label": "building", "bbox": [5.0, 4.0, 20.0, 18.0], "score": 0.87},
            {"label": "building", "bbox": [28.0, 8.0, 45.0, 26.0], "score": 0.74},
        ]
        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_grounding", return_value=detections),
        ):
            response = ground_objects(
                str(image_path),
                "buildings",
                create_masks=False,
                output_dir=str(self.root / "outputs"),
            )

        metadata = response.metadata or {}
        self.assertNotIn("error", metadata)
        self.assertEqual(metadata["count"], 2)
        self.assertFalse(metadata["masks_created"])
        self.assertGreater(metadata["pixel_count"], 0)
        detection_payload = json.loads(Path(metadata["detections_path"]).read_text(encoding="utf-8"))
        self.assertEqual(len(detection_payload["objects"]), 2)
        self.assertEqual(detection_payload["objects"][0]["label"], "building")
        self.assertGreater(detection_payload["objects"][0]["pixel_count"], 0)
        object_vectors = json.loads(Path(metadata["objects_vector_path"]).read_text(encoding="utf-8"))
        self.assertEqual(len(object_vectors["features"]), 2)
        self.assertEqual(object_vectors["features"][0]["properties"]["label"], "building")


    def test_refinement_cannot_expand_or_drop_components_over_budget(self) -> None:
        before = np.full((40, 60, 3), 80, dtype=np.uint8)
        after = before.copy()
        after[4:12, 5:14] = [240, 40, 20]
        after[24:34, 40:52] = [20, 240, 40]
        paths = [self._image("b.png", before), self._image("a.png", after)]
        kwargs = dict(threshold=0.3, morphology_radius=0, min_region_pixels=4, max_objects=1)
        baseline = detect_change(*map(str, paths), refine_with_sam2=False,
                                 output_dir=str(self.root / "raw"), **kwargs).metadata
        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_sam2",
                  return_value=(np.ones((1, 40, 60), dtype=bool), [0.99])),
        ):
            refined = detect_change(*map(str, paths), output_dir=str(self.root / "refined"),
                                    **kwargs).metadata
        self.assertEqual(baseline["num_regions"], 2)
        np.testing.assert_array_equal(Image.open(baseline["raster_path"]),
                                      Image.open(refined["raster_path"]))
        self.assertEqual(refined["refinement_stats"]["unprocessed_components"], 1)
        self.assertGreater(refined["refinement_stats"]["sam_pixels_outside_candidate"], 0)
        self.assertFalse(refined["surface_change_validated"])

    def test_empty_sam_overlap_preserves_temporal_candidate(self) -> None:
        before = np.full((20, 20, 3), 80, dtype=np.uint8)
        after = before.copy(); after[5:15, 5:15] = [230, 30, 40]
        paths = [self._image("b.png", before), self._image("a.png", after)]
        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_sam2",
                  return_value=(np.zeros((1, 20, 20), dtype=bool), [0.9])),
        ):
            result = detect_change(*map(str, paths), threshold=0.2, morphology_radius=0,
                                   min_region_pixels=4, output_dir=str(self.root / "out")).metadata
        self.assertEqual(result["pixel_count"], 100)
        self.assertEqual(result["refinement_stats"]["fallback_components"], 1)
        self.assertFalse(result["sam2_refined"])

    def test_transparent_fill_does_not_influence_change(self) -> None:
        before = np.full((20, 24, 4), 100, dtype=np.uint8); before[..., 3] = 255
        after = before.copy(); after[:, :8, :3] = 255; after[:, :8, 3] = 0
        paths = [self.root / "b.png", self.root / "a.png"]
        for path, pixels in zip(paths, [before, after]):
            Image.fromarray(pixels, mode="RGBA").save(path)
        result = detect_change(*map(str, paths), min_region_pixels=1,
                               refine_with_sam2=False, output_dir=str(self.root / "out")).metadata
        self.assertEqual(result["pixel_count"], 0)
        self.assertEqual(result["valid_pixel_count"], 20 * 16)
        self.assertFalse(result["coverage_complete"])
        valid = np.asarray(Image.open(result["valid_mask_path"])) > 0
        self.assertFalse(valid[:, :8].any())
        self.assertTrue(valid[:, 8:].all())

    def test_no_common_valid_support_is_error_not_zero_change(self) -> None:
        paths = [self.root / "b.png", self.root / "a.png"]
        for path in paths:
            Image.new("RGBA", (12, 12), (100, 100, 100, 0)).save(path)
        result = detect_change(*map(str, paths), refine_with_sam2=False,
                               output_dir=str(self.root / "out")).metadata
        self.assertTrue(result["error"])
        self.assertIn("no common valid", result["message"])

    def test_grounding_rejects_broad_boxes_and_suppresses_duplicates(self) -> None:
        path = self._image("ground.png", np.full((40, 40, 3), 100, dtype=np.uint8))
        detections = [
            {"label": "field", "bbox": [0, 0, 40, 40], "score": 0.99},
            {"label": "field", "bbox": [5, 5, 15, 15], "score": 0.9},
            {"label": "field", "bbox": [5.1, 5.1, 15.1, 15.1], "score": 0.8},
        ]
        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_grounding", return_value=detections),
        ):
            result = ground_objects(str(path), "fields", create_masks=False,
                                    output_dir=str(self.root / "out")).metadata
        self.assertEqual(result["count"], 1)
        self.assertEqual({d["rejection_reason"] for d in result["rejected_detections"]},
                         {"box_exceeds_max_box_fraction", "duplicate_box"})
        self.assertEqual(result["objects"][0]["bbox"], [5, 5, 15, 15])

    def test_tiled_grounding_translates_boxes_and_excludes_truncated_duplicates(self) -> None:
        path = self._image("ground.png", np.full((12, 24, 3), 100, dtype=np.uint8))
        tiles = [
            [{"label": "field", "bbox": [10, 3, 14, 7], "score": 0.9},
             {"label": "field", "bbox": [14, 3, 16, 7], "score": 0.8}],
            [{"label": "field", "bbox": [2, 3, 6, 7], "score": 0.85},
             {"label": "field", "bbox": [0, 3, 3, 7], "score": 0.8}],
        ]
        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_grounding", side_effect=tiles),
        ):
            result = ground_objects(str(path), "fields", create_masks=False, tile_size=16,
                                    tile_overlap=0.5, output_dir=str(self.root / "out")).metadata
        self.assertEqual(result["tile_count"], 2)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["objects"][0]["bbox"], [10, 3, 14, 7])
        self.assertEqual(result["rejected_detection_count"], 3)

    def test_grounding_quarantines_mask_escaping_box(self) -> None:
        path = self._image("ground.png", np.full((40, 40, 3), 100, dtype=np.uint8))
        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_grounding", return_value=[
                {"label": "field", "bbox": [10, 10, 20, 20], "score": 0.9}]),
            patch("terra_agent.tools.climate.geospatial_perception._run_sam2",
                  return_value=(np.ones((1, 40, 40), dtype=bool), [0.99])),
        ):
            result = ground_objects(str(path), "fields", output_dir=str(self.root / "out")).metadata
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["quality_status"], "needs_review")
        self.assertEqual(result["rejected_detections"][0]["rejection_reason"],
                         "mask_mostly_outside_detection_box")

    def test_large_target_guard_can_be_explicitly_disabled(self) -> None:
        path = self._image("ground.png", np.full((40, 40, 3), 100, dtype=np.uint8))
        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_grounding", return_value=[
                {"label": "lake", "bbox": [0, 0, 40, 40], "score": 0.9}]),
        ):
            result = ground_objects(str(path), "lake", max_box_fraction=1.0,
                                    create_masks=False, output_dir=str(self.root / "out")).metadata
        self.assertEqual(result["count"], 1)
        self.assertFalse(result["whole_objects_validated"])

    def test_failed_sam_does_not_silently_become_a_rectangle(self) -> None:
        path = self._image("ground.png", np.full((20, 20, 3), 100, dtype=np.uint8))
        with (
            patch("terra_agent.tools.climate.geospatial_perception._resolve_device", return_value="cpu"),
            patch("terra_agent.tools.climate.geospatial_perception._run_grounding", return_value=[
                {"label": "field", "bbox": [3, 3, 8, 8], "score": 0.9}]),
            patch("terra_agent.tools.climate.geospatial_perception._run_sam2",
                  return_value=(np.zeros((0, 20, 20), dtype=bool), [])),
        ):
            result = ground_objects(str(path), "fields", output_dir=str(self.root / "out")).metadata
        self.assertTrue(result["error"])


if __name__ == "__main__":
    unittest.main()
