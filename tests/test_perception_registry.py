"""Exercise public registration without importing optional scientific models."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from terra_agent.tools.full_climateagent import TOOL_SPECS, _to_tool_result
from terra_agent.tools.registry import ToolRegistry


PERCEPTION_TOOLS = {"segment_objects", "ground_objects", "detect_change"}


class PerceptionRegistryTests(unittest.TestCase):
    def test_public_registry_lists_tools_without_loading_models(self):
        with patch("terra_agent.tools.full_climateagent.importlib.import_module") as importer:
            registry = ToolRegistry.default()
            for name in PERCEPTION_TOOLS:
                self.assertEqual(registry.get(name).group, "satellite")
                result = registry.run(name, {}, {"dry_run": True})
                self.assertEqual(result.status, "success")
        importer.assert_not_called()

    def test_wrapper_forwards_arguments_and_surfaces_errors(self):
        response = SimpleNamespace(content=[], metadata={"count": 2})
        function = Mock(return_value=response)
        module = SimpleNamespace(ground_objects=function)
        tool = ToolRegistry.default().get("ground_objects")
        args = {"image_path": "scene.tif", "query": "industrial buildings",
                "tile_size": 1024, "max_box_fraction": 0.35}
        with patch("terra_agent.tools.full_climateagent.importlib.import_module", return_value=module):
            result = tool.run(args, {})
        function.assert_called_once_with(**args)
        self.assertEqual(result.data["count"], 2)
        with patch("terra_agent.tools.full_climateagent.importlib.import_module",
                   side_effect=ImportError("optional runtime unavailable")):
            result = tool.run(args, {})
        self.assertEqual(result.status, "error")
        self.assertIn("optional runtime unavailable", result.summary)

    def test_perception_paths_are_exposed_as_typed_artifacts(self):
        metadata = {
            "raster_path": "mask.tif", "valid_mask_path": "valid.png",
            "vector_path": "mask.geojson", "overlay_path": "overlay.png",
            "detections_path": "detections.json", "objects_vector_path": "objects.geojson",
            "artifacts": [{"path": "overlay.png", "type": "image"}],
            "valid_pixel_fraction": 0.9, "pixel_count": 12,
        }
        result = _to_tool_result(SimpleNamespace(content=[], metadata=metadata),
                                 default_summary="Completed")
        self.assertEqual(len(result.artifacts), 6)
        self.assertEqual(result.data, metadata)
        self.assertEqual(result.metadata["valid_pixel_fraction"], 0.9)

    def test_full_agent_satellite_group_has_all_three_tools(self):
        from terra_agent import full_agent
        path = Path(full_agent.__file__).parent / "toolkit.py"
        tree = ast.parse(path.read_text())
        groups = [node for node in ast.walk(tree) if isinstance(node, ast.AnnAssign)
                  and isinstance(node.target, ast.Name) and node.target.id == "satellite_tools"]
        names = {node.id for node in groups[0].value.elts}
        self.assertTrue(PERCEPTION_TOOLS <= names)
        specs = {name: group for name, _, _, group in TOOL_SPECS}
        self.assertTrue(all(specs[name] == "satellite" for name in PERCEPTION_TOOLS))


if __name__ == "__main__":
    unittest.main()
