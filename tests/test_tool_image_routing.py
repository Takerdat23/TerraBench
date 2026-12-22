"""Offline checks of image delivery to central-agent provider payloads."""
import asyncio
import base64
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import importlib.util

if importlib.util.find_spec("agentscope") is None:
    raise unittest.SkipTest("Install full-agent dependencies for image-routing tests")

from agentscope.agent import ReActAgent
from agentscope.formatter import (
    AnthropicChatFormatter, GeminiChatFormatter, OpenAIChatFormatter,
    OpenAIResponseChatFormatter,
)
from agentscope.message import Msg
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.tool import Toolkit, ToolResponse
from PIL import Image

from terra_agent.full_agent.tool_image_routing import (
    ToolImageConfig, ToolImageFormatter, ToolImageRouter,
    _ollama_vision_capability, supports_image_input,
)
from terra_agent.full_agent.tracing.writer import TraceWriter


CALL = {"type": "tool_use", "id": "call_visual", "name": "get_scene", "input": {}}


class ToolImageRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = self.root / "scene.png"
        Image.new("RGB", (48, 32), "#315f43").save(self.image)
        self.overlay = self.root / "overlay.png"
        Image.new("RGB", (48, 32), "#c34a52").save(self.overlay)

    def tearDown(self):
        self.temp.cleanup()

    def router(self, formatter=None, model="gpt-5.4", **config):
        return ToolImageRouter(provider="openai", model_name=model,
                               formatter=formatter or OpenAIChatFormatter(),
                               artifact_dir=self.root / "image_inputs", config=ToolImageConfig(**config))

    def response(self, **fields):
        return ToolResponse(content=[{"type": "text", "text": json.dumps(fields)}], metadata=fields)

    def image_blocks(self, result):
        return [b for b in result.content if b["type"] == "image"]

    def test_preserves_scientific_payload_and_deduplicates_metadata_and_json(self):
        original = self.response(overlay_path=str(self.overlay), image_path=str(self.image),
                                 valid_mask_path=str(self.overlay), pixel_count=123, crs="EPSG:4326")
        before = copy.deepcopy(original)
        result = self.router()(CALL, original)
        self.assertEqual(original.content, before.content)
        self.assertEqual(original.metadata, before.metadata)
        self.assertEqual(result.content[0], original.content[0])
        self.assertEqual(len(self.image_blocks(result)), 2)
        routed = result.metadata["tool_image_routing"]
        self.assertEqual(routed["tool_call_id"], CALL["id"])
        self.assertEqual(routed["attached"][0]["original_path"], str(self.overlay))
        self.assertEqual(result.metadata["pixel_count"], 123)
        self.assertTrue(all(not a["derived_preview"] for a in routed["attached"]))

    def test_text_only_or_disabled_model_gets_original_json_without_image_read(self):
        original = self.response(overlay_path=str(self.overlay))
        for router in [self.router(model="qwen3:8b"), self.router(mode="off")]:
            with patch.object(router, "_prepare") as prepare:
                self.assertIs(router(CALL, original), original)
                prepare.assert_not_called()
            self.assertFalse(router.enabled)
        native = ToolResponse(content=[{"type":"image", "source":{"type":"url", "url":str(self.image)}}])
        self.assertFalse(self.image_blocks(self.router(mode="off")(CALL, native)))

    def test_unknown_model_can_be_explicitly_enabled(self):
        self.assertFalse(self.router(model="my-custom-model").enabled)
        self.assertTrue(self.router(model="my-custom-model", mode="on").enabled)
        with patch.dict(os.environ, {"CLIMATE_AGENT_TOOL_IMAGE_ROUTING":"off"}):
            self.assertEqual(ToolImageConfig.from_env().mode, "off")

    def test_local_capability_metadata_takes_priority_over_model_name(self):
        _ollama_vision_capability.cache_clear()
        remote = Mock()
        remote.json.return_value = {"capabilities":["completion","vision","tools"]}
        with patch("requests.post", return_value=remote) as post:
            self.assertEqual(supports_image_input("openai", "custom:9b", "http://127.0.0.1:11435/v1"),
                             (True, "local_model_capabilities"))
            self.assertEqual(post.call_args.args[0], "http://127.0.0.1:11435/api/show")
        with patch("requests.post") as post:
            supports_image_input("openai", "custom-remote", "https://example.test/v1")
            post.assert_not_called()
        _ollama_vision_capability.cache_clear()

    def test_cloud_profiles_are_detected_without_network_calls(self):
        for provider, model in [("anthropic","claude-sonnet-4-6"),
                                ("anthropic","claude-haiku-4-5-20251001"),
                                ("gemini","gemini-3.1-pro-preview"),
                                ("gemini","gemini-2.5-flash"),
                                ("openai","gpt-6.1-sol"), ("openai","gpt-5.5")]:
            self.assertTrue(supports_image_input(provider, model)[0], model)
        self.assertFalse(supports_image_input("deepseek", "deepseek-reasoner")[0])

    def test_missing_or_corrupt_artifact_is_reported_without_losing_text(self):
        corrupt = self.root / "broken.png"
        corrupt.write_text("not an image")
        original = self.response(overlay_path=str(corrupt), truecolor_png=str(self.root/"missing.png"), value=8.2)
        result = self.router()(CALL, original)
        self.assertEqual(result.content[0], original.content[0])
        self.assertFalse(self.image_blocks(result))
        self.assertEqual(len(result.metadata["tool_image_routing"]["skipped"]), 2)

    def test_downsizes_rgb_tiff_into_separate_hashed_preview(self):
        image = self.root / "satellite.tif"
        Image.new("RGB", (200, 100), "#315f43").save(image)
        original = image.read_bytes()
        result = self.router(max_edge=64)(CALL, self.response(image_path=str(image)))
        artifact = result.metadata["tool_image_routing"]["attached"][0]
        self.assertTrue(artifact["derived_preview"])
        self.assertEqual(artifact["display_size"], [64,32])
        self.assertEqual(artifact["original_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(image.read_bytes(), original)
        self.assertEqual(Path(artifact["display_path"]).suffix, ".png")

    def test_numeric_float_raster_is_not_turned_into_an_invented_rgb_image(self):
        image = self.root / "weather.tif"
        Image.new("F", (20,20), 301.2).save(image)
        result = self.router()(CALL, self.response(image_path=str(image)))
        self.assertFalse(self.image_blocks(result))
        self.assertIn("numeric raster", result.metadata["tool_image_routing"]["skipped"][0]["reason"])

    def test_per_result_budget_prefers_overlay_and_records_omissions(self):
        result = self.router(max_images=1)(CALL, self.response(image_path=str(self.image), overlay_path=str(self.overlay)))
        self.assertEqual(len(self.image_blocks(result)), 1)
        self.assertEqual(Path(self.image_blocks(result)[0]["source"]["url"]).read_bytes(), self.overlay.read_bytes())
        self.assertEqual(result.metadata["tool_image_routing"]["attached"][0]["original_path"], str(self.overlay))
        self.assertEqual(result.metadata["tool_image_routing"]["skipped"][0]["reason"], "per_result_image_limit")

    def test_inline_mcp_image_is_materialized_and_forwarded_without_base64_trace_bloat(self):
        encoded = base64.b64encode(self.image.read_bytes()).decode()
        result = self.router()(CALL, ToolResponse(content=[{"type":"image", "data":encoded, "mimeType":"image/png"}]))
        self.assertEqual(len(self.image_blocks(result)), 1)
        self.assertNotIn(encoded, json.dumps(result.content))
        self.assertEqual(Path(self.image_blocks(result)[0]["source"]["url"]).read_bytes(), self.image.read_bytes())

    def test_reused_tool_filename_cannot_change_an_earlier_image_input(self):
        router = self.router()
        old_bytes = self.image.read_bytes()
        first = router(CALL, self.response(figure_path=str(self.image)))
        old_input = Path(self.image_blocks(first)[0]["source"]["url"])
        Image.new("RGB",(48,32),"white").save(self.image)
        second = router(CALL, self.response(figure_path=str(self.image)))
        new_input = Path(self.image_blocks(second)[0]["source"]["url"])
        self.assertNotEqual(old_input,new_input)
        self.assertEqual(old_input.read_bytes(),old_bytes)
        self.assertEqual(new_input.read_bytes(),self.image.read_bytes())

    def test_remote_image_is_snapshotted_and_download_failure_keeps_numeric_payload(self):
        remote = Mock()
        remote.iter_content.return_value = [self.image.read_bytes()]
        with patch("requests.get",return_value=remote) as get:
            result = self.router()(CALL,self.response(overlay_path="https://example.test/overlay.png", mean=291.064))
        self.assertEqual(len(self.image_blocks(result)),1)
        self.assertEqual(result.metadata["tool_image_routing"]["attached"][0]["remote_url"],"https://example.test/overlay.png")
        get.assert_called_once()
        remote.close.assert_called_once()
        import requests
        with patch("requests.get",side_effect=requests.Timeout("offline test")):
            failed = self.router()(CALL,self.response(overlay_path="https://example.test/overlay.png",mean=291.064))
        self.assertEqual(failed.metadata["mean"],291.064)
        self.assertFalse(self.image_blocks(failed))

    def test_jpg_is_canonicalized_to_jpeg_for_all_provider_formatters(self):
        jpeg = self.root/"photo.jpg"
        Image.new("RGB",(48,32),"green").save(jpeg)
        async def exercise():
            for formatter in [OpenAIChatFormatter(),OpenAIResponseChatFormatter(),AnthropicChatFormatter(),GeminiChatFormatter()]:
                result = self.router(formatter)(CALL,self.response(image_path=str(jpeg)))
                self.assertEqual(Path(self.image_blocks(result)[0]["source"]["url"]).suffix,".jpeg")
                messages = [Msg("assistant",[CALL],"assistant"),
                            Msg("system",[{"type":"tool_result","id":CALL["id"],"name":CALL["name"],"output":result.content}],"system")]
                formatted = await ToolImageFormatter(formatter).format(messages)
                self.assertIn("image/jpeg",json.dumps(formatted))
                self.assertNotIn("image/jpg",json.dumps(formatted))
        asyncio.run(exercise())

    def test_provider_payloads_receive_actual_image_bytes_and_preserve_tool_identity(self):
        async def exercise():
            for formatter in [OpenAIChatFormatter(), OpenAIResponseChatFormatter(),
                              AnthropicChatFormatter(), GeminiChatFormatter()]:
                routed = self.router(formatter)(CALL, self.response(overlay_path=str(self.overlay), mean=291.064))
                messages = [Msg("user","Inspect the returned mask.","user"),
                            Msg("assistant",[CALL],"assistant"),
                            Msg("system",[{"type":"tool_result","id":CALL["id"],"name":CALL["name"],
                                           "output":routed.content}],"system")]
                formatted = await ToolImageFormatter(formatter).format(messages)
                if isinstance(formatter, OpenAIResponseChatFormatter):
                    tool_index = next(i for i,m in enumerate(formatted) if m.get("type")=="function_call_output")
                    image_index = next(i for i,m in enumerate(formatted) if any(p.get("type")=="input_image" for p in (m.get("content") or []) if isinstance(p,dict)))
                    self.assertLess(tool_index, image_index)
                    self.assertEqual(formatted[tool_index]["call_id"],CALL["id"])
                    self.assertTrue(formatted[image_index]["content"][2]["image_url"].startswith("data:image/"))
                elif isinstance(formatter, OpenAIChatFormatter):
                    tool = next(m for m in formatted if m.get("role")=="tool")
                    self.assertEqual(tool["tool_call_id"],CALL["id"])
                    images = [p for m in formatted for p in (m.get("content") or []) if isinstance(p,dict) and p.get("type")=="image_url"]
                    self.assertTrue(images[0]["image_url"]["url"].startswith("data:image/"))
                elif isinstance(formatter, AnthropicChatFormatter):
                    tool = next(p for m in formatted for p in m["content"] if p.get("type")=="tool_result")
                    self.assertEqual(tool["tool_use_id"],CALL["id"])
                    image = next(p for p in tool["content"] if p["type"]=="image")
                    self.assertEqual(base64.b64decode(image["source"]["data"]), self.overlay.read_bytes())
                else:
                    parts = [p for m in formatted for p in m["parts"]]
                    response = next(p for p in parts if "function_response" in p)
                    self.assertEqual(response["function_response"]["id"],CALL["id"])
                    image = next(p for p in parts if "inline_data" in p)
                    self.assertEqual(base64.b64decode(image["inline_data"]["data"]),self.overlay.read_bytes())
                self.assertEqual(len(messages),3)  # Promotion did not edit memory.
        asyncio.run(exercise())

    def test_central_react_agent_sees_image_on_next_reasoning_step_and_trace_retains_it(self):
        class CentralModel(ChatModelBase):
            def __init__(self):
                super().__init__("gpt-5.4", stream=False)
                self.requests = []
            async def __call__(self, messages, **kwargs):
                self.requests.append(messages)
                return ChatResponse(content=[CALL] if len(self.requests)==1 else [{"type":"text","text":"Mask inspected."}])

        async def exercise():
            def get_scene() -> ToolResponse:
                """Return a saved satellite image and its numeric result."""
                return self.response(overlay_path=str(self.overlay), mean=291.064)
            model = CentralModel()
            router = self.router()
            toolkit = Toolkit()
            toolkit.register_tool_function(get_scene, postprocess_func=router)
            agent = ReActAgent("central", "Use the tool and inspect its image.", model,
                               ToolImageFormatter(OpenAIChatFormatter()), toolkit=toolkit, max_iters=3)
            agent.print = AsyncMock()
            answer = await agent(Msg("user","Inspect the satellite mask.","user"))
            self.assertEqual(answer.get_text_content(),"Mask inspected.")
            self.assertEqual(len(model.requests),2)
            images = [p for m in model.requests[1] for p in (m.get("content") or []) if isinstance(p,dict) and p.get("type")=="image_url"]
            self.assertEqual(len(images),1)
            memory = await agent.memory.get_memory()
            writer = TraceWriter(output_dir=self.root/"traces", number_json_filename=None)
            writer.start_run(extra_metadata={"tool_image_routing":router.summary()})
            writer.add_messages(memory)
            trace = json.loads(writer.finalize().read_text())
            observation = next(b for b in trace["trajectory"] if b["type"]=="observation")
            self.assertEqual(json.loads(observation["output"][0]["text"])["mean"],291.064)
            self.assertEqual(sum(b["type"]=="image" for b in observation["output"]),1)
            self.assertEqual(trace["metadata"]["tool_image_routing"]["images_attached"],1)
        asyncio.run(exercise())

    def test_perception_schemas_support_postprocessing(self):
        from typing import get_type_hints
        from terra_agent.tools.climate.geospatial_perception import (
            detect_change, ground_objects, segment_objects,
        )
        router = self.router()
        toolkit = Toolkit()
        toolkit.create_tool_group("satellite", "Satellite perception tools")
        for tool in (segment_objects, ground_objects, detect_change):
            tool.__annotations__ = get_type_hints(tool)
            toolkit.register_tool_function(tool, group_name="satellite", postprocess_func=router)
        self.assertTrue(all(entry.postprocess_func is router for entry in toolkit.tools.values()))
        toolkit.update_tool_groups(["satellite"], active=True)
        schemas = {s["function"]["name"]: s["function"]["parameters"]
                   for s in toolkit.get_json_schemas()}
        self.assertIn("query", schemas["ground_objects"]["properties"])
        self.assertIn("points", schemas["segment_objects"]["properties"])
        self.assertIn("after_image", schemas["detect_change"]["properties"])
        self.assertNotIn("tool_result_postprocess", schemas["ground_objects"]["properties"])

    def test_terrabench_environment_settings_take_precedence(self):
        with patch.dict(os.environ, {
            "CLIMATE_AGENT_TOOL_IMAGE_ROUTING": "off",
            "TERRABENCH_TOOL_IMAGE_ROUTING": "on",
            "TERRABENCH_TOOL_IMAGE_MAX_PER_RESULT": "2",
        }):
            config = ToolImageConfig.from_env()
        self.assertEqual(config.mode, "on")
        self.assertEqual(config.max_images, 2)

    def test_full_agent_registration_preserves_perception_schemas(self):
        import inspect
        from terra_agent.tools.climate.geospatial_perception import (
            detect_change, ground_objects, segment_objects,
        )
        with patch("dotenv.load_dotenv", return_value=False):
            from terra_agent.full_agent.toolkit import create_toolkit
        router = self.router()
        toolkit = create_toolkit("local", "http://127.0.0.1:8080",
                                 tool_result_postprocess=router)
        toolkit.update_tool_groups(["satellite"], active=True)
        schemas = {schema["function"]["name"]: schema["function"]["parameters"]
                   for schema in toolkit.get_json_schemas()}
        cases = [
            (segment_objects, {"image_path": "scene.tif", "prompt": "water",
                               "sam2_model_id": "facebook/sam2.1-hiera-large",
                               "min_region_pixels": 16}),
            (ground_objects, {"image_path": "scene.tif", "query": "industrial buildings",
                              "confidence": 0.3, "text_threshold": 0.25, "max_objects": 50,
                              "create_masks": True, "tile_size": 1024, "tile_overlap": 0.25,
                              "max_box_fraction": 0.35, "nms_iou": 0.5,
                              "grounding_model_id": "IDEA-Research/grounding-dino-base",
                              "sam2_model_id": "facebook/sam2.1-hiera-large"}),
            (detect_change, {"before_image": "before.tif", "after_image": "after.tif",
                             "threshold": 0.1, "min_region_pixels": 64,
                             "morphology_radius": 1, "refine_with_sam2": True}),
        ]
        for function, arguments in cases:
            inspect.signature(function).bind(**arguments)
            self.assertTrue(set(arguments) <= set(schemas[function.__name__]["properties"]))
            self.assertIs(toolkit.tools[function.__name__].postprocess_func, router)


if __name__ == "__main__":
    unittest.main()
