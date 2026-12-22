"""Checkpoint setup tests do not contact the Hub or import model runtimes."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from terra_agent.tools.perception_models import (
    _validate_snapshot,
    main,
    model_manifest,
    prepare_model,
)


class PerceptionModelsTests(unittest.TestCase):
    def _configs(self, path, model_type="sam2"):
        (path / "config.json").write_text(json.dumps({"model_type": model_type}))
        (path / "preprocessor_config.json").write_text('{"do_resize": true}')

    def _weights(self, path, tensor_name="fixture"):
        # A tiny valid safetensors fixture; no model weights or downloads.
        header = json.dumps({tensor_name: {"dtype": "F32", "shape": [1],
                                          "data_offsets": [0, 4]}}).encode()
        header += b" " * (-len(header) % 8)
        path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))

    def test_release_manifest_covers_explicit_and_default_checkpoints(self):
        models = {entry["model_id"] for entry in model_manifest("release")}
        self.assertEqual(models, {
            "facebook/sam2.1-hiera-small", "facebook/sam2.1-hiera-large",
            "facebook/sam2.1-hiera-tiny", "facebook/sam2-hiera-tiny",
            "IDEA-Research/grounding-dino-tiny", "IDEA-Research/grounding-dino-base",
        })
        self.assertEqual(len(model_manifest("release", "grounding-dino")), 2)

    def test_list_never_prepares_models(self):
        output = io.StringIO()
        with patch("terra_agent.tools.perception_models.prepare_model") as prepare:
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["--list", "--profile", "release"]), 0)
        prepare.assert_not_called()
        self.assertEqual(len(json.loads(output.getvalue())["models"]), 6)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Install perception dependencies")
    def test_offline_setup_only_uses_local_hub_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self._configs(path)
            self._weights(path / "model.safetensors")
            download = Mock(return_value=directory)
            with patch.dict("sys.modules", {
                "huggingface_hub": SimpleNamespace(snapshot_download=download),
            }):
                result = prepare_model(model_manifest()[0], offline=True, cache_dir=directory)
        self.assertTrue(result["offline_validation"])
        self.assertIs(download.call_args.kwargs["local_files_only"], True)
        self.assertEqual(download.call_args.kwargs["cache_dir"], directory)
        self.assertNotIn("*.bin", download.call_args.kwargs["allow_patterns"])

    def test_partial_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self._configs(path)
            with self.assertRaisesRegex(ValueError, "missing model.safetensors"):
                _validate_snapshot(path)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Install perception dependencies")
    def test_sharded_weights_require_every_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self._configs(path)
            (path / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"first": "first.safetensors", "second": "second.safetensors"},
            }))
            self._weights(path / "first.safetensors", "first")
            with self.assertRaisesRegex(ValueError, "missing safetensors shards"):
                _validate_snapshot(path)
            self._weights(path / "second.safetensors", "second")
            _validate_snapshot(path)

    def test_malformed_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self._configs(path)
            (path / "config.json").write_text("not json")
            with self.assertRaisesRegex(ValueError, "malformed config.json"):
                _validate_snapshot(path)

    def test_grounding_requires_tokenizer_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self._configs(path, "grounding-dino")
            self._weights(path / "model.safetensors")
            with self.assertRaisesRegex(ValueError, "missing tokenizer_config.json"):
                _validate_snapshot(path)
            (path / "tokenizer_config.json").write_text('{"tokenizer_class": "BertTokenizer"}')
            with self.assertRaisesRegex(ValueError, "missing tokenizer.json or vocab.txt"):
                _validate_snapshot(path)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "Install perception dependencies")
    def test_empty_and_malformed_weights_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self._configs(path)
            for content in (b"", b"not safetensors", struct.pack("<Q", 2) + b"{}"):
                (path / "model.safetensors").write_bytes(content)
                with self.assertRaisesRegex(ValueError, "safetensors header|empty or incomplete"):
                    _validate_snapshot(path)


if __name__ == "__main__":
    unittest.main()
