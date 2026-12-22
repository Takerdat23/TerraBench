"""Route visual tool artifacts to the central agent's native image inputs.

The scientific tool payload is retained verbatim. Display previews are separate
artifacts: they never replace GeoTIFFs, masks, coordinates, or numeric results.
"""
from __future__ import annotations

import base64
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote, urlparse

from agentscope.formatter import FormatterBase
from agentscope.message import ImageBlock, TextBlock
from agentscope.tool import ToolResponse
from PIL import Image, ImageOps

LOGGER = logging.getLogger("climate_agent.tool_images")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".tif", ".tiff", ".bmp"}
_DISPLAY_FORMATS = {"PNG", "JPEG", "WEBP"}
_PATH_TOKEN = re.compile(r"(?:/|\./|data/|plots/)[^\s\"'<>]+\.(?:png|jpe?g|webp|gif|tiff?|bmp)\b", re.I)


def _env(name: str, default: str) -> str:
    """Honor the public TerraBench prefix and existing ClimateAgent settings."""
    return os.getenv(name.replace("CLIMATE_AGENT_", "TERRABENCH_", 1)) or os.getenv(name, default)


@lru_cache(maxsize=32)
def _ollama_vision_capability(base_url: str, model_name: str) -> bool | None:
    """Read explicit local model capabilities; never probe a public endpoint."""
    parsed = urlparse(base_url)
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        return None
    if parsed.scheme not in {"http", "https"}:
        return None
    import requests

    try:
        response = requests.post(
            f"{parsed.scheme}://{parsed.netloc}/api/show",
            json={"model": model_name}, timeout=2,
        )
        response.raise_for_status()
        capabilities = response.json().get("capabilities")
        if isinstance(capabilities, list):
            return "vision" in capabilities
    except (requests.RequestException, ValueError, AttributeError):
        pass
    return None


def supports_image_input(provider: str, model_name: str, base_url: str = "") -> tuple[bool, str]:
    """Conservative auto detection, with local server metadata taking priority."""
    if base_url:
        explicit = _ollama_vision_capability(base_url, model_name)
        if explicit is not None:
            return explicit, "local_model_capabilities"
    name = model_name.lower().strip()
    if provider.lower() == "deepseek" or name.startswith("deepseek"):
        return False, "text_model"
    known = bool(
        re.match(r"^claude-(?:3|4|haiku-4|sonnet-4|opus-4)", name)
        or re.match(r"^gemini-(?:1\.5|2\.|3\.)", name)
        or re.match(r"^(?:gpt-4o|gpt-4\.1|gpt-4\.5|gpt-5|gpt-6)(?:$|[-.])", name)
        or re.match(r"^(?:o1|o3)(?:$|-(?!mini))|^o4-mini", name)
        or re.search(r"(?:qwen.*[-_]vl|internvl|llava|pixtral|llama.*vision)", name)
    )
    return known, "known_image_model" if known else "unknown_model"


@dataclass(frozen=True)
class ToolImageConfig:
    mode: str = "auto"
    max_images: int = 4
    max_edge: int = 1536
    max_bytes: int = 5 * 1024 * 1024

    def __post_init__(self):
        if self.mode not in {"auto", "on", "off"}:
            raise ValueError("TERRABENCH_TOOL_IMAGE_ROUTING must be auto, on, or off.")
        if min(self.max_images, self.max_edge, self.max_bytes) <= 0:
            raise ValueError("Tool-image limits must be positive integers.")

    @classmethod
    def from_env(cls):
        return cls(
            mode=_env("CLIMATE_AGENT_TOOL_IMAGE_ROUTING", "auto").strip().lower(),
            max_images=int(_env("CLIMATE_AGENT_TOOL_IMAGE_MAX_PER_RESULT", "4")),
            max_edge=int(_env("CLIMATE_AGENT_TOOL_IMAGE_MAX_EDGE", "1536")),
            max_bytes=int(_env("CLIMATE_AGENT_TOOL_IMAGE_MAX_BYTES", str(5*1024*1024))),
        )


def _priority(label: str) -> int:
    label = label.lower()
    if any(s in label for s in ["overlay", "output_image", "figure", "preview"]):
        return 0
    if any(s in label for s in ["truecolor_png", "before_image", "after_image", "image_path"]):
        return 1
    return 2


def _candidate_paths(value: Any, label: str = "result"):
    if isinstance(value, dict):
        for key, child in value.items():
            # Raw masks and support rasters remain machine-readable artifacts;
            # their overlays are the intended human/model visual products.
            if key in {"valid_mask_path", "raster_path", "mask_path", "magnitude_path"}:
                continue
            yield from _candidate_paths(child, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            yield from _candidate_paths(child, f"{label}[{i}]")
    elif isinstance(value, str):
        parsed = urlparse(value)
        if Path(parsed.path).suffix.lower() in _IMAGE_SUFFIXES and "\n" not in value:
            yield label, value


class ToolImageRouter:
    """AgentScope tool postprocessor, scoped to one central-agent run."""

    def __init__(self, *, provider: str, model_name: str, artifact_dir: Path,
                 formatter: Any, base_url: str = "", config: ToolImageConfig | None = None):
        self.config = config or ToolImageConfig.from_env()
        self.artifact_dir = Path(artifact_dir)
        self.model_name = model_name
        if self.config.mode == "off":
            supported, reason = False, "disabled_by_configuration"
        elif self.config.mode == "on":
            supported, reason = True, "enabled_by_configuration"
        else:
            supported, reason = supports_image_input(provider, model_name, base_url)
        if not getattr(formatter, "support_vision", False):
            supported, reason = False, "formatter_has_no_image_support"
        self.enabled, self.reason = supported, reason
        self.results_with_images = self.images_attached = self.images_skipped = 0

    def summary(self):
        return dict(mode=self.config.mode, enabled=self.enabled, capability_source=self.reason,
                    model=self.model_name, max_images_per_result=self.config.max_images,
                    max_display_edge=self.config.max_edge, max_image_bytes=self.config.max_bytes,
                    results_with_images=self.results_with_images, images_attached=self.images_attached,
                    images_skipped=self.images_skipped)

    def _prepare(self, label: str, path: str) -> tuple[ImageBlock, dict]:
        parsed = urlparse(path)
        if parsed.scheme not in {"", "file"}:
            # Explicit native HTTP images are passed through separately. JSON
            # path references must be readable locally to avoid broken API input.
            raise ValueError("image reference is not a local readable artifact")
        local = Path(unquote(parsed.path) if parsed.scheme == "file" else path).expanduser().resolve()
        if not local.is_file():
            raise ValueError("image artifact is missing")
        if local.stat().st_size > 50*1024*1024:
            raise ValueError("source image exceeds 50 MiB")
        raw = local.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            if im.width*im.height > 40_000_000:
                raise ValueError("source image exceeds 40 million pixels; use its preview")
            if im.mode not in {"RGB", "RGBA", "L", "LA", "P", "1"}:
                raise ValueError("numeric raster is not a display image; use an RGB preview")
            im.load()
            image = ImageOps.exif_transpose(im).copy()
            original_size = list(im.size)
            original_format = im.format
            can_use_original = (original_format in _DISPLAY_FORMATS and max(image.size) <= self.config.max_edge
                                and len(raw) <= self.config.max_bytes
                                and im.getexif().get(274, 1) == 1
                                and not getattr(im, "is_animated", False))
        # Every image gets an immutable snapshot. Later tool calls may overwrite
        # their output filename; older turns must continue to show the old bytes.
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        if not can_use_original:
            image.thumbnail((self.config.max_edge, self.config.max_edge), Image.Resampling.LANCZOS)
            encoded = io.BytesIO()
            image.save(encoded, format="PNG")
            if encoded.tell() > self.config.max_bytes:
                encoded = io.BytesIO()
                image.convert("RGB").save(encoded, format="JPEG", quality=85)
            if encoded.tell() > self.config.max_bytes:
                raise ValueError("display image exceeds the configured byte limit")
            data = encoded.getvalue()
            suffix = ".png" if data.startswith(b"\x89PNG") else ".jpeg"
        else:
            data = raw
            suffix = {"PNG": ".png", "JPEG": ".jpeg", "WEBP": ".webp"}[original_format]
        display = self.artifact_dir / (hashlib.sha256(data).hexdigest() + suffix)
        if not display.exists():
            display.write_bytes(data)
        record = dict(label=label, original_path=str(local), original_sha256=digest,
                      display_path=str(display), display_sha256=hashlib.sha256(data).hexdigest(),
                      original_size=original_size, display_size=list(image.size),
                      derived_preview=not can_use_original, immutable_snapshot=True)
        return ImageBlock(type="image", source={"type": "url", "url": str(display)}), record

    def _inline_image(self, data: bytes) -> tuple[ImageBlock, dict]:
        if len(data) > 50*1024*1024:
            raise ValueError("inline source image exceeds 50 MiB")
        with Image.open(io.BytesIO(data)) as image:
            suffix = "." + ("jpeg" if image.format == "JPEG" else image.format.lower())
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        path = self.artifact_dir / (hashlib.sha256(data).hexdigest() + suffix)
        if not path.exists():
            path.write_bytes(data)
        return self._prepare("native_image", str(path))

    def _native_image(self, block: dict) -> tuple[ImageBlock, dict]:
        src = block.get("source") or {}
        if not src and "data" in block:  # MCP image content
            src = {"type": "base64", "data": block["data"], "media_type": block.get("mimeType")}
        if src.get("type") == "base64":
            data = base64.b64decode(src["data"], validate=True)
            return self._inline_image(data)
        if src.get("type") == "url":
            url = src["url"]
            if url.startswith("data:image/"):
                header, data = url.split(",", 1)
                if ";base64" not in header:
                    raise ValueError("inline image URL must use base64")
                return self._native_image({"source": {"type": "base64", "data": data}})
            if urlparse(url).scheme in {"http", "https"}:
                import requests
                try:
                    response = requests.get(url, stream=True, timeout=10)
                    try:
                        response.raise_for_status()
                        data = bytearray()
                        for chunk in response.iter_content(64*1024):
                            data.extend(chunk)
                            if len(data) > 50*1024*1024:
                                raise ValueError("remote source image exceeds 50 MiB")
                    finally:
                        response.close()
                except requests.RequestException as exc:
                    raise ValueError(f"remote image fetch failed: {type(exc).__name__}") from exc
                block, record = self._inline_image(bytes(data))
                record["remote_url"] = url
                return block, record
            return self._prepare("native_image", url)
        raise ValueError("unsupported native image source")

    def __call__(self, tool_call: dict, response: ToolResponse) -> ToolResponse:
        if not response.is_last:
            return response
        content = list(response.content or [])
        native = [b for b in content if b.get("type") == "image"]
        if not self.enabled:
            if not native:
                return response
            result = copy(response)
            result.content = [b if b.get("type") != "image" else TextBlock(
                type="text", text="Image content was not forwarded because central image routing is disabled. "
                + str(b.get("source", {}).get("url", ""))) for b in content]
            return result
        candidates = list(_candidate_paths(response.metadata or {}))
        for b in content:
            if b.get("type") != "text":
                continue
            text = b.get("text", "")
            try:
                value = json.JSONDecoder().raw_decode(text.lstrip())[0]
                candidates.extend(_candidate_paths(value))
            except (ValueError, TypeError):
                candidates.extend(("text.image", m.group()) for m in _PATH_TOKEN.finditer(text))
        attached, skipped, seen = [], [], set()
        new_blocks = [b for b in content if b.get("type") != "image"]
        items = [("native", b) for b in native] + [("path", pair) for pair in sorted(candidates, key=lambda c: _priority(c[0]))]
        for kind, item in items:
            identity = json.dumps(item, sort_keys=True) if kind == "native" else str(Path(item[1]).expanduser().resolve())
            if identity in seen:
                continue
            seen.add(identity)
            label, path = ("native_image", "native image") if kind == "native" else item
            if len(attached) >= self.config.max_images:
                skipped.append(dict(label=label, path=path, reason="per_result_image_limit"))
                continue
            try:
                if kind == "native":
                    block, record = self._native_image(item)
                elif urlparse(path).scheme in {"http", "https"}:
                    block, record = self._native_image({"source": {"type": "url", "url": path}})
                    record["label"] = label
                else:
                    block, record = self._prepare(label, path)
                display = block["source"]["url"]
                # The same file can be reported in both metadata and content.
                if any(b["source"]["url"] == display for b in new_blocks if b.get("type") == "image"):
                    continue
                attached.append(record)
                new_blocks.append(TextBlock(type="text", text=f"Visual artifact from {tool_call.get('name')}: {label}; "
                                            f"image input = {display}. Read quantities/CRS from the original tool payload."))
                new_blocks.append(block)
            except (OSError, ValueError, KeyError, Image.DecompressionBombError) as exc:
                skipped.append(dict(label=label, path=path, reason=str(exc)))
        if not items:
            return response
        routing = dict(tool=tool_call.get("name"), tool_call_id=tool_call.get("id"),
                       attached=attached, skipped=skipped)
        new_blocks.append(TextBlock(type="text", text=json.dumps({"tool_image_routing": routing})))
        result = copy(response)
        result.content = new_blocks
        result.metadata = {**(response.metadata or {}), "tool_image_routing": routing}
        self.results_with_images += bool(attached)
        self.images_attached += len(attached)
        self.images_skipped += len(skipped)
        LOGGER.info("Tool image routing: tool=%s attached=%d skipped=%d", tool_call.get("name"), len(attached), len(skipped))
        return result


class ToolImageFormatter(FormatterBase):
    """Use provider-native image formatting and preserve tool/result ordering."""

    def __init__(self, formatter: Any):
        self._formatter = formatter
        if hasattr(formatter, "promote_tool_result_images"):
            formatter.promote_tool_result_images = True

    def __getattr__(self, name):
        return getattr(self._formatter, name)

    async def format(self, msgs, **kwargs):
        formatted = await self._formatter.format(msgs, **kwargs)
        # AgentScope's Responses formatter appends function_call_output after
        # its promoted image message. Keep the result before the related image.
        for i in range(len(formatted)):
            if formatted[i].get("type") != "function_call_output":
                continue
            j = i
            while j > 0:
                previous = formatted[j-1]
                parts = previous.get("content")
                if not (previous.get("role") == "user" and isinstance(parts, list)
                        and parts and parts[0].get("type") == "input_text"
                        and parts[0].get("text", "").startswith("<system-info>The following")
                        and any(p.get("type") == "input_image" for p in parts)):
                    break
                j -= 1
            if j < i:
                formatted.insert(j, formatted.pop(i))
        return formatted
