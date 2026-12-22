"""Training-free geospatial perception tools for TerraBench workflows.

The public tools in this module deliberately expose three task-level primitives
instead of individual model APIs:

* :func:`segment_objects` -- point/box/text-prompted SAM2 segmentation;
* :func:`ground_objects` -- Grounding-DINO detections refined into SAM2 masks;
* :func:`detect_change` -- bi-temporal, model-free change candidates with
  optional semantic restriction and SAM2 boundary refinement.

All model imports and checkpoint loads are lazy.  GeoTIFF inputs produce a
GeoTIFF mask and georeferenced GeoJSON; ordinary PNG/JPEG inputs produce a PNG
mask and pixel-coordinate GeoJSON.  This keeps the tools directly usable for
visual inputs while preserving geospatial provenance whenever it exists.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageFilter

try:
    from agentscope.message import TextBlock
    from agentscope.tool import ToolResponse
except ImportError:  # Standalone CLI can still run before the full agent env exists.
    @dataclass
    class TextBlock:  # type: ignore[no-redef]
        type: str
        text: str

    @dataclass
    class ToolResponse:  # type: ignore[no-redef]
        content: list[Any]
        metadata: Optional[dict[str, Any]] = None

DEFAULT_SAM2_MODEL = os.getenv(
    "PERCEPTION_SAM2_MODEL",
    "facebook/sam2.1-hiera-small",
)
DEFAULT_GROUNDING_MODEL = os.getenv(
    "PERCEPTION_GROUNDING_MODEL",
    "IDEA-Research/grounding-dino-tiny",
)
DEFAULT_OUTPUT_DIR = os.getenv("PERCEPTION_OUTPUT_DIR", "./data/perception")

__all__ = [
    "DEFAULT_GROUNDING_MODEL",
    "DEFAULT_SAM2_MODEL",
    "detect_change",
    "ground_objects",
    "segment_objects",
]


@dataclass(frozen=True)
class ImageContext:
    path: Path
    image: Image.Image
    rgb: np.ndarray
    width: int
    height: int
    crs: Any = None
    transform: Any = None
    raster_profile: Optional[dict[str, Any]] = None
    valid_mask: Optional[np.ndarray] = None

    @property
    def georeferenced(self) -> bool:
        return self.crs is not None and self.transform is not None


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "to_string"):
        try:
            return value.to_string()
        except Exception:
            pass
    return value


def _ok(payload: Mapping[str, Any]) -> ToolResponse:
    cleaned = _sanitize(payload)
    return ToolResponse(
        content=[TextBlock(type="text", text=json.dumps(cleaned))],
        metadata=cleaned,
    )


def _error(message: str) -> ToolResponse:
    return ToolResponse(
        content=[TextBlock(type="text", text=f"Error: {message}")],
        metadata={"error": True, "message": message},
    )


def _require_file(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Image not found: {resolved}")
    return resolved


def _percentile_rgb(data: np.ndarray, *, band_axis: int = -1) -> np.ndarray:
    """Convert image data to display-ready RGB using an explicit band axis."""
    array = np.asarray(data)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    elif array.ndim == 3:
        array = np.moveaxis(array, band_axis, -1)
    else:
        raise ValueError(f"Expected a 2D/3D image array, got shape {array.shape}.")
    array = array[..., :3]
    if array.shape[-1] < 3:
        array = np.repeat(array[..., :1], 3, axis=-1)

    # Display RGB is already scaled. Stretching each date independently changes
    # its colours and can manufacture differences between otherwise equal pixels.
    if array.dtype == np.uint8:
        return array.copy()

    output = np.zeros(array.shape, dtype=np.uint8)
    for band_index in range(3):
        band = np.asarray(array[..., band_index], dtype=np.float32)
        finite = np.isfinite(band)
        if not finite.any():
            continue
        low, high = np.nanpercentile(band[finite], (2.0, 98.0))
        if not math.isfinite(float(low)) or not math.isfinite(float(high)):
            continue
        if high <= low:
            output[..., band_index] = np.where(finite, np.clip(band, 0, 255), 0).astype(np.uint8)
        else:
            scaled = np.clip((band - low) / (high - low), 0.0, 1.0)
            output[..., band_index] = np.where(finite, scaled * 255.0, 0).astype(np.uint8)
    return output


def _load_image(path: str | Path) -> ImageContext:
    resolved = _require_file(path)
    raster_suffixes = {".tif", ".tiff", ".geotiff"}
    if resolved.suffix.lower() in raster_suffixes:
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError(
                "GeoTIFF input requires rasterio. Install/update the project environment "
                "with `conda env update -f environment.yml --prune`."
            ) from exc
        with rasterio.open(resolved) as dataset:
            from rasterio.enums import ColorInterp

            colour_bands = {colour: index + 1 for index, colour in enumerate(dataset.colorinterp)}
            descriptions = {str(name).lower(): index + 1
                            for index, name in enumerate(dataset.descriptions) if name}
            if all(c in colour_bands for c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)):
                indices = [colour_bands[c] for c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)]
            elif all(name in descriptions for name in ("red", "green", "blue")):
                indices = [descriptions[name] for name in ("red", "green", "blue")]
            else:
                indices = list(range(1, min(3, dataset.count) + 1))
            data = dataset.read(indices, masked=True)
            valid = (~np.any(np.ma.getmaskarray(data), axis=0)
                     & np.all(np.isfinite(data.data), axis=0))
            display_data = (np.ma.filled(data, 0) if data.dtype == np.uint8
                            else np.ma.filled(data.astype(np.float32), np.nan))
            rgb = _percentile_rgb(display_data, band_axis=0)
            profile = dataset.profile.copy()
            crs = dataset.crs
            transform = dataset.transform
        image = Image.fromarray(rgb, mode="RGB")
        return ImageContext(
            path=resolved,
            image=image,
            rgb=rgb,
            width=image.width,
            height=image.height,
            crs=crs,
            transform=transform,
            raster_profile=profile,
            valid_mask=valid,
        )

    with Image.open(resolved) as source:
        rgba = source.convert("RGBA")
        valid = np.asarray(rgba)[..., 3] > 0
        image = rgba.convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    return ImageContext(
        path=resolved,
        image=image,
        rgb=rgb,
        width=image.width,
        height=image.height,
        valid_mask=valid,
    )


def _resolve_device(requested: str) -> str:
    import torch

    normalized = requested.strip().lower()
    if normalized != "auto":
        if normalized.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device {requested!r}, but CUDA is unavailable. Use device='cpu' or 'auto'."
            )
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=4)
def _load_sam2(model_id: str, device: str) -> tuple[Any, Any]:
    try:
        from transformers import Sam2Model, Sam2Processor
    except ImportError as exc:
        raise ImportError(
            "SAM2 requires transformers>=4.57.0 and torch. Update the project environment "
            "and run `python -m terra_agent.tools.perception_models --model sam2`."
        ) from exc
    processor = Sam2Processor.from_pretrained(model_id)
    model = Sam2Model.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


@lru_cache(maxsize=4)
def _load_grounding(model_id: str, device: str) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "Grounding DINO requires transformers and torch. Update the project environment "
            "and run `python -m terra_agent.tools.perception_models --model grounding-dino`."
        ) from exc
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


def _move_batch_to_device(batch: Any, device: str) -> Any:
    if hasattr(batch, "to"):
        return batch.to(device)
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def _normalise_query(query: str) -> str:
    terms = [term.strip().lower().rstrip(".") for term in query.split(".") if term.strip()]
    if not terms:
        raise ValueError("query/prompt must contain at least one object description.")
    return ". ".join(terms) + "."


def _run_grounding(
    image: Image.Image,
    query: str,
    *,
    model_id: str,
    device: str,
    box_threshold: float,
    text_threshold: float,
    max_objects: int,
) -> list[dict[str, Any]]:
    import torch

    processor, model = _load_grounding(model_id, device)
    normalized_query = _normalise_query(query)
    inputs = processor(images=image, text=normalized_query, return_tensors="pt")
    inputs = _move_batch_to_device(inputs, device)
    with torch.inference_mode():
        outputs = model(**inputs)

    post_kwargs = {
        "box_threshold": float(box_threshold),
        "text_threshold": float(text_threshold),
        "target_sizes": [image.size[::-1]],
    }
    try:
        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            **post_kwargs,
        )[0]
    except TypeError:
        # Transformers 5 renamed box_threshold to threshold.
        post_kwargs["threshold"] = post_kwargs.pop("box_threshold")
        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            **post_kwargs,
        )[0]

    boxes = result.get("boxes", [])
    scores = result.get("scores", [])
    labels = result.get("text_labels", result.get("labels", []))
    detections: list[dict[str, Any]] = []
    for box, score, label in zip(boxes, scores, labels):
        box_values = box.detach().cpu().tolist() if hasattr(box, "detach") else list(box)
        score_value = float(score.detach().cpu().item() if hasattr(score, "detach") else score)
        detections.append(
            {
                "label": str(label),
                "bbox": [float(value) for value in box_values],
                "score": score_value,
            }
        )
    detections.sort(key=lambda item: item["score"], reverse=True)
    return detections[:max_objects]


def _as_box_list(bbox: Optional[Sequence[Any]]) -> list[list[float]]:
    if bbox is None:
        return []
    values = list(bbox)
    if len(values) == 4 and all(isinstance(value, (int, float)) for value in values):
        values = [values]
    boxes: list[list[float]] = []
    for item in values:
        candidate = [float(value) for value in item]
        if len(candidate) != 4:
            raise ValueError("Each bbox must be [x_min, y_min, x_max, y_max] in image pixels.")
        x_min, y_min, x_max, y_max = candidate
        if x_max <= x_min or y_max <= y_min:
            raise ValueError(f"Invalid bbox with non-positive extent: {candidate}")
        boxes.append(candidate)
    return boxes


def _as_point_list(points: Optional[Sequence[Sequence[float]]]) -> list[list[float]]:
    if points is None:
        return []
    output: list[list[float]] = []
    for point in points:
        candidate = [float(value) for value in point]
        if len(candidate) != 2:
            raise ValueError("Each point must be [x, y] in image pixels.")
        output.append(candidate)
    return output


def _run_sam2(
    image: Image.Image,
    *,
    boxes: Sequence[Sequence[float]],
    points: Sequence[Sequence[float]],
    point_labels: Sequence[int],
    model_id: str,
    device: str,
) -> tuple[np.ndarray, list[float]]:
    import torch

    processor, model = _load_sam2(model_id, device)
    processor_kwargs: dict[str, Any] = {"images": image, "return_tensors": "pt"}
    if boxes:
        processor_kwargs["input_boxes"] = [[list(map(float, box)) for box in boxes]]
    elif points:
        # A point list is interpreted as positive/negative refinements for one object.
        processor_kwargs["input_points"] = [[[list(map(float, point)) for point in points]]]
        processor_kwargs["input_labels"] = [[[int(label) for label in point_labels]]]
    else:
        raise ValueError("SAM2 requires at least one bbox or point prompt.")

    inputs = processor(**processor_kwargs)
    inputs = _move_batch_to_device(inputs, device)
    with torch.inference_mode():
        outputs = model(**inputs, multimask_output=False)
    processed = processor.post_process_masks(
        outputs.pred_masks.detach().cpu(),
        inputs["original_sizes"].detach().cpu(),
        mask_threshold=0.0,
        binarize=True,
    )[0]
    masks = processed.detach().cpu().numpy() if hasattr(processed, "detach") else np.asarray(processed)
    while masks.ndim > 3 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks[None, ...]
    if masks.ndim != 3:
        masks = np.reshape(masks, (-1, image.height, image.width))
    masks = masks.astype(bool)

    scores_array = getattr(outputs, "iou_scores", None)
    if scores_array is None:
        scores = [1.0] * len(masks)
    else:
        raw_scores = np.asarray(scores_array.detach().cpu()).reshape(-1)
        scores = [float(value) for value in raw_scores[: len(masks)]]
        if len(scores) < len(masks):
            scores.extend([1.0] * (len(masks) - len(scores)))
    return masks, scores


def _ensure_output_dir(output_dir: Optional[str]) -> Path:
    output = Path(output_dir or DEFAULT_OUTPUT_DIR).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def _artifact_stem(prefix: str, paths: Sequence[Path], descriptor: str) -> str:
    digest = hashlib.sha256()
    digest.update(b"perception-v2")
    for path in paths:
        digest.update(str(path).encode("utf-8"))
        stat = path.stat()
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    digest.update(descriptor.encode("utf-8"))
    return f"{prefix}_{digest.hexdigest()[:12]}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _component_masks(mask: np.ndarray, min_region_pixels: int = 1) -> list[np.ndarray]:
    """Return 8-connected components without requiring scipy."""
    binary = np.asarray(mask, dtype=bool)
    try:
        from scipy import ndimage

        labels, count = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.uint8))
        if count == 0:
            return []
        sizes = np.bincount(labels.reshape(-1), minlength=count + 1)
        selected = np.flatnonzero(sizes >= max(1, int(min_region_pixels)))
        selected = selected[selected != 0]
        return [(labels == int(label)) for label in selected]
    except ImportError:
        pass

    height, width = binary.shape
    seen = np.zeros_like(binary, dtype=bool)
    components: list[np.ndarray] = []
    for start_y, start_x in zip(*np.nonzero(binary & ~seen)):
        if seen[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        seen[start_y, start_x] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for neighbor_y in range(max(0, y - 1), min(height, y + 2)):
                for neighbor_x in range(max(0, x - 1), min(width, x + 2)):
                    if binary[neighbor_y, neighbor_x] and not seen[neighbor_y, neighbor_x]:
                        seen[neighbor_y, neighbor_x] = True
                        stack.append((neighbor_y, neighbor_x))
        if len(pixels) >= max(1, int(min_region_pixels)):
            component = np.zeros_like(binary, dtype=bool)
            rows, columns = zip(*pixels)
            component[np.asarray(rows), np.asarray(columns)] = True
            components.append(component)
    return components


def _filter_components(mask: np.ndarray, min_region_pixels: int) -> tuple[np.ndarray, list[np.ndarray]]:
    components = _component_masks(mask, min_region_pixels=min_region_pixels)
    if not components:
        return np.zeros_like(mask, dtype=bool), []
    merged = np.logical_or.reduce(components)
    return merged, components


def _component_box(component: np.ndarray, padding: int = 2) -> list[float]:
    rows, columns = np.nonzero(component)
    height, width = component.shape
    return [
        float(max(0, columns.min() - padding)),
        float(max(0, rows.min() - padding)),
        float(min(width, columns.max() + 1 + padding)),
        float(min(height, rows.max() + 1 + padding)),
    ]


def _pixel_geometry(component: np.ndarray) -> dict[str, Any]:
    x_min, y_min, x_max, y_max = _component_box(component, padding=0)
    return {
        "type": "Polygon",
        "coordinates": [[
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
            [x_min, y_min],
        ]],
    }


def _geospatial_features(mask: np.ndarray, context: ImageContext) -> list[dict[str, Any]]:
    components = _component_masks(mask, min_region_pixels=1)
    if not context.georeferenced:
        return [
            {
                "type": "Feature",
                "properties": {"region_id": index + 1, "pixel_count": int(component.sum())},
                "geometry": _pixel_geometry(component),
            }
            for index, component in enumerate(components)
        ]

    from rasterio.features import shapes

    features: list[dict[str, Any]] = []
    region_id = 0
    for geometry, value in shapes(
        mask.astype(np.uint8),
        mask=mask.astype(bool),
        transform=context.transform,
        connectivity=8,
    ):
        if int(value) != 1:
            continue
        region_id += 1
        features.append(
            {
                "type": "Feature",
                "properties": {"region_id": region_id},
                "geometry": geometry,
            }
        )
    return features


def _area_m2(features: Sequence[Mapping[str, Any]], context: ImageContext) -> Optional[float]:
    if not context.georeferenced or not features:
        return None
    try:
        from pyproj import CRS, Transformer
        from shapely.geometry import shape
        from shapely.ops import transform as transform_geometry

        source_crs = CRS.from_user_input(context.crs)
        if source_crs.is_projected:
            unit_factor = float(source_crs.axis_info[0].unit_conversion_factor or 1.0)
            return float(
                sum(shape(feature["geometry"]).area for feature in features)
                * unit_factor
                * unit_factor
            )
        transformer = Transformer.from_crs(source_crs, "EPSG:6933", always_xy=True)
        return float(
            sum(
                transform_geometry(transformer.transform, shape(feature["geometry"])).area
                for feature in features
            )
        )
    except Exception:
        # The mask remains valid even if optional area conversion is unavailable.
        return None


def _write_overlay(context: ImageContext, mask: np.ndarray, output_path: Path) -> None:
    base = context.image.convert("RGBA")
    alpha = Image.fromarray((mask.astype(np.uint8) * 128), mode="L")
    color = Image.new("RGBA", base.size, (255, 45, 45, 0))
    color.putalpha(alpha)
    Image.alpha_composite(base, color).save(output_path)


def _write_artifacts(
    mask: np.ndarray,
    context: ImageContext,
    *,
    output_dir: Path,
    stem: str,
    properties: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    valid = (np.asarray(context.valid_mask, dtype=bool) if context.valid_mask is not None
             else np.ones((context.height, context.width), dtype=bool))
    clean_mask = np.asarray(mask, dtype=bool) & valid
    features = _geospatial_features(clean_mask, context)
    shared_properties = _sanitize(properties or {})
    for feature in features:
        feature["properties"].update(shared_properties)

    if context.georeferenced:
        import rasterio

        mask_path = output_dir / f"{stem}_mask.tif"
        profile = dict(context.raster_profile or {})
        profile.update(
            driver="GTiff",
            height=context.height,
            width=context.width,
            count=1,
            dtype="uint8",
            nodata=None,
            compress="deflate",
            transform=context.transform,
            crs=context.crs,
        )
        # Zero is a valid negative class, not nodata. Embed the actual usable
        # support in the TIFF so readers can distinguish negatives from unknown.
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(mask_path, "w", **profile) as destination:
                destination.write(clean_mask.astype(np.uint8), 1)
                destination.write_mask(valid.astype(np.uint8) * 255)
        artifact_type = "geospatial_mask"
    else:
        mask_path = output_dir / f"{stem}_mask.png"
        Image.fromarray(clean_mask.astype(np.uint8) * 255, mode="L").save(mask_path)
        artifact_type = "pixel_mask"

    valid_path = output_dir / f"{stem}_valid.png"
    Image.fromarray(valid.astype(np.uint8) * 255, mode="L").save(valid_path)

    vector_path = output_dir / f"{stem}_mask.geojson"
    collection: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
    }
    if context.georeferenced:
        collection["crs"] = {
            "type": "name",
            "properties": {"name": str(context.crs)},
        }
    vector_path.write_text(json.dumps(collection, indent=2), encoding="utf-8")

    overlay_path = output_dir / f"{stem}_overlay.png"
    _write_overlay(context, clean_mask, overlay_path)
    area_m2 = _area_m2(features, context)
    return {
        "artifact_type": artifact_type,
        "raster_path": str(mask_path),
        "vector_path": str(vector_path),
        "overlay_path": str(overlay_path),
        "raster_sha256": _sha256(mask_path),
        "vector_sha256": _sha256(vector_path),
        "overlay_sha256": _sha256(overlay_path),
        "valid_mask_path": str(valid_path),
        "valid_mask_sha256": _sha256(valid_path),
        "crs": str(context.crs) if context.georeferenced else None,
        "georeferenced": context.georeferenced,
        "pixel_count": int(clean_mask.sum()),
        "pixel_fraction": float(clean_mask.mean()),
        "valid_pixel_count": int(valid.sum()),
        "valid_pixel_fraction": float(valid.mean()),
        "pixel_fraction_of_valid": float(clean_mask.sum() / valid.sum()) if valid.any() else None,
        "area_m2": area_m2,
        "area_km2": area_m2 / 1_000_000.0 if area_m2 is not None else None,
        "num_regions": len(features),
    }


def _validate_prompts(
    context: ImageContext,
    boxes: Sequence[Sequence[float]],
    points: Sequence[Sequence[float]],
) -> None:
    for box in boxes:
        x_min, y_min, x_max, y_max = box
        if x_min < 0 or y_min < 0 or x_max > context.width or y_max > context.height:
            raise ValueError(
                f"bbox {list(box)} lies outside image bounds [0, 0, {context.width}, {context.height}]."
            )
    for point in points:
        x, y = point
        if x < 0 or y < 0 or x >= context.width or y >= context.height:
            raise ValueError(
                f"point {list(point)} lies outside image bounds [0, 0, {context.width}, {context.height}]."
            )


def segment_objects(
    image_path: str,
    *,
    prompt: Optional[str] = None,
    bbox: Optional[Sequence[Any]] = None,
    points: Optional[Sequence[Sequence[float]]] = None,
    point_labels: Optional[Sequence[int]] = None,
    confidence: float = 0.30,
    text_threshold: float = 0.25,
    max_objects: int = 100,
    sam2_model_id: str = DEFAULT_SAM2_MODEL,
    grounding_model_id: str = DEFAULT_GROUNDING_MODEL,
    device: str = "auto",
    min_region_pixels: int = 1,
    output_dir: Optional[str] = None,
) -> ToolResponse:
    """Segment objects in an image and materialize auditable raster/vector masks.

    Args:
        image_path: Local GeoTIFF, PNG, or JPEG path. GeoTIFF is preferred for
            TerraBench because its CRS/transform are propagated to the outputs.
        prompt: Optional text category such as ``flooded water`` or ``buildings``.
            Text prompting runs Grounding DINO first and then SAM2 on the boxes.
        bbox: One pixel box ``[x_min,y_min,x_max,y_max]`` or a list of boxes.
        points: Pixel points ``[[x,y], ...]`` refining one object.
        point_labels: SAM labels aligned to points (1 positive, 0 negative).
        confidence: Grounding-DINO box threshold used with a text prompt.
        text_threshold: Grounding-DINO token/phrase threshold.
        max_objects: Maximum grounded objects to pass to SAM2.
        sam2_model_id: Hugging Face SAM2 checkpoint id.
        grounding_model_id: Hugging Face Grounding-DINO checkpoint id.
        device: ``auto``, ``cpu``, ``cuda``, or another torch device.
        min_region_pixels: Remove connected mask regions smaller than this size.
        output_dir: Artifact directory (default ``./data/perception``).

    Returns:
        ToolResponse metadata containing mask/GeoJSON/overlay paths, checksums,
        CRS, object/region counts, and area when the source is georeferenced.
    """
    try:
        if not 0.0 <= confidence <= 1.0 or not 0.0 <= text_threshold <= 1.0:
            raise ValueError("confidence and text_threshold must be between 0 and 1.")
        if max_objects < 1:
            raise ValueError("max_objects must be >= 1.")
        context = _load_image(image_path)
        resolved_device = _resolve_device(device)
        boxes = _as_box_list(bbox)
        point_values = _as_point_list(points)
        labels = list(point_labels or [1] * len(point_values))
        if len(labels) != len(point_values):
            raise ValueError("point_labels length must equal points length.")
        if any(label not in (0, 1) for label in labels):
            raise ValueError("point_labels may contain only 0 (negative) or 1 (positive).")
        if point_values and (boxes or prompt):
            raise ValueError(
                "Point refinement cannot be combined with bbox/text prompts in one call; "
                "use either points, boxes, or a text prompt."
            )

        detections: list[dict[str, Any]] = []
        if prompt:
            detections = _run_grounding(
                context.image,
                prompt,
                model_id=grounding_model_id,
                device=resolved_device,
                box_threshold=confidence,
                text_threshold=text_threshold,
                max_objects=max_objects,
            )
            boxes.extend(detection["bbox"] for detection in detections)
        if not boxes and not point_values:
            raise ValueError("Provide prompt, bbox, or points. Automatic unprompted segmentation is not enabled.")
        _validate_prompts(context, boxes, point_values)

        masks, mask_scores = _run_sam2(
            context.image,
            boxes=boxes,
            points=point_values,
            point_labels=labels,
            model_id=sam2_model_id,
            device=resolved_device,
        )
        merged = np.logical_or.reduce(masks) if len(masks) else np.zeros((context.height, context.width), dtype=bool)
        if context.valid_mask is not None:
            merged &= context.valid_mask
        merged, _ = _filter_components(merged, min_region_pixels=max(1, min_region_pixels))
        output = _ensure_output_dir(output_dir)
        descriptor = json.dumps([
            prompt, boxes, point_values, labels, confidence, text_threshold,
            max_objects, sam2_model_id, grounding_model_id, resolved_device,
            max(1, min_region_pixels),
        ])
        stem = _artifact_stem("segment", [context.path], descriptor)
        artifacts = _write_artifacts(
            merged,
            context,
            output_dir=output,
            stem=stem,
            properties={"tool": "segment_objects", "prompt": prompt},
        )
        return _ok(
            {
                **artifacts,
                "tool": "segment_objects",
                "image_path": str(context.path),
                "image_size": [context.width, context.height],
                "prompt": prompt,
                "prompt_boxes": boxes,
                "prompt_points": point_values,
                "detections": detections,
                "num_masks": int(len(masks)),
                "mask_scores": mask_scores,
                "model": sam2_model_id,
                "grounding_model": grounding_model_id if prompt else None,
                "device": resolved_device,
                "training_required": False,
            }
        )
    except Exception as exc:
        return _error(f"segment_objects failed: {exc}")


def _tile_windows(width: int, height: int, size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    if size == 0 or (width <= size and height <= size):
        return [(0, 0, width, height)]

    def offsets(length: int) -> list[int]:
        last = max(0, length - size)
        step = max(1, round(size * (1.0 - overlap)))
        return sorted(set([*range(0, last + 1, step), last]))

    return [(x, y, min(width, x + size), min(height, y + size))
            for y in offsets(height) for x in offsets(width)]


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def _ground_candidates(
    context: ImageContext, query: str, *, tile_size: int, tile_overlap: float,
    max_box_fraction: float, nms_iou: float, model_id: str, device: str,
    confidence: float, text_threshold: float, max_objects: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Localize on overlapping tiles, preserving full-image pixel coordinates."""
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    windows = _tile_windows(context.width, context.height, tile_size, tile_overlap)
    for bounds in windows:
        left, top, right, bottom = bounds
        if context.valid_mask is not None and not context.valid_mask[top:bottom, left:right].any():
            continue
        image = context.image if len(windows) == 1 else context.image.crop(bounds)
        detections = _run_grounding(
            image, query, model_id=model_id, device=device, box_threshold=confidence,
            text_threshold=text_threshold, max_objects=max_objects,
        )
        for original in detections:
            detection = dict(original)
            box = np.asarray(detection["bbox"], dtype=float)
            reason = None
            if box.shape != (4,) or not np.isfinite(box).all():
                reason = "invalid_box"
            else:
                # DINO occasionally overshoots a border by a fraction of a pixel.
                box[[0, 2]] = np.clip(box[[0, 2]], 0, image.width)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, image.height)
                fraction = ((box[2] - box[0]) * (box[3] - box[1])
                            / (image.width * image.height))
                detection["box_fraction_of_tile"] = float(fraction)
                if box[2] <= box[0] or box[3] <= box[1]:
                    reason = "empty_box"
                elif fraction > max_box_fraction:
                    reason = "box_exceeds_max_box_fraction"
                elif len(windows) > 1 and (
                    (left > 0 and box[0] <= 1) or (top > 0 and box[1] <= 1)
                    or (right < context.width and box[2] >= image.width - 1)
                    or (bottom < context.height and box[3] >= image.height - 1)
                ):
                    reason = "truncated_at_internal_tile_edge"
                box += np.asarray([left, top, left, top])
                detection["bbox"] = box.tolist()
            detection["tile_bounds"] = list(bounds)
            if reason:
                rejected.append({**detection, "rejection_reason": reason})
            else:
                candidates.append(detection)

    kept: list[dict[str, Any]] = []
    for detection in sorted(candidates, key=lambda d: d["score"], reverse=True):
        duplicate = any(
            detection["label"] == previous["label"]
            and _box_iou(detection["bbox"], previous["bbox"]) > nms_iou
            for previous in kept
        )
        if duplicate:
            rejected.append({**detection, "rejection_reason": "duplicate_box"})
        elif len(kept) >= max_objects:
            rejected.append({**detection, "rejection_reason": "max_objects_limit"})
        else:
            kept.append(detection)
    return kept, rejected, len(windows)


def ground_objects(
    image_path: str,
    query: str,
    *,
    confidence: float = 0.30,
    text_threshold: float = 0.25,
    max_objects: int = 100,
    create_masks: bool = True,
    grounding_model_id: str = DEFAULT_GROUNDING_MODEL,
    sam2_model_id: str = DEFAULT_SAM2_MODEL,
    device: str = "auto",
    min_region_pixels: int = 1,
    tile_size: int = 0,
    tile_overlap: float = 0.25,
    max_box_fraction: float = 0.8,
    nms_iou: float = 0.5,
    output_dir: Optional[str] = None,
) -> ToolResponse:
    """Detect text-named objects and optionally refine detections into SAM2 masks.

    Typical TerraBench queries include ``buildings``, ``roads``, ``bridges``,
    ``agricultural fields``, ``solar panels``, and ``storm debris``.  With a
    GeoTIFF input, each detection receives a geospatial footprint in the output
    GeoJSON and the merged mask can feed existing GIS overlay/statistics tools.

    ``tile_size`` enables overlapping pixel tiles (0 keeps the full image).
    Boxes crossing internal tile borders are excluded, and duplicates are
    suppressed in full-image coordinates. ``max_box_fraction`` rejects boxes
    occupying more than that fraction of a tile/image; set 1.0 explicitly for
    legitimate scene-scale targets. Rejections remain in the diagnostics, not
    the object count. Outputs are model candidates, not validated whole objects.
    """
    try:
        if not 0.0 <= confidence <= 1.0 or not 0.0 <= text_threshold <= 1.0:
            raise ValueError("confidence and text_threshold must be between 0 and 1.")
        if max_objects < 1:
            raise ValueError("max_objects must be >= 1.")
        if tile_size < 0 or not 0 <= tile_overlap < 1:
            raise ValueError("tile_size must be >= 0 and tile_overlap must be in [0, 1).")
        if not 0 < max_box_fraction <= 1 or not 0 <= nms_iou <= 1:
            raise ValueError("max_box_fraction must be in (0, 1] and nms_iou in [0, 1].")
        context = _load_image(image_path)
        resolved_device = _resolve_device(device)
        detections, rejected, tile_count = _ground_candidates(
            context, query, tile_size=tile_size, tile_overlap=tile_overlap,
            max_box_fraction=max_box_fraction, nms_iou=nms_iou,
            model_id=grounding_model_id,
            device=resolved_device,
            confidence=confidence,
            text_threshold=text_threshold,
            max_objects=max_objects,
        )
        boxes = [detection["bbox"] for detection in detections]
        _validate_prompts(context, boxes, [])
        if create_masks and boxes:
            masks, mask_scores = _run_sam2(
                context.image,
                boxes=boxes,
                points=[],
                point_labels=[],
                model_id=sam2_model_id,
                device=resolved_device,
            )
        else:
            masks = np.zeros((0, context.height, context.width), dtype=bool)
            mask_scores = []

        if create_masks and boxes and len(masks) != len(detections):
            raise ValueError("SAM2 returned a different number of masks than detection boxes.")
        if len(masks):
            object_masks = [np.asarray(mask, dtype=bool) for mask in masks]
        else:
            object_masks = []
            for box in boxes:
                box_mask = np.zeros((context.height, context.width), dtype=bool)
                x_min, y_min, x_max, y_max = [int(round(value)) for value in box]
                box_mask[max(0, y_min):min(context.height, y_max), max(0, x_min):min(context.width, x_max)] = True
                object_masks.append(box_mask)
        if context.valid_mask is not None:
            object_masks = [mask & context.valid_mask for mask in object_masks]
        object_masks = [
            _filter_components(mask, min_region_pixels=max(1, min_region_pixels))[0]
            for mask in object_masks
        ]
        usable_detections, usable_masks, usable_scores = [], [], []
        for index, (detection, mask) in enumerate(zip(detections, object_masks)):
            x0, y0, x1, y1 = detection["bbox"]
            inside = mask[max(0, math.floor(y0)):min(context.height, math.ceil(y1)),
                          max(0, math.floor(x0)):min(context.width, math.ceil(x1))].sum()
            outside_fraction = 1.0 - float(inside / mask.sum()) if mask.any() else 0.0
            detection["mask_outside_box_fraction"] = outside_fraction
            if not mask.any() or outside_fraction > 0.5:
                rejected.append({**detection, "rejection_reason": (
                    "empty_mask" if not mask.any() else "mask_mostly_outside_detection_box")})
                continue
            usable_detections.append(detection)
            usable_masks.append(mask)
            usable_scores.append(mask_scores[index] if index < len(mask_scores) else None)
        detections, object_masks, mask_scores = usable_detections, usable_masks, usable_scores
        if object_masks:
            merged = np.logical_or.reduce(object_masks)
        else:
            merged = np.zeros((context.height, context.width), dtype=bool)
        merged, _ = _filter_components(merged, min_region_pixels=max(1, min_region_pixels))

        object_features: list[dict[str, Any]] = []
        for index, detection in enumerate(detections):
            detection["object_id"] = index + 1
            detection["mask_index"] = index if create_masks else None
            detection["mask_score"] = mask_scores[index] if index < len(mask_scores) else None
            object_mask = object_masks[index] if index < len(object_masks) else np.zeros_like(merged)
            detection_features = _geospatial_features(object_mask, context)
            detection_area_m2 = _area_m2(detection_features, context)
            detection["pixel_count"] = int(object_mask.sum())
            detection["area_m2"] = detection_area_m2
            detection["area_km2"] = (
                detection_area_m2 / 1_000_000.0 if detection_area_m2 is not None else None
            )
            for feature in detection_features:
                feature["properties"].update(
                    {
                        "object_id": index + 1,
                        "label": detection["label"],
                        "score": detection["score"],
                        "mask_score": detection["mask_score"],
                    }
                )
                object_features.append(feature)
        output = _ensure_output_dir(output_dir)
        descriptor = json.dumps([query, confidence, text_threshold, max_objects, create_masks,
                                 min_region_pixels, tile_size, tile_overlap, max_box_fraction,
                                 nms_iou, grounding_model_id, sam2_model_id])
        stem = _artifact_stem("ground", [context.path], descriptor)
        artifacts = _write_artifacts(
            merged,
            context,
            output_dir=output,
            stem=stem,
            properties={"tool": "ground_objects", "query": query},
        )

        objects_vector_path = output / f"{stem}_objects.geojson"
        objects_collection: dict[str, Any] = {
            "type": "FeatureCollection",
            "features": object_features,
        }
        if context.georeferenced:
            objects_collection["crs"] = {
                "type": "name",
                "properties": {"name": str(context.crs)},
            }
        objects_vector_path.write_text(
            json.dumps(objects_collection, indent=2),
            encoding="utf-8",
        )

        detections_path = output / f"{stem}_detections.json"
        detections_path.write_text(
            json.dumps(
                {
                    "image_path": str(context.path),
                    "query": query,
                    "crs": str(context.crs) if context.georeferenced else None,
                    "objects": detections,
                    "rejected_detections": rejected,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return _ok(
            {
                **artifacts,
                "tool": "ground_objects",
                "image_path": str(context.path),
                "image_size": [context.width, context.height],
                "query": query,
                "objects": detections,
                "count": len(detections),
                "quality_status": "candidate_only" if detections else "needs_review",
                "whole_objects_validated": False,
                "rejected_detections": rejected,
                "rejected_detection_count": len(rejected),
                "tile_size": tile_size,
                "tile_count": tile_count,
                "tile_overlap": tile_overlap,
                "max_box_fraction": max_box_fraction,
                "nms_iou": nms_iou,
                "mask_outside_box_fraction_limit": 0.5,
                "caveat": (
                    "Counts refer to retained model candidates, not validated whole targets. "
                    "No usable detections means unresolved localization, not zero exposure. "
                    "Inspect rejected detections and coverage; tiling can omit boundary objects."
                ),
                "detections_path": str(detections_path),
                "detections_sha256": _sha256(detections_path),
                "objects_vector_path": str(objects_vector_path),
                "objects_vector_sha256": _sha256(objects_vector_path),
                "model": grounding_model_id,
                "segmentation_model": sam2_model_id if create_masks else None,
                "masks_created": bool(create_masks),
                "device": resolved_device,
                "training_required": False,
            }
        )
    except Exception as exc:
        return _error(f"ground_objects failed: {exc}")


def _align_after_to_before(before: ImageContext, after: ImageContext) -> tuple[np.ndarray, np.ndarray]:
    if before.georeferenced and after.georeferenced:
        same_grid = (
            before.width == after.width
            and before.height == after.height
            and str(before.crs) == str(after.crs)
            and before.transform == after.transform
        )
        if same_grid:
            valid = after.valid_mask
            if valid is None:
                valid = np.ones((before.height, before.width), dtype=bool)
            return after.rgb, valid
        from rasterio.enums import Resampling
        from rasterio.warp import reproject

        source_valid = after.valid_mask
        if source_valid is None:
            source_valid = np.ones((after.height, after.width), dtype=bool)
        destination = np.full((3, before.height, before.width), np.nan, dtype=np.float32)
        source = np.moveaxis(after.rgb, -1, 0).astype(np.float32)
        # Exclude invalid source pixels from interpolation, not only from the
        # final mask: their display fill must not darken valid boundary pixels.
        source[:, ~source_valid] = np.nan
        for band_index in range(3):
            reproject(
                source=source[band_index],
                destination=destination[band_index],
                src_transform=after.transform,
                src_crs=after.crs,
                src_nodata=np.nan,
                dst_transform=before.transform,
                dst_crs=before.crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        destination_valid = np.zeros((before.height, before.width), dtype=np.uint8)
        reproject(
            source=source_valid.astype(np.uint8),
            destination=destination_valid,
            src_transform=after.transform,
            src_crs=after.crs,
            dst_transform=before.transform,
            dst_crs=before.crs,
            resampling=Resampling.nearest,
        )
        valid = destination_valid.astype(bool) & np.isfinite(destination).all(axis=0)
        rgb = np.rint(np.nan_to_num(destination, nan=0.0)).clip(0, 255).astype(np.uint8)
        return np.moveaxis(rgb, 0, -1), valid
    if before.width != after.width or before.height != after.height:
        raise ValueError(
            "Non-georeferenced before/after images must have identical dimensions; "
            f"got {before.width}x{before.height} and {after.width}x{after.height}."
        )
    valid = after.valid_mask
    if valid is None:
        valid = np.ones((before.height, before.width), dtype=bool)
    return after.rgb, valid


def _otsu_threshold(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    finite = np.clip(finite, 0.0, 1.0)
    histogram, edges = np.histogram(finite, bins=256, range=(0.0, 1.0))
    probabilities = histogram.astype(np.float64) / max(1, histogram.sum())
    centers = (edges[:-1] + edges[1:]) / 2.0
    cumulative_probability = np.cumsum(probabilities)
    cumulative_mean = np.cumsum(probabilities * centers)
    total_mean = cumulative_mean[-1]
    denominator = cumulative_probability * (1.0 - cumulative_probability)
    variance = np.zeros_like(denominator)
    valid = denominator > 0
    variance[valid] = (
        (total_mean * cumulative_probability[valid] - cumulative_mean[valid]) ** 2
        / denominator[valid]
    )
    return float(centers[int(np.argmax(variance))])


def _change_magnitude(
    before_rgb: np.ndarray, after_rgb: np.ndarray, valid: Optional[np.ndarray] = None,
) -> np.ndarray:
    before_float = before_rgb.astype(np.float32) / 255.0
    after_float = after_rgb.astype(np.float32) / 255.0
    if valid is None:
        valid = np.ones(before_rgb.shape[:2], dtype=bool)
    if not valid.any():
        raise ValueError("Before/after images have no common valid pixels.")
    # Per-image centering reduces uniform illumination differences while retaining
    # spatially localized spectral/color changes.
    before_centered = before_float - np.median(before_float[valid], axis=0)
    after_centered = after_float - np.median(after_float[valid], axis=0)
    centered_change = np.sqrt(np.mean((after_centered - before_centered) ** 2, axis=2))
    raw_change = np.sqrt(np.mean((after_float - before_float) ** 2, axis=2))
    magnitude = np.maximum(centered_change, 0.35 * raw_change)
    robust_high = float(np.nanpercentile(magnitude[valid], 99.5))
    if robust_high > 0:
        magnitude = np.clip(magnitude / robust_high, 0.0, 1.0)
    return np.where(valid, magnitude, 0.0).astype(np.float32)


def _smooth_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.asarray(mask, dtype=bool)
    size = max(3, radius * 2 + 1)
    if size % 2 == 0:
        size += 1
    image = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L")
    # Closing then opening removes pinholes and isolated pixels without scipy.
    closed = image.filter(ImageFilter.MaxFilter(size=size)).filter(ImageFilter.MinFilter(size=size))
    opened = closed.filter(ImageFilter.MinFilter(size=size)).filter(ImageFilter.MaxFilter(size=size))
    return np.asarray(opened) >= 128


def _semantic_union(
    context: ImageContext,
    query: str,
    *,
    model_id: str,
    sam2_model_id: str,
    device: str,
    confidence: float,
    text_threshold: float,
    max_objects: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    detections = _run_grounding(
        context.image,
        query,
        model_id=model_id,
        device=device,
        box_threshold=confidence,
        text_threshold=text_threshold,
        max_objects=max_objects,
    )
    boxes = [item["bbox"] for item in detections]
    if not boxes:
        return np.zeros((context.height, context.width), dtype=bool), detections
    masks, _ = _run_sam2(
        context.image,
        boxes=boxes,
        points=[],
        point_labels=[],
        model_id=sam2_model_id,
        device=device,
    )
    return np.logical_or.reduce(masks), detections


def detect_change(
    before_image: str,
    after_image: str,
    *,
    prompt: Optional[str] = None,
    threshold: Optional[float] = None,
    min_region_pixels: int = 64,
    morphology_radius: int = 1,
    refine_with_sam2: bool = True,
    confidence: float = 0.30,
    text_threshold: float = 0.25,
    max_objects: int = 100,
    grounding_model_id: str = DEFAULT_GROUNDING_MODEL,
    sam2_model_id: str = DEFAULT_SAM2_MODEL,
    device: str = "auto",
    output_dir: Optional[str] = None,
) -> ToolResponse:
    """Detect bi-temporal visual change without task-specific training.

    The default route computes a robust color-vector change magnitude, selects
    an Otsu threshold (or the supplied normalized threshold), cleans small
    regions, and optionally intersects each candidate with a SAM2 boundary mask.
    Refinement never adds pixels lacking temporal-change evidence. A text
    ``prompt`` restricts candidates to Grounding-DINO+SAM2
    semantic masks observed in either date.  GeoTIFF inputs are reprojected to
    the before-image grid and produce georeferenced artifacts.

    This is an auditable training-free baseline, not the separately published
    AnyChange implementation.  The returned ``method`` field makes that
    distinction explicit for benchmark reporting.
    """
    try:
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1, or null for Otsu.")
        if min_region_pixels < 1:
            raise ValueError("min_region_pixels must be >= 1.")
        if max_objects < 1:
            raise ValueError("max_objects must be >= 1.")
        before = _load_image(before_image)
        after_original = _load_image(after_image)
        after_rgb, after_valid = _align_after_to_before(before, after_original)
        after = ImageContext(
            path=after_original.path,
            image=Image.fromarray(after_rgb, mode="RGB"),
            rgb=after_rgb,
            width=before.width,
            height=before.height,
            crs=before.crs,
            transform=before.transform,
            raster_profile=before.raster_profile,
            valid_mask=after_valid,
        )

        before_valid = before.valid_mask
        if before_valid is None:
            before_valid = np.ones((before.height, before.width), dtype=bool)
        valid = before_valid & after_valid
        magnitude = _change_magnitude(before.rgb, after.rgb, valid)
        selected_threshold = float(threshold) if threshold is not None else _otsu_threshold(magnitude[valid])
        candidate = (magnitude > selected_threshold) & valid

        resolved_device: Optional[str] = None
        semantic_detections: dict[str, Any] = {"before": [], "after": []}
        if prompt:
            resolved_device = _resolve_device(device)
            before_semantic, before_detections = _semantic_union(
                before,
                prompt,
                model_id=grounding_model_id,
                sam2_model_id=sam2_model_id,
                device=resolved_device,
                confidence=confidence,
                text_threshold=text_threshold,
                max_objects=max_objects,
            )
            after_semantic, after_detections = _semantic_union(
                after,
                prompt,
                model_id=grounding_model_id,
                sam2_model_id=sam2_model_id,
                device=resolved_device,
                confidence=confidence,
                text_threshold=text_threshold,
                max_objects=max_objects,
            )
            candidate &= before_semantic | after_semantic
            semantic_detections = {"before": before_detections, "after": after_detections}

        candidate = _smooth_binary(candidate, morphology_radius) & valid
        candidate, components = _filter_components(candidate, min_region_pixels=min_region_pixels)
        candidate_regions = len(components)
        candidate_fraction = float(candidate.mean())

        refined = False
        refinement_stats = {
            "policy": "intersect_temporal_candidate",
            "attempted_components": 0, "refined_components": 0,
            "fallback_components": 0, "unprocessed_components": len(components),
            "sam_pixels_outside_candidate": 0,
        }
        if refine_with_sam2 and components:
            if resolved_device is None:
                resolved_device = _resolve_device(device)
            boxes = [_component_box(component) for component in components[:max_objects]]
            masks, _ = _run_sam2(
                after.image,
                boxes=boxes,
                points=[],
                point_labels=[],
                model_id=sam2_model_id,
                device=resolved_device,
            )
            if len(masks):
                if len(masks) != len(boxes):
                    raise ValueError("SAM2 returned a different number of masks than change candidates.")
                # SAM2 sees only the after image. Its full object is not evidence
                # that the full object changed. Keep temporal support and retain
                # raw components that could not be refined or exceeded the budget.
                retained = []
                refinement_stats["attempted_components"] = len(masks)
                refinement_stats["unprocessed_components"] = len(components) - len(masks)
                for index, component in enumerate(components):
                    if index >= len(masks):
                        retained.append(component)
                        continue
                    sam_mask = np.asarray(masks[index], dtype=bool) & valid
                    refinement_stats["sam_pixels_outside_candidate"] += int((sam_mask & ~component).sum())
                    overlap, _ = _filter_components(sam_mask & component, min_region_pixels)
                    if overlap.any():
                        retained.append(overlap)
                        refinement_stats["refined_components"] += 1
                    else:
                        retained.append(component)
                        refinement_stats["fallback_components"] += 1
                candidate = np.logical_or.reduce(retained) & valid
                candidate, components = _filter_components(candidate, min_region_pixels)
                refined = refinement_stats["refined_components"] > 0

        output = _ensure_output_dir(output_dir)
        descriptor = json.dumps([prompt, selected_threshold, min_region_pixels, morphology_radius,
                                 refine_with_sam2, max_objects, confidence, text_threshold,
                                 grounding_model_id, sam2_model_id])
        stem = _artifact_stem("change", [before.path, after_original.path], descriptor)
        artifacts = _write_artifacts(
            candidate,
            replace(before, valid_mask=valid),
            output_dir=output,
            stem=stem,
            properties={"tool": "detect_change", "prompt": prompt},
        )
        magnitude_path = output / f"{stem}_magnitude.png"
        Image.fromarray(np.clip(magnitude * 255.0, 0, 255).astype(np.uint8), mode="L").save(magnitude_path)
        return _ok(
            {
                **artifacts,
                "tool": "detect_change",
                "before_image": str(before.path),
                "after_image": str(after_original.path),
                "image_size": [before.width, before.height],
                "prompt": prompt,
                "threshold": selected_threshold,
                "threshold_method": "user" if threshold is not None else "otsu",
                "candidate_region_count": candidate_regions,
                "candidate_fraction_before_sam2": candidate_fraction,
                "sam2_refined": refined,
                "refinement_stats": refinement_stats,
                "quality_status": "candidate_only",
                "surface_change_validated": False,
                "coverage_complete": bool(valid.all()),
                "semantic_detections": semantic_detections,
                "magnitude_path": str(magnitude_path),
                "magnitude_sha256": _sha256(magnitude_path),
                "method": "training_free_color_vector_change_with_optional_grounding_sam2",
                "model": sam2_model_id if refined or prompt else None,
                "grounding_model": grounding_model_id if prompt else None,
                "device": resolved_device,
                "training_required": False,
                "caveat": (
                    "Training-free visual change is sensitive to seasonal, atmospheric, "
                    "illumination, and co-registration differences; validate masks before "
                    "interpreting them as physical damage or land-cover conversion."
                ),
            }
        )
    except Exception as exc:
        return _error(f"detect_change failed: {exc}")
