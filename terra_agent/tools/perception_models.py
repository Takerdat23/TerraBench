"""List, download, or validate cached perception checkpoints without inference.

Run ``python -m terra_agent.tools.perception_models --list --profile release``
to inspect the checkpoint IDs used by the 470-task release. Downloads are always
explicit; importing this module or listing a profile does not contact the Hub.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


DEFAULT_MODELS = {
    "sam2": os.getenv("PERCEPTION_SAM2_MODEL", "facebook/sam2.1-hiera-small"),
    "grounding-dino": os.getenv(
        "PERCEPTION_GROUNDING_MODEL", "IDEA-Research/grounding-dino-tiny"
    ),
}

# Include explicit historical variants as well as the tools' default models.
# A task's supplied model ID always takes precedence over a default.
RELEASE_MODELS = {
    "sam2": (
        "facebook/sam2.1-hiera-small",
        "facebook/sam2.1-hiera-large",
        "facebook/sam2.1-hiera-tiny",
        "facebook/sam2-hiera-tiny",
    ),
    "grounding-dino": (
        "IDEA-Research/grounding-dino-tiny",
        "IDEA-Research/grounding-dino-base",
    ),
}


def model_manifest(profile: str = "default", family: str = "all") -> list[dict[str, str]]:
    """Return the selected IDs using only local configuration."""
    if profile not in {"default", "release"}:
        raise ValueError("profile must be default or release")
    if family not in {"all", *DEFAULT_MODELS}:
        raise ValueError("family must be all, sam2, or grounding-dino")
    families = list(DEFAULT_MODELS) if family == "all" else [family]
    return [
        {"family": name, "model_id": model_id}
        for name in families
        for model_id in (
            RELEASE_MODELS[name] if profile == "release" else (DEFAULT_MODELS[name],)
        )
    ]


def _read_config(path: Path, name: str) -> dict[str, Any]:
    file = path / name
    if not file.is_file():
        raise ValueError(f"Incomplete checkpoint {path}: missing {name}")
    try:
        value = json.loads(file.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid checkpoint {path}: malformed {name}") from exc
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Invalid checkpoint {path}: {name} must be a nonempty JSON object")
    return value


def _validate_snapshot(path: Path, family: str | None = None) -> None:
    """Check metadata and safetensors headers without loading tensor data.

    This checks cache structure, not checkpoint inference or model quality.
    """
    config = _read_config(path, "config.json")
    _read_config(path, "preprocessor_config.json")
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise ValueError(f"Invalid checkpoint {path}: config.json has no model_type")
    if family is not None and model_type != {"sam2": "sam2", "grounding-dino": "grounding-dino"}[family]:
        raise ValueError(f"Invalid checkpoint {path}: model_type does not match {family}")
    if model_type == "grounding-dino":
        _read_config(path, "tokenizer_config.json")
        if (path / "tokenizer.json").is_file():
            tokenizer = _read_config(path, "tokenizer.json")
            if not isinstance(tokenizer.get("model"), dict) or not tokenizer["model"]:
                raise ValueError(f"Invalid checkpoint {path}: tokenizer.json has no tokenizer model")
        elif not (path / "vocab.txt").is_file() or not (path / "vocab.txt").read_text(encoding="utf-8").strip():
            raise ValueError(f"Incomplete checkpoint {path}: missing tokenizer.json or vocab.txt")

    index = path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = _read_config(path, index.name).get("weight_map", {})
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid checkpoint {path}: missing shard weight_map")
        if any(not isinstance(name, str) or Path(name).name != name
               or not name.endswith(".safetensors") for name in weight_map.values()):
            raise ValueError(f"Invalid checkpoint {path}: malformed shard filename")
        shards = set(weight_map.values())
        if any(not (path / name).is_file() for name in shards):
            raise ValueError(f"Incomplete checkpoint {path}: missing safetensors shards")
    elif not (path / "model.safetensors").is_file():
        raise ValueError(f"Incomplete checkpoint {path}: missing model.safetensors")
    else:
        weight_map = {}
        shards = {"model.safetensors"}
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("Install perception dependencies: pip install '.[perception]'") from exc
    for name in sorted(shards):
        try:
            with safe_open(str(path / name), framework="numpy") as weights:
                keys = set(weights.keys())
        except Exception as exc:
            raise ValueError(f"Invalid checkpoint {path}: unreadable safetensors header in {name}") from exc
        expected = {key for key, shard in weight_map.items() if shard == name}
        if not keys or not expected <= keys:
            raise ValueError(f"Invalid checkpoint {path}: empty or incomplete tensor index in {name}")


def prepare_model(
    entry: dict[str, str], *, cache_dir: str | None = None, offline: bool = False
) -> dict[str, Any]:
    """Download or verify one cached snapshot; never load a model."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install perception dependencies: pip install '.[perception]'") from exc
    path = Path(snapshot_download(
        repo_id=entry["model_id"],
        cache_dir=cache_dir,
        local_files_only=offline,
        allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"],
    ))
    _validate_snapshot(path, family=entry["family"])
    return {**entry, "cache_path": str(path.resolve()), "offline_validation": offline,
            "validation_scope": "metadata_tokenizer_files_and_safetensors_headers"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all", *DEFAULT_MODELS), default="all")
    parser.add_argument("--profile", choices=("default", "release"), default="default")
    parser.add_argument("--cache-dir", help="Override the Hugging Face cache directory.")
    parser.add_argument("--list", action="store_true", help="List IDs without Hub access.")
    parser.add_argument("--offline", action="store_true", help="Validate cached files only.")
    args = parser.parse_args(argv)
    manifest = model_manifest(args.profile, args.model)
    if args.list:
        print(json.dumps({"profile": args.profile, "models": manifest}, indent=2))
        return 0
    try:
        results = [prepare_model(entry, cache_dir=args.cache_dir, offline=args.offline)
                   for entry in manifest]
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Checkpoint setup failed: {exc}\n")
    print(json.dumps({"profile": args.profile, "models": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
