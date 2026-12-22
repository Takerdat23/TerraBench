"""Portable TerraBench item loaders."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from terrabench.schemas.answer_schema import NumericGroundTruth
from terrabench.schemas.item_schema import VALID_TRACKS, BenchmarkItemSchema
from terrabench.schemas.trace_schema import Trace
from terrabench.utils.json_utils import read_json


@dataclass(frozen=True)
class BenchmarkItem:
    """Loaded benchmark item folder."""

    root: Path
    question: BenchmarkItemSchema
    trace: Trace
    ground_truth: list[NumericGroundTruth]
    raw: dict[str, Any]


def load_ground_truth(path: str | Path) -> list[NumericGroundTruth]:
    return _ground_truth_from_payload(read_json(path))


def _ground_truth_from_payload(payload: Any) -> list[NumericGroundTruth]:
    if isinstance(payload, dict) and "answers" in payload:
        payload = payload["answers"]
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        raise ValueError("number_ground_truth.json must be a list or object.")
    if not all(isinstance(item, dict) for item in payload):
        raise ValueError("Every ground-truth field must be an object.")
    return [NumericGroundTruth.from_mapping(item) for item in payload]


def load_item(item_dir: str | Path) -> BenchmarkItem:
    """Load a TerraBench item from a folder."""

    root = Path(item_dir).expanduser().resolve()
    question_path = root / "question_input.json"
    trace_path = root / "Main_trace.json"
    truth_path = root / "number_ground_truth.json"
    return _load_item_files(question_path, trace_path, truth_path)


def _load_item_files(question_path: Path, trace_path: Path, truth_path: Path) -> BenchmarkItem:
    question_payload = read_json(question_path)
    trace_payload = read_json(trace_path)
    truth_payload = read_json(truth_path)
    truth = _ground_truth_from_payload(truth_payload)
    question = BenchmarkItemSchema.from_mapping(question_payload)
    trace = Trace.from_payload(trace_payload)
    return BenchmarkItem(
        root=question_path.parent,
        question=question,
        trace=trace,
        ground_truth=truth,
        raw={
            "question_input": question_payload,
            "Main_trace": trace_payload,
            "number_ground_truth": truth_payload,
        },
    )


def _release_file(root: Path, record: dict[str, Any], key: str) -> Path:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Release record must define {key} as a relative file path.")
    relative = Path(value)
    resolved = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not resolved.is_relative_to(root):
        raise ValueError(f"Release file {key} must stay inside the release directory.")
    return resolved


def _reference_values_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without conflating booleans and numeric answers."""
    if any(isinstance(value, float) and not math.isfinite(value) for value in (left, right)):
        raise ValueError("Reference answers must not contain non-finite numbers.")
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _reference_values_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _reference_values_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def load_release(release_dir: str | Path, *, track: str | None = None) -> list[BenchmarkItem]:
    """Load a downloaded Hugging Face release without network access.

    Read ``data/*.jsonl`` and the three files declared by each record. Serialized
    ``reference_answers_json`` must agree with the answer sidecar. Original
    values, null tolerances, and native trajectory records are retained; task
    counts are determined by the release rather than a fixed benchmark size.
    ``track``, when provided, is one of the public benchmark track names.
    """

    root = Path(release_dir).expanduser().resolve()
    if track is not None and track not in VALID_TRACKS:
        raise ValueError(f"Unsupported track {track!r}; expected one of {sorted(VALID_TRACKS)}.")
    data_files = sorted((root / "data").glob("*.jsonl"))
    if not data_files:
        raise FileNotFoundError(f"No release JSONL files found under {root / 'data'}.")
    items = []
    seen_ids: set[str] = set()
    for data_file in data_files:
        with data_file.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("Release record must be an object.")
                    question = BenchmarkItemSchema.from_mapping(record)
                    if question.item_id in seen_ids:
                        raise ValueError(f"Duplicate item_id: {question.item_id}.")
                    seen_ids.add(question.item_id)
                    if track is not None and question.track != track:
                        continue
                    item = _load_item_files(
                        _release_file(root, record, "question_input_file"),
                        _release_file(root, record, "reference_trace_file"),
                        _release_file(root, record, "reference_answers_file"),
                    )
                    for name in ("item_id", "question", "track", "answer_keys"):
                        if getattr(item.question, name) != getattr(question, name):
                            raise ValueError(f"Release record and question_input disagree on {name}.")
                    answers_json = record.get("reference_answers_json")
                    if not isinstance(answers_json, str):
                        raise ValueError("reference_answers_json must be a JSON string.")
                    if not _reference_values_equal(
                        json.loads(answers_json), item.raw["number_ground_truth"]
                    ):
                        raise ValueError("reference_answers_json disagrees with the answer sidecar.")
                    item.raw["release_record"] = record
                    items.append(item)
                except (ValueError, TypeError, OSError) as exc:
                    raise ValueError(f"{data_file}:{line_number}: {exc}") from exc
    return items
