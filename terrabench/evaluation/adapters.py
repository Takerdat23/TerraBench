"""Compatibility adapters for the canonical ClimateAgent scorer.

The scorer itself stays unchanged. These helpers accept the small public
TerraBench examples while retaining native trajectories and answer metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from terrabench.evaluation import trace_metrics as canonical
from terrabench.schemas.trace_schema import Trace

DEFAULT_MAPPING_PATH = Path(__file__).with_name("tool_group_mapping.json")
MISSING_ANSWER = object()


def answer_payload(payload: Any) -> Any:
    """Extract legacy answer wrappers without repairing their field records."""

    while isinstance(payload, dict):
        if "answers" in payload:
            payload = payload["answers"]
        elif "final_json" in payload:
            payload = payload["final_json"]
        else:
            break
    if isinstance(payload, dict) and "trace" in payload and "trajectory" not in payload:
        fields = {key: value for key, value in payload.items() if key not in {"trace", "metadata"}}
        if fields:
            return fields
    return payload


def is_trace_payload(payload: Any) -> bool:
    if isinstance(payload, dict):
        return any(key in payload for key in ("trajectory", "steps", "trace", "messages"))
    return isinstance(payload, list) and any(
        isinstance(step, dict) and "type" in step for step in payload
    )


def trace_payload(payload: Any) -> dict[str, Any] | list[Any]:
    """Convert simplified steps; preserve native trajectory objects unchanged.

    A success status is not evidence of a successful observation. Only supplied
    output/content becomes an observation, and absent arguments stay absent.
    """

    if isinstance(payload, Trace):
        payload = payload.to_dict()
    if payload is None:
        return {"trajectory": []}
    if isinstance(payload, dict) and "trajectory" in payload:
        return payload
    if isinstance(payload, list) and not any(
        isinstance(step, dict)
        and (
            step.get("type") in {"tool", "tool_call"}
            or (
                step.get("type") == "tools"
                and any(key in step for key in ("arguments", "input"))
            )
        )
        for step in payload
    ):
        return payload
    metadata: Any = {}
    if isinstance(payload, dict):
        metadata = payload.get("metadata", {})
        for key in ("steps", "trace", "messages"):
            if key in payload:
                nested = payload[key]
                if isinstance(nested, dict):
                    return trace_payload(nested)
                steps = nested
                break
        else:
            steps = []
    else:
        steps = payload
    if not isinstance(steps, list):
        raise ValueError("Trace steps must be a list.")

    trajectory: list[Any] = []
    for step in steps:
        if not isinstance(step, dict):
            trajectory.append(step)
            continue
        step_type = step.get("type", step.get("role"))
        if step_type not in {"tool", "tools", "tool_call"}:
            trajectory.append(step)
            continue
        # Native calls already refer to separate observation entries.
        if step_type == "tools" and "args" in step and not any(
            key in step for key in ("arguments", "input", "content", "observation", "output")
        ):
            trajectory.append(step)
            continue

        name = step.get("name") or step.get("tool") or step.get("tool_name") or ""
        call: dict[str, Any] = {"type": "tools", "name": name}
        for key in ("arguments", "args", "input"):
            if key in step:
                call["args"] = step[key]
                break
        trajectory.append(call)
        output = step.get("output", step.get("content", step.get("observation")))
        if output is None:
            continue
        status = str(step.get("status", "")).lower()
        if status in {"error", "failed", "failure"}:
            output = {"error": {"status": step["status"], "output": output}}
        if not isinstance(output, str):
            output = json.dumps(output, ensure_ascii=False)
        trajectory.append({"type": "observation", "name": name, "output": output})
    return {"metadata": metadata, "trajectory": trajectory}


def score_payload_pair(
    *,
    prediction_trace: Any,
    reference_trace: Any,
    prediction_answer: Any = MISSING_ANSWER,
    reference_answer: Any = MISSING_ANSWER,
    mapping_path: str | Path | None = None,
    prediction_source: str | Path | None = None,
    reference_source: str | Path | None = None,
    prediction_answer_source: str | Path | None = None,
    reference_answer_source: str | Path | None = None,
    prediction_answer_file: Path | None = None,
    reference_answer_file: Path | None = None,
) -> dict[str, Any]:
    """Run one canonical pair with explicitly selected, isolated sidecars."""

    with TemporaryDirectory(prefix="terrabench-score-") as temp_dir:
        root = Path(temp_dir)
        pred_dir, gt_dir = root / "prediction", root / "reference"
        pred_dir.mkdir()
        gt_dir.mkdir()
        pred_path, gt_path = pred_dir / "Main_trace.json", gt_dir / "Main_trace.json"
        for path, payload in (
            (pred_path, trace_payload(prediction_trace)),
            (gt_path, trace_payload(reference_trace)),
        ):
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        for path, payload, original in (
            (pred_dir / "number_prediction.json", prediction_answer, prediction_answer_file),
            (gt_dir / "number_ground_truth.json", reference_answer, reference_answer_file),
        ):
            if original is not None:
                path.write_bytes(original.read_bytes())
            elif payload is not MISSING_ANSWER:
                path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        row = canonical.evaluate_trace_pair(
            pred_path, gt_path, Path(mapping_path) if mapping_path else DEFAULT_MAPPING_PATH
        )

    row["row_id"] = str(Path(prediction_source).parent) if prediction_source else "prediction"
    row["pred_trace"] = str(prediction_source) if prediction_source else None
    row["gt_trace"] = str(reference_source) if reference_source else None
    answer = row["diagnostics"]["answer"]
    answer["pred_answer_path"] = (
        str(prediction_answer_source) if prediction_answer_source else None
    )
    answer["gt_answer_path"] = str(reference_answer_source) if reference_answer_source else None
    return row
