"""Public evaluation APIs backed by the canonical ClimateAgent scorer."""

from __future__ import annotations

from json import JSONDecodeError
from pathlib import Path
from typing import Any

import yaml

from terrabench.evaluation import trace_metrics as canonical
from terrabench.evaluation.adapters import (
    DEFAULT_MAPPING_PATH,
    MISSING_ANSWER,
    answer_payload,
    is_trace_payload,
    score_payload_pair,
)
from terrabench.evaluation.tool_metrics import apply_tooluse_weights
from terrabench.schemas.metric_schema import MetricReport
from terrabench.utils.json_utils import read_json, write_json


def _weights_from_config(path: str | Path | None) -> dict[str, float] | None:
    if path is None:
        return None
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("Evaluation weights must be a mapping.")
    weights = payload.get("tooluse_weights", payload)
    if not isinstance(weights, dict):
        raise ValueError("tooluse_weights must be a mapping.")
    return {str(key): float(value) for key, value in weights.items()}


def _selected_answer(
    payload: Any, path: Path, *, role: str
) -> tuple[Any, Path | None, Path | None]:
    if isinstance(payload, dict) and any(key in payload for key in ("answers", "final_json")):
        return answer_payload(payload), path, None
    if not is_trace_payload(payload):
        return answer_payload(payload), path, path
    if isinstance(payload, dict) and "trace" in payload and "trajectory" not in payload:
        fields = answer_payload(payload)
        if fields is not payload:
            return fields, path, None
    sidecar = canonical._select_answer_sidecar(path.parent, answer_role=role)
    return MISSING_ANSWER, sidecar, sidecar


def _selected_trace(
    payload: Any, path: Path, explicit: str | Path | None, *, role: str
) -> tuple[Any, Path | None]:
    if explicit is not None:
        selected = Path(explicit)
        return read_json(selected), selected
    if is_trace_payload(payload):
        return payload, path
    selected = canonical._select_trace_for_directory(path.parent, trace_role=role)
    return (read_json(selected), selected) if selected is not None else (None, None)


def _read_evaluation_input(path: Path, trace_override: str | Path | None) -> Any:
    try:
        return read_json(path)
    except ValueError as exc:
        if not isinstance(exc, JSONDecodeError) and not isinstance(exc.__cause__, JSONDecodeError):
            raise
        named_trace = (
            path.name == "Main_trace.json"
            or path.match("row_*_trace.json")
            or path.match("single_agent_*.json")
        )
        if named_trace or (
            trace_override is not None and path.resolve() == Path(trace_override).resolve()
        ):
            raise
        # Keep malformed answer files for the canonical sidecar loader, which
        # reports their parse errors and lets strict CLI runs write a report.
        return None


def evaluate_prediction(
    prediction_path: str | Path,
    ground_truth_path: str | Path,
    *,
    trace_path: str | Path | None = None,
    weights_path: str | Path | None = None,
    pred_trace_path: str | Path | None = None,
    mapping_path: str | Path | None = None,
) -> MetricReport:
    """Score one answer file or native trace, discovering sibling trace/sidecars.

    ``trace_path`` names the reference trace; ``pred_trace_path`` overrides the
    prediction trace. Legacy embedded answers and simplified steps are accepted
    without adding missing answer fields or successful observations.
    """

    pred_path, gt_path = Path(prediction_path), Path(ground_truth_path)
    prediction = _read_evaluation_input(pred_path, pred_trace_path)
    ground_truth = _read_evaluation_input(gt_path, trace_path)
    pred_answer, pred_answer_path, pred_answer_file = _selected_answer(
        prediction, pred_path, role="pred"
    )
    gt_answer, gt_answer_path, gt_answer_file = _selected_answer(ground_truth, gt_path, role="gt")
    pred_trace, pred_source = _selected_trace(prediction, pred_path, pred_trace_path, role="pred")
    gt_trace, gt_source = _selected_trace(ground_truth, gt_path, trace_path, role="gt")
    row = score_payload_pair(
        prediction_trace=pred_trace,
        reference_trace=gt_trace,
        prediction_answer=pred_answer,
        reference_answer=gt_answer,
        mapping_path=mapping_path,
        prediction_source=pred_source,
        reference_source=gt_source,
        prediction_answer_source=pred_answer_path,
        reference_answer_source=gt_answer_path,
        prediction_answer_file=pred_answer_file,
        reference_answer_file=gt_answer_file,
    )
    apply_tooluse_weights(row["metrics"], _weights_from_config(weights_path))
    return MetricReport(
        metrics=dict(row["metrics"]),
        details={
            **row["diagnostics"],
            "numeric": row["diagnostics"]["answer"]["field_scores"],
            "tool": row["diagnostics"],
            "rows": [row],
        },
    )


def _single_pair_report(row: dict[str, Any], mapping_path: Path) -> dict[str, Any]:
    rows = [row]
    followed = canonical._count_format_followed_answers(rows)
    issues = canonical._collect_gt_answer_issues(rows)
    return {
        "mapping_path": str(mapping_path),
        "counts": {
            "paired_rows": 1,
            "pred_only_rows": 0,
            "gt_only_rows": 0,
            "answer_format_followed_rows": followed,
            "answer_format_failed_rows": 1 - followed,
            "gt_answer_issue_rows": len(issues),
        },
        "pred_only": [],
        "gt_only": [],
        "gt_answer_issues": issues,
        "answer_diagnostics": canonical._summarize_answer_fields(rows),
        "aggregate_metrics": canonical._aggregate_rows(rows),
        "rows": rows,
    }


def evaluate_paths(
    pred_root: str | Path,
    gt_root: str | Path,
    mapping_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate native traces; explicitly selected files always form one pair."""

    pred_path, gt_path = Path(pred_root), Path(gt_root)
    selected_mapping = Path(mapping_path) if mapping_path else DEFAULT_MAPPING_PATH
    if pred_path.is_file() and gt_path.is_file():
        row = canonical.evaluate_trace_pair(pred_path, gt_path, selected_mapping)
        return _single_pair_report(row, selected_mapping)
    if pred_path.is_dir() and gt_path.is_dir():
        pred_trace = canonical._select_trace_for_directory(pred_path, trace_role="pred")
        gt_trace = canonical._select_trace_for_directory(gt_path, trace_role="gt")
        if (
            pred_trace is not None
            and gt_trace is not None
            and len(canonical._discover_trace_files(pred_path, trace_role="pred")) == 1
            and len(canonical._discover_trace_files(gt_path, trace_role="gt")) == 1
        ):
            row = canonical.evaluate_trace_pair(pred_trace, gt_trace, selected_mapping)
            return _single_pair_report(row, selected_mapping)
    return canonical.evaluate_paths(pred_path, gt_path, selected_mapping)


def _first_file(directory: Path, names: tuple[str, ...]) -> Path | None:
    return next((directory / name for name in names if (directory / name).is_file()), None)


def evaluate_folder(
    prediction_dir: str | Path,
    ground_truth_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    weights_path: str | Path | None = None,
    mapping_path: str | Path | None = None,
) -> MetricReport:
    """Evaluate one portable item or a native tree containing multiple items."""

    pred_root, gt_root = Path(prediction_dir), Path(ground_truth_dir)
    pred_traces = canonical._discover_trace_files(pred_root, trace_role="pred")
    gt_traces = canonical._discover_trace_files(gt_root, trace_role="gt")
    pred_trace = (
        canonical._select_trace_for_directory(pred_root, trace_role="pred")
        if pred_root.is_dir() else None
    )
    gt_trace = (
        canonical._select_trace_for_directory(gt_root, trace_role="gt")
        if gt_root.is_dir() else None
    )
    pred_answer = pred_root if pred_root.is_file() else _first_file(
        pred_root, ("number_prediction.json", "prediction.json", "prediction_example.json")
    )
    gt_answer = gt_root if gt_root.is_file() else _first_file(
        gt_root, ("number_ground_truth.json",)
    )
    single_item = (
        len(pred_traces) <= 1
        and len(gt_traces) <= 1
        and (pred_answer is not None or pred_trace is not None)
        and (gt_answer is not None or gt_trace is not None)
    )
    if single_item:
        # Native answer sidecars are loaded by the scorer, including malformed
        # JSON diagnostics; legacy combined predictions still need extraction.
        pred_input = pred_trace if (
            pred_trace is not None
            and (pred_answer is None or pred_answer.name == "number_prediction.json")
        ) else pred_answer or pred_trace
        gt_input = gt_trace or gt_answer
        report = evaluate_prediction(
            pred_input,
            gt_input,
            trace_path=gt_trace,
            pred_trace_path=pred_trace,
            weights_path=weights_path,
            mapping_path=mapping_path,
        )
    else:
        result = evaluate_paths(pred_root, gt_root, mapping_path)
        weights = _weights_from_config(weights_path)
        if weights is not None:
            for row in result["rows"]:
                apply_tooluse_weights(row["metrics"], weights)
            result["aggregate_metrics"] = canonical._aggregate_rows(result["rows"])
        report = MetricReport(metrics=dict(result["aggregate_metrics"]), details=result)
    if out_dir is not None:
        write_json(Path(out_dir) / "metrics.json", report.to_dict())
    return report
