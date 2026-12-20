"""Tool metric compatibility API backed by the ClimateAgent scorer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from terrabench.evaluation.adapters import score_payload_pair
from terrabench.schemas.trace_schema import Trace

DEFAULT_TOOLUSE_WEIGHTS = {
    "ToolAcc_relaxed": 0.30,
    "InstAcc": 0.15,
    "ArgAcc": 0.20,
    "CategoryF1": 0.15,
    "OrderScore": 0.15,
    "ToolCallSuccessRate": 0.05,
}
ANSWER_METRIC_NAMES = {
    "AnswerFormatValid", "Hit@tol", "NumScore", "SimScore", "BLEU", "ROUGE1", "ROUGE2", "ROUGEL"
}


def apply_tooluse_weights(metrics: dict[str, float], weights: dict[str, float] | None) -> None:
    """Apply explicit custom weights, accepting the former ToolAcc alias."""

    if weights is None:
        return
    normalized: dict[str, float] = {}
    for name, raw_value in weights.items():
        key = "ToolAcc_relaxed" if name == "ToolAcc" else name
        if key not in metrics or key == "ToolUseScore" or key in ANSWER_METRIC_NAMES:
            raise ValueError(f"Unknown tool-use metric in weights: {name}")
        value = float(raw_value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Tool-use weight must be finite and non-negative: {name}")
        if key in normalized:
            raise ValueError(f"Duplicate tool-use weight: {key}")
        normalized[key] = value
    total = sum(normalized.values())
    if total <= 0:
        raise ValueError("Tool-use weights must have a positive total.")
    metrics["ToolUseScore"] = (
        sum(metrics[name] * value for name, value in normalized.items()) / total
    )


def compute_tool_metrics(
    predicted_trace: Trace | dict[str, Any] | list[Any] | None,
    expected_trace: Trace | dict[str, Any] | list[Any] | None,
    weights: dict[str, float] | None = None,
    *,
    mapping_path: str | Path | None = None,
) -> dict[str, Any]:
    row = score_payload_pair(
        prediction_trace=predicted_trace,
        reference_trace=expected_trace,
        mapping_path=mapping_path,
    )
    metrics = {
        name: value for name, value in row["metrics"].items() if name not in ANSWER_METRIC_NAMES
    }
    apply_tooluse_weights(metrics, weights)
    return {"metrics": metrics, "details": row["diagnostics"], "counts": row["counts"]}
