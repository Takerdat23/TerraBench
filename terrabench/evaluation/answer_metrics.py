"""Canonical answer-format validation for legacy and native payloads."""

from __future__ import annotations

from typing import Any

from terrabench.evaluation import trace_metrics as canonical
from terrabench.evaluation.adapters import answer_payload


def answer_format_valid(prediction: Any) -> float:
    result = canonical._check_answer_format(answer_payload(prediction), None)
    return 1.0 if result["followed"] else 0.0
