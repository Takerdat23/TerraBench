"""Numeric answer compatibility API backed by the ClimateAgent scorer."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from terrabench.evaluation import trace_metrics as canonical
from terrabench.evaluation.adapters import answer_payload
from terrabench.schemas.answer_schema import NumericGroundTruth


def normalize_answer_fields(payload: Any) -> dict[str, Any]:
    """Return fields using canonical parsing; scoring retains full records."""

    fields = canonical._extract_answer_fields(answer_payload(payload))
    return {field.key: field.value for field in fields}


def field_hit(predicted: Any, truth: NumericGroundTruth) -> tuple[float, str]:
    expected = canonical._extract_answer_fields(asdict(truth))[0]
    actual = canonical.AnswerField(truth.key, predicted, None, None, None)
    result = canonical._score_answer_field(actual, expected)
    return float(result["Hit@tol"]), str(result["comparison"])


def compute_numscore(prediction: Any, ground_truth: list[NumericGroundTruth]) -> dict[str, Any]:
    """Use canonical field alignment, tolerance scale, and soft numeric score."""

    predicted = canonical._extract_answer_fields(answer_payload(prediction))
    expected = canonical._extract_answer_fields([asdict(field) for field in ground_truth])
    aligned, extra = canonical._align_answer_fields(predicted, expected)
    details = [canonical._score_answer_field(pred, gt) for pred, gt, _ in aligned]
    return {
        "Hit@tol": canonical._mean(field["Hit@tol"] for field in details),
        "NumScore": canonical._mean(field["NumScore"] for field in details),
        "field_scores": details,
        "extra_pred_fields": extra,
    }
