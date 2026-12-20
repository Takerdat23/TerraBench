"""Offline regression coverage for the ClimateAgent scoring contract."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from terrabench.evaluation import trace_metrics as scorer


MAPPING_PATH = Path(scorer.__file__).with_name("tool_group_mapping.json")


def answer_field(value, *, key="x", abs_tol=0.5, rel_tol=0.1, floor_scale=0.01):
    return scorer.AnswerField(key, value, abs_tol, rel_tol, floor_scale)


def answer_record(value, *, key="x", abs_tol=0.5, rel_tol=0.1, floor_scale=0.01):
    return {
        "key": key,
        "value": value,
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
        "floor_scale": floor_scale,
    }


def tool_events(name="inspect_netcdf", args=None, output=None):
    return [
        {"type": "tools", "name": name, "args": {} if args is None else args},
        {
            "type": "observation",
            "name": name,
            "output": [{
                "type": "text",
                "text": json.dumps({"value": 1} if output is None else output),
            }],
        },
    ]


def write_trace(directory, events=(), *, name="Main_trace.json", answer="Result computed."):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(
        json.dumps({"trajectory": [*events, {"type": "answer", "content": answer}]}),
        encoding="utf-8",
    )
    return path


def write_answers(directory, role, records):
    path = directory / f"number_{'ground_truth' if role == 'gt' else 'prediction'}.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


class NumericScoringTests(unittest.TestCase):
    def test_effective_tolerance_preserves_small_absolute_scales(self):
        cases = [
            (answer_field(200), 20.0),
            (answer_field(1), 0.5),
            (answer_field(0, abs_tol=0, rel_tol=0, floor_scale=1e-6), 1e-6),
        ]
        for field, expected in cases:
            with self.subTest(field=field):
                self.assertEqual(scorer._effective_tolerance(field, float(field.value)), expected)

    def test_hit_boundary_and_exponential_decay_use_only_gt_tolerances(self):
        gt = answer_field(100, abs_tol=0, rel_tol=0.1, floor_scale=0.01)
        for value, expected_hit, expected_score in [(110, 1, 1), (120, 0, 0.5), (130, 0, 0.25)]:
            with self.subTest(value=value):
                pred = answer_field(value, abs_tol=10000, rel_tol=10000, floor_scale=10000)
                result = scorer._score_answer_field(pred, gt)
                self.assertEqual(result["lambda"], 10)
                self.assertEqual(result["Hit@tol"], expected_hit)
                self.assertAlmostEqual(result["NumScore"], expected_score)

    def test_null_unparseable_and_missing_predictions_are_distinguished(self):
        cases = [(None, "numeric_pred_null"), (" N/A ", "numeric_pred_null"),
                 ("NaN", "numeric_pred_null"), (True, "numeric_pred_unparseable"),
                 ([5], "numeric_pred_unparseable"), ("about five", "numeric_pred_unparseable")]
        for value, expected in cases:
            with self.subTest(value=value):
                result = scorer._score_answer_field(answer_field(value), answer_field(5))
                self.assertEqual(result["comparison"], expected)
                self.assertEqual((result["Hit@tol"], result["NumScore"]), (0, 0))
        result = scorer._score_answer_field(None, answer_field(5))
        self.assertEqual(result["comparison"], "missing")
        self.assertEqual((result["Hit@tol"], result["NumScore"]), (0, 0))

    def test_zero_tolerance_requires_exact_equality(self):
        gt = answer_field(0.787, abs_tol=None, rel_tol=None, floor_scale=None)
        exact = scorer._score_answer_field(answer_field(0.787), gt)
        different = scorer._score_answer_field(answer_field(0.79), gt)
        self.assertEqual(exact["NumScore"], 1)
        self.assertEqual(different["NumScore"], 0)

    def test_decay_at_zero_uses_the_declared_floor(self):
        gt = answer_field(0, abs_tol=0, rel_tol=0, floor_scale=1e-6)
        result = scorer._score_answer_field(answer_field(2e-6), gt)
        self.assertEqual(result["lambda"], 1e-6)
        self.assertEqual(result["Hit@tol"], 0)
        self.assertAlmostEqual(result["NumScore"], 0.5)

    def test_numeric_strings_score_but_fail_the_required_json_format(self):
        result = scorer._score_answer_field(answer_field("5.0"), answer_field(5))
        self.assertEqual(result["Hit@tol"], 1)
        self.assertFalse(scorer._check_answer_format([answer_record("5.0")], None)["followed"])


class AnswerSchemaTests(unittest.TestCase):
    def test_required_field_schema_accepts_numbers_and_null(self):
        for value in (0, 3.5, None):
            with self.subTest(value=value):
                result = scorer._check_answer_format([answer_record(value)], None)
                self.assertTrue(result["followed"])

    def test_schema_rejects_missing_extra_and_invalid_fields(self):
        invalid_records = [
            {"key": "x", "value": 1},
            {**answer_record(1), "unit": "mm"},
            answer_record(True),
            answer_record(1, key=""),
            answer_record(1, abs_tol=-1),
            answer_record(1, rel_tol=-1),
            answer_record(1, floor_scale=0),
        ]
        for record in invalid_records:
            with self.subTest(record=record):
                self.assertFalse(scorer._check_answer_format([record], None)["followed"])
        self.assertFalse(scorer._check_answer_format([], None)["followed"])
        self.assertFalse(scorer._check_answer_format(None, "missing")["followed"])

    def test_gt_audit_flags_legacy_layout_and_missing_tolerances(self):
        payload = {"precip_anomaly_mm": 0.787}
        issues = scorer._audit_gt_answer(payload, None, scorer._extract_answer_fields(payload))
        self.assertIn("gt_answer_legacy_key_value_map", issues)
        self.assertIn("gt_field_missing_tolerance:precip_anomaly_mm", issues)
        self.assertEqual(
            scorer._audit_gt_answer(None, "missing", []), ["gt_answer_sidecar_missing"],
        )

    def test_gt_audit_flags_a_zero_effective_tolerance(self):
        payload = [answer_record(3, abs_tol=0, rel_tol=0, floor_scale=0)]
        issues = scorer._audit_gt_answer(payload, None, scorer._extract_answer_fields(payload))
        self.assertEqual(issues, ["gt_field_zero_tolerance:x"])

    def test_key_alignment_handles_reordered_answers_and_missing_fields(self):
        gt = [answer_field(1, key="a"), answer_field(2, key="b")]
        pred = [answer_field(2, key="b"), answer_field(1, key="a")]
        aligned, extras = scorer._align_answer_fields(pred, gt)
        self.assertEqual([match[2] for match in aligned], ["key", "key"])
        hits = [scorer._score_answer_field(p, g)["Hit@tol"] for p, g, _ in aligned]
        self.assertEqual(hits, [1, 1])
        self.assertEqual(extras, [])
        aligned, _ = scorer._align_answer_fields(pred[:1], gt)
        self.assertIsNone(aligned[0][0])
        self.assertEqual(aligned[1][2], "key")


class CanonicalTraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Exercise the documented fallback without loading or downloading an embedding model.
        embedder = patch.object(scorer, "_embedding_cosine_similarity", return_value=None)
        embedder.start()
        self.addCleanup(embedder.stop)

    def pair(self, pred_events, gt_events, *, pred_answer="Result computed."):
        pred = write_trace(self.root / "pred", pred_events, answer=pred_answer)
        gt = write_trace(self.root / "gt", gt_events)
        write_answers(pred.parent, "pred", [answer_record(5)])
        write_answers(gt.parent, "gt", [answer_record(5)])
        return scorer.evaluate_trace_pair(pred, gt, MAPPING_PATH)

    def test_aliases_and_meta_tools_preserve_exact_tool_scores(self):
        pred = tool_events("reset_equipped_tools") + tool_events("core_inspect_netcdf")
        result = self.pair(pred, tool_events("inspect_netcdf"))
        self.assertEqual(result["counts"]["pred_tool_steps_all"], 1)
        self.assertEqual(result["metrics"]["ToolAcc_exact"], 1)
        self.assertEqual(result["metrics"]["ToolUseScore"], 1)

    def test_same_metric_group_is_relaxed_equivalence(self):
        result = self.pair(tool_events("read_netcdf_data"), tool_events("inspect_netcdf"))
        self.assertEqual(result["metrics"]["ToolAcc_exact"], 0)
        self.assertEqual(result["metrics"]["ToolAcc_relaxed"], 1)
        self.assertEqual(result["metrics"]["CategoryF1"], 1)
        self.assertEqual(result["metrics"]["OrderScore"], 1)
        self.assertEqual(result["metrics"]["ToolUseScore"], 1)

    def test_semantic_argument_mismatch_changes_arg_score(self):
        result = self.pair(
            tool_events("fetch_era5", {"variables": ["u10"], "persist_dir": "/tmp/pred"}),
            tool_events("fetch_era5", {"variables": ["t2m"], "persist_dir": "/tmp/gt"}),
        )
        self.assertEqual(result["metrics"]["ArgNameAcc"], 1)
        self.assertEqual(result["metrics"]["ArgValueAcc"], 0)
        self.assertEqual(result["metrics"]["ArgAcc"], 0.5)
        self.assertAlmostEqual(result["metrics"]["ToolUseScore"], 0.9)

    def test_bookkeeping_argument_differences_are_ignored(self):
        result = self.pair(
            tool_events(args={
                "variables": ["t2m"], "persist_dir": "/tmp/pred", "timestamp": "later",
            }),
            tool_events(args={
                "variables": ["t2m"], "persist_dir": "/tmp/gt", "timestamp": "earlier",
            }),
        )
        self.assertEqual(result["metrics"]["ArgAcc"], 1)

    def test_nested_tool_errors_are_excluded_from_valid_alignment(self):
        result = self.pair(
            tool_events(output={"result": {"error": "download failed"}}), tool_events(),
        )
        self.assertEqual(result["counts"]["pred_tool_steps_all"], 1)
        self.assertEqual(result["counts"]["pred_tool_steps_valid"], 0)
        self.assertEqual(result["metrics"]["InstAcc"], 0)
        self.assertEqual(result["metrics"]["ToolCallSuccessRate"], 0)
        self.assertEqual(result["metrics"]["ToolAcc_relaxed"], 0)

    def test_malformed_arguments_distinguish_success_from_validity(self):
        result = self.pair(tool_events(args="not json"), tool_events())
        self.assertEqual(result["metrics"]["InstAcc"], 0)
        self.assertEqual(result["metrics"]["ToolCallSuccessRate"], 1)

    def test_failed_extra_calls_use_all_prediction_calls_in_denominators(self):
        result = self.pair(tool_events() + tool_events(output={"error": "failed"}), tool_events())
        self.assertEqual(result["metrics"]["ToolAcc_relaxed"], 1)
        self.assertEqual(result["metrics"]["InstAcc"], 0.5)
        self.assertEqual(result["metrics"]["ToolCallSuccessRate"], 0.5)
        self.assertAlmostEqual(result["metrics"]["ToolUseScore"], 0.9)

    def test_prediction_sidecar_never_falls_back_to_gt_or_final_answer(self):
        pred = write_trace(self.root / "pred", answer='{"x":5}')
        gt = write_trace(self.root / "gt", answer='{"x":5}')
        write_answers(pred.parent, "gt", [answer_record(5)])
        write_answers(gt.parent, "gt", [answer_record(5)])
        self.assertIsNone(scorer._select_answer_sidecar(pred.parent, answer_role="pred"))
        result = scorer.evaluate_trace_pair(pred, gt, MAPPING_PATH)
        self.assertEqual(result["metrics"]["NumScore"], 0)
        self.assertEqual(result["diagnostics"]["answer"]["pred_answer_error"], "missing")

    def test_format_failure_is_reported_separately_from_numeric_score(self):
        pred = write_trace(self.root / "pred")
        gt = write_trace(self.root / "gt")
        write_answers(pred.parent, "pred", {"x": 5})
        write_answers(gt.parent, "gt", [answer_record(5)])
        result = scorer.evaluate_trace_pair(pred, gt, MAPPING_PATH)
        self.assertEqual(result["metrics"]["AnswerFormatValid"], 0)
        self.assertEqual(result["metrics"]["NumScore"], 1)
        self.assertEqual(result["diagnostics"]["answer"]["SimScore_backend"], "tfidf_fallback")

    def test_file_boundary_and_guardrails_are_reported_outside_tool_use_score(self):
        events = tool_events("run_math_agent", {"query": "Read /tmp/data.csv and compute mean."})
        result = self.pair(
            events, events,
            pred_answer="Prepare the final JSON output with synthetic placeholder ground truth.",
        )
        self.assertEqual(result["metrics"]["FileBoundaryAcc"], 0)
        self.assertEqual(result["metrics"]["GuardrailCompliance"], 0)
        self.assertEqual(result["metrics"]["ToolUseScore"], 1)

    def test_trace_discovery_prefers_role_specific_names_and_latest_run(self):
        pred_root, gt_root = self.root / "pred", self.root / "gt"
        for q in ("Q1", "Q2"):
            write_trace(pred_root / "Set_1" / q)
            write_trace(gt_root / "Set_1" / q)
            write_answers(pred_root / "Set_1" / q, "pred", [answer_record(5)])
            write_answers(gt_root / "Set_1" / q, "gt", [answer_record(5)])
        pred_q1 = pred_root / "Set_1/Q1"
        write_trace(pred_q1, tool_events("fetch_era5"), name="single_agent_later.json")
        gt_q1 = gt_root / "Set_1/Q1"
        write_trace(gt_q1, tool_events(), name="row_1_trace.json")
        write_trace(pred_q1, tool_events())
        pred_q2 = pred_root / "Set_1/Q2"
        (pred_q2 / "Main_trace.json").unlink()
        older = write_trace(pred_q2, tool_events("fetch_era5"), name="single_agent_older.json")
        newer = write_trace(pred_q2, tool_events(), name="single_agent_newer.json")
        os.utime(older, (100, 100))
        os.utime(newer, (200, 200))
        write_trace(gt_root / "Set_1/Q2", tool_events())
        write_trace(pred_root / "Set_1/Q3")
        write_trace(gt_root / "Set_1/Q4")
        result = scorer.evaluate_paths(pred_root, gt_root, MAPPING_PATH)
        self.assertEqual(result["counts"]["paired_rows"], 2)
        self.assertEqual(result["pred_only"], ["Set_1/Q3"])
        self.assertEqual(result["gt_only"], ["Set_1/Q4"])
        self.assertEqual(result["aggregate_metrics"]["ToolAcc_exact"], 1)
        self.assertTrue(result["rows"][0]["gt_trace"].endswith("row_1_trace.json"))
        self.assertTrue(result["rows"][1]["pred_trace"].endswith("single_agent_newer.json"))

    def test_row_means_and_pooled_answer_diagnostics_have_distinct_denominators(self):
        pred_root, gt_root = self.root / "pred", self.root / "gt"
        for q, values in (("Q1", [5]), ("Q2", [None, "not a number", 50])):
            pred = write_trace(pred_root / q)
            gt = write_trace(gt_root / q)
            records = [answer_record(value, key=f"x{i}") for i, value in enumerate(values)]
            truths = [answer_record(5, key=f"x{i}") for i in range(len(values))]
            write_answers(pred.parent, "pred", records)
            write_answers(gt.parent, "gt", truths)
        result = scorer.evaluate_paths(pred_root, gt_root, MAPPING_PATH)
        self.assertEqual(result["aggregate_metrics"]["Hit@tol"], 0.5)
        self.assertEqual(result["answer_diagnostics"]["numeric_gt_fields"], 4)
        self.assertEqual(result["answer_diagnostics"]["AnswerRate"], 0.5)
        self.assertEqual(result["answer_diagnostics"]["Hit@tol_given_answered"], 0.5)
        self.assertEqual(result["answer_diagnostics"]["null_fields"], 1)
        self.assertEqual(result["answer_diagnostics"]["unparseable_fields"], 1)


if __name__ == "__main__":
    unittest.main()
