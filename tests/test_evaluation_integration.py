"""Verify public APIs and command-line entry points use the canonical scorer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from terrabench.data.loaders import load_item
from terrabench.evaluation import evaluate_folder, evaluate_paths, evaluate_prediction
from terrabench.evaluation import trace_metrics as canonical
from terrabench.evaluation.numeric_metrics import compute_numscore
from terrabench.evaluation.tool_metrics import compute_tool_metrics
from terrabench.schemas.answer_schema import NumericGroundTruth
from terrabench.traces.io import load_trace, write_trace


ROOT = Path(__file__).resolve().parents[1]
MAPPING = Path(canonical.__file__).with_name("tool_group_mapping.json")


def record(value):
    return {"key": "x", "value": value, "abs_tol": 0, "rel_tol": 0.1, "floor_scale": 0.01}


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def trajectory(name="inspect_netcdf", args=None):
    return {"trajectory": [
        {"type": "tools", "name": name, "args": {} if args is None else args},
        {"type": "observation", "name": name, "output": '{"value":1}'},
        {"type": "answer", "content": "Result computed."},
    ]}


class EvaluationIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        embedding = patch.object(canonical, "_embedding_cosine_similarity", return_value=None)
        embedding.start()
        self.addCleanup(embedding.stop)

    def native_pair(self, *, pred_name="Main_trace.json", gt_name="Main_trace.json"):
        pred = dump(self.root / "pred" / pred_name, trajectory())
        gt = dump(self.root / "reference" / gt_name, trajectory())
        dump(pred.parent / "number_prediction.json", [record(120)])
        dump(gt.parent / "number_ground_truth.json", [record(100)])
        return pred, gt

    def run_cli(self, *arguments):
        # Make subprocess runs deterministic even if sentence-transformers is installed.
        offline_modules = self.root / "offline_modules"
        offline_modules.mkdir(exist_ok=True)
        (offline_modules / "sentence_transformers.py").write_text(
            'raise ImportError("Offline scoring test")\n', encoding="utf-8",
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join([str(offline_modules), str(ROOT)])
        return subprocess.run(
            [sys.executable, *map(str, arguments)], cwd=ROOT, env=env,
            capture_output=True, text=True, check=False, timeout=30,
        )

    def test_explicit_native_files_and_item_directories_form_a_pair(self):
        pred, gt = self.native_pair(
            pred_name="single_agent_different.json", gt_name="row_1_trace.json",
        )
        expected = canonical.evaluate_trace_pair(pred, gt, MAPPING)["metrics"]
        for pred_input, gt_input in ((pred, gt), (pred.parent, gt.parent)):
            with self.subTest(pred_input=pred_input):
                result = evaluate_paths(pred_input, gt_input)
                self.assertEqual(result["counts"]["paired_rows"], 1)
                self.assertEqual(result["aggregate_metrics"], expected)

    def test_bundled_legacy_answers_and_steps_match_native_metrics(self):
        pred, gt = self.native_pair()
        expected = canonical.evaluate_trace_pair(pred, gt, MAPPING)["metrics"]
        steps = [
            {"type": "tool", "name": "inspect_netcdf", "arguments": {},
             "status": "success", "content": {"value": 1}},
            {"type": "answer", "content": "Result computed."},
        ]
        legacy_pred = dump(self.root / "legacy" / "prediction.json", {
            "answers": [record(120)], "trace": steps,
        })
        legacy_gt = dump(self.root / "legacy" / "reference.json", {
            "answers": [record(100)], "trace": steps,
        })
        report = evaluate_prediction(legacy_pred, legacy_gt)
        self.assertEqual(report.metrics, expected)
        self.assertEqual(report.details["numeric"][0]["NumScore"], 0.5)

    def test_native_wrapper_never_uses_gt_sidecar_as_prediction(self):
        pred, gt = self.native_pair()
        (pred.parent / "number_prediction.json").unlink()
        dump(pred.parent / "number_ground_truth.json", [record(100)])
        report = evaluate_prediction(pred, gt)
        self.assertEqual(report.metrics["Hit@tol"], 0)
        self.assertEqual(report.metrics["NumScore"], 0)
        self.assertEqual(report.details["numeric"][0]["comparison"], "missing")

    def test_folder_reports_every_shared_row_and_preserves_unmatched_rows(self):
        pred_root, gt_root = self.root / "pred", self.root / "reference"
        for name, value in (("Q1", 100), ("Q2", 120)):
            dump(pred_root / name / "Main_trace.json", trajectory())
            dump(gt_root / name / "row_1_trace.json", trajectory())
            dump(pred_root / name / "number_prediction.json", [record(value)])
            dump(gt_root / name / "number_ground_truth.json", [record(100)])
        dump(pred_root / "Q3" / "Main_trace.json", trajectory())
        dump(gt_root / "Q4" / "Main_trace.json", trajectory())
        report = evaluate_folder(pred_root, gt_root, out_dir=self.root / "out")
        self.assertEqual(len(report.details["rows"]), 2)
        self.assertEqual(report.details["pred_only"], ["Q3"])
        self.assertEqual(report.details["gt_only"], ["Q4"])
        self.assertEqual(report.metrics["NumScore"], 0.75)
        written = json.loads((self.root / "out" / "metrics.json").read_text())
        self.assertEqual(written, report.to_dict())

    def test_low_level_numeric_api_and_legacy_wrappers_use_soft_numscore(self):
        truth = NumericGroundTruth("x", 100, 0, 0.1, 0.01)
        numeric = compute_numscore({"answers": {"x": 120}}, [truth])
        self.assertEqual(numeric["Hit@tol"], 0)
        self.assertEqual(numeric["NumScore"], 0.5)
        pred = dump(self.root / "prediction.json", {"answers": {"x": 120}})
        gt = dump(self.root / "reference.json", [record(100)])
        report = evaluate_prediction(pred, gt)
        self.assertEqual(report.metrics["NumScore"], numeric["NumScore"])
        self.assertEqual(report.metrics["AnswerFormatValid"], 0)

    def test_low_level_tool_api_uses_arguments_and_requires_real_observations(self):
        predicted = trajectory("fetch_era5", {"variables": ["u10"]})
        expected = trajectory("fetch_era5", {"variables": ["t2m"]})
        tool = compute_tool_metrics(predicted, expected)
        self.assertEqual(tool["metrics"]["ArgAcc"], 0.5)
        self.assertAlmostEqual(tool["metrics"]["ToolUseScore"], 0.9)
        incomplete = {"steps": [
            {"type": "tool", "name": "fetch_era5", "arguments": {"variables": ["t2m"]},
             "status": "success"},
        ]}
        tool = compute_tool_metrics(incomplete, expected)
        self.assertEqual(tool["metrics"]["InstAcc"], 0)
        self.assertEqual(tool["metrics"]["ToolCallSuccessRate"], 0)

    def test_explicit_legacy_toolacc_weight_maps_to_relaxed_tool_accuracy(self):
        predicted = trajectory("fetch_era5", {"variables": ["u10"]})
        expected = trajectory("fetch_era5", {"variables": ["t2m"]})
        result = compute_tool_metrics(predicted, expected, weights={"ToolAcc": 1})
        self.assertEqual(result["metrics"]["ArgAcc"], 0.5)
        self.assertEqual(result["metrics"]["ToolUseScore"], 1)

    def test_native_trace_schema_roundtrip_preserves_malformed_arguments(self):
        expected = trajectory()
        for args, expected_valid in (({}, 1), ("not json", 0)):
            with self.subTest(args=args):
                payload = trajectory(args=args)
                path = dump(self.root / "native.json", payload)
                loaded = load_trace(path)
                self.assertEqual(len(loaded.steps), len(payload["trajectory"]))
                self.assertEqual(loaded.to_dict()["trajectory"], payload["trajectory"])
                restored = self.root / "restored.json"
                write_trace(restored, loaded)
                self.assertEqual(
                    json.loads(restored.read_text())["trajectory"][0]["args"], args,
                )
                raw_score = compute_tool_metrics(payload, expected)
                loaded_score = compute_tool_metrics(load_trace(restored), expected)
                self.assertEqual(loaded_score, raw_score)
                self.assertEqual(loaded_score["counts"]["pred_tool_steps_valid"], expected_valid)

    def test_portable_item_loader_retains_native_trace_metrics(self):
        item = load_item(ROOT / "examples" / "minimal_item")
        self.assertGreater(len(item.trace.steps), 0)
        raw = item.raw["Main_trace"]
        self.assertEqual(
            compute_tool_metrics(item.trace, item.trace), compute_tool_metrics(raw, raw),
        )

    def test_legacy_tool_and_answer_list_scores_after_trace_loading(self):
        steps = [
            {"type": "tool", "name": "inspect_netcdf", "arguments": {},
             "status": "success", "content": {"value": 1}},
            {"type": "answer", "content": "Result computed."},
        ]
        path = dump(self.root / "legacy_trace.json", steps)
        expected = compute_tool_metrics({"steps": steps}, trajectory())
        loaded = compute_tool_metrics(load_trace(path), trajectory())
        self.assertEqual(loaded, expected)
        self.assertEqual(loaded["metrics"]["InstAcc"], 1)
        self.assertEqual(loaded["metrics"]["ToolAcc_exact"], 1)

    def test_module_cli_writes_report_before_strict_gt_exit(self):
        pred, gt = self.native_pair()
        dump(gt.parent / "number_ground_truth.json", {"x": 100})
        output = self.root / "out" / "report.json"
        result = self.run_cli(
            "-m", "terrabench.evaluation", "--pred-root", pred,
            "--gt-root", gt, "--output-json", output, "--strict-gt",
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report["counts"]["paired_rows"], 1)
        self.assertEqual(report["counts"]["gt_answer_issue_rows"], 1)
        self.assertTrue(report["gt_answer_issues"])

    def test_legacy_script_writes_report_before_strict_gt_exit(self):
        pred = dump(self.root / "prediction.json", {"answers": {"x": 120}})
        gt = dump(self.root / "reference.json", {"x": 100})
        output = self.root / "out"
        result = self.run_cli(
            ROOT / "scripts" / "run_evaluation.py", "--pred", pred,
            "--gt", gt, "--out", output, "--strict-gt",
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        report = json.loads((output / "metrics.json").read_text())
        issues = report["details"]["rows"][0]["diagnostics"]["answer"]["gt_answer_issues"]
        self.assertIn("gt_answer_legacy_key_value_map", issues)

    def test_legacy_script_reports_malformed_direct_gt_before_strict_exit(self):
        pred = dump(self.root / "prediction.json", [record(120)])
        gt = self.root / "reference.json"
        gt.write_text("{not valid json", encoding="utf-8")
        output = self.root / "out"
        result = self.run_cli(
            ROOT / "scripts" / "run_evaluation.py", "--pred", pred,
            "--gt", gt, "--out", output, "--strict-gt",
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        report = json.loads((output / "metrics.json").read_text())
        answer = report["details"]["rows"][0]["diagnostics"]["answer"]
        self.assertEqual(answer["gt_answer_issues"], ["gt_answer_sidecar_unparseable"])
        self.assertTrue(answer["gt_answer_error"].startswith("JSONDecodeError:"))


if __name__ == "__main__":
    unittest.main()
