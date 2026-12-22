"""Offline inference checks using synthetic questions and an optional local release."""

from __future__ import annotations

import csv
import json
import os
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from terra_agent.full_agent.csv_requests import (
    _build_request_for_mode,
    _build_row_destination,
    _load_csv_rows,
    _resolve_selected_rows,
    _write_question_input,
)


def question_row(task_id="Set_1/Q7"):
    return {
        "Task ID": task_id,
        "Track": "Synthetic track",
        "Context": "Synthetic public context.",
        "Question": "Compute the synthetic quantity.",
        "Answer": 'OUTPUT TEMPLATE\n<final_json>[{"key":"x","value":null}]</final_json>',
        "Reference (authoritative)": "PRIVATE_REFERENCE_SENTINEL",
        "Ground truth": "PRIVATE_VALUE_SENTINEL",
        "Instruction prompt (annotation-only)": "PRIVATE_INSTRUCTION_SENTINEL",
    }


class ReleaseInferenceTests(unittest.TestCase):
    def test_inference_emits_only_public_question_and_output_template(self):
        row = question_row()
        expected = (
            "Context: Synthetic public context.\n\n"
            "Question: Compute the synthetic quantity.\n\n"
            'OUTPUT TEMPLATE\n<final_json>[{"key":"x","value":null}]</final_json>'
        )
        request = _build_request_for_mode(row, request_mode="inference")
        self.assertEqual(request, expected)
        self.assertNotIn("PRIVATE_", request)
        self.assertNotIn(row["Task ID"], request)
        self.assertNotIn(row["Track"], request)

    def test_inference_does_not_fall_back_to_ground_truth_answer(self):
        row = question_row()
        row["Answer"] = "PRIVATE_ANSWER_SENTINEL"
        row["Answer (ground-truth objective)"] = "OUTPUT TEMPLATE PRIVATE_OBJECTIVE_SENTINEL"
        request = _build_request_for_mode(row, request_mode="inference")
        self.assertNotIn("PRIVATE_", request)
        row.pop("Answer")
        self.assertNotIn("PRIVATE_", _build_request_for_mode(row, request_mode="inference"))

    def test_inference_strips_answer_prefix_before_explicit_output_template(self):
        row = question_row()
        row["Answer"] = "PRIVATE_ANSWER_SENTINEL\n" + row["Answer"]
        request = _build_request_for_mode(row, request_mode="inference")
        self.assertNotIn("PRIVATE_", request)
        self.assertIn("OUTPUT TEMPLATE", request)

    def test_template_tags_remain_supported(self):
        for tag in ("final_json", "final_json_template"):
            with self.subTest(tag=tag):
                row = question_row()
                template = f'<{tag}>[{{"key":"x","value":null}}]</{tag}>'
                row["Answer"] = f"PRIVATE_PREFIX_SENTINEL\n{template}\nPRIVATE_SUFFIX_SENTINEL"
                request = _build_request_for_mode(row, request_mode="inference")
                self.assertTrue(request.endswith(template))
                self.assertNotIn("PRIVATE_", request)

    def test_combined_csv_preserves_task_ids_under_one_prediction_root(self):
        root = Path("predictions")
        for row_index, task_id in ((1, "Set_1/Q1"), (267, "Set_2/Q1"), (353, "Set_3/Q1")):
            with self.subTest(task_id=task_id):
                self.assertEqual(
                    _build_row_destination(root, row_index=row_index, row=question_row(task_id)),
                    root / task_id,
                )

    def test_legacy_csv_without_task_id_retains_row_number_folders(self):
        root = Path("predictions") / "Set_1"
        for row in (None, {}, {"Task ID": ""}):
            with self.subTest(row=row):
                self.assertEqual(
                    _build_row_destination(root, row_index=7, row=row), root / "Q7",
                )

    def test_invalid_task_id_cannot_escape_or_alias_prediction_root(self):
        for task_id in ("../Q1", "/Q1", "Set_1/../Q1", "Set_1//Q1", "./Q1", "Q1/",
                        "Set_1\\Q1", "C:/Q1"):
            with self.subTest(task_id=task_id), self.assertRaisesRegex(ValueError, "Task ID"):
                _build_row_destination(Path("predictions"), row_index=1, row=question_row(task_id))

    def test_selected_csv_row_keeps_identity_and_recorded_model_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "questions.csv"
            rows = [question_row("Set_1/Q9"), question_row("Set_3/Q4")]
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            loaded = _load_csv_rows(csv_path)
            selected = _resolve_selected_rows(len(loaded), index=2, start_index=None, end_index=None)
            self.assertEqual(selected, [2])
            row = loaded[selected[0] - 1]
            request = _build_request_for_mode(row, request_mode="inference")
            destination = _build_row_destination(root / "predictions", row_index=2, row=row)
            destination.mkdir(parents=True)
            _write_question_input(destination, row_index=2, row=row, user_request=request)
            saved = json.loads((destination / "question_input.json").read_text(encoding="utf-8"))
            self.assertEqual(destination.relative_to(root / "predictions").as_posix(), "Set_3/Q4")
            self.assertEqual(saved["user_request"], request)
            self.assertNotIn("PRIVATE_", saved["user_request"])

    def test_cli_defaults_to_prediction_sidecar_and_keeps_explicit_override(self):
        # Stub only runtime dependencies: the CLI itself runs without AgentScope,
        # credentials, provider SDKs, services, or model calls.
        config = types.ModuleType("terra_agent.full_agent.config")
        config.PROMPT_DIR = Path("synthetic_prompts")
        config._env_value = lambda name, default=None: default
        config._env_bool = lambda name, default=False: default
        config._parse_bool_arg = lambda value: value.lower() == "true"
        prompts = types.ModuleType("terra_agent.full_agent.prompts")
        prompts._resolve_path = lambda value: Path(value).resolve()
        runtime = types.ModuleType("terra_agent.full_agent.runtime")
        modules = {module.__name__: module for module in (config, prompts, runtime)}
        for extra, filename in (
            ([], "number_prediction.json"),
            (["--evaluation-mode"], "number_prediction.json"),
            (["--number-json-filename", "custom.json"], "custom.json"),
        ):
            with self.subTest(extra=extra):
                runtime.main = AsyncMock()
                argv = ["inference", "--agent-csv", "questions.csv", "--agent-dest", "predictions"]
                with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv + extra), \
                        patch.dict(os.environ):
                    runpy.run_module("terra_agent.full_agent.inference", run_name="__main__")
                runtime.main.assert_awaited_once()
                kwargs = runtime.main.await_args.kwargs
                self.assertEqual(kwargs["csv_request_mode"], "inference")
                self.assertEqual(kwargs["number_json_filename"], filename)
                self.assertEqual(kwargs["agent_dest"], "predictions")


@unittest.skipUnless(os.environ.get("TERRABENCH_RELEASE_ROOT"), "local release audit is opt-in")
class LocalReleaseInferenceTests(unittest.TestCase):
    def test_every_release_csv_question_matches_canonical_model_input(self):
        root = Path(os.environ["TERRABENCH_RELEASE_ROOT"])
        counts = {"Set_1": 266, "Set_2": 86, "Set_3": 118, "questions": 470}
        for csv_name, count in counts.items():
            rows = _load_csv_rows(root / "questions" / f"{csv_name}.csv")
            self.assertEqual(len(rows), count)
            seen = set()
            for row_index, row in enumerate(rows, 1):
                task_id = row["Task ID"]
                self.assertNotIn(task_id, seen)
                seen.add(task_id)
                canonical = json.loads(
                    (root / "items" / task_id / "question_input.json").read_text(encoding="utf-8"),
                )
                actual = _build_request_for_mode(row, request_mode="inference")
                self.assertTrue(actual == canonical["question"], f"Question mismatch: {task_id}")
                destination = _build_row_destination(Path("predictions"), row_index=row_index, row=row)
                self.assertEqual(destination, Path("predictions") / canonical["item_id"])


if __name__ == "__main__":
    unittest.main()
