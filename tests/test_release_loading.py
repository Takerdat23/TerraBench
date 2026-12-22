"""Offline release-loading checks using synthetic records, without private data."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from terrabench import load_release
from terrabench.data.loaders import load_ground_truth, load_item
from terrabench.evaluation.numeric_metrics import compute_numscore
from terrabench.schemas.answer_schema import NumericGroundTruth
from terrabench.traces.io import load_trace, write_trace


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def field(key, value, *, abs_tol=0.1, rel_tol=0.01, floor_scale=1.0):
    return {"key": key, "value": value, "abs_tol": abs_tol,
            "rel_tol": rel_tol, "floor_scale": floor_scale}


class ReleaseLoadingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def make_item(self, item_id="Set_1/Q1", track="Fundamentals", answers=None):
        answers = answers if answers is not None else [field("area", 12.5)]
        relative = Path("items") / item_id
        question = {
            "item_id": item_id, "question": "Measure the synthetic region.",
            "track": track, "answer_keys": [answer["key"] for answer in answers],
            "metadata": {"input_version": "test"},
        }
        trace = {
            "metadata": {"task_id": item_id},
            "trajectory": [
                {"type": "user", "content": "Archived synthetic request."},
                {"type": "tools", "name": "segment_objects",
                 "args": {"image": "urn:terrabench:artifact:abc", "points": [[1, 2]]}},
                {"type": "observation", "name": "segment_objects",
                 "output": [{"type": "text", "text": '{"area": 12.5}'}]},
                {"type": "answer", "content": "Synthetic result."},
            ],
        }
        paths = {
            "question_input_file": relative / "question_input.json",
            "reference_trace_file": relative / "Main_trace.json",
            "reference_answers_file": relative / "number_ground_truth.json",
        }
        for name, payload in zip(paths, (question, trace, answers)):
            dump(self.root / paths[name], payload)
        return {
            **question, "reference_answers_json": json.dumps(answers),
            **{key: path.as_posix() for key, path in paths.items()},
        }

    def write_records(self, records, name="Set_1.jsonl"):
        path = self.root / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path

    def test_nullable_tolerances_and_heterogeneous_values_are_preserved(self):
        answers = [
            field("number", 12.5), field("count", 2), field("unknown", None),
            field("valid", True, abs_tol=None, rel_tol=None),
            field("label", "synthetic", abs_tol=None, rel_tol=None, floor_scale=None),
            field("values", [1, "two", False]),
        ]
        record = self.make_item(answers=answers)
        item = load_item(self.root / "items/Set_1/Q1")
        self.assertEqual(item.raw["number_ground_truth"], answers)
        self.assertEqual([asdict(value) for value in item.ground_truth], answers)
        self.assertIs(item.ground_truth[3].value, True)
        self.assertIsNone(item.ground_truth[2].value)
        self.assertIsNone(item.ground_truth[4].floor_scale)
        numeric = compute_numscore(answers, item.ground_truth)
        self.assertEqual(numeric["Hit@tol"], 1.0)
        self.assertEqual(numeric["NumScore"], 1.0)
        self.write_records([record])
        self.assertEqual(load_release(self.root)[0].raw["number_ground_truth"], answers)

    def test_missing_tolerance_is_distinct_from_explicit_null(self):
        record = field("name", "synthetic", abs_tol=None)
        self.assertIsNone(NumericGroundTruth.from_mapping(record).abs_tol)
        del record["abs_tol"]
        with self.assertRaisesRegex(ValueError, "missing required keys"):
            NumericGroundTruth.from_mapping(record)

    def test_invalid_reference_fields_are_not_silently_discarded(self):
        path = dump(self.root / "number_ground_truth.json", [field("x", 1), "invalid"])
        with self.assertRaisesRegex(ValueError, "Every ground-truth field"):
            load_ground_truth(path)

    def test_all_tracks_load_with_stable_ids_and_original_release_records(self):
        tracks = ("Fundamentals", "Simulator-Grounded", "Document-Grounded Verification")
        for index, track in enumerate(tracks, start=1):
            record = self.make_item(f"Set_{index}/Q1", track)
            self.write_records([record], f"Set_{index}.jsonl")
        loaded = load_release(self.root)
        self.assertEqual([item.question.item_id for item in loaded],
                         ["Set_1/Q1", "Set_2/Q1", "Set_3/Q1"])
        for item in loaded:
            self.assertEqual(item.raw["release_record"]["item_id"], item.question.item_id)
            self.assertEqual(item.question.metadata, {"input_version": "test"})
        subset = load_release(self.root, track="Simulator-Grounded")
        self.assertEqual([item.question.item_id for item in subset], ["Set_2/Q1"])

    def test_native_trace_roundtrip_retains_args_observations_and_metadata(self):
        record = self.make_item()
        trace_path = self.root / record["reference_trace_file"]
        trace = json.loads(trace_path.read_text())
        trace["trajectory"].insert(3, {"type": "tools", "name": "detect_change",
                                        "args": "malformed archived arguments"})
        dump(trace_path, trace)
        self.write_records([record])
        loaded = load_release(self.root)[0]
        self.assertEqual(loaded.trace.to_dict(), trace)
        self.assertEqual(len(loaded.trace.steps), len(trace["trajectory"]))
        restored = self.root / "restored.json"
        write_trace(restored, loaded.trace)
        self.assertEqual(load_trace(restored).to_dict(), trace)
        self.assertEqual(loaded.trace.steps[2].content, trace["trajectory"][2]["output"])

    def test_inconsistent_serialized_answers_are_rejected_with_record_location(self):
        record = self.make_item()
        record["reference_answers_json"] = json.dumps([field("area", 999)])
        self.write_records([record])
        with self.assertRaisesRegex(ValueError, r"Set_1.jsonl:1: .*disagrees"):
            load_release(self.root)

    def test_boolean_numeric_mismatches_are_rejected_recursively(self):
        for encoded, sidecar in ((True, 1), (0, False), ({"nested": [True]}, {"nested": [1]})):
            with self.subTest(encoded=encoded, sidecar=sidecar):
                record = self.make_item(answers=[field("value", sidecar)])
                record["reference_answers_json"] = json.dumps([field("value", encoded)])
                self.write_records([record])
                with self.assertRaisesRegex(ValueError, "disagrees with the answer sidecar"):
                    load_release(self.root)

    def test_equivalent_json_numbers_remain_compatible(self):
        record = self.make_item(answers=[field("value", 1)])
        record["reference_answers_json"] = json.dumps([field("value", 1.0)])
        self.write_records([record])
        self.assertEqual(load_release(self.root)[0].ground_truth[0].value, 1)

    def test_nonfinite_reference_values_and_tolerances_are_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            for key in ("value", "abs_tol"):
                with self.subTest(value=value, key=key):
                    answer = field("value", {"nested": [value]}) if key == "value" else field(
                        "value", 1, abs_tol=value,
                    )
                    self.write_records([self.make_item(answers=[answer])])
                    with self.assertRaisesRegex(ValueError, "non-finite numbers"):
                        load_release(self.root)

    def test_inconsistent_item_metadata_is_rejected(self):
        record = self.make_item()
        record["item_id"] = "Set_1/Q99"
        self.write_records([record])
        with self.assertRaisesRegex(ValueError, "disagree on item_id"):
            load_release(self.root)

    def test_duplicate_ids_are_rejected(self):
        record = self.make_item()
        self.write_records([record, record])
        with self.assertRaisesRegex(ValueError, "Duplicate item_id"):
            load_release(self.root)

    def test_release_paths_cannot_escape_the_download(self):
        record = self.make_item()
        for path in ("../outside.json", str(self.root / "outside.json")):
            with self.subTest(path=path):
                record["reference_trace_file"] = path
                self.write_records([record])
                with self.assertRaisesRegex(ValueError, "stay inside"):
                    load_release(self.root)

    def test_empty_release_and_unknown_track_are_reported(self):
        with self.assertRaises(FileNotFoundError):
            load_release(self.root)
        with self.assertRaisesRegex(ValueError, "Unsupported track"):
            load_release(self.root, track="unknown")


if __name__ == "__main__":
    unittest.main()
