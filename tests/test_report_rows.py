"""Saved batch reports must retain one statistical observation per item."""

import json
from pathlib import Path
import tempfile
import unittest

from terrabench.evaluation.bootstrap import _load_metric_rows, bootstrap_metrics
from terrabench.evaluation.reports import generate_report


class ReportRowsTests(unittest.TestCase):
    def test_batch_and_compatibility_reports_contribute_item_rows(self):
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                items = [{"metrics": {"NumScore": 0.0}}, {"metrics": {"NumScore": 1.0}}]
                payload = {"aggregate_metrics": {"NumScore": 0.5}, "rows": items}
                if wrapped:
                    payload = {"metrics": {"NumScore": 0.5}, "details": payload}
                (root / "batch.json").write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(_load_metric_rows(root), [item["metrics"] for item in items])
                summary = generate_report(root, root / "report")
                self.assertEqual(summary["NumScore"], {"mean": 0.5, "n": 2})
                bootstrap = bootstrap_metrics(root, root / "bootstrap", n=50)
                self.assertEqual(bootstrap["NumScore"]["n"], 2)
                self.assertEqual(bootstrap["NumScore"]["mean"], 0.5)

    def test_legacy_single_item_report_remains_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "item.json").write_text('{"metrics": {"NumScore": 0.25}}', encoding="utf-8")
            self.assertEqual(_load_metric_rows(root), [{"NumScore": 0.25}])


if __name__ == "__main__":
    unittest.main()
