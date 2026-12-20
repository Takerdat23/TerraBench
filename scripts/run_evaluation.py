#!/usr/bin/env python
"""Evaluate TerraBench predictions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from terrabench.evaluation import evaluate_folder, evaluate_prediction
from terrabench.utils.json_utils import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate with the ClimateAgent scorer.")
    parser.add_argument("--pred", required=True, help="Prediction JSON file or trace directory tree.")
    parser.add_argument("--gt", required=True, help="Ground-truth JSON file or trace directory tree.")
    parser.add_argument("--out", required=True, help="Directory for metrics.json.")
    parser.add_argument("--trace", help="Optional reference Main_trace.json.")
    parser.add_argument("--pred-trace", help="Optional prediction trace JSON for a single answer file.")
    parser.add_argument("--mapping", help="Optional tool-group mapping JSON.")
    parser.add_argument("--weights", help="Optional evaluation YAML with tooluse_weights.")
    parser.add_argument(
        "--strict-gt", action="store_true",
        help="Exit 2 for ground-truth answer issues after writing the report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if Path(args.pred).is_dir() or Path(args.gt).is_dir():
        if args.trace or args.pred_trace:
            raise SystemExit("--trace and --pred-trace apply only to single prediction files.")
        report = evaluate_folder(
            args.pred, args.gt, mapping_path=args.mapping, weights_path=args.weights,
        )
    else:
        report = evaluate_prediction(
            args.pred, args.gt, trace_path=args.trace, pred_trace_path=args.pred_trace,
            mapping_path=args.mapping, weights_path=args.weights,
        )
    out = Path(args.out)
    write_json(out / "metrics.json", report.to_dict())
    print(f"Wrote metrics to {out / 'metrics.json'}")
    issues = report.details.get("gt_answer_issues") or report.details.get("answer", {}).get(
        "gt_answer_issues",
    )
    if issues:
        print(f"Ground-truth answer issues: {issues}", file=sys.stderr)
    return 2 if args.strict_gt and issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
