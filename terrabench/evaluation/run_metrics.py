from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from terrabench.evaluation.evaluator import evaluate_paths

def build_parser() -> argparse.ArgumentParser:
    default_mapping = Path(__file__).resolve().with_name("tool_group_mapping.json")
    parser = argparse.ArgumentParser(
        description="Evaluate tool-use metrics for TerraBench traces using the ClimateAgent scorer.",
    )
    parser.add_argument("--pred-root", required=True, help="Prediction trace root or a single trace file.")
    parser.add_argument("--gt-root", required=True, help="Ground-truth trace root or a single trace file.")
    parser.add_argument(
        "--mapping",
        default=str(default_mapping),
        help="Path to tool_group_mapping.json.",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional path to write the full evaluation JSON report.",
    )
    parser.add_argument(
        "--strict-gt",
        action="store_true",
        help="Exit with status 2 if any ground-truth answer sidecar is missing or would distort scoring "
        "(zero/missing tolerances, legacy or flat layouts). The report is still written first.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = evaluate_paths(
        pred_root=Path(args.pred_root),
        gt_root=Path(args.gt_root),
        mapping_path=Path(args.mapping),
    )

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    aggregate = result["aggregate_metrics"]
    print(f"Rows evaluated: {result['counts']['paired_rows']}")
    print(f"Rows only in pred: {result['counts']['pred_only_rows']}")
    print(f"Rows only in gt: {result['counts']['gt_only_rows']}")
    print(
        "Answer format followed: "
        f"{result['counts']['answer_format_followed_rows']}/{result['counts']['paired_rows']}",
    )
    print(
        "Answer format failed: "
        f"{result['counts']['answer_format_failed_rows']}/{result['counts']['paired_rows']}",
    )
    print("")
    for key in (
        "InstAcc",
        "ToolAcc_exact",
        "ToolAcc_relaxed",
        "ArgAcc",
        "CategoryF1",
        "OrderScore",
        "ToolCallSuccessRate",
        "FileBoundaryAcc",
        "GuardrailCompliance",
        "ToolUseScore",
        "AnswerFormatValid",
        "Hit@tol",
        "NumScore",
        "SimScore",
        "BLEU",
        "ROUGE1",
        "ROUGE2",
        "ROUGEL",
    ):
        print(f"{key}: {aggregate.get(key, 0.0):.4f}")

    answers = result["answer_diagnostics"]
    given_answered = answers["Hit@tol_given_answered"]
    print("")
    print(
        f"Numeric GT fields: {answers['numeric_gt_fields']} | answered: {answers['answered_numeric_fields']} "
        f"| null: {answers['null_fields']} | unparseable: {answers['unparseable_fields']} "
        f"| missing: {answers['missing_fields']}",
    )
    print(f"AnswerRate: {answers['AnswerRate']:.4f}")
    print(f"Hit@tol given answered: {'n/a' if given_answered is None else f'{given_answered:.4f}'}")

    gt_issues = result["gt_answer_issues"]
    if gt_issues:
        print("")
        print(
            f"WARNING: {len(gt_issues)} row(s) have ground-truth answer issues "
            "that distort Hit@tol/NumScore:",
            file=sys.stderr,
        )
        for row_id, issues in sorted(gt_issues.items())[:20]:
            print(f"  {row_id}: {', '.join(issues[:4])}{' ...' if len(issues) > 4 else ''}", file=sys.stderr)
        if len(gt_issues) > 20:
            print(f"  ... and {len(gt_issues) - 20} more (see 'gt_answer_issues' in the JSON report)", file=sys.stderr)

    if args.output_json:
        print("")
        print(f"Wrote report to {args.output_json}")
    return 2 if (args.strict_gt and gt_issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
