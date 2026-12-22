.PHONY: smoke test evaluate report

smoke:
	python scripts/run_smoke_test.py

test:
	pytest tests/

evaluate:
	python scripts/run_evaluation.py --pred examples/minimal_item/prediction_example.json --gt examples/minimal_item/number_ground_truth.json --out outputs/example_eval

report: evaluate
	python scripts/generate_report.py --metrics outputs/example_eval --out outputs/reports
