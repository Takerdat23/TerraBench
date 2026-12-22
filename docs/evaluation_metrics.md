# Evaluation metrics

TerraBench uses the scorer from the current local ClimateAgent snapshot. The
implementation in `terrabench/evaluation/trace_metrics.py` and its default
`tool_group_mapping.json` are copied without changes. The compatibility evaluator
converts older TerraBench input layouts before calling this scorer.

## Native trace evaluation

```bash
python -m terrabench.evaluation \
  --pred-root examples/minimal_item/prediction_trace.json \
  --gt-root examples/minimal_item/Main_trace.json \
  --output-json outputs/native_example_eval/report.json \
  --strict-gt
```

Use explicit trace files for one comparison, or directory trees for many rows.
For directory trees, rows are paired by relative folder path. Prediction folders
prefer `Main_trace.json`, then the latest `single_agent_*.json` by modification
time. Reference folders prefer `row_*_trace.json`, then `Main_trace.json`.
Unpaired rows appear in the report counts and do not contribute to aggregate
metrics.

Prediction answer sidecars must be named `number_prediction.json`; reference
answer sidecars must be named `number_ground_truth.json`. Both are read from
their respective trace folders. Prediction scoring does not fall back to a
ground-truth sidecar. Use `--mapping /path/to/tool_group_mapping.json` to select
another tool mapping.

A native trace is an object containing a `trajectory` array (or the array itself):

```json
{
  "trajectory": [
    {"type": "tools", "name": "mock_numeric_answer", "args": {"answer_key": "mock_score"}},
    {
      "type": "observation",
      "name": "mock_numeric_answer",
      "output": [{"type": "text", "text": "{\"value\": 0.98}"}]
    },
    {"type": "answer", "content": "The normalized mock score is 0.98."}
  ]
}
```

Each tool call needs a matching observation before the next tool call. Successful
tool steps require a name, parseable object arguments, and a nonempty observation
without a detected error. A `status` field alone does not establish success.
The mapping defines aliases, equivalent tool groups, and meta tools excluded
from tool scoring. An unknown tool can still match its exact name.

## Answer format and numeric scoring

Use a nonempty array of records with exactly these five keys:

```json
[
  {"key": "mock_score", "value": 0.98, "abs_tol": 0.05, "rel_tol": 0.0, "floor_scale": 0.01}
]
```

A single record object is also accepted. Each `key` must be a nonempty string.
For `AnswerFormatValid`, `value` must be a finite JSON number or `null`.
Tolerances must be finite JSON numbers: `abs_tol` and `rel_tol` must be
nonnegative, and `floor_scale` must be positive. Strings, booleans, extra record
keys, and records containing only `key` and `value` fail this format check.

`AnswerFormatValid` is a separate metric. Legacy numeric maps and coercible
numeric strings can still receive numeric scores while failing format
validation. The compatibility wrapper extracts an `answers` list from an older
prediction object before checking the records; it does not supply missing
tolerance metadata.

For a numeric reference value `y` and prediction `p`, the scorer uses the
**reference** tolerance metadata:

```text
lambda = max(abs_tol, rel_tol * abs(y), floor_scale)
error = abs(p - y)
Hit@tol = 1 if error <= lambda, otherwise 0
NumScore = 1 if error <= lambda, otherwise 2 ** (-(error / lambda - 1))
```

Thus errors of `lambda`, `2 * lambda`, and `3 * lambda` receive `NumScore` values
of `1`, `0.5`, and `0.25`. `floor_scale` is a minimum absolute tolerance; it is not
a multiplier for the relative tolerance. Prediction tolerances are required for
format validity but do not change the scoring tolerance.

Fields align by key when reference keys are unique and at least one prediction
key matches; otherwise they align by position. Missing fields and null or
unparseable predictions for numeric references receive zero. Non-numeric
reference values use direct comparison. `Hit@tol` and `NumScore` average over
reference fields within each row; report aggregates average over paired rows.
Extra prediction fields are included in diagnostics.

The ground-truth audit flags missing or unparseable sidecars, legacy layouts,
and numeric fields with missing or zero effective tolerances. With `--strict-gt`,
these issues produce exit status 2 after the report is written. Strict mode is
an audit of the reference answers, not a requirement that predictions be correct
or have valid format.

## Tool and text metrics

The canonical composite is:

```text
ToolUseScore = 0.30 * ToolAcc_relaxed
             + 0.15 * InstAcc
             + 0.20 * ArgAcc
             + 0.15 * CategoryF1
             + 0.15 * OrderScore
             + 0.05 * ToolCallSuccessRate
```

`ToolAcc_relaxed` measures aligned tool calls allowing mapped equivalents.
`InstAcc` measures the share of prediction tool calls that form valid successful
steps. `ArgAcc` averages argument-name and argument-value accuracy over aligned
calls. `CategoryF1` compares tool-category multisets. `OrderScore` averages the
canonical `Unique`, `AnyOrder`, and `SameOrder` sequence metrics.
`ToolCallSuccessRate` measures successful prediction calls. The report also
includes exact tool accuracy, extra and missing tool rates, file-boundary and
guardrail diagnostics, and alignment details.

Final-answer text is scored separately with `SimScore`, `BLEU`, `ROUGE1`,
`ROUGE2`, and `ROUGEL`. `SimScore` tries `all-mpnet-base-v2` when
`sentence-transformers` and the model are available; otherwise it uses a TF-IDF
cosine fallback. The selected backend is recorded in each row's answer
diagnostics. Keep that backend consistent when comparing text-similarity scores.
`AnsScore` remains an unimplemented placeholder in diagnostics.

The report also pools numeric fields into `AnswerRate` and
`Hit@tol_given_answered`, with separate counts for null, unparseable, and missing
predictions. These diagnostics help distinguish answer coverage from accuracy.

## Existing TerraBench commands

The original single-item command routes through the same scorer:

```bash
python scripts/run_evaluation.py \
  --pred examples/minimal_item/prediction_example.json \
  --gt examples/minimal_item/number_ground_truth.json \
  --trace examples/minimal_item/Main_trace.json \
  --out outputs/example_eval \
  --strict-gt
```

Here `--trace` is the reference trace; use `--pred-trace` for a separate prediction
trace when the prediction object has no embedded trace. The mock runner writes
both the legacy `prediction.json` wrapper and native `Main_trace.json` and
`number_prediction.json` files. New integrations should produce native files.

The single-item command also accepts `--weights configs/evaluation.yaml` for
explicit tool-use weights. That file contains the canonical weights above;
copy it and adjust the values only when running a separately identified scoring
variant.

Scores from the earlier TerraBench implementation are not interchangeable with
these results. Re-evaluate saved predictions and traces before comparing runs.
In particular, the old relative-tolerance expression, numeric decay, simplified
tool matching, and tool-score components differed from the ClimateAgent scorer.

## Source snapshot

The source is the local ClimateAgent workspace snapshot used for this update,
including uncommitted scorer updates; it is not identified as an upstream commit.
The copied source files have these SHA-256 hashes:

| Source | SHA-256 |
| --- | --- |
| `evaluation/trace_metrics.py` | `c7a3f71d93dee27e3596ad84fe41fcf74913f7675646039dc7a6c20ed5fc9f2f` |
| `evaluation/tool_group_mapping.json` | `019d084c7b289c1de3def3c46f4b65d043d140b20c0806934540019498fd4f05` |

Keep the scorer and mapping together when importing a later ClimateAgent update.
