# Running the 470-task benchmark

The [TerraBench dataset](https://huggingface.co/datasets/TakerDatNLP/TerraBench)
contains 266 Fundamentals, 86 Simulator-Grounded, and 118 Document-Grounded
Verification tasks. Download a snapshot to `data/full/TerraBench`; authenticate
with an account that has access while the dataset is private. Keep the snapshot
revision with your run settings so the questions, references, and scores can be
traced to the same release.

## Load and inspect the records

The release includes `data/*.jsonl`, `items/Set_N/Qn/` reference folders, and
per-track and combined question CSVs. The following reads local files only:

```python
from collections import Counter
from terrabench import load_release

items = load_release("data/full/TerraBench")
print(len(items))  # 470
print(Counter(item.question.track for item in items))
print(items[0].question.question)
```

`load_release` checks the JSONL records against their declared question, trace,
and answer files. It preserves native trajectory records and nullable tolerances.
Use `load_item("data/full/TerraBench/items/Set_1/Q200")` for a single task.

## Set up perception tools

Install the full agent and perception dependencies:

```bash
pip install -e '.[full-agent,perception]'
cp .env.example .env
```

| Registered tool | Operation | Main inputs |
| --- | --- | --- |
| `segment_objects` | SAM2 segmentation, with optional text grounding | Image; box, points, or text prompt |
| `ground_objects` | Grounding DINO detection, optionally refined by SAM2 | Image and text prompt |
| `detect_change` | Paired-image change detection, optionally refined by SAM2 | Before/after images and optional semantic prompt |

All three belong to the `satellite` group. They return masks, vector geometry,
overlays, and operation metadata where applicable. The full runtime can forward
image outputs to supported multimodal controllers. Set
`TERRABENCH_TOOL_IMAGE_ROUTING=off` for text-only operation.

Model assets are downloaded separately; use the model setup command described
below to inspect or populate the cache. Explicit tool-call checkpoint arguments
override `PERCEPTION_SAM2_MODEL` and `PERCEPTION_GROUNDING_MODEL` defaults. The
release traces include larger and tiny checkpoints as well as the default small
SAM2 and tiny Grounding DINO models; use the release profile when replaying them.

```bash
# List the checkpoint IDs without downloading anything.
python -m terra_agent.tools.perception_models --profile release --list
# Download the release profile to the Hugging Face cache.
python -m terra_agent.tools.perception_models --profile release
# Check an already-populated cache without network access.
python -m terra_agent.tools.perception_models --profile release --offline
```

## Run the released questions

Configure the model provider, retrieval credentials, and code-agent service in
`.env`. The code-agent service is started with `scripts/start_code_agent.sh` after
its sandbox is installed. Perception tools also need readable image inputs.
The compact dataset stores reference records; large rasters, source documents,
model weights, and service installations are supplied separately. An artifact
identifier in a saved record is not a local input file.

Run the combined question CSV with one output root:

```bash
python scripts/run_full_inference.py \
  --agent-csv data/full/TerraBench/questions/questions.csv \
  --agent-dest outputs/model_run \
  --model-provider openai \
  --evaluation-mode
```

Each row's `Task ID` selects its output folder, for example
`outputs/model_run/Set_1/Q200`. The same command accepts `questions/Set_1.csv`,
`Set_2.csv`, or `Set_3.csv`. CSVs without a `Task ID` retain the legacy `Q1`, `Q2`,
… folder convention. `--agent-index`, `--agent-start-index`, and
`--agent-end-index` select 1-based CSV rows.

Inference supplies context, question, and the output template. It does not use
reference trajectories or annotation procedures as agent instructions.
`--evaluation-mode` writes predictions as `number_prediction.json`.

## Score saved runs

```bash
python -m terrabench.evaluation \
  --pred-root outputs/model_run \
  --gt-root data/full/TerraBench/items \
  --output-json outputs/model_run_metrics.json \
  --strict-gt
```

Keep the `Set_N/Qn` folder hierarchy on both sides. The official scoring formula
and its tool mapping are unchanged; all three perception tools are mapped to
`satellite`. See [metric definitions](evaluation_metrics.md) for coverage and
answer-format diagnostics. Score reporting should state how many tasks actually
completed and were scored.

## Offline checks

```bash
pip install -e '.[dev]'
python -m pytest -q
python scripts/run_smoke_test.py
```

These checks use synthetic fixtures and mocked model responses. They do not
download checkpoints, make model API calls, or establish live service readiness.
