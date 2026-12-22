# TerraBench

[![arXiv Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2606.13148)
[PDF](https://arxiv.org/pdf/2606.13148)

TerraBench contains **470 agentic tasks** for evaluating reasoning over heterogeneous Earth-system data. TerraAgent is the companion agent/tool-execution framework used to run benchmark workflows and record structured traces.

## Repository Metadata

- Repository: [Takerdat23/TerraBench](https://github.com/Takerdat23/TerraBench)
- Python packages: `terrabench`, `terra_agent`
- Dataset: [TakerDatNLP/TerraBench on Hugging Face](https://huggingface.co/datasets/TakerDatNLP/TerraBench)
- Code license: MIT; dataset license: CC BY-NC 4.0

## Overview Figures

![TerraAgent environment overview](assets/terra_agent_overview.svg)

![TerraBench benchmark task sets](assets/terrabench_task_sets.svg)

## What Is TerraBench?

TerraBench contains benchmark schemas, data loaders, trace utilities, evaluation metrics, and reporting tools. It is exposed as the `terrabench` Python package.

The benchmark tracks are:

- Fundamentals: 266 tasks
- Simulator-Grounded: 86 tasks
- Document-Grounded Verification: 118 tasks

The tool framework includes SAM2 segmentation (`segment_objects`), Grounding DINO
object grounding (`ground_objects`), and image change detection (`detect_change`).
See [the 470-task setup guide](docs/benchmark_470.md) for data loading, perception
model setup, and inference commands.

## What Is TerraAgent?

TerraAgent is the agent execution layer. It provides a common tool interface, plugin-like tool registry, mock/dry-run execution modes, and trace output. It is exposed as the `terra_agent` Python package.

## Repository Structure

```text
terrabench/           benchmark schemas, loaders, traces, metrics, and registries
terra_agent/          agent runtimes, prompts, forecast models, and tools
  code_agent/         InterCode-backed code-agent FastAPI service and sandbox
configs/              optional evaluation weights
scripts/              CLI entry points
examples/minimal_item/ synthetic item, predictions, and reference traces
tests/                offline unit and integration tests
docs/                 470-task setup guide and evaluation metrics
assets/               overview figures
.github/              contributing guide and code of conduct
```

Downloaded datasets belong under `data/full/`; run outputs belong under
`outputs/`. Both are created locally and ignored by Git. See
[the setup guide](docs/benchmark_470.md) for the dataset layout.

## Installation

```bash
git clone https://github.com/Takerdat23/TerraBench.git
cd TerraBench
conda create -n terrabench python=3.10
conda activate terrabench
pip install -e .
```

Install optional dependencies for the workflows you use:

```bash
pip install -e '.[dev]'                       # Offline tests and lint tools
pip install -e '.[full-agent,code-agent]'      # Full agent and code-agent service
```

`requirements.txt` installs all three extras from `pyproject.toml`. For the
fuller conda environment, including compiled geospatial dependencies and CLIMADA:

```bash
conda env create -f environment.yml
conda activate terrabench
pip install -e .
```

## Quickstart

```bash
python scripts/run_smoke_test.py
python scripts/run_agent.py --item examples/minimal_item --out outputs/example_agent --mock-tools
python scripts/run_evaluation.py --pred examples/minimal_item/prediction_example.json --gt examples/minimal_item/number_ground_truth.json --out outputs/example_eval
```

## Code Agent Service

The InterCode-backed code agent lives in `terra_agent/code_agent/`. Build its
Docker sandbox once, then start the FastAPI service:

```bash
cd terra_agent/code_agent
bash setup.sh
cd ../..
scripts/start_code_agent.sh
```

The TerraAgent tool registry exposes this endpoint as `code_agent`. See
[code-agent README](terra_agent/code_agent/README.md) for request examples and operational
settings.

## Full Agent Runtime

The ClimateAgent-derived full agent is packaged under `terra_agent/full_agent/`.
Its domain tools live under `terra_agent/tools/climate/`, forecast helpers under
`terra_agent/forecast_models/`, and prompts under `terra_agent/prompts/full_agent/`.
Datasets, logs, keys, weights, and external simulator installs stay out of the repo.

```bash
python scripts/run_full_agent.py \
  --model-provider openai \
  --user-request "Your climate or Earth-system request here" \
  --agent-dest outputs/full_agent_run
```

See [the benchmark setup guide](docs/benchmark_470.md) for the step-by-step flow
from starting the code agent to running a full agent request.

## Running Evaluation

TerraBench uses the ClimateAgent trace and answer scorer. Evaluate native agent
traces with their answer sidecars:

```bash
python -m terrabench.evaluation \
  --pred-root examples/minimal_item/prediction_trace.json \
  --gt-root examples/minimal_item/Main_trace.json \
  --output-json outputs/native_example_eval/report.json \
  --strict-gt
```

Both roots also accept directory trees; rows are paired by relative folder path.
Each prediction row needs `number_prediction.json`, and each reference row needs
`number_ground_truth.json`. The scorer reads native `trajectory` records with
paired `tools` and `observation` entries.

The existing single-item command remains available:

```bash
python scripts/run_evaluation.py \
  --pred examples/minimal_item/prediction_example.json \
  --gt examples/minimal_item/number_ground_truth.json \
  --trace examples/minimal_item/Main_trace.json \
  --out outputs/example_eval
```

`NumScore` gives full credit within the ground-truth tolerance and decays beyond
it. `ToolUseScore` combines tool alignment, argument accuracy, order, and execution
success. `AnswerFormatValid` checks the required five-field answer records
separately. See [docs/evaluation_metrics.md](docs/evaluation_metrics.md) for the
formulas, input schema, migration notes, and scorer provenance.

## Tool Registry Overview

Tools implement `terra_agent.tools.base.BaseTool` and register through `terra_agent.tools.registry.register_tool`. New tools can be added without editing the agent runner or benchmark evaluator.

The three perception tools are registered in the `satellite` group in both the
lightweight registry and the full AgentScope runtime. Model weights load on first
use; listing tools and loading or scoring saved records do not download models.

## External Dependencies And API Credentials

Copy `.env.example` to `.env` and add user-provided credentials only when needed:

```bash
cp .env.example .env
```

External services and official simulators are optional for tests and smoke runs. Use `--mock-tools` for public smoke tests that require no credentials.

## Metric Reports

After running the single-item evaluation above, summarize its saved metrics:

```bash
python scripts/generate_report.py --metrics outputs/example_eval --out outputs/reports
```

`make report` runs that example evaluation and generates the report. For a full
benchmark run, pass a directory containing its saved metric JSON or CSV files.
Report the number of scored tasks alongside the results; reproducing a full run
requires the released data, configured services, and any external simulators.

## Contributing

See the [contributing guide](.github/CONTRIBUTING.md) and
[code of conduct](.github/CODE_OF_CONDUCT.md). Run `make test` and `make smoke`
before submitting changes.

## Citation

If you use TerraBench, please cite:

```bibtex
@misc{nguyen2026terrabenchagentsreasonheterogeneous,
  title = {TerraBench: Can Agents Reason Over Heterogeneous Earth-System Data?},
  author = {Dat Tien Nguyen and Thao Nguyen and Fadillah Adamsyah Maani and Huy M. Le and Muhammad Umer Sheikh and Numan Saeed and Muhammad Haris Khan and Salman Khan},
  year = {2026},
  eprint = {2606.13148},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2606.13148}
}
```

This repository builds on InterCode and AgentScope. Please cite these upstream
works when using the code-agent or agent-framework components:

```bibtex
@misc{yang2023intercode,
  title = {InterCode: Standardizing and Benchmarking Interactive Coding with Execution Feedback},
  author = {John Yang and Akshara Prabhakar and Karthik Narasimhan and Shunyu Yao},
  year = {2023},
  eprint = {2306.14898},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}

@article{agentscope_v1,
  title = {AgentScope 1.0: A Developer-Centric Framework for Building Agentic Applications},
  author = {Dawei Gao and Zitao Li and Yuexiang Xie and Weirui Kuang and Liuyi Yao and Bingchen Qian and Zhijian Ma and Yue Cui and Haohao Luo and Shen Li and Lu Yi and Yi Yu and Shiqi He and Zhiling Luo and Wenmeng Zhou and Zhicheng Zhang and Xuguang He and Ziqian Chen and Weikai Liao and Farruh Isakulovich Kushnazarov and Yaliang Li and Bolin Ding and Jingren Zhou},
  journal = {CoRR},
  volume = {abs/2508.16279},
  year = {2025}
}
```

## License

The code is released under the MIT License. See [LICENSE](LICENSE). The separately
hosted [dataset](https://huggingface.co/datasets/TakerDatNLP/TerraBench) uses
CC BY-NC 4.0. External models and data retain their respective licenses.

## Known Limitations

- The included example is synthetic and intentionally small.
- Official simulator engines are not bundled.
- Mock TerraAgent execution is provided for tests and public smoke runs.
- Downloading a private dataset snapshot requires an account with access. Live
  workflows also require their input data, model weights, and configured services.
