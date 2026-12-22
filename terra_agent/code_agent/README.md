# Code Agent Python Service

TerraAgent's `code_agent` tool sends tasks to this FastAPI service. Each service
slot runs a chat policy against an isolated InterCode Python interpreter in
Docker. The API accepts tasks directly and needs no benchmark dataset.

The retained runtime consists of:

- `api.py`: task, upload, download, health, and pool-status endpoints.
- `service.py`: request context, container pooling, timeouts, and artifacts.
- `runner.py`: the policy/execution loop, also usable with an external dataset.
- `runtime/`: model clients, policies, parsers, and prompt templates.
- `intercode/`: the Python environment, container helpers, and trace logging.
- `docker/python.Dockerfile` and `docker/utils/python_server.py`: the Python
  execution image and its RPyC server.
- `claude_prompt.yaml`: the default code-generation prompt.

## Install and start

Use the main TerraBench environment, or install the code-agent dependencies into
an existing Python 3.10+ environment. Run these commands from the repository root:

```bash
pip install -e '.[code-agent]'
(cd terra_agent/code_agent && bash setup.sh)
export MODEL_PROVIDER="openai"
export OPENAI_API_KEY="your-api-key"
export CODE_AGENT_MODEL="your-model-name"
scripts/start_code_agent.sh
```

Docker must be running before building the image or starting the service. The
service creates its execution containers at startup. Rebuild the image after
changing `docker/utils/python_server.py`.

For Anthropic, set `MODEL_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` instead.
Export settings in the launching shell. The model helpers also support `key.cfg`
or `keys.cfg` in the current working directory. OpenAI-compatible endpoints can
be selected with `OPENAI_API_BASE` or `OPENAI_BASE_URL`.

The start script binds to `127.0.0.1:8000`, uses `gpt-4o-mini` unless
`CODE_AGENT_MODEL` is set, and stores uploads in `outputs/code_agent_uploads/`.
For direct startup, use:

```bash
uvicorn terra_agent.code_agent.api:app --host 127.0.0.1 --port 8000
```

Direct startup defaults to model `gpt-4` and upload directory `uploads/`.

## Requests and artifacts

```bash
curl -X POST http://localhost:8000/code-agent \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Compute the mean and standard deviation of the list.",
    "variables": {"numbers": [12, 18, 21, 30, 27]},
    "max_turns": 4,
    "execution_timeout_seconds": 15
  }'
```

The response contains code actions, observations, a summary, and any generated
artifacts. Requests also accept `context`, `model`, `template`, `dialogue_limit`,
and `metadata`. The default template is `claude_prompt`.

Upload larger inputs with `POST /code-agent/upload`, using a multipart `file`
field and optional JSON `metadata`. If `CODE_AGENT_UPLOAD_TOKEN` is configured,
include it in the `X-Upload-Token` header for uploads and downloads:

```bash
curl -X POST http://localhost:8000/code-agent/upload \
  -H "X-Upload-Token: ${CODE_AGENT_UPLOAD_TOKEN}" \
  -F 'file=@/path/to/era5.nc'
```

Reference the returned `file_id` through a request variable such as
`era5_upload_id`. The service supplies the corresponding `era5_path` inside the
execution container. The repository is mounted read-only at `/workspace` by
default; write generated files under `/uploads` to return them as artifacts.

`GET /health` reports service health. `GET /pool-status` reports active tasks,
waiting requests, container limits, and slot recycling. Request and execution
traces are written to `logs/code_agent_trace.jsonl`, with separate files for pool
slots when multiple slots are configured.

## Service settings

| Variable | Purpose |
| --- | --- |
| `CODE_AGENT_HOST`, `CODE_AGENT_PORT` | Start-script listening address and port. |
| `CODE_AGENT_POOL_SIZE` | Number of interpreter containers; default `1`. |
| `CODE_AGENT_POOL_PORT_BASE` | First RPyC host port; default `3006`. |
| `CODE_AGENT_EXECUTION_TIMEOUT_SECONDS` | Python step timeout; default `30` seconds. |
| `CODE_AGENT_DISABLE_TIMEOUT` | Set `true` to disable deployment and request timeouts. |
| `CODE_AGENT_CONTAINER_NANO_CPUS` | CPU quota per container, in billionths of a CPU. |
| `CODE_AGENT_CONTAINER_MEM_LIMIT` | Memory limit per container, such as `2g`. |
| `CODE_AGENT_CONTAINER_PIDS_LIMIT` | Process limit per container. |
| `CODE_AGENT_LOAD_BALANCING_STRATEGY` | `round_robin` (default) or `least_loaded`. |
| `CODE_AGENT_MAX_CONTAINER_CPU_PERCENT` | Optional CPU threshold for dispatch to idle slots. |
| `CODE_AGENT_WORKSPACE_HOST_DIR` | Repository mount source; `none` disables it. |
| `CODE_AGENT_WORKSPACE_CONTAINER_DIR` | Repository mount destination; default `/workspace`. |
| `CODE_AGENT_WORKSPACE_READ_ONLY` | Whether the repository mount is read-only; default `true`. |
| `CODE_AGENT_UPLOAD_DIR`, `CODE_AGENT_UPLOAD_MOUNT` | Host storage and container mount for artifacts. |
| `CODE_AGENT_UPLOAD_TTL_SECONDS` | Upload lifetime; default `86400` seconds. |
| `CODE_AGENT_UPLOAD_MAX_BYTES` | Upload size limit; default `536870912` bytes. |
| `CODE_AGENT_UPLOAD_DELETE_AFTER_USE` | Delete consumed uploads when set to `true`. |
| `CODE_AGENT_MAX_RESPONSE_TOKENS` | Model response limit; default `2048`. |
| `CODE_AGENT_VERBOSE` | Enable detailed terminal output. |

A timed-out Python step returns HTTP `504` and recycles the affected container.
Other pool slots remain available. Stop the API with `Ctrl+C` to close its
containers. The legacy `MATH_AGENT_*` variables and `/math-agent` routes remain
available for existing callers.

## External dataset runner

For programmatic tasks, call `CodeAgentRunner.run_record()` or use the API.
For dataset runs, supply an existing InterCode-compatible Python dataset
explicitly:

```bash
python -m terra_agent.code_agent.runner --data_path /path/to/ic_mbpp.json
```

Dataset scoring retains support for the InterCode `ic_mbpp` and `ic_apps` formats.

## License

The retained InterCode code is covered by the upstream [MIT license](LICENSE.md).
