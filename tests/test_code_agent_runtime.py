"""Offline regression checks for the retained Python code-agent service."""

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


CODE_AGENT_ROOT = Path(__file__).resolve().parents[1] / "terra_agent" / "code_agent"


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Import real runtime code with external execution and SDK boundaries blocked."""
    pytest.importorskip("tenacity")
    pytest.importorskip("rich")
    import terra_agent

    blocked = Mock(side_effect=AssertionError("External service access is forbidden in this test"))
    remote_reference = type("BaseNetref", (), {})
    stubs = {
        "gymnasium": _module("gymnasium", Env=object),
        "docker": _module("docker", from_env=blocked),
        "docker.client": _module("docker.client", DockerClient=object),
        "docker.models": _module("docker.models"),
        "docker.models.containers": _module("docker.models.containers", Container=object),
        "rpyc": _module("rpyc", connect=blocked),
        "rpyc.core": _module("rpyc.core"),
        "rpyc.core.netref": _module("rpyc.core.netref", BaseNetref=remote_reference),
        "rpyc.utils": _module("rpyc.utils"),
        "rpyc.utils.classic": _module("rpyc.utils.classic", obtain=lambda value: value),
        "config": _module("config", Config=blocked),
        "openai": _module(
            "openai",
            Completion=SimpleNamespace(create=blocked),
            ChatCompletion=SimpleNamespace(create=blocked),
        ),
        "anthropic": _module(
            "anthropic", Anthropic=blocked, AI_PROMPT="Assistant:", HUMAN_PROMPT="Human:"
        ),
    }
    monkeypatch.chdir(tmp_path)
    missing = object()
    original_package = vars(terra_agent).get("code_agent", missing)
    prefix = "terra_agent.code_agent"
    original_modules = {
        name: module for name, module in sys.modules.items()
        if name == prefix or name.startswith(f"{prefix}.")
    }
    try:
        # Restore only the substituted dependencies and code-agent modules; retain
        # ordinary imports such as NumPy so they are not reloaded by later tests.
        with monkeypatch.context() as boundary, patch.dict(
            os.environ, {"PYTHON_DOTENV_DISABLED": "1"}, clear=True
        ):
            for name, module in stubs.items():
                boundary.setitem(sys.modules, name, module)
            for name in original_modules:
                del sys.modules[name]
            yield SimpleNamespace(
                runner=importlib.import_module(f"{prefix}.runner"),
                service=importlib.import_module(f"{prefix}.service"),
                policies=importlib.import_module(f"{prefix}.runtime.policies"),
                prompts=importlib.import_module(f"{prefix}.runtime.utils.prompts"),
                parsers=importlib.import_module(f"{prefix}.runtime.utils.utils"),
                envs=importlib.import_module(f"{prefix}.intercode.envs"),
                blocked=blocked,
            )
            blocked.assert_not_called()
    finally:
        for name in list(sys.modules):
            if name == prefix or name.startswith(f"{prefix}."):
                del sys.modules[name]
        sys.modules.update(original_modules)
        if original_package is missing:
            vars(terra_agent).pop("code_agent", None)
        else:
            terra_agent.code_agent = original_package


def test_default_prompt_loads_from_package_after_runtime_move(runtime):
    expected = (CODE_AGENT_ROOT / "claude_prompt.yaml").read_text(encoding="utf-8").strip()
    template = runtime.prompts.PROMPT_MAP["claude_prompt"]("PYTHON", "Python 3 Interpreter")

    assert expected
    assert template.get_init_msg() == expected
    assert template.parser_key == "python_claude"


def test_fenced_python_preserves_indentation(runtime):
    code = "def mean(values):\n    return sum(values) / len(values)\n\nprint(mean([2, 4]))\n"
    parsed, is_code = runtime.parsers.python_claude_parser(f"```python\n{code}```")

    assert is_code
    assert parsed == code


def test_run_record_uses_python_policy_without_dataset(runtime, monkeypatch):
    args = SimpleNamespace(
        template="claude_prompt", verbose=False, data_path=None,
        image_name="intercode-python", dialogue_limit=None, model="offline-model",
        max_response_tokens=128, max_action_chars=8000, max_output_chars=8000,
        log_dir=None, max_turns=1, no_auto_submit=False,
    )
    environment = Mock(name="python_environment")
    environment.name = "ic_python"
    observation = {"stdout": "3\n", "error": ""}
    environment.step.return_value = (
        observation, 0, False, {runtime.runner.ACTION_EXEC: True}
    )
    environment_factory = Mock(return_value=environment)
    model = Mock(return_value=["```python\nprint(sum([1, 2]))\n```"])
    monkeypatch.setattr(runtime.runner, "PythonEnv", environment_factory)
    monkeypatch.setattr(runtime.policies, "ChatGPT", model)

    runner = runtime.runner.CodeAgentRunner(args)
    result = runner.run_record({"query": "Add 1 and 2."}, task_id=7)

    environment_factory.assert_called_once_with(
        image_name="intercode-python", data_path=None, verbose=False, is_agent=True
    )
    environment.reset.assert_called_once_with()
    environment.step.assert_called_once_with("print(sum([1, 2]))\n")
    assert result["task_id"] == 7
    assert result["query"] == "Add 1 and 2."
    assert result["dataset"] is None
    assert result["turn_history"]["observations"] == [str(observation)]
    assert result["turn_history"]["valid_action"] == [True]
    assert result["summary"]["turns_taken"] == 1
    assert model.call_args.kwargs == {"model": "offline-model", "max_tokens": 128}
    assert model.call_args.args[0][0]["content"] == (
        CODE_AGENT_ROOT / "claude_prompt.yaml"
    ).read_text(encoding="utf-8").strip()
    assert runtime.envs.PythonEnv.__name__ == "PythonEnv"


def test_service_passes_workspace_and_request_settings_without_dataset(
    runtime, monkeypatch, tmp_path
):
    fake_runner = Mock()
    fake_runner.env = SimpleNamespace(execution_timeout_seconds=30)
    expected = {"summary": {"turns_taken": 1}, "turn_history": {"observations": ["3"]}}
    fake_runner.run_record.return_value = expected

    def create_runner(args, trace_logger):
        fake_runner.args = args
        return fake_runner

    monkeypatch.setattr(runtime.service, "CodeAgentRunner", create_runner)
    service = runtime.service.CodeAgentService(
        model="offline-model", workspace_host_dir=str(tmp_path),
        host_port=3200, container_mem_limit="2g", execution_timeout_seconds=30,
        trace_log_path=str(tmp_path / "trace.jsonl"),
    )
    try:
        assert fake_runner.args.data_path is None
        assert fake_runner.args.env_kwargs["host_port"] == 3200
        assert fake_runner.args.env_kwargs["mem_limit"] == "2g"
        assert fake_runner.args.env_kwargs["volumes"][str(tmp_path)] == {
            "bind": "/workspace", "mode": "ro"
        }
        result = service.run_task(
            "Add the numbers.", context="A short calculation.", variables={"numbers": [1, 2]},
            max_turns=2, execution_timeout_seconds=15,
        )
        assert result is expected
        record = fake_runner.run_record.call_args.args[0]
        assert record["variables"] == {"numbers": [1, 2]}
        assert "A short calculation." in record["query"]
        assert "/workspace" in record["query"]
        request_meta = fake_runner.run_record.call_args.kwargs["request_meta"]
        assert request_meta["max_turns"] == 2
        assert request_meta["execution_timeout_seconds"] == 15
        assert fake_runner.args.max_turns == 7
        assert fake_runner.env.execution_timeout_seconds == 30
    finally:
        service.trace_logger.close()


def test_dataset_cli_requires_an_explicit_path(runtime, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["code-agent"])
    with pytest.raises(SystemExit) as error:
        runtime.runner.parse_args()
    assert error.value.code == 2
    assert "--data_path" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", ["code-agent", "--data_path", "/tmp/ic_mbpp.json"])
    assert runtime.runner.parse_args().data_path == "/tmp/ic_mbpp.json"
