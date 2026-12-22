"""InterCode base and Python execution environment exports."""

from terra_agent.code_agent.intercode.envs.ic_env import (
    ACTION_EXEC,
    AGENT_OBS,
    CORRUPT_GOLD,
    EVAL_OBS,
    REWARD,
    IntercodeEnv,
)

__all__ = [
    "ACTION_EXEC",
    "AGENT_OBS",
    "CORRUPT_GOLD",
    "EVAL_OBS",
    "REWARD",
    "IntercodeEnv",
    "PythonEnv",
]


def __getattr__(name: str):
    if name == "PythonEnv":
        from terra_agent.code_agent.intercode.envs.python.python_env import PythonEnv

        return PythonEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
