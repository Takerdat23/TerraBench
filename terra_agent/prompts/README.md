# TerraAgent prompts

| File | Use |
| --- | --- |
| [full_agent/Inference_prompt.yaml](full_agent/Inference_prompt.yaml) | Benchmark inference |
| [full_agent/Annotating_prompt.yaml](full_agent/Annotating_prompt.yaml) | General full-agent requests |
| [full_agent/history_compression_prompt.md](full_agent/history_compression_prompt.md) | History compression and continuation |
| [runtime/web_summary_prompt.yaml](runtime/web_summary_prompt.yaml) | Web-page summarization |
| [code-agent prompt](../code_agent/claude_prompt.yaml) | Python execution helper |

The runtime selects these defaults automatically. To supply a custom prompt, use
`TERRABENCH_PROMPT_PATH`, `TERRABENCH_COMPRESS_HISTORY_PROMPT_PATH`, or
`WEB_SUMMARY_PROMPT_PATH` as appropriate. The code agent loads its YAML template
from its own package directory.
