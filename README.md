# pydanticai-inspectai-shim

A small, drop-in library that converts [pydantic-ai](https://ai.pydantic.dev/)
agent runs into [inspect-ai](https://inspect.aisi.org.uk/) `EvalLog` objects, so
you can write `.eval` files and open your pydantic-ai agent trajectories in the
Inspect log viewer.

No need to rewrite your agent as an Inspect `Task` — run it however you already
do, then hand the `AgentRunResult` to this shim.

## Install

```bash
uv add pydanticai-inspectai-shim
```

It depends only on `inspect-ai`, `pydantic`, and `pydantic-ai-slim` (the core of
pydantic-ai, without provider extras), which keeps it compatible with
inspect-ai's pinned `boto3`.

## Quickstart

```python
from pydantic_ai import Agent
from pydanticai_inspectai_shim import build_eval_log_from_results, write_log

agent = Agent("openai:gpt-4o", system_prompt="Be concise.")

# Run your agent however you like.
r1 = agent.run_sync("What is 2 + 2?")
r2 = agent.run_sync("Name a prime number.")

# Convert the runs into an inspect-ai EvalLog and write a .eval file.
log = build_eval_log_from_results(
    [r1, r2],
    task="arithmetic",
    inputs=["What is 2 + 2?", "Name a prime number."],
    targets=["4", "2"],
)
write_log(log, "logs/arithmetic.eval")
```

Then view it:

```bash
inspect view --log-dir logs
```

## What gets converted

The shim maps pydantic-ai message history onto inspect-ai chat messages:

| pydantic-ai | inspect-ai |
| --- | --- |
| `SystemPromptPart` / `ModelRequest.instructions` | `ChatMessageSystem` |
| `UserPromptPart` | `ChatMessageUser` |
| `TextPart` / `ThinkingPart` (response) | `ChatMessageAssistant` |
| `ToolCallPart` / `BuiltinToolCallPart` | `ToolCall` on the assistant message |
| `ToolReturnPart` / `BuiltinToolReturnPart` | `ChatMessageTool` |
| `RetryPromptPart` | `ChatMessageTool` (with error) or `ChatMessageUser` |
| `RunUsage` / `RequestUsage` | `ModelUsage` |
| `finish_reason` | `StopReason` |

## API

- `result_to_sample(result, *, sample_id=1, input=None, target="", epoch=1, scores=None, metadata=None) -> EvalSample`
  — convert a single `AgentRunResult` to an inspect-ai `EvalSample`.
- `build_eval_log(samples, *, task="pydantic-ai-agent", model=None, metadata=None) -> EvalLog`
  — assemble an `EvalLog` from samples you've already converted.
- `build_eval_log_from_results(results, *, task=..., model=None, inputs=None, targets=None, metadata=None) -> EvalLog`
  — convert a list of `AgentRunResult`s and build the log in one step.
- `write_log(log, path) -> None` — write the log. Use a `.eval` extension for
  the compressed Inspect format, `.json` for plain JSON.
- `convert_messages(messages) -> list[ChatMessage]` and
  `convert_usage(usage) -> ModelUsage` — the lower-level converters, if you want
  to assemble samples yourself.

## Lower-level usage

```python
from pydanticai_inspectai_shim import result_to_sample, build_eval_log, write_log

sample = result_to_sample(agent.run_sync("hello"), target="hi", metadata={"split": "dev"})
log = build_eval_log([sample], task="greetings")
write_log(log, "logs/greetings.eval")
```

## Development

```bash
uv sync
uv run pytest        # tests
uv run ruff check    # lint
uv run ty check src  # type check
```
