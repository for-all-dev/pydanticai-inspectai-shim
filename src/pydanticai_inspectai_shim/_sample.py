"""Convert a pydantic-ai AgentRunResult into an inspect-ai EvalSample."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from inspect_ai.log import EvalSample
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ModelOutput,
    ModelUsage,
    StopReason,
)
from inspect_ai.scorer import Score
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.run import AgentRunResult


def _extract_model_name(messages: list[ModelMessage]) -> str:
    """Extract the model name from the last ModelResponse in the history."""
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse) and msg.model_name:
            return msg.model_name
    return ""


def _extract_completion_text(messages: list[ModelMessage]) -> str:
    """Extract the final text output from the last ModelResponse."""
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            texts = [
                p.content for p in msg.parts if isinstance(p, TextPart) and p.content
            ]
            if texts:
                return "\n".join(texts)
    return ""


def _extract_stop_reason(messages: list[ModelMessage]) -> StopReason:
    """Map pydantic-ai finish_reason to inspect-ai StopReason."""
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            fr = msg.finish_reason
            if fr == "stop":
                return "stop"
            elif fr == "length":
                return "max_tokens"
            elif fr == "tool_call":
                return "tool_calls"
            elif fr == "content_filter":
                return "content_filter"
            return "stop"
    return "stop"


def result_to_sample(
    result: AgentRunResult[Any],
    *,
    sample_id: int | str = 1,
    input: str | None = None,
    target: str | list[str] = "",
    epoch: int = 1,
    scores: dict[str, Score] | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvalSample:
    """Convert a pydantic-ai AgentRunResult to an inspect-ai EvalSample.

    Args:
        result: The pydantic-ai agent run result.
        sample_id: Unique identifier for this sample.
        input: The input prompt. If None, extracted from the message history.
        target: The expected target output(s).
        epoch: Epoch number.
        scores: Optional scores for the sample.
        metadata: Optional metadata.

    Returns:
        An inspect-ai EvalSample representing the agent's trajectory.
    """
    # Lazy import to avoid circular dependency
    from pydanticai_inspectai_shim._convert import convert_messages, convert_usage

    all_msgs = result.all_messages()
    chat_messages = convert_messages(all_msgs)

    # Extract input from first user message if not provided
    if input is None:
        from pydantic_ai.messages import ModelRequest, UserPromptPart

        for msg in all_msgs:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart):
                        if isinstance(part.content, str):
                            input = part.content
                        else:
                            input = str(part.content)
                        break
            if input is not None:
                break
        if input is None:
            input = ""

    # Build ModelOutput from the final response
    model_name = _extract_model_name(all_msgs)
    completion_text = _extract_completion_text(all_msgs)
    stop_reason = _extract_stop_reason(all_msgs)

    # Build the assistant message for the choice
    final_assistant = ChatMessageAssistant(
        content=completion_text,
        model=model_name,
        source="generate",
    )
    model_output = ModelOutput(
        model=model_name,
        choices=[
            ChatCompletionChoice(
                message=final_assistant,
                stop_reason=stop_reason,
            )
        ],
        usage=convert_usage(result.usage()),
    )

    # Build model usage dict
    usage = result.usage()
    model_usage: dict[str, ModelUsage] = {}
    if model_name:
        model_usage[model_name] = convert_usage(usage)

    now = datetime.now(tz=timezone.utc).isoformat()

    return EvalSample(
        id=sample_id,
        epoch=epoch,
        input=input,
        target=target,
        messages=chat_messages,
        output=model_output,
        scores=scores,
        metadata=metadata or {},
        model_usage=model_usage,
        started_at=now,
        completed_at=now,
    )
