"""Convert pydantic-ai message types to inspect-ai message types."""

from __future__ import annotations

import json
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ModelUsage,
)
from inspect_ai.tool import ToolCall
from inspect_ai.tool._tool_call import ToolCallError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

try:
    # pydantic-ai-slim >= the version that renamed these (canonical names).
    from pydantic_ai.messages import (
        NativeToolCallPart,  # ty: ignore[unresolved-import]
        NativeToolReturnPart,  # ty: ignore[unresolved-import]
    )
except ImportError:  # older pydantic-ai-slim, where they were named Builtin*
    from pydantic_ai.messages import (
        BuiltinToolCallPart as NativeToolCallPart,
        BuiltinToolReturnPart as NativeToolReturnPart,
    )
from pydantic_ai.usage import RequestUsage, RunUsage

from pydanticai_inspectai_shim._sample import result_to_sample

__all__ = ["convert_messages", "convert_usage", "result_to_sample"]


def _user_content_to_str(content: Any) -> str:
    """Extract string content from a UserPromptPart's content field."""
    if isinstance(content, str):
        return content
    # Sequence of UserContent items — extract text portions
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif hasattr(item, "text"):
            parts.append(item.text)
        elif hasattr(item, "url"):
            parts.append(f"[{type(item).__name__}: {item.url}]")
        else:
            parts.append(str(item))
    return "\n".join(parts)


def _tool_call_args(part: ToolCallPart | NativeToolCallPart) -> dict[str, Any]:
    """Normalize tool call args to a dict."""
    if part.args is None:
        return {}
    if isinstance(part.args, dict):
        return part.args
    try:
        parsed = json.loads(part.args)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return {"raw": part.args}


def _tool_return_content_str(content: Any) -> str:
    """Convert tool return content to a string for inspect-ai."""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, default=str)
    except (TypeError, ValueError):
        return str(content)


def _convert_request(msg: ModelRequest) -> list[ChatMessage]:
    """Convert a pydantic-ai ModelRequest to one or more inspect-ai ChatMessages.

    A single ModelRequest can contain multiple parts (system prompts, user prompts,
    tool returns, retry prompts), each of which maps to a separate ChatMessage.
    """
    messages: list[ChatMessage] = []

    for part in msg.parts:
        if isinstance(part, SystemPromptPart):
            messages.append(ChatMessageSystem(content=part.content, source="input"))
        elif isinstance(part, UserPromptPart):
            messages.append(
                ChatMessageUser(
                    content=_user_content_to_str(part.content),
                    source="input",
                )
            )
        elif isinstance(part, ToolReturnPart):
            messages.append(
                ChatMessageTool(
                    content=_tool_return_content_str(part.content),
                    tool_call_id=part.tool_call_id,
                    function=part.tool_name,
                    source="generate",
                )
            )
        elif isinstance(part, NativeToolReturnPart):
            messages.append(
                ChatMessageTool(
                    content=_tool_return_content_str(part.content),
                    tool_call_id=part.tool_call_id,
                    function=part.tool_name,
                    source="generate",
                )
            )
        elif isinstance(part, RetryPromptPart):
            if part.tool_name is not None:
                messages.append(
                    ChatMessageTool(
                        content=part.model_response(),
                        tool_call_id=part.tool_call_id,
                        function=part.tool_name,
                        error=ToolCallError(
                            type="unknown", message=part.model_response()
                        ),
                        source="generate",
                    )
                )
            else:
                messages.append(
                    ChatMessageUser(
                        content=part.model_response(),
                        source="generate",
                    )
                )

    # If the request had instructions, prepend as a system message
    if msg.instructions:
        messages.insert(
            0,
            ChatMessageSystem(content=msg.instructions, source="input"),
        )

    return messages


def _convert_response(msg: ModelResponse) -> list[ChatMessage]:
    """Convert a pydantic-ai ModelResponse to inspect-ai ChatMessages.

    Typically produces a single ChatMessageAssistant, but may also produce
    ChatMessageTool entries for builtin tool returns.
    """
    messages: list[ChatMessage] = []

    # Collect text parts and tool calls for the assistant message
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    model_name = msg.model_name

    for part in msg.parts:
        if isinstance(part, TextPart):
            if part.content:
                text_parts.append(part.content)
        elif isinstance(part, ThinkingPart):
            # Include thinking as text prefixed with a marker
            if part.content:
                text_parts.append(f"<thinking>\n{part.content}\n</thinking>")
        elif isinstance(part, ToolCallPart):
            tool_calls.append(
                ToolCall(
                    id=part.tool_call_id,
                    function=part.tool_name,
                    arguments=_tool_call_args(part),
                    type="function",
                )
            )
        elif isinstance(part, NativeToolCallPart):
            tool_calls.append(
                ToolCall(
                    id=part.tool_call_id,
                    function=part.tool_name,
                    arguments=_tool_call_args(part),
                    type="function",
                )
            )

    content = "\n".join(text_parts) if text_parts else ""
    assistant_msg = ChatMessageAssistant(
        content=content,
        tool_calls=tool_calls if tool_calls else None,
        model=model_name,
        source="generate",
    )
    messages.append(assistant_msg)

    # Builtin tool returns that are part of the response become tool messages
    for part in msg.parts:
        if isinstance(part, NativeToolReturnPart):
            messages.append(
                ChatMessageTool(
                    content=_tool_return_content_str(part.content),
                    tool_call_id=part.tool_call_id,
                    function=part.tool_name,
                    source="generate",
                )
            )

    return messages


def convert_messages(messages: list[ModelMessage]) -> list[ChatMessage]:
    """Convert a list of pydantic-ai messages to inspect-ai ChatMessages.

    Args:
        messages: The pydantic-ai message history (from ``result.all_messages()``).

    Returns:
        A list of inspect-ai ChatMessage objects suitable for an EvalSample.
    """
    result: list[ChatMessage] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            result.extend(_convert_request(msg))
        elif isinstance(msg, ModelResponse):
            result.extend(_convert_response(msg))
    return result


def convert_usage(usage: RunUsage | RequestUsage) -> ModelUsage:
    """Convert pydantic-ai usage to inspect-ai ModelUsage.

    Args:
        usage: A pydantic-ai RunUsage or RequestUsage object.

    Returns:
        An inspect-ai ModelUsage object.
    """
    return ModelUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
        input_tokens_cache_write=usage.cache_write_tokens
        if usage.cache_write_tokens
        else None,
        input_tokens_cache_read=usage.cache_read_tokens
        if usage.cache_read_tokens
        else None,
    )
