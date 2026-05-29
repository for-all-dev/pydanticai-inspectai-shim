"""Tests for pydantic-ai → inspect-ai message conversion."""

from __future__ import annotations

from pydantic_ai.messages import (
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
    from pydantic_ai.messages import NativeToolCallPart, NativeToolReturnPart
except ImportError:  # older pydantic-ai-slim, where they were named Builtin*
    from pydantic_ai.messages import (
        BuiltinToolCallPart as NativeToolCallPart,
        BuiltinToolReturnPart as NativeToolReturnPart,
    )
from pydantic_ai.usage import RequestUsage, RunUsage

from pydanticai_inspectai_shim._convert import convert_messages, convert_usage


class TestConvertMessages:
    def test_system_and_user(self) -> None:
        msgs = convert_messages(
            [
                ModelRequest(
                    parts=[
                        SystemPromptPart(content="Be helpful."),
                        UserPromptPart(content="Hello"),
                    ],
                ),
            ]
        )
        assert len(msgs) == 2
        assert msgs[0].role == "system"
        assert msgs[0].text == "Be helpful."
        assert msgs[1].role == "user"
        assert msgs[1].text == "Hello"

    def test_instructions_become_system_message(self) -> None:
        msgs = convert_messages(
            [
                ModelRequest(
                    parts=[UserPromptPart(content="Hi")],
                    instructions="Always respond in French.",
                ),
            ]
        )
        assert len(msgs) == 2
        assert msgs[0].role == "system"
        assert msgs[0].text == "Always respond in French."
        assert msgs[1].role == "user"

    def test_text_response(self) -> None:
        msgs = convert_messages(
            [
                ModelResponse(
                    parts=[TextPart(content="Hello back!")],
                    model_name="test-model",
                    usage=RequestUsage(input_tokens=10, output_tokens=5),
                ),
            ]
        )
        assert len(msgs) == 1
        assert msgs[0].role == "assistant"
        assert msgs[0].text == "Hello back!"
        assert msgs[0].model == "test-model"

    def test_tool_call_and_return(self) -> None:
        msgs = convert_messages(
            [
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="search",
                            args={"query": "weather"},
                            tool_call_id="tc_1",
                        ),
                    ],
                    model_name="test-model",
                    usage=RequestUsage(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="search",
                            content={"results": ["sunny"]},
                            tool_call_id="tc_1",
                        ),
                    ],
                ),
            ]
        )
        assert len(msgs) == 2
        # Assistant with tool call
        assert msgs[0].role == "assistant"
        assert msgs[0].tool_calls is not None
        assert len(msgs[0].tool_calls) == 1
        tc = msgs[0].tool_calls[0]
        assert tc.function == "search"
        assert tc.arguments == {"query": "weather"}
        assert tc.id == "tc_1"
        # Tool result
        assert msgs[1].role == "tool"
        assert msgs[1].tool_call_id == "tc_1"
        assert msgs[1].function == "search"

    def test_tool_call_with_string_args(self) -> None:
        msgs = convert_messages(
            [
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="calc",
                            args='{"x": 1, "y": 2}',
                            tool_call_id="tc_2",
                        ),
                    ],
                    model_name="m",
                    usage=RequestUsage(),
                ),
            ]
        )
        tc = msgs[0].tool_calls[0]
        assert tc.arguments == {"x": 1, "y": 2}

    def test_thinking_part(self) -> None:
        msgs = convert_messages(
            [
                ModelResponse(
                    parts=[
                        ThinkingPart(content="Let me think..."),
                        TextPart(content="The answer is 42."),
                    ],
                    model_name="m",
                    usage=RequestUsage(),
                ),
            ]
        )
        assert len(msgs) == 1
        assert "<thinking>" in msgs[0].text
        assert "The answer is 42." in msgs[0].text

    def test_retry_prompt_with_tool(self) -> None:
        msgs = convert_messages(
            [
                ModelRequest(
                    parts=[
                        RetryPromptPart(
                            content="Invalid argument",
                            tool_name="search",
                            tool_call_id="tc_3",
                        ),
                    ],
                ),
            ]
        )
        assert len(msgs) == 1
        assert msgs[0].role == "tool"
        assert msgs[0].error is not None

    def test_retry_prompt_without_tool(self) -> None:
        msgs = convert_messages(
            [
                ModelRequest(
                    parts=[
                        RetryPromptPart(content="Please try again"),
                    ],
                ),
            ]
        )
        assert len(msgs) == 1
        assert msgs[0].role == "user"

    def test_builtin_tool_call_and_return(self) -> None:
        msgs = convert_messages(
            [
                ModelResponse(
                    parts=[
                        NativeToolCallPart(
                            tool_name="web_search",
                            args={"q": "test"},
                            tool_call_id="btc_1",
                        ),
                        NativeToolReturnPart(
                            tool_name="web_search",
                            content="search results here",
                            tool_call_id="btc_1",
                        ),
                        TextPart(content="Based on my search..."),
                    ],
                    model_name="m",
                    usage=RequestUsage(),
                ),
            ]
        )
        # Should have assistant message + tool message for builtin return
        assert msgs[0].role == "assistant"
        assert msgs[0].tool_calls is not None
        assert msgs[0].tool_calls[0].function == "web_search"
        assert msgs[1].role == "tool"

    def test_empty_messages(self) -> None:
        assert convert_messages([]) == []

    def test_multiple_tool_calls(self) -> None:
        msgs = convert_messages(
            [
                ModelResponse(
                    parts=[
                        ToolCallPart(tool_name="a", args={"x": 1}, tool_call_id="t1"),
                        ToolCallPart(tool_name="b", args={"y": 2}, tool_call_id="t2"),
                    ],
                    model_name="m",
                    usage=RequestUsage(),
                ),
            ]
        )
        assert len(msgs[0].tool_calls) == 2


class TestConvertUsage:
    def test_run_usage(self) -> None:
        usage = RunUsage(
            input_tokens=100,
            output_tokens=50,
            cache_write_tokens=20,
            cache_read_tokens=10,
            requests=3,
        )
        model_usage = convert_usage(usage)
        assert model_usage.input_tokens == 100
        assert model_usage.output_tokens == 50
        assert model_usage.total_tokens == 150
        assert model_usage.input_tokens_cache_write == 20
        assert model_usage.input_tokens_cache_read == 10

    def test_request_usage(self) -> None:
        usage = RequestUsage(input_tokens=50, output_tokens=25)
        model_usage = convert_usage(usage)
        assert model_usage.input_tokens == 50
        assert model_usage.output_tokens == 25
        assert model_usage.total_tokens == 75

    def test_zero_cache_becomes_none(self) -> None:
        usage = RunUsage(input_tokens=10, output_tokens=5)
        model_usage = convert_usage(usage)
        assert model_usage.input_tokens_cache_write is None
        assert model_usage.input_tokens_cache_read is None
