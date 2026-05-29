"""End-to-end tests: build EvalLog from AgentRunResult and round-trip through .eval file."""

from __future__ import annotations

import tempfile
from pathlib import Path

from inspect_ai.log import read_eval_log
from pydantic_ai._agent_graph import GraphAgentState
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.run import AgentRunResult
from pydantic_ai.usage import RequestUsage, RunUsage

from pydanticai_inspectai_shim import (
    build_eval_log,
    build_eval_log_from_results,
    result_to_sample,
    write_log,
)


def _make_result(
    prompt: str = "What is 2+2?",
    answer: str = "4",
    model: str = "test-model",
) -> AgentRunResult[str]:
    """Create a minimal AgentRunResult for testing."""
    messages = [
        ModelRequest(parts=[UserPromptPart(content=prompt)]),
        ModelResponse(
            parts=[TextPart(content=answer)],
            model_name=model,
            usage=RequestUsage(input_tokens=20, output_tokens=5),
            finish_reason="stop",
        ),
    ]
    state = GraphAgentState()
    state.message_history = messages
    state.usage = RunUsage(input_tokens=20, output_tokens=5, requests=1)
    return AgentRunResult(output=answer, _state=state)


def _make_tool_result() -> AgentRunResult[str]:
    """Create an AgentRunResult that involves tool use."""
    messages = [
        ModelRequest(
            parts=[
                SystemPromptPart(content="You are a calculator."),
                UserPromptPart(content="What is 15 * 7?"),
            ],
        ),
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="multiply",
                    args={"a": 15, "b": 7},
                    tool_call_id="tc_1",
                ),
            ],
            model_name="test-model",
            usage=RequestUsage(input_tokens=30, output_tokens=15),
            finish_reason="tool_call",
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="multiply",
                    content=105,
                    tool_call_id="tc_1",
                ),
            ],
        ),
        ModelResponse(
            parts=[TextPart(content="15 * 7 = 105")],
            model_name="test-model",
            usage=RequestUsage(input_tokens=50, output_tokens=10),
            finish_reason="stop",
        ),
    ]
    state = GraphAgentState()
    state.message_history = messages
    state.usage = RunUsage(input_tokens=80, output_tokens=25, requests=2)
    return AgentRunResult(output="15 * 7 = 105", _state=state)


class TestResultToSample:
    def test_basic(self) -> None:
        result = _make_result()
        sample = result_to_sample(result, target="4")
        assert sample.id == 1
        assert sample.target == "4"
        assert sample.input == "What is 2+2?"
        assert len(sample.messages) == 2
        assert sample.output.model == "test-model"
        assert sample.output.completion == "4"

    def test_with_tool_use(self) -> None:
        result = _make_tool_result()
        sample = result_to_sample(result, target="105")
        # system + user + assistant(tool_call) + tool + assistant(text)
        assert len(sample.messages) == 5
        assert sample.messages[0].role == "system"
        assert sample.messages[2].role == "assistant"
        assert sample.messages[2].tool_calls is not None
        assert sample.messages[3].role == "tool"
        assert sample.messages[4].role == "assistant"

    def test_custom_input(self) -> None:
        result = _make_result()
        sample = result_to_sample(result, input="custom input", target="4")
        assert sample.input == "custom input"

    def test_custom_id(self) -> None:
        result = _make_result()
        sample = result_to_sample(result, sample_id="abc")
        assert sample.id == "abc"


class TestBuildEvalLog:
    def test_basic(self) -> None:
        result = _make_result()
        sample = result_to_sample(result, target="4")
        log = build_eval_log([sample], task="math")
        assert log.status == "success"
        assert log.eval.task == "math"
        assert log.eval.model == "test-model"
        assert len(log.samples) == 1
        assert log.results.total_samples == 1

    def test_multiple_samples(self) -> None:
        samples = [
            result_to_sample(_make_result(prompt=f"Q{i}"), sample_id=i)
            for i in range(3)
        ]
        log = build_eval_log(samples, task="multi")
        assert len(log.samples) == 3
        assert log.eval.dataset.samples == 3
        assert log.results.total_samples == 3

    def test_from_results(self) -> None:
        results = [_make_result(), _make_tool_result()]
        log = build_eval_log_from_results(
            results,
            task="mixed",
            inputs=["What is 2+2?", "What is 15 * 7?"],
            targets=["4", "105"],
        )
        assert len(log.samples) == 2


class TestWriteAndRead:
    def test_roundtrip_eval(self) -> None:
        result = _make_tool_result()
        sample = result_to_sample(result, target="105")
        log = build_eval_log([sample], task="calc")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.eval"
            write_log(log, path)
            assert path.exists()
            assert path.stat().st_size > 0

            loaded = read_eval_log(str(path))
            assert loaded.status == "success"
            assert loaded.eval.task == "calc"
            assert len(loaded.samples) == 1
            msgs = loaded.samples[0].messages
            assert any(m.role == "tool" for m in msgs)
            assert any(m.role == "assistant" and m.tool_calls for m in msgs)

    def test_roundtrip_json(self) -> None:
        result = _make_result()
        sample = result_to_sample(result)
        log = build_eval_log([sample])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.json"
            write_log(log, path)
            assert path.exists()

            loaded = read_eval_log(str(path))
            assert loaded.status == "success"
            assert len(loaded.samples) == 1
