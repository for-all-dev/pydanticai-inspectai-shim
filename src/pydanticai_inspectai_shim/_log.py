"""Build and write inspect-ai EvalLog objects from pydantic-ai agent results."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalLog,
    EvalPlan,
    EvalResults,
    EvalSample,
    EvalSpec,
    EvalStats,
    write_eval_log,
)
from inspect_ai.model import ModelUsage
from pydantic_ai.run import AgentRunResult

from pydanticai_inspectai_shim._sample import result_to_sample

__all__ = ["build_eval_log", "build_eval_log_from_results", "write_log"]


def _aggregate_model_usage(samples: list[EvalSample]) -> dict[str, ModelUsage]:
    """Sum model usage across all samples."""
    totals: dict[str, ModelUsage] = {}
    for sample in samples:
        for model_name, usage in sample.model_usage.items():
            if model_name in totals:
                totals[model_name] = totals[model_name] + usage
            else:
                totals[model_name] = usage
    return totals


def build_eval_log(
    samples: list[EvalSample],
    *,
    task: str = "pydantic-ai-agent",
    model: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvalLog:
    """Build an inspect-ai EvalLog from a list of EvalSamples.

    Args:
        samples: The samples to include in the log.
        task: The task name for the eval spec.
        model: The model name. If None, inferred from the first sample.
        metadata: Optional metadata for the eval spec.

    Returns:
        A complete EvalLog ready to write.
    """
    if not samples:
        raise ValueError("At least one sample is required")

    # Infer model name from samples if not provided
    if model is None:
        model = samples[0].output.model or "unknown"

    now = datetime.now(tz=timezone.utc).isoformat()

    eval_spec = EvalSpec(
        created=now,
        task=task,
        task_id=f"{task}_0",
        dataset=EvalDataset(
            name="pydantic-ai-runs",
            samples=len(samples),
        ),
        model=model,
        config=EvalConfig(),
        metadata=metadata,
    )

    stats = EvalStats(
        started_at=now,
        completed_at=now,
        model_usage=_aggregate_model_usage(samples),
    )

    results = EvalResults(
        total_samples=len(samples),
        completed_samples=len(samples),
    )

    return EvalLog(
        status="success",
        eval=eval_spec,
        plan=EvalPlan(name="pydantic-ai"),
        results=results,
        stats=stats,
        samples=samples,
    )


def build_eval_log_from_results(
    results: list[AgentRunResult[Any]],
    *,
    task: str = "pydantic-ai-agent",
    model: str | None = None,
    inputs: list[str] | None = None,
    targets: list[str | list[str]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvalLog:
    """Build an EvalLog directly from pydantic-ai AgentRunResults.

    This is a convenience function that converts results to samples and
    builds the log in one step.

    Args:
        results: List of pydantic-ai agent run results.
        task: The task name for the eval spec.
        model: The model name. If None, inferred from the results.
        inputs: Optional list of input prompts (one per result).
        targets: Optional list of targets (one per result).
        metadata: Optional metadata for the eval spec.

    Returns:
        A complete EvalLog ready to write.
    """
    samples: list[EvalSample] = []
    for i, result in enumerate(results):
        sample_input = inputs[i] if inputs and i < len(inputs) else None
        sample_target = targets[i] if targets and i < len(targets) else ""
        samples.append(
            result_to_sample(
                result,
                sample_id=i + 1,
                input=sample_input,
                target=sample_target,
            )
        )

    return build_eval_log(samples, task=task, model=model, metadata=metadata)


def write_log(
    log: EvalLog,
    path: str | Path,
) -> None:
    """Write an EvalLog to a file.

    Args:
        log: The EvalLog to write.
        path: Path to write to. Use .eval extension for compressed format,
              .json for plain JSON.
    """
    write_eval_log(log, str(path))
