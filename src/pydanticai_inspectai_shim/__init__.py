"""Shim between pydantic-ai and inspect-ai's .eval log format.

Converts pydantic-ai agent run results into inspect-ai EvalLog objects
that can be written as .eval files and viewed in Inspect's log viewer.
"""

from pydanticai_inspectai_shim._convert import (
    convert_messages,
    convert_usage,
    result_to_sample,
)
from pydanticai_inspectai_shim._log import (
    build_eval_log,
    build_eval_log_from_results,
    write_log,
)

__all__ = [
    "convert_messages",
    "convert_usage",
    "result_to_sample",
    "build_eval_log",
    "build_eval_log_from_results",
    "write_log",
]


def main() -> None:
    print("Hello from pydanticai-inspectai-shim!")
