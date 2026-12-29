# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 leading-space DSML tags, including partial streaming tag boundaries."""

from pydantic import JsonValue

from vllm.tool_parsers.deepseekv32_tool_parser import DeepSeekV32ToolParser, read_json
from vllm.tool_parsers.dsml_reader import Dialect


class DeepSeekV41ToolParser(DeepSeekV32ToolParser):
    dialect = Dialect(
        blocks=(" calls", " tool_calls", "tool_calls", " tool_call", "tool_call"),
        invoke=" invoke",
        parameter=" parameter",
        bare_invoke=True,
    )
    # The existing JSON-based required/named constraint is not V4.1 DSML.
    supports_required_and_named = False

    def _json_argument(self, text: str, types: list[str]) -> JsonValue:
        """V4.1 marks JSON itself, so the schema has no say. What is no JSON stays the
        words that the model wrote."""
        del types
        try:
            return read_json(text)
        except ValueError:
            return text
