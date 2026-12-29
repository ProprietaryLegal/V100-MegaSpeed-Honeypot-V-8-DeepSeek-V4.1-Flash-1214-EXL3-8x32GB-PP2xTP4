# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import json
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Literal

from pydantic import JsonValue

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.dsml_reader import (
    CallBroken,
    CallClosed,
    CallOpened,
    Dialect,
    DsmlReader,
    Event,
    Layout,
    Shape,
    Text,
    ValueClosed,
    ValueOpened,
    ValuePiece,
)
from vllm.tool_parsers.utils import (
    coerce_to_schema_type,
    extract_types_from_schema,
    find_tool_properties,
    find_tool_schema,
)

logger = init_logger(__name__)

# One encoder for all pieces of a stream: json.dumps would make a new one for each.
_to_json = json.JSONEncoder(ensure_ascii=False).encode

# What a JSON value can begin with, and the blanks that may stand before it.
_JSON_STARTS = frozenset('{["-0123456789tfn')
_JSON_BLANKS = " \t\n\r"

# Models sometimes put all the arguments into one parameter of this name.
_WRAPPERS = ("arguments", "input")


def read_json(text: str) -> JsonValue:
    """The JSON value that ``text`` is. ValueError if it is none.

    Python also reads and writes NaN and Infinity, which are no JSON and break clients.
    """
    try:
        value = json.loads(text)
        json.dumps(value, allow_nan=False)
    except RecursionError as error:
        raise ValueError("nested too deep") from error
    return value


def _is_json(text: str) -> bool:
    try:
        read_json(text)
    except ValueError:
        return False
    return True


class _Passing(Enum):
    """How a stream passes a value on."""

    WORDS = auto()
    """A string, piece by piece."""
    JSON_PIECES = auto()
    """The JSON text of an object or a list, piece by piece."""
    CONVERTED = auto()
    """At its end: numbers, and all whose type only the whole value shows."""
    WRAPPER = auto()
    """At the call's end: it may hold all the arguments in one."""


@dataclass
class _StreamedValue:
    name: str
    passing: _Passing
    named: bool = False
    """Its name has been sent."""
    json_begun: bool = False
    """More than blanks has come."""


@dataclass
class _StreamedCall:
    """The open call of a stream."""

    index: int
    name: str
    value: _StreamedValue | None = None
    wrapper: ValueClosed | None = None
    """A first value that may hold all the arguments. It waits for what follows."""
    readable: bool = True
    """What was sent of the arguments is JSON as far as it goes."""


class DeepSeekV32ToolParser(ToolParser):
    """
    example tool call content:
    <｜DSML｜function_calls>
    <｜DSML｜invoke name="get_weather">
    <｜DSML｜parameter name="location" string="true">杭州</｜DSML｜parameter>
    <｜DSML｜parameter name="date" string="true">2024-01-16</｜DSML｜parameter>
    </｜DSML｜invoke>
    <｜DSML｜invoke name="get_weather">
    <｜DSML｜parameter name="location" string="true">北京</｜DSML｜parameter>
    <｜DSML｜parameter name="date" string="true">2024-01-16</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜function_calls>
    """

    dialect: Dialect = Dialect(blocks=("function_calls",))

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)

        # Streaming state
        self.current_tool_index: int = 0
        self._reader = self._new_reader()
        self._call: _StreamedCall | None = None
        self._warned: set[Shape] = set()

        if not self.model_tokenizer:
            raise ValueError(
                "The model tokenizer must be passed to the ToolParser "
                "constructor during construction."
            )

        logger.debug(
            "vLLM Successfully import tool parser %s !", self.__class__.__name__
        )

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            # Ensure tool call tokens
            # (e.g. <｜DSML｜function_calls>, </｜DSML｜function_calls>)
            # are not skippedduring decoding.
            # Even though they are not marked as special tokens,
            # setting skip_special_tokens=False ensures proper handling in
            # transformers 5.x where decoding behavior may have changed.
            request.skip_special_tokens = False
        return request

    def _generate_tool_call_id(self) -> str:
        """Generate a unique tool call ID."""
        return f"call_{uuid.uuid4().hex[:24]}"

    def _new_reader(self) -> DsmlReader:
        return DsmlReader(
            self.dialect, lambda name: find_tool_schema(self.tools, name) is not None
        )

    def _finish(self, reader: DsmlReader) -> list[Event]:
        cut = self.finish_reason not in (None, "stop")
        return reader.finish(self._has_all_arguments, cut)

    def _get_param_config(self, function_name: str) -> dict[str, Any]:
        return find_tool_properties(self.tools, function_name)

    def _has_all_arguments(self, function_name: str, given: set[str]) -> bool:
        schema = find_tool_schema(self.tools, function_name)
        if schema is None or (schema.get("properties") and not given):
            return False
        return given.issuperset(schema.get("required") or ())

    def _json_argument(self, text: str, types: list[str]) -> JsonValue:
        """The value of a parameter that the model marked as JSON."""
        return coerce_to_schema_type(text, types)

    def _argument(self, function_name: str, given: ValueClosed) -> JsonValue:
        if given.string:
            return given.value
        known = self._get_param_config(function_name)
        types = extract_types_from_schema(known.get(given.name))
        if given.string is None and given.name in known:
            # The model did not say what the value is. The schema does.
            return coerce_to_schema_type(given.value, types)
        return self._json_argument(given.value, types)

    def _may_wrap(self, function_name: str, name: str) -> bool:
        """This parameter may hold all the arguments in one: the tool's schema says what
        the tool takes, and the name is not in it."""
        schema = find_tool_schema(self.tools, function_name) or {}
        return (
            name in _WRAPPERS
            and "properties" in schema
            and name not in self._get_param_config(function_name)
        )

    def _arguments(
        self, function_name: str, given: list[ValueClosed]
    ) -> dict[str, JsonValue]:
        """The arguments of a whole call, out of their wrapper if they are in one."""
        arguments = {one.name: self._argument(function_name, one) for one in given}
        if len(given) == 1 and self._may_wrap(function_name, given[0].name):
            inner = arguments[given[0].name]
            if isinstance(inner, str):
                with contextlib.suppress(ValueError):
                    inner = read_json(inner)
            known = self._get_param_config(function_name)
            if isinstance(inner, dict) and inner.keys() <= known.keys():
                return inner
        return arguments

    @staticmethod
    def _warn(shape: Shape | None, warned: set[Shape]) -> None:
        """Once for each shape in an answer, and never with its words: they may be a
        client's. Tags that a broken call leaves behind are no shape of their own."""
        if shape is None or shape in warned or (shape is Shape.STRAY_TAG and warned):
            return
        warned.add(shape)
        logger.warning("Tool-call markup that could not be read: %s.", shape.value)

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        """Extract tool calls from complete model output (non-streaming)."""
        reader = self._new_reader()
        events = iter(reader.feed(model_output) + self._finish(reader))
        warned: set[Shape] = set()
        content: list[str] = []
        tool_calls: list[ToolCall] = []
        for event in events:
            if isinstance(event, CallOpened):
                call = self._read_whole_call(event, events, warned)
                if isinstance(call, ToolCall):
                    tool_calls.append(call)
                else:
                    content.append(call)
            elif isinstance(event, Text):
                self._warn(event.shape, warned)
                content.append(event.raw)
        if not tool_calls:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        return ExtractedToolCallInformation(
            tools_called=True, tool_calls=tool_calls, content="".join(content) or None
        )

    def _read_whole_call(
        self, opened: CallOpened, events: Iterator[Event], warned: set[Shape]
    ) -> ToolCall | str:
        """The call that begins here, or all of its text if it breaks."""
        raw = [opened.raw]
        given: list[ValueClosed] = []
        for event in events:
            raw.append(event.raw)
            if isinstance(event, ValueClosed):
                given.append(event)
            elif isinstance(event, CallClosed):
                return ToolCall(
                    type="function",
                    function=FunctionCall(
                        name=opened.name,
                        arguments=_to_json(self._arguments(opened.name, given)),
                    ),
                )
            elif isinstance(event, CallBroken):
                self._warn(event.shape, warned)
                return "".join(raw)
        raise RuntimeError("The reader finished an answer with a call still open.")

    def _reset_streaming_state(self):
        """Reset all streaming state."""
        self.current_tool_index = 0
        self._reader = self._new_reader()
        self._call = None
        self._warned.clear()
        self.prev_tool_call_arr.clear()
        self.streamed_args_for_tool.clear()

    def _add_tool_call_delta(
        self,
        tool_call_deltas: dict[int, DeltaToolCall],
        index: int,
        *,
        call_id: str | None = None,
        call_type: Literal["function"] | None = None,
        name: str | None = None,
        arguments: str | None = None,
    ) -> None:
        if arguments:
            # Both say exactly what was sent: the chat route compares them at the end
            # and adds what is missing. Nothing is.
            self.streamed_args_for_tool[index] += arguments
            self.prev_tool_call_arr[index]["arguments"] = self.streamed_args_for_tool[
                index
            ]

        if index not in tool_call_deltas:
            tool_call_deltas[index] = DeltaToolCall(
                index=index,
                id=call_id,
                type=call_type,
                function=DeltaFunctionCall(name=name, arguments=arguments),
            )
            return

        delta = tool_call_deltas[index]
        if call_id is not None:
            delta.id = call_id
        if call_type is not None:
            delta.type = call_type
        if delta.function is None:
            delta.function = DeltaFunctionCall()
        if name is not None:
            delta.function.name = name
        if arguments is not None:
            delta.function.arguments = (delta.function.arguments or "") + arguments

    def _begin_streaming_tool_call(
        self,
        name: str,
        tool_call_deltas: dict[int, DeltaToolCall],
    ) -> None:
        index = self.current_tool_index
        self.current_tool_index += 1
        self._call = _StreamedCall(index, name)
        self.prev_tool_call_arr.append({"name": name, "arguments": ""})
        self.streamed_args_for_tool.append("")
        self._add_tool_call_delta(
            tool_call_deltas,
            index,
            call_id=self._generate_tool_call_id(),
            call_type="function",
            name=name,
            arguments="",
        )

    def _send_name(
        self,
        tool_call_deltas: dict[int, DeltaToolCall],
        index: int,
        key: str,
    ) -> None:
        prefix = "," if self.streamed_args_for_tool[index] else "{"
        self._add_tool_call_delta(
            tool_call_deltas,
            index,
            arguments=prefix + _to_json(key) + ":",
        )

    def _passing(self, call: _StreamedCall, opened: ValueOpened) -> _Passing:
        if not self.streamed_args_for_tool[call.index] and self._may_wrap(
            call.name, opened.name
        ):
            return _Passing.WRAPPER
        if opened.string:
            return _Passing.WORDS
        known = self._get_param_config(call.name)
        types = extract_types_from_schema(known.get(opened.name))
        if opened.string is None and opened.name in known and types == ["string"]:
            return _Passing.WORDS
        # Scalars and unions need the complete value so streaming and
        # non-streaming share the same coercion fallback behavior.
        if set(types).issubset({"object", "array"}):
            return _Passing.JSON_PIECES
        return _Passing.CONVERTED

    def _open_value(
        self,
        opened: ValueOpened,
        tool_call_deltas: dict[int, DeltaToolCall],
    ) -> None:
        assert self._call is not None
        call = self._call
        # Another parameter follows, so the first one was no wrapper.
        self._send_wrapper(tool_call_deltas, call)
        call.value = _StreamedValue(opened.name, self._passing(call, opened))
        if call.value.passing in (_Passing.WORDS, _Passing.JSON_PIECES):
            self._send_name(tool_call_deltas, call.index, opened.name)
            call.value.named = True
        if call.value.passing is _Passing.WORDS:
            self._add_tool_call_delta(tool_call_deltas, call.index, arguments='"')

    def _pass_piece(
        self,
        raw: str,
        tool_call_deltas: dict[int, DeltaToolCall],
    ) -> None:
        assert self._call is not None and self._call.value is not None
        value = self._call.value
        if value.passing is _Passing.WORDS:
            raw = _to_json(raw)[1:-1]
        elif value.passing is not _Passing.JSON_PIECES:
            return
        elif not value.json_begun and (words := raw.lstrip(_JSON_BLANKS)):
            value.json_begun = True
            if words[0] not in _JSON_STARTS:
                # This is no JSON. Only blanks of it go out, or have gone out before.
                value.passing = _Passing.CONVERTED
                raw = raw[: -len(words)]
        if raw:
            self._add_tool_call_delta(tool_call_deltas, self._call.index, arguments=raw)

    def _close_value(
        self,
        closed: ValueClosed,
        tool_call_deltas: dict[int, DeltaToolCall],
    ) -> None:
        assert self._call is not None and self._call.value is not None
        call, value = self._call, self._call.value
        call.value = None
        if value.passing is _Passing.WORDS:
            self._add_tool_call_delta(tool_call_deltas, call.index, arguments='"')
        elif value.passing is _Passing.WRAPPER:
            call.wrapper = closed
        elif value.passing is _Passing.CONVERTED or not value.json_begun:
            self._send_argument(
                tool_call_deltas,
                call.index,
                closed.name,
                self._argument(call.name, closed),
                named=value.named,
            )
        else:
            # An object's end has always been a piece of its own, even an empty one.
            self._add_tool_call_delta(tool_call_deltas, call.index, arguments="")
            if not _is_json(closed.value):
                self._warn(Shape.NOT_JSON, self._warned)
                call.readable = False

    def _send_argument(
        self,
        tool_call_deltas: dict[int, DeltaToolCall],
        index: int,
        key: str,
        value: JsonValue,
        *,
        named: bool = False,
    ) -> None:
        if not named:
            self._send_name(tool_call_deltas, index, key)
        self._add_tool_call_delta(tool_call_deltas, index, arguments=_to_json(value))

    def _send_wrapper(
        self,
        tool_call_deltas: dict[int, DeltaToolCall],
        call: _StreamedCall,
        *,
        alone: bool = False,
    ) -> None:
        """Send the value that was held as a possible wrapper. ``alone``: the call has
        ended and has no other parameter."""
        if call.wrapper is None:
            return
        held, call.wrapper = call.wrapper, None
        arguments = (
            self._arguments(call.name, [held])
            if alone
            else {held.name: self._argument(call.name, held)}
        )
        for key, argument in arguments.items():
            self._send_argument(tool_call_deltas, call.index, key, argument)

    def _close_streaming_tool_call(
        self,
        tool_call_deltas: dict[int, DeltaToolCall],
    ) -> None:
        assert self._call is not None
        call, self._call = self._call, None
        self._send_wrapper(tool_call_deltas, call, alone=True)
        if call.readable:
            suffix = "}" if self.streamed_args_for_tool[call.index] else "{}"
            self._add_tool_call_delta(tool_call_deltas, call.index, arguments=suffix)
        else:
            self._leave_unfinished(tool_call_deltas, call.index)

    def _break_streaming_tool_call(
        self,
        broken: CallBroken,
        tool_call_deltas: dict[int, DeltaToolCall],
    ) -> None:
        """The call's name has gone out and cannot be taken back. What the client has
        of its arguments stays recognizably unfinished, so that nobody runs it."""
        assert self._call is not None
        call, self._call = self._call, None
        self._warn(broken.shape, self._warned)
        self._send_wrapper(tool_call_deltas, call)
        value = call.value
        if (
            value is not None
            and broken.value is not None
            and value.passing in (_Passing.CONVERTED, _Passing.WRAPPER)
        ):
            # Held until now. The start of a string is no whole value of any kind.
            if not value.named:
                self._send_name(tool_call_deltas, call.index, value.name)
            self._add_tool_call_delta(
                tool_call_deltas,
                call.index,
                arguments=_to_json(broken.value)[:-1],
            )
        self._leave_unfinished(tool_call_deltas, call.index)

    def _leave_unfinished(
        self,
        tool_call_deltas: dict[int, DeltaToolCall],
        index: int,
    ) -> None:
        """Clients read empty arguments as ``{}``, and what was sent may happen to be
        whole JSON. An open brace at its end is neither."""
        sent = self.streamed_args_for_tool[index]
        if not sent or _is_json(sent):
            self._add_tool_call_delta(tool_call_deltas, index, arguments="{")

    def _delta(self, events: list[Event]) -> DeltaMessage | None:
        content_parts: list[str] = []
        tool_call_deltas: dict[int, DeltaToolCall] = {}
        for event in events:
            match event:
                case Text():
                    self._warn(event.shape, self._warned)
                    content_parts.append(event.raw)
                case CallOpened():
                    self._begin_streaming_tool_call(event.name, tool_call_deltas)
                case ValueOpened():
                    self._open_value(event, tool_call_deltas)
                case ValuePiece():
                    self._pass_piece(event.raw, tool_call_deltas)
                case ValueClosed():
                    self._close_value(event, tool_call_deltas)
                case CallClosed():
                    self._close_streaming_tool_call(tool_call_deltas)
                case CallBroken():
                    self._break_streaming_tool_call(event, tool_call_deltas)
                case Layout():
                    pass
        if not content_parts and not tool_call_deltas:
            return None
        return DeltaMessage(
            content="".join(content_parts) or None,
            tool_calls=list(tool_call_deltas.values()),
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],  # pylint: disable=unused-argument
        current_token_ids: Sequence[int],  # pylint: disable=unused-argument
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        """Extract tool calls from streaming model output.

        Buffers DSML markup while streaming tool-call metadata and argument
        JSON fragments as soon as they are complete enough to be valid deltas.
        """

        # First chunk of a new stream — reset state from prior request.
        if not previous_text:
            self._reset_streaming_state()

        delta = self._delta(self._reader.feed(delta_text))
        if delta is not None:
            return delta

        # Empty delta with token ids means EOS or closing tag; return
        # non-None so the serving framework can finalize finish_reason.
        if not delta_text and delta_token_ids and self.prev_tool_call_arr:
            return DeltaMessage(content="")

        return None

    def finish_streaming(self) -> DeltaMessage | None:
        return self._delta(self._finish(self._reader))
