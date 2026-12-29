# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's tool calls on the three routes: chat, /v1/messages, Responses.

The answers are what the model writes, well formed and not. Expected by hand: a call
that is delivered ends the turn as a tool call, a call that broke is never made
complete, and no word is missing, whole or streamed, however the stream is cut.
"""

import asyncio
import json
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.responses.context import SimpleContext
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.parser.parser_manager import ParserManager
from vllm.sampling_params import SamplingParams

D = "｜DSML｜"
OPEN, CLOSE = f"<{D} calls>\n", f"\n</{D} calls>"
END, VALUE_END = f"\n</{D} invoke>", f"</{D} parameter>"
START = f'<{D} invoke name="read">\n<{D} parameter name="path" string="true">'
READ = f"{START}/a{VALUE_END}{END}"
CALL = ("read", '{"path":"/a"}')
SUBMIT = f'<{D} invoke name="submit">{END}'

SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
    "required": ["path"],
}
END_THINKING = 11
TOKENIZER = MagicMock()
TOKENIZER.get_vocab.return_value = {"<think>": 10, "</think>": END_THINKING}
PARSER = ParserManager.get_parser("deepseek_v41", "deepseek_v4", True, "m")
THINKING = {"thinking": True}


@dataclass
class Turn:
    """What a client has of an answer at its end."""

    end: str | None = None
    parts: list[list[str]] = field(default_factory=list)
    """In their order: [kind, words] and ["call", arguments, name]."""

    def words(self, kind="text"):
        return "".join(part[1] for part in self.parts if part[0] == kind)

    def calls(self):
        return [(part[2], part[1]) for part in self.parts if part[0] == "call"]


def _ids(piece):
    """One token for the end of the thinking, one for what stands on each side."""
    before, tag, after = piece.partition("</think>")
    ids = [END_THINKING] if tag else []
    return [30] * bool(before) + ids + [30] * bool(after) or [1]


def _outputs(pieces, finish):
    for i, piece in enumerate(pieces):
        yield RequestOutput(
            request_id="r",
            prompt="x",
            prompt_token_ids=[1],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=piece,
                    token_ids=_ids(piece),
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=finish if i == len(pieces) - 1 else None,
                )
            ],
            finished=i == len(pieces) - 1,
        )


async def _generate(outputs):
    for output in outputs:
        yield output


def _collect(generator):
    async def collect():
        return [item async for item in generator]

    return asyncio.run(collect())


def _serving():
    """The chat route and /v1/messages, which is built on it."""
    serving = AnthropicServingMessages.__new__(AnthropicServingMessages)
    serving.use_harmony = False
    serving.enable_auto_tools = True
    serving.parser_cls = PARSER
    serving.tool_parser = PARSER.tool_parser_cls
    serving.response_role = "assistant"
    serving.tool_call_id_type = "random"
    serving.enable_force_include_usage = False
    serving.enable_log_outputs = False
    serving.enable_prompt_tokens_details = False
    serving.system_fingerprint = None
    serving.return_tokens_as_token_ids = False
    serving.stop_reason_map = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
    }
    return serving


def _run_chat(request, pieces, finish, thinking):
    """The chat route's answer: its lines if it streams."""
    serving = _serving()
    template = THINKING if thinking else {}
    metadata = RequestResponseMetadata(request_id="r")
    engine = _generate(_outputs(pieces, finish)), "r", "m", [], TOKENIZER, metadata
    if request.stream:
        return serving, serving.chat_completion_stream_generator(
            request, *engine, chat_template_kwargs=template
        )
    reasoning = PARSER.reasoning_parser_cls(TOKENIZER, chat_template_kwargs=template)
    return serving, serving.chat_completion_full_generator(request, *engine, reasoning)


def chat(pieces, finish="stop", stream=True, thinking=False, tools=True, choice="auto"):
    body = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
    if tools:
        body["tools"] = [
            {"type": "function", "function": {"name": "read", "parameters": SCHEMA}},
            {"type": "function", "function": {"name": "submit"}},
        ]
        named = {"type": "function", "function": {"name": "read"}}
        body["tool_choice"] = named if choice == "named" else choice
    request = ChatCompletionRequest(**body, stream=stream)
    _, answer = _run_chat(request, pieces, finish, thinking)
    turn = Turn()
    if not stream:
        (choice,) = asyncio.run(answer).choices
        message, turn.end = choice.message, choice.finish_reason
        turn.parts = [
            ["thinking", message.reasoning or ""],
            ["text", message.content or ""],
            *(
                ["call", c.function.arguments, c.function.name]
                for c in message.tool_calls
            ),
        ]
        return turn
    lines = _collect(answer)
    assert lines.pop() == "data: [DONE]\n\n"
    for line in lines:
        (choice,) = json.loads(line.removeprefix("data: "))["choices"]
        assert turn.end is None, "a piece behind the last one"
        turn.end, delta = choice["finish_reason"], choice["delta"]
        turn.parts.append(["thinking", delta.get("reasoning") or ""])
        calls = [part for part in turn.parts if part[0] == "call"]
        for call in delta.get("tool_calls", ()):
            if call.get("id"):
                assert call["index"] == len(calls)
                calls.append(["call", "", call["function"]["name"]])
                turn.parts.append(calls[-1])
            assert call["index"] == len(calls) - 1
            calls[-1][1] += call["function"].get("arguments") or ""
        turn.parts.append(["text", delta.get("content") or ""])
    return turn


def messages(
    pieces, finish="stop", stream=True, thinking=False, tools=True, choice="auto"
):
    body = {
        "model": "m",
        "max_tokens": 9,
        "messages": [{"role": "user", "content": "go"}],
    }
    if tools:
        empty = {"type": "object", "properties": {}}
        body["tools"] = [
            {"name": "read", "input_schema": SCHEMA},
            {"name": "submit", "input_schema": empty},
        ]
        if choice is not None:
            kind = {"auto": "auto", "required": "any", "named": "tool"}[choice]
            named = {"name": "read"} if choice == "named" else {}
            body["tool_choice"] = {"type": kind, **named}
    request = AnthropicServingMessages._convert_anthropic_to_openai_request(
        AnthropicMessagesRequest(**body, stream=stream)
    )
    serving, answer = _run_chat(request, pieces, finish, thinking)
    turn = Turn()
    if not stream:
        result = serving.messages_full_converter(asyncio.run(answer))
        turn.end = result.stop_reason
        for block in result.content:
            if block.type == "tool_use":
                compact = json.dumps(block.input, separators=(",", ":"))
                turn.parts.append(["call", compact, block.name])
            else:
                turn.parts.append([block.type, getattr(block, block.type)])
        return turn
    is_open = False
    for item in _collect(serving.message_stream_converter(answer)):
        event = item.split("data: ", 1)[1].strip()
        if event == "[DONE]":
            continue
        event = json.loads(event)
        kind = event["type"]
        if kind == "content_block_start":
            assert not is_open and event["index"] == len(turn.parts)
            block, is_open = event["content_block"], True
            if block["type"] == "tool_use":
                turn.parts.append(["call", "", block["name"]])
            else:
                turn.parts.append([block["type"], ""])
        elif kind == "content_block_delta":
            assert is_open and event["index"] == len(turn.parts) - 1
            delta = event["delta"]
            if delta["type"] != "signature_delta":
                key = delta["type"].removesuffix("_delta")
                key = "partial_json" if key == "input_json" else key
                turn.parts[-1][1] += delta[key]
        elif kind == "content_block_stop":
            is_open = False
        elif kind == "message_delta":
            turn.end = event["delta"]["stop_reason"]
        else:
            assert kind in ("message_start", "message_stop"), event
    return turn


def responses(
    pieces, finish="stop", stream=True, thinking=False, tools=True, choice="auto"
):
    offered = [
        {"type": "function", "name": "read", "parameters": SCHEMA},
        {"type": "function", "name": "submit", "parameters": {"type": "object"}},
    ]
    named = {"type": "function", "name": "read"}
    request = ResponsesRequest(
        input="go",
        stream=stream,
        tools=offered if tools else [],
        tool_choice=named if choice == "named" else choice or "auto",
    )
    serving = OpenAIServingResponses.__new__(OpenAIServingResponses)
    serving.parser = PARSER
    serving.enable_auto_tools = True
    serving.enable_log_outputs = False
    serving.tool_call_id_type = "random"
    serving.chat_template = None
    serving.chat_template_content_format = "auto"
    serving.chat_template_kwargs = THINKING if thinking else {}
    outputs = list(_outputs(pieces, finish))
    turn = Turn()
    if not stream:
        items = serving._make_response_output_items(
            request, outputs[0].outputs[0], TOKENIZER
        )
        for item in items:
            if item.type == "function_call":
                turn.parts.append(["call", item.arguments, item.name])
            else:
                kind = "text" if item.type == "message" else "thinking"
                turn.parts.append([kind, "".join(c.text for c in item.content)])
        return turn

    async def contexts():
        context = SimpleContext()
        for output in outputs:
            context.append_output(output)
            yield context

    events = serving._process_simple_streaming_events(
        request=request,
        sampling_params=SamplingParams(),
        result_generator=contexts(),
        context=SimpleContext(),
        model_name="m",
        tokenizer=TOKENIZER,
        request_metadata=RequestResponseMetadata(request_id="r"),
        created_time=0,
        _increment_sequence_number_and_return=lambda event: event,
    )
    for event in _collect(events):
        if event.type == "response.output_item.added":
            if event.item.type == "function_call":
                turn.parts.append(["call", "", event.item.name])
            else:
                kind = "text" if event.item.type == "message" else "thinking"
                turn.parts.append([kind, ""])
        elif event.type.endswith(".delta"):
            turn.parts[-1][1] += event.delta
        elif event.type.endswith((".arguments.done", "_text.done")):
            whole = event.arguments if "arguments" in event.type else event.text
            assert whole == turn.parts[-1][1]
    return turn


ROUTES = {
    "chat": (chat, {"tool_calls": "tool_calls", "stop": "stop", "length": "length"}),
    "messages": (
        messages,
        {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens"},
    ),
    # Its status is made from the engine's reason, behind the code that is tested here.
    "responses": (responses, dict.fromkeys(["tool_calls", "stop", "length"])),
}
each_route = pytest.mark.parametrize("route", ROUTES)


def cuts(answer):
    """In one piece, in single characters, and in two pieces at every place."""
    yield [answer]
    yield list(answer)
    for at in range(1, len(answer)):
        yield [answer[:at], answer[at:]]


def _same(calls):
    return [(name, json.loads(arguments)) for name, arguments in calls]


# answer, its calls, its words
DELIVERED = {
    "a call": (OPEN + READ + CLOSE, [CALL], ""),
    "words, then a call": ("Look.\n\n" + OPEN + READ + CLOSE, [CALL], "Look.\n\n"),
    "a misspelled opener": (f"<{D}tool_calls>\n{READ}\n</{D}tool_calls>", [CALL], ""),
    "no opener": ("Look. " + READ + CLOSE, [CALL], "Look. "),
    "a call that is not closed": (f"{OPEN}{START}/a{VALUE_END}{CLOSE}", [CALL], ""),
    "two calls, then words": (
        f"{OPEN}{READ}\n{SUBMIT}{CLOSE}\nDone.",
        [CALL, ("submit", "{}")],
        "\nDone.",
    ),
}


@each_route
@pytest.mark.parametrize("choice", ["auto", None, "required", "named"])
@pytest.mark.parametrize("answer", DELIVERED)
def test_delivered_call_ends_the_turn_as_a_tool_call(route, choice, answer):
    """Also with a forced choice: this parser reads its answer like any other."""
    run, ends = ROUTES[route]
    answer, calls, words = DELIVERED[answer]
    turns = [run([answer], stream=False, choice=choice)]
    turns += [run(pieces, choice=choice) for pieces in cuts(answer)]
    for turn in turns:
        assert _same(turn.calls()) == _same(calls)
        assert turn.words() == words
        assert turn.end == ends["tool_calls"]


# words before, the rest of the answer, what a stream has sent of the call, words after
BROKEN = {
    "cut in a value": ("Look.\n\n", f"{OPEN}{START}/a", '{"path":"/a', ""),
    "cut behind the name": ("", f'{OPEN}<{D} invoke name="read">', "{", ""),
    "words between the tags": (
        "",
        f"{OPEN}{START}/a{VALUE_END}",
        '{"path":"/a"',
        f"oops{END}{CLOSE}",
    ),
}


@each_route
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("answer", BROKEN)
def test_broken_call_is_never_completed_and_loses_nothing(route, finish, answer):
    run, ends = ROUTES[route]
    before, call, sent, after = BROKEN[answer]
    answer = before + call + after
    turn = run([answer], finish, stream=False)
    assert (turn.calls(), turn.words(), turn.end) == ([], answer, ends[finish])
    for pieces in cuts(answer):
        turn = run(pieces, finish)
        assert turn.calls() == [("read", sent)]
        assert turn.words() == before + after
        # The agent sees that its call broke and asks again. "stop" would end its turn.
        assert turn.end == ends["tool_calls" if finish == "stop" else "length"]


@each_route
@pytest.mark.parametrize("finish", ["length", "abort"])
def test_an_answer_stopped_behind_a_value_has_no_complete_call(route, finish):
    """The model had not ended the call: an optional argument may have been to come.
    If the model itself ends there, the call is all it wanted to say."""
    run, ends = ROUTES[route]
    answer = OPEN + START + "/a" + VALUE_END
    turn = run([answer], finish, stream=False)
    assert (turn.calls(), turn.words()) == ([], answer)
    for pieces in cuts(answer):
        turn = run(pieces, finish)
        assert (turn.calls(), turn.words()) == ([("read", '{"path":"/a"')], "")
        assert finish == "abort" or turn.end == ends[finish]
    for turn in [run([answer], stream=False), run(list(answer))]:
        assert (_same(turn.calls()), turn.words()) == (_same([CALL]), "")
        assert turn.end == ends["tool_calls"]


@each_route
def test_one_piece_with_the_end_of_a_call_words_and_the_next_calls(route):
    """Several tokens can come in one piece. Its parts keep their order."""
    run, ends = ROUTES[route]
    rest = f"a{VALUE_END}{END}{CLOSE}\nAgain.\n{OPEN}{READ}\n{SUBMIT}{CLOSE}"
    for pieces in ([OPEN + START + "/", rest], [OPEN + START + "/", rest, ""]):
        turn = run(pieces)
        assert turn.calls() == [CALL, CALL, ("submit", "{}")]
        assert (turn.words(), turn.end) == ("\nAgain.\n", ends["tool_calls"])
        if route != "chat":
            assert [part[0] for part in turn.parts] == ["call", "text", "call", "call"]


@each_route
@pytest.mark.parametrize("words", ["a < b", "a <", "a </", "<｜DSML｜", "Use `<｜DSM"])
def test_words_that_look_like_a_tag_arrive(route, words):
    run, ends = ROUTES[route]
    for turn in [run([words], stream=False), *map(run, cuts(words))]:
        assert (turn.calls(), turn.words(), turn.end) == ([], words, ends["stop"])


@each_route
def test_without_tools_all_of_it_is_text(route):
    run, ends = ROUTES[route]
    answer = f"So: {OPEN}{READ}{CLOSE}"
    for turn in [
        run([answer], stream=False, tools=False),
        *(run(pieces, tools=False) for pieces in cuts(answer)),
    ]:
        assert (turn.calls(), turn.words(), turn.end) == ([], answer, ends["stop"])


@each_route
def test_thinking_then_words_then_a_call(route):
    run, ends = ROUTES[route]
    answer = ["I", " look", "</think>", "Go.\n\n", OPEN, START, "/a", VALUE_END + END]
    whole = run(["".join(answer)], stream=False, thinking=True)
    streams = [
        answer,
        ["".join(answer)],
        ["I", " look</think>Go.\n\n" + OPEN + START, "/a" + VALUE_END + END],
        ["I look", "</think>", "".join(answer[3:])],
    ]
    for turn in [whole, *(run(pieces, thinking=True) for pieces in streams)]:
        assert _same(turn.calls()) == _same([CALL])
        assert turn.words("thinking") == "I look"
        assert (turn.words(), turn.end) == ("Go.\n\n", ends["tool_calls"])
