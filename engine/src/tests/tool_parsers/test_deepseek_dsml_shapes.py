# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tool-call markup as the model really writes it: well formed, misspelled, cut.

Every answer goes through both ways the server has: whole, and as a stream through
``parse_delta``. What must come out is written by hand from the rule: a call whose
meaning is plain is delivered, every other character reaches the client as text, and a
call that breaks after its name has gone out stays unfinished.

Spellings from vllm-project/vllm#73873, #71698 and #77958.
"""

import json
import random
import time
from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import _WrappedParser
from vllm.tool_parsers import deepseekv32_tool_parser
from vllm.tool_parsers.deepseekv4_tool_parser import DeepSeekV4ToolParser
from vllm.tool_parsers.deepseekv32_tool_parser import DeepSeekV32ToolParser
from vllm.tool_parsers.deepseekv41_tool_parser import DeepSeekV41ToolParser
from vllm.tool_parsers.dsml_reader import DsmlReader

D = "｜DSML｜"
OPEN, CLOSE = f"<{D} calls>", f"</{D} calls>"
END, VALUE_END = f"</{D} invoke>", f"</{D} parameter>"

TOKENIZER = MagicMock()
TOKENIZER.get_vocab.return_value = {}


def _tool(name, properties, required=()):
    schema = {"type": "object", "properties": properties, "required": list(required)}
    return {"type": "function", "function": {"name": name, "parameters": schema}}


TEXT, NUMBER = {"type": "string"}, {"type": "number"}
NULLS = {"type": "object", "properties": None, "required": None}
REQUEST = ChatCompletionRequest(
    model="m",
    messages=[{"role": "user", "content": "go"}],
    tool_choice="auto",
    tools=[
        _tool("read", {"path": TEXT, "limit": {"type": "integer"}}, ["path"]),
        _tool("write", {"path": TEXT, "content": TEXT}, ["path", "content"]),
        _tool("submit", {}),
        {"type": "function", "function": {"name": "run", "parameters": None}},
        {"type": "function", "function": {"name": "loose", "parameters": NULLS}},
        _tool(
            "edit",
            {
                "ratio": NUMBER,
                "flag": {"type": "boolean"},
                "note": {"type": ["string", "null"]},
                "change": {"type": "object"},
                "lines": {"type": "array"},
            },
        ),
    ],
)


class Parser41(_WrappedParser):
    tool_parser_cls = DeepSeekV41ToolParser


class Parser4(_WrappedParser):
    tool_parser_cls = DeepSeekV4ToolParser


class Parser32(_WrappedParser):
    tool_parser_cls = DeepSeekV32ToolParser


def value(name, words, string="true"):
    attribute = f' string="{string}"' if string else ""
    return f'<{D} parameter name="{name}"{attribute}>{words}{VALUE_END}'


def invoke(name, *values, end=END):
    return "\n".join([f'<{D} invoke name="{name}">', *values, end])


def block(*calls, name=" calls"):
    return "\n".join([f"<{D}{name}>", *calls, f"</{D}{name}>"])


def whole(answer, parser=DeepSeekV41ToolParser, cut=False):
    reader = parser(TOKENIZER, REQUEST.tools)
    reader.finish_reason = "length" if cut else "stop"
    result = reader.extract_tool_calls(answer, REQUEST)
    assert result.tools_called == bool(result.tool_calls)
    calls = [(c.function.name, c.function.arguments) for c in result.tool_calls]
    return calls, result.content or ""


def deltas(pieces, parser=Parser41, cut=False):
    stream = parser(TOKENIZER, REQUEST.tools)
    ends = [None] * (len(pieces) - 1) + ["length" if cut else "stop"]
    for piece, end in zip(pieces, ends):
        yield stream.parse_delta(
            piece, [1], REQUEST, prompt_token_ids=[1], finish_reason=end
        )


def streamed(pieces, parser=Parser41, cut=False):
    calls, words = [], ""
    for delta in deltas(pieces, parser, cut):
        if delta is None:
            continue
        words += delta.content or ""
        for call in delta.tool_calls:
            if call.id is not None:
                assert call.index == len(calls) and call.function.name
                calls.append([call.function.name, ""])
            else:
                assert call.index == len(calls) - 1 and call.function.name is None
            calls[-1][1] += call.function.arguments or ""
    return [tuple(call) for call in calls], words


def cuts(answer):
    """In one piece, in single characters, and in two pieces at every place."""
    yield [answer]
    yield list(answer)
    for at in range(1, len(answer)):
        yield [answer[:at], answer[at:]]


def is_json(text):
    def refuse(constant):
        raise ValueError(constant)

    try:
        json.loads(text, parse_constant=refuse)
    except ValueError:
        return False
    return True


def loaded(calls):
    assert all(is_json(arguments) for _, arguments in calls), calls
    return [(name, json.loads(arguments)) for name, arguments in calls]


READ = invoke("read", value("path", "/a.txt"), value("limit", "20", "false"))
READ_ARGS = ("read", {"path": "/a.txt", "limit": 20})
OPEN_READ = invoke("read", value("path", "/a.txt"), end="").rstrip("\n")
EXAMPLE = block(invoke("x", value("p", "v")))
LONE_START = f'<{D} parameter name="p">'
STRAY = "a tag outside of a call"
ALONE = "a block without a call"
NO_CALL = "the start of a call without a parameter or an end"
EXAMPLE_TEXT = "an example of a call: quoted, or of a tool that was not offered"

# answer, its calls, its text, what the log says
PLAIN = {
    "words only": ("a < b, </div> and <｜D", [], "a < b, </div> and <｜D", None),
    "one call": (block(READ), [READ_ARGS], "", None),
    "words before": ("Look.\n\n" + block(READ), [READ_ARGS], "Look.\n\n", None),
    "two calls": (
        block(READ, invoke("submit")),
        [READ_ARGS, ("submit", {})],
        "",
        None,
    ),
    "two blocks": (
        block(READ) + "\n" + block(READ),
        [READ_ARGS, READ_ARGS],
        "\n",
        None,
    ),
    "words after": (block(READ) + "\n\nDone.", [READ_ARGS], "\n\nDone.", None),
    "other blanks": (
        block(READ).replace(">\n<", "> \n\n  <"),
        [READ_ARGS],
        "",
        None,
    ),
    "no blanks": (block(READ).replace(">\n<", "><"), [READ_ARGS], "", None),
    "an open quote before": ('see "`x\n' + block(READ), [READ_ARGS], 'see "`x\n', None),
    "a tool that was not offered": (
        block(invoke("other", value("a", "1", "false"))),
        [("other", {"a": 1})],
        "",
        None,
    ),
    **{
        f"block named {name!r}": (
            "Look." + block(READ, name=name),
            [READ_ARGS],
            "Look.",
            None,
        )
        for name in (" tool_calls", "tool_calls", " tool_call", "tool_call")
    },
    "block that ends under another name": (
        f"<{D} tool_calls>\n{READ}\n{CLOSE}",
        [READ_ARGS],
        "",
        None,
    ),
    "no opener": ("Look.\n" + READ + "\n" + CLOSE, [READ_ARGS], "Look.\n", None),
    "neither opener nor block end": (READ, [READ_ARGS], "", None),
    "no opener, two calls": (READ + "\n" + READ, [READ_ARGS, READ_ARGS], "", None),
    "no opener, no parameters": (invoke("submit"), [("submit", {})], "", None),
    **{
        f"no opener, {why}": (text, [], text, EXAMPLE_TEXT)
        for why, text in {
            "a tool that was not offered": invoke("other", value("a", "1")),
            "quoted in a fence": f"So:\n```\n{READ}\n```\nThat is all.",
            "quoted in a line": f"It is `{READ}`.",
        }.items()
    },
    "another opener, quoted in a fence": (
        f"So:\n```xml\n{block(READ, name='tool_calls')}\n```",
        [],
        f"So:\n```xml\n{block(READ, name='tool_calls')}\n```",
        EXAMPLE_TEXT,
    ),
    "another opener, quoted in a line that goes on": (
        f"It wrote `{block(READ, name='tool_calls')}` here.",
        [],
        f"It wrote `{block(READ, name='tool_calls')}` here.",
        EXAMPLE_TEXT,
    ),
    "no opener, two calls right behind quoted words": (
        f"I run `ls`{READ}\n{READ}",
        [READ_ARGS, READ_ARGS],
        "I run `ls`",
        None,
    ),
    "the right opener means a call, also in a fence": (
        f"```\n{block(READ)}\n```",
        [READ_ARGS],
        "```\n\n```",
        None,
    ),
    "a call, then one without an opener, quoted": (
        f"{block(READ)}\nSo it was `{READ}`.",
        [READ_ARGS],
        f"\nSo it was `{READ}`.",
        EXAMPLE_TEXT,
    ),
    "no opener, behind a fence that is closed": (
        f"```\nls\n```\n{READ}",
        [READ_ARGS],
        "```\nls\n```\n",
        None,
    ),
    "a call that closes itself": (
        f'<{D} calls>\n<{D} invoke name="submit"/>\n{READ}\n{CLOSE}',
        [("submit", {}), READ_ARGS],
        "",
        None,
    ),
    "a call that closes itself, with a blank": (
        f'Go. <{D} invoke name="submit" />',
        [("submit", {})],
        "Go. ",
        None,
    ),
    "call not closed, block closed": (
        f"{OPEN}\n{OPEN_READ}\n{CLOSE}\nDone.",
        [("read", {"path": "/a.txt"})],
        "\nDone.",
        None,
    ),
    "call without parameters not closed, block closed": (
        f'{OPEN}\n<{D} invoke name="submit">\n{CLOSE}',
        [("submit", {})],
        "",
        None,
    ),
    "call not closed, the next one opens": (
        block(OPEN_READ, READ),
        [("read", {"path": "/a.txt"}), READ_ARGS],
        "",
        None,
    ),
    "call and block not closed, the next block opens": (
        f"{OPEN}\n{OPEN_READ}\n{block(READ)}",
        [("read", {"path": "/a.txt"}), READ_ARGS],
        "",
        None,
    ),
    "answer ends behind the last value": (
        f"{OPEN}\n{OPEN_READ}",
        [("read", {"path": "/a.txt"})],
        "",
        None,
    ),
    "answer ends in the call's closing tag": (
        f"{OPEN}\n{OPEN_READ}\n</{D} inv",
        [("read", {"path": "/a.txt"})],
        "",
        None,
    ),
    "answer ends behind a call": (f"{OPEN}\n{READ}\n", [READ_ARGS], "", None),
    "answer ends in the block's closing tag": (
        f"{OPEN}\n{READ}\n</{D}",
        [READ_ARGS],
        "",
        None,
    ),
    "closing tags repeated": (
        f"{OPEN}\n{READ}{END}\n{VALUE_END}{CLOSE}{END}{CLOSE}",
        [READ_ARGS],
        "",
        None,
    ),
    "a value's closing tag repeated": (
        block(invoke("read", value("path", "/a.txt") + VALUE_END)),
        [("read", {"path": "/a.txt"})],
        "",
        None,
    ),
    "string= left out": (
        block(
            invoke("read", value("path", "12", None), value("limit", "20", None)),
            invoke(
                "edit",
                value("change", '{"a": [1]}', None),
                value("note", "null", None),
                value("flag", "true", None),
            ),
        ),
        [
            ("read", {"path": "12", "limit": 20}),
            ("edit", {"change": {"a": [1]}, "note": None, "flag": True}),
        ],
        "",
        None,
    ),
    "string= left out, name unknown": (
        block(invoke("read", value("depth", "3", None), value("why", "so", None))),
        [("read", {"depth": 3, "why": "so"})],
        "",
        None,
    ),
    "all arguments in one text": (
        block(invoke("read", value("arguments", '{"path": "/a.txt", "limit": 20}'))),
        [READ_ARGS],
        "",
        None,
    ),
    "all arguments in one object": (
        block(
            invoke("read", value("input", '{"path": "/a.txt", "limit": 20}', "false"))
        ),
        [READ_ARGS],
        "",
        None,
    ),
    "one text that is no wrapper": (
        block(invoke("read", value("arguments", '{"file": "/a.txt"}'))),
        [("read", {"arguments": '{"file": "/a.txt"}'})],
        "",
        None,
    ),
    "no arguments, in one object": (
        block(invoke("submit", value("arguments", "{}", "false"))),
        [("submit", {})],
        "",
        None,
    ),
    "a tool that does not say what it takes": (
        block(
            invoke("run", value("input", "{}")), invoke("other", value("input", "{}"))
        ),
        [("run", {"input": "{}"}), ("other", {"input": "{}"})],
        "",
        None,
    ),
    "a schema with nulls, answer ends behind the value": (
        f'{OPEN}\n<{D} invoke name="loose">\n{value("a", "1", "false")}',
        [("loose", {"a": 1})],
        "",
        None,
    ),
    "a wrapper given twice": (
        block(
            invoke(
                "read",
                value("arguments", '{"path": "/a"}'),
                value("arguments", '{"path": "/b"}'),
            )
        ),
        [("read", {"arguments": '{"path": "/b"}'})],
        "",
        None,
    ),
    "a wrapper beside another parameter": (
        block(invoke("read", value("arguments", '{"limit": 1}'), value("path", "/a"))),
        [("read", {"arguments": '{"limit": 1}', "path": "/a"})],
        "",
        None,
    ),
    "values that are no JSON": (
        block(
            invoke(
                "edit",
                value("ratio", "NaN", "false"),
                value("flag", "1e999", "false"),
                value("note", "-Infinity", "false"),
                value("change", "all of it", "false"),
                value("lines", "", "false"),
            )
        ),
        [
            (
                "edit",
                {
                    "ratio": "NaN",
                    "flag": "1e999",
                    "note": "-Infinity",
                    "change": "all of it",
                    "lines": "",
                },
            )
        ],
        "",
        None,
    ),
    "a tag that is only mentioned": (
        f"Use `{OPEN}` first.",
        [],
        f"Use `{OPEN}` first.",
        ALONE,
    ),
    "a mention, then a call": (
        f"Use `{OPEN}`:\n{block(READ)}",
        [READ_ARGS],
        f"Use `{OPEN}`:\n",
        ALONE,
    ),
    "a call that is only mentioned": (
        f'The tag <{D} invoke name="read"> opens it.',
        [],
        f'The tag <{D} invoke name="read"> opens it.',
        NO_CALL,
    ),
    "an empty block": (block(), [], block(), ALONE),
    "words before the first call of a block": (
        f"{OPEN}\nI read it.\n{READ}\n{CLOSE}",
        [READ_ARGS],
        f"{OPEN}\nI read it.\n",
        ALONE,
    ),
    "words before the first call of a block, a tool that was not offered": (
        f"{OPEN}\nI read it.\n{invoke('other', value('a', '1'))}\n{CLOSE}",
        [("other", {"a": "1"})],
        f"{OPEN}\nI read it.\n",
        ALONE,
    ),
    "words between two calls": (
        block(READ, "and", READ),
        [READ_ARGS, READ_ARGS],
        "\nand\n",
        None,
    ),
    "closing tags without a call": (
        f"Done.\n{END}\n{CLOSE}",
        [],
        f"Done.\n{END}\n{CLOSE}",
        STRAY,
    ),
    "closing tags behind words behind a call": (
        f"{block(READ)} So.{CLOSE}",
        [READ_ARGS],
        f" So.{CLOSE}",
        STRAY,
    ),
    "a value without a call": (
        value("path", "/a.txt") + f"\n{END}",
        [],
        value("path", "/a.txt") + f"\n{END}",
        STRAY,
    ),
    "a value without a call behind a call": (
        f"{OPEN}\n{READ}\n{value('path', 'x')}\n{END}\n{CLOSE}",
        [READ_ARGS],
        f"\n{value('path', 'x')}\n{END}\n{CLOSE}",
        STRAY,
    ),
    "a call without a name": (
        f"{OPEN}\n<{D} invoke>\n{END}\n{CLOSE}",
        [],
        f"{OPEN}\n<{D} invoke>\n{END}\n{CLOSE}",
        ALONE,
    ),
    "answer ends in a half opener": ("a <｜DSM", [], "a <｜DSM", None),
    "answer ends behind an opener": (f"a\n{OPEN}\n", [], f"a\n{OPEN}\n", ALONE),
    "answer ends in the start of a call": (
        f"a\n{OPEN}\n<{D} invoke na",
        [],
        f"a\n{OPEN}\n<{D} invoke na",
        ALONE,
    ),
    "answer ends in the start of the second call": (
        f"{OPEN}\n{READ}\n<{D} invoke na",
        [READ_ARGS],
        f"\n<{D} invoke na",
        "the answer ends inside a call",
    ),
    "a value with a whole example of our tags": (
        block(
            invoke("write", value("content", f"A\n{EXAMPLE}\nB"), value("path", "/a")),
            READ,
        ),
        [("write", {"content": f"A\n{EXAMPLE}\nB", "path": "/a"}), READ_ARGS],
        "",
        None,
    ),
    "a value with two examples": (
        block(
            invoke("write", value("path", "/a"), value("content", EXAMPLE + EXAMPLE))
        ),
        [("write", {"path": "/a", "content": EXAMPLE + EXAMPLE})],
        "",
        None,
    ),
    "a value with a start tag alone": (
        block(
            invoke(
                "write",
                value("content", f"grep {LONE_START}"),
                value("path", "/a"),
            ),
            READ,
        ),
        [
            ("write", {"content": f"grep {LONE_START}", "path": "/a"}),
            READ_ARGS,
        ],
        "",
        None,
    ),
    "a value with a start tag alone, words behind the call": (
        block(
            invoke("write", value("content", LONE_START), value("path", "/a"))
        )
        + "\nDone.",
        [("write", {"content": LONE_START, "path": "/a"})],
        "\nDone.",
        None,
    ),
    "a value with closing tags alone: no way to tell, the first one ends it": (
        block(invoke("read", value("path", f"a{VALUE_END}\n{END}\n{CLOSE} b"))),
        [("read", {"path": "a"})],
        f" b{VALUE_END}\n{END}\n{CLOSE}",
        STRAY,
    ),
}

CUT = "the answer ends inside a call"
BETWEEN = "words between the tags of a call"
NOT_JSON = "an object or a list that is no JSON"


@dataclass(frozen=True)
class Broken:
    """An answer: ``before``, the broken ``call``, ``after``. A stream sends the first
    and the last as text."""

    before: str
    call: str
    sent: tuple[str, str]
    """Name and arguments that a stream has sent when it shows."""
    after: str
    shape: str


BROKEN = {
    "cut in a value": Broken(
        "Look.\n",
        f"{OPEN}\n<{D} invoke name=\"write\">\n{value('path', '/a')}\n"
        f'<{D} parameter name="content" string="true">say "half',
        ("write", '{"path":"/a","content":"say \\"half'),
        "",
        CUT,
    ),
    "cut in a value's closing tag": Broken(
        "",
        f'{OPEN}\n<{D} invoke name="read">\n<{D} parameter name="path" '
        f'string="true">/a</{D} para',
        ("read", '{"path":"/a</｜DSML｜ para'),
        "",
        CUT,
    ),
    "cut in a number": Broken(
        "",
        f'{OPEN}\n{OPEN_READ}\n<{D} parameter name="limit" string="false">2',
        ("read", '{"path":"/a.txt","limit":"2'),
        "",
        CUT,
    ),
    "cut in an object that seems whole": Broken(
        "",
        f'{OPEN}\n<{D} invoke name="edit">\n'
        f'<{D} parameter name="change" string="false">{{"a": 1}}}}',
        ("edit", '{"change":{"a": 1}}{'),
        "",
        CUT,
    ),
    "cut in all arguments in one": Broken(
        "",
        f'{OPEN}\n<{D} invoke name="read">\n'
        f'<{D} parameter name="arguments" string="true">{{"path": "/a',
        ("read", '{"arguments":"{\\"path\\": \\"/a'),
        "",
        CUT,
    ),
    "cut behind the name": Broken(
        "", f'{OPEN}\n<{D} invoke name="read">\n', ("read", "{"), "", CUT
    ),
    "cut before a required argument": Broken(
        "",
        f"{OPEN}\n{invoke('write', value('path', '/a'), end='')}",
        ("write", '{"path":"/a"'),
        "",
        CUT,
    ),
    "cut in the next start tag": Broken(
        "",
        f"{OPEN}\n{OPEN_READ}\n",
        ("read", '{"path":"/a.txt"'),
        f"<{D} parameter na",
        CUT,
    ),
    "cut in an example": Broken(
        "",
        f"{OPEN}\n<{D} invoke name=\"write\">\n{value('path', '/a')}\n"
        f'<{D} parameter name="content" string="true">A\n{EXAMPLE}\nB',
        ("write", json.dumps({"path": "/a"})[:-1].replace(": ", ":")
         + ',"content":' + json.dumps(f"A\n{EXAMPLE}\nB", ensure_ascii=False)[:-1]),
        "",
        CUT,
    ),
    "words between the tags": Broken(
        "",
        f"{OPEN}\n{OPEN_READ}\n",
        ("read", '{"path":"/a.txt"'),
        f"oops\n{END}\n{CLOSE}",
        BETWEEN,
    ),
    "words behind the name": Broken(
        "",
        f'{OPEN}\n<{D} invoke name="read">\n',
        ("read", "{"),
        f"path is /a\n{END}\n{CLOSE}",
        BETWEEN,
    ),
    "one closing tag in a value": Broken(
        "",
        f'{OPEN}\n<{D} invoke name="read">\n{value("path", "a")}',
        ("read", '{"path":"a"'),
        f"b{VALUE_END}\n{END}\n{CLOSE}",
        BETWEEN,
    ),
    "one closing tag in a value that quotes a call": Broken(
        "",
        f'{OPEN}\n<{D} invoke name="write">\n{value("content", "a")}',
        ("write", '{"content":"a"'),
        f"b\n{block(READ)}\n{READ}{VALUE_END}\n{value('path', '/a')}\n{END}\n{CLOSE}",
        BETWEEN,
    ),
}  # fmt: skip


@pytest.fixture
def warnings(monkeypatch):
    lines = []
    monkeypatch.setattr(
        deepseekv32_tool_parser.logger,
        "warning",
        lambda line, *values: lines.append(line % values),
    )
    return lines


def _check_warning(warnings, shape):
    expected = [f"Tool-call markup that could not be read: {shape}."] if shape else []
    assert warnings == expected
    warnings.clear()


@pytest.mark.parametrize("shape", PLAIN)
def test_plain_meaning_is_the_same_whole_and_in_every_stream(shape, warnings):
    answer, calls, words, warning = PLAIN[shape]
    got, text = whole(answer)
    assert (loaded(got), text) == (calls, words)
    _check_warning(warnings, warning)
    for pieces in cuts(answer):
        got, text = streamed(pieces)
        assert (loaded(got), text) == (calls, words), pieces
        _check_warning(warnings, warning)


@pytest.mark.parametrize("shape", BROKEN)
def test_broken_call_is_text_whole_and_stays_unfinished_in_a_stream(shape, warnings):
    broken = BROKEN[shape]
    answer = broken.before + broken.call + broken.after
    assert not is_json(broken.sent[1])
    assert whole(answer) == ([], answer)
    _check_warning(warnings, broken.shape)
    for pieces in cuts(answer):
        assert streamed(pieces) == ([broken.sent], broken.before + broken.after)
        _check_warning(warnings, broken.shape)


def test_a_call_before_a_broken_one_is_delivered_and_nothing_behind_it():
    """What looks like a call behind it may be quoted in a value that goes on."""
    broken = BROKEN["words between the tags"]
    inner = broken.call.removeprefix(OPEN + "\n") + broken.after.removesuffix(CLOSE)
    answer = f"{OPEN}\n{READ}\n{inner}{READ}\n{CLOSE}"
    calls, words = whole(answer)
    assert loaded(calls) == [READ_ARGS]
    assert words == f"\n{inner}{READ}\n{CLOSE}"
    for pieces in cuts(answer):
        (first, second), words = streamed(pieces)
        assert (loaded([first]), second) == ([READ_ARGS], broken.sent)
        assert words == f"{broken.after.removesuffix(CLOSE)}{READ}\n{CLOSE}"


@pytest.mark.parametrize("end", ["", "\n"])
def test_a_limit_behind_a_value_does_not_complete_the_call(end):
    """The model may have had more to say: the optional ``limit`` of this call."""
    answer = f"{OPEN}\n{OPEN_READ}{end}"
    assert whole(answer, cut=True) == ([], answer)
    for pieces in cuts(answer):
        assert streamed(pieces, cut=True) == ([("read", '{"path":"/a.txt"')], "")


def test_a_limit_in_the_closing_tag_leaves_the_call_complete():
    answer = f"{OPEN}\n{OPEN_READ}\n</"
    expected = [("read", {"path": "/a.txt"})]
    calls, words = whole(answer, cut=True)
    assert (loaded(calls), words) == (expected, "")
    for pieces in cuts(answer):
        calls, words = streamed(pieces, cut=True)
        assert (loaded(calls), words) == (expected, "")


def test_a_limit_behind_a_call_leaves_the_call_complete():
    """Also if its value holds a lone start tag, and the limit falls in the next call."""
    first = invoke("write", value("content", LONE_START), value("path", "/a"))
    answer = f"{OPEN}\n{first}\n<{D} invoke na"
    expected = [("write", {"content": LONE_START, "path": "/a"})]
    calls, words = whole(answer, cut=True)
    assert (loaded(calls), words) == (expected, f"\n<{D} invoke na")
    for pieces in cuts(answer):
        calls, words = streamed(pieces, cut=True)
        assert (loaded(calls), words) == (expected, f"\n<{D} invoke na")


def test_a_limit_inside_a_value_with_an_example_ends_no_value():
    """The example's closing tags are the value's words, also right behind them."""
    answer = f"{OPEN}\n{invoke('write', value('path', '/a'), end='')}" + (
        f'<{D} parameter name="content" string="true">A\n{EXAMPLE}'
    )
    sent = '{"path":"/a","content":' + json.dumps(f"A\n{EXAMPLE}", ensure_ascii=False)
    assert whole(answer, cut=True) == ([], answer)
    for pieces in cuts(answer):
        assert streamed(pieces, cut=True) == ([("write", sent[:-1])], "")


@pytest.mark.parametrize("words", ["{'a': 1}", '{"a": NaN}', '{"a": 1} x', "[1, 2"])
def test_object_that_only_begins_like_json(words, warnings):
    """Whole, it can still be delivered as words. A stream has sent its beginning."""
    answer = block(invoke("edit", value("change", words, "false"), value("note", "n")))
    calls, text = whole(answer)
    assert loaded(calls) == [("edit", {"change": words, "note": "n"})]
    assert text == ""
    for pieces in cuts(answer):
        (call,), text = streamed(pieces)
        assert call == ("edit", '{"change":' + words + ',"note":"n"')
        assert not is_json(call[1]) and text == ""
        _check_warning(warnings, NOT_JSON)


def test_older_versions_need_their_own_block():
    """V3.2 and V4 use the same reader with other names, and no call without a block."""
    for dialect, parser, name in (
        (DeepSeekV32ToolParser, Parser32, "function_calls"),
        (DeepSeekV4ToolParser, Parser4, "tool_calls"),
    ):
        answer = block(READ, name=name).replace(f"{D} ", D)
        assert loaded(whole(answer, dialect)[0]) == [READ_ARGS]
        assert loaded(streamed(list(answer), parser)[0]) == [READ_ARGS]
        for other in ("other", "calls"):
            text = answer.replace(name, other)
            assert whole(text, dialect) == ([], text)
            assert streamed(list(text), parser) == ([], text)
        between = answer.replace(f"</{D}{name}>", f"and\n{READ}".replace(f"{D} ", D))
        assert loaded(whole(between, dialect)[0]) == [READ_ARGS, READ_ARGS]


# A normal call in the tokens of DeepSeek-V4.1's own tokenizer. A stream sends what is
# on the right with the last token of the row, and nothing with the ones before it. So
# did the parser before the reader was shared (the end of an object is an empty piece).
PARAMETER = ["<", D, " parameter", " name", '="']
STREAMED = [
    (["Look"], "Look"),
    ([".\n\n"], ".\n\n"),
    (["<", D, " calls", ">\n", "<", D, " invoke", " name", '="', "edit", '">\n'],
     ("edit", "")),
    ([*PARAMETER, "note", '"', " string", '="', "true", '">'], '{"note":"'),
    (["/"], "/"),
    (["a"], "a"),
    ([' "'], ' \\"'),
    (["é"], "é"),
    (["</", D, " parameter", ">\n"], '"'),
    ([*PARAMETER, "change", '"', " string", '="', "false", '">'], ',"change":'),
    (['{"'], '{"'),
    (["a"], "a"),
    (['":'], '":'),
    ([" "], " "),
    (["1"], "1"),
    (["}</"], "}"),
    ([D, " parameter", ">\n"], ""),
    ([*PARAMETER, "ratio", '"', " string", '="', "false", '">',
      "0", ".", "50", "</", D, " parameter", ">\n"], ',"ratio":0.5'),
    (["</", D, " invoke", ">\n"], "}"),
]  # fmt: skip


def test_normal_call_streams_token_by_token():
    tokens = [token for row, _ in STREAMED for token in row]
    tokens += ["</", D, " calls", ">", ""]
    sent = []
    for delta in deltas(tokens):
        if delta is None:
            sent.append(None)
        elif not delta.tool_calls:
            sent.append(delta.content)
        else:
            (call,) = delta.tool_calls
            assert delta.content is None and call.index == 0
            named = call.id is not None
            assert named == (call.function.name is not None)
            arguments = call.function.arguments
            sent.append((call.function.name, arguments) if named else arguments)
    expected = [x for row, last in STREAMED for x in [None] * (len(row) - 1) + [last]]
    # The last, empty token ends the answer. Its empty text lets the route close.
    assert sent == [*expected, None, None, None, None, ""]


def test_reader_gives_every_character_back():
    answers = [answer for answer, *_ in PLAIN.values()]
    answers += [b.before + b.call + b.after for b in BROKEN.values()]
    for answer in answers:
        for pieces in cuts(answer):
            reader = DsmlReader(DeepSeekV41ToolParser.dialect)
            events = [event for piece in pieces for event in reader.feed(piece)]
            events += reader.finish(lambda name, given: False)
            assert "".join(event.raw for event in events) == answer


ENDINGS = [
    "a < b", "x\n", "`<` ", "<｜DS", OPEN, OPEN + "\n", CLOSE, END, VALUE_END, READ,
    OPEN_READ, f'<{D} invoke name="read">', f'<{D} invoke name="submit"/>', "\n", " ",
    f'<{D} parameter name="path" string="true">', value("path", "/b"), "</div>",
    value("limit", "7", "false"), value("limit", "x", None), f"<{D} tool_calls>",
    f'<{D} parameter name="change" string="false">', "{", '{"a": 1}', "NaN", D, "<",
    f'<{D} invoke name="edit">', value("lines", "[1, 2]", "false"), '">', " calls>",
    "```\n", "`", "`" * 10,
    "</", value("arguments", '{"path": "/w"}'), value("input", "{}", "false"),
]  # fmt: skip


def _pieces(answer, rng, longest):
    at = 0
    while at < len(answer):
        size = rng.randint(1, longest)
        yield answer[at : at + size]
        at += size


def test_random_mixes_do_not_depend_on_the_cut(warnings):
    """Tags, halves of tags and words in any order: 4,000 answers. No cut changes what
    arrives, and a call is complete in a stream exactly if it is one in the whole
    answer. (The one exception has its own test: an object that only begins like
    JSON.)"""
    rng = random.Random(1228)
    complete_seen = broken_seen = exceptions = 0
    for _ in range(4000):
        answer = "".join(rng.choices(ENDINGS, k=rng.randint(1, 14)))
        warnings.clear()
        calls, words = streamed([answer])
        exception = any(NOT_JSON in line for line in warnings)
        for longest in (1, 3, 24):
            pieces = list(_pieces(answer, rng, longest))
            assert streamed(pieces) == (calls, words), pieces
        if exception:
            exceptions += 1
            continue
        complete = [call for call in calls if is_json(call[1])]
        whole_calls, whole_words = whole(answer)
        assert loaded(complete) == loaded(whole_calls), answer
        if len(complete) == len(calls):
            assert words == whole_words, answer
        complete_seen += len(complete)
        broken_seen += len(calls) - len(complete)
    assert complete_seen > 1000 and broken_seen > 500 and exceptions < 500


SPELLED = {
    "good": (block(READ), [READ_ARGS], ""),
    "good, other name": (block(READ, name="tool_call"), [READ_ARGS], ""),
    "good, not closed": (
        f"{OPEN}\n{OPEN_READ}\n{CLOSE}", [("read", {"path": "/a.txt"})], ""
    ),
    "good, closes itself": (f'<{D} invoke name="submit"/>', [("submit", {})], ""),
    "words": ("So, a < b.\n", [], "So, a < b.\n"),
    "mention": (f"`{OPEN}` opens.", [], f"`{OPEN}` opens."),
    "stray": (f"!{END}", [], f"!{END}"),
}  # fmt: skip


def test_random_rows_of_good_and_broken_calls_and_words():
    rng = random.Random(9)
    broken = BROKEN["words between the tags"]
    for _ in range(400):
        answer, calls, words, sent, sent_words = "", [], "", [], ""
        broke = False
        for name in rng.choices([*SPELLED, "broken"], k=rng.randint(1, 8)):
            if name == "broken":
                text = broken.call + broken.after
                answer += text + "\n"
                words += text + "\n"
                sent_words += (text if broke else broken.after) + "\n"
                sent += [] if broke else [broken.sent]
                broke = True
                continue
            text, new_calls, new_words = SPELLED[name]
            if broke:  # Nothing behind a broken call is read as a call.
                new_calls, new_words = [], text
            answer += text + "."
            calls += new_calls
            sent += new_calls
            words += new_words + "."
            sent_words += new_words + "."
        got, text = whole(answer)
        assert (loaded(got), text) == (calls, words)
        for longest in (1, 5, 40, 10**6):
            got, text = streamed(list(_pieces(answer, rng, longest)))
            got = [(n, json.loads(a) if is_json(a) else a) for n, a in got]
            assert (got, text) == (sent, sent_words)


@pytest.mark.parametrize(
    "answer",
    [
        block(invoke("write", value("path", "/a"), value("content", "line\n" * 32000))),
        block(invoke("edit", value("change", '{"a": "%s"}' % ("b" * 160000), "false"))),
        block(invoke("write", value("content", (EXAMPLE + "\n") * 900))),
        block(invoke("write", value("content", LONE_START + "x" * 160000))),
        f'{OPEN}\n<{D} invoke name="' + "x" * 160000,
        f'{OPEN}\n<{D} invoke name="read">\n<{D} parameter name="' + "x" * 160000,
        "a <" * 53000,
        OPEN * 13000,
        block(*[READ] * 900),
        OPEN + "\n" * 160000,
        f"{OPEN}\n{OPEN_READ}" + "\n" * 160000,
        f'{OPEN}\n<{D} invoke name="read"' + " " * 160000,
    ],
    ids=["text", "object", "examples", "start tag", "no name end",
         "no parameter name end", "half tags", "openers", "calls", "blanks in a block",
         "blanks in a call", "blanks in a tag"],
)  # fmt: skip
def test_long_answers_take_no_more_than_their_length(answer):
    """160,000 characters in pieces of four. A reader that starts over at every piece
    needs minutes. The bound leaves room for a busy machine."""
    begun = time.process_time()
    calls, words = streamed([answer[i : i + 4] for i in range(0, len(answer), 4)])
    whole_calls, whole_words = whole(answer)
    assert time.process_time() - begun < 10
    assert len(calls) + len(words) > 0
    if all(is_json(arguments) for _, arguments in calls):
        assert loaded(calls) == loaded(whole_calls) and words == whole_words
