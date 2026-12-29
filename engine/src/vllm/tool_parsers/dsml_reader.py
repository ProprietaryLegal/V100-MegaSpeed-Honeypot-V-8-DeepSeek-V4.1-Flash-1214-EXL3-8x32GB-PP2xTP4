# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reads DeepSeek's DSML tool-call markup, in whole answers and in streams.

The reader cuts an answer into events. Each event holds the characters it was read
from (``raw``), and the ``raw`` of all events together is the answer again. So nothing
is lost: what is no call leaves as text. Models do not always write the markup as they
were taught; where the meaning is plain, the call is read all the same.

From vllm-project/vllm: other names of the block (#73873), a call that closes itself
(#77958), a block's end that also ends an open call (#71698).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import TypeAlias

import regex as re

from vllm.tool_parsers.utils import partial_tag_overlap

_OPEN = "<｜DSML｜"
_CLOSE = "</｜DSML｜"
_FENCE = re.compile("(?<!`)```")
_INLINE = re.compile("(?<!`)`{1,2}(?!`)")

# No tag is longer. What may still become one is held back and read again with every
# piece, so a quote that is never closed must not hold the rest of the answer.
_LONGEST_TAG = 1024


@dataclass(frozen=True)
class Dialect:
    """How one version of the model names its tags."""

    blocks: tuple[str, ...]
    """Names of the tag around all calls of an answer. The first is the right one."""
    invoke: str = "invoke"
    parameter: str = "parameter"
    bare_invoke: bool = False
    """A call outside of a block counts too, if the request offers its tool and it is
    not quoted."""


class Shape(Enum):
    """Markup that could not be read as a call. The log names it, never the words."""

    BLOCK_ALONE = "a block without a call"
    INVOKE_ALONE = "the start of a call without a parameter or an end"
    EXAMPLE = "an example of a call: quoted, or of a tool that was not offered"
    STRAY_TAG = "a tag outside of a call"
    WORDS_IN_CALL = "words between the tags of a call"
    CUT = "the answer ends inside a call"
    NOT_JSON = "an object or a list that is no JSON"


@dataclass(frozen=True, slots=True)
class Text:
    """Words for the client. ``shape``: they hold markup that is no call."""

    raw: str
    shape: Shape | None = None


@dataclass(frozen=True, slots=True)
class Layout:
    """Tags and blanks of a call that say nothing of their own."""

    raw: str


@dataclass(frozen=True, slots=True)
class CallOpened:
    raw: str
    name: str


@dataclass(frozen=True, slots=True)
class ValueOpened:
    raw: str
    name: str
    string: bool | None
    """The tag's ``string`` attribute, None if the model left it out."""


@dataclass(frozen=True, slots=True)
class ValuePiece:
    raw: str


@dataclass(frozen=True, slots=True)
class ValueClosed:
    raw: str
    name: str
    string: bool | None
    value: str
    """All of the value: its pieces, joined."""


@dataclass(frozen=True, slots=True)
class CallClosed:
    raw: str


@dataclass(frozen=True, slots=True)
class CallBroken:
    """The open call will never be complete. What follows is text."""

    shape: Shape
    value: str | None
    """What there is of the value it broke in, None between two values."""
    raw: str = ""


Event: TypeAlias = (
    Text
    | Layout
    | CallOpened
    | ValueOpened
    | ValuePiece
    | ValueClosed
    | CallClosed
    | CallBroken
)


@dataclass
class _InText:
    """Outside of calls."""

    tail: str = ""
    """The last characters sent, to notice a closing tag that comes in two pieces."""


@dataclass
class _InBlock:
    """A block was opened. It is one if a call follows."""

    raw: str


@dataclass
class _InBareInvoke:
    """A call was opened outside of a block. It is one if a parameter or its end
    follows."""

    raw: str
    name: str


@dataclass
class _InCall:
    """Between the parameters of a call."""

    name: str
    given: set[str] = field(default_factory=set)


@dataclass
class _InValue:
    call: _InCall
    name: str
    string: bool | None
    sent: list[str] = field(default_factory=list)
    examples: int = 0
    """Parameters that the value itself opens (a file about these tags) and that still
    want their closing tag."""
    doubtful: bool = False
    """The buffer starts with a closing tag that is an example's if the examples pair
    up, and the value's own if they do not. It is held until that is known."""
    since: int = 0
    """While in doubt: where the text behind the last closing tag begins."""
    searched: int = 0
    """While in doubt: how far that text has been searched for the next one."""


@dataclass
class _BetweenCalls:
    """A call has ended, its block has not."""

    raw: str = ""


@dataclass
class _AfterBlock:
    """A block has ended. Closing tags that are repeated here still belong to it."""


@dataclass
class _AfterBreak:
    """A call broke between its tags. Its last value may go on here: one that holds our
    closing tag seems to end early, and may also quote a call. All is text."""


_State: TypeAlias = (
    _InText
    | _InBlock
    | _InBareInvoke
    | _InCall
    | _InValue
    | _BetweenCalls
    | _AfterBlock
    | _AfterBreak
)


@dataclass(frozen=True)
class _Tags:
    """The tags that may come next, by the place in the answer."""

    opener: str
    block: re.Pattern[str]
    block_or_invoke: re.Pattern[str]
    invoke: re.Pattern[str]
    in_call: re.Pattern[str]
    between_calls: re.Pattern[str]
    closing: re.Pattern[str]
    parameter: re.Pattern[str]
    parameter_end: str
    call_ends: tuple[str, ...]


@lru_cache
def _tags(dialect: Dialect) -> _Tags:
    names = "|".join(re.escape(name) for name in dialect.blocks)
    invoke, parameter = re.escape(dialect.invoke), re.escape(dialect.parameter)
    # A name has no line break: behind an open quote it would swallow the next tag.
    any_invoke = rf'{_OPEN}{invoke}\s+name="[^"\n]+"\s*/?>'
    block = rf"(?P<block>{_OPEN}(?:{names})>)"
    opened = rf'(?P<invoke>{_OPEN}{invoke}\s+name="(?P<name>[^"\n]+)"\s*(?P<ends>/?)>)'
    given = (
        rf'(?P<parameter>{_OPEN}{parameter}\s+name="(?P<name>[^"\n]+)"'
        rf'(?:\s+string="(?P<string>true|false)")?\s*>)'
    )
    closing = (
        rf"(?P<parameter_end>{_CLOSE}{parameter}>)"
        rf"|(?P<invoke_end>{_CLOSE}{invoke}>)"
        rf"|(?P<block_end>{_CLOSE}(?:{names})>)"
    )
    return _Tags(
        opener=f"{_OPEN}{dialect.blocks[0]}>",
        block=re.compile(block),
        block_or_invoke=re.compile(f"{block}|{opened}"),
        invoke=re.compile(opened),
        # The next call or block ends an open call without being read here.
        in_call=re.compile(
            f"{given}|{closing}|(?P<next>(?={_OPEN}(?:{names})>|{any_invoke}))"
        ),
        between_calls=re.compile(f"{opened}|{block}|{closing}"),
        closing=re.compile(closing),
        parameter=re.compile(given),
        parameter_end=f"{_CLOSE}{dialect.parameter}>",
        call_ends=tuple(
            f"{_CLOSE}{name}>" for name in (dialect.invoke, *dialect.blocks)
        ),
    )


class DsmlReader:
    """One answer, from its first character (``feed``) to its last (``finish``).
    ``is_offered``: the request offers a tool of this name."""

    def __init__(
        self, dialect: Dialect, is_offered: Callable[[str], bool] = lambda name: True
    ) -> None:
        self._tags = _tags(dialect)
        self._is_offered = is_offered
        self._bare_invoke = dialect.bare_invoke
        # A block that could not be read as one still says that calls are meant, until
        # one ends.
        self._block_open = False
        self._fences = 0
        self._inline = 0
        self._state: _State = _InText()
        self._buffer = ""
        self._at = 0

    def feed(self, piece: str) -> list[Event]:
        self._buffer = self._buffer[self._at :] + piece
        self._at = 0
        events: list[Event] = []
        self._read(events)
        return events

    def finish(
        self, is_complete: Callable[[str, set[str]], bool], cut: bool = False
    ) -> list[Event]:
        """The answer has ended. ``is_complete``: these arguments are all that the
        function needs, so a call that lacks only its closing tags is a call.
        ``cut``: a limit ended the answer, not the model. Then more arguments may have
        been to come, unless the call's closing tag has begun."""
        events: list[Event] = []
        while (
            isinstance(state := self._state, _InValue)
            and state.doubtful
            and self._call_has_ended(state, cut)
        ):
            # The examples did not pair up: the first closing tag was the value's own.
            self._end_value(state, self._at, events)
            self._read(events)
        rest = self._take(len(self._buffer))
        # The rest is at most the beginning of a tag that is allowed in this state.
        closing = not rest or rest.startswith("</")
        match state:
            case _InText():
                shape = Shape.STRAY_TAG if _OPEN in rest else None
                self._append_text(rest, shape, events)
            case _InBlock():
                self._append_text(state.raw + rest, Shape.BLOCK_ALONE, events)
            case _InBareInvoke():
                self._append_text(state.raw + rest, Shape.INVOKE_ALONE, events)
            case _InCall() if (
                closing and (rest or not cut) and is_complete(state.name, state.given)
            ):
                events.append(CallClosed(rest))
            case _InCall():
                events.append(CallBroken(Shape.CUT, None))
                self._append_text(rest, None, events)
            case _InValue():
                if rest:
                    state.sent.append(rest)
                    events.append(ValuePiece(rest))
                events.append(CallBroken(Shape.CUT, "".join(state.sent)))
            case _BetweenCalls() if closing:
                events.append(Layout(state.raw + rest))
            case _BetweenCalls():
                self._append_text(state.raw + rest, Shape.CUT, events)
            case _AfterBlock() if closing:
                events.append(Layout(rest))
            case _AfterBlock() | _AfterBreak():
                self._append_text(rest, None, events)
        self._state = _InText()
        return events

    def _call_has_ended(self, state: _InValue, cut: bool) -> bool:
        """The open value is in doubt, but the end of its call is there: the answer ends
        with it, or closes more calls than the value quotes."""
        rest = self._buffer[self._at :]
        if not cut and rest.rstrip().endswith(self._tags.call_ends):
            return True
        quoted = "".join(state.sent) + rest
        invoke_end = self._tags.call_ends[0]
        return rest.count(invoke_end) > len(self._tags.invoke.findall(quoted))

    def _read(self, events: list[Event]) -> None:
        """Read on until more characters are needed."""
        reading = True
        while reading:
            state = self._state
            match state:
                case _InText():
                    reading = self._read_text(state, events)
                case _InBlock():
                    reading = self._read_block(state, events)
                case _InBareInvoke():
                    reading = self._read_bare_invoke(state, events)
                case _InCall():
                    reading = self._read_call(state, events)
                case _InValue():
                    reading = self._read_value(state, events)
                case _BetweenCalls():
                    reading = self._read_between_calls(state, events)
                case _AfterBlock():
                    reading = self._read_after_block(events)
                case _AfterBreak():
                    self._append_text(self._take(len(self._buffer)), None, events)
                    reading = False

    # Each of these reads one step in its state and says whether the next can follow.

    def _read_text(self, state: _InText, events: list[Event]) -> bool:
        found = self._buffer.find(_OPEN, self._at)
        end = found if found >= 0 else self._end_without(_OPEN)
        text = self._take(end)
        seen = state.tail + text
        if "`" in text or self._inline:
            self._count_backticks(state.tail, seen)
        state.tail = seen[-(len(_CLOSE) - 1) :]
        shape = Shape.STRAY_TAG if _CLOSE in seen else None
        self._append_text(text, shape, events)
        if found < 0:
            return False
        tags = self._tags
        bare_invoke = self._bare_invoke or self._block_open
        tag = self._match(tags.block_or_invoke if bare_invoke else tags.block)
        if tag is None:
            self._append_text(self._take(found + len(_OPEN)), Shape.STRAY_TAG, events)
            return True
        if tag.partial:
            return False
        raw = self._take(tag.end())
        # The right opener always means a call. What only resembles one may be quoted.
        quoted = self._fences % 2 == 1 or self._inline % 2 == 1
        if tag.lastgroup == "block":
            is_meant = raw == tags.opener or not quoted
        else:
            is_meant = self._block_open or (
                self._is_offered(tag["name"]) and not quoted
            )
        if not is_meant:
            self._append_text(raw, Shape.EXAMPLE, events)
        elif tag.lastgroup == "block":
            self._block_open = True
            self._state = _InBlock(raw)
        elif tag["ends"]:
            self._open_call(raw, tag, events)
        else:
            self._state = _InBareInvoke(raw, tag["name"])
        return True

    def _count_backticks(self, tail: str, seen: str) -> None:
        """``seen`` is ``tail``, which was counted before, and what has come since.
        Inline code goes on over a line's end, but not past an empty line or a fence."""
        self._fences += len(_FENCE.findall(seen)) - len(_FENCE.findall(tail))
        start = max(seen.rfind("\n\n"), seen.rfind("```"))
        if start >= 0:
            self._inline = len(_INLINE.findall(seen, start))
        else:
            self._inline += len(_INLINE.findall(seen)) - len(_INLINE.findall(tail))

    def _read_block(self, state: _InBlock, events: list[Event]) -> bool:
        state.raw += self._take_blanks()
        if self._at == len(self._buffer):
            return False
        tag = self._match(self._tags.invoke)
        if tag is None:
            self._append_text(state.raw, Shape.BLOCK_ALONE, events)
            self._state = _InText()
            return True
        if tag.partial:
            return False
        self._open_call(state.raw + self._take(tag.end()), tag, events)
        return True

    def _read_bare_invoke(self, state: _InBareInvoke, events: list[Event]) -> bool:
        state.raw += self._take_blanks()
        if self._at == len(self._buffer):
            return False
        tag = self._match(self._tags.in_call)
        if tag is not None and tag.partial:
            return False
        if tag is None or tag.lastgroup in ("parameter_end", "next"):
            self._append_text(state.raw, Shape.INVOKE_ALONE, events)
            self._state = _InText()
        else:
            events.append(CallOpened(state.raw, state.name))
            self._state = _InCall(state.name)
        return True

    def _read_call(self, state: _InCall, events: list[Event]) -> bool:
        if blanks := self._take_blanks():
            events.append(Layout(blanks))
        if self._at == len(self._buffer):
            return False
        tag = self._match(self._tags.in_call)
        if tag is None:
            events.append(CallBroken(Shape.WORDS_IN_CALL, None))
            self._state = _AfterBreak()
            return True
        if tag.partial:
            return False
        raw = self._take(tag.end())
        if tag.lastgroup == "parameter":
            name = tag["name"]
            string = None if tag["string"] is None else tag["string"] == "true"
            events.append(ValueOpened(raw, name, string))
            state.given.add(name)
            self._state = _InValue(state, name, string)
        elif tag.lastgroup == "parameter_end":
            events.append(Layout(raw))
        else:
            events.append(CallClosed(raw))
            self._end_call(tag)
        return True

    def _read_value(self, state: _InValue, events: list[Event]) -> bool:
        tag = self._tags.parameter_end
        found = self._buffer.find(tag, self._at + state.searched)
        if found < 0:
            if state.doubtful:
                state.searched = max(
                    state.searched, len(self._buffer) - self._at - len(tag) + 1
                )
            else:
                self._send_value(state, self._end_without(tag), events)
            return False
        words = self._buffer[self._at + state.since : found]
        if not state.doubtful:
            words = "".join(state.sent) + words
        if _OPEN in words:
            state.examples += len(self._tags.parameter.findall(words))
        if not state.examples:
            self._end_value(state, found, events)
            return True
        state.examples -= 1
        if not state.doubtful:
            self._send_value(state, found, events)
            state.doubtful = True
        state.since = state.searched = found + len(tag) - self._at
        return True

    def _read_between_calls(self, state: _BetweenCalls, events: list[Event]) -> bool:
        state.raw += self._take_blanks()
        if self._at == len(self._buffer):
            return False
        tag = self._match(self._tags.between_calls)
        if tag is None:
            self._append_text(state.raw, None, events)
            self._state = _InText()
            return True
        if tag.partial:
            return False
        raw = state.raw + self._take(tag.end())
        if tag.lastgroup == "invoke":
            self._open_call(raw, tag, events)
        elif tag.lastgroup == "block":
            self._block_open = True
            self._state = _InBlock(raw)
        else:
            events.append(Layout(raw))
            self._end_call(tag)
        return True

    def _read_after_block(self, events: list[Event]) -> bool:
        self._append_text(self._take_blanks(), None, events)
        if self._at == len(self._buffer):
            return False
        tag = self._match(self._tags.closing)
        if tag is None:
            self._state = _InText()
            return True
        if tag.partial:
            return False
        events.append(Layout(self._take(tag.end())))
        return True

    def _open_call(self, raw: str, tag: re.Match[str], events: list[Event]) -> None:
        self._inline = 0
        events.append(CallOpened(raw, tag["name"]))
        if tag["ends"]:
            events.append(CallClosed(""))
            self._state = _BetweenCalls()
        else:
            self._state = _InCall(tag["name"])

    def _end_call(self, tag: re.Match[str]) -> None:
        """A call has ended with this tag, or its block has too."""
        if tag.lastgroup == "block_end":
            self._block_open = False
            self._state = _AfterBlock()
        else:
            self._state = _BetweenCalls()

    def _send_value(self, state: _InValue, end: int, events: list[Event]) -> None:
        if piece := self._take(end):
            state.sent.append(piece)
            events.append(ValuePiece(piece))

    def _end_value(self, state: _InValue, found: int, events: list[Event]) -> None:
        """The value ends at its closing tag, which starts at ``found``."""
        self._send_value(state, found, events)
        raw = self._take(found + len(self._tags.parameter_end))
        value = "".join(state.sent)
        events.append(ValueClosed(raw, state.name, state.string, value))
        self._state = state.call

    @staticmethod
    def _append_text(raw: str, shape: Shape | None, events: list[Event]) -> None:
        if raw:
            events.append(Text(raw, shape))

    def _match(self, tags: re.Pattern[str]) -> re.Match[str] | None:
        """The tag that starts here. ``partial``: it may still become one."""
        end = self._at + _LONGEST_TAG
        tag = tags.match(self._buffer, self._at, end, partial=True)
        if tag is not None and tag.partial and len(self._buffer) >= end:
            return None
        return tag

    def _take(self, end: int) -> str:
        taken = self._buffer[self._at : end]
        self._at = end
        return taken

    def _take_blanks(self) -> str:
        end = self._at
        while end < len(self._buffer) and self._buffer[end].isspace():
            end += 1
        return self._take(end)

    def _end_without(self, tag: str) -> int:
        """The end of the buffer, without what may be the beginning of ``tag``."""
        end = len(self._buffer)
        last = self._buffer[max(self._at, end - len(tag)) :]
        return end - partial_tag_overlap(last, tag) if tag[0] in last else end
