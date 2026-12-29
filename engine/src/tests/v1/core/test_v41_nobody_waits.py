# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nobody waits for good: not a long prompt beside clients that never pause, not a chat beside clients that want structured output.

The scheduler and the engine loop are the real ones with this package's switches (config/engine.env). Only the cards are
pretended: they answer every step in the order it was sent, with one word for a chat whose prompt is read."""

import re
from collections import deque
from itertools import groupby
from pathlib import Path

import pytest
import torch

from vllm.config import parallel
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core import kv_cache_manager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched import scheduler as sched
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor.multiproc_executor import FutureWrapper
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request

from .utils import create_scheduler

CONFIG = Path(__file__).parents[5] / "config"
SWITCHES = dict(
    line.split("=", 1)
    for line in (CONFIG / "engine.env").read_text().splitlines()
    if line.startswith("VLLM_V41_") and not re.search("_STORE|_SHADOW|_LOG|_STATS", line)  # disks and logs have no part in it
)
STAGES, SLOTS = (
    int(re.search(rf"^{name}: (\d+)$", (CONFIG / "serve.yaml.in").read_text(), re.M)[1])
    for name in ("pipeline-parallel-size", "max-num-seqs")
)
LAYERS = {1: "40", 2: "20,20", 3: "14,14,12"}[STAGES]
DRAFTS, ROWS = 5, 4092  # of a full step
LONG = 40 * ROWS


def words_hash(value) -> bytes:
    return hash(value).to_bytes(8, "little", signed=True)


class Grammar:
    def accept_tokens(self, chat, words):
        return True

    def validate_tokens(self, words):
        return []

    def is_terminated(self):
        return False


class Cards:
    """In the place of the executor. ``read``: whose chunk was sent, in order."""

    def __init__(self):
        self.futures, self.read, self.parts, self.steps = deque(), [], {}, 0
        self.unsent, self.unanswered = {}, {}  # rows of every prompt

    def execute_model(self, out, non_block=False):
        self.steps += 1
        for new in out.scheduled_new_reqs:
            self.unsent[new.req_id] = self.unanswered[new.req_id] = len(new.prompt_token_ids) - new.num_computed_tokens
        for chat, rows in out.num_scheduled_tokens.items():
            if self.unsent[chat] > 0:
                self.read.append(chat)
            self.unsent[chat] -= rows
        self.answers, part = out, getattr(out, "v41_read", None)
        if isinstance(part, sched.read_slices.Part):  # it answers for the chunk that leaves the last board in it, if one does
            if part.enter is not None:
                self.parts[part.enter.number] = out
            self.answers = None if part.out is None else self.parts.pop(part.out)
        nothing = self.answers is None or not self.answers.num_scheduled_tokens
        return FutureWrapper(self.futures, lambda: EMPTY_MODEL_RUNNER_OUTPUT if nothing else None)

    def sample_tokens(self, grammar, non_block=False):
        chats, words = list(self.answers.num_scheduled_tokens), []
        for chat, rows in self.answers.num_scheduled_tokens.items():
            self.unanswered[chat] -= rows
            words.append([] if self.unanswered[chat] > 0 else [7])
        answer = ModelRunnerOutput(
            req_ids=chats, req_id_to_index={chat: i for i, chat in enumerate(chats)},
            sampled_token_ids=words, logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
        )
        wrote = [chat for chat, word in zip(chats, words) if word]
        self.drafts = answer.v41_multi_seq_drafts = DraftTokenIds(wrote, [[8] * DRAFTS for _ in wrote])
        future = FutureWrapper(self.futures, lambda: answer)
        return future if non_block else future.result()

    def take_draft_token_ids(self):
        return self.drafts


class Server:
    def __init__(self, monkeypatch):
        init_none_hash(words_hash)
        monkeypatch.setattr(parallel.current_platform, "device_count", lambda: STAGES, raising=False)
        monkeypatch.setattr(parallel.current_platform, "is_device_capability", lambda kind, device_id=0: kind == (7, 0), raising=False)
        made = create_scheduler(
            max_num_seqs=SLOTS, max_num_batched_tokens=ROWS, num_blocks=SLOTS * LONG // 16,
            enable_prefix_caching=True, pipeline_parallel_size=STAGES, num_speculative_tokens=DRAFTS,
            kv_cache_spec=SlidingWindowMLASpec(
                block_size=16, num_kv_heads=1, head_size=512, dtype=torch.float16, alignment=16384, sliding_window=134
            ),
        )
        for name, value in {**SWITCHES, "VLLM_PP_LAYER_PARTITION": LAYERS}.items():
            monkeypatch.setenv(name, value)
        config = made.vllm_config
        config.model_config.max_model_len = 2 * LONG
        config.scheduler_config.max_num_scheduled_tokens = ROWS
        config.scheduler_config.mixed_prefill_step_latency_ms = 0
        monkeypatch.setattr(kv_cache_manager, "_V41_SESSION_PREFIX", True)  # read from the switch at the import
        monkeypatch.setattr(sched, "multi_seq_decision", lambda config: (True, "a test"))
        monkeypatch.setattr(type(config), "use_v2_model_runner", property(lambda self: True))
        monkeypatch.setattr(type(config.speculative_config), "use_eagle_kv_cache", lambda self: True)
        self.asked, self.cards = 0, Cards()
        self.scheduler = sched.Scheduler(
            vllm_config=config, kv_cache_config=made.kv_cache_config, block_size=16, log_stats=False,
            structured_output_manager=made.structured_output_manager,
        )
        self.scheduler.use_v2_model_runner = True
        self.scheduler.get_grammar_bitmask = lambda out: None
        self.scheduler._v41_clock = lambda: self.cards.steps / 100
        core = self.core = EngineCoreProc.__new__(EngineCoreProc)
        core.vllm_config, core.scheduler, core.model_executor = config, self.scheduler, self.cards
        core.batch_queue_size, core.batch_queue = STAGES, deque(maxlen=STAGES) if STAGES > 1 else None
        core._sm70_async_cpu_trace_step, core.is_ec_consumer, core.is_pooling_model = 0, True, False
        core.use_spec_decode, core.async_scheduling, core._process_aborts_queue = True, False, lambda: None
        core.step_fn = core.step if core.batch_queue is None else core.step_with_batch_queue
        core._init_v41_loop_switches()
        core._init_v41_read_slices()

    def ask(self, name, rows, words, structured=False):
        self.asked += 1
        request = Request(
            request_id=name, prompt_token_ids=[100 + self.asked] * rows, pooling_params=None, mm_features=None,
            sampling_params=SamplingParams(
                max_tokens=words, ignore_eos=True,
                structured_outputs=StructuredOutputsParams(json_object=True) if structured else None,
            ),
            block_hasher=get_request_block_hasher(16, words_hash), arrival_time=float(self.asked),
        )
        if structured:
            request.structured_output_request.grammar = Grammar()
        self.scheduler.add_request(request)

    def turn(self):
        """One turn of the engine loop; who ended in it."""
        outputs, ran = self.core.step_fn()
        self.core.post_step(ran)
        return [o.request_id for one in (outputs or {}).values() for o in one.outputs if o.finish_reason is not None]

    def until_the_end_of(self, name, *newcomer):
        """Whoever else ends asks for the next answer at once. Returns whose chunks were read before the last one of ``name``."""
        while name not in (ended := self.turn()):
            for _ in ended:
                self.ask(f"newcomer {self.asked}", *newcomer)
            assert self.asked < 3 * (SLOTS + LONG // ROWS), f"{name} waits and waits"
        read = self.cards.read
        return read[: len(read) - read[::-1].index(name)]


@pytest.mark.parametrize("words", [1, 10])
@pytest.mark.parametrize("clients", sorted({1, SLOTS - 1}))
def test_a_long_prompt_beside_clients_that_never_pause(monkeypatch, clients, words):
    server = Server(monkeypatch)
    server.ask("long", LONG, 10)
    server.turn()
    for k in range(clients):
        server.ask(f"client {k}", 3000, words)
    read = server.until_the_end_of("long", 3000, words)
    passed = [len(set(chats)) for one, chats in groupby(read, lambda chat: chat == "long") if not one]
    assert max(passed) <= SLOTS  # as many go before its next chunk as there are chats at once, once
    assert len(set(read)) - 1 <= SLOTS + read.count("long")  # then one for every chunk


@pytest.mark.parametrize("structured", [True, False])
def test_structured_output_and_other_chats_go_in_the_order_they_came(monkeypatch, structured):
    server = Server(monkeypatch)
    for k in range(2):
        server.ask(f"client {k}", 300, 10, structured)
    server.ask("the other kind", 300, 10, not structured)
    read = server.until_the_end_of("the other kind", 300, 10, structured)
    assert set(read) == {"client 0", "client 1", "the other kind"}
