# SPDX-License-Identifier: Apache-2.0
"""No launch gives up its wait for another card while the server lives (kernels/v41_wait.py)."""

from importlib import import_module

import pytest

from vllm import envs

MODULES = [
    "vllm.model_executor.kernels.v41_index_push",
    "vllm.model_executor.kernels.v41_rows_exchange",
    "vllm.model_executor.kernels.v41_board",
    "vllm.v1.worker.gpu.v41_hop",
]


@pytest.mark.parametrize("name", MODULES)
def test_a_card_waits_longer_than_the_server(name):
    assert import_module(name).WAIT_SECONDS > envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS


def test_engram_owner_outlives_the_step() -> None:
    from inspect import signature

    from vllm.model_executor.layers.deepseek_v41_engram_io import SharedEngramOwner

    ns = signature(SharedEngramOwner).parameters["timeout_ns"].default
    assert ns > envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS * 1_000_000_000


def test_engram_device_wait_outlives_the_step() -> None:
    """Compile the actual prompt wait for Volta, including its nested polling loop."""
    from triton import compile
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm.model_executor.layers.deepseek_v41_engram_io import _wait

    source = ASTSource(
        _wait,
        signature=dict(control="*i64", counters="*i64", statistics="*i64", COUNT="i32", CHANNEL="constexpr", CHANNEL_WORDS="constexpr"),
        constexprs=dict(CHANNEL=1, CHANNEL_WORDS=8 + 4 * (8 + 4096 * 24)),
    )
    program = compile(source, target=GPUTarget("cuda", 70, 32))
    ns = 3 * envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS * 1_000_000_000
    assert f"arith.constant {ns} : i64" in program.asm["ttir"]
    assert "ld.acquire.sys.global.u64" in program.asm["ptx"]
    assert "trap;" in program.asm["ptx"]


def test_settle_wait_outlives_the_step() -> None:
    from vllm.model_executor.kernels.v41late6_bind import WAIT_NS

    assert WAIT_NS > envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS * 1_000_000_000
