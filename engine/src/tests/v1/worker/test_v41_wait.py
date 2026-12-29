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
