# SPDX-License-Identifier: Apache-2.0
"""How long a launch waits for another card before it gives up.

A launch that gives up goes on with numbers that are no result, and only its own worker hears of it, at its next call: words
made of them can be out by then. So none may give up while the server lives. A step without an answer for
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS ends the server, and no word of that step leaves. A card waits three times as long, for it
can have begun to wait before that step was sent.
"""

from typing import Final

from vllm import envs

WAIT_SECONDS: Final = 3 * envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
WAIT_NS: Final = WAIT_SECONDS * 1_000_000_000
