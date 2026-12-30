// SPDX-License-Identifier: Apache-2.0
// Guard for native launchers. Same policy as kernels/v41_wait.py. Resolve once
// per process on the host, before launching or capturing, never on the card.
#pragma once
#include <climits>
#include <cstdlib>
#include <stdexcept>

namespace v41_wait {
constexpr long long clocks_per_second = 1530000000LL;  // V100 maximum, as in v41_board.py

inline long long seconds() {
  static const long long guard = [] {
    const char* text = std::getenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS");
    if (!text) return 3LL * 300;  // vllm/envs.py
    char* end;
    const long long step = std::strtoll(text, &end, 10);
    if (*end || step <= 0 || step > LLONG_MAX / clocks_per_second / 3)
      throw std::invalid_argument("invalid VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS");
    return 3 * step;
  }();
  return guard;
}

inline long long cycles() { return seconds() * clocks_per_second; }
inline unsigned long long nanoseconds() { return seconds() * 1000000000ULL; }
}  // namespace v41_wait
