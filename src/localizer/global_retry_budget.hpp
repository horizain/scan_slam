// Copyright 2026 ruijianding
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <cmath>

#include "scan_slam/matching/matchers.hpp"

namespace sloc::detail
{

// A timed-out search can still return a valid but weak candidate. Keep backing
// off until a candidate actually transitions to accepted TRACKING.
inline int timeout_streak_after_result(int previous, const GlobalResult & result)
{
  return result.timed_out ? (previous < 4 ? previous + 1 : 4) : previous;
}

inline double retry_budget_ms(double base, int streak)
{
  if (!std::isfinite(base) || base <= 0.0 || streak <= 0) {
    return base;
  }
  const double mult = static_cast<double>(1 << std::min(streak, 4));
  const double cap = std::max(6000.0, base * 4.0);
  return std::min(base * mult, cap);
}

}  // namespace sloc::detail
