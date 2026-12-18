// Copyright 2026 horizain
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
#include <deque>
#include <vector>

#include "scan_slam/common/se2.hpp"

namespace sloc {

// 调用方持有传感器锁。预测只读扫描时间以前的样本，逐束去畸变可读同一段内更晚的样本。
class GyroHistory {
 public:
  struct Integral {
    double yaw{0.0};
    double dt{0.0};
  };

  // 重复/乱序样本不改变历史。长间隔后的首个样本可作为新起点，不能跨间断积分。
  bool push(double stamp, double wz, double max_dt, double& dt) {
    dt = samples_.empty() ? 0.0 : stamp - samples_.back().stamp_s;
    if (!std::isfinite(stamp) || !std::isfinite(wz) || !std::isfinite(dt) ||
        (!samples_.empty() && dt <= 0.0)) {
      return false;
    }
    const bool gap = max_dt > 0.0 && dt > max_dt;
    samples_.push_back({{stamp, wz}, gap || samples_.empty()});
    while (samples_.size() > 512u || stamp - samples_.front().stamp_s > 2.0) {
      samples_.pop_front();
    }
    return !gap;
  }

  bool rateAt(double stamp, double max_age, double& wz) const {
    const auto end = after(stamp);
    if (end == samples_.begin()) {
      return false;
    }
    const auto& sample = *(end - 1);
    const double age = stamp - sample.stamp_s;
    if (!(age >= 0.0 && age <= max_age)) {
      return false;
    }
    wz = sample.wz;
    return true;
  }

  Integral integrate(double start, double stamp, bool trapezoidal) const {
    Integral sum;
    if (!std::isfinite(start) || !std::isfinite(stamp) || !(stamp > start)) {
      return sum;
    }
    const auto end = after(stamp);
    auto it = after(start);
    if (it == samples_.begin() && it != end) {
      ++it;
    }
    for (; it != end; ++it) {
      if (it->new_segment) {
        continue;
      }
      const auto& prev = *(it - 1);
      const double dt = it->stamp_s - std::max(start, prev.stamp_s);
      // 延续建图的右端点积分、定位的梯形积分。首段跨扫描边界时只计剩余部分。
      double rate = it->wz;
      if (trapezoidal) {
        rate += 0.5 * (prev.wz - it->wz) * dt / (it->stamp_s - prev.stamp_s);
      }
      sum.yaw += dt * rate;
      sum.dt += dt;
    }
    // 帧末位于两样本之间时，仅用已知角速度补齐不足一个采样周期的尾段。
    if (end - samples_.begin() >= 2 && !(end - 1)->new_segment) {
      const auto& last = *(end - 1);
      const double tail = stamp - std::max(start, last.stamp_s);
      if (stamp - last.stamp_s <= last.stamp_s - (end - 2)->stamp_s) {
        sum.yaw += tail * last.wz;
        sum.dt += tail;
      }
    }
    return sum;
  }

  std::vector<ImuGyroSample> window(double stamp) const {
    auto begin = after(stamp);
    while (begin != samples_.begin() && !(begin - 1)->new_segment) {
      --begin;
    }
    if (begin != samples_.begin()) {
      --begin;
    }
    auto end = begin;
    while (end != samples_.end() && (end == begin || !end->new_segment)) {
      ++end;
    }
    return {begin, end};
  }

 private:
  struct Sample : ImuGyroSample {
    bool new_segment;
  };
  std::deque<Sample>::const_iterator after(double stamp) const {
    return std::upper_bound(samples_.begin(), samples_.end(), stamp,
                            [](double t, const Sample& s) { return t < s.stamp_s; });
  }
  std::deque<Sample> samples_;
};

}  // namespace sloc
