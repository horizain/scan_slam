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
#include <cstddef>

namespace sloc
{

// KISS-ICP 风格自适应匹配截断阈值估计器：
// 根据连续帧先验位姿与激光配准后位姿的运动偏差二阶矩动态估计 3-sigma 截断门限，
// 消除不同雷达/不同场地手工调 trim_dist 的依赖。
class AdaptiveThreshold
{
public:
  explicit AdaptiveThreshold(
    double init_thresh_m = 0.40,
    double min_thresh_m = 0.15,
    double max_thresh_m = 0.80,
    double min_motion_m = 0.05)
  : init_thresh_m_(std::max(0.05, init_thresh_m)),
    min_thresh_m_(std::max(0.05, min_thresh_m)),
    max_thresh_m_(std::max(min_thresh_m_, max_thresh_m)),
    min_motion_m_(std::max(0.0, min_motion_m))
  {
    reset();
  }

  void updateModelDeviation(double deviation_m)
  {
    if (!std::isfinite(deviation_m) || deviation_m < min_motion_m_) {
      return;
    }
    const double clamped = std::min(deviation_m, max_thresh_m_);
    sum_sq_err_ += clamped * clamped;
    ++num_samples_;
  }

  double computeThreshold() const
  {
    if (num_samples_ == 0u) {
      return std::clamp(init_thresh_m_, min_thresh_m_, max_thresh_m_);
    }
    const double sigma = std::sqrt(sum_sq_err_ / static_cast<double>(num_samples_));
    return std::clamp(3.0 * sigma, min_thresh_m_, max_thresh_m_);
  }

  std::size_t numSamples() const {return num_samples_;}

  void reset()
  {
    const double init_sigma = init_thresh_m_ / 3.0;
    sum_sq_err_ = init_sigma * init_sigma;
    num_samples_ = 1u;
  }

private:
  double init_thresh_m_{0.40};
  double min_thresh_m_{0.15};
  double max_thresh_m_{0.80};
  double min_motion_m_{0.05};
  double sum_sq_err_{0.0};
  std::size_t num_samples_{0u};
};

}  // namespace sloc
