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

#include <cmath>

#include "scan_slam/common/se2.hpp"

namespace sloc {

// 在线 IMU 陀螺尺度异常自检熔断器（Mapper 与 Localizer 共用）。
// 当激光实测转角（在里程计或高内点率交叉确认下）与 IMU 陀螺积分角存在持续严重比例失配
// （例如驱动量程/单位错误导致的 1/4x、2x 或反号）时，触发熔断并永久回退纯 Odom/激光航向。
class ImuScaleGuard {
 public:
  void reset() {
    tripped_ = false;
    anomaly_streak_ = 0;
    last_scale_ratio_ = 1.0;
  }

  bool tripped() const {
    return tripped_;
  }
  double last_scale_ratio() const {
    return last_scale_ratio_;
  }
  int anomaly_streak() const {
    return anomaly_streak_;
  }

  // 评估单帧激光转角与 IMU 原始转角的一致性。
  // 返回 true 当且仅当本帧首次触发熔断（便于上层一次性重置零偏并上报故障事件）。
  bool evaluate(double scan_dyaw, double step_imu_dyaw, double step_imu_dt, double gyro_bias,
                bool has_odom, double odom_dyaw, double inlier_ratio) {
    if (tripped_) {
      return false;
    }
    if (!std::isfinite(scan_dyaw) || !std::isfinite(step_imu_dyaw) || !std::isfinite(step_imu_dt) ||
        !std::isfinite(gyro_bias) || !std::isfinite(inlier_ratio) ||
        (has_odom && !std::isfinite(odom_dyaw))) {
      return false;
    }
    const double abs_scan_dyaw = std::abs(scan_dyaw);
    const bool odom_agrees =
        !has_odom || (std::abs(odom_dyaw) >= 0.02 &&
                      std::abs(wrap_angle(scan_dyaw - odom_dyaw)) <= 0.35 * abs_scan_dyaw + 0.015);
    const bool lidar_confident = has_odom || (inlier_ratio >= 0.65);
    if (abs_scan_dyaw < 0.03 || !odom_agrees || !lidar_confident) {
      return false;
    }

    const double raw_ratio = step_imu_dyaw / scan_dyaw;
    // 不对去偏后的角增量做 wrap_angle，避免 deg/s 误配置（如 57.3x）折叠进 [-pi, pi] 后漏检
    const double deb_ratio = (step_imu_dyaw - gyro_bias * step_imu_dt) / scan_dyaw;
    const bool raw_bad = (raw_ratio < 0.55 || raw_ratio > 1.65);
    const bool deb_bad = (deb_ratio < 0.55 || deb_ratio > 1.65);
    // 仅当陀螺零偏处于合理静态范围 (<=0.15 rad/s) 时允许去偏比例豁免，防止假零偏掩盖尺度错误
    const bool bad_scale = raw_bad && (deb_bad || std::abs(gyro_bias) > 0.15);
    if (bad_scale) {
      ++anomaly_streak_;
      last_scale_ratio_ = raw_ratio;
      const int trip_n = has_odom ? 5 : 8;
      if (anomaly_streak_ >= trip_n) {
        tripped_ = true;
        return true;
      }
    } else {
      anomaly_streak_ = 0;
    }
    return false;
  }

 private:
  bool tripped_{false};
  int anomaly_streak_{0};
  double last_scale_ratio_{1.0};
};

}  // namespace sloc
