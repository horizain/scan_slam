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
// ============================================================================
// OnlineCalibMonitor —— 运行期在线自标定与外参松动自动告警器（零 ROS 依赖）
//
// 仅消费高置信度 TRACKING 帧的扫描匹配增量与里程计增量，通过带遗忘因子的递推
// 最小二乘（RLS）持续在线估计：
//   1. 里程计线速度比例因子 odom_linear_scale（轮径磨损/胎压变化）
//   2. 里程计角速度比例因子 odom_angular_scale（轮距漂移/打滑）
//   3. 2D 雷达外参偏移 (extrinsic_dx, extrinsic_dy, extrinsic_dyaw)（支架碰撞松动）
// 超出告警阈值并经连续多帧防抖确认后自动上报告警状态。
// ============================================================================
#include <cstdint>

#include "scan_slam/common/se2.hpp"

namespace sloc
{

enum class CalibAlarm : std::uint8_t
{
  kNone = 0,
  kOdomScaleDrift = 1,
  kExtrinsicLoosened = 2,
  kBoth = 3,
};

inline const char * calib_alarm_name(CalibAlarm a)
{
  switch (a) {
    case CalibAlarm::kNone: return "NONE";
    case CalibAlarm::kOdomScaleDrift: return "ODOM_SCALE_DRIFT";
    case CalibAlarm::kExtrinsicLoosened: return "EXTRINSIC_LOOSENED";
    case CalibAlarm::kBoth: return "BOTH";
  }
  return "UNKNOWN";
}

struct OnlineCalibConfig
{
  bool enabled{false};
  double forgetting_factor{0.995};
  double min_score{0.75};
  double min_inlier_ratio{0.65};
  double min_trans_m{0.05};
  double min_rot_rad{0.04};
  double max_straight_rot_rad{0.03};
  double max_step_trans_m{1.5};
  double max_step_rot_rad{1.0};
  int min_samples{20};
  int alarm_confirm_count{5};
  double max_odom_linear_scale_err{0.05};
  double max_odom_angular_scale_err{0.05};
  double max_extrinsic_xy_m{0.03};
  double max_extrinsic_yaw_rad{0.025};
};

struct OnlineCalibStatus
{
  bool enabled{false};
  double odom_linear_scale{1.0};
  double odom_angular_scale{1.0};
  double extrinsic_dx_m{0.0};
  double extrinsic_dy_m{0.0};
  double extrinsic_dyaw_rad{0.0};
  std::uint64_t linear_samples{0};
  std::uint64_t angular_samples{0};
  CalibAlarm alarm{CalibAlarm::kNone};
};

class OnlineCalibMonitor {
public:
  explicit OnlineCalibMonitor(OnlineCalibConfig cfg = {});

  void set_config(const OnlineCalibConfig & cfg);
  const OnlineCalibConfig & config() const {return cfg_;}

  void reset();
  void break_continuity();

  void update(
    const Pose2 & loc_pose, const Pose2 & odom_pose,
    bool tracking_accepted, double score, double inlier_ratio);

  OnlineCalibStatus status() const;

private:
  void evaluate_alarms();

  OnlineCalibConfig cfg_;
  bool has_prev_{false};
  Pose2 prev_loc_{};
  Pose2 prev_odom_{};

  double s_oo_lin_{0.0};
  double s_ol_lin_{0.0};
  double s_oo_ang_{0.0};
  double s_ol_ang_{0.0};
  double str_cos_sum_{0.0};
  double str_sin_sum_{0.0};
  double ata_xy_{0.0};
  double atb_x_{0.0};
  double atb_y_{0.0};

  OnlineCalibStatus st_{};
  int odom_alarm_streak_{0};
  int ext_alarm_streak_{0};
};

}  // namespace sloc
