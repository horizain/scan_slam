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

#include <cstdint>

#include "scan_slam/common/se2.hpp"

namespace sloc
{

enum class LocState { UNINIT, TRACKING, DEGRADED, LOST, GLOBAL };

namespace GateFlag
{
constexpr std::uint32_t kNone = 0u;
constexpr std::uint32_t kInvalid = 1u << 0;   // 匹配失效或非有限值
constexpr std::uint32_t kInlier = 1u << 1;    // 几何内点率不足
constexpr std::uint32_t kScore = 1u << 2;     // 几何拟合似然不足
constexpr std::uint32_t kWallPhys = 1u << 3;  // 穿墙/穿墙入未知硬物理矛盾
constexpr std::uint32_t kCov = 1u << 4;       // 匹配协方差病态/过大
constexpr std::uint32_t kMahal = 1u << 5;     // 马氏距离超门限
}  // namespace GateFlag

// 结构化诊断快照：每次决策保留各正交物理因子原始值与门控位掩码，消除黑盒排查
struct FrameDiagnostics
{
  std::uint32_t reject_flags{GateFlag::kNone};
  double raw_score{0.0};
  double raw_inlier{0.0};
  double wall_visibility{1.0};
  double frontier_visibility{1.0};
  double short_ratio{0.0};
  double frontier_ratio{0.0};
  double mahal_dist{0.0};
  bool odom_jump{false};
  bool odom_jump_fallback{false};
  bool kidnap_triggered{false};
  bool tilt_guarded{false};
  bool longitudinal_degraded{false};
  double cov_max_trans_sigma_m{0.0};
  bool ekf_solve_failed{false};
  bool ekf_update_clamped{false};
  bool gyro_bias_saturated{false};
  bool imu_scale_anomaly{false};
  bool global_timeout_lost{false};
  bool local_recovery{false};
  bool scan_reference{false};
  double reference_overlap{0.0};
  bool balanced_scan{false};
  std::uint32_t retry_flags{GateFlag::kNone};  // Initial rejection on a successful retry.
};

struct CoreOutput
{
  Pose2 pose;                  // map 系 base 位姿
  Cov3 covariance{Cov3::Identity()};
  LocState state{LocState::UNINIT};
  bool accepted{false};        // 本帧匹配是否被采纳
  double score{0.0}, inlier_ratio{0.0};
  int reject_streak{0};
  FrameDiagnostics diag{};     // 正交因子与门控诊断明细
};

}  // namespace sloc
