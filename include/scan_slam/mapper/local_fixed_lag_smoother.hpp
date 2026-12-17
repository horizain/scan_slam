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
// ============================================================================
// LocalFixedLagSmoother —— 前端短滑窗固定滞后平滑器（零 ROS 依赖，C++20 + Eigen）
//
// 设计目标：
//   · 维护最近 W 帧关键帧的局部 SE(2) 滑窗（默认 W=6），在关键帧写入活跃子图前完成
//     多帧联合平滑，消除单帧贪心线性化漂移与瞬时退化/遮挡造成的局部折线；
//   · 严格基于 Schur 补边缘化滑出窗口的最老关键帧，将历史几何与运动信息无重复计权地
//     压缩为窗口首节点的高斯边缘化先验 (Λ_0, η_0, x_0^lin)；
//   · 联合融合三类因子：
//       1) 边缘化高斯先验（FEJ 固定线性化点，防止零空间虚假信息增益）；
//       2) 连续关键帧间相对运动因子（轮速 + 去偏 IMU 航向，带 Huber 抗滑移核）；
//       3) 活跃子图连续 TSDF 直接多帧观测因子（复用 1D 走廊退化平滑衰减）+ 各向异性
//          扫描配准观测兜底因子；
//   · 支持全局回环优化后的零拉扯位姿重基（rebaseFromGraph）。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

#include "Eigen/Dense"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/map/submap_grid.hpp"
#include "scan_slam/mapper/pose_graph_2d.hpp"

namespace sloc
{

struct LocalFixedLagConfig
{
  bool enabled{false};                     // 是否启用前端短滑窗固定滞后平滑
  int window_size{6};                      // 活跃滑窗关键帧数 W ∈ [3, 12]
  int max_iterations{4};                   // 单次滑窗 LM 最大迭代次数
  double lm_init_lambda{1e-3};             // LM 初始阻尼因子
  double huber_delta_tsdf{0.10};           // TSDF 残差 Huber 鲁棒核阈值 (m)
  double cauchy_delta_odom{1.5};           // 相对运动马氏残差 Cauchy 鲁棒核阈值（抗瞬时轮滑）
  double tsdf_obs_var{0.08};               // TSDF 观测基准方差 (m^2)
  int tsdf_point_subsample{3};             // 滑窗历史帧 TSDF 降采样步长（控制耗时 <0.25ms）
  double max_pose_correction_lin_m{0.25};  // 单次滑窗修正平移安全上限 (m)
  double max_pose_correction_ang_rad{0.15};  // 单次滑窗修正航向安全上限 (rad)
  bool use_direct_tsdf_factors{true};      // 启用活跃子图直接多帧 TSDF 重线性化
  double unary_match_prior_weight{0.50};   // 存在直接 TSDF 时一元配准因子的锚定权重
  double prior_info_min_eig{1.0};          // Schur 边缘化先验特征值下界（防奇异）
  double prior_info_max_eig{2000.0};       // Schur 边缘化先验特征值上界（防过度自信）
  double well_constrained_motion_scale{0.08};  // 双端强可观时运动因子自适应降权下界
};

struct LocalSmootherNode
{
  int kf_id{-1};
  int submap_id{-1};
  Pose2 pose{};
  Pose2 match_obs_world{};
  Eigen::Matrix3d match_info_world{Eigen::Matrix3d::Identity() * 25.0};
  Pose2 odom_rel_from_prev{};
  Eigen::Matrix3d odom_info_local{Eigen::Matrix3d::Identity() * 50.0};
  bool has_odom_edge{false};
  Scan scan;  // 用于滑窗直接 TSDF 重线性化（最新帧未入图，零自锁）
  bool fixed{false};  // 与位姿图共享固定锚点，不参与滑窗增量求解
};

struct LocalSmootherDiagnostics
{
  std::uint64_t total_solves{0};
  std::uint64_t accepted_solves{0};
  std::uint64_t rejected_solves{0};
  std::uint64_t marginalizations{0};
  int last_iterations{0};
  double last_solve_ms{0.0};
  double last_max_correction_m{0.0};
  double last_max_correction_rad{0.0};
};

struct LocalSmootherResult
{
  bool applied{false};
  int iterations{0};
  double initial_cost{0.0};
  double final_cost{0.0};
  double max_lin_correction_m{0.0};
  double max_ang_correction_rad{0.0};
};

class LocalFixedLagSmoother
{
public:
  explicit LocalFixedLagSmoother(const LocalFixedLagConfig & cfg = {});

  void setConfig(const LocalFixedLagConfig & cfg);
  const LocalFixedLagConfig & config() const {return cfg_;}

  void reset();

  // 压入新关键帧；当窗口超出 window_size 时对最老帧执行精确 Schur 补边缘化
  // active_submap / world_to_sm / active_submap_id 仅用于边缘化最老帧时评估其 TSDF 因子
  void pushKeyframe(
    LocalSmootherNode node,
    const SubmapGrid * active_submap = nullptr,
    const Pose2 & world_to_sm = Pose2{},
    int active_submap_id = -1);

  // 对当前滑窗执行稠密 3N x 3N Levenberg-Marquardt 联合平滑
  LocalSmootherResult optimize(
    const SubmapGrid * active_submap = nullptr,
    const Pose2 & world_to_sm = Pose2{},
    int active_submap_id = -1);

  // 全局位姿图优化或主轴拉平后重基窗口位姿与边缘化先验，避免局部滑窗与全局闭环对抗
  void rebaseFromGraph(const PoseGraph2D & graph);

  std::size_t windowSize() const {return window_.size();}
  const std::deque<LocalSmootherNode> & window() const {return window_;}
  const LocalSmootherDiagnostics & diagnostics() const {return diag_;}

  // 只读访问当前边缘化先验（供单元测试与诊断校验 Schur 补性质）
  bool hasMarginalizationPrior() const {return has_prior_;}
  const Pose2 & priorLinearizationPose() const {return prior_lin_pose_;}
  const Eigen::Matrix3d & priorInformation() const {return prior_info_;}
  const Eigen::Vector3d & priorGradient() const {return prior_grad_;}

  // 构造物理一致的相对运动信息矩阵（局部坐标系）
  static Eigen::Matrix3d buildMotionInformation(
    const Pose2 & rel_motion,
    bool has_odom,
    bool has_imu,
    double imu_dt_s,
    double base_trans_var = 2.5e-3,
    double base_rot_var = 1.5e-3);

private:
  struct UnaryTerm
  {
    Eigen::Matrix3d H{Eigen::Matrix3d::Zero()};
    Eigen::Vector3d b{Eigen::Vector3d::Zero()};
    double cost{0.0};
  };

  UnaryTerm evaluateNodeUnaryFactor(
    const LocalSmootherNode & node,
    const Pose2 & pose_world,
    const SubmapGrid * active_submap,
    const Pose2 & world_to_sm,
    int active_submap_id,
    bool is_newest_node) const;

  void marginalizeOldest(
    const SubmapGrid * active_submap,
    const Pose2 & world_to_sm,
    int active_submap_id);

  static Eigen::Matrix3d clampPriorInfo(
    const Eigen::Matrix3d & info, double min_eig, double max_eig);
  static double computeNodeObservabilityHealth(const Eigen::Matrix3d & match_info_world);
  double computeAdaptiveMotionScale(
    const LocalSmootherNode & prev_node, const LocalSmootherNode & cur_node) const;

  LocalFixedLagConfig cfg_{};
  std::deque<LocalSmootherNode> window_;
  bool has_prior_{false};
  Pose2 prior_lin_pose_{};
  Eigen::Matrix3d prior_info_{Eigen::Matrix3d::Zero()};
  Eigen::Vector3d prior_grad_{Eigen::Vector3d::Zero()};
  LocalSmootherDiagnostics diag_{};
};

}  // namespace sloc
