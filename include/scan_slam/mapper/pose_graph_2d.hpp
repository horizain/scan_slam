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
// PoseGraph2D —— 零外部依赖 2D SE(2) 稀疏位姿图 / 联合因子图优化器（C++20 + Eigen）
//
// 特性：
//   · 状态变量为关键帧 SE(2) 位姿 [x, y, θ]；
//   · 可选联合标定状态 [δs_v, k_yaw, δb_g]（轮速尺度、直行偏航、IMU 残余零偏），
//     并通过稀疏 Cholesky 3 次回代计算精确后验边际标准差以驱动在线健康检测；
//   · 解析雅可比 + Eigen::SimplicialLDLT 下三角结构复用稀疏 Levenberg-Marquardt；
//   · 闭环边自动挂接 Cauchy IRLS 鲁棒核，抑制偶发假闭环拉崩全图；
//   · 直接接收各向异性 3x3 信息矩阵（如来自 FieldGnMatcher 未阻尼 Hessian）。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <vector>

#include "Eigen/Dense"
#include "scan_slam/common/se2.hpp"

namespace sloc
{

enum class PoseEdgeKind : std::uint8_t
{
  kGeneric = 0,  // 激光配准顺序边、闭环边及通用 SE(2) 约束边
  kRawOdom = 1,  // 关键帧间原始轮速里程计因子（耦合 δs_v 与直行偏航 k_yaw）
  kImuYaw = 2,   // 关键帧间 IMU 航向预积分因子（耦合残余陀螺零偏 δb_g）
};

struct PoseEdge2D
{
  int from_id{0};
  int to_id{0};
  Pose2 measurement{};                             // 观测相对位姿 T_from^-1 * T_to
  Eigen::Matrix3d information{Eigen::Matrix3d::Identity()};  // 3x3 信息矩阵 Ω = Σ^-1
  bool is_loop_closure{false};                     // true 时启用 Cauchy 鲁棒核
  bool multi_frame_confirmed{false};               // true 时表示经多帧一致性检验确认的大环路闭环
  PoseEdgeKind kind{PoseEdgeKind::kGeneric};       // 因子类型（默认 kGeneric 保持完全兼容）
  double odom_forward_m{0.0};                      // kRawOdom: 关键帧间前向位移 (m)
  double imu_dt_s{0.0};                            // kImuYaw: 关键帧间 IMU 积分时长 (s)
  std::uint8_t gnc_reject_streak{0};               // GNC-TLS 连续判拒计数
  bool gnc_dormant{false};                         // 连续判拒达标后休眠，避免反复破坏快路径
};

struct JointCalibState
{
  double wheel_scale_delta{0.0};             // 轮速线尺度偏差 δs_v（有效尺度 = 1 + δs_v）
  double wheel_straight_yaw_rad_per_m{0.0};  // 轮速直行偏航偏差 k_yaw (rad/m)
  double imu_gyro_bias_delta{0.0};           // IMU 残余陀螺零偏 δb_g (rad/s)
  double wheel_scale_std{0.25};              // δs_v 后验边际标准差
  double wheel_straight_yaw_std{0.05};       // k_yaw 后验边际标准差 (rad/m)
  double imu_gyro_bias_std{0.10};            // δb_g 后验边际标准差 (rad/s)
  bool valid{false};                         // 是否完成过至少一次联合因子图求解
};

struct PoseGraphOptions
{
  int max_iterations{60};
  double cauchy_delta{1.0};       // Cauchy 鲁棒核尺度（以马氏残差 ||e||_Ω 计）
  double lm_init_lambda{1e-3};
  double lm_max_lambda{1e6};
  double rel_cost_tol{1e-6};
  double step_norm_tol{1e-6};
  bool enable_joint_calib_opt{false};      // 开启 2D 联合因子图（位姿 + 轮速/IMU 偏置联合优化）
  double calib_wheel_scale_prior_std{0.25};
  double calib_wheel_yaw_prior_std{0.05};   // 弱正则先验 rad/m，避免压制真实偏航观测量
  double calib_imu_bias_prior_std{0.10};    // 弱正则先验 rad/s
  bool enable_submap_level_opt{false};      // 强制启用子图锚点级凝聚优化
  int submap_opt_min_keyframes{400};        // 后台在线优化自动切换子图级求解的最小关键帧数
  // GNC-TLS（渐进非凸截断最小二乘）鲁棒后端：将误回环权重严格退火至 0
  bool use_gnc_tls{true};
  double gnc_barc2{25.0};                   // 截断马氏残差平方门限 c_bar^2（默认 5-sigma -> 25.0）
  double gnc_div_factor{1.4};               // 外层退火倍率 mu <- mu * div_factor
  int gnc_max_outer_iters{12};              // 外层退火最大轮数
  int gnc_dormant_after{2};                 // 同一回环连续判拒 N 次后休眠（<=0 关闭休眠）
};

struct GncRejectedEdge
{
  int from_id{-1};
  int to_id{-1};
  double maha_residual{0.0};
  bool multi_frame_confirmed{false};
  bool newly_dormant{false};
};

struct PoseGraphStats
{
  int iterations{0};
  double initial_cost{0.0};
  double final_cost{0.0};
  bool converged{false};
  std::size_t gnc_rejected_loops{0};
  std::vector<GncRejectedEdge> gnc_rejected_details;
};

class PoseGraph2D
{
public:
  int addNode(const Pose2 & pose, bool fixed = false);
  void addEdge(const PoseEdge2D & edge);
  bool removeEdgeByIndex(std::size_t edge_index);
  bool updateSequentialEdgeMeasurement(int from_id, int to_id, const Pose2 & measurement);

  void setNodePose(int node_id, const Pose2 & pose);
  Pose2 nodePose(int node_id) const;
  bool isNodeFixed(int node_id) const;

  std::size_t numNodes() const {return nodes_.size();}
  std::size_t numEdges() const {return edges_.size();}
  const std::vector<PoseEdge2D> & edges() const {return edges_;}
  std::size_t numLoopEdges() const {return num_loop_edges_;}
  const JointCalibState & jointCalibState() const {return calib_state_;}

  // 计算当前所有边的总鲁棒代价
  double evaluateCost(double cauchy_delta = 1.0) const;

  // 执行稀疏 Levenberg-Marquardt 优化（opt.use_gnc_tls=true 时自动走 GNC-TLS 渐进非凸求解）
  PoseGraphStats optimize(const PoseGraphOptions & opt = {});

  // GNC-TLS 渐进非凸截断最小二乘求解：抗 30-50% 强误回环污染，外点权重严格收敛至 0
  PoseGraphStats optimizeGncTls(const PoseGraphOptions & opt = {});

  // 闭式 GNC-TLS 边权重计算（Yang et al., IEEE RA-L 2020）
  static double gncTlsWeight(double r2, double barc2, double mu);

  // 局部活跃窗口增量优化：仅求解 [min_node_id, max_node_id] 活跃子图并刚性外推尾部节点，
  // 面向 5,000+ 节点超大图将单次局部闭环优化耗时压至常数级
  PoseGraphStats optimizeLocalSpan(
    int min_node_id, int max_node_id, const PoseGraphOptions & opt = {});

  // 子图锚点级凝聚优化：将全部关键帧按子图锚点凝聚为 M 个子图刚体节点（节点数缩减 20-50x），
  // 通过 SE(2) 伴随变换保持跨子图边信息矩阵一阶精确，求解后刚性回传全量关键帧位姿
  PoseGraphStats optimizeSubmapCondensed(
    const std::vector<int> & anchor_kf_ids, const PoseGraphOptions & opt = {});

  // 唤醒全部休眠回环边（如新增大跨度全局回环后重新评估）
  void reviveDormantLoops();

  // 将临时求解副本的 GNC 连续判拒计数与休眠状态同步回持久化位姿图
  void syncGncStateFrom(const PoseGraph2D & other);

  void clear();

private:
  struct Node
  {
    Pose2 pose;
    bool fixed{false};
  };

  static Eigen::Vector3d edgeError(
    const Pose2 & pi, const Pose2 & pj, const Pose2 & z_ij);
  static double robustCost(double e_omega_e, bool use_cauchy, double delta);
  static double robustWeight(double e_omega_e, bool use_cauchy, double delta);

  std::vector<Node> nodes_;
  std::vector<PoseEdge2D> edges_;
  std::size_t num_loop_edges_{0};
  int last_gnc_revive_to_id_{-1000};
  JointCalibState calib_state_{};
};

}  // namespace sloc
