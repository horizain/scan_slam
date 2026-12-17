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

#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/mapper/local_fixed_lag_smoother.hpp"
#include "scan_slam/mapper/mapper_core.hpp"

using namespace sloc;  // NOLINT
namespace sim = sloc::sim;

TEST(LocalFixedLagSmootherTest, SchurMarginalizationPreservesPositiveDefinitePrior)
{
  LocalFixedLagConfig cfg;
  cfg.enabled = true;
  cfg.window_size = 4;
  cfg.use_direct_tsdf_factors = false;
  LocalFixedLagSmoother smoother(cfg);

  for (int i = 0; i < 8; ++i) {
    LocalSmootherNode n;
    n.kf_id = i;
    n.submap_id = 0;
    n.pose = Pose2(0.3 * static_cast<double>(i), 0.0, 0.0);
    n.match_obs_world = n.pose;
    n.match_info_world = Eigen::Vector3d(80.0, 120.0, 200.0).asDiagonal();
    n.has_odom_edge = (i > 0);
    n.odom_rel_from_prev = Pose2(0.3, 0.0, 0.0);
    n.odom_info_local = LocalFixedLagSmoother::buildMotionInformation(
      n.odom_rel_from_prev, /*has_odom=*/true, /*has_imu=*/false, 0.0);
    smoother.pushKeyframe(std::move(n));
    const auto res = smoother.optimize();
    if (i >= 1) {
      EXPECT_TRUE(res.applied);
    }
  }

  EXPECT_EQ(smoother.windowSize(), 4u);
  EXPECT_EQ(smoother.diagnostics().marginalizations, 4u);
  EXPECT_TRUE(smoother.hasMarginalizationPrior());
  const Eigen::Matrix3d & P_info = smoother.priorInformation();
  EXPECT_TRUE(P_info.allFinite());
  EXPECT_LT((P_info - P_info.transpose()).norm(), 1e-9);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(P_info);
  ASSERT_EQ(eig.info(), Eigen::Success);
  EXPECT_GE(eig.eigenvalues()(0), cfg.prior_info_min_eig - 1e-6);
  EXPECT_LE(eig.eigenvalues()(2), cfg.prior_info_max_eig + 1e-6);
}

TEST(LocalFixedLagSmootherTest, CorridorExitPropagatesConstraintBackwardThroughWindow)
{
  // 模拟 5 帧短走廊：前 4 帧沿 x 轴完全退化（x 信息极弱、y/theta 强），
  // 因里程计误差累计产生 8cm 沿轴偏移；第 5 帧看到尽头墙，获得强全向几何约束。
  // 期望固定滞后平滑器通过里程计链将第 5 帧的纵向真值反向回传修正前序关键帧。
  LocalFixedLagConfig cfg;
  cfg.enabled = true;
  cfg.window_size = 5;
  cfg.use_direct_tsdf_factors = false;
  cfg.max_iterations = 8;
  LocalFixedLagSmoother smoother(cfg);

  const double step_gt = 0.50;
  const double drift_per_step = 0.02;  // 累计至第 4 帧偏离 +0.08 m
  for (int i = 0; i < 5; ++i) {
    LocalSmootherNode n;
    n.kf_id = i;
    n.submap_id = 0;
    const double gt_x = step_gt * static_cast<double>(i);
    const double drifted_x = gt_x + drift_per_step * static_cast<double>(i);
    n.pose = Pose2(drifted_x, 0.0, 0.0);
    if (i < 4) {
      // 退化走廊观测：沿 x 轴方差大（信息仅 0.08），横向 y 与航向强约束
      n.match_obs_world = Pose2(drifted_x, 0.0, 0.0);
      n.match_info_world = Eigen::Vector3d(0.08, 250.0, 300.0).asDiagonal();
    } else {
      // 第 5 帧看到尽头墙：全向强约束指向真实 gt_x
      n.match_obs_world = Pose2(gt_x, 0.0, 0.0);
      n.match_info_world = Eigen::Vector3d(400.0, 400.0, 400.0).asDiagonal();
    }
    n.has_odom_edge = (i > 0);
    n.odom_rel_from_prev = Pose2(step_gt, 0.0, 0.0);
    n.odom_info_local = Eigen::Vector3d(200.0, 300.0, 300.0).asDiagonal();
    smoother.pushKeyframe(std::move(n));
  }

  const auto res = smoother.optimize();
  ASSERT_TRUE(res.applied);
  ASSERT_EQ(smoother.windowSize(), 5u);
  // 第 4 帧（索引 3）原本偏离 +0.06m，经反向传播后应明显拉回接近 gt_x = 1.50m
  const double err_before = 0.06;
  const double err_after = std::abs(smoother.window()[3].pose.x - 1.50);
  EXPECT_LT(err_after, 0.5 * err_before);
  // 第 5 帧应贴近真实尽头墙位置 2.00m
  EXPECT_LT(std::abs(smoother.window()[4].pose.x - 2.00), 0.02);
}

TEST(LocalFixedLagSmootherTest, CauchyKernelRejectsSingleFrameWheelSlipSpike)
{
  LocalFixedLagConfig cfg;
  cfg.enabled = true;
  cfg.window_size = 5;
  cfg.use_direct_tsdf_factors = false;
  cfg.cauchy_delta_odom = 1.5;
  LocalFixedLagSmoother smoother(cfg);

  for (int i = 0; i < 5; ++i) {
    LocalSmootherNode n;
    n.kf_id = i;
    n.submap_id = 0;
    const double gt_x = 0.4 * static_cast<double>(i);
    n.pose = Pose2(gt_x, 0.0, 0.0);
    n.match_obs_world = Pose2(gt_x, 0.0, 0.0);
    n.match_info_world = Eigen::Vector3d(250.0, 250.0, 300.0).asDiagonal();
    n.has_odom_edge = (i > 0);
    // 第 3 帧注入严重轮速打滑尖峰（+0.25m 误报）
    n.odom_rel_from_prev = Pose2((i == 3) ? 0.65 : 0.40, 0.0, 0.0);
    n.odom_info_local = Eigen::Vector3d(150.0, 200.0, 200.0).asDiagonal();
    smoother.pushKeyframe(std::move(n));
  }

  const auto res = smoother.optimize();
  ASSERT_TRUE(res.applied);
  // Huber 核抑制单帧打滑尖峰，所有关键帧位置仍紧贴激光真值（< 3cm）
  for (int i = 0; i < 5; ++i) {
    const double gt_x = 0.4 * static_cast<double>(i);
    EXPECT_LT(std::abs(smoother.window()[static_cast<std::size_t>(i)].pose.x - gt_x), 0.03);
  }
}

TEST(LocalFixedLagSmootherTest, DirectTsdfRefinementAndDegeneracyGuard)
{
  const OccupancyGrid corr_map = sim::make_corridor(0.05);
  std::mt19937 rng(42);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;

  SubmapConfig sm_cfg;
  sm_cfg.resolution = 0.05;
  sm_cfg.use_tsdf_matching = true;
  SubmapGrid grid(0, Pose2(12.0, 1.5, 0.0), sm_cfg);

  // 在无特征走廊中段 (x=12..15, y=1.5) 插入 5 帧构建活跃 TSDF
  for (int i = 0; i < 5; ++i) {
    const Pose2 p(12.0 + 0.5 * static_cast<double>(i), 1.5, 0.0);
    grid.insertScan(p, sim::make_scan(corr_map, p, scfg, rng));
  }

  // 在 x=14.5 处给一个带横向 4cm + 航向 2° 扰动的扫描，检验直接 TSDF 因子：
  // 横向/航向被拉回，且 1D 走廊退化保护避免沿 x 轴错误回吸
  const Pose2 true_p(14.5, 1.5, 0.0);
  const Scan s_true = sim::make_scan(corr_map, true_p, scfg, rng);
  const auto eq = grid.evaluateTsdfNormalEquations(
    Pose2(14.5, 1.54, 0.035), s_true, 0.10, 1, /*apply_degeneracy_guard=*/true);
  EXPECT_GE(eq.used_points, 20);
  EXPECT_TRUE(eq.degenerate);
  // 沿走廊 x 方向的 Hessian 分量应被退化保护大幅衰减（远小于横向 y 方向）
  EXPECT_LT(eq.H(0, 0), 0.05 * eq.H(1, 1));
}

TEST(LocalFixedLagSmootherTest, RebaseFromGraphAdoptsLoopClosedTrajectory)
{
  LocalFixedLagConfig cfg;
  cfg.enabled = true;
  cfg.window_size = 4;
  cfg.use_direct_tsdf_factors = false;
  LocalFixedLagSmoother smoother(cfg);

  PoseGraph2D graph;
  for (int i = 0; i < 4; ++i) {
    const Pose2 p(0.5 * static_cast<double>(i), 0.0, 0.0);
    const int id = graph.addNode(p, i == 0);
    LocalSmootherNode n;
    n.kf_id = id;
    n.submap_id = 0;
    n.pose = p;
    n.match_obs_world = p;
    n.has_odom_edge = (i > 0);
    n.odom_rel_from_prev = Pose2(0.5, 0.0, 0.0);
    smoother.pushKeyframe(std::move(n));
  }

  // 模拟全局闭环将所有节点整体平移 (+0.5, -0.3) 并旋转 +0.1 rad
  const Pose2 shift(0.5, -0.3, 0.1);
  for (int i = 0; i < 4; ++i) {
    graph.setNodePose(i, shift * graph.nodePose(i));
  }
  smoother.rebaseFromGraph(graph);
  for (int i = 0; i < 4; ++i) {
    const Pose2 expected = graph.nodePose(i);
    const Pose2 got = smoother.window()[static_cast<std::size_t>(i)].pose;
    EXPECT_NEAR(got.x, expected.x, 1e-9);
    EXPECT_NEAR(got.y, expected.y, 1e-9);
    EXPECT_NEAR(wrap_angle(got.theta - expected.theta), 0.0, 1e-9);
  }
  EXPECT_NEAR(smoother.priorGradient().norm(), 0.0, 1e-9);
}

TEST(LocalFixedLagSmootherTest, MapperCoreIntegrationWarehouseAndCorridor)
{
  const OccupancyGrid wh_map = sim::make_warehouse(0.05);
  const std::vector<Pose2> wh_traj = sim::make_warehouse_trajectory(/*laps=*/1, /*step_m=*/0.30);
  const Pose2 w2m = wh_traj.front().inverse();

  std::mt19937 rng(2026);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  std::vector<Pose2> gt;
  std::vector<Pose2> odom;
  std::vector<Scan> scans;
  Pose2 odom_acc{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < wh_traj.size(); ++i) {
    if (i > 0) {
      Pose2 d = wh_traj[i - 1].inverse() * wh_traj[i];
      d.x *= 1.02;
      d.y *= 1.02;
      d.theta = wrap_angle(d.theta * 1.015);
      odom_acc = odom_acc * d;
    }
    gt.push_back(w2m * wh_traj[i]);
    odom.push_back(odom_acc);
    scans.push_back(sim::make_scan(wh_map, wh_traj[i], scfg, rng));
  }

  MapperConfig cfg;
  cfg.submap_num_scans = 35;
  cfg.enable_loop_closure = false;
  cfg.enable_frontend_ieskf = true;
  cfg.local_smoother.enabled = true;
  cfg.local_smoother.window_size = 6;
  cfg.local_smoother.use_direct_tsdf_factors = true;

  MapperCore mapper(cfg);
  std::vector<std::size_t> kf_idx;
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const auto upd = mapper.processScan(static_cast<double>(i) * 0.1, scans[i], odom[i]);
    if (upd.keyframe_inserted) {
      kf_idx.push_back(i);
    }
  }
  const auto diag = mapper.localSmootherDiagnostics();
  ASSERT_TRUE(mapper.poseGraph().isNodeFixed(0));
  EXPECT_DOUBLE_EQ(mapper.keyframePose(0).x, 0.0);
  EXPECT_DOUBLE_EQ(mapper.keyframePose(0).y, 0.0);
  EXPECT_DOUBLE_EQ(mapper.keyframePose(0).theta, 0.0);
  EXPECT_GT(diag.total_solves, 20u);
  EXPECT_GT(diag.accepted_solves, 20u);
  EXPECT_GT(diag.marginalizations, 10u);

  double sum_ate = 0.0;
  double max_ate = 0.0;
  const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
  ASSERT_GT(n_kf, 30u);
  for (std::size_t k = 0; k < n_kf; ++k) {
    const Pose2 est = mapper.keyframePose(static_cast<int>(k));
    const Pose2 ref = gt[kf_idx[k]];
    const double e = std::hypot(est.x - ref.x, est.y - ref.y);
    sum_ate += e;
    max_ate = std::max(max_ate, e);
  }
  const double mean_ate = sum_ate / static_cast<double>(n_kf);
  EXPECT_LT(mean_ate, 0.12);
  EXPECT_LT(max_ate, 0.25);
}

TEST(LocalFixedLagSmootherTest, AdaptiveObservabilityGatesMotionWeight)
{
  // 1. 双端强 2D 几何可观房间：自适应降权应显著压低轮速漂移对真值激光位姿的拉扯
  auto run_room = [](double floor_scale, double slip_dx) -> double {
    LocalFixedLagConfig cfg;
    cfg.enabled = true;
    cfg.window_size = 5;
    cfg.use_direct_tsdf_factors = false;
    cfg.well_constrained_motion_scale = floor_scale;
    LocalFixedLagSmoother smoother(cfg);

    for (int i = 0; i < 5; ++i) {
      LocalSmootherNode node;
      node.kf_id = i;
      node.submap_id = 0;
      const Pose2 gt{0.5 * static_cast<double>(i), 0.0, 0.0};
      node.pose = gt;
      node.match_obs_world = gt;
      node.match_info_world = Eigen::Vector3d(80.0, 80.0, 150.0).asDiagonal();
      if (i > 0) {
        node.has_odom_edge = true;
        node.odom_rel_from_prev = Pose2{0.5 + slip_dx, 0.015, 0.03};
        node.odom_info_local = Eigen::Vector3d(400.0, 800.0, 1200.0).asDiagonal();
      }
      smoother.pushKeyframe(std::move(node));
    }
    const auto res = smoother.optimize();
    EXPECT_TRUE(res.applied);
    const Pose2 est_last = smoother.window().back().pose;
    return std::hypot(est_last.x - 2.0, est_last.y);
  };

  const double err_full_weight = run_room(1.0, 0.025);
  const double err_adaptive = run_room(0.08, 0.025);
  EXPECT_GT(err_full_weight, 0.03);
  EXPECT_LT(err_adaptive, err_full_weight * 0.35);
  EXPECT_LT(err_adaptive, 0.015);

  // 1b. 强可观房间内严重轮滑离群边（>5 sigma）：外置 Cauchy 核仍应按 mot_scale 衰减离群拉力
  const double slip_err_full = run_room(1.0, 0.35);
  const double slip_err_adapt = run_room(0.08, 0.35);
  EXPECT_GT(slip_err_full, 0.01);
  EXPECT_LT(slip_err_adapt, slip_err_full * 0.25);

  // 2. 1D 走廊退化（含非对称入口边与纯航向退化）：自适应门控保持 1.0 全权重传递
  auto run_degenerate = [](double floor_scale, const Eigen::Vector3d & info_diag,
                           bool asymmetric) -> Pose2 {
    LocalFixedLagConfig cfg;
    cfg.enabled = true;
    cfg.window_size = 5;
    cfg.use_direct_tsdf_factors = false;
    cfg.well_constrained_motion_scale = floor_scale;
    LocalFixedLagSmoother smoother(cfg);

    for (int i = 0; i < 5; ++i) {
      LocalSmootherNode node;
      node.kf_id = i;
      node.submap_id = 0;
      const double true_x = 0.5 * static_cast<double>(i);
      node.pose = Pose2{true_x - (i > 0 ? 0.05 : 0.0), 0.0, i > 0 ? -0.04 : 0.0};
      node.match_obs_world = node.pose;
      if (asymmetric && i == 0) {
        node.match_info_world = Eigen::Vector3d(80.0, 80.0, 150.0).asDiagonal();
      } else {
        node.match_info_world = info_diag.asDiagonal();
      }
      if (i > 0) {
        node.has_odom_edge = true;
        node.odom_rel_from_prev = Pose2{0.5, 0.0, 0.0};
        node.odom_info_local = Eigen::Vector3d(400.0, 800.0, 1200.0).asDiagonal();
      }
      smoother.pushKeyframe(std::move(node));
    }
    const auto res = smoother.optimize();
    EXPECT_TRUE(res.applied);
    return smoother.window().back().pose;
  };

  // 2a. 走廊沿 X 退化（aniso < 0.10）
  const Pose2 corr_full = run_degenerate(1.0, Eigen::Vector3d(0.5, 200.0, 200.0), false);
  const Pose2 corr_adapt = run_degenerate(0.08, Eigen::Vector3d(0.5, 200.0, 200.0), false);
  EXPECT_NEAR(corr_adapt.x, corr_full.x, 1e-6);
  EXPECT_NEAR(corr_adapt.x, 2.0, 0.02);

  // 2b. 走廊入口非对称边（首帧强可观 + 后续退化）
  const Pose2 asym_full = run_degenerate(1.0, Eigen::Vector3d(0.5, 200.0, 200.0), true);
  const Pose2 asym_adapt = run_degenerate(0.08, Eigen::Vector3d(0.5, 200.0, 200.0), true);
  EXPECT_NEAR(asym_adapt.x, asym_full.x, 1e-6);

  // 2c. 圆形对称房间（XY 强可观但航向退化 yaw_info = 1.0 < 2.0）：保持航向全权重
  const Pose2 yaw_full = run_degenerate(1.0, Eigen::Vector3d(100.0, 100.0, 1.0), false);
  const Pose2 yaw_adapt = run_degenerate(0.08, Eigen::Vector3d(100.0, 100.0, 1.0), false);
  EXPECT_NEAR(yaw_adapt.theta, yaw_full.theta, 1e-6);
  EXPECT_NEAR(yaw_adapt.theta, 0.0, 0.01);

  // 3. NaN/Inf 配置与非有限信息矩阵防御（不得污染求解器）
  LocalFixedLagConfig bad_cfg;
  bad_cfg.enabled = true;
  bad_cfg.window_size = 4;
  bad_cfg.use_direct_tsdf_factors = false;
  bad_cfg.well_constrained_motion_scale = std::numeric_limits<double>::quiet_NaN();
  bad_cfg.unary_match_prior_weight = std::numeric_limits<double>::quiet_NaN();
  LocalFixedLagSmoother guarded(bad_cfg);
  EXPECT_NEAR(guarded.config().well_constrained_motion_scale, 0.08, 1e-9);
  EXPECT_NEAR(guarded.config().unary_match_prior_weight, 0.50, 1e-9);

  for (int i = 0; i < 4; ++i) {
    LocalSmootherNode node;
    node.kf_id = i;
    node.pose = Pose2{0.5 * static_cast<double>(i), 0.0, 0.0};
    node.match_obs_world = node.pose;
    node.match_info_world = Eigen::Vector3d(
      i == 2 ? std::numeric_limits<double>::infinity() : 50.0, 50.0, 100.0).asDiagonal();
    if (i > 0) {
      node.has_odom_edge = true;
      node.odom_rel_from_prev = Pose2{0.5, 0.0, 0.0};
      node.odom_info_local = Eigen::Vector3d(100.0, 100.0, 200.0).asDiagonal();
    }
    guarded.pushKeyframe(std::move(node));
  }
  const auto bad_res = guarded.optimize();
  (void)bad_res;
  for (const auto & nd : guarded.window()) {
    EXPECT_TRUE(std::isfinite(nd.pose.x));
    EXPECT_TRUE(std::isfinite(nd.pose.y));
    EXPECT_TRUE(std::isfinite(nd.pose.theta));
  }
}
