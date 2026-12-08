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

#include <chrono>
#include <cmath>
#include <vector>

#include "gtest/gtest.h"
#include "scan_slam/common/adaptive_threshold.hpp"
#include "scan_slam/mapper/pose_graph_2d.hpp"

using namespace sloc;  // NOLINT

TEST(PoseGraph2DTest, ClosedSquareLoopEliminatesDrift)
{
  // 构造 10m x 10m 闭环方框（40 步），里程计每步带明显旋转漂移
  std::vector<Pose2> gt;
  for (int i = 0; i < 10; ++i) {
    gt.emplace_back(i * 1.0, 0.0, 0.0);
  }
  for (int i = 0; i < 10; ++i) {
    gt.emplace_back(10.0, i * 1.0, kPi * 0.5);
  }
  for (int i = 0; i < 10; ++i) {
    gt.emplace_back(10.0 - i * 1.0, 10.0, kPi);
  }
  for (int i = 0; i < 10; ++i) {
    gt.emplace_back(0.0, 10.0 - i * 1.0, -kPi * 0.5);
  }

  PoseGraph2D graph;
  Pose2 drifted{0.0, 0.0, 0.0};
  graph.addNode(drifted, /*fixed=*/true);

  const Eigen::Matrix3d odom_info = Eigen::Vector3d(100.0, 100.0, 400.0).asDiagonal();
  for (std::size_t i = 1; i < gt.size(); ++i) {
    Pose2 rel = gt[i - 1].inverse() * gt[i];
    // 注入 2% 平移缩放误差与每步 +0.008 rad 航向漂移
    rel.x *= 1.02;
    rel.theta = wrap_angle(rel.theta + 0.008);
    drifted = drifted * rel;
    graph.addNode(drifted, false);
    graph.addEdge({static_cast<int>(i - 1), static_cast<int>(i), rel, odom_info, false});
  }

  // 优化前末节点漂移应大于 1.0m
  const Pose2 end_before = graph.nodePose(static_cast<int>(gt.size() - 1));
  const double err_before = std::hypot(
    end_before.x - gt.back().x, end_before.y - gt.back().y);
  EXPECT_GT(err_before, 1.0);

  // 加入从末节点回到 0 号节点的精确闭环约束
  const Pose2 loop_meas = gt.back().inverse() * gt.front();
  const Eigen::Matrix3d loop_info = Eigen::Vector3d(500.0, 500.0, 1000.0).asDiagonal();
  graph.addEdge({static_cast<int>(gt.size() - 1), 0, loop_meas, loop_info, true});

  PoseGraphOptions opt;
  opt.cauchy_delta = 20.0;  // 闭环初值误差较大时允许充分拉回
  const PoseGraphStats st = graph.optimize(opt);
  EXPECT_TRUE(st.converged);
  EXPECT_LT(st.final_cost, st.initial_cost * 0.1);

  const Pose2 end_after = graph.nodePose(static_cast<int>(gt.size() - 1));
  const double err_after = std::hypot(
    end_after.x - gt.back().x, end_after.y - gt.back().y);
  EXPECT_LT(err_after, 0.25);
}

TEST(PoseGraph2DTest, CauchyKernelSuppressesGrossOutlierLoop)
{
  auto build_graph = [](bool use_robust) {
      PoseGraph2D graph;
      const Eigen::Matrix3d info = Eigen::Vector3d(100.0, 100.0, 200.0).asDiagonal();
      for (int i = 0; i < 20; ++i) {
        graph.addNode(Pose2{static_cast<double>(i), 0.0, 0.0}, i == 0);
        if (i > 0) {
          graph.addEdge({i - 1, i, Pose2{1.0, 0.0, 0.0}, info, false});
        }
      }
      // 注入一条完全错误的 9.4m 假闭环边
      graph.addEdge({0, 19, Pose2{11.0, 5.0, 0.8}, info, use_robust});
      return graph;
    };

  PoseGraph2D g_robust = build_graph(true);
  PoseGraph2D g_plain = build_graph(false);

  PoseGraphOptions opt;
  opt.cauchy_delta = 1.0;
  (void)g_robust.optimize(opt);
  (void)g_plain.optimize(opt);

  const Pose2 p_robust = g_robust.nodePose(19);
  const Pose2 p_plain = g_plain.nodePose(19);
  const double err_robust = std::hypot(p_robust.x - 19.0, p_robust.y);
  const double err_plain = std::hypot(p_plain.x - 19.0, p_plain.y);

  // 无鲁棒核时全图被拉偏 >4m，启用 Cauchy 后误差压缩超过 85%
  EXPECT_GT(err_plain, 4.0);
  EXPECT_LT(err_robust, 0.75);
  EXPECT_LT(std::abs(wrap_angle(p_robust.theta)), 0.1);
}

TEST(PoseGraph2DTest, Large500NodeLoopClosureConvergesCleanly)
{
  PoseGraph2D g;
  constexpr int kN = 500;
  constexpr double kRadius = 40.0;
  std::vector<Pose2> gt;
  gt.reserve(kN);
  for (int i = 0; i < kN; ++i) {
    const double ang = kTwoPi * static_cast<double>(i) / static_cast<double>(kN);
    gt.emplace_back(kRadius * std::cos(ang), kRadius * std::sin(ang), wrap_angle(ang + 0.5 * kPi));
  }

  Pose2 odom = gt[0];
  g.addNode(odom, true);
  const Eigen::Matrix3d info_odom = Eigen::Vector3d(100.0, 100.0, 200.0).asDiagonal();
  for (int i = 1; i < kN; ++i) {
    Pose2 d = gt[i - 1].inverse() * gt[i];
    d.x *= 1.015;
    d.theta = wrap_angle(d.theta + 0.002);
    odom = odom * d;
    g.addNode(odom, false);
    g.addEdge({i - 1, i, d, info_odom, false});
  }
  const Pose2 loop_meas = gt[kN - 1].inverse() * gt[0];
  g.addEdge({kN - 1, 0, loop_meas, Eigen::Vector3d(200.0, 200.0, 400.0).asDiagonal(), true});

  PoseGraphOptions opt;
  opt.max_iterations = 50;
  const auto st = g.optimize(opt);
  EXPECT_TRUE(st.converged);
  EXPECT_LT(st.final_cost, st.initial_cost * 0.05);
  const Pose2 p_end = g.nodePose(kN - 1);
  EXPECT_LT(std::hypot(p_end.x - gt[kN - 1].x, p_end.y - gt[kN - 1].y), 0.35);
}

TEST(PoseGraph2DTest, PcmRejectsIsolatedOutlierLoopEdge)
{
  // 构造 8 节点闭环链（含小漂移），加入 3 条成对一致真闭环 + 1 条 5m/90° 离群误闭环
  sloc::PoseGraph2D g;
  const std::vector<sloc::Pose2> gt = {
    {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {3.0, 0.0, 0.0},
    {3.0, 1.0, 0.0}, {2.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}
  };
  for (std::size_t i = 0; i < gt.size(); ++i) {
    // 注入轻微累计漂移作为初值
    const double drift = 0.03 * static_cast<double>(i);
    g.addNode(sloc::Pose2(gt[i].x + drift, gt[i].y, gt[i].theta), i == 0u);
  }
  const Eigen::Matrix3d odom_info = Eigen::Matrix3d::Identity() * 100.0;
  for (std::size_t i = 1; i < gt.size(); ++i) {
    sloc::PoseEdge2D e;
    e.from_id = static_cast<int>(i - 1u);
    e.to_id = static_cast<int>(i);
    e.measurement = gt[i - 1u].inverse() * gt[i];
    e.information = odom_info;
    e.is_loop_closure = false;
    g.addEdge(e);
  }
  const Eigen::Matrix3d loop_info = Eigen::Matrix3d::Identity() * 400.0;
  auto add_loop = [&](int u, int v, const sloc::Pose2 & z) {
      sloc::PoseEdge2D e;
      e.from_id = u;
      e.to_id = v;
      e.measurement = z;
      e.information = loop_info;
      e.is_loop_closure = true;
      g.addEdge(e);
    };
  // 3 条成对一致真闭环
  add_loop(0, 7, gt[0].inverse() * gt[7]);
  add_loop(1, 6, gt[1].inverse() * gt[6]);
  add_loop(2, 5, gt[2].inverse() * gt[5]);
  // 1 条严重离群误闭环（偏差 5m / 90°）
  add_loop(0, 6, sloc::Pose2(5.0, -4.0, 1.57));

  sloc::PoseGraphOptions opt;
  opt.max_iterations = 40;
  (void)g.optimize(opt);

  for (std::size_t i = 0; i < gt.size(); ++i) {
    const auto p = g.nodePose(static_cast<int>(i));
    EXPECT_LT(std::hypot(p.x - gt[i].x, p.y - gt[i].y), 0.03);
    EXPECT_LT(std::abs(sloc::wrap_angle(p.theta - gt[i].theta)), 0.03);
  }
}

TEST(PoseGraph2DTest, MultiFrameConfirmedLargeLoopPullsBackMultiMeterDrift)
{
  // 构造 12 节点开环链，末端累计 6.0m 漂移；普通局部 Cauchy(1.0) 会压死大残差，
  // 而 multi_frame_confirmed=true 经两阶段 GNC 渐进拉合后应显著闭合大环路。
  sloc::PoseGraph2D g;
  const int N = 12;
  for (int i = 0; i < N; ++i) {
    const double drift = (6.0 * static_cast<double>(i)) / static_cast<double>(N - 1);
    g.addNode(sloc::Pose2(static_cast<double>(i) + drift, 0.0, 0.0), i == 0);
  }
  const Eigen::Matrix3d odom_info = Eigen::Matrix3d::Identity() * 20.0;
  for (int i = 1; i < N; ++i) {
    sloc::PoseEdge2D e;
    e.from_id = i - 1;
    e.to_id = i;
    e.measurement = sloc::Pose2(1.0, 0.0, 0.0);
    e.information = odom_info;
    e.is_loop_closure = false;
    g.addEdge(e);
  }

  sloc::PoseEdge2D loop;
  loop.from_id = 0;
  loop.to_id = N - 1;
  loop.measurement = sloc::Pose2(static_cast<double>(N - 1), 0.0, 0.0);
  loop.information = Eigen::Matrix3d::Identity() * 400.0;
  loop.is_loop_closure = true;
  loop.multi_frame_confirmed = true;
  g.addEdge(loop);

  sloc::PoseGraphOptions opt;
  opt.cauchy_delta = 1.0;
  opt.max_iterations = 60;
  const auto stats = g.optimize(opt);
  EXPECT_TRUE(stats.converged);

  const auto p_end = g.nodePose(N - 1);
  EXPECT_LT(std::abs(p_end.x - static_cast<double>(N - 1)), 0.15);
}

TEST(PoseGraph2DTest, OptimizeLocalSpanSolvesWindowAndPropagatesTail)
{
  PoseGraph2D g;
  for (int i = 0; i < 12; ++i) {
    g.addNode(Pose2(static_cast<double>(i), 0.0, 0.0), i == 0);
    if (i > 0) {
      PoseEdge2D e;
      e.from_id = i - 1;
      e.to_id = i;
      e.measurement = Pose2(1.0, 0.0, 0.0);
      e.information = Eigen::Matrix3d::Identity() * 100.0;
      g.addEdge(e);
    }
  }
  // 在 [4, 8] 局部窗口注入闭环约束：要求节点 8 相对节点 4 仅前进 3.6m（而非 4.0m）
  PoseEdge2D loop;
  loop.from_id = 4;
  loop.to_id = 8;
  loop.measurement = Pose2(3.6, 0.0, 0.0);
  loop.information = Eigen::Matrix3d::Identity() * 400.0;
  loop.is_loop_closure = true;
  g.addEdge(loop);

  const PoseGraphStats st = g.optimizeLocalSpan(4, 8);
  EXPECT_LT(st.final_cost, st.initial_cost);
  // 节点 0..4 冻结不动，节点 8 显著向 7.6 收敛，尾部节点 9..11 同步刚性跟随
  EXPECT_NEAR(g.nodePose(4).x, 4.0, 1e-6);
  EXPECT_LT(g.nodePose(8).x, 7.90);
  EXPECT_NEAR(g.nodePose(11).x - g.nodePose(8).x, 3.0, 1e-4);
}

TEST(PoseGraph2DTest, JointCalibRecoversWheelScaleStraightYawAndImuBias)
{
  constexpr int kN = 40;
  constexpr double kStep = 1.0;
  constexpr double kDt = 0.5;
  constexpr double kTrueScaleDelta = 0.03;               // +3% 轮速线尺度偏差
  constexpr double kTrueStraightYaw = 0.0008726646;      // +5.0 deg / 100 m
  constexpr double kTrueImuBias = 0.004;                 // +0.004 rad/s 残余零偏

  std::vector<Pose2> gt;
  gt.reserve(kN);
  Pose2 cur(0.0, 0.0, 0.0);
  gt.push_back(cur);
  for (int i = 1; i < kN; ++i) {
    const double dth = (i % 10 == 0) ? (0.5 * kPi) : 0.0;
    cur = cur * Pose2(kStep, 0.0, dth);
    gt.push_back(cur);
  }

  PoseGraph2D g;
  for (int i = 0; i < kN; ++i) {
    // 略带初始位姿扰动
    const Pose2 noisy(
      gt[static_cast<std::size_t>(i)].x + (i > 0 ? 0.02 : 0.0),
      gt[static_cast<std::size_t>(i)].y - (i > 0 ? 0.02 : 0.0),
      gt[static_cast<std::size_t>(i)].theta);
    g.addNode(noisy, i == 0);
  }

  const Eigen::Matrix3d scan_info = Eigen::Vector3d(200.0, 200.0, 400.0).asDiagonal();
  const Eigen::Matrix3d odom_info = Eigen::Vector3d(40.0, 40.0, 200.0).asDiagonal();
  Eigen::Matrix3d imu_info = Eigen::Matrix3d::Zero();
  imu_info(2, 2) = 100.0;

  for (int i = 1; i < kN; ++i) {
    const Pose2 rel = gt[static_cast<std::size_t>(i - 1)].inverse() *
      gt[static_cast<std::size_t>(i)];

    // 1) 激光配准顺序边 (kGeneric)
    PoseEdge2D sm_e;
    sm_e.from_id = i - 1;
    sm_e.to_id = i;
    sm_e.measurement = rel;
    sm_e.information = scan_info;
    sm_e.kind = PoseEdgeKind::kGeneric;
    g.addEdge(sm_e);

    // 2) 原始轮速因子 (kRawOdom): 带尺度偏差与直行偏航偏差
    PoseEdge2D odom_e;
    odom_e.from_id = i - 1;
    odom_e.to_id = i;
    odom_e.measurement = Pose2(
      rel.x / (1.0 + kTrueScaleDelta),
      rel.y / (1.0 + kTrueScaleDelta),
      wrap_angle(rel.theta + kTrueStraightYaw * kStep));
    odom_e.information = odom_info;
    odom_e.kind = PoseEdgeKind::kRawOdom;
    odom_e.odom_forward_m = kStep;
    g.addEdge(odom_e);

    // 3) IMU 航向预积分因子 (kImuYaw): 带残余陀螺零偏
    PoseEdge2D imu_e;
    imu_e.from_id = i - 1;
    imu_e.to_id = i;
    imu_e.measurement = Pose2(0.0, 0.0, wrap_angle(rel.theta + kTrueImuBias * kDt));
    imu_e.information = imu_info;
    imu_e.kind = PoseEdgeKind::kImuYaw;
    imu_e.imu_dt_s = kDt;
    g.addEdge(imu_e);
  }

  // 闭环边
  PoseEdge2D loop_e;
  loop_e.from_id = kN - 1;
  loop_e.to_id = 0;
  loop_e.measurement = gt.back().inverse() * gt.front();
  loop_e.information = Eigen::Vector3d(300.0, 300.0, 600.0).asDiagonal();
  loop_e.is_loop_closure = true;
  g.addEdge(loop_e);

  // 关闭联合标定（lite 档）时保持零开销、不更新标定状态
  PoseGraphOptions opt_off;
  opt_off.enable_joint_calib_opt = false;
  PoseGraph2D g_off = g;
  const auto st_off = g_off.optimize(opt_off);
  EXPECT_TRUE(st_off.converged);
  EXPECT_FALSE(g_off.jointCalibState().valid);

  // 开启联合标定（pro/max 档）时应精确反推出三项偏置且后验标准差显著小于先验
  PoseGraphOptions opt_on;
  opt_on.enable_joint_calib_opt = true;
  const auto st_on = g.optimize(opt_on);
  EXPECT_TRUE(st_on.converged);
  const auto & cs = g.jointCalibState();
  EXPECT_TRUE(cs.valid);
  EXPECT_NEAR(cs.wheel_scale_delta, kTrueScaleDelta, 0.005);
  EXPECT_NEAR(cs.wheel_straight_yaw_rad_per_m, kTrueStraightYaw, 0.0002);
  EXPECT_NEAR(cs.imu_gyro_bias_delta, kTrueImuBias, 0.0008);
  EXPECT_GT(cs.wheel_scale_std, 0.0);
  EXPECT_LT(cs.wheel_scale_std, opt_on.calib_wheel_scale_prior_std);
  EXPECT_GT(cs.wheel_straight_yaw_std, 0.0);
  EXPECT_LT(cs.wheel_straight_yaw_std, opt_on.calib_wheel_yaw_prior_std);
  EXPECT_GT(cs.imu_gyro_bias_std, 0.0);
  EXPECT_LT(cs.imu_gyro_bias_std, opt_on.calib_imu_bias_prior_std);
}

TEST(PoseGraph2DTest, SubmapCondensedOptimizationClosesLarge2000NodeLoopAccurately)
{
  // 构造 2,000 节点 / 50 子图（40 关键帧/子图）的大型闭合矩形环路，注入累计漂移与跨子图闭环边
  constexpr int kNumSubmaps = 50;
  constexpr int kKfsPerSubmap = 40;
  constexpr int kTotalNodes = kNumSubmaps * kKfsPerSubmap;
  constexpr double kStepM = 0.25;

  std::vector<Pose2> gt(static_cast<std::size_t>(kTotalNodes));
  gt[0] = Pose2(0.0, 0.0, 0.0);
  for (int i = 1; i < kTotalNodes; ++i) {
    double dth = 0.0;
    if (i == 500 || i == 1000 || i == 1500) {
      dth = kPi * 0.5;
    }
    gt[static_cast<std::size_t>(i)] = gt[static_cast<std::size_t>(i - 1)] * Pose2(kStepM, 0.0, dth);
  }

  PoseGraph2D g_sub;
  PoseGraph2D g_full;
  std::vector<int> anchors;
  Pose2 drifted(0.0, 0.0, 0.0);
  for (int i = 0; i < kTotalNodes; ++i) {
    if (i > 0) {
      const Pose2 rel_gt = gt[static_cast<std::size_t>(i - 1)].inverse() *
        gt[static_cast<std::size_t>(i)];
      // 注入小幅连续航向与尺度漂移
      const Pose2 rel_noisy(rel_gt.x * 1.002, rel_gt.y, wrap_angle(rel_gt.theta + 0.0004));
      drifted = drifted * rel_noisy;
    }
    const bool fix = (i == 0);
    (void)g_sub.addNode(drifted, fix);
    (void)g_full.addNode(drifted, fix);
    if (i % kKfsPerSubmap == 0) {
      anchors.push_back(i);
    }
    if (i > 0) {
      PoseEdge2D e;
      e.from_id = i - 1;
      e.to_id = i;
      e.measurement = g_sub.nodePose(i - 1).inverse() * g_sub.nodePose(i);
      e.information = Eigen::Vector3d(100.0, 100.0, 400.0).asDiagonal();
      g_sub.addEdge(e);
      g_full.addEdge(e);
    }
  }

  // 在末子图非锚点关键帧与首子图非锚点关键帧之间添加跨子图闭环边（验证 SE(2) 伴随变换与非锚点偏置）
  const int loop_from = 15;
  const int loop_to = kTotalNodes - 10;
  PoseEdge2D loop_e;
  loop_e.from_id = loop_from;
  loop_e.to_id = loop_to;
  loop_e.measurement = gt[static_cast<std::size_t>(loop_from)].inverse() *
    gt[static_cast<std::size_t>(loop_to)];
  loop_e.information = Eigen::Vector3d(200.0, 200.0, 800.0).asDiagonal();
  loop_e.is_loop_closure = true;
  loop_e.multi_frame_confirmed = true;
  g_sub.addEdge(loop_e);
  g_full.addEdge(loop_e);

  // 记录优化前子图内部相对位姿，验证优化后子图内刚性完全保持
  const Pose2 intra_before = g_sub.nodePose(anchors[10]).inverse() * g_sub.nodePose(anchors[10] + 17);

  const auto t0 = std::chrono::steady_clock::now();
  const PoseGraphStats st_sub = g_sub.optimizeSubmapCondensed(anchors);
  const auto t1 = std::chrono::steady_clock::now();
  const double sub_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const PoseGraphStats st_full = g_full.optimize();
  EXPECT_TRUE(st_sub.converged);
  EXPECT_TRUE(st_full.converged);

  // 验证闭环残差闭合至毫米级
  const Pose2 closed_meas = g_sub.nodePose(loop_from).inverse() * g_sub.nodePose(loop_to);
  const Pose2 closed_err = loop_e.measurement.inverse() * closed_meas;
  EXPECT_LT(std::hypot(closed_err.x, closed_err.y), 0.05);
  EXPECT_LT(std::abs(wrap_angle(closed_err.theta)), 0.01);

  // 验证子图内部刚性相对变换严格保持不变
  const Pose2 intra_after = g_sub.nodePose(anchors[10]).inverse() * g_sub.nodePose(anchors[10] + 17);
  EXPECT_NEAR(intra_after.x, intra_before.x, 1e-10);
  EXPECT_NEAR(intra_after.y, intra_before.y, 1e-10);
  EXPECT_NEAR(wrap_angle(intra_after.theta - intra_before.theta), 0.0, 1e-10);

  // 2,000 节点凝聚至 50 子图求解应在毫秒级完成
  EXPECT_LT(sub_ms, 50.0);
}

TEST(PoseGraph2DTest, GncTlsRejectsHalfCorruptedLoopOutliersToZeroWeight)
{
  // 构造 20 节点闭合方环（带温和里程计漂移），注入 4 条真回环 + 4 条 5m 级强误回环（50% 污染）
  PoseGraph2D g;
  std::vector<Pose2> gt;
  for (int i = 0; i < 20; ++i) {
    const double a = static_cast<double>(i) * (2.0 * 3.141592653589793 / 20.0);
    gt.emplace_back(5.0 * std::cos(a), 5.0 * std::sin(a), wrap_angle(a + 1.5707963));
    const double drift_x = 0.015 * static_cast<double>(i);
    const double drift_y = -0.01 * static_cast<double>(i);
    g.addNode(Pose2(gt.back().x + drift_x, gt.back().y + drift_y, gt.back().theta), i == 0);
  }
  for (int i = 0; i < 19; ++i) {
    PoseEdge2D oe;
    oe.from_id = i;
    oe.to_id = i + 1;
    oe.measurement = gt[static_cast<std::size_t>(i)].inverse() *
      gt[static_cast<std::size_t>(i + 1)];
    oe.information = Eigen::Matrix3d::Identity() * 100.0;
    g.addEdge(oe);
  }
  // 4 条真回环
  for (int k = 0; k < 4; ++k) {
    PoseEdge2D le;
    le.from_id = k;
    le.to_id = 16 + k;
    le.measurement = gt[static_cast<std::size_t>(le.from_id)].inverse() *
      gt[static_cast<std::size_t>(le.to_id)];
    le.information = Eigen::Matrix3d::Identity() * 200.0;
    le.is_loop_closure = true;
    g.addEdge(le);
  }
  // 4 条 5m 级强误回环（50% 污染）
  for (int k = 0; k < 4; ++k) {
    PoseEdge2D bad;
    bad.from_id = 2 + k;
    bad.to_id = 12 + k;
    bad.measurement = Pose2(5.0, -4.0, 1.2);
    bad.information = Eigen::Matrix3d::Identity() * 200.0;
    bad.is_loop_closure = true;
    g.addEdge(bad);
  }

  PoseGraphOptions opt;
  opt.use_gnc_tls = true;
  opt.gnc_barc2 = 9.0;
  opt.gnc_div_factor = 1.4;
  opt.gnc_max_outer_iters = 16;
  const auto stats = g.optimize(opt);
  EXPECT_TRUE(stats.converged);
  EXPECT_EQ(stats.gnc_rejected_loops, 4u);

  double max_err = 0.0;
  for (std::size_t i = 0; i < gt.size(); ++i) {
    const Pose2 est = g.nodePose(static_cast<int>(i));
    max_err = std::max(max_err, std::hypot(est.x - gt[i].x, est.y - gt[i].y));
  }
  EXPECT_LT(max_err, 0.03);
}

TEST(PoseGraph2DTest, AdaptiveThresholdAdaptsToSmallAndLargeMotionDeviations)
{
  AdaptiveThreshold at(0.40, 0.15, 0.80, 0.05);
  EXPECT_NEAR(at.computeThreshold(), 0.40, 1e-6);

  // 连续输入小偏差 (0.06 m)，阈值应自动收紧逼近下界
  for (int i = 0; i < 40; ++i) {
    at.updateModelDeviation(0.06);
  }
  EXPECT_LT(at.computeThreshold(), 0.22);
  EXPECT_GE(at.computeThreshold(), 0.15);

  // 重置后连续输入大偏差 (0.30 m)，阈值应自动放宽并受上界约束
  at.reset();
  for (int i = 0; i < 40; ++i) {
    at.updateModelDeviation(0.30);
  }
  EXPECT_GT(at.computeThreshold(), 0.70);
  EXPECT_LE(at.computeThreshold(), 0.80);
}

TEST(PoseGraph2DTest, GncTlsDormancyFastPathAndGlobalLoopRevival)
{
  // 构造 60 节点闭合环，注入 1 条 5m 级持续误回环，验证连续 2 次判拒后休眠、
  // 第 3 次走快路径（零判拒），新增跨度 >= 50 的多帧确认全局回环后自动唤醒重评
  PoseGraph2D g;
  std::vector<Pose2> gt;
  for (int i = 0; i < 60; ++i) {
    const double a = static_cast<double>(i) * (2.0 * 3.141592653589793 / 60.0);
    gt.emplace_back(10.0 * std::cos(a), 10.0 * std::sin(a), wrap_angle(a + 1.5707963));
    g.addNode(gt.back(), i == 0);
  }
  for (int i = 0; i < 59; ++i) {
    PoseEdge2D oe;
    oe.from_id = i;
    oe.to_id = i + 1;
    oe.measurement = gt[static_cast<std::size_t>(i)].inverse() *
      gt[static_cast<std::size_t>(i + 1)];
    oe.information = Eigen::Matrix3d::Identity() * 100.0;
    g.addEdge(oe);
  }
  PoseEdge2D bad;
  bad.from_id = 5;
  bad.to_id = 30;
  bad.measurement = Pose2(6.0, -5.0, 1.4);
  bad.information = Eigen::Matrix3d::Identity() * 200.0;
  bad.is_loop_closure = true;
  g.addEdge(bad);

  PoseGraphOptions opt;
  opt.use_gnc_tls = true;
  opt.gnc_barc2 = 9.0;
  opt.gnc_dormant_after = 2;

  const auto st1 = g.optimize(opt);
  ASSERT_EQ(st1.gnc_rejected_loops, 1u);
  ASSERT_EQ(st1.gnc_rejected_details.size(), 1u);
  EXPECT_EQ(st1.gnc_rejected_details[0].from_id, 5);
  EXPECT_EQ(st1.gnc_rejected_details[0].to_id, 30);
  EXPECT_GT(st1.gnc_rejected_details[0].maha_residual, 10.0);
  EXPECT_FALSE(st1.gnc_rejected_details[0].multi_frame_confirmed);
  EXPECT_FALSE(st1.gnc_rejected_details[0].newly_dormant);

  const auto st2 = g.optimize(opt);
  ASSERT_EQ(st2.gnc_rejected_loops, 1u);
  ASSERT_EQ(st2.gnc_rejected_details.size(), 1u);
  EXPECT_TRUE(st2.gnc_rejected_details[0].newly_dormant);

  // 第 3 次优化应直接跳过休眠边进入快路径，不再重复退火判拒
  const auto st3 = g.optimize(opt);
  EXPECT_TRUE(st3.converged);
  EXPECT_EQ(st3.gnc_rejected_loops, 0u);
  EXPECT_TRUE(st3.gnc_rejected_details.empty());

  // 新增跨度 >= 50 的多帧确认全局真回环，自动唤醒休眠边重新评估
  PoseEdge2D global_good;
  global_good.from_id = 2;
  global_good.to_id = 58;
  global_good.measurement = gt[2].inverse() * gt[58];
  global_good.information = Eigen::Matrix3d::Identity() * 200.0;
  global_good.is_loop_closure = true;
  global_good.multi_frame_confirmed = true;
  g.addEdge(global_good);

  const auto st4 = g.optimize(opt);
  EXPECT_EQ(st4.gnc_rejected_loops, 1u);
  ASSERT_EQ(st4.gnc_rejected_details.size(), 1u);
  EXPECT_EQ(st4.gnc_rejected_details[0].from_id, 5);
  EXPECT_EQ(st4.gnc_rejected_details[0].to_id, 30);
  EXPECT_FALSE(st4.gnc_rejected_details[0].newly_dormant);
}

TEST(PoseGraph2DTest, GncTlsSubmapCondensedPropagatesDormancyAndRemapsDiagnostics)
{
  // 验证 optimizeSubmapCondensed 能将判拒明细映射回原始关键帧 ID 并双向同步休眠状态
  PoseGraph2D g;
  std::vector<Pose2> gt;
  for (int i = 0; i < 40; ++i) {
    const double a = static_cast<double>(i) * (2.0 * 3.141592653589793 / 40.0);
    gt.emplace_back(8.0 * std::cos(a), 8.0 * std::sin(a), wrap_angle(a + 1.5707963));
    g.addNode(gt.back(), i == 0);
  }
  for (int i = 0; i < 39; ++i) {
    PoseEdge2D oe;
    oe.from_id = i;
    oe.to_id = i + 1;
    oe.measurement = gt[static_cast<std::size_t>(i)].inverse() *
      gt[static_cast<std::size_t>(i + 1)];
    oe.information = Eigen::Matrix3d::Identity() * 100.0;
    g.addEdge(oe);
  }
  PoseEdge2D bad;
  bad.from_id = 7;
  bad.to_id = 28;
  bad.measurement = Pose2(5.0, -4.0, 1.1);
  bad.information = Eigen::Matrix3d::Identity() * 200.0;
  bad.is_loop_closure = true;
  g.addEdge(bad);

  const std::vector<int> anchors = {0, 10, 20, 30};
  PoseGraphOptions opt;
  opt.use_gnc_tls = true;
  opt.gnc_barc2 = 9.0;
  opt.gnc_dormant_after = 2;

  const auto st1 = g.optimizeSubmapCondensed(anchors, opt);
  ASSERT_EQ(st1.gnc_rejected_loops, 1u);
  ASSERT_EQ(st1.gnc_rejected_details.size(), 1u);
  EXPECT_EQ(st1.gnc_rejected_details[0].from_id, 7);
  EXPECT_EQ(st1.gnc_rejected_details[0].to_id, 28);
  EXPECT_FALSE(st1.gnc_rejected_details[0].newly_dormant);

  const auto st2 = g.optimizeSubmapCondensed(anchors, opt);
  ASSERT_EQ(st2.gnc_rejected_loops, 1u);
  ASSERT_EQ(st2.gnc_rejected_details.size(), 1u);
  EXPECT_EQ(st2.gnc_rejected_details[0].from_id, 7);
  EXPECT_EQ(st2.gnc_rejected_details[0].to_id, 28);
  EXPECT_TRUE(st2.gnc_rejected_details[0].newly_dormant);

  // 第 3 次凝聚优化应直接走快路径，不再重复判拒
  const auto st3 = g.optimizeSubmapCondensed(anchors, opt);
  EXPECT_TRUE(st3.converged);
  EXPECT_EQ(st3.gnc_rejected_loops, 0u);
  EXPECT_TRUE(st3.gnc_rejected_details.empty());
}

TEST(PoseGraph2DTest, SyncGncStateFromPersistsDormancyAcrossCopiedGraphs)
{
  // 模拟后台异步线程每次从持久化 worker_graph 拷贝局部副本 g 并追加新边后优化，
  // 验证 syncGncStateFrom 能将连续判拒计数与休眠状态写回持久化图
  PoseGraph2D worker_graph;
  std::vector<Pose2> gt;
  for (int i = 0; i < 40; ++i) {
    const double a = static_cast<double>(i) * (2.0 * 3.141592653589793 / 40.0);
    gt.emplace_back(8.0 * std::cos(a), 8.0 * std::sin(a), wrap_angle(a + 1.5707963));
    worker_graph.addNode(gt.back(), i == 0);
  }
  for (int i = 0; i < 39; ++i) {
    PoseEdge2D oe;
    oe.from_id = i;
    oe.to_id = i + 1;
    oe.measurement = gt[static_cast<std::size_t>(i)].inverse() *
      gt[static_cast<std::size_t>(i + 1)];
    oe.information = Eigen::Matrix3d::Identity() * 1000.0;
    worker_graph.addEdge(oe);
  }
  PoseEdge2D bad;
  bad.from_id = 6;
  bad.to_id = 26;
  bad.measurement = Pose2(5.0, -4.0, 1.1);
  bad.information = Eigen::Matrix3d::Identity() * 20.0;
  bad.is_loop_closure = true;
  worker_graph.addEdge(bad);

  const std::vector<int> anchors = {0, 10, 20, 30};
  PoseGraphOptions opt;
  opt.use_gnc_tls = true;
  opt.gnc_barc2 = 9.0;
  opt.gnc_dormant_after = 2;

  for (int round = 1; round <= 3; ++round) {
    PoseGraph2D local_copy = worker_graph;
    PoseEdge2D good;
    good.from_id = round;
    good.to_id = 35 + round;
    good.measurement = gt[static_cast<std::size_t>(good.from_id)].inverse() *
      gt[static_cast<std::size_t>(good.to_id)];
    good.information = Eigen::Matrix3d::Identity() * 200.0;
    good.is_loop_closure = true;
    local_copy.addEdge(good);

    const auto st = local_copy.optimizeSubmapCondensed(anchors, opt);
    worker_graph.syncGncStateFrom(local_copy);
    if (round < 3) {
      EXPECT_EQ(st.gnc_rejected_loops, 1u);
      ASSERT_EQ(st.gnc_rejected_details.size(), 1u);
      EXPECT_EQ(st.gnc_rejected_details[0].from_id, 6);
      EXPECT_EQ(st.gnc_rejected_details[0].to_id, 26);
      EXPECT_EQ(st.gnc_rejected_details[0].newly_dormant, round == 2);
    } else {
      EXPECT_EQ(st.gnc_rejected_loops, 0u);
      EXPECT_TRUE(st.gnc_rejected_details.empty());
    }
  }
}

TEST(PoseGraph2DTest, GncTlsDefaultSteadyStateFastPathAndReviveCooldown)
{
  // 验证默认配置已启用 GNC-TLS（barc2 = 25.0），大漂移真回环经两阶段快路径零误杀，
  // 且连续密集重访回环在 50 关键帧冷却窗口内不会反复唤醒已休眠离群边。
  const PoseGraphOptions def_opt;
  EXPECT_TRUE(def_opt.use_gnc_tls);
  EXPECT_DOUBLE_EQ(def_opt.gnc_barc2, 25.0);

  PoseGraph2D g;
  std::vector<Pose2> gt;
  for (int i = 0; i < 120; ++i) {
    const double a = static_cast<double>(i) * (2.0 * 3.141592653589793 / 120.0);
    gt.emplace_back(12.0 * std::cos(a), 12.0 * std::sin(a), wrap_angle(a + 1.5707963));
    g.addNode(gt.back(), i == 0);
  }
  for (int i = 0; i < 119; ++i) {
    PoseEdge2D oe;
    oe.from_id = i;
    oe.to_id = i + 1;
    oe.measurement = gt[static_cast<std::size_t>(i)].inverse() *
      gt[static_cast<std::size_t>(i + 1)];
    oe.information = Eigen::Matrix3d::Identity() * 100.0;
    g.addEdge(oe);
  }
  // 注入 1 条 6m 级离群回环，2 次优化后应进入休眠
  PoseEdge2D bad;
  bad.from_id = 5;
  bad.to_id = 55;
  bad.measurement = Pose2(6.0, -5.0, 1.4);
  bad.information = Eigen::Matrix3d::Identity() * 200.0;
  bad.is_loop_closure = true;
  g.addEdge(bad);

  const auto st1 = g.optimize(def_opt);
  EXPECT_EQ(st1.gnc_rejected_loops, 1u);
  const auto st2 = g.optimize(def_opt);
  EXPECT_EQ(st2.gnc_rejected_loops, 1u);
  ASSERT_EQ(st2.gnc_rejected_details.size(), 1u);
  EXPECT_TRUE(st2.gnc_rejected_details[0].newly_dormant);

  // 首条大跨度确认真回环（to_id = 60）允许唤醒一次重评
  PoseEdge2D good1;
  good1.from_id = 2;
  good1.to_id = 60;
  good1.measurement = gt[2].inverse() * gt[60];
  good1.information = Eigen::Matrix3d::Identity() * 200.0;
  good1.is_loop_closure = true;
  good1.multi_frame_confirmed = true;
  g.addEdge(good1);
  EXPECT_EQ(g.optimize(def_opt).gnc_rejected_loops, 1u);
  EXPECT_EQ(g.optimize(def_opt).gnc_rejected_loops, 1u);  // 再次进入休眠

  // 冷却窗口内（to_id = 65，距上次唤醒 < 50）新增大跨度真回环不应反复唤醒休眠离群边
  PoseEdge2D good2;
  good2.from_id = 4;
  good2.to_id = 65;
  good2.measurement = gt[4].inverse() * gt[65];
  good2.information = Eigen::Matrix3d::Identity() * 200.0;
  good2.is_loop_closure = true;
  good2.multi_frame_confirmed = true;
  g.addEdge(good2);
  const auto st_cool = g.optimize(def_opt);
  EXPECT_TRUE(st_cool.converged);
  EXPECT_EQ(st_cool.gnc_rejected_loops, 0u);

  // 超过 50 关键帧冷却窗口（to_id = 115）后再次允许唤醒重评
  PoseEdge2D good3;
  good3.from_id = 10;
  good3.to_id = 115;
  good3.measurement = gt[10].inverse() * gt[115];
  good3.information = Eigen::Matrix3d::Identity() * 200.0;
  good3.is_loop_closure = true;
  good3.multi_frame_confirmed = true;
  g.addEdge(good3);
  EXPECT_EQ(g.optimize(def_opt).gnc_rejected_loops, 1u);
}
