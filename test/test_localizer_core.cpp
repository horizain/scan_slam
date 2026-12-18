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

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/localizer/localizer_core.hpp"
#include "scan_slam/matching/matchers.hpp"

namespace
{

class ScriptedMatcher : public sloc::Matcher {
public:
  sloc::MatchResult next_result{};
  bool offset_from_prior{false};
  sloc::Pose2 prior_offset{};

  sloc::MatchResult match(
    const sloc::MapField &, const sloc::Pose2 & prior,
    const sloc::Scan &, const sloc::MatchOptions &) const override
  {
    sloc::MatchResult r = next_result;
    if (offset_from_prior) {
      r.pose = sloc::Pose2(
        prior.x + prior_offset.x,
        prior.y + prior_offset.y,
        sloc::wrap_angle(prior.theta + prior_offset.theta));
    }
    return r;
  }
};

class HypothesisAwareMatcher : public sloc::Matcher {
public:
  sloc::Pose2 true_pose{};

  sloc::MatchResult match(
    const sloc::MapField &, const sloc::Pose2 & prior,
    const sloc::Scan &, const sloc::MatchOptions &) const override
  {
    sloc::MatchResult r;
    const double d = std::hypot(prior.x - true_pose.x, prior.y - true_pose.y);
    const double da = std::abs(sloc::wrap_angle(prior.theta - true_pose.theta));
    if (d < 0.5 && da < 0.3) {
      r.valid = true;
      r.pose = true_pose;
      r.score = 0.92;
      r.inlier_ratio = 0.95;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
    } else {
      r.valid = true;
      r.pose = prior;
      r.score = 0.15;
      r.inlier_ratio = 0.20;
      r.covariance = sloc::Cov3::Identity() * 0.5;
    }
    return r;
  }
};

struct WarehouseFixture
{
  sloc::OccupancyGrid grid;
  std::shared_ptr<sloc::MapField> field;

  WarehouseFixture()
  {
    grid = sloc::sim::make_warehouse(0.05);
    field = std::make_shared<sloc::MapField>();
    field->build(grid, 0.20);
  }
};

const WarehouseFixture & shared_warehouse()
{
  static const WarehouseFixture kFixture;
  return kFixture;
}

sloc::Scan make_dummy_scan()
{
  sloc::Scan s;
  s.points.emplace_back(1.0, 0.0);
  s.points.emplace_back(0.0, 1.0);
  s.points.emplace_back(-1.0, 0.0);
  return s;
}

TEST(LocalizerCoreTest, AllFiveMatchersTrackWithZeroFalseRejections)
{
  const auto & wf = shared_warehouse();
  const std::vector<std::string> names = {
    "correlative", "field_gn", "icp_p2p", "ndt", "composed"
  };

  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.0;

  for (const auto & name : names) {
    SCOPED_TRACE("matcher=" + name);
    auto matcher = sloc::make_matcher(name, &wf.grid, 0.5);
    ASSERT_NE(matcher, nullptr);

    sloc::CoreConfig cfg;
    cfg.match_opt.window_lin = 0.20;
    cfg.match_opt.window_ang = 0.12;
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(matcher);

    std::mt19937 rng(123);
    sloc::Pose2 gt(10.0, 8.5, 0.3);
    core.on_odom(gt);
    core.set_initial_pose(gt);
    ASSERT_EQ(core.state(), sloc::LocState::TRACKING);

    for (int step = 0; step < 5; ++step) {
      gt = gt * sloc::Pose2(0.15, 0.0, 0.02);
      core.on_odom(gt);
      const auto scan = sloc::sim::make_scan(wf.grid, gt, scfg, rng);
      const auto out = core.on_scan(scan);
      EXPECT_TRUE(out.accepted);
      EXPECT_EQ(out.state, sloc::LocState::TRACKING);
      EXPECT_EQ(out.reject_streak, 0);
      EXPECT_LT(std::hypot(out.pose.x - gt.x, out.pose.y - gt.y), 0.08);
      EXPECT_LT(std::abs(sloc::wrap_angle(out.pose.theta - gt.theta)), 0.05);
    }
  }
}

TEST(LocalizerCoreTest, NonZeroInitialImuYawHasNoFirstScanJump)
{
  const auto & wf = shared_warehouse();
  auto matcher = sloc::make_matcher("composed");
  ASSERT_NE(matcher, nullptr);

  sloc::CoreConfig cfg;
  cfg.use_imu_yaw = true;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(matcher);

  const sloc::Pose2 p0(10.0, 8.5, 0.4);
  core.on_odom(p0);
  core.set_initial_pose(p0);

  // First IMU sample starts at non-zero 1.5 rad
  core.on_imu_yaw(1.5, 0.02);

  std::mt19937 rng(7);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.0;
  const auto scan = sloc::sim::make_scan(wf.grid, p0, scfg, rng);
  const auto out = core.on_scan(scan);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_LT(std::abs(sloc::wrap_angle(out.pose.theta - p0.theta)), 0.01);

  // Next IMU sample increments by +0.02 rad (no jump from 0)
  const sloc::Pose2 p1(10.0, 8.5, 0.42);
  core.on_odom(p1);
  core.on_imu_yaw(1.52, 0.02);
  const auto scan1 = sloc::sim::make_scan(wf.grid, p1, scfg, rng);
  const auto out1 = core.on_scan(scan1);
  EXPECT_TRUE(out1.accepted);
  EXPECT_LT(std::abs(sloc::wrap_angle(out1.pose.theta - p1.theta)), 0.01);
}

TEST(LocalizerCoreTest, FourDimEkfGyroBiasConverges)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();
  sm->next_result.valid = true;
  sm->next_result.score = 0.95;
  sm->next_result.inlier_ratio = 0.98;
  sm->next_result.covariance = sloc::Cov3::Zero();
  sm->next_result.covariance(0, 0) = 1e-4;
  sm->next_result.covariance(1, 1) = 1e-4;
  sm->next_result.covariance(2, 2) = 1e-5;

  sloc::CoreConfig cfg;
  cfg.use_imu_yaw = true;
  cfg.gyro_bias_init_var = 0.05;
  cfg.gyro_bias_rw_var_per_s = 1e-6;
  cfg.max_gyro_bias = 0.5;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  const double true_bias = 0.05;  // rad/s
  const double dt = 0.1;          // 10 Hz scans
  const double true_wz = 0.10;    // rad/s
  const sloc::Scan dummy = make_dummy_scan();

  sloc::Pose2 gt(5.0, 5.0, 0.0);
  core.on_odom(gt);
  core.set_initial_pose(gt);
  const double init_bias_var = core.gyro_bias_var();

  double max_heading_err_after_warmup = 0.0;
  for (int k = 1; k <= 60; ++k) {
    gt = gt * sloc::Pose2(0.05, 0.0, true_wz * dt);
    core.on_odom(gt);
    // Inject raw gyro rate corrupted by constant bias
    core.on_imu_gyro(true_wz + true_bias, dt);
    sm->next_result.pose = gt;

    const auto out = core.on_scan(dummy);
    ASSERT_TRUE(out.accepted);
    if (k >= 20) {
      const double herr = std::abs(sloc::wrap_angle(out.pose.theta - gt.theta));
      max_heading_err_after_warmup = std::max(max_heading_err_after_warmup, herr);
    }
  }

  EXPECT_NEAR(core.gyro_bias(), true_bias, 0.005);
  EXPECT_LT(core.gyro_bias_var(), init_bias_var * 0.2);
  EXPECT_LT(max_heading_err_after_warmup, 0.01);
}

TEST(LocalizerCoreTest, MapToOdomInvariantBetweenScans)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();
  sm->next_result.valid = true;
  sm->next_result.pose = sloc::Pose2(10.0, 8.0, 0.5);
  sm->next_result.score = 0.9;
  sm->next_result.inlier_ratio = 0.9;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-3;

  sloc::LocalizerCore core;
  core.set_map(wf.field);
  core.set_matcher(sm);

  const sloc::Pose2 odom0(1.0, 2.0, 0.1);
  core.on_odom(odom0);
  core.set_initial_pose(sloc::Pose2(10.0, 8.0, 0.5));
  const auto out = core.on_scan(make_dummy_scan());
  ASSERT_TRUE(out.accepted);

  const sloc::Pose2 m2o_ref = core.map_to_odom();
  // Feed multiple odom updates without any scan
  for (int i = 1; i <= 10; ++i) {
    core.on_odom(sloc::Pose2(1.0 + 0.2 * i, 2.0 - 0.1 * i, 0.1 + 0.05 * i));
    const sloc::Pose2 m2o_now = core.map_to_odom();
    EXPECT_NEAR(m2o_now.x, m2o_ref.x, 1e-12);
    EXPECT_NEAR(m2o_now.y, m2o_ref.y, 1e-12);
    EXPECT_NEAR(sloc::wrap_angle(m2o_now.theta - m2o_ref.theta), 0.0, 1e-12);
  }
}

TEST(LocalizerCoreTest, OdomlessInitAndTracking)
{
  const auto & wf = shared_warehouse();
  auto matcher = sloc::make_matcher("composed");
  ASSERT_NE(matcher, nullptr);

  sloc::CoreConfig cfg;
  cfg.allow_odomless = true;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(matcher);

  // Never call on_odom()
  const sloc::Pose2 gt(10.0, 8.5, 0.3);
  core.set_initial_pose(gt);
  EXPECT_EQ(core.state(), sloc::LocState::TRACKING);

  std::mt19937 rng(99);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.0;

  sloc::Pose2 cur = gt;
  for (int i = 0; i < 4; ++i) {
    cur = cur * sloc::Pose2(0.05, 0.0, 0.01);
    const auto scan = sloc::sim::make_scan(wf.grid, cur, scfg, rng);
    const auto out = core.on_scan(scan);
    EXPECT_TRUE(out.accepted);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    EXPECT_LT(std::hypot(out.pose.x - cur.x, out.pose.y - cur.y), 0.05);
    const sloc::Pose2 m2o = core.map_to_odom();
    EXPECT_NEAR(m2o.x, out.pose.x, 1e-12);
    EXPECT_NEAR(m2o.y, out.pose.y, 1e-12);
  }

  // Odom-less global recovery
  ASSERT_TRUE(core.request_global());
  EXPECT_EQ(core.state(), sloc::LocState::GLOBAL);
  core.set_global_fn([&](const sloc::Scan &, sloc::Pose2 & out_p, double & sc) {
      out_p = cur;
      sc = 0.91;
      return true;
    });
  const auto scan_g = sloc::sim::make_scan(wf.grid, cur, scfg, rng);
  const auto out_g = core.on_scan(scan_g);
  EXPECT_TRUE(out_g.accepted);
  EXPECT_EQ(out_g.state, sloc::LocState::TRACKING);
  EXPECT_GT(out_g.inlier_ratio, 0.8);
  EXPECT_TRUE(out_g.covariance.allFinite());
  EXPECT_NEAR(out_g.covariance(0, 0), 0.04, 1e-12);
}

TEST(LocalizerCoreTest, FullStateMachineAndImmediateDegradedRecovery)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.degraded_after = 2;
  cfg.lost_after = 5;
  cfg.anomaly_window = 0;  // Disable anomaly shortcut so lost_after is tested directly
  sloc::LocalizerCore core(cfg);

  // request_global() contract before map/matcher are set
  EXPECT_FALSE(core.request_global());

  core.set_map(wf.field);
  core.set_matcher(sm);
  EXPECT_EQ(core.state(), sloc::LocState::UNINIT);

  const sloc::Pose2 p0(10.0, 8.5, 0.0);
  core.on_odom(p0);
  core.set_initial_pose(p0);
  EXPECT_EQ(core.state(), sloc::LocState::TRACKING);

  const sloc::Scan dummy = make_dummy_scan();

  // Trigger DEGRADED (2 rejections)
  sm->next_result.valid = false;
  auto out = core.on_scan(dummy);
  EXPECT_FALSE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  out = core.on_scan(dummy);
  EXPECT_FALSE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::DEGRADED);

  // Recover DEGRADED -> TRACKING: out.state MUST be TRACKING on the recovery frame!
  sm->next_result.valid = true;
  sm->next_result.pose = p0;
  sm->next_result.score = 0.9;
  sm->next_result.inlier_ratio = 0.9;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-3;
  out = core.on_scan(dummy);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_EQ(core.state(), sloc::LocState::TRACKING);

  // Drive TRACKING -> DEGRADED -> LOST (5 rejections)
  sm->next_result.valid = false;
  for (int i = 0; i < 4; ++i) {
    out = core.on_scan(dummy);
    EXPECT_FALSE(out.accepted);
  }
  EXPECT_EQ(out.state, sloc::LocState::DEGRADED);
  out = core.on_scan(dummy);
  EXPECT_EQ(out.state, sloc::LocState::LOST);

  // LOST -> GLOBAL via request_global()
  EXPECT_TRUE(core.request_global());
  EXPECT_EQ(core.state(), sloc::LocState::GLOBAL);
  // Already GLOBAL -> returns false
  EXPECT_FALSE(core.request_global());

  // GLOBAL -> TRACKING via global_fn_
  std::mt19937 rng(5);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.noise_std = 0.0;
  const auto real_scan = sloc::sim::make_scan(wf.grid, p0, scfg, rng);

  core.set_global_fn([&](const sloc::Scan &, sloc::Pose2 & g, double & sc) {
      g = p0;
      sc = 0.88;
      return true;
    });
  out = core.on_scan(real_scan);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_DOUBLE_EQ(out.score, 0.88);
  EXPECT_GT(out.inlier_ratio, 0.8);
  EXPECT_NEAR(out.covariance(0, 0), 0.04, 1e-12);
}

TEST(LocalizerCoreTest, AllFourGatesTriggeredIndividually)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();
  const sloc::Pose2 p0(5.0, 5.0, 0.0);
  const sloc::Scan dummy = make_dummy_scan();

  auto make_core = [&]() {
      sloc::CoreConfig cfg;
      cfg.min_inlier_ratio = 0.60;
      cfg.min_score = 0.35;
      cfg.mahal_gate = 9.0;
      cfg.max_cov_eig = 1.0;
      sloc::LocalizerCore core(cfg);
      core.set_map(wf.field);
      core.set_matcher(sm);
      core.on_odom(p0);
      core.set_initial_pose(p0);
      return core;
    };

  auto set_good = [&]() {
      sm->next_result.valid = true;
      sm->next_result.pose = p0;
      sm->next_result.score = 0.90;
      sm->next_result.inlier_ratio = 0.90;
      sm->next_result.covariance = sloc::Cov3::Identity() * 1e-3;
    };

  // Baseline passes all gates
  set_good();
  EXPECT_TRUE(make_core().on_scan(dummy).accepted);

  // 1) valid gate
  set_good();
  sm->next_result.valid = false;
  EXPECT_FALSE(make_core().on_scan(dummy).accepted);

  // 2) inlier_ratio gate
  set_good();
  sm->next_result.inlier_ratio = 0.40;
  EXPECT_FALSE(make_core().on_scan(dummy).accepted);

  // 3) score gate
  set_good();
  sm->next_result.score = 0.20;
  EXPECT_FALSE(make_core().on_scan(dummy).accepted);

  // 4) mahalanobis gate (huge pose jump with small covariance)
  set_good();
  sm->next_result.pose = sloc::Pose2(p0.x + 2.0, p0.y, p0.theta);
  EXPECT_FALSE(make_core().on_scan(dummy).accepted);

  // 5) max_cov_eig gate (min eigenvalue >= max_cov_eig)
  set_good();
  sm->next_result.covariance = sloc::Cov3::Identity() * 2.0;
  EXPECT_FALSE(make_core().on_scan(dummy).accepted);
}

TEST(LocalizerCoreTest, DegenerateCorridorAnisotropicEkf)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.odom_trans_var_per_m = 0.01;  // After 1m, prior var = 0.01 m^2
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(0.0, 0.0, 0.0));

  // Move 1m forward so prior covariance grows to ~0.01 m^2
  core.on_odom(sloc::Pose2(1.0, 0.0, 0.0));

  // Degenerate corridor along x: R_xx = 200 m^2, lateral R_yy = 0.001 m^2
  // Matcher drifts +0.50 m along x, and measures true lateral y = +0.05 m
  sm->next_result.valid = true;
  sm->next_result.score = 0.90;
  sm->next_result.inlier_ratio = 0.90;
  sm->next_result.pose = sloc::Pose2(1.50, 0.05, 0.0);
  sm->next_result.covariance = sloc::Cov3::Zero();
  sm->next_result.covariance(0, 0) = 200.0;
  sm->next_result.covariance(1, 1) = 0.001;
  sm->next_result.covariance(2, 2) = 0.001;

  const auto out = core.on_scan(make_dummy_scan());
  ASSERT_TRUE(out.accepted);

  // Along-corridor drift absorption must be < 5% of 0.50 m (= 0.025 m)
  const double along_absorbed = std::abs(out.pose.x - 1.0);
  EXPECT_LT(along_absorbed, 0.50 * 0.05);

  // Constrained lateral direction snaps to LiDAR (< 0.01 m error from 0.05 m)
  const double lateral_err = std::abs(out.pose.y - 0.05);
  EXPECT_LT(lateral_err, 0.01);
}

TEST(LocalizerCoreTest, Se2HeadingVariancePropagatesToPosition)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.odom_trans_var_per_m = 0.0;
  cfg.odom_rot_var_per_rad = 0.0;
  cfg.odom_rot_var_per_m = 0.0;
  cfg.degraded_after = 10;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  // Inject large heading variance via global recovery (0.04 rad^2)
  core.set_global_fn([](const sloc::Scan &, sloc::Pose2 & g, double & sc) {
      g = sloc::Pose2(0.0, 0.0, 0.0);
      sc = 0.9;
      return true;
    });
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  ASSERT_TRUE(core.on_scan(make_dummy_scan()).accepted);
  const double py_before = core.last_cov()(1, 1);
  const double pth_before = core.last_cov()(2, 2);
  ASSERT_GT(pth_before, 0.01);

  // Move forward 2.0 m along x=0, theta=0 with matcher rejected so we inspect pure pred cov
  // F(1, 2) = dx * cos(0) = 2.0 => P_yy' = P_yy + 4.0 * P_thth
  sm->next_result.valid = false;
  core.on_odom(sloc::Pose2(2.0, 0.0, 0.0));
  const auto out = core.on_scan(make_dummy_scan());
  EXPECT_FALSE(out.accepted);
  EXPECT_NEAR(out.covariance(1, 1), py_before + 4.0 * pth_before, 1e-6);
  EXPECT_GT(out.covariance(1, 2), 0.0);
}

TEST(LocalizerCoreTest, MultiHypothesisPropagationPromotionAndAutoClear)
{
  const auto & wf = shared_warehouse();
  auto hm = std::make_shared<HypothesisAwareMatcher>();
  const sloc::Scan dummy = make_dummy_scan();

  sloc::CoreConfig cfg;
  cfg.degraded_after = 1;
  cfg.lost_after = 20;
  cfg.hyp_confirm_frames = 2;
  cfg.hyp_min_score = 0.70;
  cfg.hyp_min_inlier = 0.65;
  cfg.anomaly_window = 0;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(hm);

  // Start at wrong pose (0,0,0), true robot is at (5,5,0)
  hm->true_pose = sloc::Pose2(5.0, 5.0, 0.0);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(0.0, 0.0, 0.0));
  core.add_hypotheses({sloc::Pose2(5.0, 5.0, 0.0), sloc::Pose2(12.0, 12.0, 0.0)});
  ASSERT_EQ(core.hypothesis_count(), 2u);

  // Move +0.5 m: both primary and hypotheses propagate by +0.5 m
  hm->true_pose = sloc::Pose2(5.5, 5.0, 0.0);
  core.on_odom(sloc::Pose2(0.5, 0.0, 0.0));
  auto out = core.on_scan(dummy);
  EXPECT_FALSE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::DEGRADED);
  // First confirmation frame -> not yet promoted (needs 2)
  ASSERT_EQ(core.hypothesis_count(), 2u);
  EXPECT_NEAR(core.hypothesis_poses()[0].x, 5.5, 1e-6);

  // Second frame (+0.5 m): second confirmation -> promoted to TRACKING & cleared!
  hm->true_pose = sloc::Pose2(6.0, 5.0, 0.0);
  core.on_odom(sloc::Pose2(1.0, 0.0, 0.0));
  out = core.on_scan(dummy);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_NEAR(out.pose.x, 6.0, 1e-6);
  EXPECT_EQ(core.hypothesis_count(), 0u);

  // Auto-clear on stable TRACKING
  core.add_hypotheses({sloc::Pose2(20.0, 20.0, 0.0)});
  EXPECT_EQ(core.hypothesis_count(), 1u);
  EXPECT_TRUE(core.on_scan(dummy).accepted);
  EXPECT_TRUE(core.on_scan(dummy).accepted);
  EXPECT_EQ(core.hypothesis_count(), 0u);

  // Auto-clear on set_initial_pose and set_map
  core.add_hypotheses({sloc::Pose2(20.0, 20.0, 0.0)});
  core.set_initial_pose(sloc::Pose2(6.0, 5.0, 0.0));
  EXPECT_EQ(core.hypothesis_count(), 0u);

  core.add_hypotheses({sloc::Pose2(20.0, 20.0, 0.0)});
  core.set_map(wf.field);
  EXPECT_EQ(core.hypothesis_count(), 0u);
}

TEST(LocalizerCoreTest, ActiveKidnappedDetectionTriggersGlobalEarly)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.degraded_after = 5;
  cfg.lost_after = 60;
  cfg.anomaly_window = 10;
  cfg.anomaly_bad_threshold = 8;
  cfg.anomaly_low_score = 0.25;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  core.on_odom(sloc::Pose2(2.0, 2.0, 0.0));
  core.set_initial_pose(sloc::Pose2(2.0, 2.0, 0.0));

  // Simulate kidnapped robot: very low score every scan
  sm->next_result.valid = true;
  sm->next_result.pose = sloc::Pose2(2.0, 2.0, 0.0);
  sm->next_result.score = 0.10;
  sm->next_result.inlier_ratio = 0.10;
  sm->next_result.covariance = sloc::Cov3::Identity() * 0.1;

  const sloc::Scan dummy = make_dummy_scan();
  sloc::CoreOutput out;
  int frames_to_global = -1;
  for (int i = 1; i <= 15; ++i) {
    out = core.on_scan(dummy);
    if (out.state == sloc::LocState::GLOBAL) {
      frames_to_global = i;
      break;
    }
  }
  EXPECT_EQ(frames_to_global, 8);
  EXPECT_EQ(core.state(), sloc::LocState::GLOBAL);
}

TEST(LocalizerCoreTest, HighScoreMahalRejectionDoesNotTriggerSpuriousGlobal)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.degraded_after = 5;
  cfg.lost_after = 60;
  cfg.anomaly_window = 10;
  cfg.anomaly_bad_threshold = 8;
  cfg.anomaly_low_score = 0.25;
  cfg.mahal_gate = 9.0;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  const sloc::Pose2 p0(5.0, 5.0, 0.0);
  core.on_odom(p0);
  core.set_initial_pose(p0, sloc::Cov3::Identity() * 1e-4);

  // Stationary / turning-in-place with high score & high inlier, but small 5cm offset
  // exceeding tight 3-sigma Mahal gate on frame 1 -> must NOT trigger GLOBAL and must
  // relax covariance to recover TRACKING smoothly.
  sm->next_result.valid = true;
  sm->next_result.pose = sloc::Pose2(5.05, 5.0, 0.01);
  sm->next_result.score = 0.96;
  sm->next_result.inlier_ratio = 0.98;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-4;

  const sloc::Scan dummy = make_dummy_scan();
  int global_count = 0;
  int accepted_count = 0;
  for (int i = 0; i < 15; ++i) {
    const auto out = core.on_scan(dummy);
    if (out.state == sloc::LocState::GLOBAL) {
      ++global_count;
    }
    if (out.accepted) {
      ++accepted_count;
    }
  }
  EXPECT_EQ(global_count, 0);
  EXPECT_GT(accepted_count, 5);
  EXPECT_EQ(core.state(), sloc::LocState::TRACKING);
}

TEST(LocalizerCoreTest, AutomaticGlobalJumpGuardProtectsHealthyTracking)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.anomaly_window = 5;
  cfg.anomaly_bad_threshold = 4;
  cfg.anomaly_low_score = 0.25;
  cfg.global_jump_min_dist = 1.0;
  cfg.global_jump_score_margin = 0.15;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  const sloc::Pose2 p0(5.0, 5.0, 0.0);
  core.on_odom(p0);
  core.set_initial_pose(p0);

  const sloc::Scan dummy = make_dummy_scan();

  // 1) Drive into automatic GLOBAL via 4 bad frames
  sm->next_result.valid = true;
  sm->next_result.pose = p0;
  sm->next_result.score = 0.10;
  sm->next_result.inlier_ratio = 0.10;
  sm->next_result.covariance = sloc::Cov3::Identity() * 0.1;
  for (int i = 0; i < 4; ++i) {
    core.on_scan(dummy);
  }
  ASSERT_EQ(core.state(), sloc::LocState::GLOBAL);

  // Global proposes a 20m distant symmetric corridor (score=0.88),
  // but local tracking has already recovered (score=0.92, inlier=0.95).
  sm->next_result.pose = p0;
  sm->next_result.score = 0.92;
  sm->next_result.inlier_ratio = 0.95;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-3;
  core.set_global_fn([](const sloc::Scan &, sloc::Pose2 & g, double & sc) {
      g = sloc::Pose2(25.0, 5.0, 0.0);
      sc = 0.88;
      return true;
    });
  auto out = core.on_scan(dummy);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_LT(std::hypot(out.pose.x - p0.x, out.pose.y - p0.y), 0.2);
  EXPECT_EQ(core.hypothesis_count(), 1u);

  // 2) Real kidnapped robot: local match stays bad (score=0.12, inlier=0.15),
  // global finds true room 20m away (score=0.90) -> MUST accept immediately!
  sm->next_result.score = 0.12;
  sm->next_result.inlier_ratio = 0.15;
  for (int i = 0; i < 4; ++i) {
    core.on_scan(dummy);
  }
  ASSERT_EQ(core.state(), sloc::LocState::GLOBAL);

  core.set_global_fn([](const sloc::Scan &, sloc::Pose2 & g, double & sc) {
      g = sloc::Pose2(25.0, 5.0, 0.0);
      sc = 0.90;
      return true;
    });
  out = core.on_scan(dummy);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_NEAR(out.pose.x, 25.0, 1e-6);
  EXPECT_NEAR(out.pose.y, 5.0, 1e-6);
}

TEST(LocalizerCoreTest, SetOptionsHotSwapAndNonFiniteInputSafety)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();
  const sloc::Pose2 p0(5.0, 5.0, 0.0);

  sloc::CoreConfig cfg;
  cfg.min_inlier_ratio = 0.60;
  cfg.use_imu_yaw = true;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);
  core.on_odom(p0);
  core.set_initial_pose(p0);

  sm->next_result.valid = true;
  sm->next_result.pose = p0;
  sm->next_result.score = 0.85;
  sm->next_result.inlier_ratio = 0.70;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-3;

  const sloc::Scan dummy = make_dummy_scan();
  EXPECT_TRUE(core.on_scan(dummy).accepted);

  // Hot-swap stricter min_inlier_ratio -> same match now rejected
  cfg.min_inlier_ratio = 0.80;
  core.set_options(cfg);
  EXPECT_FALSE(core.on_scan(dummy).accepted);

  // NaN / +-inf safety across all inputs
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  core.set_initial_pose(sloc::Pose2(nan, inf, -inf));
  core.on_odom(sloc::Pose2(nan, 0.0, inf));
  core.on_imu_yaw(nan, 0.02);
  core.on_imu_yaw(inf, nan);
  core.on_imu_gyro(nan, 0.02);
  core.on_imu_gyro(0.1, -inf);
  core.add_hypotheses({sloc::Pose2(nan, 1.0, 0.0), sloc::Pose2(1.0, inf, 0.0)});
  EXPECT_EQ(core.hypothesis_count(), 0u);

  sloc::Scan bad_scan;
  bad_scan.points.emplace_back(nan, 1.0);
  bad_scan.points.emplace_back(1.0, inf);
  bad_scan.points.emplace_back(1.0, 0.0);

  sm->next_result.pose = sloc::Pose2(nan, inf, -inf);
  sm->next_result.score = nan;
  sm->next_result.inlier_ratio = inf;
  sm->next_result.covariance = sloc::Cov3::Constant(nan);

  const auto out = core.on_scan(bad_scan);
  EXPECT_FALSE(out.accepted);
  EXPECT_TRUE(std::isfinite(out.pose.x));
  EXPECT_TRUE(std::isfinite(out.pose.y));
  EXPECT_TRUE(std::isfinite(out.pose.theta));
  EXPECT_TRUE(out.covariance.allFinite());
}

TEST(LocalizerCoreTest, InPlaceRotationWithLateralSkewSurvivesMahalGate)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.odom_trans_var_per_m = 1e-3;
  cfg.odom_trans_var_per_rad = 1.5e-2;
  cfg.odom_rot_var_per_rad = 1.5e-2;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.mahal_gate = 9.0;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  sloc::Pose2 odom(0.0, 0.0, 0.0);
  const sloc::Pose2 p0(5.0, 5.0, 0.0);
  core.on_odom(odom);
  core.set_initial_pose(p0, sloc::Cov3::Identity() * 1e-4);

  const sloc::Scan dummy = make_dummy_scan();
  for (int i = 0; i < 6; ++i) {
    odom = odom * sloc::Pose2(0.0, 0.0, -0.11);
    core.on_odom(odom);
    const sloc::Pose2 pred(p0.x, p0.y, sloc::wrap_angle(-0.11 * (i + 1)));
    sm->next_result.valid = true;
    // Simulate real-device 10cm lateral shift seen during ~60 deg/s in-place spin
    sm->next_result.pose = sloc::Pose2(pred.x, pred.y + 0.10, pred.theta - 0.01);
    sm->next_result.score = 0.75;
    sm->next_result.inlier_ratio = 0.75;
    sm->next_result.covariance = sloc::Cov3::Zero();
    sm->next_result.covariance(0, 0) = 6.25e-4;
    sm->next_result.covariance(1, 1) = 6.25e-4;
    sm->next_result.covariance(2, 2) = 4.0e-4;

    const auto out = core.on_scan(dummy);
    EXPECT_TRUE(out.accepted) << "step " << i;
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  }
}

TEST(LocalizerCoreTest, HypothesisPromotionHysteresisPreventsWeakCandidateSteal)
{
  class CompetingHypMatcher : public sloc::Matcher {
public:
    double leader_score{0.80};
    double leader_inlier{0.85};
    double runner_score{0.52};
    double runner_inlier{0.62};

    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = true;
      r.pose = prior;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      if (prior.x < 8.0) {
        r.score = leader_score;
        r.inlier_ratio = leader_inlier;
      } else {
        r.score = runner_score;
        r.inlier_ratio = runner_inlier;
      }
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  auto hm = std::make_shared<CompetingHypMatcher>();
  const sloc::Scan dummy = make_dummy_scan();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.hyp_confirm_frames = 2;
  cfg.hyp_min_score = 0.45;
  cfg.hyp_min_inlier = 0.50;
  cfg.anomaly_window = 0;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(hm);

  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(0.0, 0.0, 0.0));
  ASSERT_TRUE(core.request_global());
  const sloc::Pose2 leader(5.0, 5.0, 0.0);
  const sloc::Pose2 runner(12.0, 12.0, 0.0);
  core.add_hypotheses({leader, runner});

  // Frame 1: both pass (confirm=1,1) -> not yet promoted
  EXPECT_FALSE(core.on_scan(dummy).accepted);

  // Frame 2: leader still leads on score (0.65 >= 0.52 + 0.08) though slightly below
  // hyp_min_inlier, while runner hits confirm=2 at 0.52 -> runner must NOT steal!
  hm->leader_score = 0.65;
  hm->leader_inlier = 0.48;
  auto out = core.on_scan(dummy);
  EXPECT_FALSE(out.accepted);
  EXPECT_EQ(core.state(), sloc::LocState::GLOBAL);

  // Frame 3: leader recovers -> hysteresis decremented 1->0 then +1? Wait: if hysteresis kept >0 or
  // needs one more frame, either way leader (x ~ 5.0) must win, never runner (x ~ 12.0).
  hm->leader_score = 0.80;
  hm->leader_inlier = 0.85;
  for (int i = 0; i < 2 && !out.accepted; ++i) {
    out = core.on_scan(dummy);
  }
  EXPECT_TRUE(out.accepted);
  EXPECT_NEAR(out.pose.x, leader.x, 1e-6);
}

TEST(LocalizerCoreTest, AutoGlobalContinuityAndSymmetryAmbiguityGuard)
{
  class SymmetricCorridorMatcher : public sloc::Matcher {
public:
    double far_score{0.95};
    double local_score{0.93};
    bool local_valid{true};

    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.pose = prior;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      if (std::hypot(prior.x - 5.0, prior.y - 5.0) < 1.5) {
        r.valid = local_valid;
        r.score = local_valid ? local_score : 0.0;
        r.inlier_ratio = local_valid ? 0.94 : 0.0;
      } else if (std::hypot(prior.x - 24.0, prior.y - 5.0) < 1.5) {
        r.valid = true;
        r.score = far_score;
        r.inlier_ratio = 0.95;
      }
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<SymmetricCorridorMatcher>();
  const sloc::Scan dummy = make_dummy_scan();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.hyp_confirm_frames = 2;
  cfg.hyp_ambiguous_confirm_frames = 6;
  cfg.hyp_ambiguity_margin = 0.08;
  cfg.hyp_min_score = 0.45;
  cfg.hyp_min_inlier = 0.50;
  cfg.global_jump_min_dist = 1.0;
  cfg.global_jump_score_margin = 0.15;
  cfg.anomaly_window = 0;

  // 1) Auto-triggered global recovery must prefer continuous local candidate over slightly
  // higher (+0.02) 19m flipped corridor mirror.
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0));
    ASSERT_TRUE(core.request_global(false));
    core.add_hypotheses({sloc::Pose2(24.0, 5.0, 3.14159), sloc::Pose2(5.05, 5.0, 0.01)});

    EXPECT_FALSE(core.on_scan(dummy).accepted);
    const auto out = core.on_scan(dummy);
    EXPECT_TRUE(out.accepted);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    EXPECT_LT(std::hypot(out.pose.x - 5.0, out.pose.y - 5.0), 0.5);
  }

  // 2) Manual/cold global localization with two nearly tied far peaks (diff=0.02 < 0.08)
  // must NOT promote prematurely at frame 2.
  {
    sm->local_valid = false;
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    ASSERT_TRUE(core.request_global(true));
    core.add_hypotheses({sloc::Pose2(24.0, 5.0, 3.14159), sloc::Pose2(14.0, 5.0, 0.0)});
    // Re-score both as high-scoring far peaks via distinct x coordinates:
    class TiedFarMatcher : public sloc::Matcher {
public:
      sloc::MatchResult match(
        const sloc::MapField &, const sloc::Pose2 & prior,
        const sloc::Scan &, const sloc::MatchOptions &) const override
      {
        sloc::MatchResult r;
        r.valid = true;
        r.pose = prior;
        r.inlier_ratio = 0.95;
        r.covariance = sloc::Cov3::Identity() * 1e-3;
        r.score = (prior.x > 20.0) ? 0.95 : 0.93;
        return r;
      }
    };
    core.set_matcher(std::make_shared<TiedFarMatcher>());

    for (int f = 0; f < 5; ++f) {
      const auto out = core.on_scan(dummy);
      EXPECT_FALSE(out.accepted) << "must hold promotion under ambiguity at frame " << f;
    }
    const auto out6 = core.on_scan(dummy);
    EXPECT_TRUE(out6.accepted);
  }
}

TEST(LocalizerCoreTest, CorridorLongitudinalLagRelaxesMahalGate)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.mahal_gate = 9.0;
  cfg.odom_trans_var_per_m = 1e-3;
  cfg.anomaly_window = 0;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  sloc::Pose2 odom(0.0, 0.0, 0.0);
  core.on_odom(odom);
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0), sloc::Cov3::Identity() * 1e-4);

  const sloc::Scan dummy = make_dummy_scan();
  sm->next_result.valid = true;
  sm->next_result.score = 0.96;
  sm->next_result.inlier_ratio = 0.99;
  sm->next_result.covariance = sloc::Cov3::Zero();
  sm->next_result.covariance(0, 0) = 6.25e-4;
  sm->next_result.covariance(1, 1) = 6.25e-4;
  sm->next_result.covariance(2, 2) = 4.0e-4;

  // Frame 1: 0.13m lag -> MAHAL_GATE rejects, inflates P4_
  odom = sloc::Pose2(0.08, 0.0, 0.0);
  core.on_odom(odom);
  sm->next_result.pose = sloc::Pose2(4.95, 5.0, 0.0);
  const auto out1 = core.on_scan(dummy);
  EXPECT_FALSE(out1.accepted);

  // Frame 2: 0.18m lag against relaxed covariance -> recovers locally without hitting GLOBAL
  odom = sloc::Pose2(0.16, 0.0, 0.0);
  core.on_odom(odom);
  sm->next_result.pose = sloc::Pose2(4.98, 5.0, 0.0);
  const auto out2 = core.on_scan(dummy);
  EXPECT_TRUE(out2.accepted);
  EXPECT_EQ(out2.state, sloc::LocState::TRACKING);
}

TEST(LocalizerCoreTest, StationaryClearWinnerPromotesWhileWeakLoneSurvivorWaits)
{
  class ScoredPoseMatcher : public sloc::Matcher {
public:
    double high_score{0.87};
    double high_inlier{0.80};
    double low_score{0.55};
    double low_inlier{0.56};

    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = true;
      r.pose = prior;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      if (prior.x < 10.0) {
        r.score = high_score;
        r.inlier_ratio = high_inlier;
      } else {
        r.score = low_score;
        r.inlier_ratio = low_inlier;
      }
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScoredPoseMatcher>();

  // Real-size scan (>=16 beams) to exercise SPRT path without visibility distortion.
  sloc::Scan real_scan;
  for (int i = 0; i < 36; ++i) {
    const double ang = i * (2.0 * sloc::kPi / 36.0);
    real_scan.points.emplace_back(2.0 * std::cos(ang), 2.0 * std::sin(ang));
  }

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.hyp_min_score = 0.45;
  cfg.hyp_min_inlier = 0.50;
  cfg.hyp_confirm_frames = 2;
  cfg.hyp_ambiguity_margin = 0.08;
  cfg.anomaly_window = 0;

  // 1) Stationary robot with a clear dominant winner (0.87 vs 0.55 distractor) must promote
  //    within a few frames instead of deadlocking with gamma=0.
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    ASSERT_TRUE(core.request_global(true));
    core.add_hypotheses({sloc::Pose2(5.0, 5.0, 0.0), sloc::Pose2(15.0, 5.0, 0.0)});

    sloc::CoreOutput out;
    bool promoted = false;
    for (int f = 0; f < 6; ++f) {
      out = core.on_scan(real_scan);
      if (out.accepted) {
        promoted = true;
        break;
      }
    }
    EXPECT_TRUE(promoted);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    EXPECT_NEAR(out.pose.x, 5.0, 1e-6);
  }

  // 2) Marginal lone survivor (score=0.47, inlier=0.51) must NOT jump into TRACKING in 2 frames.
  {
    sm->low_score = 0.47;
    sm->low_inlier = 0.51;
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    ASSERT_TRUE(core.request_global(true));
    core.add_hypotheses({sloc::Pose2(15.0, 5.0, 0.0)});

    EXPECT_FALSE(core.on_scan(real_scan).accepted);
    EXPECT_FALSE(core.on_scan(real_scan).accepted);
  }
}


TEST(LocalizerCoreTest, TrackingSurvivesOpenMapFrontierWithoutLowScoreKick)
{
  // Open west boundary corridor (x=0..400 free, no west wall)
  sloc::OccupancyGrid grid;
  grid.resolution = 0.05;
  grid.width = 420;
  grid.height = 100;
  grid.origin_x = -20.0;
  grid.origin_y = -2.5;
  grid.cells.assign(static_cast<std::size_t>(grid.width) * grid.height, -1);
  for (int y = 30; y <= 69; ++y) {
    for (int x = 0; x <= 400; ++x) {
      grid.cells[static_cast<std::size_t>(y) * grid.width + x] = 0;
    }
  }
  for (int x = 0; x <= 401; ++x) {
    grid.cells[29 * grid.width + x] = 100;
    grid.cells[70 * grid.width + x] = 100;
  }
  for (int y = 29; y <= 70; ++y) {
    grid.cells[y * grid.width + 401] = 100;
  }

  auto field = std::make_shared<sloc::MapField>();
  ASSERT_TRUE(field->build(grid, 0.15));

  sloc::Scan frontier_scan;
  for (int i = 0; i < 180; ++i) {
    const double ang = -sloc::kPi + i * (sloc::kTwoPi / 180.0);
    if (std::abs(ang) < 0.40) {
      frontier_scan.points.emplace_back(12.0 * std::cos(ang), 12.0 * std::sin(ang));
    } else if (std::abs(std::sin(ang)) > 0.20) {
      const double r = std::min(15.0, 1.0 / std::abs(std::sin(ang)));
      frontier_scan.points.emplace_back(r * std::cos(ang), r * std::sin(ang));
    } else {
      frontier_scan.points.emplace_back(12.0 * std::cos(ang), 12.0 * std::sin(ang));
    }
  }

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = true;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  sloc::LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(sloc::make_matcher("field_gn"));
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(-18.5, 0.0, sloc::kPi));

  // Consecutive frames facing unsealed west map boundary must stay TRACKING with zero kicks.
  for (int f = 0; f < 6; ++f) {
    const auto out = core.on_scan(frontier_scan);
    EXPECT_TRUE(out.accepted) << "frame=" << f << " score=" << out.score;
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  }
}


TEST(LocalizerCoreTest, OrthogonalGatesExposeExactDiagnosticsForWallFlipVsOpenFrontier)
{
  // Open west boundary + walled east end with unknown exterior behind east wall
  sloc::OccupancyGrid grid;
  grid.resolution = 0.05;
  grid.width = 420;
  grid.height = 100;
  grid.origin_x = -20.0;
  grid.origin_y = -2.5;
  grid.cells.assign(static_cast<std::size_t>(grid.width) * grid.height, -1);
  for (int y = 30; y <= 69; ++y) {
    for (int x = 0; x <= 400; ++x) {
      grid.cells[static_cast<std::size_t>(y) * grid.width + x] = 0;
    }
  }
  for (int x = 0; x <= 401; ++x) {
    grid.cells[29 * grid.width + x] = 100;
    grid.cells[70 * grid.width + x] = 100;
  }
  for (int y = 29; y <= 70; ++y) {
    grid.cells[y * grid.width + 401] = 100;
  }

  auto field = std::make_shared<sloc::MapField>();
  ASSERT_TRUE(field->build(grid, 0.15));

  sloc::Scan scan;
  for (int i = 0; i < 180; ++i) {
    const double ang = -sloc::kPi + i * (sloc::kTwoPi / 180.0);
    if (std::abs(ang) < 0.40) {
      scan.points.emplace_back(12.0 * std::cos(ang), 12.0 * std::sin(ang));
    } else if (std::abs(std::sin(ang)) > 0.20) {
      const double r = std::min(15.0, 1.0 / std::abs(std::sin(ang)));
      scan.points.emplace_back(r * std::cos(ang), r * std::sin(ang));
    } else {
      scan.points.emplace_back(12.0 * std::cos(ang), 12.0 * std::sin(ang));
    }
  }

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = true;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.min_wall_visibility = 0.50;

  // 1) Open west frontier: zero wall contradiction -> accepted, raw_score intact, zero reject flags
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(field);
    core.set_matcher(sloc::make_matcher("field_gn"));
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    core.set_initial_pose(sloc::Pose2(-18.5, 0.0, sloc::kPi));
    const auto out = core.on_scan(scan);
    EXPECT_TRUE(out.accepted);
    EXPECT_EQ(out.diag.reject_flags, sloc::GateFlag::kNone);
    EXPECT_GT(out.diag.wall_visibility, 0.95);
    EXPECT_GT(out.diag.frontier_ratio, 0.05);
    EXPECT_GE(out.score, out.diag.raw_score - 1e-6);
  }

  // 2) East wall-piercing flip: independently flagged by GateFlag::kWallPhys
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(field);
    core.set_matcher(sloc::make_matcher("field_gn"));
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    core.set_initial_pose(sloc::Pose2(-1.5, 0.0, 0.0));
    const auto out = core.on_scan(scan);
    EXPECT_FALSE(out.accepted);
    EXPECT_NE(out.diag.reject_flags & sloc::GateFlag::kWallPhys, 0u);
    EXPECT_LT(out.diag.wall_visibility, cfg.min_wall_visibility);
  }
}

}  // namespace

TEST(LocalizerCoreTest, StationaryCovarianceFloorPreventsMahalLockup)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.mahal_gate = 9.0;
  cfg.min_pred_trans_var = 2.25e-4;  // (0.015 m)^2
  cfg.min_pred_rot_var = 2.25e-4;    // (0.015 rad)^2
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0), sloc::Cov3::Identity() * 1e-6);

  const sloc::Scan dummy = make_dummy_scan();
  sm->next_result.valid = true;
  sm->next_result.score = 0.96;
  sm->next_result.inlier_ratio = 0.95;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-5;
  // 0.03m stationary offset: without floor (P=1e-6, R=1e-5) mahal=81.8 > 9.0 -> rejected;
  // with 2.25e-4 floor, S=2.35e-4 -> mahal=3.83 < 9.0 -> accepted immediately.
  sm->next_result.pose = sloc::Pose2(5.03, 5.0, 0.0);

  const auto out = core.on_scan(dummy);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_LT(out.diag.mahal_dist, cfg.mahal_gate);
}

TEST(LocalizerCoreTest, HighConfidenceNonDegenerateMahalSoftRelaxesWhileDegenerateRejects)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.mahal_gate = 9.0;
  cfg.mahal_soft_min_score = 0.85;
  cfg.mahal_soft_min_inlier = 0.80;
  cfg.mahal_soft_max_cond = 25.0;
  cfg.anomaly_window = 0;

  const sloc::Scan dummy = make_dummy_scan();

  // 1) High-confidence non-degenerate match with 0.28m offset:
  //    Frame 1 rejects & relaxes; Frame 2 soft-accepts without hitting LOST.
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0), sloc::Cov3::Identity() * 1e-4);

    sm->next_result.valid = true;
    sm->next_result.score = 0.96;
    sm->next_result.inlier_ratio = 0.94;
    sm->next_result.covariance = sloc::Cov3::Identity() * 5e-4;
    sm->next_result.pose = sloc::Pose2(5.28, 5.0, 0.0);

    const auto out1 = core.on_scan(dummy);
    EXPECT_FALSE(out1.accepted);
    EXPECT_EQ(out1.diag.reject_flags, sloc::GateFlag::kMahal);

    const auto out2 = core.on_scan(dummy);
    EXPECT_TRUE(out2.accepted);
    EXPECT_EQ(out2.state, sloc::LocState::TRACKING);
    EXPECT_GT(out2.pose.x, 5.10);
  }

  // 2) Degenerate corridor match (cond = 100 > 25) with 0.28m offset:
  //    Must NOT soft-relax; stays rejected to protect against corridor slip.
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0), sloc::Cov3::Identity() * 1e-4);

    sm->next_result.valid = true;
    sm->next_result.score = 0.96;
    sm->next_result.inlier_ratio = 0.94;
    sm->next_result.covariance = sloc::Cov3::Zero();
    sm->next_result.covariance(0, 0) = 5e-2;   // 100x longitudinal uncertainty
    sm->next_result.covariance(1, 1) = 5e-4;
    sm->next_result.covariance(2, 2) = 5e-4;
    sm->next_result.pose = sloc::Pose2(5.0, 5.28, 0.0);

    EXPECT_FALSE(core.on_scan(dummy).accepted);
    EXPECT_FALSE(core.on_scan(dummy).accepted);
  }
}

TEST(LocalizerCoreTest, OdomJumpDegradesToWideWindowWithoutLosingLock)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.mahal_gate = 9.0;
  cfg.odom_jump_max_trans = 0.30;
  cfg.odom_jump_max_rot = 0.45;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0), sloc::Cov3::Identity() * 1e-4);

  const sloc::Scan dummy = make_dummy_scan();
  sm->next_result.valid = true;
  sm->next_result.score = 0.95;
  sm->next_result.inlier_ratio = 0.94;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-3;
  sm->next_result.pose = sloc::Pose2(5.0, 5.0, 0.0);
  ASSERT_TRUE(core.on_scan(dummy).accepted);

  // Inject sudden 0.45m /odom jump while robot actually moved 0.05m
  core.on_odom(sloc::Pose2(0.45, 0.0, 0.0));
  sm->next_result.pose = sloc::Pose2(5.05, 5.0, 0.0);
  const auto out = core.on_scan(dummy);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_NEAR(out.pose.x, 5.05, 0.03);
}

TEST(LocalizerCoreTest, ProgressiveDegradedWindowExpandsWithRejectStreak)
{
  class WindowGatedMatcher : public sloc::Matcher {
public:
    mutable std::vector<double> seen_wlin;
    mutable std::vector<double> seen_wang;

    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions & opt) const override
    {
      seen_wlin.push_back(opt.window_lin);
      seen_wang.push_back(opt.window_ang);
      sloc::MatchResult r;
      r.covariance = sloc::Cov3::Identity() * 5e-4;
      if (opt.window_lin >= 0.30) {
        r.valid = true;
        r.pose = sloc::Pose2(prior.x + 0.28, prior.y, prior.theta);
        r.score = 0.94;
        r.inlier_ratio = 0.92;
      } else {
        r.valid = true;
        r.pose = prior;
        r.score = 0.55;
        r.inlier_ratio = 0.35;
      }
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  auto wm = std::make_shared<WindowGatedMatcher>();
  sloc::CoreConfig cfg;
  cfg.adaptive_window = true;
  cfg.match_opt.window_lin = 0.15;
  cfg.match_opt.window_ang = 0.15;
  cfg.odom_trans_var_per_m = 4e-4;
  cfg.odom_rot_var_per_rad = 1e-3;
  cfg.degraded_after = 5;
  cfg.lost_after = 30;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(wm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0), sloc::Cov3::Identity() * 1e-4);

  const sloc::Scan dummy = make_dummy_scan();
  bool recovered = false;
  for (int i = 0; i < 12; ++i) {
    const auto out = core.on_scan(dummy);
    if (out.accepted) {
      recovered = true;
      break;
    }
  }
  EXPECT_TRUE(recovered);
  EXPECT_EQ(core.state(), sloc::LocState::TRACKING);
  ASSERT_GE(wm->seen_wlin.size(), 5u);
  EXPECT_LE(wm->seen_wlin.front(), 0.15 + 1e-9);
  EXPECT_GE(wm->seen_wlin.back(), 0.30 - 1e-9);
  EXPECT_GE(wm->seen_wang.back(), 0.30 - 1e-9);
}

TEST(LocalizerCoreTest, AmbiguousFarHypothesisRequiresNetMapMotionOrHighConfidence)
{
  class PinnedMirrorMatcher : public sloc::Matcher {
public:
    bool allow_advance{false};

    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      if (prior.x < 10.0) {
        r.valid = false;
        return r;
      }
      if (prior.x < 18.0) {
        r.valid = true;
        r.pose = allow_advance ? prior : sloc::Pose2(15.05, 5.0, 0.0);
        r.score = 0.80;
        r.inlier_ratio = 0.68;
      } else {
        r.valid = true;
        r.pose = prior;
        r.score = 0.45;
        r.inlier_ratio = 0.40;
      }
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  auto pm = std::make_shared<PinnedMirrorMatcher>();
  sloc::Scan real_like_scan;
  for (int i = 0; i < 32; ++i) {
    const double a = -1.5 + 0.1 * i;
    real_like_scan.points.emplace_back(2.0 * std::cos(a), 2.0 * std::sin(a));
  }

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.hyp_confirm_frames = 2;
  cfg.hyp_min_score = 0.70;
  cfg.hyp_min_inlier = 0.65;
  cfg.hyp_promote_posterior = 0.90;
  cfg.global_jump_min_dist = 1.0;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(pm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0));
  ASSERT_TRUE(core.request_global(false));
  core.add_hypotheses({sloc::Pose2(15.0, 5.0, 0.0), sloc::Pose2(22.0, 5.0, 3.14159)});

  // Phase 1: odom advances 0.60m, but matcher keeps pinning hyp[0] at x=15.05 (net_disp=0.05m).
  // Mediocre score/inlier (0.80/0.68) in an ambiguous far pool must NOT promote.
  for (int f = 1; f <= 6; ++f) {
    core.on_odom(sloc::Pose2(0.10 * f, 0.0, 0.0));
    const auto out = core.on_scan(real_like_scan);
    EXPECT_FALSE(out.accepted) << "pinned mirror hyp promoted prematurely at frame " << f;
  }

  // Phase 2: once hyp[0] advances >= 0.50m on the map in agreement with odom, it promotes cleanly.
  pm->allow_advance = true;
  bool promoted = false;
  for (int f = 7; f <= 14; ++f) {
    core.on_odom(sloc::Pose2(0.10 * f, 0.0, 0.0));
    const auto out = core.on_scan(real_like_scan);
    if (out.accepted) {
      promoted = true;
      EXPECT_EQ(out.state, sloc::LocState::TRACKING);
      EXPECT_GT(out.pose.x, 15.5);
      break;
    }
  }
  EXPECT_TRUE(promoted);
}

TEST(LocalizerCoreTest, ExtremeBoundaryAllNanEmptyScanLongDropoutAndHighFreqHypotheses)
{
  const auto & wf = shared_warehouse();
  sloc::CoreConfig cfg;
  cfg.use_imu_yaw = true;
  cfg.allow_odomless = true;
  cfg.max_hypotheses = 6;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sloc::make_matcher("composed", &wf.grid, cfg.match_opt.ndt_voxel));
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0));

  // 1) Empty scan, single-point scan, and all-NaN/Inf scan must never produce NaN pose/cov
  sloc::Scan empty_scan;
  const auto o_empty = core.on_scan(empty_scan);
  EXPECT_FALSE(o_empty.accepted);
  EXPECT_TRUE(std::isfinite(o_empty.pose.x) && std::isfinite(o_empty.pose.y));
  EXPECT_TRUE(o_empty.covariance.allFinite());

  sloc::Scan nan_scan;
  nan_scan.points.emplace_back(std::numeric_limits<double>::quiet_NaN(), 1.0);
  nan_scan.points.emplace_back(1.0, std::numeric_limits<double>::infinity());
  nan_scan.points.emplace_back(-std::numeric_limits<double>::infinity(), 0.0);
  const auto o_nan = core.on_scan(nan_scan);
  EXPECT_FALSE(o_nan.accepted);
  EXPECT_TRUE(std::isfinite(o_nan.pose.x) && std::isfinite(o_nan.pose.theta));

  // 2) Negative/zero/huge dt (>5s dropout) and NaN gyro inputs must be handled safely
  core.on_imu_gyro(0.1, -0.05);
  core.on_imu_gyro(0.1, 0.0);
  core.on_imu_gyro(std::numeric_limits<double>::quiet_NaN(), 0.02);
  core.on_imu_gyro(0.05, 6.5);  // 6.5s dropout gap
  EXPECT_TRUE(std::isfinite(core.gyro_bias()));
  EXPECT_TRUE(std::isfinite(core.gyro_bias_var()));

  // 3) High-frequency hypothesis injection (200 batches) must stay bounded by max_hypotheses
  ASSERT_TRUE(core.request_global(true));
  for (int k = 0; k < 200; ++k) {
    const std::vector<sloc::Pose2> batch = {
      sloc::Pose2(1.0 + 0.5 * (k % 15), 2.0 + 0.5 * (k % 9), 0.2 * k),
      sloc::Pose2(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0)};
    core.add_hypotheses(batch);
    EXPECT_LE(core.hypothesis_count(), cfg.max_hypotheses);
  }
}

TEST(LocalizerCoreTest, ClampedUpdateScalesCovarianceAndTinyAngStepGuardsOverflow)
{
  const auto & wf = shared_warehouse();
  std::mt19937 rng(77);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.noise_std = 0.01;
  const sloc::Pose2 gt(6.0, 5.0, 0.2);
  const auto scan = sloc::sim::make_scan(wf.grid, gt, scfg, rng);

  // Tiny ang_step that would overflow int16_t Node::aidx must return invalid safely
  const auto tiny_res = sloc::global_correlative(*wf.field, scan, 3, 1e-5, 4, 50.0);
  EXPECT_FALSE(tiny_res.valid);

  // Clamped translational update must not shrink covariance as aggressively as unclamped
  sloc::CoreConfig cfg_unclamped;
  cfg_unclamped.allow_odomless = true;
  cfg_unclamped.max_update_trans = 0.0;
  sloc::CoreConfig cfg_clamped = cfg_unclamped;
  cfg_clamped.max_update_trans = 0.02;

  sloc::LocalizerCore core_u(cfg_unclamped);
  sloc::LocalizerCore core_c(cfg_clamped);
  auto m = sloc::make_matcher("composed", &wf.grid, cfg_unclamped.match_opt.ndt_voxel);
  core_u.set_map(wf.field);
  core_u.set_matcher(m);
  core_c.set_map(wf.field);
  core_c.set_matcher(m);

  const sloc::Pose2 init_off(gt.x + 0.12, gt.y, gt.theta);
  const sloc::Cov3 init_cov = sloc::Cov3::Identity() * 0.09;
  core_u.set_initial_pose(init_off, init_cov);
  core_c.set_initial_pose(init_off, init_cov);

  const auto out_u = core_u.on_scan(scan);
  const auto out_c = core_c.on_scan(scan);
  ASSERT_TRUE(out_u.accepted);
  ASSERT_TRUE(out_c.accepted);
  EXPECT_GT(out_c.covariance(0, 0), out_u.covariance(0, 0));
}

TEST(LocalizerCoreTest, OdomJumpNarrowProbeFastPathAndWideEscalationWithAdaptedStep)
{
  class RecordingMatcher : public sloc::Matcher {
public:
    explicit RecordingMatcher(std::shared_ptr<sloc::Matcher> inner)
    : inner_(std::move(inner)) {}

    mutable std::vector<sloc::MatchOptions> seen_opts;

    sloc::MatchResult match(
      const sloc::MapField & field, const sloc::Pose2 & prior,
      const sloc::Scan & scan, const sloc::MatchOptions & opt) const override
    {
      seen_opts.push_back(opt);
      return inner_->match(field, prior, scan, opt);
    }

private:
    std::shared_ptr<sloc::Matcher> inner_;
  };

  const auto & wf = shared_warehouse();
  std::mt19937 rng(123);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.noise_std = 0.01;

  auto comp = sloc::make_matcher("composed", &wf.grid, 0.5);
  auto rec = std::make_shared<RecordingMatcher>(comp);

  sloc::CoreConfig cfg;
  cfg.match_opt.window_lin = 0.25;
  cfg.match_opt.window_ang = 0.10;
  cfg.match_opt.step_lin = 0.03;
  cfg.match_opt.step_ang = 0.02;
  cfg.odom_jump_max_trans = 0.30;
  cfg.odom_jump_max_rot = 0.45;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(rec);
  const sloc::Pose2 p0(5.0, 13.5, 0.0);
  const sloc::Pose2 p1(6.0, 13.5, 0.0);
  const sloc::Pose2 p2(6.05, 13.5, 0.0);
  core.on_odom(p0);
  core.set_initial_pose(p0, sloc::Cov3::Identity() * 1e-4);
  ASSERT_TRUE(core.on_scan(sloc::sim::make_scan(wf.grid, p0, scfg, rng)).accepted);

  // 1) Legitimate 1.0m long step with accurate odom: must succeed in 1 narrow probe.
  rec->seen_opts.clear();
  core.on_odom(p1);
  const auto out_long = core.on_scan(sloc::sim::make_scan(wf.grid, p1, scfg, rng));
  ASSERT_TRUE(out_long.accepted);
  EXPECT_EQ(rec->seen_opts.size(), 1u);
  EXPECT_LE(rec->seen_opts.front().window_lin, cfg.match_opt.window_lin + 1e-9);
  EXPECT_NEAR(out_long.pose.x, p1.x, 0.05);

  // 2) Spurious 0.55m odom glitch while robot only moved 0.05m:
  //    must escalate to wide window with adapted coarse step and recover near p2.
  rec->seen_opts.clear();
  core.on_odom(sloc::Pose2(p1.x + 0.55, p1.y, 0.0));
  const auto out_glitch = core.on_scan(sloc::sim::make_scan(wf.grid, p2, scfg, rng));
  ASSERT_TRUE(out_glitch.accepted);
  ASSERT_GE(rec->seen_opts.size(), 2u);
  EXPECT_LE(rec->seen_opts.front().window_lin, cfg.match_opt.window_lin + 1e-9);
  EXPECT_GE(rec->seen_opts.back().window_lin, 0.55 - 1e-9);
  EXPECT_GT(rec->seen_opts.back().step_lin, cfg.match_opt.step_lin);
  EXPECT_NEAR(out_glitch.pose.x, p2.x, 0.06);
}

TEST(LocalizerCoreTest, EmbeddedVersionStringAndBannerAreWellFormed)
{
  const std::string ver(sloc::version_string());
  const std::string banner(sloc::version_banner());
  const std::string semver(sloc::semver_string());
  const std::string branch(sloc::git_branch_string());
  const std::string commit(sloc::git_commit_string());
  const std::string btype(sloc::build_type_string());
  const std::string arch(sloc::target_arch_string());
  const std::string compiler(sloc::compiler_string());
  const std::string bdate(sloc::build_date_string());
  const std::string schemas(sloc::schema_versions_string());

  EXPECT_FALSE(semver.empty());
  EXPECT_FALSE(branch.empty());
  EXPECT_FALSE(commit.empty());
  EXPECT_FALSE(btype.empty());
  EXPECT_FALSE(arch.empty());
  EXPECT_FALSE(compiler.empty());
  EXPECT_FALSE(bdate.empty());
  EXPECT_FALSE(schemas.empty());

  EXPECT_NE(ver.find(semver + "+"), std::string::npos);
  EXPECT_NE(ver.find("." + commit), std::string::npos);
  EXPECT_EQ(banner.rfind("@(#)scan_slam_build:", 0u), 0u);
  EXPECT_NE(banner.find("version=" + semver), std::string::npos);
  EXPECT_NE(banner.find("branch=" + branch), std::string::npos);
  EXPECT_NE(banner.find("commit=" + commit), std::string::npos);
  EXPECT_NE(banner.find("build_type=" + btype), std::string::npos);
  EXPECT_NE(banner.find("arch=" + arch), std::string::npos);
  EXPECT_NE(banner.find("compiler=" + compiler), std::string::npos);
  EXPECT_NE(banner.find("schema=" + schemas), std::string::npos);
  if (sloc::is_dirty_build()) {
    EXPECT_EQ(std::string(sloc::dirty_hash_string()).size(), 7u);
    EXPECT_NE(ver.find(".dirty."), std::string::npos);
    EXPECT_NE(banner.find("dirty=dirty."), std::string::npos);
  } else {
    EXPECT_TRUE(std::string(sloc::dirty_hash_string()).empty());
    EXPECT_NE(banner.find("dirty=clean"), std::string::npos);
  }
}

TEST(LocalizerCoreTest, DegradedRecoveryHysteresisAndSpdCovarianceClamp)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.degraded_after = 2;
  cfg.lost_after = 30;
  cfg.recover_confirm_frames = 3;
  cfg.max_pred_trans_var = 0.50;
  cfg.max_pred_rot_var = 0.25;
  cfg.odom_trans_var_per_m = 0.20;
  cfg.odom_rot_var_per_rad = 0.15;
  cfg.anomaly_window = 0;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  sloc::Pose2 odom(0.0, 0.0, 0.0);
  const sloc::Pose2 p0(5.0, 5.0, 0.0);
  core.on_odom(odom);
  core.set_initial_pose(p0);
  const sloc::Scan dummy = make_dummy_scan();

  // Drive into DEGRADED with large odom steps so covariance hits upper SPD clamp
  sm->next_result.valid = false;
  for (int i = 1; i <= 10; ++i) {
    odom = odom * sloc::Pose2(0.5, 0.0, 0.3);
    core.on_odom(odom);
    const auto out = core.on_scan(dummy);
    EXPECT_FALSE(out.accepted);
    EXPECT_LE(out.covariance(0, 0), cfg.max_pred_trans_var + 1e-9);
    EXPECT_LE(out.covariance(1, 1), cfg.max_pred_trans_var + 1e-9);
    EXPECT_LE(out.covariance(2, 2), cfg.max_pred_rot_var + 1e-9);
    Eigen::SelfAdjointEigenSolver<sloc::Cov3> es(out.covariance);
    EXPECT_EQ(es.info(), Eigen::Success);
    EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);
  }
  EXPECT_EQ(core.state(), sloc::LocState::DEGRADED);

  // Recovery requires 3 consecutive accepted frames; pose updates immediately on frame 1
  sm->next_result.valid = true;
  sm->next_result.score = 0.92;
  sm->next_result.inlier_ratio = 0.92;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-3;

  sm->next_result.pose = core.pose();
  auto out1 = core.on_scan(dummy);
  EXPECT_TRUE(out1.accepted);
  EXPECT_EQ(out1.state, sloc::LocState::DEGRADED);

  sm->next_result.pose = core.pose();
  auto out2 = core.on_scan(dummy);
  EXPECT_TRUE(out2.accepted);
  EXPECT_EQ(out2.state, sloc::LocState::DEGRADED);

  sm->next_result.pose = core.pose();
  auto out3 = core.on_scan(dummy);
  EXPECT_TRUE(out3.accepted);
  EXPECT_EQ(out3.state, sloc::LocState::TRACKING);
}

TEST(LocalizerCoreTest, GlobalTimeoutEscalatesToLostAndPreservesGyroBias)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.use_imu_yaw = true;
  cfg.gyro_bias_init_var = 0.05;
  cfg.gyro_bias_rw_var_per_s = 1e-6;
  cfg.global_timeout_scans = 3;
  cfg.anomaly_window = 0;
  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  const sloc::Pose2 p0(5.0, 5.0, 0.0);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(p0);
  const sloc::Scan dummy = make_dummy_scan();

  // Converge non-zero gyro bias during normal tracking
  sm->next_result.valid = true;
  sm->next_result.pose = p0;
  sm->next_result.score = 0.95;
  sm->next_result.inlier_ratio = 0.95;
  sm->next_result.covariance = sloc::Cov3::Identity() * 1e-4;
  for (int i = 0; i < 15; ++i) {
    core.on_imu_gyro(0.04, 0.1);
    ASSERT_TRUE(core.on_scan(dummy).accepted);
  }
  const double learned_bias = core.gyro_bias();
  ASSERT_GT(learned_bias, 0.02);

  // Enter GLOBAL with failing global_fn -> escalates to LOST on 3rd unrecovered scan
  ASSERT_TRUE(core.request_global(true));
  core.set_global_fn([](const sloc::Scan &, sloc::Pose2 &, double &) {return false;});
  EXPECT_EQ(core.on_scan(dummy).state, sloc::LocState::GLOBAL);
  EXPECT_EQ(core.on_scan(dummy).state, sloc::LocState::GLOBAL);
  EXPECT_EQ(core.on_scan(dummy).state, sloc::LocState::LOST);
  EXPECT_FALSE(core.is_manual_global());

  // Subsequent global recovery from LOST must preserve learned gyro_bias
  core.set_global_fn([&](const sloc::Scan &, sloc::Pose2 & out_p, double & sc) {
      out_p = p0;
      sc = 0.90;
      return true;
    });
  const auto rec_out = core.on_scan(dummy);
  EXPECT_TRUE(rec_out.accepted);
  EXPECT_EQ(rec_out.state, sloc::LocState::TRACKING);
  EXPECT_NEAR(core.gyro_bias(), learned_bias, 1e-9);
}

TEST(LocalizerCoreTest, TimedOutWeakGlobalCandidateDefersToHypotheses)
{
  class FixedScoreMatcher : public sloc::Matcher {
public:
    double score{0.78};
    double inlier{0.62};

    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = true;
      r.pose = prior;
      r.score = score;
      r.inlier_ratio = inlier;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<FixedScoreMatcher>();
  sloc::Scan dummy;
  dummy.points.emplace_back(1.0, 0.0);

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.hyp_min_score = 0.70;
  cfg.hyp_min_inlier = 0.65;
  cfg.anomaly_window = 0;

  // 1) timed_out=true 且内点率 0.62 < hyp_min_inlier(0.65)：不得直通 TRACKING
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    ASSERT_TRUE(core.request_global(true));
    core.set_global_multi_fn([](const sloc::Scan &) {
        sloc::GlobalResult g;
        g.valid = true;
        g.timed_out = true;
        g.pose = sloc::Pose2(6.7, -10.6, 1.55);
        g.score = 0.78;
        return g;
      });
    const auto out = core.on_scan(dummy);
    EXPECT_FALSE(out.accepted);
    EXPECT_EQ(out.state, sloc::LocState::GLOBAL);
    EXPECT_FALSE(core.hypothesis_poses().empty());
  }

  // 2) timed_out=false（穷举完成）时，同样候选允许直接进入 TRACKING（不劣化遮挡场景）
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    ASSERT_TRUE(core.request_global(true));
    core.set_global_multi_fn([](const sloc::Scan &) {
        sloc::GlobalResult g;
        g.valid = true;
        g.timed_out = false;
        g.pose = sloc::Pose2(6.7, -10.6, 1.55);
        g.score = 0.78;
        return g;
      });
    const auto out = core.on_scan(dummy);
    EXPECT_TRUE(out.accepted);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  }

  // 3) timed_out=true 即使高内点也要在后续帧重新确认
  {
    sm->inlier = 0.81;
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    ASSERT_TRUE(core.request_global(true));
    core.set_global_multi_fn([](const sloc::Scan &) {
        sloc::GlobalResult g;
        g.valid = true;
        g.timed_out = true;
        g.pose = sloc::Pose2(6.6, -17.1, 1.50);
        g.score = 0.79;
        return g;
      });
    const auto out = core.on_scan(dummy);
    EXPECT_FALSE(out.accepted);
    EXPECT_EQ(out.state, sloc::LocState::GLOBAL);
    ASSERT_EQ(core.hypothesis_count(), 1u);
    const auto confirmed = core.on_scan(dummy);
    EXPECT_TRUE(confirmed.accepted);
    EXPECT_EQ(confirmed.state, sloc::LocState::TRACKING);
  }
}

TEST(LocalizerCoreTest, TimedOutAmbiguousGlobalDropsIncompletePoolForRetry)
{
  struct FixedHighMatcher : public sloc::Matcher
  {
    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = true;
      r.pose = prior;
      r.score = (prior.x < 5.0) ? 0.903 : 0.900;
      r.inlier_ratio = 0.90;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  sloc::Scan dummy;
  dummy.points.emplace_back(1.0, 0.0);

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.min_score = 0.45;
  cfg.min_inlier_ratio = 0.50;
  cfg.hyp_min_score = 0.70;
  cfg.hyp_min_inlier = 0.65;
  cfg.hyp_ambiguity_margin = 0.03;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(std::make_shared<FixedHighMatcher>());
  int calls = 0;
  core.set_global_multi_fn([&](const sloc::Scan &) {
    ++calls;
    sloc::GlobalResult g;
    g.valid = true;
    g.timed_out = (calls == 1);
    g.request_id = static_cast<std::uint64_t>(calls);
    g.source = "bnb";
    g.score = 0.90;
    if (calls == 1) {
      g.pose = sloc::Pose2(3.0, 5.0, 0.0);
      g.alternates.push_back(sloc::Pose2(8.0, 5.0, 0.0));
    } else {
      g.pose = sloc::Pose2(12.0, 5.0, 0.0);
    }
    return g;
  });

  core.request_global();
  const auto out1 = core.on_scan(dummy);
  EXPECT_EQ(out1.state, sloc::LocState::GLOBAL);
  EXPECT_FALSE(out1.accepted);
  EXPECT_EQ(core.hypothesis_count(), 0u);

  const auto out2 = core.on_scan(dummy);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(out2.state, sloc::LocState::TRACKING);
  EXPECT_TRUE(out2.accepted);
  EXPECT_NEAR(out2.pose.x, 12.0, 0.05);
}

TEST(LocalizerCoreTest, TimedOutWeakLowInlierDropsAndDoesNotBlockRetry)
{
  struct FixedScoreMatcher : public sloc::Matcher
  {
    double score{0.58};
    double inlier{0.18};
    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = true;
      r.pose = prior;
      r.score = score;
      r.inlier_ratio = inlier;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<FixedScoreMatcher>();
  sloc::Scan dummy;
  dummy.points.emplace_back(1.0, 0.0);

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.hyp_min_score = 0.55;
  cfg.hyp_min_inlier = 0.55;
  cfg.anomaly_window = 0;

  // 1) timed_out_weak with low inlier (0.18 < min_inlier_ratio 0.45) must NOT seed
  //    hypotheses_ and must immediately allow global search retry on the next scan.
  {
    int global_calls = 0;
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    ASSERT_TRUE(core.request_global(true));
    core.set_global_multi_fn([&](const sloc::Scan &) {
        ++global_calls;
        sloc::GlobalResult g;
        g.valid = true;
        g.timed_out = true;
        g.pose = sloc::Pose2(0.88, -7.78, 2.33);
        g.score = 0.52;
        return g;
      });
    const auto out1 = core.on_scan(dummy);
    EXPECT_FALSE(out1.accepted);
    EXPECT_EQ(out1.state, sloc::LocState::GLOBAL);
    EXPECT_TRUE(core.hypothesis_poses().empty());
    EXPECT_EQ(global_calls, 1);

    const auto out2 = core.on_scan(dummy);
    EXPECT_FALSE(out2.accepted);
    EXPECT_EQ(out2.state, sloc::LocState::GLOBAL);
    EXPECT_EQ(global_calls, 2);
  }

  // 2) Marginal timed_out_weak (inlier 0.50 >= min_inlier_ratio 0.45, < hyp_min_inlier 0.55)
  //    seeds temporarily but still yields back to global retry once unconfirmed.
  {
    sm->inlier = 0.50;
    int global_calls = 0;
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(sm);
    core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
    ASSERT_TRUE(core.request_global(true));
    core.set_global_multi_fn([&](const sloc::Scan &) {
        ++global_calls;
        sloc::GlobalResult g;
        g.valid = true;
        g.timed_out = true;
        g.pose = sloc::Pose2(0.88, -7.78, 2.33);
        g.score = 0.58;
        return g;
      });
    (void)core.on_scan(dummy);
    EXPECT_FALSE(core.hypothesis_poses().empty());
    EXPECT_EQ(global_calls, 1);

    (void)core.on_scan(dummy);
    EXPECT_EQ(global_calls, 2);
  }
}

TEST(LocalizerCoreTest, LowConfidenceMahalRejectionDoesNotInflateCovariance)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.match_opt.window_lin = 0.25;
  cfg.match_opt.window_ang = 0.20;
  cfg.odom_trans_var_per_m = 1e-3;
  cfg.odom_trans_var_per_rad = 1.5e-2;
  cfg.odom_rot_var_per_rad = 1.5e-2;
  cfg.mahal_gate = 9.0;
  cfg.mahal_soft_min_score = 0.85;
  cfg.mahal_soft_min_inlier = 0.80;
  cfg.mahal_soft_max_cond = 25.0;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);

  sloc::Pose2 odom(0.0, 0.0, 0.0);
  const sloc::Pose2 p0(5.0, 5.0, 0.0);
  core.on_odom(odom);
  core.set_initial_pose(p0, sloc::Cov3::Identity() * 2.5e-3);

  const sloc::Scan dummy = make_dummy_scan();
  sm->next_result.valid = true;
  sm->next_result.score = 0.74;
  sm->next_result.inlier_ratio = 0.47;
  sm->next_result.covariance = sloc::Cov3::Identity() * 2.0e-3;

  // 遮挡原地旋转期间，低内点率 (0.47 < 0.80) 的 0.53m 错峰连续触发 kMahal：
  // 绝不能通过未门控的秩 1 膨胀把 P4_ 吹大到 ~0.28 m^2 从而放行误跳。
  for (int i = 0; i < 6; ++i) {
    odom = odom * sloc::Pose2(0.0, 0.0, -0.10);
    core.on_odom(odom);
    const double th = sloc::wrap_angle(-0.10 * (i + 1));
    sm->next_result.pose = sloc::Pose2(p0.x, p0.y + 0.53, sloc::wrap_angle(th - 0.20));
    const auto out = core.on_scan(dummy);
    EXPECT_FALSE(out.accepted) << "frame " << i;
    EXPECT_EQ(out.diag.reject_flags, sloc::GateFlag::kMahal) << "frame " << i;
    const double max_xy_var = core.last_cov().topLeftCorner<2, 2>().maxCoeff();
    EXPECT_LT(max_xy_var, 0.03) << "frame " << i;
  }
}

TEST(LocalizerCoreTest, DegenerateCorridorMahalRejectionNeverInflatesAcrossMultipleFrames)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.match_opt.window_lin = 0.25;
  cfg.match_opt.window_ang = 0.20;
  cfg.mahal_gate = 9.0;
  cfg.mahal_soft_min_score = 0.85;
  cfg.mahal_soft_min_inlier = 0.80;
  cfg.mahal_soft_max_cond = 25.0;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0), sloc::Cov3::Identity() * 1e-4);

  const sloc::Scan dummy = make_dummy_scan();
  sm->next_result.valid = true;
  sm->next_result.score = 0.96;
  sm->next_result.inlier_ratio = 0.94;
  sm->next_result.covariance = sloc::Cov3::Zero();
  sm->next_result.covariance(0, 0) = 5e-2;  // cond = 100 > 25
  sm->next_result.covariance(1, 1) = 5e-4;
  sm->next_result.covariance(2, 2) = 5e-4;
  sm->next_result.pose = sloc::Pose2(5.0, 5.28, 0.0);

  for (int i = 0; i < 6; ++i) {
    const auto out = core.on_scan(dummy);
    EXPECT_FALSE(out.accepted) << "frame " << i;
    EXPECT_EQ(out.diag.reject_flags, sloc::GateFlag::kMahal) << "frame " << i;
    EXPECT_LT(core.last_cov()(1, 1), 1e-3) << "frame " << i;
  }
}

TEST(LocalizerCoreTest, MahalSoftGateRequiresSameBasinConfirmationAfterUnrelatedRejectStreak)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<ScriptedMatcher>();

  sloc::CoreConfig cfg;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.mahal_gate = 9.0;
  cfg.mahal_soft_min_score = 0.85;
  cfg.mahal_soft_min_inlier = 0.80;
  cfg.mahal_soft_max_cond = 25.0;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0), sloc::Cov3::Identity() * 1e-4);

  const sloc::Scan dummy = make_dummy_scan();
  sm->next_result.valid = true;
  sm->next_result.covariance = sloc::Cov3::Identity() * 5e-4;

  // 1) 前 3 帧因遮挡 kInlier 被拒（reject_streak_ 累计至 3）
  sm->next_result.pose = sloc::Pose2(5.0, 5.0, 0.0);
  sm->next_result.score = 0.70;
  sm->next_result.inlier_ratio = 0.30;
  for (int i = 0; i < 3; ++i) {
    const auto out = core.on_scan(dummy);
    EXPECT_FALSE(out.accepted);
    EXPECT_EQ(out.diag.reject_flags, sloc::GateFlag::kInlier);
  }

  // 2) 第 4 帧首次出现高分异峰 (+0.40m, 0)：尽管 reject_streak_>=1，仍须拒绝并仅登记候选盆地
  sm->next_result.pose = sloc::Pose2(5.40, 5.0, 0.0);
  sm->next_result.score = 0.95;
  sm->next_result.inlier_ratio = 0.92;
  const auto out4 = core.on_scan(dummy);
  EXPECT_FALSE(out4.accepted);
  EXPECT_EQ(out4.diag.reject_flags, sloc::GateFlag::kMahal);

  // 3) 第 5 帧跳到另一不同盆地 (0, +0.40m)：与上帧候选相距 0.57m > 0.15m，不确认，改登记新盆地
  sm->next_result.pose = sloc::Pose2(5.0, 5.40, 0.0);
  const auto out5 = core.on_scan(dummy);
  EXPECT_FALSE(out5.accepted);
  EXPECT_EQ(out5.diag.reject_flags, sloc::GateFlag::kMahal);

  // 4) 第 6 帧连续落入同一盆地 (0.02, +0.39m)：同盆地确认通过，平滑软放行
  sm->next_result.pose = sloc::Pose2(5.02, 5.39, 0.0);
  const auto out6 = core.on_scan(dummy);
  EXPECT_TRUE(out6.accepted);
  EXPECT_EQ(out6.state, sloc::LocState::TRACKING);
  EXPECT_GT(out6.pose.y, 5.15);
}

TEST(LocalizerCore, ImuScaleAnomalyTripsAndFallsBackToOdom)
{
  const auto grid = sloc::sim::make_warehouse(0.05);
  auto field = std::make_shared<sloc::MapField>();
  ASSERT_TRUE(field->build(grid, 0.20));

  sloc::CoreConfig cfg;
  cfg.use_imu_yaw = true;
  cfg.enable_imu_scale_guard = true;
  cfg.min_score = 0.45;
  cfg.min_inlier_ratio = 0.45;
  cfg.match_opt.window_lin = 0.35;
  cfg.match_opt.window_ang = 0.35;
  sloc::LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(std::make_shared<sloc::CorrelativeMatcher>());

  sloc::Pose2 gt(5.0, 5.0, 0.0);
  core.set_initial_pose(gt);
  core.on_odom(gt);

  std::mt19937 rng(42);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.01;

  // Prime first_fix_
  auto out0 = core.on_scan(sloc::sim::make_scan(grid, gt, scfg, rng));
  ASSERT_TRUE(out0.accepted);

  bool saw_trip_diag = false;
  const double dt = 0.1;
  const double true_dyaw = 0.08;  // 0.8 rad/s
  for (int i = 0; i < 12; ++i) {
    gt.theta = sloc::wrap_angle(gt.theta + true_dyaw);
    core.on_odom(gt);
    // Inject 1/4x scaled gyro (same 4x scale fault observed on RK3399 field robot)
    core.on_imu_gyro(0.25 * (true_dyaw / dt), dt);
    auto out = core.on_scan(sloc::sim::make_scan(grid, gt, scfg, rng));
    if (out.diag.imu_scale_anomaly) {
      saw_trip_diag = true;
    }
  }
  EXPECT_TRUE(core.imu_scale_anomaly_detected());
  EXPECT_TRUE(saw_trip_diag);
  EXPECT_NEAR(core.last_imu_scale_ratio(), 0.25, 0.12);
  EXPECT_NEAR(core.gyro_bias(), 0.0, 1e-6);

  // After trip, even extreme bogus IMU gyro must be ignored and odom keeps tracking accurate
  for (int i = 0; i < 6; ++i) {
    gt.theta = sloc::wrap_angle(gt.theta + 0.15);
    core.on_odom(gt);
    core.on_imu_gyro(-3.0, dt);
    auto out = core.on_scan(sloc::sim::make_scan(grid, gt, scfg, rng));
    ASSERT_TRUE(out.accepted) << "post-trip step " << i;
    EXPECT_LT(std::abs(sloc::wrap_angle(out.pose.theta - gt.theta)), 0.05);
  }
}

TEST(LocalizerCoreTest, IeskfTrackingHitsDirectPathAndFallsBackOnOdomJump)
{
  using namespace sloc;  // NOLINT
  const auto grid = sim::make_warehouse(0.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(grid, 0.20));

  CoreConfig cfg;
  cfg.enable_ieskf_tracking = true;
  cfg.use_imu_yaw = false;
  LocalizerCore loc(cfg);
  loc.set_map(field);
  loc.set_matcher(std::make_shared<ComposedMatcher>(
    std::make_shared<CorrelativeMatcher>(), std::make_shared<FieldGnMatcher>()));

  std::mt19937 rng(909);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;

  Pose2 gt(5.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  loc.set_initial_pose(gt);
  loc.on_odom(odom);
  Pose2 last_pose;
  for (int i = 0; i < 15; ++i) {
    if (i > 0) {
      gt = gt * Pose2(0.15, 0.0, 0.0);
      odom = odom * Pose2(0.15, 0.0, 0.0);
      loc.on_odom(odom);
    }
    const auto out = loc.on_scan(sim::make_scan(grid, gt, scfg, rng));
    EXPECT_TRUE(out.accepted);
    last_pose = out.pose;
  }
  EXPECT_GE(loc.ieskf_direct_frames(), 10u);
  EXPECT_LT(std::hypot(last_pose.x - gt.x, last_pose.y - gt.y), 0.08);

  // 注入异常里程计大跳变，验证自动回退粗搜宽窗并保持跟踪
  gt = gt * Pose2(0.10, 0.0, 0.0);
  odom = odom * Pose2(0.10, 0.0, 0.80);
  loc.on_odom(odom);
  const auto res_jump = loc.on_scan(sim::make_scan(grid, gt, scfg, rng));
  EXPECT_TRUE(res_jump.diag.odom_jump);
  EXPECT_TRUE(res_jump.accepted);
  EXPECT_LT(std::hypot(res_jump.pose.x - gt.x, res_jump.pose.y - gt.y), 0.12);
}

TEST(LocalizerCoreTest, TiltGuardInflatesObservationCovAndLongitudinalDegeneracyFlagsDiag)
{
  struct AnisoMatcher : public sloc::Matcher
  {
    sloc::Pose2 target{3.20, 5.0, 0.0};
    double var_x{0.25};
    double var_y{0.01};
    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 &,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = true;
      r.pose = target;
      r.score = 0.90;
      r.inlier_ratio = 0.92;
      r.covariance = sloc::Cov3::Zero();
      r.covariance(0, 0) = var_x;
      r.covariance(1, 1) = var_y;
      r.covariance(2, 2) = 1e-3;
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  sloc::Scan dummy;
  dummy.points.emplace_back(1.0, 0.0);

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.max_tilt_rad = 0.1745;
  cfg.longitudinal_degrade_sigma_m = 0.35;
  cfg.max_cov_eig = 5.0;

  auto run_once = [&](double roll) {
      sloc::LocalizerCore core(cfg);
      core.set_map(wf.field);
      core.set_matcher(std::make_shared<AnisoMatcher>());
      core.set_initial_pose(sloc::Pose2(3.0, 5.0, 0.0), sloc::Cov3::Identity() * 0.04);
      core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
      core.on_imu_tilt(roll, 0.0);
      return core.on_scan(dummy);
    };

  const auto out_level = run_once(0.01);
  const auto out_tilt = run_once(0.30);

  EXPECT_TRUE(out_level.accepted);
  EXPECT_FALSE(out_level.diag.tilt_guarded);
  EXPECT_TRUE(out_level.diag.longitudinal_degraded);
  EXPECT_GE(out_level.diag.cov_max_trans_sigma_m, 0.49);

  EXPECT_TRUE(out_tilt.accepted);
  EXPECT_TRUE(out_tilt.diag.tilt_guarded);
  // 倾角门控膨胀观测协方差后，EKF 对倾斜扫描的拉动幅度应明显小于水平帧
  EXPECT_LT(out_tilt.pose.x - 3.0, out_level.pose.x - 3.0);
}

TEST(LocalizerCoreTest, ColdStartAmbiguousPoolRequiresMotionBeforePromotion)
{
  struct SymCorridorMatcher : public sloc::Matcher
  {
    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = true;
      r.pose = prior;
      // 两个对称分支分差极小（< hyp_ambiguity_margin）
      r.score = (prior.x < 6.0) ? 0.89 : 0.88;
      r.inlier_ratio = 0.90;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  sloc::Scan scan;
  for (int i = 0; i < 24; ++i) {
    const double a = static_cast<double>(i) * (2.0 * 3.1415926 / 24.0);
    scan.points.emplace_back(2.0 * std::cos(a), 2.0 * std::sin(a));
  }

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.min_score = 0.45;
  cfg.min_inlier_ratio = 0.50;
  cfg.hyp_min_score = 0.70;
  cfg.hyp_min_inlier = 0.65;
  cfg.hyp_ambiguity_margin = 0.03;
  cfg.hyp_promote_posterior = 0.55;
  cfg.cold_ambig_min_disp_m = 0.80;
  cfg.cold_ambig_min_rot_rad = 0.35;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(std::make_shared<SymCorridorMatcher>());
  bool called = false;
  core.set_global_multi_fn([&](const sloc::Scan &) {
    sloc::GlobalResult g;
    if (!called) {
      called = true;
      g.valid = true;
      g.score = 0.89;
      g.pose = sloc::Pose2(3.0, 5.0, 0.0);
      g.alternates.push_back(sloc::Pose2(10.0, 5.0, 0.0));
    }
    return g;
  });

  core.request_global(true);
  sloc::Pose2 odom(0.0, 0.0, 0.0);
  core.on_odom(odom);
  const auto out0 = core.on_scan(scan);
  EXPECT_EQ(out0.state, sloc::LocState::GLOBAL);

  // 静止状态下即使多帧推进，对称竞争假设仍在歧义带内，禁止提前晋升
  for (int i = 0; i < 5; ++i) {
    core.on_odom(odom);
    const auto out_static = core.on_scan(scan);
    EXPECT_EQ(out_static.state, sloc::LocState::GLOBAL);
  }

  // 累计位移达到 0.90 m (>= 0.80 m) 后，放行晋升到 TRACKING
  bool promoted = false;
  for (int i = 1; i <= 5; ++i) {
    odom.x += 0.25;
    core.on_odom(odom);
    const auto out_move = core.on_scan(scan);
    if (out_move.state == sloc::LocState::TRACKING) {
      promoted = true;
      break;
    }
  }
  EXPECT_TRUE(promoted);
}

TEST(LocalizerCoreTest, ReflectorAndExternalAnchorBreakColdStartSymmetry)
{
  struct EqualScoreMatcher : public sloc::Matcher
  {
    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = true;
      r.pose = prior;
      r.score = 0.86;
      r.inlier_ratio = 0.90;
      r.covariance = sloc::Cov3::Identity() * 1e-3;
      return r;
    }
  };

  const auto & wf = shared_warehouse();
  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.min_score = 0.45;
  cfg.min_inlier_ratio = 0.50;
  cfg.hyp_min_score = 0.70;
  cfg.hyp_min_inlier = 0.65;
  cfg.hyp_ambiguity_margin = 0.03;

  // 1) 外部锚点先验打破对称性，单帧锁定 x=10.0
  {
    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_matcher(std::make_shared<EqualScoreMatcher>());
    core.set_external_anchor(sloc::Pose2(10.0, 5.0, 0.0), 2.0, 0.10);
    core.set_global_multi_fn([](const sloc::Scan &) {
      sloc::GlobalResult g;
      g.valid = true;
      g.score = 0.86;
      g.pose = sloc::Pose2(3.0, 5.0, 0.0);
      g.alternates.push_back(sloc::Pose2(10.0, 5.0, 0.0));
      return g;
    });
    sloc::Scan dummy;
    dummy.points.emplace_back(1.0, 0.0);
    core.request_global(true);
    const auto out = core.on_scan(dummy);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    EXPECT_TRUE(out.accepted);
    EXPECT_NEAR(out.pose.x, 10.0, 0.05);
  }

  // 2) 仅靠反光柱强度层打破对称性，单帧锁定 x=10.0
  {
    auto ilayer = std::make_shared<sloc::IntensityLayer2D>();
    ilayer->ensureGrid(400, 200, 0.0, 0.0, 0.05);
    sloc::Scan map_refl;
    for (int k = 0; k < 4; ++k) {
      map_refl.points.emplace_back(1.0, static_cast<double>(k) * 0.05);
      map_refl.intensities.push_back(240.0f);
    }
    ilayer->insertScan(sloc::Pose2(10.0, 5.0, 0.0), map_refl);

    sloc::LocalizerCore core(cfg);
    core.set_map(wf.field);
    core.set_intensity_layer(ilayer);
    core.set_matcher(std::make_shared<EqualScoreMatcher>());
    core.set_global_multi_fn([](const sloc::Scan &) {
      sloc::GlobalResult g;
      g.valid = true;
      g.score = 0.86;
      g.pose = sloc::Pose2(3.0, 5.0, 0.0);
      g.alternates.push_back(sloc::Pose2(10.0, 5.0, 0.0));
      return g;
    });
    core.request_global(true);
    const auto out = core.on_scan(map_refl);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    EXPECT_TRUE(out.accepted);
    EXPECT_NEAR(out.pose.x, 10.0, 0.05);
  }
}

TEST(LocalizerCoreTest, SevereWallContradictionTriggersFastGlobalKidnap)
{
  // 验证连续 5 帧出现极低分且穿墙硬矛盾（wvis < 0.25）时，无需等待 8 帧常规异常窗，
  // 立即触发 GLOBAL 绑架自愈，防止绑架后继续盲走撞入对称区假锁。
  const auto grid = sloc::sim::make_warehouse(0.05);
  auto field = std::make_shared<sloc::MapField>();
  ASSERT_TRUE(field->build(grid, 0.20));

  sloc::CoreConfig cfg;
  cfg.anomaly_window = 10;
  cfg.anomaly_bad_threshold = 8;
  cfg.severe_kidnap_frames = 5;
  sloc::LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(std::make_shared<sloc::ComposedMatcher>(
    std::make_shared<sloc::CorrelativeMatcher>(), std::make_shared<sloc::FieldGnMatcher>()));

  const sloc::Pose2 true_pose(13.5, 26.75, 1.57);
  const sloc::Pose2 wrong_pose(2.0, 14.75, -1.57);
  core.set_initial_pose(wrong_pose);

  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  std::mt19937 rng(42);
  const sloc::Scan scan = sloc::sim::make_scan(grid, true_pose, scfg, rng);

  int kidnap_frame = -1;
  for (int i = 0; i < 6; ++i) {
    core.on_odom(wrong_pose);
    const auto out = core.on_scan(scan);
    if (out.diag.kidnap_triggered && out.state == sloc::LocState::GLOBAL) {
      kidnap_frame = i;
      break;
    }
  }
  EXPECT_GE(kidnap_frame, 0);
  EXPECT_LT(kidnap_frame, 5);  // 第 5 帧（0-indexed 为 4）即触发，早于 8 帧常规异常窗
}

namespace
{
class GlobalGuardStubMatcher : public sloc::Matcher
{
public:
  double score{0.5};
  double inlier{0.5};
  sloc::MatchResult match(
    const sloc::MapField &, const sloc::Pose2 & prior,
    const sloc::Scan &, const sloc::MatchOptions &) const override
  {
    sloc::MatchResult r;
    r.valid = true;
    r.pose = prior;
    r.score = score;
    r.inlier_ratio = inlier;
    r.covariance = sloc::Cov3::Identity() * 0.01;
    return r;
  }
};
}  // namespace

TEST(LocalizerCoreTest, GlobalRecoveryRejectsBelowMinFloorWithoutTimeout)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<GlobalGuardStubMatcher>();
  sm->score = 0.48;
  sm->inlier = 0.44;
  sloc::Scan dummy;
  dummy.points.emplace_back(1.0, 0.0);

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.min_score = 0.55;
  cfg.min_inlier_ratio = 0.60;
  cfg.global_timeout_scans = 2;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  ASSERT_TRUE(core.request_global(true));
  core.set_global_multi_fn([](const sloc::Scan &) {
      sloc::GlobalResult g;
      g.valid = true;
      g.timed_out = false;
      g.pose = sloc::Pose2(6.7, -10.6, 1.55);
      g.score = 0.48;
      return g;
    });

  const auto out1 = core.on_scan(dummy);
  EXPECT_FALSE(out1.accepted);
  EXPECT_EQ(out1.state, sloc::LocState::GLOBAL);
  EXPECT_TRUE(core.hypothesis_poses().empty());

  const auto out2 = core.on_scan(dummy);
  EXPECT_FALSE(out2.accepted);
  EXPECT_EQ(out2.state, sloc::LocState::LOST);
  EXPECT_TRUE(out2.diag.global_timeout_lost);
}

TEST(LocalizerCoreTest, EmptySeededHypothesesStillAdvanceGlobalTimeoutToLost)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<GlobalGuardStubMatcher>();
  sm->score = 0.40;
  sm->inlier = 0.20;
  sloc::Scan dummy;
  dummy.points.emplace_back(1.0, 0.0);

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.hyp_min_score = 0.70;
  cfg.hyp_min_inlier = 0.65;
  cfg.global_timeout_scans = 2;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  ASSERT_TRUE(core.request_global(true));
  core.set_global_multi_fn([](const sloc::Scan &) {
      sloc::GlobalResult g;
      g.valid = true;
      g.timed_out = true;
      g.pose = sloc::Pose2(6.7, -10.6, 1.55);
      g.score = 0.40;
      return g;
    });

  const auto out1 = core.on_scan(dummy);
  EXPECT_FALSE(out1.accepted);
  EXPECT_EQ(out1.state, sloc::LocState::GLOBAL);
  EXPECT_TRUE(core.hypothesis_poses().empty());

  const auto out2 = core.on_scan(dummy);
  EXPECT_FALSE(out2.accepted);
  EXPECT_EQ(out2.state, sloc::LocState::LOST);
  EXPECT_TRUE(out2.diag.global_timeout_lost);
}

TEST(LocalizerCoreTest, AtlasBevHypForcesMultiHypothesisConfirmationInsteadOfDirectLock)
{
  const auto & wf = shared_warehouse();
  auto sm = std::make_shared<GlobalGuardStubMatcher>();
  sm->score = 0.68;
  sm->inlier = 0.62;
  sloc::Scan dummy;
  dummy.points.emplace_back(1.0, 0.0);

  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.min_score = 0.35;
  cfg.min_inlier_ratio = 0.45;
  cfg.hyp_min_score = 0.70;
  cfg.hyp_min_inlier = 0.65;
  cfg.anomaly_window = 0;

  sloc::LocalizerCore core(cfg);
  core.set_map(wf.field);
  core.set_matcher(sm);
  core.on_odom(sloc::Pose2(0.0, 0.0, 0.0));
  ASSERT_TRUE(core.request_global(true));
  core.set_global_multi_fn([](const sloc::Scan &) {
      sloc::GlobalResult g;
      g.valid = true;
      g.timed_out = false;
      g.source = "atlas_bev_hyp";
      g.pose = sloc::Pose2(6.7, -10.6, 1.55);
      g.score = 0.68;
      return g;
    });

  const auto out = core.on_scan(dummy);
  EXPECT_FALSE(out.accepted);
  EXPECT_EQ(out.state, sloc::LocState::GLOBAL);
  EXPECT_FALSE(core.hypothesis_poses().empty());
}

TEST(LocalizerCoreTest, ManualSearchWithOdomPreservesHealthyHeading)
{
  for (bool manual : {false, true}) {
    auto matcher = std::make_shared<GlobalGuardStubMatcher>();
    matcher->score = 0.91;
    matcher->inlier = 0.93;
    sloc::CoreConfig cfg;
    cfg.use_map_prior = false;
    sloc::LocalizerCore core(cfg);
    core.set_matcher(matcher);
    core.set_map(shared_warehouse().field);
    core.on_odom({});
    core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0));
    ASSERT_TRUE(core.request_global(manual));
    core.set_global_multi_fn([](const sloc::Scan &) {
        sloc::GlobalResult g;
        g.valid = true;
        g.timed_out = true;
        g.pose = sloc::Pose2(24.0, 5.0, 3.14);
        g.score = 0.95;
        return g;
      });
    core.on_odom(sloc::Pose2(0.08, 0.0, 0.01));
    const auto out = core.on_scan(make_dummy_scan());
    ASSERT_TRUE(out.accepted);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    EXPECT_NEAR(out.pose.x, 5.08, 1e-6);
    EXPECT_NEAR(out.pose.theta, 0.01, 1e-6);
    EXPECT_FALSE(core.is_manual_global());
    EXPECT_EQ(core.hypothesis_count(), 0u);
  }
}

TEST(LocalizerCoreTest, FarIncompleteAndWeakModesRetryButKidnapCanRecover)
{
  class TwoRooms : public sloc::Matcher
  {
public:
    bool strong{false};
    sloc::MatchResult match(
      const sloc::MapField &, const sloc::Pose2 & prior,
      const sloc::Scan &, const sloc::MatchOptions &) const override
    {
      sloc::MatchResult r;
      r.valid = prior.x > 10.0;
      r.pose = prior;
      r.inlier_ratio = strong ? 0.91 : 0.68;
      r.score = strong ? 0.94 : 0.77;
      r.covariance = sloc::Cov3::Identity() * 0.02;
      return r;
    }
  };
  auto matcher = std::make_shared<TwoRooms>();
  sloc::CoreConfig cfg;
  cfg.use_visibility_check = false;
  cfg.use_map_prior = false;
  cfg.global_timeout_scans = 2;
  sloc::LocalizerCore core(cfg);
  core.set_matcher(matcher);
  core.set_map(shared_warehouse().field);
  core.on_odom({});
  core.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0));
  ASSERT_TRUE(core.request_global(true));
  int calls = 0;
  core.set_global_multi_fn([&](const sloc::Scan &) {
      sloc::GlobalResult g;
      g.valid = true;
      g.timed_out = (++calls == 1);
      g.pose = sloc::Pose2(24.0, 5.0, 3.14);
      g.score = 0.95;
      return g;
    });
  sloc::Scan scan;
  scan.points.assign(24, sloc::Vec2(1.0, 0.0));
  matcher->strong = true;
  EXPECT_FALSE(core.on_scan(scan).accepted);
  matcher->strong = false;
  const auto lost = core.on_scan(scan);
  EXPECT_FALSE(lost.accepted);
  EXPECT_TRUE(lost.diag.global_timeout_lost);
  EXPECT_EQ(core.on_scan(scan).state, sloc::LocState::LOST);
  EXPECT_EQ(core.hypothesis_count(), 0u);
  matcher->strong = true;
  EXPECT_FALSE(core.on_scan(scan).accepted);
  EXPECT_FALSE(core.on_scan(scan).accepted);
  const auto recovered = core.on_scan(scan);
  EXPECT_TRUE(recovered.accepted);
  EXPECT_NEAR(recovered.pose.x, 24.0, 1e-6);
  EXPECT_EQ(calls, 4);
}

TEST(LocalizerCoreTest, LocalContinuationRequiresMotionAndAnObservedAnchor)
{
  const auto & wf = shared_warehouse();
  const sloc::Pose2 origin(10.0, 8.5, 0.4);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.0;
  std::mt19937 rng(7);
  auto matcher = std::make_shared<ScriptedMatcher>();
  matcher->offset_from_prior = true;
  matcher->next_result.valid = true;
  matcher->next_result.score = 0.55;
  matcher->next_result.inlier_ratio = 0.45;
  matcher->next_result.covariance = sloc::Cov3::Identity() * 0.001;
  sloc::LocalizerCore core;
  core.set_matcher(matcher);
  core.set_map(wf.field);
  core.set_global_multi_fn([](const sloc::Scan &) {return sloc::GlobalResult{};});
  const auto step = [&](double distance) {
      const auto p = origin * sloc::Pose2(distance, 0.0, 0.0);
      core.on_odom(p);
      return core.on_scan(sloc::sim::make_scan(wf.grid, p, scfg, rng));
    };

  core.on_odom(origin);
  core.set_initial_pose(origin);
  ASSERT_TRUE(core.request_global());
  for (int i = 1; i <= 8; ++i) {
    EXPECT_FALSE(step(0.04 * i).accepted);
  }
  core.on_odom(origin);
  core.set_initial_pose(origin);
  ASSERT_TRUE(step(0.0).accepted);
  ASSERT_TRUE(core.request_global(false));
  EXPECT_FALSE(core.request_global(false));
  ASSERT_TRUE(core.request_global(true));
  EXPECT_FALSE(core.request_global(true));
  for (int i = 1; i <= 4; ++i) {
    EXPECT_FALSE(step(0.04 * i).accepted);
  }
  for (int i = 0; i < 8; ++i) {
    EXPECT_FALSE(step(0.16).accepted);
  }
  EXPECT_FALSE(step(0.20).accepted);
  EXPECT_FALSE(step(0.24).accepted);
  matcher->prior_offset.x = 0.20;
  EXPECT_FALSE(step(0.28).accepted);
  matcher->prior_offset.x = 0.0;
  EXPECT_FALSE(step(0.32).accepted);
  EXPECT_FALSE(step(0.36).accepted);
  const auto out = step(0.40);
  ASSERT_TRUE(out.accepted);
  EXPECT_TRUE(out.diag.local_recovery);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_LT(out.diag.raw_inlier, out.inlier_ratio);
  EXPECT_NEAR(out.pose.x, origin.x + 0.4 * std::cos(origin.theta), 1e-6);
  EXPECT_FALSE(core.is_manual_global());

  ASSERT_TRUE(step(0.44).accepted);
  ASSERT_TRUE(core.request_global());
  for (int i = 0; i < 9; ++i) {
    EXPECT_FALSE(step(0.90 + i * 0.04).accepted);
  }
  core.on_odom(origin);
  core.set_initial_pose(origin);
  ASSERT_TRUE(step(0.0).accepted);
  ASSERT_TRUE(core.request_global());
  EXPECT_FALSE(step(0.04).accepted);
  core.on_odom_unavailable();
  for (int i = 0; i < 8; ++i) {
    EXPECT_FALSE(step(0.08 + i * 0.04).accepted);
  }
}

TEST(LocalizerCoreTest, LocalContinuationDoesNotRenewExpiredOdometry)
{
  const auto & wf = shared_warehouse();
  sloc::LocalizerCore core;
  auto matcher = std::make_shared<ScriptedMatcher>();
  matcher->offset_from_prior = true;
  matcher->next_result.valid = true;
  matcher->next_result.score = 0.6;
  matcher->next_result.inlier_ratio = 0.45;
  matcher->next_result.covariance = sloc::Cov3::Identity() * 0.001;
  core.set_matcher(matcher);
  core.set_map(wf.field);
  core.set_global_multi_fn([](const sloc::Scan &) {return sloc::GlobalResult{};});
  const sloc::Pose2 origin(10.0, 8.5, 0.4);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.0;
  std::mt19937 rng(9);
  const auto scan = sloc::sim::make_scan(wf.grid, origin, scfg, rng);
  core.on_odom(origin);
  core.set_initial_pose(origin);
  ASSERT_TRUE(core.on_scan(scan).accepted);
  ASSERT_TRUE(core.request_global(false));
  core.set_external_anchor(sloc::Pose2(20.0, 5.0, 0.0));
  for (int i = 0; i < 32; ++i) {
    core.on_odom(origin * sloc::Pose2(i % 2 ? 0.0 : 0.20, 0.0, 0.0));
    EXPECT_FALSE(core.on_scan(scan).accepted);
  }
  core.clear_external_anchor();
  ASSERT_TRUE(core.request_global(true));
  for (int i = 1; i < 10; ++i) {
    const auto p = origin * sloc::Pose2(i * 0.04, 0.0, 0.0);
    core.on_odom(p);
    EXPECT_FALSE(core.on_scan(sloc::sim::make_scan(wf.grid, p, scfg, rng)).accepted);
  }
}
