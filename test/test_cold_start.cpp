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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <utility>

#include "../src/localizer/cold_start.hpp"
#include "../src/localizer/tracking_support.hpp"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/localizer/localizer_pipeline.hpp"

namespace sloc::detail {
namespace {

// A closed room with asymmetric alcoves. In the repeated version every
// observation is physically compatible with two poses 16 m apart.
OccupancyGrid room(bool repeated) {
  OccupancyGrid grid;
  grid.width = repeated ? 640 : 320;
  grid.height = 240;
  grid.resolution = .05;
  grid.cells.resize(grid.width * grid.height);
  for (int y = 0; y < grid.height; ++y) {
    for (int x = 0; x < grid.width; ++x) {
      const int u = x % 320;
      if (u < 5 || u >= 315 || y < 5 || y >= 235 || (u < 50 && y < 120) || (u > 225 && y > 142) ||
          (u > 150 && u < 185 && y < 70) || (u < 110 && u > 80 && y > 185)) {
        grid.cells[y * grid.width + x] = 100;
      }
    }
  }
  return grid;
}

bool idle(const AsyncGlobalWorker& worker) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (worker.is_busy() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return !worker.is_busy();
}

class ColdStartTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto map = room(false);
    ASSERT_TRUE(field->build(map, .20));
    sim::ScanSimConfig sensor;
    sensor.beams = 1440;
    sensor.range_max = 18.;
    sensor.noise_std = .005;
    std::mt19937 rng(305);
    for (int i = 0; i < 7; ++i) {
      const Pose2 gt(4.5 + .5 * i, 5.5, .05 * i);
      const Pose2 laser(.18, -.10, .1);
      auto scan = sim::make_scan(map, gt * laser, sensor, rng);
      scan.points = transform_scan(laser, scan.points.begin(), scan.points.end());
      scan.origins.assign(scan.points.size(), laser.trans());
      query.views.push_back({gt, std::make_shared<const Scan>(std::move(scan))});
    }
  }

  ColdQuery query{{}, .08};
  std::shared_ptr<MapField> field = std::make_shared<MapField>();
};

TEST_F(ColdStartTest, ReferenceNeedsIndependentMapMotionAndSpatialSupport) {
  const auto& view = query.views.back();
  const auto& scan = *view.scan;
  const auto& truth = view.odom;
  CoreConfig cfg;
  const auto match = [&](const Scan& current, const Pose2& motion) {
    return fit_reference(*field, truth, current, cfg, scan.points, truth, motion);
  };
  const auto good = match(scan, truth);
  ASSERT_TRUE(good);
  EXPECT_LT((good->pose.trans() - truth.trans()).norm(), .05);
  // A map refinement must not hide 7 cm of disagreement between
  // the scan-only alignment and the proposed replacement view.
  const auto shifted = truth * Pose2(.07, 0., 0.);
  ASSERT_TRUE(fit_reference(*field, truth, scan, cfg, scan.points, truth, truth, &truth));
  EXPECT_FALSE(fit_reference(*field, shifted, scan, cfg, scan.points, shifted, truth, &truth));
  EXPECT_FALSE(match(scan, truth * Pose2(.5, 0, 0)));
  EXPECT_FALSE(match(scan, truth * Pose2(0, 0, .20)));
  EXPECT_FALSE(fit_reference(*field, truth, scan, cfg, {}, truth, truth));
  Scan blob;
  blob.points.assign(1000, scan.points[1]);
  EXPECT_FALSE(match(blob, truth));
  EXPECT_FALSE(fit_balanced(*field, truth, blob, cfg, false));
  Scan small;
  small.points.assign(scan.points.begin(), scan.points.begin() + 128);
  EXPECT_FALSE(match(small, truth));
  EXPECT_FALSE(fit_balanced(*field, truth, small, cfg, true));
  // Even identical consecutive scans cannot validate a pose in a wall.
  const Pose2 wall(.1, .1, 0);
  EXPECT_FALSE(fit_reference(*field, wall, scan, cfg, scan.points, wall, wall));
}

TEST_F(ColdStartTest, DensityRetryRequiresOcclusionAndSurvivingWallObservations) {
  const auto& view = query.views.back();
  const auto& truth = view.odom;
  CoreConfig cfg;
  EXPECT_FALSE(fit_balanced(*field, truth, *view.scan, cfg, true));
  Scan clutter = *view.scan;
  for (int i = 0; i < 1500; ++i) {
    clutter.points.emplace_back(.9, .001 * (i % 100));
    clutter.origins.push_back(clutter.origins.front());
  }
  const auto fit = fit_balanced(*field, truth, clutter, cfg, true);
  ASSERT_TRUE(fit);
  EXPECT_GE(fit->observation.static_inlier, cfg.min_inlier_ratio);
  EXPECT_LT((fit->pose.trans() - truth.trans()).norm(), .05);
  cfg.min_inlier_ratio = 1.1;
  EXPECT_FALSE(fit_balanced(*field, truth, clutter, cfg, true));
}

TEST_F(ColdStartTest, ALongWallAndNearClutterCannotConfirmWheelSlip) {
  const auto& view = query.views.back();
  const auto& pose = view.odom;
  CoreConfig cfg;
  cfg.enable_ieskf_tracking = true;
  Scan wall;
  for (int i = 0; i < 1440; ++i) {
    const Pose2 hit(5.75 + 5. * i / 1440., 11.75, 0.);
    wall.points.push_back((pose.inverse() * hit).trans());
  }
  // A 5 m wall gives perfect inter-scan overlap, even with no constraint
  // on translation along that wall.
  EXPECT_FALSE(fit_reference(*field, pose, wall, cfg, wall.points, pose, pose));
  for (int i = 0; i < 1440; ++i) {
    if (i % 4 != 0)
      wall.points[i] = Vec2(.75, .0005 * i - .27);
  }
  EXPECT_FALSE(fit_balanced(*field, pose, wall, cfg, true));
  LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(make_matcher("composed"));
  core.on_odom({});
  core.set_initial_pose(pose);
  ASSERT_TRUE(core.on_scan(*view.scan).accepted);
  core.on_odom({.05, 0., 0.});
  const auto out = core.on_scan(wall);
  EXPECT_FALSE(out.accepted);
  EXPECT_TRUE(out.diag.reject_flags & GateFlag::kInlier);
}

Scan occluded(Scan scan) {
  for (std::size_t i = 0; i < scan.points.size(); ++i) {
    if (i % 4 != 0)
      scan.points[i] = Vec2(.75, .0005 * i - .27);
  }
  return scan;
}

TEST(TrackingRetry, ParallelWallsCannotVerifyLongitudinalWheelSlip) {
  OccupancyGrid g;
  g.width = 600;
  g.height = 101;
  g.resolution = .05;
  g.cells.assign(g.width * g.height, 0);
  for (int y = 0; y < g.height; ++y) {
    if (y <= 10 || y >= 90) {
      std::fill_n(g.cells.begin() + y * g.width, g.width, 100);
    }
  }
  const Pose2 truth(15., 2.525, 0.);
  Scan strong, blocked;
  for (int i = 0; i < 1440; ++i) {
    const double a = (i + .5) * kTwoPi / 1440.;
    const Vec2 ray(std::cos(a), std::sin(a));
    const double r = 2. / std::abs(ray.y());
    if (r < 8.) strong.points.push_back(r * ray);
    const bool side = (i % 720 >= 270 && i % 720 < 450);
    blocked.points.push_back((side ? r : .5) * ray);
  }
  auto map = std::make_shared<MapField>();
  ASSERT_TRUE(map->build(g, .20));
  CoreConfig cfg;
  cfg.enable_ieskf_tracking = true;
  // Along x, every wall normal has zero projection. Both poses explain the
  // same scan. Point spread alone does not detect this null direction.
  EXPECT_FALSE(fit_balanced(*map, truth, blocked, cfg, true));
  EXPECT_FALSE(fit_balanced(*map, truth * Pose2(1., 0., 0.), blocked, cfg, true));
  // Rasterizing oblique walls creates short edges with false normals.
  // Recheck the same motion with a one-cell-wide diagonal wall on each side.
  const double yaw = .45;
  g.width = g.height = 260;
  g.cells.assign(g.width * g.height, 0);
  for (int y = 0; y < g.height; ++y) {
    for (int x = 0; x < g.width; ++x) {
      const double d = std::abs((y - 130) * std::cos(yaw) - (x - 130) * std::sin(yaw));
      if (d >= 40. && d < 41.)
        g.cells[y * g.width + x] = 100;
    }
  }
  MapField diagonal;
  ASSERT_TRUE(diagonal.build(g, .20));
  EXPECT_FALSE(fit_balanced(diagonal, Pose2(6.525, 6.525, yaw), blocked, cfg, true));

  LocalizerCore core(cfg);
  core.set_map(map);
  core.set_matcher(make_matcher("composed"));
  core.set_global_multi_fn([](const Scan&) { return GlobalResult{}; });
  core.on_odom({});
  core.set_initial_pose(truth);
  ASSERT_TRUE(core.on_scan(strong).accepted);
  ASSERT_TRUE(core.request_global(true));
  for (int i = 1; i <= 5; ++i) {
    core.on_odom({.2 * i, 0., 0.});
    const auto out = core.on_scan(blocked);
    EXPECT_FALSE(out.accepted) << "frame=" << i << " dx=" << out.pose.x - truth.x
                               << " balanced=" << out.diag.balanced_scan;
  }
}

TEST_F(ColdStartTest, WeakRetriesCannotKeepADegradedLockAlive) {
  const auto& view = query.views.back();
  CoreConfig cfg;
  cfg.enable_ieskf_tracking = true;
  cfg.degraded_after = 1;
  cfg.degraded_to_global_frames = 2;
  LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(make_matcher("composed"));
  core.on_odom({});
  core.set_initial_pose(view.odom);
  ASSERT_TRUE(core.on_scan(*view.scan).accepted);
  Scan blocked;
  blocked.points.assign(200, Vec2(.5, 0.));
  ASSERT_EQ(core.on_scan(blocked).state, LocState::DEGRADED);
  const auto out = core.on_scan(occluded(*view.scan));
  EXPECT_FALSE(out.accepted);
  EXPECT_FALSE(out.diag.balanced_scan || out.diag.scan_reference);
  EXPECT_EQ(out.state, LocState::GLOBAL);
}

TEST_F(ColdStartTest, WeakRetriesDoNotEraseNewAlternates) {
  const auto& v = query.views.back();
  CoreConfig cfg;
  cfg.enable_ieskf_tracking = true;
  LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(make_matcher("composed"));
  core.on_odom({});
  core.set_initial_pose(v.odom);
  ASSERT_TRUE(core.on_scan(*v.scan).accepted);
  core.add_hypotheses({v.odom * Pose2(1., 0., 0.)});
  ASSERT_EQ(core.hypothesis_count(), 1u);
  for (int i = 0; i < cfg.hyp_confirm_frames; ++i) {
    const auto out = core.on_scan(occluded(*v.scan));
    EXPECT_TRUE(!out.accepted || out.diag.balanced_scan || out.diag.scan_reference);
  }
  EXPECT_EQ(core.hypothesis_count(), 1u);
}

TEST_F(ColdStartTest, InvalidExplicitOdometryCannotEnableAWeakRetry) {
  const auto& v = query.views.back();
  PipelineConfig cfg;
  cfg.core.enable_ieskf_tracking = true;
  cfg.use_global_search = cfg.enable_resource_governor = cfg.blackbox.enabled = false;
  LocalizerPipeline pipe(cfg);
  ASSERT_TRUE(pipe.load_map(room(false)));
  pipe.set_initial_pose(v.odom);
  ASSERT_TRUE(pipe.process_scan_with_odom(10., *v.scan, true, {}).accepted);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto out = pipe.process_scan_with_odom(10.1, occluded(*v.scan), true, {nan, 0., 0.});
  EXPECT_FALSE(out.diag.balanced_scan || out.diag.scan_reference);
}

TEST_F(ColdStartTest, WarmRecoveryDoesNotCarryVotesAcrossAGapOrFineModeSwitch) {
  const auto& v = query.views.back();
  const auto map = room(false);
  for (int boundary = 0; boundary < 3; ++boundary) {
    SCOPED_TRACE(boundary);
    PipelineConfig cfg;
    cfg.core.enable_ieskf_tracking = true;
    cfg.use_global_search = cfg.enable_resource_governor = cfg.blackbox.enabled = false;
    LocalizerPipeline pipe(cfg);
    ASSERT_TRUE(pipe.load_map(map));
    pipe.set_initial_pose(v.odom);
    ASSERT_TRUE(pipe.process_scan_with_odom(10., *v.scan, true, {}).accepted);
    ASSERT_TRUE(pipe.request_global(true, 10.));
    sim::ScanSimConfig sensor;
    sensor.beams = 1440;
    sensor.range_max = 18.;
    sensor.noise_std = 0.;
    std::mt19937 rng(305);
    for (int i = 1; i <= 5; ++i) {
      const Pose2 wheel(.04 * i, 0., 0.);
      const auto clean = sim::make_scan(map, v.odom * wheel, sensor, rng);
      const bool fine = i == 5 && boundary == 2;
      if (fine) pipe.set_fine_mode(true);
      const double t = i == 5 && boundary == 1 ? 20. : 10. + .1 * i;
      const auto out = pipe.process_scan_with_odom(t, fine ? clean : occluded(clean), true, wheel);
      if (i < 5) {
        ASSERT_FALSE(out.accepted);
      } else if (boundary == 0) {
        EXPECT_TRUE(out.accepted && out.diag.balanced_scan && out.diag.local_recovery);
      } else {
        EXPECT_FALSE(out.accepted && out.diag.local_recovery);
      }
    }
  }
}

TEST_F(ColdStartTest, OcclusionRetryRequiresLiveConsistentMotionAndOrdinaryMode) {
  const auto& view = query.views.back();
  const auto clutter = occluded(*view.scan);
  const auto retry = [&](double stamp, bool fine, double wheel_yaw, bool cached) {
    PipelineConfig cfg;
    cfg.core.enable_ieskf_tracking = true;
    cfg.core.use_imu_yaw = true;
    cfg.use_global_search = false;
    cfg.enable_resource_governor = false;
    cfg.blackbox.enabled = false;
    LocalizerPipeline pipe(cfg);
    EXPECT_TRUE(pipe.load_map(room(false)));
    pipe.set_fine_mode(fine);
    pipe.set_initial_pose(view.odom);
    EXPECT_TRUE(pipe.process_scan_with_odom(10., *view.scan, true, {}).accepted);
    pipe.push_imu_gyro(10., 0.);
    pipe.push_imu_gyro(10.1, 0.);
    auto out = pipe.process_scan_with_odom(stamp, clutter, true, {0., 0., wheel_yaw});
    if (cached) {
      EXPECT_TRUE(out.accepted);
      EXPECT_TRUE(pipe.nomotion_update(stamp + .1, out));
    }
    return out;
  };
  const auto good = retry(10.1, false, 0., false);
  ASSERT_TRUE(good.accepted);
  ASSERT_TRUE(good.diag.balanced_scan);
  EXPECT_FALSE(retry(10.1, true, 0., false).accepted);
  EXPECT_FALSE(retry(10.1, false, .6, false).accepted);
  EXPECT_FALSE(retry(20., false, 0., false).accepted);
  EXPECT_FALSE(retry(9., false, 0., false).accepted);
  EXPECT_FALSE(retry(10.1, false, 0., true).accepted);
}

TEST_F(ColdStartTest, BalancedRetriesCannotRenewTheirOwnFrameBudget) {
  const auto& view = query.views.back();
  const auto clutter = occluded(*view.scan);
  CoreConfig cfg;
  cfg.enable_ieskf_tracking = true;
  LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(make_matcher("composed"));
  core.on_odom({});
  core.set_initial_pose(view.odom);
  ASSERT_TRUE(core.on_scan(*view.scan).accepted);
  for (int i = 0; i < 80; ++i) {
    ASSERT_TRUE(core.on_scan(clutter).diag.balanced_scan) << i;
  }
  EXPECT_FALSE(core.on_scan(clutter).accepted);
}

TEST_F(ColdStartTest, WeakMapFixCannotAuthorizeAnotherBalancedRetry) {
  const auto& view = query.views.back();
  CoreConfig cfg;
  cfg.enable_ieskf_tracking = true;
  LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(make_matcher("composed"));
  core.on_odom({});
  core.set_initial_pose(view.odom);
  ASSERT_TRUE(core.on_scan(*view.scan).accepted);
  Scan weak = *view.scan;
  for (std::size_t i = 0; i < weak.points.size(); ++i) {
    if (i % 7 < 5)
      weak.points[i] = Vec2(.75, .0005 * i - .27);
  }
  const auto newer = core.on_scan(weak);
  ASSERT_TRUE(newer.accepted);
  ASSERT_FALSE(newer.diag.balanced_scan || newer.diag.scan_reference);
  ASSERT_LT(newer.diag.raw_inlier, .35);
  EXPECT_FALSE(core.on_scan(occluded(*view.scan)).accepted);
}

TEST_F(ColdStartTest, MotionBetweenSamplesKeepsASeedUntilTheNextView) {
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  CoreConfig cfg;
  cfg.odom_jump_max_trans = .6;
  int streak = 0;
  for (int i = 0; i < 4; i++) {
    const auto& v = query.views[i];
    (void)recovery.update(*v.scan, v.odom, cfg, 1. + .1 * i, field, worker, 0., streak);
  }
  ASSERT_TRUE(idle(worker));
  const auto& v = query.views[3];
  for (int i = 1; i <= 12; i++) {
    auto step = recovery.update(*v.scan, v.odom * Pose2(.02 * i, 0., 0.), cfg, 1.3 + .1 * i, field,
                                worker, 0., streak);
    EXPECT_EQ(step.phase, ColdStartStep::kSearching);
  }
  EXPECT_EQ(recovery.single_frame_budget(1.3 + .1 * 12, 4000.), 500.);
  const auto pose = v.odom * Pose2(.24, 0., 0.);
  (void)recovery.update(*v.scan, pose, cfg, 3., field, worker, 0., streak);
  EXPECT_EQ(recovery.update(*v.scan, pose, cfg, 3.6, field, worker, 0., streak).phase,
            ColdStartStep::kCollecting);
  EXPECT_EQ(recovery.single_frame_budget(3.6, 4000.), 4000.);
}

TEST_F(ColdStartTest, StationarySearchRechecksLiveGeometryWithoutAnotherGlobalVote) {
  const auto& v = query.views.front();
  // A temporary obstacle shortens the longest tenth of the scan. Most
  // endpoints still match, but long-range evidence contradicts the fix.
  Scan blocked = *v.scan;
  std::vector<double> ranges;
  for (const auto& p : blocked.points) {
    ranges.push_back(p.norm());
  }
  std::sort(ranges.begin(), ranges.end());
  const auto cutoff = ranges[9 * ranges.size() / 10];
  for (auto& p : blocked.points) {
    if (p.norm() >= cutoff) {
      p -= .6 * p.normalized();
    }
  }
  for (int boundary = 0; boundary < 4; ++boundary) {
    SCOPED_TRACE(boundary);
    PipelineConfig cfg;
    cfg.global_worker.max_time_ms = 0.;
    cfg.global_worker.enable_bev_recall = false;
    cfg.global_retry_cooldown_s = 15.;
    cfg.enable_resource_governor = cfg.blackbox.enabled = false;
    LocalizerPipeline pipe(cfg);
    ASSERT_TRUE(pipe.load_map(room(false)));
    ASSERT_TRUE(pipe.request_global(true, 10.));
    ASSERT_FALSE(pipe.process_scan_with_odom(10., *v.scan, true, {}).accepted);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!pipe.diagnostics_snapshot().worker_completed &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(pipe.diagnostics_snapshot().worker_completed, 1u);
    const auto rejected = pipe.process_scan_with_odom(10.1, blocked, true, {});
    EXPECT_FALSE(rejected.accepted);
    EXPECT_GE(rejected.score, .85);
    EXPECT_FALSE(pipe.process_scan_with_odom(10.2, blocked, true, {}).accepted);
    if (boundary == 3) {
      for (int i = 1; i <= 6; ++i) {
        EXPECT_FALSE(pipe.process_scan_with_odom(10.2 + .5 * i, blocked, true, {}).accepted);
      }
    }
    const double stamp = boundary == 2 ? 12. : (boundary == 3 ? 13.3 : 10.3);
    const Pose2 wheel(boundary == 1 ? .04 : 0., 0., 0.);
    const auto fix = pipe.process_scan_with_odom(stamp, *v.scan, true, wheel);
    EXPECT_EQ(fix.accepted, boundary == 0);
    if (fix.accepted) {
      EXPECT_LT((fix.pose.trans() - v.odom.trans()).norm(), .10);
    }
    EXPECT_EQ(pipe.diagnostics_snapshot().worker_completed, 1u);
  }
}

TEST_F(ColdStartTest, StationaryRetryRequiresContinuousOdometryAndMeasuredContention) {
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  const auto& scan = *query.views.front().scan;
  int streak = 0;
  const auto observe = [&](double t, Pose2 odom = {}) {
    return recovery.update(scan, odom, CoreConfig{}, t, field, worker, 250., streak);
  };
  EXPECT_FALSE(observe(1.).stationary_stamp);
  ASSERT_EQ(observe(1.1, {.01, 0., .01}).stationary_stamp, 1.1);
  EXPECT_TRUE(recovery.stationary_since(1., 1.1));
  EXPECT_FALSE(recovery.stationary_since(.9, 1.1));
  GlobalWorkerResult reply;
  reply.elapsed_ms = 320.;
  reply.cpu_ms = 16.;
  recovery.note_timeout(reply, 250.);
  EXPECT_EQ(recovery.single_frame_budget(1.1, 500.), 500.);
  reply.result.timed_out = true;
  reply.cpu_ms = 0.;
  recovery.note_timeout(reply, 250.);
  EXPECT_EQ(recovery.single_frame_budget(1.1, 500.), 500.);
  reply.cpu_ms = 80.;
  recovery.note_timeout(reply, 250.);
  EXPECT_EQ(recovery.single_frame_budget(1.1, 500.), 2000.);
  reply.cpu_ms = 16.;
  recovery.note_timeout(reply, 250.);
  EXPECT_EQ(recovery.single_frame_budget(1.1, 500.), 8000.);
  EXPECT_EQ(recovery.single_frame_budget(1.1, 0.), 0.);
  EXPECT_EQ(recovery.single_frame_budget(1.2, 500.), 500.);
  recovery.mark_stationary_request();
  EXPECT_FALSE(observe(1.2, {.03, 0., .01}).stationary_stamp);
  ASSERT_TRUE(recovery.request_delta(1.2));
  EXPECT_NEAR(recovery.request_delta(1.2)->trans().norm(), .02, 1.e-6);
  EXPECT_FALSE(recovery.request_delta(1.1));
  EXPECT_FALSE(observe(1.3).stationary_stamp);
  EXPECT_FALSE(recovery.stationary_since(1., 1.3));
  EXPECT_EQ(recovery.single_frame_budget(1.3, 500.), 500.);
  (void)observe(1.4, {.08, 0., 0.});
  (void)observe(1.5);
  EXPECT_FALSE(recovery.request_delta(1.5));
  EXPECT_FALSE(observe(3.).stationary_stamp);
  EXPECT_TRUE(observe(3.1).stationary_stamp);
  EXPECT_FALSE(recovery.stationary_since(1., 3.1));
  EXPECT_EQ(recovery.single_frame_budget(3.1, 500.), 500.);
  EXPECT_FALSE(observe(3.2, {0., 0., .03}).stationary_stamp);
  EXPECT_FALSE(observe(2.).stationary_stamp);
}

TEST_F(ColdStartTest, SettlingNeedsAFreshQuietIntervalAndCannotUndoAnExcursion) {
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  const auto& scan = *query.views.front().scan;
  int streak = 0;
  const auto observe = [&](double t, double x, double yaw = 0.) {
    return recovery.update(scan, {x, 0., yaw}, CoreConfig{}, t, field, worker, 250., streak);
  };
  (void)observe(1., 0.);
  ASSERT_TRUE(observe(1.1, .005).stationary_stamp);
  recovery.mark_stationary_request();
  EXPECT_FALSE(observe(1.2, .032).stationary_stamp);
  ASSERT_TRUE(recovery.settling(1.2));
  GlobalWorkerResult timeout;
  timeout.result.timed_out = true;
  timeout.elapsed_ms = 300.;
  timeout.cpu_ms = 30.;
  recovery.note_timeout(timeout, 250.);
  EXPECT_EQ(recovery.single_frame_budget(1.2, 500.), 500.);
  for (int i = 1; i <= 5; ++i) {
    EXPECT_FALSE(observe(1.2 + .1 * i, .035).stationary_stamp);
  }
  // No per-frame accumulation of a slow drift. Crossing 5 mm starts over.
  EXPECT_FALSE(observe(1.8, .039).stationary_stamp);
  for (int i = 1; i <= 5; ++i) {
    EXPECT_FALSE(observe(1.8 + .1 * i, .040).stationary_stamp);
  }
  ASSERT_TRUE(observe(2.5, .040).stationary_stamp);
  EXPECT_FALSE(recovery.settling(2.5));
  EXPECT_EQ(recovery.single_frame_budget(2.5, 500.), 5000.);
  EXPECT_FALSE(recovery.stationary_since(1.1, 2.5));
  EXPECT_TRUE(recovery.stationary_since(1.9, 2.5));
  ASSERT_TRUE(recovery.request_delta(2.5));
  EXPECT_NEAR(recovery.request_delta(2.5)->x, .035, 1.e-9);
  EXPECT_FALSE(observe(2.6, .040, .009).stationary_stamp);
  EXPECT_FALSE(observe(3., .040, .009).stationary_stamp);
  EXPECT_FALSE(observe(3.1, .08).stationary_stamp);
  for (int i = 1; i <= 10; ++i) {
    EXPECT_FALSE(observe(3.1 + .1 * i, .04).stationary_stamp);
  }
  EXPECT_FALSE(recovery.request_delta(4.1));
}

TEST_F(ColdStartTest, StationaryRetryKeepsBothModesOfRepeatedRooms) {
  auto twins = std::make_shared<MapField>();
  ASSERT_TRUE(twins->build(room(true), .20));
  const auto& v = query.views.front();
  AsyncGlobalWorker worker;
  const auto id = worker.submit(1., twins, *v.scan, 8000., {}, {}, true);
  GlobalWorkerResult reply;
  ASSERT_TRUE(worker.wait_result(reply, 10000));
  ASSERT_EQ(reply.request_id, id);
  const auto& g = reply.result;
  ASSERT_TRUE(g.valid);
  ASSERT_FALSE(g.timed_out);
  EXPECT_EQ(g.source, "bnb");
  const auto near = [&](const Pose2& p, double x) {
    return std::hypot(p.x - x, p.y - v.odom.y) < .15 &&
           std::abs(wrap_angle(p.theta - v.odom.theta)) < .05;
  };
  for (const double x : {v.odom.x, v.odom.x + 16.}) {
    EXPECT_TRUE(near(g.pose, x) ||
                std::any_of(g.alternates.begin(), g.alternates.end(),
                            [&](const Pose2& p) { return near(p, x); }));
  }
}

TEST_F(ColdStartTest, SingleGridNeedsStrongConsistentMapAndWheelEstimates) {
  const auto matcher = make_matcher("composed");
  const auto& v = query.views.front();
  const Pose2 prior = v.odom * Pose2(.01, -.01, .005);
  CoreConfig cfg;
  FieldGnMatcher::IeskfResult attempt;
  attempt.match = FieldGnMatcher{}.match(*field, prior, *v.scan, cfg.match_opt);
  const auto fit = [&]() {
    return try_single_grid_fit(*matcher, *field, *v.scan, prior, attempt, cfg.match_opt, cfg);
  };
  const auto result = fit();
  ASSERT_TRUE(result);
  EXPECT_LT((result->pose.trans() - v.odom.trans()).norm(), .05);
  attempt.converged = true;
  EXPECT_FALSE(fit());
  attempt.converged = false;
  cfg.match_opt.correlative_two_stage = false;
  EXPECT_FALSE(fit());
  cfg.match_opt.correlative_two_stage = true;
  cfg.use_visibility_check = false;
  EXPECT_FALSE(fit());
  cfg.use_visibility_check = true;
  cfg.min_inlier_ratio = 1.1;
  EXPECT_FALSE(fit());
  cfg.min_inlier_ratio = .6;
  attempt.match.pose.x += .20;
  EXPECT_FALSE(fit());
  attempt.match.pose = v.odom;
  attempt.match.covariance(0, 0) = -1.;
  EXPECT_FALSE(fit());
  attempt.match.covariance = Cov3::Identity();
  attempt.match.score = .60;
  EXPECT_FALSE(fit());
}

TEST_F(ColdStartTest, VerifiedPriorSurvivesLiveMotionBetweenKeyframesButExpiresOnIdle) {
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  CoreConfig cfg;
  cfg.odom_jump_max_trans = .6;
  int streak = 0;
  for (int i = 0; i < 6; ++i) {
    const auto& v = query.views[i];
    const auto step = recovery.update(*v.scan, v.odom, cfg, 1. + .1 * i, field, worker, 0., streak);
    EXPECT_NE(step.phase, ColdStartStep::kConfirming);
    ASSERT_TRUE(idle(worker));
  }
  const auto& v = query.views[5];
  const auto observe = [&](int i, double dx) {
    const Pose2 odom = v.odom * Pose2(dx, 0., 0.);
    return recovery.update(*v.scan, odom, cfg, 1.5 + .1 * i, field, worker, 0., streak);
  };
  for (int i = 1; i <= 14; ++i) {
    const auto step = observe(i, .02 * i);
    ASSERT_EQ(step.phase, ColdStartStep::kConfirming);
    EXPECT_FALSE(step.stationary_stamp);
    EXPECT_LT((step.prior.trans() - (v.odom * Pose2(.02 * i, 0., 0.)).trans()).norm(), .1);
  }
  for (int i = 15; i <= 25; ++i) {
    const auto step = observe(i, .28);
    if (i > 20) {
      EXPECT_EQ(step.phase, ColdStartStep::kCollecting);
    }
  }
}

TEST_F(ColdStartTest, RepeatedAmbiguousViewsLeaveRoomForACompleteRetry) {
  // Both rooms explain all returns. No multi-view solve can verify a
  // unique pose, so the single-frame budget should stop being clamped
  // to half a second after two extra translation intervals.
  auto twins = std::make_shared<MapField>();
  ASSERT_TRUE(twins->build(room(true), .20));
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  CoreConfig cfg;
  cfg.odom_jump_max_trans = .6;
  int streak = 0;
  double stamp = 1.;
  for (std::size_t i = 0; i < 6; ++i) {
    const auto& v = query.views[i];
    const auto observe = [&] {
      stamp += .1;
      return recovery.update(*v.scan, v.odom, cfg, stamp, twins, worker, 0., streak);
    };
    auto step = observe();
    if (i < 3)
      continue;
    ASSERT_EQ(step.phase, ColdStartStep::kSearching);
    ASSERT_TRUE(idle(worker));
    EXPECT_EQ(observe().phase, ColdStartStep::kCollecting);
    EXPECT_EQ(recovery.single_frame_budget(stamp, 4000.), i == 5 ? 2000. : 500.);
    EXPECT_EQ(recovery.single_frame_budget(stamp, 250.), 250.);
  }
  EXPECT_EQ(streak, 0);
  recovery.reset();
  EXPECT_EQ(recovery.single_frame_budget(stamp, 4000.), 4000.);
}

TEST_F(ColdStartTest, ArbitraryWheelFrameDoesNotDetermineTheMapPose) {
  const Pose2 truth = query.views.back().odom;
  const Pose2 rebase(42., -37., 2.9);
  for (auto& view : query.views) {
    view.odom = rebase * view.odom;
  }
  const auto res = match_cold_views(*field, query, 0.);
  ASSERT_TRUE(res.valid) << res.score;
  EXPECT_FALSE(res.timed_out);
  EXPECT_LT((res.pose.trans() - truth.trans()).norm(), .08);
  EXPECT_LT(std::abs(wrap_angle(res.pose.theta - truth.theta)), .025);
}

TEST_F(ColdStartTest, TwoIndistinguishableRoomsCannotProduceAUniqueLock) {
  MapField twins;
  ASSERT_TRUE(twins.build(room(true), .20));
  const auto res = match_cold_views(twins, query, 0.);
  EXPECT_FALSE(res.valid);
  EXPECT_FALSE(res.timed_out);
  EXPECT_GT(res.score, .5);
}

void check_truncated_warehouse(int seed, const Pose2& wrong, double score) {
  SCOPED_TRACE(seed);
  const auto grid = sim::make_warehouse(.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(grid, .20));
  sim::ScanSimConfig sensor;
  sensor.beams = 360;
  sensor.noise_std = .01;
  std::mt19937 rng(seed);
  const Pose2 start(6., 5., .7);
  Pose2 motion;
  LocalizerCore core(CoreConfig{});
  core.set_map(field);
  core.set_matcher(make_matcher("composed"));
  core.on_odom(motion);
  ASSERT_TRUE(core.request_global(true));
  bool partial = true;
  int calls = 0;
  core.set_global_multi_fn([&](const Scan&) {
    ++calls;
    GlobalResult reply;
    reply.valid = true;
    reply.timed_out = partial;
    reply.pose = (partial ? wrong : start) * motion;
    reply.source = "bnb";
    reply.score = partial ? score : .99;
    return reply;
  });
  for (int i = 0; i < 18; ++i) {
    motion = Pose2(.10 * i, 0., 0.);
    core.on_odom(motion);
    const auto out = core.on_scan(sim::make_scan(grid, start * motion, sensor, rng));
    ASSERT_FALSE(out.accepted) << i;
    ASSERT_NE(out.state, LocState::TRACKING) << i;
  }
  ASSERT_GT(calls, 0);
  // A fresh, complete result must still be usable.
  partial = false;
  for (int i = 18; i < 36; ++i) {
    motion = Pose2(.10 * i, 0., 0.);
    core.on_odom(motion);
    const auto out = core.on_scan(sim::make_scan(grid, start * motion, sensor, rng));
    if (out.accepted) {
      EXPECT_LT((out.pose.trans() - (start * motion).trans()).norm(), .20);
      EXPECT_EQ(out.state, LocState::TRACKING);
      return;
    }
  }
  FAIL() << "Complete search could not replace the timed-out hypothesis";
}

TEST(ColdSearchBounds, TruncatedWarehouseMatchCannotBecomeATrackingLock) {
  // Replay 360-beam searches stopped after the initial 2,048-node dive.
  // Include both high-scoring mirror headings. A local fit at either one
  // can survive multiple scans. Do not rely on wall time for the cutoff.
  check_truncated_warehouse(42, {33.12243419, 8.97443496, 2.27169752}, .638);
  check_truncated_warehouse(23, {34.02513691, 13.12919801, -2.44185294}, .806507);
  check_truncated_warehouse(200, {35.02141685, 5.99208611, 2.27122387}, .810421);
}

TEST(ColdSearchBounds, DenseUnanchoredSearchWaitsForACompleteRetryEvenAtHighScore) {
  const auto grid = sim::make_warehouse(.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(grid, .20));
  sim::ScanSimConfig sensor;
  sensor.beams = 1680;
  sensor.noise_std = .01;
  std::mt19937 rng(42);
  const Pose2 truth(6., 5., .7);
  const auto scan = sim::make_scan(grid, truth, sensor, rng);
  ASSERT_TRUE(supports_cold_scan(scan));
  LocalizerCore core(CoreConfig{});
  core.set_map(field);
  core.set_matcher(make_matcher("composed"));
  core.on_odom({});
  ASSERT_TRUE(core.request_global(true));
  bool partial = true;
  core.set_global_multi_fn([&](const Scan&) {
    GlobalResult result;
    result.valid = true;
    result.timed_out = partial;
    result.pose = truth;
    result.score = .99;
    return result;
  });
  for (int i = 0; i < 8; ++i) {
    const auto out = core.on_scan(scan);
    EXPECT_FALSE(out.accepted) << i;
    EXPECT_NE(out.state, LocState::TRACKING) << i;
  }
  partial = false;
  const auto retry = core.on_scan(scan);
  EXPECT_TRUE(retry.accepted);
  EXPECT_EQ(retry.state, LocState::TRACKING);
  EXPECT_LT((retry.pose.trans() - truth.trans()).norm(), .20);
}

TEST_F(ColdStartTest, OppositeHeadingNeedsIndependentGlobalSupport) {
  const auto& view = query.views.front();
  ASSERT_TRUE(supports_cold_scan(*view.scan));
  const Pose2 truth = view.odom;
  LocalizerCore core(CoreConfig{});
  core.set_map(field);
  core.set_matcher(make_matcher("composed"));
  core.on_odom({});
  ASSERT_TRUE(core.request_global(true));
  bool retry = false;
  core.set_global_multi_fn([&](const Scan&) {
    GlobalResult result;
    result.valid = true;
    result.source = "bnb";
    result.score = .95;
    result.pose = truth;
    if (!retry) {
      result.pose.theta = wrap_angle(truth.theta + kPi);
      result.alternates.push_back(truth);
    }
    return result;
  });
  // The alternative is a perfect local match, but contradicts the global
  // heading. Repeated views at the same pose cannot resolve this ambiguity.
  for (int i = 0; i < 5; ++i) {
    const auto out = core.on_scan(*view.scan);
    EXPECT_FALSE(out.accepted) << i;
    EXPECT_NE(out.state, LocState::TRACKING) << i;
  }
  retry = true;
  const auto out = core.on_scan(*view.scan);
  EXPECT_TRUE(out.accepted);
  EXPECT_EQ(out.state, LocState::TRACKING);
  EXPECT_LT((out.pose.trans() - truth.trans()).norm(), .20);
  EXPECT_LT(std::abs(wrap_angle(out.pose.theta - truth.theta)), .10);
}

TEST(ColdSearchBounds, SlippingWinnerMustReleaseTheGlobalSearch) {
  struct SlidingMatcher : Matcher {
    double offset = 0.;
    MatchResult match(const MapField&, const Pose2& prior, const Scan&,
                      const MatchOptions&) const override {
      MatchResult result;
      const bool rival = prior.x > 14.;
      result.valid = !rival || offset <= .18;
      result.pose = rival ? prior : Pose2(10. + offset, 1.5, 0.);
      result.score = rival ? .92 : .94;
      result.inlier_ratio = .95;
      result.covariance = Cov3::Identity() * .001;
      return result;
    }
  };
  const auto grid = sim::make_corridor(.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(grid, .20));
  sim::ScanSimConfig sensor;
  sensor.beams = 360;
  sensor.range_max = 7.;
  std::mt19937 rng(123);
  const Pose2 truth(10., 1.5, 0.);
  const auto scan = sim::make_scan(grid, truth, sensor, rng);
  // Stationary wheels and equally fast *opposite* wheel motion both
  // contradict the same sliding winner. Rotate the wheel frame by 90 deg.
  for (auto [timeout, step] : {std::pair{0, 0.}, {50, 0.}, {50, -.16}, {50, .27}}) {
    SCOPED_TRACE(step);
    CoreConfig cfg;
    cfg.use_map_prior = false;  // Use just the two injected candidates.
    cfg.global_timeout_scans = timeout;
    cfg.cold_ambig_min_disp_m = .50;
    LocalizerCore core(cfg);
    core.set_map(field);
    auto matcher = std::make_shared<SlidingMatcher>();
    core.set_matcher(matcher);
    core.on_odom({0., 0., kPi / 2});
    ASSERT_TRUE(core.request_global(true));
    int calls = 0;
    core.set_global_multi_fn([&](const Scan&) {
      GlobalResult result;
      result.valid = true;
      result.source = "bnb";
      result.pose = truth;
      result.score = .94;
      if (++calls == 1) {
        result.alternates.emplace_back(17., 1.5, 0.);
      } else {
        matcher->offset = 0.;
      }
      return result;
    });
    EXPECT_FALSE(core.on_scan(scan).accepted);
    core.on_odom({0., step, kPi / 2});
    matcher->offset = .16;
    EXPECT_FALSE(core.on_scan(scan).accepted);
    core.on_odom({0., 2 * step, kPi / 2});
    matcher->offset = .32;
    const auto check = core.on_scan(scan);
    if (step > 0.) {
      // The fitted 32 cm trail the wheels by only 22 cm, but wheel
      // translation has crossed the 50 cm revalidation baseline.
      EXPECT_EQ(calls, 2);
      EXPECT_TRUE(check.accepted);
      EXPECT_NEAR(check.pose.x, truth.x, 1e-6);
      continue;
    }
    EXPECT_FALSE(check.accepted);
    // The runner-up missed just one scan. Do not discard its history
    // together with the slipping winner or accept it on the same scan.
    const auto remaining = core.hypothesis_poses();
    ASSERT_EQ(remaining.size(), 1u);
    EXPECT_NEAR(remaining.front().x, 17. + 2 * step, 1e-6);
    CoreOutput out;
    for (int i = 0; i < 5 && !out.accepted; ++i) {
      out = core.on_scan(scan);
      EXPECT_FALSE(out.diag.global_timeout_lost);
    }
    EXPECT_EQ(calls, 2);
    ASSERT_TRUE(out.accepted);
    EXPECT_NEAR(out.pose.x, truth.x, 1e-6);
  }
}

TEST(ColdSearchBounds, ParallelWallsCannotProveAPreciseColdFix) {
  const auto grid = sim::make_corridor(.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(grid, .20));
  sim::ScanSimConfig sensor;
  sensor.beams = 1680;
  sensor.range_max = 7.;
  std::mt19937 rng(7);
  const auto scan = sim::make_scan(grid, Pose2(10., 1.5, 0.), sensor, rng);
  ASSERT_TRUE(supports_cold_scan(scan));
  const Pose2 alias(19., 1.5, 0.);
  ASSERT_TRUE(cold_pose_visible(*field, alias, scan));
  // A direct winner and a queued, repeatedly confirmed candidate both
  // have to establish translation independently of the overlap score.
  for (const auto* source : {"bnb", "atlas_bev_hyp"}) {
    SCOPED_TRACE(source);
    CoreConfig cfg;
    cfg.use_map_prior = false;  // Do not let generated twins mask the alias.
    LocalizerCore core(cfg);
    core.set_map(field);
    core.set_matcher(make_matcher("composed"));
    core.on_odom({});
    ASSERT_TRUE(core.request_global(true));
    int calls = 0;
    core.set_global_multi_fn([&](const Scan&) {
      ++calls;
      GlobalResult result;
      result.valid = true;
      result.source = source;
      result.pose = alias;
      result.score = .99;
      return result;
    });
    for (int i = 0; i < 6; ++i) {
      const auto out = core.on_scan(scan);
      EXPECT_FALSE(out.accepted);
      EXPECT_NE(out.state, LocState::TRACKING);
    }
    EXPECT_GT(calls, 1);
  }
}

TEST_F(ColdStartTest, DistinctWallsCanVerifyAnUncertainTranslation) {
  const auto& view = query.views.front();
  const Cov3 uncertain = Cov3::Identity() * .04;
  EXPECT_TRUE(cold_pose_visible(*field, view.odom, *view.scan, &uncertain));
}

class PassageTest : public ::testing::Test {
 protected:
  // An asymmetric set of returns from two narrow doorways. Even a complete
  // scan in this passage is too narrow to pass the junction width test.
  void make_views(bool doorways) {
    grid = sim::make_corridor(.05);
    if (doorways) {
      for (int i = 0; i < 24; ++i) {
        for (int x : {201, 309}) {
          grid.cells[i * grid.width + x] = 100;
        }
        for (int x : {227, 330}) {
          grid.cells[(grid.height - i - 1) * grid.width + x] = 100;
        }
      }
    }
    ASSERT_TRUE(field->build(grid, .20));
    sim::ScanSimConfig sensor;
    sensor.beams = 2160;
    sensor.range_max = 9.;
    sensor.noise_std = .003;
    std::mt19937 rng(954);
    const Pose2 wheel_frame(-9., 2., .85);
    for (int i = 0; i < 6; ++i) {
      truth = Pose2(11.8 + .5 * i, 1.5, 0.);
      auto scan = sim::make_scan(grid, truth, sensor, rng);
      query.views.push_back({wheel_frame * truth, std::make_shared<Scan>(std::move(scan))});
    }
  }

  OccupancyGrid grid;
  std::shared_ptr<MapField> field = std::make_shared<MapField>();
  Pose2 truth;
  ColdQuery query;
};

TEST_F(PassageTest, RepeatedLandmarksNeedTwoIndependentMotionConsistentSearches) {
  make_views(true);
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  CoreConfig cfg;
  cfg.odom_jump_max_trans = .6;
  int streak = 0;
  for (std::size_t i = 0; i < query.views.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& view = query.views[i];
    auto observe = [&]() {
      return recovery.update(*view.scan, view.odom, cfg, 1. + .1 * i, field, worker, 0., streak);
    };
    const auto step = observe();
    EXPECT_NE(step.phase, ColdStartStep::kConfirming);
    ASSERT_TRUE(idle(worker));
    const auto reply = observe();
    if (i + 1 < query.views.size()) {
      EXPECT_NE(reply.phase, ColdStartStep::kConfirming);
    } else {
      ASSERT_EQ(reply.phase, ColdStartStep::kConfirming);
      EXPECT_LT((reply.prior.trans() - truth.trans()).norm(), .05);
      EXPECT_LT(std::abs(wrap_angle(reply.prior.theta - truth.theta)), .03);
    }
  }
}

TEST_F(PassageTest, ParallelWallsAndDuplicatePassagesRemainAmbiguous) {
  make_views(false);
  EXPECT_FALSE(match_cold_views(*field, query, 0.).valid);
  query.views.clear();
  make_views(true);
  ASSERT_TRUE(match_cold_views(*field, query, 0.).valid);
  const auto copy = grid.cells;
  grid.cells.insert(grid.cells.end(), copy.begin(), copy.end());
  grid.height *= 2;
  ASSERT_TRUE(field->build(grid, .20));
  EXPECT_FALSE(match_cold_views(*field, query, 0.).valid);
}

TEST_F(PassageTest, RepeatedEndpointsCannotHideLiveRaysThroughWalls) {
  make_views(true);
  ASSERT_TRUE(match_cold_views(*field, query, 0.).valid);
  auto current = std::make_shared<Scan>(*query.views.back().scan);
  // None of these endpoints recur. The latest scan must still veto the fix.
  for (int i = -50; i <= 50; ++i) {
    current->points.insert(current->points.end(), 4, Vec2(i * .15, 5.));
  }
  query.views.back().scan = current;
  EXPECT_FALSE(match_cold_views(*field, query, 0.).valid);
}

TEST(ColdSearchBounds, CoarseMapAndViewBudget) {
  OccupancyGrid grid;
  grid.width = 2000;
  grid.height = 2000;
  grid.resolution = .05;
  EXPECT_EQ(cold_search_stride(grid), 5);
  grid.height += 5;
  EXPECT_EQ(cold_search_stride(grid), 0);
  grid.resolution = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(cold_search_stride(grid), 0);
  Scan scan;
  scan.points.resize(511);
  EXPECT_FALSE(supports_cold_scan(scan));
  scan.points.resize(512);
  EXPECT_TRUE(supports_cold_scan(scan));
  scan.points.resize(4097);
  EXPECT_FALSE(supports_cold_scan(scan));
}

TEST_F(ColdStartTest, NoPartialSearchOrMissingMotionCanSeedARecovery) {
  bool lacks_structure = true;
  const auto partial = match_cold_views(*field, query, 1.e-8, &lacks_structure);
  EXPECT_FALSE(lacks_structure);
  EXPECT_TRUE(partial.timed_out);
  EXPECT_FALSE(partial.valid);
  auto bad = query;
  bad.views[1].scan.reset();
  EXPECT_FALSE(match_cold_views(*field, bad, 0.).valid);
  bad = query;
  bad.views[1].odom.x = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(match_cold_views(*field, bad, 0.).valid);
  for (auto& view : query.views) {
    view.odom.x = 0.;
  }
  EXPECT_FALSE(match_cold_views(*field, query, 0.).valid);
}

TEST_F(ColdStartTest, RejectsRaysBehindAnInterveningWallEvenIfEndpointsMatch) {
  const auto& view = query.views.back();
  EXPECT_TRUE(cold_pose_visible(*field, view.odom, *view.scan));
  auto obstructed = room(false);
  const auto center = obstructed.worldToGridIndex(view.odom.x, view.odom.y);
  for (int dx = -13; dx <= 13; ++dx) {
    for (int dy = -13; dy <= 13; ++dy) {
      if (std::max(std::abs(dx), std::abs(dy)) == 13) {
        obstructed.cells[(center.y() + dy) * obstructed.width + center.x() + dx] = 100;
      }
    }
  }
  MapField walls;
  ASSERT_TRUE(walls.build(obstructed, .20));
  EXPECT_FALSE(cold_pose_visible(walls, view.odom, *view.scan));
}

TEST_F(ColdStartTest, LongClearRaysCannotHideManyShortWallCrossings) {
  OccupancyGrid grid;
  grid.width = 480;
  grid.height = 280;
  grid.resolution = .05;
  grid.cells.resize(grid.width * grid.height);
  const auto wall = [&](int x) {
    for (int y = 0; y < grid.height; ++y) {
      grid.cells[y * grid.width + x] = 100;
    }
  };
  wall(120);
  wall(400);
  const Pose2 pose(8., 7., 0.);
  Scan scan;
  for (int i = 0; i < 48; ++i) {
    const double y = (i - 23.5) * .20;
    for (double x : {-1.975, 12.025}) {
      scan.points.insert(scan.points.end(), 6, Vec2(x, y));
    }
  }
  MapField f;
  ASSERT_TRUE(f.build(grid, .2));
  ASSERT_TRUE(cold_pose_visible(f, pose, scan));
  // All endpoints still hit walls. Only about a tenth of the total path
  // is obstructed, but half the independent returns are now impossible.
  wall(140);
  ASSERT_TRUE(f.build(grid, .2));
  EXPECT_FALSE(cold_pose_visible(f, pose, scan));
}

TEST(ColdSearchBounds, GrazingACellCornerIsDifferentFromCrossingAThinPartition) {
  OccupancyGrid grid;
  grid.width = 560;
  grid.height = 400;
  grid.resolution = .05;
  grid.cells.resize(grid.width * grid.height);
  for (int y = 0; y < grid.height; ++y) {
    grid.cells[y * grid.width + 20] = 100;
    grid.cells[y * grid.width + 520] = 100;
    for (int x = 50; x < 70; ++x) {
      grid.cells[y * grid.width + x] = -1;
    }
  }
  Scan scan;
  for (int i = -23; i <= 23; ++i) {
    scan.points.insert(scan.points.end(), 12, Vec2(-2.975, i * .2 + .025));
  }
  scan.points.insert(scan.points.end(), 12, Vec2(22.025, 14.025));
  const Pose2 fit(4., 4., 0.);
  const Pose2 truth(4.00625, 3.99375, 0.);
  // All endpoints hit mapped walls. A shift of less than 1 cm makes
  // the long beam clip the corner of a 5 cm cell, obscuring about 7.5%
  // of total ray length at the fitted pose.
  grid.cells[190 * grid.width + 252] = 100;
  MapField map;
  ASSERT_TRUE(map.build(grid, .2));
  ASSERT_TRUE(cold_pose_visible(map, truth, scan));
  EXPECT_TRUE(cold_pose_visible(map, fit, scan));
  // Extend just this cell into a one-cell-thick partition. A majority
  // of good endpoints must not conceal a genuine wall crossing.
  for (int y = 180; y <= 200; ++y) {
    grid.cells[y * grid.width + 252] = 100;
  }
  ASSERT_TRUE(map.build(grid, .2));
  EXPECT_FALSE(cold_pose_visible(map, fit, scan));
  EXPECT_FALSE(cold_pose_visible(map, truth, scan));
}

TEST_F(ColdStartTest, UnobservedFloorNeedsStrongUnobstructedEndpoints) {
  const auto& view = query.views.back();
  auto partial = room(false);
  const auto center = partial.worldToGridIndex(view.odom.x, view.odom.y);
  for (int y = 0; y < partial.height; ++y) {
    for (int x = 0; x < partial.width; ++x) {
      const double radius = partial.resolution * std::hypot(x - center.x(), y - center.y());
      if (radius >= .5 && radius < 1.65 && !partial.occupied(x, y)) {
        partial.cells[y * partial.width + x] = -1;
      }
    }
  }
  MapField field_with_gap;
  ASSERT_TRUE(field_with_gap.build(partial, .20));
  EXPECT_TRUE(cold_pose_visible(field_with_gap, view.odom, *view.scan));
  // The same unknown region with no endpoint correspondence must not pass.
  auto shortened = *view.scan;
  for (std::size_t i = 0; i < shortened.points.size(); ++i) {
    shortened.points[i] = .7 * shortened.points[i] + .3 * shortened.origins[i];
  }
  EXPECT_FALSE(cold_pose_visible(field_with_gap, view.odom, shortened));
}

TEST_F(ColdStartTest, InvalidationAndNewMapCannotReuseAColdReply) {
  AsyncGlobalWorker worker;
  GlobalWorkerResult reply;
  auto snapshot = std::make_shared<const ColdQuery>(query);
  worker.submit(1., field, {}, 0., {}, snapshot);
  worker.invalidate();
  ASSERT_TRUE(idle(worker));
  EXPECT_FALSE(worker.poll_result(reply));
  const auto id = worker.submit(2., field, {}, 0., {}, snapshot);
  ASSERT_NE(id, 0u);
  ASSERT_TRUE(worker.wait_result(reply, 10000));
  EXPECT_EQ(reply.request_id, id);
  EXPECT_EQ(reply.cold_view, query.views.back().scan);
  EXPECT_TRUE(reply.result.valid);
  worker.invalidate();
  const auto normal = worker.submit(3., field, {});
  EXPECT_EQ(worker.submit(4., field, {}, 0., {}, snapshot), 0u);
  ASSERT_TRUE(worker.wait_result(reply, 10000));
  EXPECT_EQ(reply.request_id, normal);
  EXPECT_FALSE(reply.cold_view);
  EXPECT_FALSE(reply.result.valid);

  ColdStartRecovery recovery;
  CoreConfig cfg;
  cfg.odom_jump_max_trans = .6;
  int streak = 0;
  for (int i = 0; i < 4; ++i) {
    const auto& v = query.views[i];
    (void)recovery.update(*v.scan, v.odom, cfg, 1. + i * .1, field, worker, 0., streak);
  }
  auto replacement = std::make_shared<MapField>();
  ASSERT_TRUE(replacement->build(room(true), .20));
  const auto& last = query.views[4];
  const auto step =
      recovery.update(*last.scan, last.odom, cfg, 1.4, replacement, worker, 0., streak);
  EXPECT_EQ(step.phase, ColdStartStep::kCollecting);
  EXPECT_EQ(recovery.update(*last.scan, {}, cfg, 1.5, replacement, worker, 0., streak).phase,
            ColdStartStep::kCollecting);
  EXPECT_EQ(recovery.update({}, {}, cfg, 1.6, replacement, worker, 0., streak).phase,
            ColdStartStep::kDisabled);
}

TEST_F(ColdStartTest, SingleFrameRetriesCannotStarveAMovingWindow) {
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  CoreConfig cfg;
  cfg.odom_jump_max_trans = .6;
  int streak = 0;
  const auto observe = [&](std::size_t index, double stamp) {
    const auto& v = query.views[index];
    // Budget policy is exercised explicitly below. Do not make the asynchronous
    // hand-off depend on the machine speed or sanitizer overhead.
    return recovery.update(*v.scan, v.odom, cfg, stamp, field, worker, 0., streak).phase;
  };

  // The still-unread normal result must survive submission of the fourth
  // view. A retry after consuming it would immediately take the slot again.
  const auto first = worker.submit(.9, field, {});
  ASSERT_TRUE(idle(worker));
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(observe(i, 1. + i * .1), ColdStartStep::kCollecting);
  }
  EXPECT_EQ(recovery.single_frame_budget(1.2, 4000.), 4000.);
  EXPECT_EQ(observe(3, 1.3), ColdStartStep::kCollecting);
  EXPECT_FALSE(recovery.single_frame_budget(1.3, 4000.));
  GlobalWorkerResult reply;
  ASSERT_TRUE(worker.poll_result(reply));
  EXPECT_EQ(reply.request_id, first);
  EXPECT_EQ(observe(3, 1.4), ColdStartStep::kSearching);
  EXPECT_EQ(recovery.single_frame_budget(1.4, 4000.), 500.);
  EXPECT_EQ(recovery.single_frame_budget(1.4, 120.), 120.);
  EXPECT_EQ(recovery.single_frame_budget(1.4, 0.), 0.);
  ASSERT_TRUE(idle(worker));

  // No new motion. The unconfirmed seed must not monopolize the worker.
  (void)observe(3, 2.);
  EXPECT_EQ(observe(3, 2.6), ColdStartStep::kCollecting);
  EXPECT_EQ(recovery.single_frame_budget(2.6, 4000.), 4000.);
  recovery.reset();
  EXPECT_EQ(recovery.single_frame_budget(2.6, 4000.), 4000.);
}

TEST_F(ColdStartTest, NarrowWindowGivesCompleteSingleFrameRetriesTimeToFinish) {
  Scan hallway;
  for (int i = 0; i < 512; ++i) {
    hallway.points.emplace_back((i % 128 - 64) * .10, i < 256 ? -1. : 1.);
  }
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  CoreConfig cfg;
  cfg.odom_jump_max_trans = .6;
  int streak = 2;
  const auto observe = [&](const Scan& scan, int i, double stamp) {
    return recovery.update(scan, Pose2(.5 * i, 0., 0.), cfg, stamp, field, worker, 0., streak);
  };
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(observe(hallway, i, 1. + i * .1).phase, ColdStartStep::kCollecting);
  }
  ASSERT_EQ(observe(hallway, 3, 1.3).phase, ColdStartStep::kSearching);
  ASSERT_TRUE(idle(worker));
  EXPECT_EQ(observe(hallway, 3, 1.4).phase, ColdStartStep::kCollecting);
  EXPECT_EQ(recovery.single_frame_budget(1.4, 4000.), 1000.);
  EXPECT_EQ(recovery.single_frame_budget(1.4, 250.), 250.);
  EXPECT_EQ(recovery.single_frame_budget(1.4, 0.), 0.);
  EXPECT_EQ(streak, 2);

  // A new view still has priority. Once it sees a room the shorter cap
  // protects the next spatially independent observation again.
  const auto& room_scan = *query.views[4].scan;
  ASSERT_EQ(observe(room_scan, 4, 1.5).phase, ColdStartStep::kSearching);
  ASSERT_TRUE(idle(worker));
  (void)observe(room_scan, 4, 1.6);
  EXPECT_EQ(recovery.single_frame_budget(1.6, 4000.), 500.);
  recovery.reset();
  EXPECT_EQ(recovery.single_frame_budget(1.6, 4000.), 4000.);
}

TEST_F(ColdStartTest, IndependentSearchesMustAgreeAcrossTranslationAndReset) {
  AsyncGlobalWorker worker;
  ColdStartRecovery recovery;
  CoreConfig cfg;
  cfg.odom_jump_max_trans = .6;
  double stamp = 1.;
  int timeout_streak = 0;
  const auto observe = [&](std::size_t i) {
    const auto& view = query.views[i];
    stamp += .1;
    return recovery.update(*view.scan, view.odom, cfg, stamp, field, worker, 0., timeout_streak);
  };
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(observe(0).phase, ColdStartStep::kCollecting);
  }
  EXPECT_EQ(observe(1).phase, ColdStartStep::kCollecting);
  EXPECT_EQ(observe(2).phase, ColdStartStep::kCollecting);
  auto seed = observe(3);
  EXPECT_EQ(seed.phase, ColdStartStep::kSearching);
  ASSERT_TRUE(idle(worker));
  for (int i = 0; i < 4; ++i) {
    seed = observe(3);
    EXPECT_EQ(seed.phase, ColdStartStep::kSearching);
  }
  // A half-metre view cannot supply the independent 0.9 m baseline.
  // In particular it must not take the worker away from the next view.
  const auto searches = worker.completed_count();
  EXPECT_EQ(observe(4).phase, ColdStartStep::kSearching);
  ASSERT_TRUE(idle(worker));
  EXPECT_EQ(worker.completed_count(), searches);
  seed = observe(5);
  EXPECT_EQ(seed.phase, ColdStartStep::kSearching);
  ASSERT_TRUE(idle(worker));
  EXPECT_EQ(worker.completed_count(), searches + 1);
  seed = observe(5);
  ASSERT_EQ(seed.phase, ColdStartStep::kConfirming);
  EXPECT_LT((seed.prior.trans() - query.views[5].odom.trans()).norm(), .1);
  // With no further movement the normal search must eventually be able
  // to take over even after a prior was verified by two global searches.
  for (int i = 0; i < 12; ++i) {
    seed = observe(5);
  }
  EXPECT_EQ(seed.phase, ColdStartStep::kCollecting);
  stamp -= 1.;
  EXPECT_EQ(observe(5).phase, ColdStartStep::kCollecting);
  recovery.reset();
  EXPECT_EQ(observe(0).phase, ColdStartStep::kCollecting);
}


TEST_F(ColdStartTest, TypedResultChannelsDoNotDropCrossModeCompletions) {
  AsyncGlobalWorker worker;
  GlobalWorkerResult out;

  // 1. Normal single-frame search result must survive cold-channel polls.
  const auto normal_id = worker.submit(1.0, field, *query.views.front().scan);
  ASSERT_NE(normal_id, 0u);
  ASSERT_TRUE(idle(worker));
  EXPECT_FALSE(worker.poll_cold_result(out));
  ASSERT_TRUE(worker.poll_normal_result(out));
  EXPECT_EQ(out.request_id, normal_id);
  EXPECT_FALSE(out.cold_view);
  EXPECT_FALSE(worker.poll_normal_result(out));

  // 2. Cold multi-view result must survive normal-channel polls.
  auto snapshot = std::make_shared<const ColdQuery>(query);
  const auto cold_id = worker.submit(2.0, field, {}, 0.0, {}, snapshot);
  ASSERT_NE(cold_id, 0u);
  ASSERT_TRUE(idle(worker));
  EXPECT_FALSE(worker.poll_normal_result(out));
  ASSERT_TRUE(worker.poll_cold_result(out));
  EXPECT_EQ(out.request_id, cold_id);
  EXPECT_EQ(out.cold_view, query.views.back().scan);
  EXPECT_FALSE(worker.poll_cold_result(out));
}

}  // namespace
}  // namespace sloc::detail
