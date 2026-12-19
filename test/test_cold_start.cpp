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
#include "scan_slam/common/sim_world.hpp"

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
  (void)observe(4);
  ASSERT_TRUE(idle(worker));
  seed = observe(5);
  EXPECT_EQ(seed.phase, ColdStartStep::kSearching);
  ASSERT_TRUE(idle(worker));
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

}  // namespace
}  // namespace sloc::detail
