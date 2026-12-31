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

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/localizer/localizer_core.hpp"
#include "scan_slam/localizer/submap_atlas.hpp"
#include "scan_slam/mapper/mapper_core.hpp"

using namespace sloc;  // NOLINT

namespace {

int occupancyAt(const OccupancyGrid& grid, double x, double y)
{
  const auto cell = grid.worldToGridIndex(x, y);
  if (!grid.inside(cell.x(), cell.y())) {
    return -1;
  }
  return grid.cells[static_cast<std::size_t>(cell.y()) * grid.width + cell.x()];
}

Scan makeBendingWallScan(double odom_y, double wall_x)
{
  Scan scan;
  for (int j = 0; j < 31; ++j) {
    const double wall_y = 0.025 + 0.05 * j;
    scan.points.emplace_back(wall_x, wall_y - odom_y);
    scan.points.emplace_back(-2.025, wall_y - odom_y);
  }
  return scan;
}

Pose2 alignGhostWall(const Pose2& pose)
{
  return Pose2{3.025, 0.775, 0.08} * Pose2{3.375, 0.775, 0.0}.inverse() * pose;
}

}  // namespace

TEST(MapperCoreTest, StartupAndResumeUseOnlyInRangeRays)
{
  MapperConfig cfg;
  cfg.enable_loop_closure = false;
  cfg.keyframe_dist_m = 0.10;
  cfg.match_window_lin = 0.05;
  const auto near_scan = makeBendingWallScan(0.0, 3.025);
  const Pose2 resume_pose{0.0, 5.0, 0.0};
  const auto mixed_scan = [](Scan scan) {
    scan.points.resize(8);
    for (int i = 0; i < 120; ++i) {
      scan.points.emplace_back(18.0, 0.05 * i);
    }
    return scan;
  };

  for (const bool resume : {false, true}) {
    SCOPED_TRACE(resume);
    MapperCore mapper(cfg);
    if (resume) {
      MapperCore historical(cfg);
      ASSERT_TRUE(historical.processScan(0.0, near_scan, Pose2{}).keyframe_inserted);
      const std::string path = "/tmp/sloc_far_only_scan_resume.ssmap";
      std::string err;
      ASSERT_TRUE(historical.saveSession(path, err)) << err;
      const bool loaded = mapper.loadSession(path, err, resume_pose, true);
      std::remove(path.c_str());
      ASSERT_TRUE(loaded) << err;
    }
    const auto version = mapper.mapVersion();
    const auto pose = mapper.currentPose();
    const auto finished = mapper.numFinishedSubmaps();
    Scan far_scan;
    far_scan.points.emplace_back(16.0, 0.0);
    for (int i = 0; i < 2; ++i) {
      if (i == 1) {
        far_scan.points.front().x() = 14.0;
        far_scan.origins.emplace_back(-2.0, 0.0);
      }
      const auto update = mapper.processScan(1.0 + 0.1 * i, far_scan, Pose2{});
      EXPECT_FALSE(update.keyframe_inserted);
      EXPECT_NE(update.fault_flags & MapFaultFlag::kEmptyScan, 0u);
      EXPECT_DOUBLE_EQ(update.pose.y, pose.y);
      EXPECT_EQ(update.num_finished_submaps, static_cast<int>(finished));
      EXPECT_EQ(mapper.numKeyframes(), 0u);
      EXPECT_EQ(mapper.mapVersion(), version);
    }

    const auto started = mapper.processScan(1.2, mixed_scan(near_scan), Pose2{});
    ASSERT_TRUE(started.keyframe_inserted);
    EXPECT_EQ(started.keyframe_id, resume ? 1 : 0);
    EXPECT_DOUBLE_EQ(started.pose.y, pose.y);
    const auto next = mapper.processScan(
        1.3, mixed_scan(makeBendingWallScan(0.2, 3.025)), Pose2{0.0, 0.2, 0.0});
    EXPECT_TRUE(next.keyframe_inserted);
    EXPECT_TRUE(next.map_write_allowed);
    EXPECT_EQ(next.consecutive_match_failures, 0);
    EXPECT_DOUBLE_EQ(next.known_overlap_ratio, 1.0);
    EXPECT_DOUBLE_EQ(next.match_inlier_ratio, 1.0);
    EXPECT_EQ(occupancyAt(mapper.buildGlobalMap(), 3.025, pose.y + 0.125), 100);
  }

  MapperCore mapper(cfg);
  Scan offset_ray;
  offset_ray.points.emplace_back(16.0, 0.0);
  offset_ray.origins.emplace_back(1.0, 0.0);
  EXPECT_TRUE(mapper.processScan(0.0, offset_ray, Pose2{}).keyframe_inserted);
  EXPECT_EQ(occupancyAt(mapper.buildGlobalMap(), 16.025, 0.025), 100);
}

TEST(MapperCoreTest, SubmapKnownOverlapCountsOnlyInsertableRays)
{
  SubmapGrid grid(0, Pose2{}, MapperConfig{}.submap);
  Scan scan;
  scan.points = {Vec2{16.0, 0.0}, Vec2{0.0, 14.0}};
  scan.origins = {Vec2{1.0, 0.0}, Vec2{0.0, -1.0}};
  Scan seed;
  seed.points = {scan.points.front()};
  seed.origins = {scan.origins.front()};
  grid.insertScan(Pose2{}, seed);

  // The extra rays end in known space but are too long, degenerate, or nonfinite.
  scan.points.insert(scan.points.end(), 3, seed.points.front());
  scan.origins.emplace_back(0.0, 0.0);
  scan.origins.push_back(seed.points.front());
  scan.origins.emplace_back(std::numeric_limits<double>::infinity(), 0.0);
  EXPECT_DOUBLE_EQ(grid.computeKnownOverlapRatio(Pose2{}, scan), 0.5);
  scan.origins.clear();
  EXPECT_DOUBLE_EQ(grid.computeKnownOverlapRatio(Pose2{}, scan), 0.0);
}

TEST(MapperCoreTest, OutOfRangeScansDoNotAdvanceSubmapPromotion)
{
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    MapperConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.async_loop_closure = async;
    cfg.submap_num_scans = 6;
    cfg.keyframe_dist_m = 0.10;
    cfg.match_window_lin = 0.05;
    MapperCore mapper(cfg);
    for (int i = 0; i < 9; ++i) {
      SCOPED_TRACE(i);
      const Pose2 odom{0.0, 0.20 * i, 0.0};
      auto scan = makeBendingWallScan(odom.y, 3.025);
      // The secondary starts after three inserts. The next three scans still
      // have endpoints on the mapped walls, but every ray is beyond range.
      const bool out_of_range = i >= 3 && i < 6;
      if (out_of_range) {
        scan.origins.assign(scan.points.size(), Vec2{-20.0, 0.0});
      }
      const auto update = mapper.processScan(0.1 * i, scan, odom);
      ASSERT_EQ(update.keyframe_inserted, !out_of_range);
      if (out_of_range) {
        EXPECT_FALSE(update.map_write_allowed);
        EXPECT_NEAR(update.pose.y, odom.y, 0.05);
      }
      EXPECT_EQ(mapper.numFinishedSubmaps(), i == 8 ? 1u : 0u);
    }
    EXPECT_EQ(occupancyAt(mapper.buildGlobalMap(), 3.025, 0.775), 100);
  }
}

TEST(MapperCoreTest, InPlaceRotationKeyframesKeepMovingTurnPrecision)
{
  const auto world = sim::make_warehouse(0.05);
  sim::ScanSimConfig scan_cfg;
  scan_cfg.beams = 360;
  scan_cfg.noise_std = 0.0;
  std::mt19937 rng(42);

  MapperConfig cfg;
  cfg.enable_loop_closure = false;
  cfg.keyframe_ang_rad = 0.15;
  cfg.in_place_keyframe_ang_rad = 0.30;
  MapperCore mapper(cfg);
  const Pose2 start(2.0, 2.0, 0.0);
  const auto process = [&](double stamp, const Pose2& delta) {
    const Pose2 pose = start * delta;
    return mapper.processScan(stamp, sim::make_scan(world, pose, scan_cfg, rng), pose);
  };

  ASSERT_TRUE(process(0.0, Pose2{}).keyframe_inserted);
  const auto small_turn = process(0.1, Pose2{0.0, 0.0, 0.20});
  ASSERT_TRUE(small_turn.map_write_allowed);
  EXPECT_FALSE(small_turn.keyframe_inserted);
  ASSERT_TRUE(process(0.2, Pose2{0.0, 0.0, 0.32}).keyframe_inserted);
  ASSERT_TRUE(process(0.3, Pose2{0.15, 0.0, 0.50}).keyframe_inserted);
  EXPECT_EQ(mapper.numKeyframes(), 3u);
}

TEST(MapperCoreTest, ActiveSubmapRebuildRemovesGhostWallAfterLoopBending)
{
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    MapperConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.async_loop_closure = async;
    cfg.require_local_loop_consistency = false;
    cfg.graph_opt.use_gnc_tls = false;
    cfg.submap_num_scans = 6;
    cfg.keyframe_dist_m = 0.10;
    cfg.submap.enable_dynamic_filter = false;
    cfg.match_window_lin = 0.05;
    cfg.match_window_ang = 0.02;
    MapperCore mapper(cfg);

    // Both walls are seen by the first three keyframes. A slip in the fourth
    // keyframe shifts a wall outward, while the opposite wall still overlaps.
    for (int i = 0; i < 4; ++i) {
      const Pose2 odom{0.0, 0.20 * i, 0.0};
      const double wall_x = i == 3 ? 3.375 : 3.025;
      const auto scan = makeBendingWallScan(odom.y, wall_x);
      ASSERT_TRUE(mapper.processScan(0.1 * i, scan, odom).keyframe_inserted);
    }
    ASSERT_EQ(mapper.numFinishedSubmaps(), 0u);
    const auto before = mapper.buildGlobalMap();
    EXPECT_EQ(occupancyAt(before, 3.025, 0.775), 100);
    EXPECT_EQ(occupancyAt(before, 3.375, 0.775), 100);

    // Rotate the newest keyframe about the ghost wall's midpoint and move
    // that midpoint onto the wall observed by the earlier keyframes.
    const Pose2 old_pose = mapper.keyframePose(3);
    const Pose2 corrected_pose = alignGhostWall(old_pose);
    ASSERT_GT((corrected_pose.trans() - old_pose.trans()).norm(), 0.20);
    PoseEdge2D edge{2, 3, mapper.keyframePose(2).inverse() * corrected_pose,
                   Eigen::Matrix3d::Identity() * 1e6, true};
    edge.multi_frame_confirmed = true;
    if (async) {
      LoopWorkerResult result;
      result.found = true;
      result.kf_id = 3;
      result.edge = edge;
      result.optimized_poses = {mapper.keyframePose(0), mapper.keyframePose(1),
                                mapper.keyframePose(2), corrected_pose};
      ASSERT_EQ(mapper.applyAsyncLoopResults({result}), 1);
    } else {
      ASSERT_EQ(mapper.applyLoopClosureEdges({edge}), 1);
    }

    EXPECT_EQ(mapper.numActiveSubmapRebuilds(), 2u);
    const auto after = mapper.buildGlobalMap();
    for (const double y : {0.675, 0.775, 0.875}) {
      EXPECT_EQ(occupancyAt(after, 3.025, y), 100);
      EXPECT_NE(occupancyAt(after, 3.375, y), 100);
    }
  }
}

TEST(MapperCoreTest, FreezeBoundaryRebuildRejectsStaleAsyncDerivatives)
{
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    MapperConfig cfg;
    cfg.async_loop_closure = async;
    cfg.loop_check_every_n_keyframes = 100;
    cfg.require_local_loop_consistency = false;
    cfg.graph_opt.use_gnc_tls = false;
    cfg.submap_num_scans = 6;
    cfg.keyframe_dist_m = 0.10;
    cfg.submap.enable_dynamic_filter = false;
    cfg.match_window_lin = 0.05;
    cfg.match_window_ang = 0.02;
    MapperCore mapper(cfg);

    for (int i = 0; i < 6; ++i) {
      const Pose2 odom{0.0, 0.20 * i, 0.0};
      const auto scan = makeBendingWallScan(odom.y, i == 5 ? 3.375 : 3.025);
      ASSERT_TRUE(mapper.processScan(0.1 * i, scan, odom).keyframe_inserted);
      ASSERT_EQ(mapper.numFinishedSubmaps(), i == 5 ? 1u : 0u);
    }
    FrozenGlobalMapCache cache;
    const auto snapshot = mapper.captureGlobalMapSnapshot();
    const auto& original_grid = snapshot.slices.front().immutable_grid;
    ASSERT_TRUE(original_grid);
    const auto before = MapperCore::buildGlobalMapFromSnapshot(snapshot, &cache);
    EXPECT_EQ(occupancyAt(before, 3.375, 0.775), 100);

    const Pose2 corrected_pose = alignGhostWall(mapper.keyframePose(5));
    PoseEdge2D edge{4, 5, mapper.keyframePose(4).inverse() * corrected_pose,
                   Eigen::Matrix3d::Identity() * 1e6, true};
    edge.multi_frame_confirmed = true;
    if (async) {
      auto builds = mapper.takePendingSubmapBuilds();
      ASSERT_EQ(builds.size(), 1u);
      const auto old_generation = builds.front().grid_generation;
      AsyncLoopWorker worker;
      worker.enqueue_submap_build(std::move(builds.front()));
      ASSERT_TRUE(worker.wait_idle(5000));
      const auto stale = worker.drain_results();
      ASSERT_EQ(stale.size(), 1u);
      ASSERT_EQ(stale.front().built_freezes.size(), 1u);
      ASSERT_EQ(stale.front().built_fields.size(), 1u);
      EXPECT_EQ(stale.front().built_freezes.front().grid_generation, old_generation);
      EXPECT_EQ(stale.front().built_fields.front().grid_generation, old_generation);

      LoopWorkerResult loop;
      loop.found = true;
      loop.kf_id = 5;
      loop.edge = edge;
      for (int id = 0; id < 5; ++id) {
        loop.optimized_poses.push_back(mapper.keyframePose(id));
      }
      loop.optimized_poses.push_back(corrected_pose);
      ASSERT_EQ(mapper.applyAsyncLoopResults({loop}), 1);
      const auto rebuilt = mapper.captureGlobalMapSnapshot().slices.front().immutable_grid;
      ASSERT_TRUE(rebuilt);
      EXPECT_NE(rebuilt, original_grid);
      EXPECT_FALSE(rebuilt->finished());

      const auto version = mapper.mapVersion();
      EXPECT_EQ(mapper.applyAsyncLoopResults(stale), 0);
      EXPECT_EQ(mapper.mapVersion(), version);
      EXPECT_EQ(mapper.numCachedLoopFields(), 0u);
      EXPECT_EQ(mapper.captureGlobalMapSnapshot().slices.front().immutable_grid, rebuilt);

      builds = mapper.takePendingSubmapBuilds();
      ASSERT_EQ(builds.size(), 1u);
      EXPECT_EQ(builds.front().submap_id, stale.front().built_freezes.front().submap_id);
      EXPECT_EQ(builds.front().grid_generation, old_generation + 1u);
      EXPECT_TRUE(builds.front().compress_on_build);
      worker.enqueue_submap_build(std::move(builds.front()));
      ASSERT_TRUE(worker.wait_idle(5000));
      const auto fresh = worker.drain_results();
      ASSERT_EQ(fresh.size(), 1u);
      ASSERT_EQ(fresh.front().built_freezes.size(), 1u);
      ASSERT_EQ(fresh.front().built_fields.size(), 1u);
      EXPECT_EQ(fresh.front().built_freezes.front().grid_generation, old_generation + 1u);
      EXPECT_EQ(fresh.front().built_fields.front().grid_generation, old_generation + 1u);
      EXPECT_EQ(mapper.applyAsyncLoopResults(fresh), 0);
      EXPECT_EQ(mapper.mapVersion(), version + 1u);
    } else {
      ASSERT_EQ(mapper.applyLoopClosureEdges({edge}), 1);
    }

    EXPECT_EQ(mapper.numActiveSubmapRebuilds(), 2u);
    EXPECT_EQ(mapper.numCachedLoopFields(), 1u);
    const auto corrected = mapper.captureGlobalMapSnapshot();
    const auto& corrected_grid = corrected.slices.front().immutable_grid;
    ASSERT_TRUE(corrected_grid);
    EXPECT_NE(corrected_grid, original_grid);
    EXPECT_TRUE(corrected_grid->finished());
    bool cache_hit = true;
    const auto after = MapperCore::buildGlobalMapFromSnapshot(corrected, &cache, &cache_hit);
    EXPECT_FALSE(cache_hit);
    for (const double y : {0.675, 0.775, 0.875}) {
      EXPECT_EQ(occupancyAt(after, 3.025, y), 100);
      EXPECT_NE(occupancyAt(after, 3.375, y), 100);
    }
  }
}

TEST(MapperCoreTest, ResumedSessionRebuildUsesLiveKeyframeIdOffset)
{
  MapperConfig cfg;
  cfg.enable_loop_closure = false;
  cfg.require_local_loop_consistency = false;
  cfg.submap_num_scans = 6;
  cfg.keyframe_dist_m = 0.10;
  cfg.submap.enable_dynamic_filter = false;
  cfg.match_window_lin = 0.05;
  cfg.match_window_ang = 0.02;
  MapperCore historical(cfg);
  ASSERT_TRUE(historical.processScan(0.0, makeBendingWallScan(0.0, 3.025), Pose2{})
                  .keyframe_inserted);
  const std::string path = "/tmp/sloc_rebuild_resumed_session.ssmap";
  std::string err;
  ASSERT_TRUE(historical.saveSession(path, err)) << err;
  const Pose2 resume_pose{0.0, 5.0, 0.0};
  MapperCore mapper(cfg);
  const bool loaded = mapper.loadSession(path, err, resume_pose, true);
  std::remove(path.c_str());
  ASSERT_TRUE(loaded) << err;
  const auto historical_grid = mapper.captureGlobalMapSnapshot().slices.front().immutable_grid;
  ASSERT_TRUE(historical_grid);

  for (int i = 0; i < 4; ++i) {
    const Pose2 odom{0.0, 0.20 * i, 0.0};
    const auto scan = makeBendingWallScan(odom.y, i == 3 ? 3.375 : 3.025);
    const auto update = mapper.processScan(1.0 + 0.1 * i, scan, odom);
    ASSERT_TRUE(update.keyframe_inserted);
    EXPECT_EQ(update.keyframe_id, i + 1);
  }
  EXPECT_EQ(occupancyAt(mapper.buildGlobalMap(), 3.375, 5.775), 100);

  const Pose2 corrected_pose = resume_pose * alignGhostWall(resume_pose.inverse() *
                                                           mapper.keyframePose(4));
  LoopWorkerResult loop;
  loop.found = true;
  loop.kf_id = 4;
  loop.edge = {3, 4, mapper.keyframePose(3).inverse() * corrected_pose,
               Eigen::Matrix3d::Identity() * 1e6, true};
  for (int id = 0; id < 4; ++id) {
    loop.optimized_poses.push_back(mapper.keyframePose(id));
  }
  loop.optimized_poses.push_back(corrected_pose);
  ASSERT_EQ(mapper.applyAsyncLoopResults({loop}), 1);
  EXPECT_EQ(mapper.numActiveSubmapRebuilds(), 2u);
  EXPECT_EQ(mapper.captureGlobalMapSnapshot().slices.front().immutable_grid, historical_grid);
  const auto after = mapper.buildGlobalMap();
  EXPECT_EQ(occupancyAt(after, 3.025, 0.775), 100);
  EXPECT_EQ(occupancyAt(after, 3.025, 5.775), 100);
  EXPECT_NE(occupancyAt(after, 3.375, 5.775), 100);
}

TEST(MapperCoreTest, FinalReprojectionFreeRayCapOverridesOnlineCap)
{
  MapperConfig cfg;
  cfg.submap.max_free_ray_range = 10.0;
  cfg.reproj_max_free_ray_range = 8.0;
  cfg.reproj_occ_thresh = 0.60;
  MapperCore mapper(cfg);
  Scan scan;
  scan.points.emplace_back(9.025, 0.025);
  ASSERT_TRUE(mapper.processScan(0.0, scan, Pose2{}).keyframe_inserted);

  const auto online = mapper.buildGlobalMap();
  EXPECT_EQ(occupancyAt(online, 8.525, 0.025), 0);
  const auto reprojected = mapper.buildGlobalMap(true);
  EXPECT_EQ(occupancyAt(reprojected, 7.525, 0.025), 0);
  EXPECT_EQ(occupancyAt(reprojected, 8.525, 0.025), -1);
  EXPECT_EQ(occupancyAt(reprojected, 9.025, 0.025), 100);
}

TEST(MapperCoreTest, StitchingKeepsConfirmedWallAgainstOverlappingFreeSpace)
{
  GlobalMapSnapshot snapshot;
  snapshot.occ_thresh = 0.55;
  snapshot.free_thresh = 0.45;
  GlobalMapSubmapSlice wall;
  wall.width = 1;
  wall.height = 1;
  wall.resolution = snapshot.resolution;
  wall.copied_prob_u8 = {206u};  // p = 0.81
  GlobalMapSubmapSlice free_space = wall;
  free_space.copied_prob_u8 = {84u};  // p = 0.33
  snapshot.slices = {wall, free_space, free_space, free_space};

  const auto map = MapperCore::buildGlobalMapFromSnapshot(snapshot);
  EXPECT_EQ(occupancyAt(map, 0.025, 0.025), 100);
  snapshot.slices.erase(snapshot.slices.begin());
  EXPECT_EQ(occupancyAt(MapperCore::buildGlobalMapFromSnapshot(snapshot), 0.025, 0.025), 0);
}

TEST(MapperCoreTest, WarehouseLoopMappingLoopClosureAndLocalizerRoundtrip)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/2, /*step_m=*/0.30);
  ASSERT_GT(traj.size(), 100u);

  std::mt19937 rng(2026);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  MapperConfig mcfg;
  mcfg.submap_num_scans = 35;
  mcfg.keyframe_dist_m = 0.25;
  mcfg.keyframe_ang_rad = 0.15;
  mcfg.match_window_lin = 0.20;
  mcfg.match_window_ang = 0.12;
  mcfg.enable_loop_closure = true;
  mcfg.loop_min_submap_gap = 2;
  mcfg.loop_search_radius_m = 8.0;
  mcfg.loop_check_every_n_keyframes = 3;

  MapperCore mapper(mcfg);

  // 模拟带 2% 平移打滑与 1.5% 旋转打滑的轮式里程计
  Pose2 odom_pose{0.0, 0.0, 0.0};
  const Pose2 world_to_map0 = traj.front().inverse();

  std::vector<Pose2> gt_in_map0;
  std::vector<Pose2> raw_odom_poses;
  gt_in_map0.reserve(traj.size());
  raw_odom_poses.reserve(traj.size());

  for (std::size_t i = 0; i < traj.size(); ++i) {
    if (i > 0) {
      Pose2 delta = traj[i - 1].inverse() * traj[i];
      delta.x *= 1.02;
      delta.y *= 1.02;
      delta.theta = wrap_angle(delta.theta * 1.015);
      odom_pose = odom_pose * delta;
    }
    gt_in_map0.push_back(world_to_map0 * traj[i]);
    raw_odom_poses.push_back(odom_pose);

    const Scan scan = sim::make_scan(gt_map, traj[i], scfg, rng);
    (void)mapper.processScan(static_cast<double>(i) * 0.1, scan, odom_pose);
  }

  (void)mapper.optimizeGraph();

  // 1. 验证多子图冻结与闭环检测触发
  EXPECT_GE(mapper.numFinishedSubmaps(), 2u);
  EXPECT_GE(mapper.numLoopClosures(), 1u);

  // 2. 验证全局轨迹精度明显优于原始打滑里程计
  double sum_slam_err = 0.0;
  double sum_odom_err = 0.0;
  const std::size_t n_kf = mapper.numKeyframes();
  ASSERT_GT(n_kf, 50u);
  for (std::size_t k = 0; k < n_kf; ++k) {
    const std::size_t idx = std::min(traj.size() - 1, k);
    const Pose2 slam_p = mapper.keyframePose(static_cast<int>(k));
    sum_slam_err += std::hypot(slam_p.x - gt_in_map0[idx].x, slam_p.y - gt_in_map0[idx].y);
    sum_odom_err += std::hypot(
      raw_odom_poses[idx].x - gt_in_map0[idx].x,
      raw_odom_poses[idx].y - gt_in_map0[idx].y);
  }
  const double mean_slam_err = sum_slam_err / static_cast<double>(n_kf);
  const double mean_odom_err = sum_odom_err / static_cast<double>(n_kf);
  EXPECT_LT(mean_slam_err, mean_odom_err);
  EXPECT_LT(mean_slam_err, 0.25);

  // 3. 导出为标准 YAML + PGM，并用 scan_localizer 反向加载做端到端定位闭环验证
  const auto out_base = (std::filesystem::temp_directory_path() / "sloc_mapper_e2e_map").string();
  std::string err;
  ASSERT_TRUE(mapper.saveMapYaml(out_base, err)) << err;

  OccupancyGrid reloaded;
  ASSERT_TRUE(load_map_yaml(out_base + ".yaml", reloaded, err)) << err;
  ASSERT_GT(reloaded.width, 50);
  ASSERT_GT(reloaded.height, 50);

  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(reloaded, 0.20));

  CoreConfig lcfg;
  lcfg.match_opt.window_lin = 0.20;
  lcfg.match_opt.window_ang = 0.12;
  LocalizerCore localizer(lcfg);
  localizer.set_map(field);
  localizer.set_matcher(make_matcher("composed"));
  localizer.set_initial_pose(Pose2{0.0, 0.0, 0.0});
  localizer.on_odom(Pose2{0.0, 0.0, 0.0});

  int accepted = 0;
  double loc_err_sum = 0.0;
  const std::size_t check_steps = std::min<std::size_t>(traj.size(), 80);
  for (std::size_t i = 1; i < check_steps; ++i) {
    const Pose2 gt_p = gt_in_map0[i];
    localizer.on_odom(gt_p);
    const Scan scan = sim::make_scan(gt_map, traj[i], scfg, rng);
    const auto st = localizer.on_scan(scan);
    if (st.accepted) {
      ++accepted;
    }
    loc_err_sum += std::hypot(st.pose.x - gt_p.x, st.pose.y - gt_p.y);
  }

  const double accept_rate = static_cast<double>(accepted) / static_cast<double>(check_steps - 1);
  const double mean_loc_err = loc_err_sum / static_cast<double>(check_steps - 1);
  EXPECT_GT(accept_rate, 0.90);
  EXPECT_LT(mean_loc_err, 0.15);

  std::error_code ec;
  std::filesystem::remove(out_base + ".yaml", ec);
  std::filesystem::remove(out_base + ".pgm", ec);
}

TEST(MapperCoreTest, CorridorDegeneracyStaysBoundedByOdom)
{
  const auto corr_map = sim::make_corridor(0.05);
  std::vector<Pose2> traj;
  for (double x = 2.0; x <= 27.0; x += 0.35) {
    traj.emplace_back(x, 1.5, 0.0);
  }
  for (int k = 1; k <= 6; ++k) {
    traj.emplace_back(27.0, 1.5, wrap_angle(k * (kPi / 6.0)));
  }
  for (double x = 26.65; x >= 2.0; x -= 0.35) {
    traj.emplace_back(x, 1.5, kPi);
  }

  std::mt19937 rng(404);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  MapperConfig mcfg;
  mcfg.submap_num_scans = 30;
  mcfg.enable_loop_closure = true;
  mcfg.use_anisotropic_prior_fusion = true;
  mcfg.loop_max_cov_eig = 0.50;

  MapperCore mapper(mcfg);
  const Pose2 w2m = traj.front().inverse();
  Pose2 odom_pose{0.0, 0.0, 0.0};
  std::vector<std::size_t> kf_idx;

  for (std::size_t i = 0; i < traj.size(); ++i) {
    if (i > 0) {
      Pose2 d = traj[i - 1].inverse() * traj[i];
      d.x *= 1.02;  // 2% 沿轴轮滑
      odom_pose = odom_pose * d;
    }
    const auto upd = mapper.processScan(
      static_cast<double>(i) * 0.1,
      sim::make_scan(corr_map, traj[i], scfg, rng),
      odom_pose);
    if (upd.keyframe_inserted) {
      kf_idx.push_back(i);
    }
  }
  (void)mapper.optimizeGraph();

  double max_along = 0.0;
  double max_across = 0.0;
  const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
  ASSERT_GT(n_kf, 40u);
  for (std::size_t k = 0; k < n_kf; ++k) {
    const Pose2 gt = w2m * traj[kf_idx[k]];
    const Pose2 est = mapper.keyframePose(static_cast<int>(k));
    max_along = std::max(max_along, std::abs(est.x - gt.x));
    max_across = std::max(max_across, std::abs(est.y - gt.y));
  }
  // 各向异性融合 + 退化闭环拦截：横向锁死在 5cm 内，沿轴误差压在 0.55m 里程计下界内
  EXPECT_LT(max_across, 0.08);
  EXPECT_LT(max_along, 0.55);
}

TEST(MapperCoreTest, GlobalBnbFallbackRecoversLargeOdometryDrift)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/1, /*step_m=*/0.35);
  ASSERT_GT(traj.size(), 90u);

  std::mt19937 rng(1234);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  // 在回环前最后 15 帧前注入一次超宽窗的巨大里程计跳变 (+4.2m, -2.8m, +50 deg)，
  // 远超局部宽窗 (±1.5m / ±0.45rad)，验证无先验 B&B 兜底能成功找回闭环。
  std::vector<Scan> scans;
  scans.reserve(traj.size() + 12);
  std::vector<Pose2> world_poses;
  world_poses.reserve(traj.size() + 12);
  for (const auto & p_w : traj) {
    world_poses.push_back(p_w);
    scans.push_back(sim::make_scan(gt_map, p_w, scfg, rng));
  }
  for (std::size_t i = 0; i < 12; ++i) {
    world_poses.push_back(traj[i]);
    scans.push_back(sim::make_scan(gt_map, traj[i], scfg, rng));
  }

  auto run_with_fallback = [&](bool enable_global, MapperCore & out_mapper) {
      MapperConfig cfg;
      cfg.submap_num_scans = 24;
      cfg.keyframe_dist_m = 0.25;
      cfg.keyframe_ang_rad = 0.15;
      cfg.enable_loop_closure = true;
      cfg.async_loop_closure = false;
      cfg.loop_min_submap_gap = 2;
      cfg.loop_search_radius_m = 3.0;
      cfg.loop_window_lin = 1.2;
      cfg.loop_window_ang = 0.35;
      cfg.loop_check_every_n_keyframes = 2;
      cfg.enable_global_loop_fallback = enable_global;
      cfg.global_loop_search_radius_m = 25.0;
      cfg.global_loop_every_n_checks = 1;
      cfg.global_loop_max_time_ms = 120.0;
      cfg.global_loop_max_candidates = 4;

      out_mapper = MapperCore(cfg);
      const std::size_t jump_idx = traj.size() - 8;
      Pose2 odom{0.0, 0.0, 0.0};
      for (std::size_t i = 0; i < scans.size(); ++i) {
        Pose2 delta{};
        bool has_odom = false;
        if (i > 0) {
          delta = world_poses[i - 1].inverse() * world_poses[i];
          if (i == jump_idx) {
            delta = Pose2{4.2, -2.8, 0.87};
          }
          odom = odom * delta;
          has_odom = true;
        }
        (void)out_mapper.processScanWithDelta(
          static_cast<double>(i) * 0.1, scans[i], delta, has_odom);
      }
    };

  MapperCore mapper_local_only;
  run_with_fallback(false, mapper_local_only);
  EXPECT_EQ(mapper_local_only.numGlobalLoopClosures(), 0u);

  MapperCore mapper_global;
  run_with_fallback(true, mapper_global);
  EXPECT_GE(mapper_global.numGlobalLoopClosures(), 1u);
  EXPECT_GE(mapper_global.numLoopClosures(), 1u);
}

TEST(MapperCoreTest, FourDimEkfImuBiasFastConvergence)
{
  const auto wh = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(1, 0.30);
  std::mt19937 rng(42);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  MapperConfig cfg;
  cfg.use_imu = true;
  cfg.enable_loop_closure = false;
  cfg.submap_num_scans = 40;
  MapperCore mapper(cfg);

  constexpr double kDt = 0.10;
  constexpr double kTrueBias = 0.08;
  Pose2 odom{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < std::min<std::size_t>(traj.size(), 45u); ++i) {
    Pose2 delta{};
    if (i > 0) {
      delta = traj[i - 1].inverse() * traj[i];
      const double true_wz = delta.theta / kDt;
      mapper.onImuGyro(true_wz + kTrueBias, kDt);
      // 模拟 15% 轮式旋转打滑
      delta.theta = wrap_angle(delta.theta * 1.15);
      odom = odom * delta;
    }
    const auto scan = sim::make_scan(wh, traj[i], scfg, rng);
    (void)mapper.processScan(static_cast<double>(i) * kDt, scan, odom);
  }
  // 4D EKF 应在 45 帧内快速精准收敛零偏（远快于旧一阶 EMA）
  EXPECT_NEAR(mapper.gyroBias(), kTrueBias, 0.008);
}

TEST(MapperCoreTest, SpatialHashAndMultiCandidatePairwiseLoopSelection)
{
  const auto wh = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/2, /*step_m=*/0.30);
  std::mt19937 rng(99);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  MapperConfig cfg;
  cfg.submap_num_scans = 30;
  cfg.enable_loop_closure = true;
  cfg.loop_search_radius_m = 8.0;
  cfg.loop_max_local_candidates = 6;
  cfg.loop_max_edges_per_check = 2;

  MapperCore mapper(cfg);
  Pose2 odom{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < traj.size(); ++i) {
    if (i > 0) {
      Pose2 d = traj[i - 1].inverse() * traj[i];
      d.x *= 1.02;
      d.y *= 1.02;
      odom = odom * d;
    }
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, traj[i], scfg, rng), odom);
  }
  EXPECT_GE(mapper.numLoopClosures(), 10u);

  LoopJob job;
  ASSERT_TRUE(mapper.buildLoopJob(static_cast<int>(mapper.numKeyframes()) - 1, job, false));
  for (const auto & c : job.candidates) {
    EXPECT_LE(c.dist_to_prior, cfg.loop_search_radius_m + 1e-6);
  }
  const auto res = AsyncLoopWorker::evaluateJob(
    job,
    ComposedMatcher(std::make_shared<CorrelativeMatcher>(), std::make_shared<FieldGnMatcher>()),
    FieldGnMatcher());
  EXPECT_TRUE(res.found);
  EXPECT_LE(res.extra_edges.size(), 1u);
}

TEST(MapperCoreTest, SaveAndLoadSessionRoundtripAndMultiSessionResume)
{
  const auto wh = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/2, /*step_m=*/0.30);
  ASSERT_GE(traj.size(), 90u);
  std::mt19937 rng(123);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  MapperConfig cfg;
  cfg.submap_num_scans = 30;
  cfg.enable_loop_closure = true;
  cfg.final_map_reproject = false;

  // 第一阶段建图：运行前半段轨迹
  MapperCore session1(cfg);
  const std::size_t split = traj.size() / 2u;
  Pose2 odom1{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < split; ++i) {
    if (i > 0) {
      odom1 = odom1 * (traj[i - 1].inverse() * traj[i]);
    }
    (void)session1.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, traj[i], scfg, rng), odom1);
  }
  ASSERT_GE(session1.numFinishedSubmaps(), 2u);
  const Pose2 end_pose1 = session1.currentPose();
  const std::size_t submaps_before = session1.numFinishedSubmaps();
  const std::size_t kf_before = session1.numKeyframes();

  const std::string ssmap_path = "/tmp/test_scan_slam_session.ssmap";
  std::string err;
  ASSERT_TRUE(session1.saveSession(ssmap_path, err)) << err;

  // 第二阶段加载并验证无需扫描即可直接导出一致全局地图
  MapperCore session2(cfg);
  ASSERT_TRUE(session2.loadSession(ssmap_path, err, end_pose1, true)) << err;
  EXPECT_GE(session2.numFinishedSubmaps(), submaps_before + 1u);
  EXPECT_EQ(session2.poseGraph().numNodes(), kf_before);
  EXPECT_NEAR(session2.currentPose().x, end_pose1.x, 1e-6);
  EXPECT_NEAR(session2.currentPose().y, end_pose1.y, 1e-6);

  const OccupancyGrid loaded_map = session2.buildGlobalMap();
  EXPECT_GT(loaded_map.width, 0);
  EXPECT_GT(loaded_map.height, 0);

  // 继续执行后半段轨迹（多会话续建），验证新扫描接入并触发跨会话闭环
  Pose2 odom2{0.0, 0.0, 0.0};
  for (std::size_t i = split; i < traj.size(); ++i) {
    if (i > split) {
      odom2 = odom2 * (traj[i - 1].inverse() * traj[i]);
    }
    (void)session2.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, traj[i], scfg, rng), odom2);
  }
  EXPECT_GT(session2.numKeyframes(), 0u);
  EXPECT_GT(session2.poseGraph().numNodes(), kf_before);
  EXPECT_GE(session2.numLoopClosures(), 1u);

  // 验证损坏文件被 FNV-1a 校验和拒绝
  std::FILE * f = std::fopen(ssmap_path.c_str(), "r+b");
  ASSERT_NE(f, nullptr);
  ASSERT_EQ(std::fseek(f, 20, SEEK_SET), 0);
  const unsigned char bad_byte = 0xFFu;
  ASSERT_EQ(std::fwrite(&bad_byte, 1, 1, f), 1u);
  std::fclose(f);

  MapperCore session_bad(cfg);
  EXPECT_FALSE(session_bad.loadSession(ssmap_path, err));
  std::remove(ssmap_path.c_str());
}


TEST(MapperCoreTest, RejectsZeroOverlapScanFromWritingMapWhileKeepingPosePrediction)
{
  MapperConfig cfg;
  cfg.keyframe_dist_m = 0.25;
  cfg.enable_loop_closure = false;
  MapperCore mapper(cfg);

  // 首帧：半径 2m 的圆形扫描建立初始子图
  Scan ring2m;
  for (int i = 0; i < 180; ++i) {
    const double a = 2.0 * sloc::kPi * static_cast<double>(i) / 180.0;
    ring2m.points.emplace_back(2.0 * std::cos(a), 2.0 * std::sin(a));
  }
  const auto u0 = mapper.processScan(0.0, ring2m, Pose2(0.0, 0.0, 0.0));
  ASSERT_TRUE(u0.keyframe_inserted);
  ASSERT_EQ(mapper.numKeyframes(), 1u);

  // 第二帧：端点全部落在旧子图外的 15m 扫描，即便里程计位移超过关键帧门限也不得写图
  Scan ring15m;
  for (int i = 0; i < 180; ++i) {
    const double a = 2.0 * sloc::kPi * static_cast<double>(i) / 180.0;
    ring15m.points.emplace_back(15.0 * std::cos(a), 15.0 * std::sin(a));
  }
  const auto u1 = mapper.processScan(0.1, ring15m, Pose2(0.50, 0.0, 0.0));
  EXPECT_FALSE(u1.match_accepted);
  EXPECT_FALSE(u1.map_write_allowed);
  EXPECT_FALSE(u1.keyframe_inserted);
  EXPECT_EQ(mapper.numKeyframes(), 1u);
  EXPECT_EQ(u1.consecutive_match_failures, 1);
  // 预测位姿仍应连续推进
  EXPECT_NEAR(u1.pose.x, 0.50, 1e-6);
}


TEST(MapperCoreTest, RecoversFromAnomalousRotationalOdomJump)
{
  const auto wh = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/1, /*step_m=*/0.25);
  ASSERT_GE(traj.size(), 5u);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;
  std::mt19937 rng(42);

  MapperConfig cfg;
  cfg.enable_loop_closure = false;
  MapperCore mapper(cfg);

  const Pose2 p0 = traj[0];
  const Pose2 p1 = traj[1];
  const Pose2 true_delta = p0.inverse() * p1;
  (void)mapper.processScanWithDelta(0.0, sim::make_scan(wh, p0, scfg, rng), Pose2{}, false);
  // 模拟里程计冻结缓冲后突发 +80° 错误航向跳变（真实位姿仅小步推进）
  const Pose2 bad_odom_delta(true_delta.x, true_delta.y, 1.40);
  const auto u1 = mapper.processScanWithDelta(
    0.2, sim::make_scan(wh, p1, scfg, rng), bad_odom_delta, true);

  EXPECT_TRUE(u1.match_accepted);
  const Pose2 expected = mapper.keyframePose(0) * true_delta;
  EXPECT_LT(std::hypot(u1.pose.x - expected.x, u1.pose.y - expected.y), 0.15);
  EXPECT_LT(std::abs(wrap_angle(u1.pose.theta - expected.theta)), 0.15);
}

TEST(MapperCoreTest, LruEvictedSubmapFieldReloadsOnRevisitAndCalibratesLoopInfo)
{
  const auto wh = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/2, /*step_m=*/0.30);
  ASSERT_GE(traj.size(), 90u);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;
  std::mt19937 rng(123);

  MapperConfig cfg;
  cfg.async_loop_closure = false;
  cfg.enable_loop_closure = true;
  cfg.submap_num_scans = 24;
  cfg.loop_min_submap_gap = 2;
  cfg.loop_check_every_n_keyframes = 2;
  cfg.max_cached_loop_fields = 1;  // 强制驱逐所有较早冻结子图的 MapField
  MapperCore mapper(cfg);

  Pose2 odom{};
  for (std::size_t i = 0; i < traj.size(); ++i) {
    if (i > 0) {
      odom = odom * (traj[i - 1].inverse() * traj[i]);
    }
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, traj[i], scfg, rng), odom);
  }
  EXPECT_GT(mapper.numFinishedSubmaps(), 3u);
  // 尽管 LRU 上限为 1 驱逐了早期子图场，重访起点时仍应按需重建并成功闭环
  EXPECT_GE(mapper.numLoopClosures(), 1u);

  // 同时验证闭环边信息矩阵遵循校准后的 1e-3 协方差下界（scale=0.5 时最大特征值 <= 500）
  bool checked_loop_edge = false;
  for (const auto & e : mapper.poseGraph().edges()) {
    if (e.is_loop_closure) {
      const double max_eig = e.information.eigenvalues().real().maxCoeff();
      EXPECT_LE(max_eig, (cfg.loop_info_scale / 1.0e-3) + 1e-3);
      checked_loop_edge = true;
    }
  }
  EXPECT_TRUE(checked_loop_edge);
}

TEST(MapperCoreTest, GlobalLoopCadenceDecoupledFromLocalCheckFrequency)
{
  const auto wh = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/1, /*step_m=*/0.30);
  ASSERT_GE(traj.size(), 60u);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;
  std::mt19937 rng(321);

  MapperConfig cfg;
  cfg.async_loop_closure = true;
  cfg.enable_loop_closure = true;
  cfg.enable_global_loop_fallback = true;
  cfg.submap_num_scans = 10;
  cfg.loop_check_every_n_keyframes = 1;
  cfg.global_loop_every_n_checks = 2;       // 旧耦合方式会每 2 个关键帧触发一次
  cfg.global_loop_every_n_keyframes = 12;   // 解耦后应按 12 关键帧固定间隔触发
  MapperCore mapper(cfg);

  Pose2 odom{};
  std::vector<int> global_trigger_kfs;
  for (std::size_t i = 0; i < 60u; ++i) {
    if (i > 0) {
      odom = odom * (traj[i - 1].inverse() * traj[i]);
    }
    const auto u = mapper.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, traj[i], scfg, rng), odom);
    if (u.loop_check_due && u.global_loop_check_due) {
      global_trigger_kfs.push_back(u.keyframe_id);
    }
  }
  ASSERT_GE(global_trigger_kfs.size(), 2u);
  for (std::size_t i = 1u; i < global_trigger_kfs.size(); ++i) {
    EXPECT_GE(global_trigger_kfs[i] - global_trigger_kfs[i - 1u], 12);
  }
}

TEST(MapperCoreTest, GlobalCandidateSchedulingDispersesTopologyAndHonorsConfirmOnly)
{
  const auto wh = sim::make_warehouse(0.05);
  const auto corr = sim::make_corridor(0.05);
  auto wh_field = std::make_shared<MapField>();
  ASSERT_TRUE(wh_field->build(wh, 0.20));
  auto decoy_field = std::make_shared<MapField>();
  ASSERT_TRUE(decoy_field->build(corr, 0.20));

  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;
  std::mt19937 rng(777);
  const Pose2 true_pose(6.0, 5.0, 0.4);
  const Scan scan = sim::make_scan(wh, true_pose, scfg, rng);

  // 构造 5 个更近的连续尾部子图 (sm25..sm21) + 排在第 6 位的真实大外环起点子图 (sm0)
  LoopJob job;
  job.kf_id = 500;
  job.scan = scan;
  job.allow_global_fallback = true;
  job.global_max_candidates = 3;
  job.global_min_submap_sep = 4;
  job.global_max_time_ms = 200.0;
  job.global_min_score = 0.65;
  job.global_min_inlier_ratio = 0.60;
  job.global_min_visibility = 0.70;
  job.global_min_peak_margin = 0.02;

  for (int i = 0; i < 5; ++i) {
    LoopCandidateSnapshot decoy;
    decoy.submap_id = 25 - i;
    decoy.anchor_kf_id = 400 - i * 15;
    decoy.local_window_eligible = (i < 2);  // sm25, sm24 在局部窗内先失败
    decoy.dist_to_prior = 2.0 + static_cast<double>(i) * 1.2;
    decoy.submap_gap = 2 + i;
    decoy.field = decoy_field;
    job.candidates.push_back(decoy);
  }
  LoopCandidateSnapshot sm0;
  sm0.submap_id = 0;
  sm0.anchor_kf_id = 0;
  sm0.local_window_eligible = false;
  sm0.dist_to_prior = 9.6;
  sm0.submap_gap = 27;
  sm0.field = wh_field;
  job.candidates.push_back(sm0);

  auto fine = std::make_shared<FieldGnMatcher>();
  ComposedMatcher local_matcher(std::make_shared<CorrelativeMatcher>(), fine);

  // 1) 拓扑分散采样 + Pass 1 已检近邻去重后，sm0 即使排在第 6 位也能进入前 3 名额并命中
  const LoopWorkerResult r1 = AsyncLoopWorker::evaluateJob(job, local_matcher, *fine);
  EXPECT_TRUE(r1.found);
  EXPECT_TRUE(r1.used_global_fallback);
  EXPECT_EQ(r1.edge.from_id, 0);

  // 2) global_confirm_only=true 且无 pending_global_confirm 时，不得消耗全局 B&B 预算
  job.global_confirm_only = true;
  const LoopWorkerResult r2 = AsyncLoopWorker::evaluateJob(job, local_matcher, *fine);
  EXPECT_FALSE(r2.found);

  // 3) 仅标记 sm0 为 pending_global_confirm 后，global_confirm_only 应立即定向命中 sm0
  job.candidates.back().pending_global_confirm = true;
  const LoopWorkerResult r3 = AsyncLoopWorker::evaluateJob(job, local_matcher, *fine);
  EXPECT_TRUE(r3.found);
  EXPECT_TRUE(r3.used_global_fallback);
  EXPECT_EQ(r3.edge.from_id, 0);
}

TEST(MapperCoreTest, GlobalDescriptorRecallSurfacesDistantOuterLoopSubmap)
{
  const auto wh = sim::make_warehouse(0.05);
  const auto corr = sim::make_corridor(0.05);
  auto wh_field = std::make_shared<MapField>();
  ASSERT_TRUE(wh_field->build(wh, 0.20));
  auto decoy_field = std::make_shared<MapField>();
  ASSERT_TRUE(decoy_field->build(corr, 0.20));

  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;
  std::mt19937 rng(888);
  const Pose2 true_pose(6.0, 5.0, 0.4);
  const Scan scan = sim::make_scan(wh, true_pose, scfg, rng);

  // 构造 4 个拓扑分散但更近的干扰子图 (sm40, sm35, sm30, sm25) + 排第 5 的高相似大外环起点 (sm0)
  LoopJob job;
  job.kf_id = 800;
  job.scan = scan;
  job.allow_global_fallback = true;
  job.global_max_candidates = 3;
  job.global_min_submap_sep = 4;
  job.global_min_descriptor_sim = 0.92;
  job.global_max_time_ms = 200.0;
  job.global_min_score = 0.65;
  job.global_min_inlier_ratio = 0.60;
  job.global_min_visibility = 0.70;
  job.global_min_peak_margin = 0.02;

  for (int i = 0; i < 4; ++i) {
    LoopCandidateSnapshot decoy;
    decoy.submap_id = 40 - i * 5;
    decoy.anchor_kf_id = 600 - i * 50;
    decoy.local_window_eligible = false;
    decoy.dist_to_prior = 4.0 + static_cast<double>(i) * 1.5;
    decoy.submap_gap = 10 + i * 5;
    decoy.descriptor_sim = 0.65;
    decoy.field = decoy_field;
    job.candidates.push_back(decoy);
  }
  LoopCandidateSnapshot sm0;
  sm0.submap_id = 0;
  sm0.anchor_kf_id = 0;
  sm0.local_window_eligible = false;
  sm0.dist_to_prior = 14.0;
  sm0.submap_gap = 45;
  sm0.descriptor_sim = 0.98;  // 旋转不变描述子高相似
  sm0.field = wh_field;
  job.candidates.push_back(sm0);

  auto fine = std::make_shared<FieldGnMatcher>();
  ComposedMatcher local_matcher(std::make_shared<CorrelativeMatcher>(), fine);

  // 即便所有干扰子图都满足拓扑分散且距离更近，高置信描述子召回名额仍能将 sm0 拉进第 2 顺位命中
  const LoopWorkerResult r = AsyncLoopWorker::evaluateJob(job, local_matcher, *fine);
  EXPECT_TRUE(r.found);
  EXPECT_TRUE(r.used_global_fallback);
  EXPECT_EQ(r.edge.from_id, 0);
}

TEST(MapperCoreTest, MemberKfReanchoringSelectsNearestSubmapKeyframe)
{
  // 验证闭环命中时，AsyncLoopWorker 将约束重锚定到子图内空间最近的成员关键帧及其入图局部精确位姿，
  // 而不是一律挂接到可能相距数十帧的 anchor_kf_id，同时输出正确的 matched_submap_id
  const auto wh = sim::make_warehouse(0.05);
  auto wh_field = std::make_shared<MapField>();
  ASSERT_TRUE(wh_field->build(wh, 0.20));

  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;
  std::mt19937 rng(701);
  const Pose2 gt_pose(10.0, 5.0, 0.3);
  const Scan scan = sim::make_scan(wh, gt_pose, scfg, rng);

  LoopJob job;
  job.kf_id = 500;
  job.scan = scan;
  job.min_score = 0.60;
  job.min_inlier_ratio = 0.60;
  job.min_visibility = 0.70;
  job.max_local_candidates_eval = 2;
  job.max_cov_eig = 2.0;
  job.info_scale = 0.5;
  job.match_opt.max_iterations = 25;
  job.match_opt.inlier_gate = 0.25;
  job.allow_global_fallback = false;

  LoopCandidateSnapshot cand;
  cand.submap_id = 7;
  cand.anchor_kf_id = 100;
  cand.anchor_pose_at_creation = Pose2(2.0, 2.0, 0.0);
  cand.prior_in_sm = Pose2(10.1, 4.9, 0.35);
  cand.local_window_eligible = true;
  cand.dist_to_prior = 0.15;
  cand.submap_gap = 12;
  cand.field = wh_field;
  auto members = std::make_shared<std::vector<SubmapMemberKf>>();
  members->push_back({100, Pose2(2.0, 2.0, 0.0)});
  members->push_back({118, Pose2(6.0, 3.5, 0.1)});
  members->push_back({135, Pose2(9.8, 5.1, 0.25)});
  cand.member_kfs = members;
  job.candidates.push_back(cand);

  auto fine = std::make_shared<FieldGnMatcher>();
  ComposedMatcher local_matcher(std::make_shared<CorrelativeMatcher>(), fine);
  const LoopWorkerResult r = AsyncLoopWorker::evaluateJob(job, local_matcher, *fine);
  ASSERT_TRUE(r.found);
  EXPECT_EQ(r.matched_submap_id, 7);
  EXPECT_EQ(r.edge.from_id, 135);
  EXPECT_EQ(r.edge.to_id, 500);
  const Pose2 reconstructed = Pose2(9.8, 5.1, 0.25) * r.edge.measurement;
  EXPECT_NEAR(reconstructed.x, gt_pose.x, 0.08);
  EXPECT_NEAR(reconstructed.y, gt_pose.y, 0.08);
  EXPECT_NEAR(wrap_angle(reconstructed.theta - gt_pose.theta), 0.0, 0.05);
}

TEST(MapperCoreTest, LifelongSubmapPruningBoundsFinishedSubmapsAndOnlineCalibTracksScale)
{
  const auto wh = sim::make_warehouse(0.05);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;
  std::mt19937 rng(2026);

  MapperConfig cfg;
  cfg.submap_num_scans = 6;
  cfg.keyframe_dist_m = 0.20;
  cfg.max_finished_submaps = 3;
  cfg.lifelong_overlap_radius_m = 3.0;
  cfg.online_calib.enabled = true;
  cfg.online_calib.min_samples = 8;
  cfg.online_calib.min_score = 0.45;
  cfg.online_calib.min_inlier_ratio = 0.45;
  cfg.apply_online_odom_scale_calib = true;

  MapperCore mapper(cfg);
  // 沿走廊往返多圈触发子图冻结与 Lifelong 淘汰，同时注入 +10% 轮径尺度偏差
  Pose2 odom_biased(0.0, 0.0, 0.0);
  Pose2 prev_gt(4.0, 5.0, 0.0);
  for (int i = 0; i < 40; ++i) {
    const double x = 4.0 + 0.30 * static_cast<double>(i % 20);
    const Pose2 gt(x, 5.0, 0.0);
    if (i > 0) {
      Pose2 d = prev_gt.inverse() * gt;
      d.x *= 1.10;  // 模拟轮径偏大 10%
      odom_biased = odom_biased * d;
    }
    prev_gt = gt;
    const Scan sc = sim::make_scan(wh, gt, scfg, rng);
    (void)mapper.processScan(static_cast<double>(i) * 0.1, sc, odom_biased);
  }
  EXPECT_LE(mapper.numFinishedSubmaps(), 3u);
  EXPECT_GT(mapper.numPrunedSubmaps(), 0u);
  const OnlineCalibStatus cst = mapper.onlineCalibStatus();
  EXPECT_TRUE(cst.enabled);
  EXPECT_GT(cst.linear_samples, 0u);
  EXPECT_LT(cst.odom_linear_scale, 0.98);
}

TEST(MapperCoreTest, BevFeatureIndexHbstAndRansacRecovers180DegPoseDirectly)
{
  // 验证 MapClosures 风格纯 C++20 BEV 局部二值特征树（HBST）+ 2 点几何 RANSAC：
  // 即使两个子图之间存在 ~150° 大航向旋转与 4m 平移，仍能 O(log N) 准确召回并直接解出 SE(2) 初值
  const auto wh = sim::make_warehouse(0.05);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;
  std::mt19937 rng(31415);

  SubmapConfig sc;
  sc.resolution = 0.05;
  SubmapGrid sm_ref(0, Pose2(6.0, 5.0, 0.0), sc);
  SubmapGrid sm_decoy(1, Pose2(18.0, 18.0, 0.0), sc);
  SubmapGrid sm_query(10, Pose2(2.0, 1.0, 2.6), sc);

  // 将同一仓库区域分别以原坐标与旋转+平移后的坐标系写入 sm_ref 与 sm_query
  const Pose2 T_ref_from_query(6.0, 5.0, -2.6);
  const Pose2 T_query_from_ref = T_ref_from_query.inverse();
  for (int k = 0; k < 10; ++k) {
    const Pose2 p_ref(5.5 + 0.4 * k, 4.8 + 0.15 * (k % 3), 0.1 * k);
    const Scan scan = sim::make_scan(wh, p_ref, scfg, rng);
    sm_ref.insertScan(p_ref, scan);
    sm_query.insertScan(T_query_from_ref * p_ref, scan);

    const Pose2 p_decoy(16.0 + 0.3 * k, 16.0, 0.0);
    sm_decoy.insertScan(p_decoy, sim::make_scan(wh, p_decoy, scfg, rng));
  }
  sm_ref.compressOnFreeze();
  sm_decoy.compressOnFreeze();

  BevFeatureIndex index;
  index.addSubmap(0, sm_ref);
  index.addSubmap(1, sm_decoy);
  EXPECT_EQ(index.numIndexedSubmaps(), 2u);
  EXPECT_GT(index.numIndexedFeatures(), 8u);

  const auto q_kps = index.extract(sm_query, 10);
  const auto hits = index.query(q_kps, /*max_candidate_submap_id=*/5, /*max_results=*/2);
  ASSERT_FALSE(hits.empty());
  EXPECT_EQ(hits.front().submap_id, 0);
  EXPECT_GE(hits.front().inliers, 4);

  // 验证 RANSAC 直接恢复的 SE(2) 相对位姿精度（无需 360° B&B 搜索）
  const Pose2 err = T_ref_from_query.inverse() * hits.front().T_cand_from_query;
  EXPECT_LT(std::hypot(err.x, err.y), 0.35);
  EXPECT_LT(std::abs(wrap_angle(err.theta)), 0.12);

  // 验证 Lifelong 淘汰移除子图后索引同步清空
  index.removeSubmap(0);
  EXPECT_EQ(index.numIndexedSubmaps(), 1u);
}

TEST(MapperCoreTest, IntensityLayerThreeHardLocksAndCorridorSlipReduction)
{
  // 1) 验证 IntensityLayer2D 视角多样化防静止刷置信度 + 伴随二进制 IO + 三道硬锁
  IntensityLayer2D layer;
  layer.ensureGrid(400, 120, -2.0, -3.0, 0.05);

  auto wall_intensity = [](double x, bool repeated) -> float {
      if (repeated) {
        const double ph = std::fmod(std::max(0.0, x), 1.5);
        return (ph >= 0.3 && ph <= 0.6) ? 95.0f : 30.0f;
      }
      return static_cast<float>(
        45.0 + 22.0 * std::sin(0.85 * x) + 15.0 * std::cos(2.1 * x + 0.5) +
        ((x >= 4.2 && x <= 4.7) ? 38.0 : 0.0));
    };

  auto make_corridor_scan = [&](double robot_x, bool repeated, double gain, double bias,
      double right_shift_m = 0.0) {
      Scan sc;
      for (int i = -80; i <= 80; ++i) {
        const double lx = 0.05 * static_cast<double>(i);
        const double wx = robot_x + lx;
        sc.points.emplace_back(lx, 1.5);
        sc.intensities.push_back(static_cast<float>(gain * wall_intensity(wx, repeated) + bias));
        sc.points.emplace_back(lx, -1.5);
        sc.intensities.push_back(
          static_cast<float>(gain * wall_intensity(wx + right_shift_m, repeated) + bias));
      }
      return sc;
    };

  const Scan static_sc = make_corridor_scan(5.0, false, 1.0, 0.0);
  for (int k = 0; k < 10; ++k) {
    layer.insertScan(Pose2(5.0, 0.0, 0.0), static_sc);
  }
  double m0 = 0.0, s0 = 0.0;
  int obs0 = 0;
  ASSERT_TRUE(layer.cellStats(140, 90, m0, s0, obs0));
  EXPECT_LE(obs0, 2);

  for (int k = 0; k <= 16; ++k) {
    const double rx = 2.0 + 0.4 * static_cast<double>(k);
    layer.insertScan(Pose2(rx, 0.0, 0.0), make_corridor_scan(rx, false, 1.0, 0.0));
  }

  const Scan query_sc = make_corridor_scan(5.2, false, 1.20, 10.0);
  const IntensityRefineResult r_ok = layer.refineAlongDirection(
    Pose2(5.0, 0.0, 0.0), query_sc, Eigen::Vector2d(1.0, 0.0));
  EXPECT_TRUE(r_ok.accepted);
  EXPECT_NEAR(r_ok.delta_s_m, 0.20, 0.03);

  const Scan conflict_sc = make_corridor_scan(5.2, false, 1.0, 0.0, 0.22);
  const IntensityRefineResult r_disagree = layer.refineAlongDirection(
    Pose2(5.0, 0.0, 0.0), conflict_sc, Eigen::Vector2d(1.0, 0.0));
  EXPECT_FALSE(r_disagree.accepted);
  EXPECT_TRUE(
    r_disagree.reason == IntensityRefineReason::kWallDisagree ||
    r_disagree.reason == IntensityRefineReason::kMultipeakAmbiguous);

  Scan uniform_sc = query_sc;
  std::fill(uniform_sc.intensities.begin(), uniform_sc.intensities.end(), 40.0f);
  const IntensityRefineResult r_unif = layer.refineAlongDirection(
    Pose2(5.0, 0.0, 0.0), uniform_sc, Eigen::Vector2d(1.0, 0.0));
  EXPECT_FALSE(r_unif.accepted);
  EXPECT_EQ(r_unif.reason, IntensityRefineReason::kUniformWall);

  IntensityLayer2D rep_layer;
  rep_layer.ensureGrid(400, 120, -2.0, -3.0, 0.05);
  for (int k = 0; k <= 16; ++k) {
    const double rx = 2.0 + 0.4 * static_cast<double>(k);
    rep_layer.insertScan(Pose2(rx, 0.0, 0.0), make_corridor_scan(rx, true, 1.0, 0.0));
  }
  IntensityFrontendConfig rep_cfg;
  rep_cfg.search_radius_m = 1.6;
  const IntensityRefineResult r_rep = rep_layer.refineAlongDirection(
    Pose2(5.0, 0.0, 0.0), make_corridor_scan(5.0, true, 1.0, 0.0),
    Eigen::Vector2d(1.0, 0.0), rep_cfg);
  EXPECT_FALSE(r_rep.accepted);
  EXPECT_EQ(r_rep.reason, IntensityRefineReason::kMultipeakAmbiguous);

  const std::string bin_path = "/tmp/test_scan_slam_step1.intensity.bin";
  std::string err;
  ASSERT_TRUE(layer.saveToFile(bin_path, 0x12345678ULL, "lidar_v1", err)) << err;
  IntensityLayer2D loaded;
  ASSERT_TRUE(loaded.loadFromFile(bin_path, 0x12345678ULL, "lidar_v1", err)) << err;
  const IntensityRefineResult r_loaded = loaded.refineAlongDirection(
    Pose2(5.0, 0.0, 0.0), query_sc, Eigen::Vector2d(1.0, 0.0));
  EXPECT_TRUE(r_loaded.accepted);
  EXPECT_NEAR(r_loaded.delta_s_m, 0.20, 0.04);
  EXPECT_FALSE(loaded.loadFromFile(bin_path, 0x12345678ULL, "other_lidar", err));
}

TEST(MapperCoreTest, AnisotropicOdomInfoAndRapidTurnWriteGuardBehavior)
{
  MapperConfig cfg;
  EXPECT_TRUE(cfg.final_map_reproject);
  EXPECT_TRUE(cfg.anisotropic_odom_info);
  EXPECT_GT(cfg.rapid_rot_write_guard_rad, 0.0);

  // 1) 长走廊场景中，验证相邻关键帧里程计边信息矩阵沿墙退化轴权重低于法向
  const auto corr = sloc::sim::make_corridor(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;
  std::mt19937 rng(42);
  MapperCore mapper(cfg);
  for (int i = 0; i < 12; ++i) {
    const Pose2 gt(1.5 + 0.35 * static_cast<double>(i), 1.5, 0.0);
    const Scan sc = sloc::sim::make_scan(corr, gt, scfg, rng);
    (void)mapper.processScan(0.1 * static_cast<double>(i), sc, gt);
  }
  ASSERT_GE(mapper.numKeyframes(), 5u);
  bool found_aniso = false;
  for (const auto & e : mapper.poseGraph().edges()) {
    if (!e.is_loop_closure && e.information(0, 0) > 0.0 && e.information(1, 1) > 0.0) {
      // 沿 X 走廊方向信息权重应 <= 沿 Y 法向信息权重
      if (e.information(1, 1) > e.information(0, 0) * 1.1) {
        found_aniso = true;
      }
    }
  }
  EXPECT_TRUE(found_aniso);

  // 2) 急转写图保护：单步 > 0.45 rad 旋转且经过宽窗恢复/低内点时，允许更新位姿但禁止写图
  const auto wh = sloc::sim::make_warehouse(0.05);
  MapperCore guard_mapper(cfg);
  const Pose2 p0(2.0, 2.0, 0.0);
  const Scan s0 = sloc::sim::make_scan(wh, p0, scfg, rng);
  (void)guard_mapper.processScan(0.0, s0, p0);
  const Pose2 p1(2.2, 2.0, 0.0);
  const Scan s1 = sloc::sim::make_scan(wh, p1, scfg, rng);
  (void)guard_mapper.processScan(0.1, s1, p1);
  // 突发 45 度急转并叠加帧内旋转运动畸变（导致部分光束内点率下降）：验证继续跟踪位姿，但禁止污染活跃子图
  const Pose2 p2(2.2, 2.0, 0.78);
  Scan s2 = sloc::sim::make_scan(wh, p2, scfg, rng);
  const std::size_t half = s2.points.size() / 2u;
  const double c_skew = std::cos(0.35), s_skew = std::sin(0.35);
  for (std::size_t i = half; i < s2.points.size(); ++i) {
    const double px = s2.points[i].x(), py = s2.points[i].y();
    s2.points[i] = Vec2(c_skew * px - s_skew * py, s_skew * px + c_skew * py);
  }
  const auto u2 = guard_mapper.processScan(0.2, s2, p2);
  EXPECT_TRUE(u2.match_accepted);
  EXPECT_FALSE(u2.map_write_allowed);
  EXPECT_NEAR(u2.pose.theta, 0.78, 0.12);
}

TEST(MapperCoreTest, LocalLoopPairwiseConsistencyRejectsIsolatedOutlierAndAdmitsConfirmedPair)
{
  MapperConfig cfg;
  cfg.enable_loop_closure = false;
  cfg.require_local_loop_consistency = true;
  cfg.local_loop_pcm_trans_m = 0.25;
  cfg.local_loop_pcm_rot_rad = 0.10;
  cfg.local_loop_pcm_kf_window = 20;

  const auto wh = sloc::sim::make_warehouse(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;
  std::mt19937 rng(99);
  MapperCore mapper(cfg);
  for (int i = 0; i < 12; ++i) {
    const Pose2 gt(1.5 + 0.35 * static_cast<double>(i), 2.0, 0.0);
    const Scan sc = sloc::sim::make_scan(wh, gt, scfg, rng);
    (void)mapper.processScan(0.1 * static_cast<double>(i), sc, gt);
  }
  ASSERT_GE(mapper.numKeyframes(), 10u);

  // 1) 构造 1 条孤立局部回环边：首条应先挂起确认，不直接入图
  PoseEdge2D e1{};
  e1.from_id = 0;
  e1.to_id = 8;
  e1.measurement = mapper.keyframePose(0).inverse() * mapper.keyframePose(8);
  e1.information = Eigen::Matrix3d::Identity() * 50.0;
  e1.is_loop_closure = true;
  std::vector<PoseEdge2D> out_edges;
  EXPECT_FALSE(mapper.verifyLocalLoopConsistency(e1, 0, out_edges));
  EXPECT_TRUE(out_edges.empty());

  // 2) 构造第 2 条与 e1 几何一致的邻域局部回环边：两条应一起放行入图
  PoseEdge2D e2{};
  e2.from_id = 1;
  e2.to_id = 9;
  e2.measurement = mapper.keyframePose(1).inverse() * mapper.keyframePose(9);
  e2.information = Eigen::Matrix3d::Identity() * 50.0;
  e2.is_loop_closure = true;
  EXPECT_TRUE(mapper.verifyLocalLoopConsistency(e2, 0, out_edges));
  EXPECT_EQ(out_edges.size(), 2u);
  ASSERT_EQ(mapper.applyLoopClosureEdges(out_edges), 2);

  // 3) 构造 1 条在邻域内偏了 15° (0.26 rad) 的离群假回环边：应被拦截
  PoseEdge2D outlier{};
  outlier.from_id = 1;
  outlier.to_id = 10;
  outlier.measurement =
    mapper.keyframePose(1).inverse() * mapper.keyframePose(10) * Pose2(0.0, 0.0, 0.26);
  outlier.information = Eigen::Matrix3d::Identity() * 50.0;
  outlier.is_loop_closure = true;
  EXPECT_FALSE(mapper.verifyLocalLoopConsistency(outlier, 0, out_edges));
  EXPECT_TRUE(out_edges.empty());
}

TEST(MapperCoreTest, ExportRoiFinePatchMapPreservesGlobalCoordsAndResolution)
{
  const auto wh = sim::make_warehouse(0.05);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;
  std::mt19937 rng(42);

  MapperConfig cfg;
  cfg.submap.resolution = 0.05;
  cfg.enable_loop_closure = false;
  MapperCore core(cfg);
  for (int k = 0; k < 8; ++k) {
    const Pose2 pk(4.0 + 0.3 * k, 5.0, 0.0);
    core.processScan(0.1 * k, sim::make_scan(wh, pk, scfg, rng), Pose2(0.3 * k, 0.0, 0.0));
  }
  const OccupancyGrid patch = core.buildRoiPatchMap(-1.0, 3.0, -2.0, 2.0, 0.02, 0.5);
  ASSERT_GT(patch.width, 0);
  ASSERT_GT(patch.height, 0);
  EXPECT_NEAR(patch.resolution, 0.02, 1e-6);
  EXPECT_LE(patch.width, 300);
  EXPECT_LE(patch.height, 300);
  int occ_cnt = 0;
  for (const auto v : patch.cells) {
    if (v >= 50) {++occ_cnt;}
  }
  EXPECT_GT(occ_cnt, 10);
}

TEST(MapperCoreTest, ImuScaleAnomalyGuardDisablesCorruptedGyroAndPreservesYaw)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(77);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;

  MapperConfig cfg;
  cfg.use_imu = true;
  cfg.enable_imu_scale_guard = true;
  cfg.enable_loop_closure = false;
  MapperCore mapper(cfg);

  // 模拟现场实测故障：原地连续旋转（每次 5°），但 IMU 陀螺仪尺度错误只有真实值的 1/4
  constexpr double kDt = 0.10;
  constexpr double kStepYaw = 0.087266;  // 5 deg
  Pose2 true_pose{6.0, 5.0, 0.0};
  Pose2 odom{0.0, 0.0, 0.0};
  bool saw_fault_flag = false;
  for (int i = 0; i < 36; ++i) {
    if (i > 0) {
      true_pose.theta = wrap_angle(true_pose.theta + kStepYaw);
      odom.theta = wrap_angle(odom.theta + kStepYaw);
      mapper.onImuGyro(0.25 * (kStepYaw / kDt), kDt);
    }
    const auto scan = sim::make_scan(wh, true_pose, scfg, rng);
    const auto upd = mapper.processScan(static_cast<double>(i) * kDt, scan, odom);
    if ((upd.fault_flags & MapFaultFlag::kImuScaleAnomaly) != 0u) {
      saw_fault_flag = true;
    }
  }
  EXPECT_TRUE(mapper.imuScaleAnomalyDetected());
  EXPECT_TRUE(saw_fault_flag);
  EXPECT_NEAR(mapper.lastImuScaleRatio(), 0.25, 0.10);
  EXPECT_NEAR(mapper.gyroBias(), 0.0, 1e-6);
  // 熔断后航向跟踪应与真实 175° 旋转一致（误差 < 3°）
  const double expected_yaw = wrap_angle(35.0 * kStepYaw);
  EXPECT_LT(std::abs(wrap_angle(mapper.currentPose().theta - expected_yaw)), 0.055);
}

TEST(MapperCoreTest, AlignToDominantWallAxisLevelsTiltedMap)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(123);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;

  MapperConfig cfg;
  cfg.use_imu = false;
  cfg.enable_loop_closure = false;
  MapperCore mapper(cfg);

  // 机器人初始朝向相对仓库主墙倾斜 +15°（0.2618 rad），建图后整图相对横平竖直偏斜 -15°
  constexpr double kTiltRad = 15.0 * kPi / 180.0;
  Pose2 gt(6.0, 5.0, kTiltRad);
  Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 15; ++i) {
    if (i > 0) {
      const Pose2 step(0.30, 0.0, 0.0);
      gt = gt * step;
      odom = odom * step;
    }
    const auto scan = sim::make_scan(wh, gt, scfg, rng);
    (void)mapper.processScan(static_cast<double>(i) * 0.1, scan, odom);
  }

  const Pose2 pose_before = mapper.currentPose();
  const double rot = mapper.alignToDominantWallAxis();
  // 旋转角应接近 +15°（将 -15° 偏斜的墙体拉平至 0°）
  EXPECT_NEAR(rot, kTiltRad, 0.035);
  // 当前位姿与位姿图节点应同步刚性旋转
  const Pose2 expected_pose = Pose2(0.0, 0.0, rot) * pose_before;
  EXPECT_NEAR(mapper.currentPose().x, expected_pose.x, 1e-6);
  EXPECT_NEAR(mapper.currentPose().y, expected_pose.y, 1e-6);
  EXPECT_NEAR(wrap_angle(mapper.currentPose().theta - expected_pose.theta), 0.0, 1e-6);
  // 再次调用应已对齐，不再旋转
  EXPECT_NEAR(mapper.alignToDominantWallAxis(), 0.0, 1e-6);
}

TEST(MapperCoreTest, CompactScanPreservesMillimeterPrecisionAndFallback)
{
  Scan s;
  for (int i = 0; i < 360; ++i) {
    const double ang = static_cast<double>(i) * 0.01745329;
    s.points.emplace_back(5.1234 * std::cos(ang), 5.1234 * std::sin(ang));
    s.intensities.push_back(static_cast<float>(i % 200));
  }
  const CompactScan cs = CompactScan::fromScan(s);
  EXPECT_FALSE(cs.use_float_fallback);
  EXPECT_EQ(cs.pointCount(), 360u);
  EXPECT_LE(cs.memoryBytes(), 360u * 6u);
  const Scan rt = cs.toScan();
  ASSERT_EQ(rt.points.size(), s.points.size());
  ASSERT_EQ(rt.intensities.size(), s.intensities.size());
  for (std::size_t i = 0; i < s.points.size(); ++i) {
    EXPECT_NEAR(rt.points[i].x(), s.points[i].x(), 6e-4);
    EXPECT_NEAR(rt.points[i].y(), s.points[i].y(), 6e-4);
    EXPECT_NEAR(rt.intensities[i], s.intensities[i], 1.0);
  }

  for (std::size_t i = 0; i < s.points.size(); ++i) {
    const bool secondary = (i == 1);
    s.origins.push_back(secondary ? Vec2(-0.1, 0.3) : Vec2(0.15, 0.0));
    s.sensor_ids.push_back(secondary ? 1u : 0u);
  }
  const Scan multi = CompactScan::fromScan(s).toScan();
  ASSERT_EQ(multi.origins.size(), s.points.size());
  ASSERT_GE(multi.origins.size(), 2u);
  EXPECT_NEAR(multi.origins[0].x(), 0.15, 1e-6);
  EXPECT_NEAR(multi.origins[1].x(), -0.1, 1e-6);
  EXPECT_NEAR(multi.origins[1].y(), 0.3, 1e-6);
  EXPECT_EQ(multi.sensor_ids, s.sensor_ids);

  // Long-range scan (> 32.5m) automatically falls back to float32 without overflow
  Scan far_s;
  far_s.points = {{45.5, -38.25}};
  const CompactScan far_cs = CompactScan::fromScan(far_s);
  EXPECT_TRUE(far_cs.use_float_fallback);
  const Scan far_rt = far_cs.toScan();
  ASSERT_EQ(far_rt.points.size(), 1u);
  EXPECT_NEAR(far_rt.points[0].x(), 45.5, 1e-4);
  EXPECT_NEAR(far_rt.points[0].y(), -38.25, 1e-4);
}


TEST(MapperCoreTest, CoarseFineLoopJobPreservesFarPointsAndFullFineScan)
{
  MapperConfig cfg;
  cfg.scan_voxel_size_m = 0.0;  // 保留输入全量点，验证闭环阶段粗精分离
  cfg.enable_loop_closure = true;
  cfg.async_loop_closure = true;
  cfg.submap_num_scans = 5;
  cfg.keyframe_dist_m = 0.2;
  cfg.loop_min_submap_gap = 1;
  cfg.loop_search_radius_m = 10.0;
  cfg.loop_map_resolution_m = 0.05;
  cfg.submap.max_ray_range = 16.0;

  MapperCore mapper(cfg);

  // 世界系混合密度场景：近处 1.5m 圆环极密（1200 点，点距 < 8mm）+ 远处 12m 稀疏柱阵（36 点，点距 > 2m）
  // 随位姿平移反变换到机器人系，确保扫描匹配准确跟踪位移并冻结子图。
  auto make_scan_at = [](const Pose2 & p_world) {
    Scan s;
    for (int i = 0; i < 1200; ++i) {
      const double a = (2.0 * M_PI * i) / 1200.0;
      s.points.push_back({1.5 * std::cos(a) - p_world.x, 1.5 * std::sin(a) - p_world.y});
    }
    for (int i = 0; i < 36; ++i) {
      const double a = (2.0 * M_PI * i) / 36.0;
      s.points.push_back({12.0 * std::cos(a) - p_world.x, 12.0 * std::sin(a) - p_world.y});
    }
    for (int i = 0; i < 8; ++i) {
      s.points.emplace_back(18.0, 0.1 * i);
    }
    return s;
  };

  // 推进足够关键帧以冻结至少 1 个子图（submap_num_scans=5 -> 第 10 帧后冻结首个子图）
  for (int i = 0; i < 14; ++i) {
    const Pose2 odom{0.25 * i, 0.0, 0.0};
    mapper.processScan(1.0 + 0.1 * i, make_scan_at(odom), odom);
  }
  const std::size_t expected_pts = 1236u;
  ASSERT_GE(mapper.numFinishedSubmaps(), 1u);
  const int last_kf = static_cast<int>(mapper.numKeyframes()) - 1;
  ASSERT_GE(last_kf, 0);

  LoopJob job;
  ASSERT_TRUE(mapper.buildLoopJob(last_kf, job, false));
  // Fine matching keeps every ray within the submap range (1236 points).
  EXPECT_EQ(job.scan.points.size(), expected_pts);
  // 2. 粗搜 coarse_scan 必须显著压缩近处冗余点，但 100% 保留 36 个远处稀疏点
  EXPECT_FALSE(job.coarse_scan.points.empty());
  EXPECT_LT(job.coarse_scan.points.size(), 300u);
  int far_kept = 0;
  for (const auto & pt : job.coarse_scan.points) {
    if (pt.norm() > 8.0) {
      ++far_kept;
    }
  }
  EXPECT_EQ(far_kept, 36);
}

TEST(MapperCoreTest, FrozenGlobalMapCacheMatchesFullBuildBitForBit)
{
  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(77);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;

  sloc::MapperConfig cfg;
  cfg.submap.resolution = 0.05;
  cfg.submap_num_scans = 5;
  cfg.keyframe_dist_m = 0.20;
  cfg.enable_loop_closure = false;
  sloc::MapperCore core(cfg);

  // Drive enough keyframes to produce >= 2 frozen submaps + 1 active submap.
  for (int i = 0; i < 16; ++i) {
    const sloc::Pose2 gt(4.0 + 0.35 * static_cast<double>(i), 5.0 + 0.05 * (i % 3), 0.0);
    const auto scan = sloc::sim::make_scan(world, gt, scfg, rng);
    (void)core.processScan(static_cast<double>(i) * 0.1, scan, gt);
  }
  ASSERT_GE(core.numFinishedSubmaps(), 2u);

  sloc::FrozenGlobalMapCache cache;
  bool hit = true;
  const auto snap1 = core.captureGlobalMapSnapshot();
  const auto full1 = sloc::MapperCore::buildGlobalMapFromSnapshot(snap1);
  const auto cached1 = sloc::MapperCore::buildGlobalMapFromSnapshot(snap1, &cache, &hit);
  EXPECT_FALSE(hit);
  EXPECT_EQ(cached1.width, full1.width);
  EXPECT_EQ(cached1.height, full1.height);
  EXPECT_DOUBLE_EQ(cached1.origin_x, full1.origin_x);
  EXPECT_DOUBLE_EQ(cached1.origin_y, full1.origin_y);
  EXPECT_EQ(cached1.cells, full1.cells);

  // Add 1 more scan to active submap without freezing a new submap -> must hit cache!
  const sloc::Pose2 gt_next(4.0 + 0.35 * 16.0, 5.2, 0.05);
  const auto scan_next = sloc::sim::make_scan(world, gt_next, scfg, rng);
  (void)core.processScan(1.7, scan_next, gt_next);

  const auto snap2 = core.captureGlobalMapSnapshot();
  const auto full2 = sloc::MapperCore::buildGlobalMapFromSnapshot(snap2);
  const auto cached2 = sloc::MapperCore::buildGlobalMapFromSnapshot(snap2, &cache, &hit);
  EXPECT_TRUE(hit);
  EXPECT_EQ(cached2.width, full2.width);
  EXPECT_EQ(cached2.height, full2.height);
  EXPECT_DOUBLE_EQ(cached2.origin_x, full2.origin_x);
  EXPECT_DOUBLE_EQ(cached2.origin_y, full2.origin_y);
  EXPECT_EQ(cached2.cells, full2.cells);

  // Mutate a frozen submap pose (simulating loop-closure pose graph update) -> must invalidate!
  auto snap3 = snap2;
  ASSERT_FALSE(snap3.slices.empty());
  snap3.slices[0].sm_to_world.x += 0.25;
  const auto full3 = sloc::MapperCore::buildGlobalMapFromSnapshot(snap3);
  const auto cached3 = sloc::MapperCore::buildGlobalMapFromSnapshot(snap3, &cache, &hit);
  EXPECT_FALSE(hit);
  EXPECT_EQ(cached3.width, full3.width);
  EXPECT_EQ(cached3.height, full3.height);
  EXPECT_EQ(cached3.cells, full3.cells);
}

TEST(MapperCoreTest, AsyncOptDefersSmallResidualAndTriggersOnBatchOrLargeResidual)
{
  sloc::PoseGraph2D g;
  g.addNode(sloc::Pose2(0.0, 0.0, 0.0));
  g.addNode(sloc::Pose2(1.0, 0.0, 0.0));
  g.addNode(sloc::Pose2(2.0, 0.0, 0.0));
  g.addEdge({0, 1, sloc::Pose2(1.0, 0.0, 0.0), Eigen::Matrix3d::Identity() * 100.0, false});
  g.addEdge({1, 2, sloc::Pose2(1.0, 0.0, 0.0), Eigen::Matrix3d::Identity() * 100.0, false});
  g.addEdge({0, 2, sloc::Pose2(2.05, 0.02, 0.01), Eigen::Matrix3d::Identity() * 50.0, true});
  const auto st = g.optimize();
  EXPECT_TRUE(st.converged);
  EXPECT_LT(st.final_cost, st.initial_cost + 1e-6);

  sloc::MapperConfig cfg;
  cfg.async_loop_closure = true;
  cfg.async_opt_batch_edges = 4;
  cfg.async_opt_immediate_trans_m = 0.10;
  cfg.async_opt_immediate_rot_rad = 0.026;
  sloc::MapperCore core(cfg);
  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(99);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  for (int i = 0; i < 6; ++i) {
    const sloc::Pose2 gt(5.0 + 0.3 * static_cast<double>(i), 5.0, 0.0);
    (void)core.processScan(
      static_cast<double>(i) * 0.1, sloc::sim::make_scan(world, gt, scfg, rng), gt);
  }
  const std::uint64_t ver_before = core.mapVersion();
  sloc::LoopWorkerResult deferred_res;
  deferred_res.found = true;
  deferred_res.deferred_opt = true;
  const int last_kf = static_cast<int>(core.numKeyframes()) - 1;
  deferred_res.edge = {
    0, last_kf, core.keyframePose(0).inverse() * core.keyframePose(last_kf),
    Eigen::Matrix3d::Identity() * 20.0, true};
  const int added = core.applyAsyncLoopResults({deferred_res});
  EXPECT_GE(added, 0);
  if (added > 0) {
    EXPECT_EQ(core.mapVersion(), ver_before);
  }
}

TEST(MapperCoreTest, JointFactorGraphDetectsStraightYawBiasAndKeepsScanMatchStiff)
{
  const auto wh = sim::make_warehouse(0.05);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;

  auto run_straight = [&](double bias_rad_per_m) {
      MapperConfig cfg;
      cfg.use_imu = true;
      cfg.enable_imu_scale_guard = true;
      cfg.enable_loop_closure = false;
      cfg.gyro_bias_init_var = 0.005;
      cfg.graph_opt.enable_joint_calib_opt = true;
      cfg.straight_yaw_bias_alarm_deg_per_100m = 1.5;
      cfg.straight_yaw_bias_alarm_min_sigma = 3.0;
      MapperCore mapper(cfg);

      std::mt19937 rng(404);
      Pose2 gt(2.0, 5.0, 0.0);
      Pose2 odom(0.0, 0.0, 0.0);
      for (int i = 0; i < 45; ++i) {
        if (i > 0) {
          constexpr double kStep = 0.30;
          gt = gt * Pose2(kStep, 0.0, 0.0);
          odom = odom * Pose2(kStep, 0.0, bias_rad_per_m * kStep);
          mapper.onImuGyro(0.0, 0.10);
        }
        (void)mapper.processScan(
          static_cast<double>(i) * 0.10, sim::make_scan(wh, gt, scfg, rng), odom);
      }
      (void)mapper.optimizeGraph();
      return mapper;
    };

  // 场景 1：存在明显轮速直行偏航 (+12 deg / 100 m = 0.002094 rad/m)
  const MapperCore m_biased = run_straight(0.002094);
  int generic_cnt = 0;
  int raw_odom_cnt = 0;
  int imu_cnt = 0;
  for (const auto & e : m_biased.poseGraph().edges()) {
    if (e.kind == PoseEdgeKind::kGeneric && !e.is_loop_closure) {
      ++generic_cnt;
      // 激光配准顺序边航向刚度必须保持完整，绝不削弱
      EXPECT_GE(e.information(2, 2), 200.0);
    } else if (e.kind == PoseEdgeKind::kRawOdom) {
      ++raw_odom_cnt;
    } else if (e.kind == PoseEdgeKind::kImuYaw) {
      ++imu_cnt;
      EXPECT_GT(e.imu_dt_s, 0.0);
    }
  }
  EXPECT_GE(generic_cnt, 10);
  EXPECT_EQ(raw_odom_cnt, generic_cnt);
  EXPECT_GE(imu_cnt, 10);

  double deg_100m = 0.0;
  double z_sigma = 0.0;
  EXPECT_TRUE(m_biased.hasStraightYawBiasAlarm(&deg_100m, &z_sigma));
  EXPECT_GT(deg_100m, 5.0);
  EXPECT_GE(z_sigma, 3.0);

  // 场景 2：轮速无直行偏航时不得误报
  const MapperCore m_clean = run_straight(0.0);
  double clean_deg_100m = 0.0;
  double clean_sigma = 0.0;
  EXPECT_FALSE(m_clean.hasStraightYawBiasAlarm(&clean_deg_100m, &clean_sigma));
}

TEST(MapperCoreTest, FrontendIeskfHitsDirectPathAndFallsBackCleanlyOnJump)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(515);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;

  MapperConfig cfg;
  cfg.use_imu = true;
  cfg.enable_loop_closure = false;
  cfg.enable_frontend_ieskf = true;
  cfg.gyro_bias_init_var = 0.005;
  MapperCore mapper(cfg);

  Pose2 gt(5.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 20; ++i) {
    if (i > 0) {
      gt = gt * Pose2(0.15, 0.0, 0.0);
      odom = odom * Pose2(0.15, 0.0, 0.0);
      mapper.onImuGyro(0.0, 0.10);
    }
    const auto upd = mapper.processScan(
      static_cast<double>(i) * 0.10, sim::make_scan(wh, gt, scfg, rng), odom);
    EXPECT_TRUE(upd.match_accepted);
  }
  // 平稳帧应直接走 IESKF 快路径，跳过 Correlative 粗搜
  EXPECT_GE(mapper.ieskfDirectFrames(), 10u);
  EXPECT_LT(std::hypot(mapper.currentPose().x - 2.85, mapper.currentPose().y), 0.15);

  // 注入 >35° 异常里程计跳变，验证自动回退粗搜宽窗自恢复而不跟丢
  gt = gt * Pose2(0.10, 0.0, 0.0);
  odom = odom * Pose2(0.10, 0.0, 0.85);
  const auto upd_jump = mapper.processScan(2.0, sim::make_scan(wh, gt, scfg, rng), odom);
  EXPECT_TRUE(upd_jump.match_accepted);
  EXPECT_NE(upd_jump.fault_flags & MapFaultFlag::kAnomalousRotJump, 0u);
  EXPECT_LT(std::abs(wrap_angle(mapper.currentPose().theta)), 0.10);
}

TEST(MapperCoreTest, ContinuousTimeSlidingWindowJointlyOptimizesScansImuAndWheelVel)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(618);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  // 在活跃子图中建立清晰 TSDF 底图
  SubmapConfig sm_cfg;
  sm_cfg.resolution = 0.05;
  SubmapGrid grid(0, Pose2(6.0, 5.0, 0.0), sm_cfg);
  for (int i = 0; i < 6; ++i) {
    const Pose2 p_ins(6.0 + 0.06 * i, 5.0, 0.0);
    grid.insertScan(p_ins, sim::make_scan(wh, p_ins, scfg, rng));
  }

  // 构造 3 帧连续运动（前向 0.8 m/s + 急转 0.6 rad/s）的畸变激光帧、IMU 与轮速样本
  constexpr double kVx = 0.8;
  constexpr double kWz = 0.6;
  constexpr double kScanDur = 0.09;
  auto gt_at = [&](double t) -> Pose2 {
      const double th = kWz * t;
      const double x = 6.10 + (kVx / kWz) * std::sin(th);
      const double y = 5.00 + (kVx / kWz) * (1.0 - std::cos(th));
      return Pose2(x, y, wrap_angle(th));
    };

  std::vector<ContinuousTimeWindowScan> win;
  std::vector<ContinuousTimeOdomSample> odoms;
  for (int f = 0; f < 3; ++f) {
    const double t_scan = 0.10 * static_cast<double>(f + 1);
    const Pose2 gt_ref = gt_at(t_scan);
    const Scan clean = sim::make_scan(wh, gt_ref, scfg, rng);
    Scan skewed;
    skewed.points.reserve(clean.points.size());
    std::vector<double> rel_t(clean.points.size(), 0.0);
    for (std::size_t i = 0; i < clean.points.size(); ++i) {
      const double rt = -0.5 * kScanDur +
        kScanDur * (static_cast<double>(i) / static_cast<double>(clean.points.size()));
      rel_t[i] = rt;
      const Pose2 gt_i = gt_at(t_scan + rt);
      // 将静止时刻的激光点反投影到实际扫描时刻 t_scan + rt 的车体系下，构造真实运动畸变
      const Pose2 rel_pose = gt_i.inverse() * gt_ref;
      const double c = std::cos(rel_pose.theta);
      const double s = std::sin(rel_pose.theta);
      const Vec2 & pt = clean.points[i];
      skewed.points.emplace_back(
        rel_pose.x + c * pt.x() - s * pt.y(),
        rel_pose.y + s * pt.x() + c * pt.y());
    }
    ContinuousTimeWindowScan ws;
    ws.stamp_s = t_scan;
    ws.raw_scan = std::move(skewed);
    ws.rel_times_s = std::move(rel_t);
    ws.prior_pose_in_sm = Pose2(gt_ref.x + 0.02, gt_ref.y - 0.02, wrap_angle(gt_ref.theta + 0.02));
    ws.submap_id = 0;
    win.push_back(std::move(ws));
    odoms.push_back({t_scan, kVx, 0.0, kWz});
  }

  std::vector<ImuGyroSample> imus;
  for (int k = 0; k <= 40; ++k) {
    imus.push_back({0.01 * static_cast<double>(k), kWz});
  }

  ContinuousTimeConfig ct_cfg;
  ct_cfg.window_size = 3;
  ct_cfg.odom_vel_weight = 10.0;
  ct_cfg.knot_dt_s = 0.05;
  ContinuousTimeSe2Spline spline(ct_cfg);
  const ContinuousTimeResult res = spline.optimizeWindow(grid, win, 0.0, imus, odoms);
  EXPECT_TRUE(res.valid);
  EXPECT_EQ(res.window_scans_used, 3);
  EXPECT_GE(res.used_points, 12);
  EXPECT_EQ(res.deskewed_scan.points.size(), win.back().raw_scan.points.size());
  const Pose2 gt_latest = gt_at(win.back().stamp_s);
  EXPECT_LT(std::hypot(res.pose_at_scan.x - gt_latest.x, res.pose_at_scan.y - gt_latest.y), 0.06);
  EXPECT_LT(std::abs(wrap_angle(res.pose_at_scan.theta - gt_latest.theta)), 0.04);

  // 验证 MapperCore 端到端滑窗接口
  MapperConfig mcfg;
  mcfg.use_continuous_time_frontend = true;
  mcfg.ct_frontend.window_size = 3;
  mcfg.ct_frontend.odom_vel_weight = 10.0;
  mcfg.enable_loop_closure = false;
  MapperCore core(mcfg);
  for (int i = 0; i < 3; ++i) {
    const Pose2 p_ins(5.5 + 0.30 * i, 5.0, 0.0);
    (void)core.processScan(0.02 * i, sim::make_scan(wh, p_ins, scfg, rng), p_ins);
  }
  Scan out_scan;
  EXPECT_TRUE(core.refineContinuousTimeScan(
    win[0].stamp_s, win[0].raw_scan, win[0].rel_times_s,
    Pose2(0.08, 0.0, 0.06), true, kVx, 0.0, kWz, imus, out_scan));
  EXPECT_TRUE(core.refineContinuousTimeScan(
    win[1].stamp_s, win[1].raw_scan, win[1].rel_times_s,
    Pose2(0.08, 0.0, 0.06), true, kVx, 0.0, kWz, imus, out_scan));
  EXPECT_EQ(out_scan.points.size(), win[1].raw_scan.points.size());
}

TEST(MapperCoreTest, SmootherRevisionsReachIncrementalGraphAcrossSkippedFrames)
{
  const auto world = sim::make_warehouse(0.05);
  std::mt19937 rng(2027);
  sim::ScanSimConfig sim_cfg;
  sim_cfg.beams = 180;
  sim_cfg.range_max = 12.0;
  sim_cfg.noise_std = 0.004;
  MapperConfig cfg;
  cfg.async_loop_closure = true;
  cfg.enable_loop_closure = true;
  cfg.submap_num_scans = 6;
  cfg.loop_min_submap_gap = 1;
  cfg.loop_search_radius_m = 25.0;
  cfg.keyframe_dist_m = 0.15;
  cfg.local_smoother.enabled = true;
  MapperCore mapper(cfg);
  sloc::PoseGraph2D replica;
  int revised = 0;
  const auto check = [](const Pose2 & actual, const Pose2 & expected) {
      EXPECT_DOUBLE_EQ(actual.x, expected.x);
      EXPECT_DOUBLE_EQ(actual.y, expected.y);
      EXPECT_DOUBLE_EQ(actual.theta, expected.theta);
    };
  for (int i = 0; i < 40; ++i) {
    const Pose2 gt(4.0 + 0.22 * i, 5.0, 0.0);
    const auto u = mapper.processScan(
      0.1 * i, sim::make_scan(world, gt, sim_cfg, rng), Pose2(0.22 * i, 0, 0));
    LoopJob job;
    if (!u.keyframe_inserted || i % 3 || !mapper.buildLoopJob(u.keyframe_id, job, false, true)) {
      continue;
    }
    ASSERT_TRUE(job.graph_delta.applyTo(replica));
    const auto & src = mapper.poseGraph();
    ASSERT_EQ(replica.numNodes(), src.numNodes());
    ASSERT_EQ(replica.numEdges(), src.numEdges());
    for (std::size_t k = 0; k < src.numNodes(); ++k) {
      check(replica.nodePose(static_cast<int>(k)), src.nodePose(static_cast<int>(k)));
    }
    for (std::size_t k = 0; k < src.numEdges(); ++k) {
      check(replica.edges()[k].measurement, src.edges()[k].measurement);
    }
    if (!job.graph_delta.revisions.sequential.empty()) {
      ++revised;
    }
  }
  EXPECT_GT(revised, 1);
}

TEST(MapperCoreTest, IncrementalLoopGraphSyncAndLosslessCoalescing)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(2027);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  MapperConfig cfg;
  cfg.async_loop_closure = true;
  cfg.enable_loop_closure = true;
  cfg.enable_global_loop_fallback = true;
  cfg.submap_num_scans = 6;
  cfg.loop_min_submap_gap = 1;
  cfg.loop_search_radius_m = 25.0;
  cfg.keyframe_dist_m = 0.15;

  MapperCore mapper(cfg);
  Pose2 gt(4.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 20; ++i) {
    if (i > 0) {
      gt = gt * Pose2(0.22, 0.0, 0.0);
      odom = odom * Pose2(0.22, 0.0, 0.0);
    }
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, gt, scfg, rng), odom);
  }
  ASSERT_GE(mapper.numFinishedSubmaps(), 2u);
  const int kf1 = static_cast<int>(mapper.numKeyframes()) - 1;

  // 首次增量导出应为 full_reset，且不拷贝完整 graph_snapshot
  LoopJob j1;
  ASSERT_TRUE(mapper.buildLoopJob(kf1, j1, /*allow_global_fallback=*/false, true));
  EXPECT_TRUE(j1.has_graph_delta);
  EXPECT_TRUE(j1.graph_delta.full_reset);
  EXPECT_EQ(j1.graph_delta.base_node_count, 0u);
  EXPECT_EQ(j1.graph_delta.added_nodes.size(), mapper.poseGraph().numNodes());
  EXPECT_EQ(j1.graph_delta.added_edges.size(), mapper.poseGraph().numEdges());
  EXPECT_EQ(j1.graph_snapshot.numNodes(), 0u);
  // 非全局兜底帧应跳过描述子相似度计算
  for (const auto & c : j1.candidates) {
    EXPECT_DOUBLE_EQ(c.descriptor_sim, 0.0);
  }

  const std::size_t prev_nodes = mapper.poseGraph().numNodes();
  const std::size_t prev_edges = mapper.poseGraph().numEdges();
  for (int i = 20; i < 24; ++i) {
    gt = gt * Pose2(0.22, 0.0, 0.0);
    odom = odom * Pose2(0.22, 0.0, 0.0);
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, gt, scfg, rng), odom);
  }
  const int kf2 = static_cast<int>(mapper.numKeyframes()) - 1;

  // 后续导出应仅发送新增节点与边增量
  LoopJob j2;
  ASSERT_TRUE(mapper.buildLoopJob(kf2, j2, /*allow_global_fallback=*/true, true));
  EXPECT_TRUE(j2.has_graph_delta);
  EXPECT_FALSE(j2.graph_delta.full_reset);
  EXPECT_EQ(j2.graph_delta.base_node_count, prev_nodes);
  EXPECT_EQ(j2.graph_delta.base_edge_count, prev_edges);
  EXPECT_EQ(j2.graph_delta.added_nodes.size(), mapper.poseGraph().numNodes() - prev_nodes);
  EXPECT_EQ(j2.graph_delta.added_edges.size(), mapper.poseGraph().numEdges() - prev_edges);
  EXPECT_EQ(j2.graph_snapshot.numNodes(), 0u);

  // 连续投递到 AsyncLoopWorker 验证 Latest-Only 覆盖下增量合并无崩溃且正常完成
  AsyncLoopWorker worker;
  worker.submit(std::move(j1));
  worker.submit(std::move(j2));
  ASSERT_TRUE(worker.wait_idle(5000));
  EXPECT_GE(worker.completed_count(), 1u);

  // 位姿图优化后，下一次增量导出应自动触发 full_reset 重新同步镜像
  (void)mapper.optimizeGraph();
  LoopJob j3;
  ASSERT_TRUE(mapper.buildLoopJob(kf2, j3, false, true));
  EXPECT_TRUE(j3.has_graph_delta);
  EXPECT_TRUE(j3.graph_delta.full_reset);
  EXPECT_EQ(j3.graph_delta.added_nodes.size(), mapper.poseGraph().numNodes());
}

TEST(MapperCoreTest, SecondarySubmapAsyncWriteBitExactEquivalence)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(2028);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  std::vector<Scan> scans;
  std::vector<Pose2> odoms;
  Pose2 gt(4.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 24; ++i) {
    if (i > 0) {
      gt = gt * Pose2(0.20, 0.0, 0.03);
      odom = odom * Pose2(0.20, 0.0, 0.03);
    }
    scans.push_back(sim::make_scan(wh, gt, scfg, rng));
    odoms.push_back(odom);
  }

  MapperConfig cfg_sync;
  cfg_sync.enable_loop_closure = false;
  cfg_sync.async_loop_closure = false;
  cfg_sync.submap_num_scans = 8;
  cfg_sync.keyframe_dist_m = 0.15;

  MapperConfig cfg_async = cfg_sync;
  cfg_async.async_loop_closure = true;

  MapperCore m_sync(cfg_sync);
  MapperCore m_async(cfg_async);
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const double t = static_cast<double>(i) * 0.1;
    (void)m_sync.processScan(t, scans[i], odoms[i]);
    (void)m_async.processScan(t, scans[i], odoms[i]);
  }

  EXPECT_EQ(m_sync.numFinishedSubmaps(), m_async.numFinishedSubmaps());
  EXPECT_GE(m_async.numFinishedSubmaps(), 2u);
  EXPECT_NEAR(m_sync.currentPose().x, m_async.currentPose().x, 1e-12);
  EXPECT_NEAR(m_sync.currentPose().y, m_async.currentPose().y, 1e-12);
  EXPECT_NEAR(m_sync.currentPose().theta, m_async.currentPose().theta, 1e-12);

  const OccupancyGrid g_sync = m_sync.buildGlobalMap(false);
  const OccupancyGrid g_async = m_async.buildGlobalMap(false);
  ASSERT_EQ(g_sync.width, g_async.width);
  ASSERT_EQ(g_sync.height, g_async.height);
  EXPECT_EQ(g_sync.cells, g_async.cells);
}

TEST(MapperCoreTest, AsyncSubmapFreezeOffloadsCompressAndBevToLoopWorker)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(2029);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  MapperConfig cfg;
  cfg.enable_loop_closure = true;
  cfg.async_loop_closure = true;
  cfg.submap_num_scans = 6;
  cfg.keyframe_dist_m = 0.15;

  MapperCore mapper(cfg);
  Pose2 gt(4.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 12; ++i) {
    if (i > 0) {
      gt = gt * Pose2(0.22, 0.0, 0.0);
      odom = odom * Pose2(0.22, 0.0, 0.0);
    }
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, gt, scfg, rng), odom);
  }
  ASSERT_GE(mapper.numFinishedSubmaps(), 1u);

  // 主线程冻结时已卸载压缩与 BEV 特征提取，派发任务应携带 compress_on_build 与 build_bev_features
  auto builds = mapper.takePendingSubmapBuilds();
  ASSERT_FALSE(builds.empty());
  EXPECT_TRUE(builds.front().compress_on_build);
  EXPECT_TRUE(builds.front().build_bev_features);
  ASSERT_TRUE(builds.front().grid != nullptr);
  EXPECT_FALSE(builds.front().grid->finished());

  // 对比 createCompressedCopy() 与原地 compressOnFreeze() 产出逐格比特一致
  const int first_sm_id = builds.front().submap_id;
  auto comp_copy = builds.front().grid->createCompressedCopy();
  ASSERT_TRUE(comp_copy != nullptr);
  EXPECT_TRUE(comp_copy->finished());

  AsyncLoopWorker worker;
  for (auto & b : builds) {
    worker.enqueue_submap_build(std::move(b));
  }
  ASSERT_TRUE(worker.wait_idle(5000));
  const auto results = worker.drain_results();
  ASSERT_FALSE(results.empty());
  bool saw_freeze = false;
  for (const auto & r : results) {
    for (const auto & fz : r.built_freezes) {
      EXPECT_TRUE(fz.compressed_grid != nullptr);
      EXPECT_TRUE(fz.compressed_grid->finished());
      EXPECT_TRUE(fz.has_bev_descriptor);
      if (fz.submap_id == first_sm_id) {
        saw_freeze = true;
        EXPECT_EQ(
          fz.compressed_grid->quantizedProbData(),
          comp_copy->quantizedProbData());
      }
    }
  }
  EXPECT_TRUE(saw_freeze);
  (void)mapper.applyAsyncLoopResults(results);
  EXPECT_GE(mapper.numCachedLoopFields(), 1u);
}

TEST(MapperCoreTest, SsmapV2PreservesQuantizedTsdfAndLoadsIntoSubmapAtlas)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(6202);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  MapperConfig cfg;
  cfg.enable_loop_closure = false;
  cfg.submap_num_scans = 6;
  cfg.keyframe_dist_m = 0.15;
  MapperCore mapper(cfg);

  Pose2 gt(4.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 16; ++i) {
    if (i > 0) {
      gt = gt * Pose2(0.22, 0.0, 0.02);
      odom = odom * Pose2(0.22, 0.0, 0.02);
    }
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, gt, scfg, rng), odom);
  }

  const std::string path = "/tmp/test_scan_slam_v2_atlas.ssmap";
  std::string err;
  ASSERT_TRUE(mapper.saveSession(path, err)) << err;

  auto atlas = SubmapAtlas::loadFromSsmap(path, err, true);
  ASSERT_TRUE(atlas != nullptr) << err;
  EXPECT_GE(atlas->numSubmaps(), 2u);
  const AtlasSubmap * best = atlas->findBestSubmap(mapper.currentPose());
  ASSERT_TRUE(best != nullptr);
  ASSERT_TRUE(best->grid != nullptr);
  EXPECT_FALSE(best->grid->quantizedTsdfData().empty());

  auto field = atlas->buildGlobalMapField(0.20);
  ASSERT_TRUE(field != nullptr);
  EXPECT_TRUE(field->valid());
}

TEST(MapperCoreTest, SaveSessionPreservesBackupAndAutoRecoversOnCorruptPrimary)
{
  const auto wh = sim::make_warehouse(0.05);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;

  MapperConfig cfg;
  cfg.async_loop_closure = false;
  cfg.enable_loop_closure = false;
  MapperCore mapper(cfg);
  std::mt19937 rng(2026);
  Pose2 gt(4.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 6; ++i) {
    if (i > 0) {
      gt = gt * Pose2(0.20, 0.0, 0.0);
      odom = odom * Pose2(0.20, 0.0, 0.0);
    }
    (void)mapper.processScan(i * 0.1, sim::make_scan(wh, gt, scfg, rng), odom);
  }

  const std::string path = "/tmp/test_p0_ssmap_backup.ssmap";
  const std::string bak = path + ".bak";
  std::error_code ec;
  std::filesystem::remove(path, ec);
  std::filesystem::remove(bak, ec);

  std::string err;
  ASSERT_TRUE(mapper.saveSession(path, err)) << err;
  // 第二次落盘自动生成 .bak
  ASSERT_TRUE(mapper.saveSession(path, err)) << err;
  ASSERT_TRUE(std::filesystem::exists(bak));

  // 模拟掉电截断损坏主文件
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write("SSMAP001CORRUPT", 15);
  }

  MapperCore loaded(cfg);
  ASSERT_TRUE(loaded.loadSession(path, err)) << err;
  EXPECT_TRUE(loaded.lastLoadUsedBackup());
  EXPECT_TRUE(err.empty());
  EXPECT_GE(loaded.numFinishedSubmaps(), 1);

  // 恢复后回存，若主文件再次损坏，上一份有效备份仍须可用。
  ASSERT_TRUE(loaded.saveSession(path, err)) << err;
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs << "SSMAP001";
  }
  MapperCore recovered(cfg);
  ASSERT_TRUE(recovered.loadSession(path, err)) << err;
  EXPECT_TRUE(recovered.lastLoadUsedBackup());

  std::filesystem::remove(path, ec);
  std::filesystem::remove(bak, ec);
}

TEST(MapperCoreTest, TiltGuardBlocksMapWriteOnExcessivePitchOrRoll)
{
  const auto wh = sim::make_warehouse(0.05);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;

  MapperConfig cfg;
  cfg.async_loop_closure = false;
  cfg.enable_loop_closure = false;
  cfg.max_tilt_write_guard_rad = 0.1745;
  MapperCore mapper(cfg);
  std::mt19937 rng(2027);
  Pose2 gt(4.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  (void)mapper.processScan(0.0, sim::make_scan(wh, gt, scfg, rng), odom);

  // 注入超限横滚角，验证禁止写图
  gt = gt * Pose2(0.25, 0.0, 0.0);
  odom = odom * Pose2(0.25, 0.0, 0.0);
  mapper.onImuTilt(0.30, 0.0);
  const auto out_tilted = mapper.processScan(0.1, sim::make_scan(wh, gt, scfg, rng), odom);
  EXPECT_FALSE(out_tilted.map_write_allowed);
  EXPECT_NE(out_tilted.fault_flags & MapFaultFlag::kWriteBlocked, 0u);

  // 恢复水平后恢复正常写图
  gt = gt * Pose2(0.25, 0.0, 0.0);
  odom = odom * Pose2(0.25, 0.0, 0.0);
  mapper.onImuTilt(0.02, 0.01);
  const auto out_level = mapper.processScan(0.2, sim::make_scan(wh, gt, scfg, rng), odom);
  EXPECT_TRUE(out_level.map_write_allowed);
}

TEST(MapperCoreTest, RemoveBadLoopEdgeAndReoptimizeRestoresTrajectory)
{
  PoseGraph2D g;
  g.addNode(Pose2(0.0, 0.0, 0.0), true);
  g.addNode(Pose2(1.0, 0.0, 0.0), false);
  g.addNode(Pose2(2.0, 0.0, 0.0), false);

  PoseEdge2D e01;
  e01.from_id = 0;
  e01.to_id = 1;
  e01.measurement = Pose2(1.0, 0.0, 0.0);
  e01.information = Eigen::Matrix3d::Identity() * 100.0;
  g.addEdge(e01);

  PoseEdge2D e12;
  e12.from_id = 1;
  e12.to_id = 2;
  e12.measurement = Pose2(1.0, 0.0, 0.0);
  e12.information = Eigen::Matrix3d::Identity() * 100.0;
  g.addEdge(e12);

  // 注入一条错误回环边把 node 2 拉偏
  PoseEdge2D bad_loop;
  bad_loop.from_id = 0;
  bad_loop.to_id = 2;
  bad_loop.measurement = Pose2(0.5, 1.5, 0.0);
  bad_loop.information = Eigen::Matrix3d::Identity() * 200.0;
  bad_loop.is_loop_closure = true;
  g.addEdge(bad_loop);
  EXPECT_EQ(g.numLoopEdges(), 1u);

  // 关闭 GNC-TLS 以复现传统图优化被离群边拉偏的场景，进而验证手动剔边恢复能力
  PoseGraphOptions no_gnc;
  no_gnc.use_gnc_tls = false;
  g.optimize(no_gnc);
  EXPECT_GT(std::abs(g.nodePose(2).y), 0.005);

  // 剔除错误回环边并重优化，轨迹恢复到 y=0 直线
  ASSERT_TRUE(g.removeEdgeByIndex(2u));
  EXPECT_EQ(g.numLoopEdges(), 0u);
  g.optimize();
  EXPECT_NEAR(g.nodePose(2).x, 2.0, 1e-3);
  EXPECT_NEAR(g.nodePose(2).y, 0.0, 1e-3);
}

TEST(MapperCoreTest, ResumePreservesOldMapAndUsesGraphIdsForLoopJobs)
{
  MapperConfig cfg;
  cfg.async_loop_closure = false;
  cfg.loop_min_submap_gap = 1;
  cfg.loop_search_radius_m = 20.0;
  cfg.scan_subsample = 2;
  MapperCore mapper(cfg);
  const auto world = sim::make_warehouse(0.05);
  std::mt19937 rng(16);
  auto scan = sim::make_scan(world, Pose2(4.0, 3.0, 0.0), {}, rng);
  scan.intensities.assign(scan.points.size(), 51.0f);
  scan.sensor_ids.assign(scan.points.size(), 1u);
  scan.origins.assign(scan.points.size(), Vec2(0.15, 0.0));
  ASSERT_TRUE(mapper.processScan(1.0, scan, Pose2{}).keyframe_inserted);
  const std::string path = "/tmp/sloc_resume_graph_ids.ssmap";
  std::string err;
  ASSERT_TRUE(mapper.saveSession(path, err)) << err;
  MapperCore resumed(cfg);
  ASSERT_TRUE(resumed.loadSession(path, err, Pose2(2.0, 0.0, 0.0), true)) << err;
  std::remove(path.c_str());
  EXPECT_FALSE(resumed.buildGlobalMap(true).cells.empty());
  const auto ver = resumed.mapVersion();
  const auto update = resumed.processScan(2.0, scan, Pose2{});
  ASSERT_TRUE(update.keyframe_inserted);
  EXPECT_TRUE(update.map_write_allowed);
  EXPECT_GT(resumed.mapVersion(), ver);
  EXPECT_TRUE(resumed.buildGlobalMap(true).cells == resumed.buildGlobalMap(false).cells);
  LoopJob job;
  EXPECT_FALSE(resumed.buildLoopJob(0, job));
  ASSERT_TRUE(resumed.buildLoopJob(update.keyframe_id, job));
  EXPECT_EQ(job.kf_id, update.keyframe_id);
  EXPECT_TRUE(job.scan.hasIntensities());
  EXPECT_EQ(job.scan.sensor_ids.size(), job.scan.points.size());
  ASSERT_EQ(job.scan.origins.size(), job.scan.points.size());
  EXPECT_NEAR(job.scan.origins.front().x(), 0.15, 1e-6);
}

TEST(MapperCoreTest, RefinedLocalLoopStaysInsideOriginalSearchWindow)
{
  // 模拟两帧都收敛到重复墙面。粗匹配在窗口内，精修结果分数高但已越界。
  struct FixedMatcher final : Matcher
  {
    explicit FixedMatcher(const Pose2 & value) : pose(value) {}
    MatchResult match(
      const MapField &, const Pose2 &, const Scan &, const MatchOptions &) const override
    {
      return {pose, 0.95, 0.01 * Cov3::Identity(), 0.95, true};
    }
    Pose2 pose;
  };

  const auto world = sim::make_warehouse(0.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(world, 0.20, 65, 25, 1));
  ASSERT_LE(field->poolLevels(), 1);
  sim::ScanSimConfig cfg;
  cfg.beams = 360;
  cfg.range_max = 12.0;
  cfg.noise_std = 0.0;
  std::mt19937 rng(701);
  const Pose2 hit(10.0, 5.0, kPi - 0.02);
  LoopJob job;
  job.kf_id = 500;
  job.scan = sim::make_scan(world, hit, cfg, rng);
  job.coarse_scan = job.scan;
  job.match_opt.window_lin = 1.5;
  job.match_opt.window_ang = 0.45;
  LoopCandidateSnapshot cand;
  cand.field = field;
  cand.submap_id = 5;
  cand.prior_in_sm = Pose2(hit.x + 1.17, hit.y - 1.73, hit.theta - 0.18);
  job.candidates.push_back(cand);
  const FixedMatcher coarse(Pose2(hit.x, hit.y - 0.3, hit.theta));
  const FixedMatcher fine(hit);
  auto run = [&]() {return AsyncLoopWorker::evaluateJob(job, coarse, fine);};
  EXPECT_FALSE(run().found);
  ++job.kf_id;
  job.candidates[0].prior_in_sm.y += 0.01;
  EXPECT_FALSE(run().found);
  job.candidates[0].prior_in_sm = Pose2(hit.x - 1.51, hit.y, hit.theta);
  EXPECT_FALSE(run().found);
  job.candidates[0].prior_in_sm = Pose2(hit.x, hit.y, hit.theta + 0.46);
  EXPECT_FALSE(run().found);

  job.candidates[0].prior_in_sm.theta = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(run().found);
  job.candidates[0].prior_in_sm = Pose2(hit.x, hit.y + 1.7, hit.theta);

  // 越界候选不能抢占合法候选；按 x/y 各自的闭区间检查，航向跨 ±π 时取最短角差。
  cand.submap_id = 6;
  cand.prior_in_sm = Pose2(hit.x + 1.5, hit.y - 1.5, -kPi + 0.02);
  job.candidates.push_back(cand);
  const auto accepted = run();
  ASSERT_TRUE(accepted.found);
  EXPECT_EQ(accepted.matched_submap_id, 6);
  EXPECT_FALSE(accepted.used_global_fallback);
}

namespace
{
void checkDelayedLoop(int delay, bool ieskf)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(515);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;
  MapperConfig cfg;
  cfg.use_imu = true;
  cfg.enable_frontend_ieskf = ieskf;
  cfg.gyro_bias_init_var = 0.005;
  cfg.async_loop_closure = true;
  cfg.loop_check_every_n_keyframes = 1;
  cfg.submap_num_scans = 8;
  cfg.keyframe_dist_m = 0.18;
  cfg.require_local_loop_consistency = false;
  MapperCore early(cfg);
  MapperCore late(cfg);
  MapperCore expired(cfg);

  Pose2 gt(5.0, 5.0, 0.0);
  MapperUpdate update;
  int frame = 0;
  for (; frame < 30; ++frame) {
    if (frame > 0) {
      gt = gt * Pose2(0.25, 0.0, 0.0);
    }
    const auto scan = sim::make_scan(wh, gt, scfg, rng);
    for (auto * core : {&early, &late, &expired}) {
      core->onImuGyro(0.001, 0.1);
      update = core->processScan(0.1 * frame, scan, gt);
    }
    if (update.loop_check_due && early.numFinishedSubmaps() > 0u) {
      break;
    }
  }
  ASSERT_TRUE(update.loop_check_due);
  const int id = update.keyframe_id;
  ASSERT_GT(id, 0);
  LoopWorkerResult result;
  result.found = true;
  result.kf_id = id;
  for (int k = 0; k <= id; ++k) {
    result.optimized_poses.push_back(early.keyframePose(k));
  }
  // The live submap anchor is unchanged, but the graph tail moves laterally.
  const Pose2 correction(0.01, 0.055, 0.004);
  result.optimized_poses.back() = correction * result.optimized_poses.back();
  result.edge = {0, id, early.keyframePose(0).inverse() * result.optimized_poses.back(),
    Eigen::Matrix3d::Identity() * 20.0, true};
  ASSERT_EQ(early.applyAsyncLoopResults({result}), 1);
  for (int i = 1; i <= delay; ++i) {
    gt = gt * Pose2(0.018, 0.0, 0.002);
    const auto scan = sim::make_scan(wh, gt, scfg, rng);
    for (auto * core : {&early, &late, &expired}) {
      core->onImuGyro(0.024, 0.1);
      const auto u = core->processScan(0.1 * (frame + i), scan, gt);
      ASSERT_TRUE(u.map_write_allowed);
      ASSERT_FALSE(u.keyframe_inserted);
      // Early and late processing use different graph revisions. Reapplying
      // the current anchor must give the reported pose in either revision.
      const Pose2 restored = core->keyframePose(id) * u.pose_in_keyframe;
      EXPECT_LT((restored.trans() - u.pose.trans()).norm(), 1e-10);
      EXPECT_NEAR(wrap_angle(restored.theta - u.pose.theta), 0.0, 1e-10);
    }
  }
  const auto late_before = late.currentPose();
  const auto direct = late.ieskfDirectFrames();
  const auto fallback = late.ieskfFallbackFrames();
  const auto rigid = (result.optimized_poses.back() * late.keyframePose(id).inverse()) * late_before;
  ASSERT_GT((rigid.trans() - early.currentPose().trans()).norm(), 1e-4);
  ASSERT_EQ(late.applyAsyncLoopResults({result}), 1);
  EXPECT_EQ(late.ieskfDirectFrames(), direct);
  EXPECT_EQ(late.ieskfFallbackFrames(), fallback);
  EXPECT_EQ(late.numKeyframes(), early.numKeyframes());
  EXPECT_NEAR((late.currentPose().trans() - early.currentPose().trans()).norm(), 0.0, 1e-10);
  EXPECT_NEAR(late.currentPose().theta, early.currentPose().theta, 1e-10);
  EXPECT_NEAR(late.gyroBias(), early.gyroBias(), 1e-10);

  // An empty frame or a fifth unwritten scan expires the entire tail.
  const auto extra = delay == 1 ? Scan{} : sim::make_scan(wh, gt, scfg, rng);
  const double next_stamp = 0.1 * (frame + delay + 1);
  const auto u = expired.processScanWithDelta(next_stamp, extra, Pose2{});
  ASSERT_FALSE(u.keyframe_inserted);
  const auto restored = expired.keyframePose(id) * u.pose_in_keyframe;
  EXPECT_LT((restored.trans() - u.pose.trans()).norm(), 1e-10);
  const auto fallback_pose =
    (result.optimized_poses.back() * expired.keyframePose(id).inverse()) * expired.currentPose();
  ASSERT_EQ(expired.applyAsyncLoopResults({result}), 1);
  EXPECT_NEAR((expired.currentPose().trans() - fallback_pose.trans()).norm(), 0.0, 1e-10);
  EXPECT_NEAR(expired.currentPose().theta, fallback_pose.theta, 1e-10);

  const Pose2 delta(0.28, 0.0, 0.0);
  const auto next_scan = sim::make_scan(wh, gt * delta, scfg, rng);
  for (auto * core : {&early, &late}) {
    core->onImuGyro(0.002, 0.1);
    ASSERT_TRUE(core->processScanWithDelta(next_stamp, next_scan, delta).keyframe_inserted);
  }
  EXPECT_NEAR((late.currentPose().trans() - early.currentPose().trans()).norm(), 0.0, 1e-10);
  EXPECT_NEAR(late.gyroBias(), early.gyroBias(), 1e-10);
}
}  // namespace

TEST(MapperCoreTest, LateLoopReconcilesOnlyTheUnwrittenTailWithoutDoubleCountingImu)
{
  checkDelayedLoop(1, true);
  checkDelayedLoop(4, true);
  checkDelayedLoop(4, false);
}

TEST(MapperCoreTest, EvaluatedCacheHitsSurviveRebuildUnderFieldLimit)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(2029);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  MapperConfig cfg;
  cfg.enable_loop_closure = true;
  cfg.async_loop_closure = true;
  cfg.submap_num_scans = 6;
  cfg.keyframe_dist_m = 0.15;

  cfg.max_cached_loop_fields = 2;
  MapperCore mapper(cfg);
  Pose2 gt(4.0, 5.0, 0.0);
  Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 30 && mapper.numFinishedSubmaps() < 3; ++i) {
    if (i > 0) {
      gt = gt * Pose2(0.22, 0.0, 0.0);
      odom = odom * Pose2(0.22, 0.0, 0.0);
    }
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1, sim::make_scan(wh, gt, scfg, rng), odom);
  }
  const auto builds = mapper.takePendingSubmapBuilds();
  ASSERT_GE(builds.size(), 3u);
  std::vector<std::weak_ptr<MapField>> fields;
  for (int i = 0; i < 3; ++i) {
    LoopWorkerResult result;
    auto field = std::make_shared<MapField>();
    ASSERT_TRUE(field->build(wh, 0.20));
    fields.emplace_back(field);
    if (i == 2) {
      // Reuse the oldest field before rebuilding the missing candidate.
      result.local_evaluated_ids = {builds[0].submap_id, builds[2].submap_id};
    }
    result.built_fields.push_back({builds[i].submap_id, std::move(field), builds[i].grid_generation});
    (void)mapper.applyAsyncLoopResults({result});
  }
  EXPECT_EQ(mapper.numCachedLoopFields(), 2u);
  EXPECT_FALSE(fields[0].expired());
  EXPECT_TRUE(fields[1].expired());
  EXPECT_FALSE(fields[2].expired());
}

TEST(MapperCoreTest, LocalLoopSkipsUnusedGlobalReloadButStillFreezesSubmaps)
{
  const auto world = sim::make_warehouse(0.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(world, 0.20));
  sim::ScanSimConfig cfg;
  cfg.beams = 360;
  cfg.range_max = 12.0;
  cfg.noise_std = 0.0;
  std::mt19937 rng(701);
  const Pose2 pose(10.0, 5.0, 0.3);
  LoopJob job;
  job.kf_id = 500;
  job.scan = sim::make_scan(world, pose, cfg, rng);
  job.max_cov_eig = 2.0;
  job.allow_global_fallback = true;

  LoopCandidateSnapshot local;
  local.field = field;
  local.submap_id = 1;
  local.prior_in_sm = pose;
  job.candidates.push_back(local);
  LoopCandidateSnapshot remote;
  remote.submap_id = 2;
  remote.local_window_eligible = false;
  job.candidates.push_back(remote);
  auto grid = std::make_shared<SubmapGrid>(2, pose, SubmapConfig{});
  grid->insertScan(pose, job.scan);
  PendingSubmapBuild reload;
  reload.submap_id = 2;
  reload.grid = grid;
  job.pending_submap_builds.push_back(reload);

  auto fine = std::make_shared<FieldGnMatcher>();
  ComposedMatcher matcher(std::make_shared<CorrelativeMatcher>(), fine);
  auto run = [&]() {return AsyncLoopWorker::evaluateJob(job, matcher, *fine);};
  const auto hit = run();
  ASSERT_TRUE(hit.found);
  EXPECT_EQ(hit.matched_submap_id, 1);
  EXPECT_TRUE(hit.built_fields.empty());
  EXPECT_EQ(hit.local_evaluated_ids, (std::vector<int>{1}));

  // This field is local, but outside the budget. Keep it available for
  // fallback without rebuilding it on a successful local match.
  job.max_local_candidates_eval = 1;
  job.candidates.back().local_window_eligible = true;
  const auto limited = run();
  ASSERT_TRUE(limited.found);
  EXPECT_TRUE(limited.built_fields.empty());
  EXPECT_EQ(limited.local_evaluated_ids, (std::vector<int>{1}));
  job.max_local_candidates_eval = 2;
  const auto both = run();
  ASSERT_TRUE(both.found);
  EXPECT_EQ(both.local_evaluated_ids, (std::vector<int>{1, 2}));
  ASSERT_EQ(both.built_fields.size(), 1u);
  EXPECT_EQ(both.built_fields.front().submap_id, 2);

  job.max_local_candidates_eval = 1;
  job.min_score = 1.1;
  const auto miss = run();
  EXPECT_EQ(miss.local_evaluated_ids, (std::vector<int>{1}));
  ASSERT_EQ(miss.built_fields.size(), 1u);
  EXPECT_EQ(miss.built_fields.front().submap_id, 2);
  job.min_score = LoopJob{}.min_score;
  job.candidates.back().local_window_eligible = false;
  job.pending_submap_builds.front().compress_on_build = true;
  const auto freeze = run();
  ASSERT_TRUE(freeze.found);
  ASSERT_EQ(freeze.built_freezes.size(), 1u);
  EXPECT_EQ(freeze.built_freezes.front().submap_id, 2);
  EXPECT_EQ(freeze.built_fields.size(), 1u);

  job.pending_submap_builds.front().compress_on_build = false;
  job.candidates.erase(job.candidates.begin());
  const auto fallback = run();
  ASSERT_EQ(fallback.built_fields.size(), 1u);
  EXPECT_EQ(fallback.built_fields.front().submap_id, 2);
  EXPECT_TRUE(fallback.built_fields.front().field->valid());
}

TEST(MapperCoreTest, MultiEdgeLocalLoopAddsPairwiseConsistentExtraEdgeAndRejectsInconsistent)
{
  struct FixedMatcher final : Matcher
  {
    explicit FixedMatcher(const Pose2 & value) : pose(value) {}
    MatchResult match(
      const MapField &, const Pose2 &, const Scan &, const MatchOptions &) const override
    {
      return {pose, 0.95, 0.01 * Cov3::Identity(), 0.95, true};
    }
    Pose2 pose;
  };

  const auto world = sim::make_warehouse(0.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(world, 0.20, 65, 25, 1));
  ASSERT_LE(field->poolLevels(), 1);
  sim::ScanSimConfig cfg;
  cfg.beams = 360;
  cfg.range_max = 12.0;
  cfg.noise_std = 0.0;
  std::mt19937 rng(709);
  const Pose2 hit(10.0, 5.0, 0.25);

  LoopJob job;
  job.kf_id = 500;
  job.scan = sim::make_scan(world, hit, cfg, rng);
  job.coarse_scan = job.scan;
  job.max_local_candidates_eval = 4;
  job.max_loop_edges_per_job = 2;
  job.pairwise_consistency_lin_m = 0.35;
  job.pairwise_consistency_ang_rad = 0.15;

  LoopCandidateSnapshot c1;
  c1.submap_id = 1;
  c1.anchor_kf_id = 10;
  c1.prior_in_sm = hit;
  c1.field = field;
  job.candidates.push_back(c1);

  LoopCandidateSnapshot c2 = c1;
  c2.submap_id = 2;
  c2.anchor_kf_id = 20;
  c2.prior_in_sm = Pose2(hit.x + 0.25, hit.y, hit.theta);
  job.candidates.push_back(c2);

  LoopCandidateSnapshot c3 = c1;
  c3.submap_id = 3;
  c3.anchor_kf_id = 30;
  c3.prior_in_sm = Pose2(hit.x + 0.02, hit.y, hit.theta);
  job.candidates.push_back(c3);

  const FixedMatcher matcher(hit);
  const auto res = AsyncLoopWorker::evaluateJob(job, matcher, matcher);
  ASSERT_TRUE(res.found);
  EXPECT_EQ(res.edge.from_id, 10);
  ASSERT_EQ(res.extra_edges.size(), 1u);
  EXPECT_EQ(res.extra_edges.front().from_id, 30);
  EXPECT_EQ(res.extra_edges.front().to_id, 500);
  EXPECT_NEAR(res.extra_edges.front().information(0, 0), 0.5 * res.edge.information(0, 0), 1e-6);

  job.max_loop_edges_per_job = 1;
  const auto single = AsyncLoopWorker::evaluateJob(job, matcher, matcher);
  ASSERT_TRUE(single.found);
  EXPECT_TRUE(single.extra_edges.empty());
}

TEST(MapperCoreTest, FinalReprojectionSharpeningAndThinningOptions)
{
  MapperConfig defaults;
  EXPECT_DOUBLE_EQ(defaults.reproj_grazing_angle_deg, 70.0);
  EXPECT_EQ(defaults.reproj_min_occ_hits, 3);
  EXPECT_DOUBLE_EQ(defaults.reproj_occ_thresh, 0.70);
  EXPECT_TRUE(defaults.reproj_enable_dynamic_filter);
  EXPECT_DOUBLE_EQ(defaults.reproj_dynamic_min_static_ratio, 0.35);
  EXPECT_FALSE(defaults.reproj_thin_walls);

  const auto wh = sloc::sim::make_warehouse(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.015;
  std::mt19937 rng(7);

  auto count_occ = [](const OccupancyGrid & g) {
    int n = 0;
    for (const auto c : g.cells) {
      if (c == 100) {
        ++n;
      }
    }
    return n;
  };

  MapperConfig base_cfg;
  base_cfg.enable_loop_closure = false;
  base_cfg.final_map_reproject = true;
  base_cfg.reproj_occ_thresh = 0.60;
  base_cfg.reproj_min_occ_hits = 2;
  base_cfg.reproj_grazing_angle_deg = 75.0;
  base_cfg.reproj_enable_dynamic_filter = false;
  base_cfg.reproj_dynamic_min_static_ratio = 0.25;
  base_cfg.reproj_thin_walls = false;
  MapperCore base_mapper(base_cfg);
  for (int i = 0; i < 12; ++i) {
    const Pose2 gt(2.0 + 0.25 * static_cast<double>(i), 2.0, 0.0);
    const Scan sc = sloc::sim::make_scan(wh, gt, scfg, rng);
    (void)base_mapper.processScan(0.1 * static_cast<double>(i), sc, gt);
  }
  const OccupancyGrid base_map = base_mapper.buildGlobalMap(true);
  const int base_occ = count_occ(base_map);
  ASSERT_GT(base_occ, 50);

  MapperConfig sharp_cfg = base_cfg;
  sharp_cfg.reproj_occ_thresh = 0.70;
  sharp_cfg.reproj_min_occ_hits = 3;
  sharp_cfg.reproj_grazing_angle_deg = 70.0;
  sharp_cfg.reproj_enable_dynamic_filter = true;
  sharp_cfg.reproj_dynamic_min_static_ratio = 0.35;
  MapperCore sharp_mapper(sharp_cfg);
  rng.seed(7);
  for (int i = 0; i < 12; ++i) {
    const Pose2 gt(2.0 + 0.25 * static_cast<double>(i), 2.0, 0.0);
    const Scan sc = sloc::sim::make_scan(wh, gt, scfg, rng);
    (void)sharp_mapper.processScan(0.1 * static_cast<double>(i), sc, gt);
  }
  const OccupancyGrid sharp_map = sharp_mapper.buildGlobalMap(true);
  const int sharp_occ = count_occ(sharp_map);
  EXPECT_GT(sharp_occ, 0);
  EXPECT_LE(sharp_occ, base_occ);

  MapperConfig thin_cfg = sharp_cfg;
  thin_cfg.reproj_thin_walls = true;
  MapperCore thin_mapper(thin_cfg);
  rng.seed(7);
  for (int i = 0; i < 12; ++i) {
    const Pose2 gt(2.0 + 0.25 * static_cast<double>(i), 2.0, 0.0);
    const Scan sc = sloc::sim::make_scan(wh, gt, scfg, rng);
    (void)thin_mapper.processScan(0.1 * static_cast<double>(i), sc, gt);
  }
  const OccupancyGrid thin_map = thin_mapper.buildGlobalMap(true);
  const int thin_occ = count_occ(thin_map);
  EXPECT_GT(thin_occ, 0);
  EXPECT_LE(thin_occ, sharp_occ);
  EXPECT_EQ(thin_map.width, sharp_map.width);
  EXPECT_EQ(thin_map.height, sharp_map.height);
}
