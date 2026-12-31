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

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/mapper/mapper_pipeline.hpp"

using namespace sloc;  // NOLINT

namespace sloc {
struct MapperPipelineTestAccess {
  static MapperCore& core(MapperPipeline& pipeline) { return pipeline.core_; }
};
}  // namespace sloc

TEST(MapperPipelineTest, PartiallyInRangeWallApproachKeepsMapping)
{
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async);
    MapperPipelineConfig cfg;
    cfg.auto_record.enabled = false;
    cfg.enable_resource_governor = false;
    cfg.core.async_loop_closure = async;
    cfg.core.enable_frontend_ieskf = async;
    cfg.core.loop_min_submap_gap = 100;
    cfg.core.submap_num_scans = 8;
    cfg.core.keyframe_dist_m = 0.12;
    cfg.core.match_window_lin = 0.05;
    cfg.core.match_window_ang = 0.02;
    cfg.core.scan_subsample = 2;
    MapperPipeline pipeline(cfg);

    for (int i = 0; i < 74; ++i) {
      SCOPED_TRACE(i);
      const Pose2 odom{0.05 * i, 0.0, 0.0};
      Scan scan;
      for (int j = 0; j < 120; ++j) {
        scan.points.emplace_back(-20.0 - odom.x, 0.05 * j);
      }
      // Only the first eight points from this wall are within 15 m at startup.
      for (int j = 0; j < 30; ++j) {
        scan.points.emplace_back(14.975 - odom.x, 0.475 + 0.05 * j);
      }
      const auto update = pipeline.process_scan_with_odom(0.1 * i, scan, true, odom);
      if (i == 0) {
        ASSERT_TRUE(update.keyframe_inserted);
      } else {
        ASSERT_TRUE(update.match_accepted);
        EXPECT_TRUE(update.map_write_allowed);
        EXPECT_EQ(update.consecutive_match_failures, 0);
      }
    }
    ASSERT_TRUE(pipeline.wait_async_idle());
    const auto diag = pipeline.diagnostics();
    EXPECT_GT(diag.num_keyframes, 10u);
    EXPECT_GT(diag.num_finished_submaps, 0u);
    EXPECT_NEAR(diag.pose.x, 3.65, 0.2);
    if (async) {
      EXPECT_GT(diag.ieskf_direct_frames, 0u);
    }
  }
}

TEST(MapperPipelineTest, FinalizationCompressesDeformedFrozenSubmap)
{
  const auto dir = std::filesystem::temp_directory_path() /
    ("sloc_finalize_freeze_" +
     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(dir));
  enum class Finalizer { kWaitIdle, kSaveMap, kSaveBundle };
  for (const auto finalizer : {Finalizer::kWaitIdle, Finalizer::kSaveMap, Finalizer::kSaveBundle}) {
    SCOPED_TRACE(static_cast<int>(finalizer));
    MapperPipelineConfig cfg;
    cfg.auto_record.enabled = false;
    cfg.enable_resource_governor = false;
    cfg.core.async_loop_closure = true;
    cfg.core.final_map_reproject = false;
    cfg.core.loop_min_submap_gap = 100;
    cfg.core.require_local_loop_consistency = false;
    cfg.core.graph_opt.use_gnc_tls = false;
    cfg.core.submap_num_scans = 6;
    cfg.core.keyframe_dist_m = 0.10;
    cfg.core.match_window_lin = 0.05;
    cfg.core.match_window_ang = 0.02;
    cfg.core.submap.enable_dynamic_filter = true;
    cfg.core.submap.miss_prob = 0.49;
    cfg.core.submap.dynamic_carve_miss_min = 1;
    cfg.core.submap.dynamic_min_static_ratio = 0.70;
    MapperPipeline pipeline(cfg);

    const Vec2 ghost{-1.025, -0.975};
    for (int i = 0; i < 6; ++i) {
      SCOPED_TRACE(i);
      const Pose2 odom{0.0, 0.20 * i, 0.0};
      Scan scan;
      for (int j = 0; j < 31; ++j) {
        const double y = 0.025 + 0.05 * j - odom.y;
        scan.points.emplace_back(i == 5 ? 3.375 : 3.025, y);
        scan.points.emplace_back(-2.025, y);
      }
      if (i < 3) {
        scan.origins.resize(scan.points.size(), Vec2::Zero());
        scan.origins.emplace_back(0.0, ghost.y() - odom.y);
        scan.points.emplace_back(i == 0 ? ghost.x() : -1.825, ghost.y() - odom.y);
      }
      const auto update = pipeline.process_scan_with_odom(0.1 * i, scan, true, odom);
      ASSERT_TRUE(update.keyframe_inserted);
      ASSERT_EQ(update.num_finished_submaps, i == 5 ? 1 : 0);
    }

    auto& core = MapperPipelineTestAccess::core(pipeline);
    const auto before = core.captureGlobalMapSnapshot().slices.front();
    ASSERT_TRUE(before.immutable_grid);
    ASSERT_FALSE(before.immutable_grid->finished());
    ASSERT_GT(before.immutable_grid->probabilityAtWorld(ghost.x(), ghost.y()), 0.55);
    ASSERT_LT(before.immutable_grid->createCompressedCopy()->probabilityAtWorld(ghost.x(), ghost.y()),
              0.45);

    // Deliver a deferred loop at the freeze boundary. Finalization runs the
    // graph optimization, which bends the last scan within the frozen submap.
    const Pose2 corrected =
        Pose2{3.025, 0.775, 0.08} * Pose2{3.375, 0.775, 0.0}.inverse() * core.keyframePose(5);
    LoopWorkerResult result;
    result.found = true;
    result.kf_id = 5;
    result.edge = PoseEdge2D{4, 5, core.keyframePose(4).inverse() * corrected,
                            Eigen::Matrix3d::Identity() * 1e6, true};
    result.edge.multi_frame_confirmed = true;
    result.deferred_opt = true;
    ASSERT_EQ(core.applyAsyncLoopResults({result}), 1);
    ASSERT_EQ(core.numActiveSubmapRebuilds(), 0u);

    std::string err;
    const auto base = (dir / std::to_string(static_cast<int>(finalizer))).string();
    if (finalizer == Finalizer::kWaitIdle) {
      ASSERT_TRUE(pipeline.wait_async_idle());
    } else if (finalizer == Finalizer::kSaveMap) {
      ASSERT_TRUE(pipeline.finalize_and_save_map(base, err)) << err;
    } else {
      OccupancyGrid grid;
      Pose2 pose;
      ASSERT_TRUE(pipeline.save_bundle(base, grid, pose, true, err)) << err;
      MapperCore restored(cfg.core);
      ASSERT_TRUE(restored.loadSession(base + ".ssmap", err)) << err;
      const auto saved = restored.captureGlobalMapSnapshot().slices.front().immutable_grid;
      ASSERT_TRUE(saved);
      EXPECT_LT(saved->probabilityAtWorld(ghost.x(), ghost.y()), 0.45);
    }
    if (finalizer != Finalizer::kWaitIdle) {
      OccupancyGrid saved;
      ASSERT_TRUE(load_map_yaml(base + ".yaml", saved, err)) << err;
      const auto cell = saved.worldToGridIndex(ghost.x(), ghost.y());
      ASSERT_TRUE(saved.inside(cell.x(), cell.y()));
      EXPECT_LT(saved.cells[static_cast<std::size_t>(cell.y()) * saved.width + cell.x()], 65);
    }

    const auto after = core.captureGlobalMapSnapshot().slices.front();
    ASSERT_TRUE(after.immutable_grid);
    EXPECT_GE(after.grid_generation, before.grid_generation + 2);
    EXPECT_GT(core.numActiveSubmapRebuilds(), 0u);
    EXPECT_TRUE(after.immutable_grid->finished());
    EXPECT_LT(after.immutable_grid->probabilityAtWorld(ghost.x(), ghost.y()), 0.45);
    EXPECT_TRUE(core.takePendingSubmapBuilds().empty());
  }
  std::filesystem::remove_all(dir);
}

TEST(MapperPipelineTest, ImuFusionSurvivesHeavyRotationSlipAndConvergesBias)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/2, /*step_m=*/0.30);
  ASSERT_GT(traj.size(), 100u);

  std::mt19937 rng(777);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  MapperPipelineConfig pcfg;
  pcfg.core.use_imu = true;
  pcfg.core.imu_bias_alpha = 0.08;
  pcfg.core.submap_num_scans = 35;
  pcfg.core.keyframe_dist_m = 0.25;
  pcfg.core.keyframe_ang_rad = 0.15;
  pcfg.core.enable_loop_closure = true;
  pcfg.core.async_loop_closure = true;
  pcfg.core.loop_min_submap_gap = 2;
  pcfg.core.loop_search_radius_m = 8.0;
  pcfg.core.loop_check_every_n_keyframes = 3;

  MapperPipeline pipeline(pcfg);

  constexpr double kTrueBias = 0.06;  // rad/s 显著陀螺零偏
  constexpr double kDt = 0.10;        // 10 Hz 扫描

  Pose2 odom_pose{0.0, 0.0, 0.0};
  const Pose2 world_to_map0 = traj.front().inverse();

  for (std::size_t i = 0; i < traj.size(); ++i) {
    const double t = static_cast<double>(i) * kDt;
    if (i > 0) {
      const Pose2 gt_delta = traj[i - 1].inverse() * traj[i];
      // 注入 15% 重度轮式旋转打滑（无 IMU 时极易失锁）
      Pose2 noisy_odom = gt_delta;
      noisy_odom.x *= 1.02;
      noisy_odom.theta = wrap_angle(gt_delta.theta * 1.15);
      odom_pose = odom_pose * noisy_odom;

      // 模拟 50 Hz 陀螺采样（真角速度 + 零偏）
      const double true_wz = gt_delta.theta / kDt;
      for (int k = 1; k <= 5; ++k) {
        pipeline.push_imu_gyro(t - kDt + k * (kDt / 5.0), true_wz + kTrueBias);
      }
    } else {
      pipeline.push_imu_gyro(t, kTrueBias);
    }

    pipeline.push_odom(t, odom_pose);
    const Scan scan = sim::make_scan(gt_map, traj[i], scfg, rng);
    (void)pipeline.process_scan(t, scan);
  }

  ASSERT_TRUE(pipeline.wait_async_idle(10000));
  std::vector<Pose2> kf_opt;
  EXPECT_TRUE(pipeline.finalize_and_keyframe_poses(kf_opt, 10000));
  EXPECT_EQ(kf_opt.size(), pipeline.diagnostics().num_keyframes);
  EXPECT_LE(
    pipeline.diagnostics().num_global_loop_closures,
    pipeline.diagnostics().num_loop_closures);
  const auto diag = pipeline.diagnostics();

  // 在线陀螺零偏应收敛到真值 0.06 rad/s 附近
  EXPECT_NEAR(diag.gyro_bias, kTrueBias, 0.015);
  EXPECT_GE(diag.num_finished_submaps, 2u);
  EXPECT_GT(diag.worker_completed, 0u);
  EXPECT_GE(diag.num_loop_closures, 1u);

  // 验证终态位姿相对真值误差有界
  const Pose2 gt_end = world_to_map0 * traj.back();
  const double end_err = std::hypot(diag.pose.x - gt_end.x, diag.pose.y - gt_end.y);
  EXPECT_LT(end_err, 0.35);
}

TEST(MapperPipelineTest, ConcurrentOdomImuScanAndDiagnosticsAreThreadSafe)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/2, /*step_m=*/0.35);
  ASSERT_GT(traj.size(), 80u);

  std::mt19937 rng(999);
  sim::ScanSimConfig scfg;
  scfg.beams = 240;
  scfg.range_max = 12.0;

  std::vector<Scan> scans;
  scans.reserve(traj.size());
  for (const auto & p : traj) {
    scans.push_back(sim::make_scan(gt_map, p, scfg, rng));
  }

  MapperPipelineConfig pcfg;
  pcfg.core.use_imu = false;
  pcfg.core.submap_num_scans = 30;
  pcfg.core.enable_loop_closure = true;
  pcfg.core.async_loop_closure = true;
  pcfg.core.loop_min_submap_gap = 2;
  pcfg.core.loop_search_radius_m = 8.0;
  pcfg.core.loop_check_every_n_keyframes = 3;

  MapperPipeline pipeline(pcfg);
  std::atomic<bool> done{false};

  // 并发线程 1：高频读取位姿、TF 与诊断快照（专为 TSan 数据竞争压力测试）
  std::thread reader_thread([&]() {
      while (!done.load(std::memory_order_acquire)) {
        const auto p = pipeline.pose();
        const auto tf = pipeline.map_to_odom();
        const auto bg = pipeline.gyro_bias();
        const auto d = pipeline.diagnostics();
        EXPECT_TRUE(std::isfinite(p.x));
        EXPECT_TRUE(std::isfinite(tf.x));
        EXPECT_TRUE(std::isfinite(bg));
        EXPECT_GE(d.num_keyframes, 0u);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    });

  // 并发线程 2：异步高频推送 IMU 数据（保持 TSan 并发写入压力且角速度与轨迹一致）
  std::atomic<double> cur_wz{0.0};
  std::thread imu_thread([&]() {
      double t = 0.0;
      while (!done.load(std::memory_order_acquire)) {
        pipeline.push_imu_gyro(t, cur_wz.load(std::memory_order_relaxed) + 0.02);
        t += 0.02;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });

  // 主线程：推送 Odom 并驱动扫描建图（同时后台 AsyncLoopWorker 持续运行）
  Pose2 odom_pose{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < traj.size(); ++i) {
    const double t = static_cast<double>(i) * 0.1;
    if (i > 0) {
      const Pose2 d = traj[i - 1].inverse() * traj[i];
      cur_wz.store(d.theta / 0.1, std::memory_order_relaxed);
      odom_pose = odom_pose * d;
    }
    pipeline.push_odom(t, odom_pose, 0.3, 0.0, 0.0);
    (void)pipeline.process_scan(t, scans[i]);
  }

  done.store(true, std::memory_order_release);
  reader_thread.join();
  imu_thread.join();

  ASSERT_TRUE(pipeline.wait_async_idle(10000));
  const auto diag = pipeline.diagnostics();
  EXPECT_GT(diag.num_keyframes, 40u);
  EXPECT_GT(diag.worker_completed, 0u);

  const auto out_base = (std::filesystem::temp_directory_path() / "sloc_mapper_pipe_tsan").string();
  std::string err;
  ASSERT_TRUE(pipeline.finalize_and_save_map(out_base, err)) << err;

  OccupancyGrid loaded;
  ASSERT_TRUE(load_map_yaml(out_base + ".yaml", loaded, err)) << err;
  EXPECT_GT(loaded.width, 50);
  EXPECT_GT(loaded.height, 50);

  std::error_code ec;
  std::filesystem::remove(out_base + ".yaml", ec);
  std::filesystem::remove(out_base + ".pgm", ec);
}

TEST(MapperPipelineTest, ResetInvalidatesInFlightAsyncJobs)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/1, /*step_m=*/0.35);

  std::mt19937 rng(321);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;

  MapperPipelineConfig pcfg;
  pcfg.core.submap_num_scans = 15;
  pcfg.core.async_loop_closure = true;
  pcfg.core.loop_check_every_n_keyframes = 2;

  MapperPipeline pipeline(pcfg);
  Pose2 odom_pose{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < std::min<std::size_t>(traj.size(), 50); ++i) {
    const double t = static_cast<double>(i) * 0.1;
    if (i > 0) {
      odom_pose = odom_pose * (traj[i - 1].inverse() * traj[i]);
    }
    pipeline.push_odom(t, odom_pose);
    (void)pipeline.process_scan(t, sim::make_scan(gt_map, traj[i], scfg, rng));
  }

  // 在后台可能仍在跑闭环任务时执行 reset()，旧会话结果不得污染新会话
  pipeline.reset();
  ASSERT_TRUE(pipeline.wait_async_idle(5000));
  const auto d = pipeline.diagnostics();
  EXPECT_EQ(d.num_keyframes, 0u);
  EXPECT_EQ(d.num_loop_closures, 0u);
  EXPECT_EQ(d.num_finished_submaps, 0u);
}

TEST(MapperPipelineTest, AsyncGlobalLoopFallbackRecoversLargeDrift)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/1, /*step_m=*/0.35);
  ASSERT_GT(traj.size(), 90u);

  std::mt19937 rng(5678);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  std::vector<Pose2> world_poses = traj;
  for (std::size_t i = 0; i < 12; ++i) {
    world_poses.push_back(traj[i]);
  }

  MapperPipelineConfig pcfg;
  pcfg.core.submap_num_scans = 24;
  pcfg.core.keyframe_dist_m = 0.25;
  pcfg.core.enable_loop_closure = true;
  pcfg.core.async_loop_closure = true;
  pcfg.core.loop_min_submap_gap = 2;
  pcfg.core.loop_search_radius_m = 3.0;
  pcfg.core.loop_window_lin = 1.2;
  pcfg.core.loop_window_ang = 0.35;
  pcfg.core.loop_check_every_n_keyframes = 2;
  pcfg.core.enable_global_loop_fallback = true;
  pcfg.core.global_loop_search_radius_m = 25.0;
  pcfg.core.global_loop_every_n_checks = 1;
  pcfg.core.global_loop_max_time_ms = 1500.0;
  pcfg.core.global_loop_max_candidates = 4;

  MapperPipeline pipeline(pcfg);
  const std::size_t jump_idx = traj.size() - 8;
  Pose2 odom{0.0, 0.0, 0.0};

  for (std::size_t i = 0; i < world_poses.size(); ++i) {
    const double t = static_cast<double>(i) * 0.1;
    if (i > 0) {
      Pose2 d = world_poses[i - 1].inverse() * world_poses[i];
      if (i == jump_idx) {
        d = Pose2{4.2, -2.8, 0.87};
      }
      odom = odom * d;
    }
    pipeline.push_odom(t, odom);
    (void)pipeline.process_scan(t, sim::make_scan(gt_map, world_poses[i], scfg, rng));
    if (i >= jump_idx) {
      (void)pipeline.wait_async_idle(10000);
    }
  }

  ASSERT_TRUE(pipeline.wait_async_idle(10000));
  const auto global_map = pipeline.build_global_map();
  EXPECT_GT(global_map.width, 0);
  const auto diag = pipeline.diagnostics();
  EXPECT_GE(diag.worker_global_found, 1u);
  EXPECT_GE(diag.num_loop_closures, 1u);
  EXPECT_GT(diag.match_cpu_ms, 0.0);
  EXPECT_GT(diag.loop_cpu_ms, 0.0);
  EXPECT_GT(diag.mapbuild_cpu_ms, 0.0);
}

TEST(MapperPipelineTest, SaveMapPreservesRelativePoseAfterLastKeyframe)
{
  const auto gt_map = sim::make_warehouse(0.05);
  std::mt19937 rng(4242);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;

  MapperPipelineConfig pcfg;
  pcfg.core.keyframe_dist_m = 0.50;
  pcfg.core.keyframe_ang_rad = 0.50;
  pcfg.core.enable_loop_closure = false;
  pcfg.core.async_loop_closure = false;

  MapperPipeline pipeline(pcfg);
  const Pose2 p0(5.0, 5.0, 0.0);
  const Pose2 p1(5.60, 5.0, 0.0);
  const Pose2 p2(5.72, 5.0, 0.0);

  pipeline.push_odom(0.0, Pose2(0.0, 0.0, 0.0));
  auto u0 = pipeline.process_scan(0.0, sim::make_scan(gt_map, p0, scfg, rng));
  ASSERT_TRUE(u0.keyframe_inserted);

  pipeline.push_odom(0.5, Pose2(0.60, 0.0, 0.0));
  auto u1 = pipeline.process_scan(0.5, sim::make_scan(gt_map, p1, scfg, rng));
  ASSERT_TRUE(u1.keyframe_inserted);

  // 未触发新关键帧的增量移动
  pipeline.push_odom(0.6, Pose2(0.72, 0.0, 0.0));
  auto u2 = pipeline.process_scan(0.6, sim::make_scan(gt_map, p2, scfg, rng));
  ASSERT_FALSE(u2.keyframe_inserted);
  const Pose2 pose_before_save = pipeline.pose();
  const Pose2 tf_before_save = pipeline.map_to_odom();

  const auto out_base = (std::filesystem::temp_directory_path() / "sloc_save_no_jump").string();
  std::string err;
  bool async_idle = false;
  ASSERT_TRUE(pipeline.finalize_and_save_map(out_base, err, 2000, &async_idle)) << err;
  EXPECT_TRUE(async_idle);

  const Pose2 pose_after_save = pipeline.pose();
  const Pose2 tf_after_save = pipeline.map_to_odom();
  EXPECT_NEAR(pose_after_save.x, pose_before_save.x, 1e-4);
  EXPECT_NEAR(pose_after_save.y, pose_before_save.y, 1e-4);
  EXPECT_NEAR(pose_after_save.theta, pose_before_save.theta, 1e-4);
  EXPECT_NEAR(tf_after_save.x, tf_before_save.x, 1e-4);
  EXPECT_NEAR(tf_after_save.y, tf_before_save.y, 1e-4);

  std::error_code ec;
  std::filesystem::remove(out_base + ".yaml", ec);
  std::filesystem::remove(out_base + ".pgm", ec);
}


TEST(MapperPipelineTest, ConcurrentMapBuildSnapshotAndTfDeskewConsistency)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/1, /*step_m=*/0.35);
  ASSERT_GT(traj.size(), 40u);

  std::mt19937 rng(777);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;

  MapperPipelineConfig pcfg;
  pcfg.core.submap_num_scans = 18;
  pcfg.core.async_loop_closure = true;

  MapperPipeline pipe_buf(pcfg);
  MapperPipeline pipe_tf(pcfg);

  std::atomic<bool> stop{false};
  std::atomic<int> map_builds{0};
  std::thread map_pub_thr([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        const auto g = pipe_buf.build_global_map();
        if (g.width > 0) {
          map_builds.fetch_add(1, std::memory_order_relaxed);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });

  Pose2 odom{0.0, 0.0, 0.0};
  const std::size_t n_frames = std::min<std::size_t>(traj.size(), 45);
  for (std::size_t i = 0; i < n_frames; ++i) {
    const double t = static_cast<double>(i) * 0.1;
    if (i > 0) {
      odom = odom * (traj[i - 1].inverse() * traj[i]);
    }
    Scan scan = sim::make_scan(gt_map, traj[i], scfg, rng);
    scan.origins.assign(scan.points.size(), sloc::Vec2(0.20, 0.05));
    std::vector<double> rel_times(scan.points.size());
    for (std::size_t k = 0; k < rel_times.size(); ++k) {
      rel_times[k] = static_cast<double>(k) * (0.08 / static_cast<double>(rel_times.size()));
    }

    pipe_buf.push_odom(t, odom);
    (void)pipe_buf.process_scan(t, scan, rel_times);
    (void)pipe_tf.process_scan_with_odom(t, scan, true, odom, rel_times);
  }

  stop.store(true, std::memory_order_release);
  map_pub_thr.join();

  ASSERT_TRUE(pipe_buf.wait_async_idle(5000));
  ASSERT_TRUE(pipe_tf.wait_async_idle(5000));
  EXPECT_GT(map_builds.load(), 0);

  // 版本未变化时重复 build_global_map 命中缓存且结果一致
  const auto g1 = pipe_buf.build_global_map();
  const auto g2 = pipe_buf.build_global_map();
  ASSERT_GT(g1.width, 0);
  EXPECT_EQ(g1.width, g2.width);
  EXPECT_EQ(g1.height, g2.height);
  EXPECT_EQ(g1.cells, g2.cells);

  // TF 路径与 Odom 缓冲路径统一去畸变与射线原点后最终位姿一致
  const Pose2 p_buf = pipe_buf.pose();
  const Pose2 p_tf = pipe_tf.pose();
  EXPECT_LT(std::hypot(p_buf.x - p_tf.x, p_buf.y - p_tf.y), 0.10);
  EXPECT_LT(std::abs(sloc::wrap_angle(p_buf.theta - p_tf.theta)), 0.08);
}


TEST(MapperPipelineTest, SaveBundleExportsReloadableGridAndSessionAtCurrentPose)
{
  MapperPipelineConfig cfg;
  cfg.auto_record.enabled = false;
  cfg.core.enable_loop_closure = false;
  cfg.core.final_map_reproject = true;
  MapperPipeline pipe(cfg);
  const auto dir = std::filesystem::temp_directory_path() /
    ("sloc_bundle_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(dir));
  OccupancyGrid grid;
  Pose2 pose;
  std::string err;
  EXPECT_FALSE(pipe.save_bundle((dir / "empty").string(), grid, pose, true, err));
  EXPECT_FALSE(err.empty());

  const auto world = sim::make_warehouse(0.05);
  std::mt19937 rng(4242);
  sim::ScanSimConfig scan;
  scan.beams = 360;
  scan.range_max = 12.0;
  for (bool finalizing : {false, true}) {
    const int start = finalizing ? 6 : 0;
    for (int i = start; i < start + 6; ++i) {
      const Pose2 robot(5.0 + i * .2, 5.0, 0.0);
      pipe.process_scan_with_odom(
        .1 * i, sim::make_scan(world, robot, scan, rng), true, Pose2(i * .2, 0.0, 0.0));
    }
    const auto base = (dir / (finalizing ? "final" : "checkpoint")).string();
    ASSERT_TRUE(pipe.save_bundle(base, grid, pose, finalizing, err)) << err;
    EXPECT_DOUBLE_EQ(pose.x, pipe.pose().x);
    EXPECT_DOUBLE_EQ(pose.y, pipe.pose().y);
    EXPECT_DOUBLE_EQ(pose.theta, pipe.pose().theta);
    OccupancyGrid disk;
    ASSERT_TRUE(load_map_yaml(base + ".yaml", disk, err)) << err;
    EXPECT_EQ(disk.width, grid.width);
    EXPECT_EQ(disk.height, grid.height);
    ASSERT_EQ(disk.cells.size(), grid.cells.size());
    bool has_wall = false;
    for (std::size_t i = 0; i < grid.cells.size(); ++i) {
      ASSERT_EQ(disk.cells[i], grid.cells[i] > 65 ? 100 : (grid.cells[i] < 0 ? -1 : 0));
      has_wall |= disk.cells[i] == 100;
    }
    EXPECT_TRUE(has_wall);
    MapperPipeline restored(cfg);
    ASSERT_TRUE(restored.load_session(base + ".ssmap", err)) << err;
    EXPECT_FALSE(restored.build_global_map().cells.empty());
  }
  std::filesystem::remove_all(dir);
}

TEST(MapperPipelineTest, SaveAndLoadSessionRoundtripReportsAsyncIdle)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/1, /*step_m=*/0.35);
  std::mt19937 rng(606);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;

  MapperPipelineConfig pcfg;
  pcfg.core.submap_num_scans = 10;
  pcfg.core.async_loop_closure = true;

  MapperPipeline pipe1(pcfg);
  Pose2 odom{0.0, 0.0, 0.0};
  const std::size_t n = std::min<std::size_t>(traj.size(), 25);
  for (std::size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) * 0.1;
    if (i > 0) {
      odom = odom * (traj[i - 1].inverse() * traj[i]);
    }
    pipe1.push_odom(t, odom);
    (void)pipe1.process_scan(t, sim::make_scan(gt_map, traj[i], scfg, rng));
  }

  const auto ssmap_path =
    (std::filesystem::temp_directory_path() / "sloc_pipe_session_roundtrip.ssmap").string();
  std::string err;
  bool async_idle = false;
  ASSERT_TRUE(pipe1.save_session(ssmap_path, err, 5000, &async_idle)) << err;
  EXPECT_TRUE(async_idle);

  MapperPipeline pipe2(pcfg);
  ASSERT_TRUE(pipe2.load_session(ssmap_path, err)) << err;
  const auto d2 = pipe2.diagnostics();
  EXPECT_GE(d2.num_finished_submaps, 1u);

  // 历史节点未携带原始扫描；续建轨迹须从本次会话的首个图节点开始。
  const auto initial = pipe2.build_global_map();
  ASSERT_FALSE(initial.cells.empty());
  const auto first = pipe2.process_scan_with_odom(
    20.0, sim::make_scan(gt_map, traj[n - 1u], scfg, rng), true, Pose2{});
  ASSERT_TRUE(first.keyframe_inserted);
  ASSERT_GT(first.keyframe_id, 0);
  ASSERT_GT(first.pose.trans().norm(), 1.0);
  std::vector<Pose2> poses;
  ASSERT_TRUE(pipe2.finalize_and_keyframe_poses(poses, 5000));
  ASSERT_EQ(poses.size(), 1u);
  EXPECT_NEAR((poses.front().trans() - first.pose.trans()).norm(), 0.0, 1e-6);
  EXPECT_NEAR(wrap_angle(poses.front().theta - first.pose.theta), 0.0, 1e-6);

  std::error_code ec;
  std::filesystem::remove(ssmap_path, ec);
}

TEST(MapperPipelineTest, AsyncSubmapBuildHonorsLoopMapResolutionDecoupling)
{
  const auto gt_map = sim::make_warehouse(0.025);
  std::mt19937 rng(707);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 10.0;

  sloc::SubmapConfig sm_cfg;
  sm_cfg.resolution = 0.025;
  auto sm = std::make_shared<sloc::SubmapGrid>(1, Pose2{0.0, 0.0, 0.0}, sm_cfg);
  sm->insertScan(Pose2{0.0, 0.0, 0.0}, sim::make_scan(gt_map, Pose2{5.0, 5.0, 0.0}, scfg, rng));
  sm->compressOnFreeze();

  sloc::AsyncLoopWorker worker;
  sloc::PendingSubmapBuild pb;
  pb.submap_id = 1;
  pb.grid = sm;
  pb.sigma_m = 0.20;
  pb.target_res = 0.05;
  worker.enqueue_submap_build(std::move(pb));
  ASSERT_TRUE(worker.wait_idle(5000));

  const auto results = worker.drain_results();
  ASSERT_EQ(results.size(), 1u);
  ASSERT_EQ(results[0].built_fields.size(), 1u);
  ASSERT_NE(results[0].built_fields[0].field, nullptr);
  EXPECT_NEAR(results[0].built_fields[0].field->grid().resolution, 0.05, 1e-6);
}

TEST(MapperPipelineTest, SameScanLoopPrecedesFreezeAndFreezesKeepFifoOrder)
{
  sloc::AsyncLoopWorker worker;
  sloc::LoopJob job;
  job.kf_id = 37;
  const auto world = sim::make_warehouse(0.05);
  std::mt19937 rng(2026);
  const Pose2 pose(5.0, 5.0, 0.);
  job.scan = sim::make_scan(world, pose, sim::ScanSimConfig{}, rng);
  auto field = std::make_shared<sloc::MapField>();
  ASSERT_TRUE(field->build(world, 0.2));
  sloc::LoopCandidateSnapshot cand;
  cand.field = field;
  cand.submap_id = 2;
  cand.prior_in_sm = pose;
  job.max_cov_eig = 2.;
  job.candidates.push_back(cand);
  std::vector<sloc::PendingSubmapBuild> builds;
  for (int id : {5, 6}) {
    auto grid = std::make_shared<sloc::SubmapGrid>(id, pose, sloc::SubmapConfig{});
    grid->insertScan(pose, job.scan);
    sloc::PendingSubmapBuild pb;
    pb.submap_id = id;
    pb.grid = grid;
    pb.compress_on_build = true;
    builds.push_back(std::move(pb));
  }
  const auto id = worker.submit(std::move(job), std::move(builds));
  ASSERT_TRUE(worker.wait_idle(5000));
  const auto results = worker.drain_results();
  ASSERT_EQ(results.size(), 3u);
  EXPECT_EQ(results.front().request_id, id);
  EXPECT_EQ(results.front().kf_id, 37);
  EXPECT_TRUE(results.front().found);
  EXPECT_EQ(results.front().local_evaluated_ids, (std::vector<int>{2}));
  for (std::size_t i = 1; i < results.size(); ++i) {
    ASSERT_EQ(results[i].built_freezes.size(), 1u);
    EXPECT_EQ(results[i].built_freezes.front().submap_id, 4 + static_cast<int>(i));
  }
}

TEST(MapperPipelineTest, ContinuousTimeSe2SplineDeskewsLowRateFastTurnAndEstimatesTimeOffset)
{
  // 验证 2D SE(2) 均匀三次 B-Spline 局部滑窗前端：
  // 模拟低频 10Hz 机械雷达（单圈 100ms）在 0.8 m/s 前进 + 2.0 rad/s 急转弯 + +20ms 时钟偏移下，
  // 闭环 B 样条精修能显著消除急转畸变、恢复扫描基准位姿并在线收敛时间偏移
  const auto wh = sim::make_warehouse(0.05);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;
  std::mt19937 rng(777);

  SubmapConfig sc;
  sc.resolution = 0.05;
  SubmapGrid sm(0, Pose2(6.0, 5.0, 0.0), sc);
  for (int k = 0; k < 5; ++k) {
    const Pose2 pk(5.6 + 0.2 * k, 5.0, 0.0);
    sm.insertScan(pk, sim::make_scan(wh, pk, scfg, rng));
  }

  // 真实轨迹：t ∈ [10.0, 10.1]，vx = 0.8 m/s，角速度 wz = 2.0 rad/s，真实 LiDAR 时延 t_L = +0.020 s
  const double scan_t0 = 10.0;
  const double true_tl = 0.020;
  const double vx_true = 0.8;
  const double wz_true = 2.0;
  const Pose2 gt_at_ref(6.0, 5.0, 0.20);
  auto true_pose_at = [&](double t) {
      const double dt = t - (scan_t0 + true_tl);
      const double th = gt_at_ref.theta + wz_true * dt;
      return Pose2(
        gt_at_ref.x + vx_true * dt * std::cos(gt_at_ref.theta),
        gt_at_ref.y + vx_true * dt * std::sin(gt_at_ref.theta),
        wrap_angle(th));
    };

  // 生成带真实运动畸变的 10Hz 低频逐束扫描
  Scan raw_distorted;
  std::vector<double> rel_t;
  raw_distorted.points.reserve(180u);
  rel_t.reserve(180u);
  for (int i = 0; i < 180; ++i) {
    const double dt_i = 0.10 * static_cast<double>(i) / 180.0;
    const Pose2 pi = true_pose_at(scan_t0 + true_tl + dt_i);
    const Scan full_i = sim::make_scan(wh, pi, scfg, rng);
    if (static_cast<std::size_t>(i) < full_i.points.size()) {
      raw_distorted.points.push_back(full_i.points[static_cast<std::size_t>(i)]);
      rel_t.push_back(dt_i);
    }
  }

  std::vector<ImuGyroSample> imu;
  for (int k = -10; k <= 40; ++k) {
    imu.push_back({scan_t0 + 0.005 * static_cast<double>(k), wz_true});
  }

  // 故意给带噪声初值（位置偏 5cm、航向偏 0.04 rad、角速度先验偏低一半）
  const Pose2 noisy_prior(gt_at_ref.x + 0.05, gt_at_ref.y - 0.04, gt_at_ref.theta - 0.04);
  ContinuousTimeConfig ct_cfg;
  ct_cfg.knot_dt_s = 0.05;
  ct_cfg.estimate_time_offset = true;
  ContinuousTimeSe2Spline spline(ct_cfg);
  const ContinuousTimeResult ct = spline.optimizeScan(
    sm, scan_t0, raw_distorted, rel_t, noisy_prior,
    vx_true, 0.0, 1.0, 0.0, imu, 0.0);

  ASSERT_TRUE(ct.valid);
  EXPECT_EQ(ct.deskewed_scan.points.size(), raw_distorted.points.size());
  EXPECT_NEAR(ct.pose_at_scan.x, gt_at_ref.x, 0.04);
  EXPECT_NEAR(ct.pose_at_scan.y, gt_at_ref.y, 0.04);
  EXPECT_NEAR(wrap_angle(ct.pose_at_scan.theta - gt_at_ref.theta), 0.0, 0.03);
  // 时间偏移应朝真实 +0.020 s 方向收敛
  EXPECT_GT(ct.estimated_time_offset_s, 0.002);

  // 验证开关在 MapperPipeline 中可按配置开启/关闭且稳定运行
  MapperPipelineConfig pcfg;
  pcfg.core.use_continuous_time_frontend = true;
  pcfg.core.use_imu = true;
  pcfg.core.async_loop_closure = false;
  MapperPipeline pipe(pcfg);
  for (const auto & s_imu : imu) {
    pipe.push_imu_gyro(s_imu.stamp_s, s_imu.wz);
  }
  const Scan init_scan = sim::make_scan(wh, Pose2(6.0, 5.0, 0.0), scfg, rng);
  pipe.process_scan_with_odom(9.9, init_scan, true, Pose2(0.0, 0.0, 0.0));
  const auto upd = pipe.process_scan_with_odom(
    scan_t0, raw_distorted, true, Pose2(0.08, 0.0, 0.20), rel_t);
  EXPECT_TRUE(std::isfinite(upd.pose.x));
  EXPECT_TRUE(std::isfinite(upd.pose.y));
}

TEST(MapperPipelineTest, IntensityLoopIndexGeneratesSe2PoseHintAndBypassObsStats)
{
  SubmapConfig sc;
  sc.resolution = 0.05;
  sc.use_intensity_layer = true;
  auto sm0 = std::make_shared<SubmapGrid>(0, Pose2(0.0, 0.0, 0.0), sc);
  auto sm1 = std::make_shared<SubmapGrid>(1, Pose2(0.0, 0.0, 0.0), sc);

  auto wall_i = [](double s) -> float {
      return static_cast<float>(
        35.0 + 35.0 * std::sin(1.2 * s) + 25.0 * std::cos(2.7 * s + 0.3) +
        ((s > 1.5 && s < 2.2) ? 45.0 : 0.0) +
        ((s > 4.0 && s < 4.5) ? 50.0 : 0.0));
    };

  const Pose2 T_0_1(1.5, -0.8, 1.57079632679);
  const Pose2 T_1_0 = T_0_1.inverse();
  auto build_room_scan = [&](const Pose2 & pose_in_0, double gain, double bias) {
      Scan out;
      for (int i = 0; i <= 100; ++i) {
        const double x0 = 0.06 * static_cast<double>(i);
        const Vec2 p_top_0(x0, 2.5);
        const Pose2 inv0 = pose_in_0.inverse();
        const double ci = std::cos(inv0.theta), si = std::sin(inv0.theta);
        out.points.emplace_back(
          inv0.x + ci * p_top_0.x() - si * p_top_0.y(),
          inv0.y + si * p_top_0.x() + ci * p_top_0.y());
        out.intensities.push_back(static_cast<float>(gain * wall_i(x0) + bias));
      }
      for (int j = 0; j <= 80; ++j) {
        const double y0 = -1.5 + 0.05 * static_cast<double>(j);
        const Vec2 p_right_0(6.0, y0);
        const Pose2 inv0 = pose_in_0.inverse();
        const double ci = std::cos(inv0.theta), si = std::sin(inv0.theta);
        out.points.emplace_back(
          inv0.x + ci * p_right_0.x() - si * p_right_0.y(),
          inv0.y + si * p_right_0.x() + ci * p_right_0.y());
        out.intensities.push_back(static_cast<float>(gain * wall_i(y0 + 3.0) + bias));
      }
      return out;
    };

  for (int k = 0; k < 4; ++k) {
    const Pose2 p0(1.0 + 0.6 * k, 0.5, 0.0);
    sm0->insertScan(p0, build_room_scan(p0, 1.0, 0.0));
    const Pose2 p1 = T_1_0 * p0;
    sm1->insertScan(p1, build_room_scan(p0, 1.15, 8.0));
  }

  AsyncLoopWorker worker;
  PendingSubmapBuild pb;
  pb.submap_id = 0;
  pb.grid = sm0;
  pb.sigma_m = 0.20;
  pb.target_res = 0.05;
  pb.build_intensity_features = true;
  worker.enqueue_submap_build(std::move(pb));
  ASSERT_TRUE(worker.wait_idle(5000));
  const auto res_list = worker.drain_results();
  ASSERT_EQ(res_list.size(), 1u);
  ASSERT_EQ(res_list[0].built_intensity_features.size(), 1u);
  ASSERT_GE(res_list[0].built_intensity_features[0].keypoints.size(), 4u);

  IntensityLoopIndex idx;
  idx.addFeatures(res_list[0].built_intensity_features[0]);
  const auto q_feats = IntensityLoopIndex::extract(1, *sm1);
  ASSERT_GE(q_feats.keypoints.size(), 4u);
  const auto matches = idx.query(q_feats, 0, 3);
  ASSERT_FALSE(matches.empty());
  EXPECT_EQ(matches[0].submap_id, 0);
  EXPECT_NEAR(matches[0].T_target_query.x, T_0_1.x, 0.35);
  EXPECT_NEAR(matches[0].T_target_query.y, T_0_1.y, 0.35);
  EXPECT_NEAR(wrap_angle(matches[0].T_target_query.theta - T_0_1.theta), 0.0, 0.15);

  LoopJob job;
  job.allow_global_fallback = true;
  for (int i = -30; i <= 30; ++i) {
    job.scan.points.emplace_back(0.1 * i, 1.5);
    job.scan.points.emplace_back(0.1 * i, -1.5);
  }
  LoopCandidateSnapshot cand;
  cand.submap_id = 0;
  cand.has_intensity_pose_hint = true;
  cand.intensity_pose_hint_in_sm = Pose2(2.0, 0.5, 0.0);
  cand.field = res_list[0].built_fields[0].field;
  job.candidates.push_back(cand);
  CorrelativeMatcher lm;
  auto fm = make_matcher("field_gn");
  const LoopWorkerResult eval_res = AsyncLoopWorker::evaluateJob(job, lm, *fm);
  EXPECT_EQ(eval_res.intensity_hints_evaluated, 1);
  EXPECT_EQ(eval_res.intensity_hints_blocked_by_obs, 1);
  EXPECT_FALSE(eval_res.found);
}

TEST(MapperPipelineTest, IntensityDiagnosticsTracksIndependentFrontendAndLoopTimings)
{
  MapperPipelineConfig pcfg;
  pcfg.core.submap.resolution = 0.05;
  pcfg.core.submap_num_scans = 80;
  pcfg.core.enable_loop_closure = false;
  pcfg.core.use_intensity_frontend = true;
  pcfg.core.use_intensity_loop = true;
  pcfg.core.intensity_loop.max_features_per_submap = 24;
  pcfg.core.intensity_loop.max_candidates = 2;
  MapperPipeline pipe(pcfg);

  auto wall_i = [](double x) -> float {
      const double marker =
        ((x >= 0.8 && x <= 1.15) ? 48.0 : 0.0) +
        ((x >= 2.6 && x <= 2.95) ? 45.0 : 0.0) +
        ((x >= 4.4 && x <= 4.75) ? 45.0 : 0.0);
      return static_cast<float>(
        45.0 + 24.0 * std::sin(0.85 * x) + 16.0 * std::cos(2.1 * x + 0.5) + marker);
    };

  for (int f = 0; f < 25; ++f) {
    const double gt_x = 0.20 * static_cast<double>(f);
    const double odom_x = gt_x * 0.92;  // 8% 轮速打滑
    Scan sc;
    for (int i = -50; i <= 50; ++i) {
      const double lx = 0.08 * static_cast<double>(i);
      const double wx = gt_x + lx;
      sc.points.emplace_back(lx, 1.5);
      sc.intensities.push_back(wall_i(wx));
      sc.points.emplace_back(lx, -1.5);
      sc.intensities.push_back(wall_i(wx));
    }
    pipe.process_scan_with_odom(0.1 * static_cast<double>(f), sc, true, Pose2(odom_x, 0.0, 0.0));
  }

  const auto diag = pipe.diagnostics();
  EXPECT_GT(diag.intensity_diag.frontend_eval_frames, 0u);
  EXPECT_GT(diag.intensity_diag.frontend_accepted_frames, 0u);
  EXPECT_GT(diag.intensity_diag.frontend_total_ms, 0.0);
  EXPECT_GE(diag.intensity_diag.loop_retrieval_total_ms, 0.0);
}

TEST(MapperPipelineTest, AutoRecordDefaultEnabledEnforcesFiveFileCapAndConfigurableOff)
{
  namespace fs = std::filesystem;
  const fs::path rec_dir = fs::temp_directory_path() / "sloc_mapper_auto_rec_cap_test";
  fs::remove_all(rec_dir);

  // 1. 验证默认开启且默认保留最近 5 个包
  sloc::MapperPipelineConfig def_cfg;
  EXPECT_TRUE(def_cfg.auto_record.enabled);
  EXPECT_EQ(def_cfg.auto_record.max_files, 5u);

  // 2. 连续启动 7 次建图会话，验证自动录出有效 SLOCRAW1 且目录严格保留最近 5 个包
  std::string last_rec_path;
  for (int run = 0; run < 7; ++run) {
    sloc::MapperPipelineConfig cfg;
    cfg.enable_resource_governor = false;
    cfg.auto_record.enabled = true;
    cfg.auto_record.output_dir = rec_dir.string();
    cfg.auto_record.max_files = 5u;
    cfg.auto_record.max_file_mb = 64u;
    cfg.auto_record.max_total_mb = 256u;

    sloc::MapperPipeline pipe(cfg);
    EXPECT_TRUE(pipe.is_recording());
    last_rec_path = pipe.recording_path();
    EXPECT_FALSE(last_rec_path.empty());

    sloc::Scan sc;
    for (int k = 0; k < 36; ++k) {
      const double a = k * (2.0 * M_PI / 36.0);
      sc.points.emplace_back(3.0 * std::cos(a), 3.0 * std::sin(a));
    }
    pipe.push_odom(1.0 + run, sloc::Pose2{0.0, 0.0, 0.0});
    (void)pipe.process_scan(1.0 + run, sc);
    pipe.stop_recording();
  }

  std::size_t file_count = 0u;
  for (const auto & ent : fs::directory_iterator(rec_dir)) {
    if (ent.is_regular_file() &&
      ent.path().filename().string().find(".slocraw") != std::string::npos)
    {
      ++file_count;
    }
  }
  EXPECT_EQ(file_count, 5u);

  sloc::SlocRawDataset ds;
  std::string err;
  ASSERT_TRUE(sloc::read_slocraw_file(last_rec_path, ds, err)) << err;
  EXPECT_EQ(ds.crc_errors, 0u);
  EXPECT_GE(ds.scans.size(), 1u);

  // 3. 验证配置关闭后零自动录制、不创建任何文件
  const fs::path off_dir = fs::temp_directory_path() / "sloc_mapper_auto_rec_off_test";
  fs::remove_all(off_dir);
  {
    sloc::MapperPipelineConfig cfg_off;
    cfg_off.enable_resource_governor = false;
    cfg_off.auto_record.enabled = false;
    cfg_off.auto_record.output_dir = off_dir.string();
    sloc::MapperPipeline pipe_off(cfg_off);
    EXPECT_FALSE(pipe_off.is_recording());
  }
  EXPECT_FALSE(fs::exists(off_dir));

  fs::remove_all(rec_dir);
}

TEST(MapperPipelineTest, AsyncGlobalMapBuildCoalescesAndStaysNonBlocking)
{
  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(42);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;

  sloc::MapperPipelineConfig pcfg;
  pcfg.enable_resource_governor = false;
  pcfg.core.async_loop_closure = false;
  pcfg.core.submap.resolution = 0.05;
  sloc::MapperPipeline pipe(pcfg);

  for (int i = 0; i < 6; ++i) {
    const sloc::Pose2 gt(5.0 + 0.3 * static_cast<double>(i), 5.0, 0.0);
    const auto scan = sloc::sim::make_scan(world, gt, scfg, rng);
    (void)pipe.process_scan_with_odom(static_cast<double>(i) * 0.1, scan, true, gt);
  }

  for (int k = 0; k < 8; ++k) {
    pipe.request_async_global_map_build();
  }
  ASSERT_TRUE(pipe.wait_async_map_build_idle(5000));

  std::uint64_t ver1 = 0u;
  const auto grid1 = pipe.latest_global_map(&ver1);
  EXPECT_GT(ver1, 0u);
  EXPECT_GT(grid1.width, 0);
  EXPECT_GT(grid1.height, 0);
  EXPECT_FALSE(grid1.cells.empty());

  const auto diag = pipe.diagnostics();
  EXPECT_GE(diag.async_map_builds, 1u);

  std::uint64_t ver2 = 0u;
  const auto grid2 = pipe.poll_async_global_map(&ver2);
  EXPECT_EQ(ver2, ver1);
  EXPECT_EQ(grid2.cells.size(), grid1.cells.size());
}

TEST(MapperPipelineTest, ResetAndLoadSessionInvalidateGlobalAndFrozenMapCaches)
{
  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(55);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;

  sloc::MapperPipelineConfig pcfg;
  pcfg.enable_resource_governor = false;
  pcfg.core.async_loop_closure = false;
  pcfg.core.submap.resolution = 0.05;
  pcfg.core.submap_num_scans = 4;
  sloc::MapperPipeline pipe(pcfg);

  for (int i = 0; i < 8; ++i) {
    const sloc::Pose2 gt(5.0 + 0.3 * static_cast<double>(i), 5.0, 0.0);
    (void)pipe.process_scan_with_odom(
      static_cast<double>(i) * 0.1, sloc::sim::make_scan(world, gt, scfg, rng), true, gt);
  }
  pipe.request_async_global_map_build();
  ASSERT_TRUE(pipe.wait_async_map_build_idle(5000));
  std::uint64_t ver_before = 0u;
  EXPECT_FALSE(pipe.latest_global_map(&ver_before).cells.empty());
  EXPECT_GT(ver_before, 0u);

  const std::string ssmap_path =
    (std::filesystem::temp_directory_path() / "sloc_cache_inval_test.ssmap").string();
  std::string err;
  ASSERT_TRUE(pipe.save_session(ssmap_path, err)) << err;

  pipe.reset();
  std::uint64_t ver_after_reset = 999u;
  EXPECT_TRUE(pipe.latest_global_map(&ver_after_reset).cells.empty());
  EXPECT_EQ(ver_after_reset, 0u);

  ASSERT_TRUE(pipe.load_session(ssmap_path, err)) << err;
  const auto rebuilt = pipe.build_global_map();
  EXPECT_FALSE(rebuilt.cells.empty());
  std::filesystem::remove(ssmap_path);
}

TEST(MapperPipelineTest, FailedSessionLoadPreservesLiveTransformAndSensors)
{
  MapperPipelineConfig cfg;
  cfg.auto_record.enabled = false;
  cfg.enable_resource_governor = false;
  MapperPipeline pipe(cfg);
  const auto world = sim::make_warehouse(0.05);
  std::mt19937 rng(72);
  const Pose2 odom(3.0, 1.0, 0.1);
  const auto scan = sim::make_scan(world, Pose2(4.0, 3.0, 0.1), {}, rng);
  pipe.push_odom(10.0, odom);
  ASSERT_TRUE(pipe.process_scan(10.0, scan).keyframe_inserted);
  const auto before = pipe.map_to_odom();
  ASSERT_GT(before.trans().norm(), 1.0);
  std::string err;
  ASSERT_FALSE(pipe.load_session("/dev/null/missing.ssmap", err));
  EXPECT_EQ(pipe.diagnostics().num_keyframes, 1u);
  EXPECT_DOUBLE_EQ(pipe.map_to_odom().x, before.x);
  EXPECT_DOUBLE_EQ(pipe.map_to_odom().y, before.y);
  EXPECT_DOUBLE_EQ(pipe.map_to_odom().theta, before.theta);
  (void)pipe.process_scan(10.1, scan);
  EXPECT_NEAR(pipe.map_to_odom().x, before.x, 0.05);
}

TEST(MapperPipelineTest, ImuWindowDrivesBeamDeskewAndResetsBetweenSessions)
{
  MapperPipelineConfig cfg;
  cfg.auto_record.enabled = false;
  cfg.enable_resource_governor = false;
  cfg.core.use_imu = true;
  cfg.core.use_continuous_time_frontend = false;
  MapperPipeline measured(cfg);
  MapperPipeline reference(cfg);
  const auto world = sim::make_warehouse(0.05);
  std::mt19937 rng(77);
  const auto raw = sim::make_scan(world, Pose2(4.0, 3.0, 0.1), {}, rng);
  const std::vector<double> times(raw.points.size(), 0.1);
  const std::vector<ImuGyroSample> imu{{10.0, 0.0}, {10.05, 4.0}, {10.1, 0.0}};
  for (const auto & sample : imu) {
    ASSERT_TRUE(measured.push_imu_gyro(sample.stamp_s, sample.wz));
  }
  const auto corrected = deskew_scan_with_imu(raw, times, 10.0, 0.0, 0.0, 0.0, 0.0, imu);
  ASSERT_TRUE(measured.process_scan(10.0, raw, times).keyframe_inserted);
  ASSERT_TRUE(reference.process_scan(10.0, corrected).keyframe_inserted);
  const auto expected = reference.build_global_map();
  ASSERT_FALSE(expected.cells.empty());
  EXPECT_TRUE(measured.build_global_map().cells == expected.cells);
  measured.reset();
  reference.reset();
  ASSERT_TRUE(measured.process_scan(10.0, raw, times).keyframe_inserted);
  ASSERT_TRUE(reference.process_scan(10.0, raw).keyframe_inserted);
  EXPECT_TRUE(measured.build_global_map().cells == reference.build_global_map().cells);
}
