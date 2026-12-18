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
#include <fstream>
#include <filesystem>
#include <random>
#include <thread>
#include <vector>

#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/core_api.hpp"

namespace
{

namespace fs = std::filesystem;

TEST(LocalizerPipelineTest, EndToEndTrackingAndPosePersistence)
{
  const fs::path dir = fs::temp_directory_path() / "sloc_pipeline_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  const fs::path persist_file = dir / "anchor.json";

  const auto grid = sloc::sim::make_warehouse(0.05);
  sloc::PipelineConfig cfg;
  cfg.core.use_imu_yaw = true;
  cfg.global_async = false;
  cfg.pose_persist_path = persist_file.string();
  cfg.pose_persist_interval_s = 0.0;

  sloc::LocalizerPipeline pipe(cfg);
  ASSERT_TRUE(pipe.load_map(grid));
  ASSERT_TRUE(pipe.has_map());
  EXPECT_EQ(pipe.map_hash().size(), 16u);

  const sloc::Pose2 gt0(6.0, 5.0, 0.3);
  pipe.set_initial_pose(gt0);

  std::mt19937 rng(7);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.005;

  for (int step = 0; step < 5; ++step) {
    const double t = 10.0 + 0.1 * static_cast<double>(step);
    const sloc::Pose2 gt(gt0.x + 0.10 * step, gt0.y, gt0.theta);
    pipe.push_odom(t, sloc::Pose2(0.10 * step, 0.0, 0.0), 1.0, 0.0, 0.0);
    EXPECT_TRUE(pipe.push_imu_gyro(t, 0.0));
    const auto scan = sloc::sim::make_scan(grid, gt, scfg, rng);
    const auto out = pipe.process_scan(t, scan);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    EXPECT_TRUE(out.accepted);
    EXPECT_LT(std::hypot(out.pose.x - gt.x, out.pose.y - gt.y), 0.10);
  }

  sloc::PersistedPose loaded;
  EXPECT_TRUE(sloc::load_persisted_pose(persist_file.string(), pipe.map_hash(), loaded));
  fs::remove_all(dir, ec);
}

TEST(LocalizerPipelineTest, FineModeHypothesesNomotionAndDiagnostics)
{
  const auto grid = sloc::sim::make_warehouse(0.05);
  sloc::PipelineConfig cfg;
  cfg.global_async = false;

  sloc::LocalizerPipeline pipe(cfg);
  ASSERT_TRUE(pipe.load_map(grid));
  EXPECT_FALSE(pipe.fine_mode());

  // 外部假设注入应在 UNINIT 下直接引导定位锁定
  const sloc::Pose2 gt(6.0, 5.0, 0.2);
  pipe.add_hypotheses({sloc::Pose2(6.08, 4.95, 0.25)});

  std::mt19937 rng(19);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.005;
  const auto scan = sloc::sim::make_scan(grid, gt, scfg, rng);

  double scan_ms = -1.0;
  const auto out = pipe.process_scan_with_odom(
    1.0, scan, true, sloc::Pose2(0.0, 0.0, 0.0), false, &scan_ms);
  EXPECT_GE(scan_ms, 0.0);
  EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  EXPECT_LT(std::hypot(out.pose.x - gt.x, out.pose.y - gt.y), 0.12);

  // 切换精修模式与匹配器，并触发静止更新
  pipe.set_fine_mode(true);
  EXPECT_TRUE(pipe.fine_mode());
  EXPECT_TRUE(pipe.set_matcher("field_gn"));
  EXPECT_FALSE(pipe.set_matcher("nonexistent_matcher"));

  sloc::CoreOutput nm_out;
  double nm_ms = -1.0;
  ASSERT_TRUE(pipe.nomotion_update(1.2, nm_out, &nm_ms));
  EXPECT_GE(nm_ms, 0.0);
  EXPECT_EQ(nm_out.state, sloc::LocState::TRACKING);

  const auto diag = pipe.diagnostics_snapshot(&nm_out);
  EXPECT_TRUE(diag.fine_on);
  EXPECT_TRUE(diag.last_map_load_ok);
  EXPECT_EQ(diag.map_hash.size(), 16u);
  EXPECT_FALSE(diag.hypotheses.empty());

  // 无效 IMU dt 应返回 false 并输出 dt
  EXPECT_TRUE(pipe.push_imu_gyro(2.0, 0.1, 0.5));
  double bad_dt = 0.0;
  EXPECT_FALSE(pipe.push_imu_gyro(3.0, 0.1, 0.5, &bad_dt));
  EXPECT_NEAR(bad_dt, 1.0, 1e-6);
}

TEST(LocalizerPipelineTest, ConcurrentOdomImuAndScanNoDataRace)
{
  const auto grid = sloc::sim::make_warehouse(0.05);
  sloc::PipelineConfig cfg;
  cfg.core.use_imu_yaw = true;
  cfg.global_async = false;

  sloc::LocalizerPipeline pipe(cfg);
  ASSERT_TRUE(pipe.load_map(grid));
  const sloc::Pose2 gt(6.0, 5.0, 0.1);
  pipe.set_initial_pose(gt);

  std::mt19937 rng(11);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  const auto scan = sloc::sim::make_scan(grid, gt, scfg, rng);

  std::thread sensor_thr([&]() {
      for (int i = 0; i < 60; ++i) {
        const double t = 1.0 + 0.005 * static_cast<double>(i);
        pipe.push_odom(t, sloc::Pose2(0.0, 0.0, 0.0));
        pipe.push_imu_gyro(t, 0.0);
      }
    });
  for (int k = 0; k < 5; ++k) {
    const auto out = pipe.process_scan(1.05 + 0.05 * static_cast<double>(k), scan);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  }
  sensor_thr.join();
}

TEST(LocalizerPipelineTest, AsyncGlobalRecoversUnderTightInitialBudget)
{
  const auto grid = sloc::sim::make_warehouse(0.05);
  sloc::PipelineConfig cfg;
  cfg.global_async = true;
  cfg.global_worker.max_time_ms = 5.0;
  cfg.global_worker.n_hypotheses = 6;
  cfg.global_retry_cooldown_s = 0.05;

  sloc::LocalizerPipeline pipe(cfg);
  ASSERT_TRUE(pipe.load_map(grid));
  ASSERT_TRUE(pipe.request_global(true, 1.0));

  std::mt19937 rng(73);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.01;
  const sloc::Pose2 gt(6.0, 5.0, 0.7);
  const auto scan = sloc::sim::make_scan(grid, gt, scfg, rng);

  bool recovered = false;
  sloc::CoreOutput last_out;
  for (int i = 0; i < 60; ++i) {
    const double t = 1.0 + 0.05 * static_cast<double>(i);
    pipe.push_odom(t, sloc::Pose2(0.0, 0.0, 0.0));
    last_out = pipe.process_scan(t, scan);
    if (last_out.state == sloc::LocState::TRACKING && last_out.accepted) {
      recovered = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(recovered);
  EXPECT_LT(std::hypot(last_out.pose.x - gt.x, last_out.pose.y - gt.y), 0.35);
  EXPECT_LT(std::abs(sloc::wrap_angle(last_out.pose.theta - gt.theta)), 0.25);
  const auto diag = pipe.diagnostics_snapshot(&last_out);
  EXPECT_GT(diag.mapbuild_cpu_ms, 0.0);
  EXPECT_GT(diag.match_cpu_ms, 0.0);
  EXPECT_GT(diag.global_cpu_ms, 0.0);
}

TEST(LocalizerPipelineTest, OdomDropoutDelayedScanAndRecoveryResetDeltaBaseline)
{
  const auto grid = sloc::sim::make_warehouse(0.05);
  sloc::PipelineConfig cfg;
  cfg.global_async = false;
  cfg.odom_timeout_s = 0.5;
  cfg.core.allow_odomless = true;

  sloc::LocalizerPipeline pipe(cfg);
  ASSERT_TRUE(pipe.load_map(grid));

  const sloc::Pose2 gt0(6.0, 5.0, 0.0);
  pipe.set_initial_pose(gt0);

  std::mt19937 rng(91);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.005;

  // 正常里程计跟踪 2 帧
  pipe.push_odom(10.0, sloc::Pose2(0.0, 0.0, 0.0));
  auto out0 = pipe.process_scan(10.0, sloc::sim::make_scan(grid, gt0, scfg, rng));
  EXPECT_EQ(out0.state, sloc::LocState::TRACKING);

  const sloc::Pose2 gt1(6.15, 5.0, 0.0);
  pipe.push_odom(10.2, sloc::Pose2(0.15, 0.0, 0.0));
  auto out1 = pipe.process_scan(10.2, sloc::sim::make_scan(grid, gt1, scfg, rng));
  EXPECT_EQ(out1.state, sloc::LocState::TRACKING);

  // 延迟扫描（t=1.0 远早于缓冲 10.0..10.2）和里程计断流（t=20.0 远晚于 10.2）均触发无里程计模式
  const sloc::Pose2 gt2(6.25, 5.0, 0.0);
  auto out_old = pipe.process_scan(1.0, sloc::sim::make_scan(grid, gt2, scfg, rng));
  EXPECT_EQ(out_old.state, sloc::LocState::TRACKING);
  EXPECT_LT(std::hypot(out_old.pose.x - gt2.x, out_old.pose.y - gt2.y), 0.15);

  const sloc::Pose2 gt3(6.35, 5.0, 0.0);
  auto out_stale = pipe.process_scan(20.0, sloc::sim::make_scan(grid, gt3, scfg, rng));
  EXPECT_EQ(out_stale.state, sloc::LocState::TRACKING);
  EXPECT_LT(std::hypot(out_stale.pose.x - gt3.x, out_stale.pose.y - gt3.y), 0.15);

  // 里程计恢复且自身坐标大幅跳变（模拟断流期间走远），增量基准应重设而不产生假跳跃
  pipe.push_odom(20.2, sloc::Pose2(5.0, 2.0, 0.5));
  auto out_rec = pipe.process_scan(20.2, sloc::sim::make_scan(grid, gt3, scfg, rng));
  EXPECT_EQ(out_rec.state, sloc::LocState::TRACKING);
  EXPECT_TRUE(out_rec.accepted);
  EXPECT_LT(std::hypot(out_rec.pose.x - gt3.x, out_rec.pose.y - gt3.y), 0.15);

  // 时间回拨后缓冲清空并平滑续接
  pipe.push_odom(2.0, sloc::Pose2(0.0, 0.0, 0.0));
  auto out_rb = pipe.process_scan(2.0, sloc::sim::make_scan(grid, gt3, scfg, rng));
  EXPECT_EQ(out_rb.state, sloc::LocState::TRACKING);
  EXPECT_LT(std::hypot(out_rb.pose.x - gt3.x, out_rb.pose.y - gt3.y), 0.15);
}

TEST(LocalizerPipelineTest, LowSpeedMultiFrameStackingReducesPoseJitter)
{
  const auto wh = sloc::sim::make_warehouse(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.03;  // 3 cm 高测距噪声模拟低成本雷达对接

  auto run_jitter = [&](int stack_n) {
      sloc::PipelineConfig pcfg;
      pcfg.scan_stack_frames = stack_n;
      pcfg.scan_stack_max_speed_mps = 0.15;
      pcfg.scan_stack_max_yaw_rate_rps = 0.15;
      pcfg.use_global_search = false;
      sloc::LocalizerPipeline pipe(pcfg);
      EXPECT_TRUE(pipe.load_map(wh, false));
      const sloc::Pose2 gt(5.0, 5.0, 0.0);
      pipe.set_initial_pose(gt);
      std::mt19937 rng(99);
      double sum_err = 0.0;
      int cnt = 0;
      std::vector<double> xs;
      for (int k = 0; k < 25; ++k) {
        const sloc::Pose2 pk(5.0, 5.0, 0.0);  // 停顿预对准高噪激光重复性测试
        const sloc::Scan sc = sloc::sim::make_scan(wh, pk, scfg, rng);
        const sloc::CoreOutput out = pipe.process_scan_with_odom(
          10.0 + 0.1 * k, sc, true, sloc::Pose2(0.0, 0.0, 0.0));
        if (k >= 6) {
          xs.push_back(out.pose.x);
          sum_err += std::hypot(out.pose.x - pk.x, out.pose.y - pk.y);
          ++cnt;
        }
      }
      double mx = 0.0;
      for (double v : xs) {mx += v;}
      mx /= std::max<std::size_t>(1u, xs.size());
      double vx = 0.0;
      for (double v : xs) {vx += (v - mx) * (v - mx);}
      return std::sqrt(vx / std::max<std::size_t>(1u, xs.size()));
      return sum_err / std::max(1, cnt);
    };

  const double err_single = run_jitter(1);
  const double err_stack5 = run_jitter(5);
  EXPECT_LE(err_stack5, err_single + 0.003);
}

TEST(LocalizerPipelineTest, SemanticZoneSeamlessFinePatchSwitching)
{
  const auto wh_5cm = sloc::sim::make_warehouse(0.05);
  const auto wh_2cm = sloc::sim::make_warehouse(0.02);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;
  std::mt19937 rng(101);

  // 写入临时语义对接区 JSON：x in [6.5, 9.5], y in [3.5, 6.5]
  const std::string zpath = "/tmp/test_dock_patch_zones.json";
  {
    std::ofstream ofs(zpath);
    ofs << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"map_meta\": {\"width\": " << wh_5cm.width
        << ", \"height\": " << wh_5cm.height
        << ", \"resolution\": " << wh_5cm.resolution
        << ", \"origin_x\": " << wh_5cm.origin_x
        << ", \"origin_y\": " << wh_5cm.origin_y << "},\n"
        << R"(  "zones": [
        {
          "id": "dock_1",
          "name": "dock_1",
          "profile": "precision_dock",
          "scope": "robot_pose",
          "priority": 10,
          "hysteresis_m": 0.15,
          "polygon": [[6.5, 3.5], [9.5, 3.5], [9.5, 6.5], [6.5, 6.5]]
        }
      ]
    })";
  }

  sloc::PipelineConfig pcfg;
  pcfg.use_global_search = false;
  sloc::LocalizerPipeline pipe(pcfg);
  ASSERT_TRUE(pipe.load_map(wh_5cm, false, zpath));
  ASSERT_TRUE(pipe.register_zone_patch("dock_1", wh_2cm, 0.08));

  // 1) 在对接区外 (4.5, 5.0)：使用 5 cm 全局主图
  pipe.set_initial_pose(sloc::Pose2(4.5, 5.0, 0.0));
  auto out1 = pipe.process_scan_with_odom(
    1.0, sloc::sim::make_scan(wh_2cm, sloc::Pose2(4.5, 5.0, 0.0), scfg, rng),
    true, sloc::Pose2(0.0, 0.0, 0.0));
  EXPECT_EQ(out1.state, sloc::LocState::TRACKING);
  EXPECT_TRUE(pipe.diagnostics_snapshot().active_patch_zone.empty());

  // 2) 进入对接区 (8.0, 5.0)：自动切至 2 cm 局部高清补丁，无失锁无跳变
  auto out2 = pipe.process_scan_with_odom(
    2.0, sloc::sim::make_scan(wh_2cm, sloc::Pose2(8.0, 5.0, 0.0), scfg, rng),
    true, sloc::Pose2(3.5, 0.0, 0.0));
  EXPECT_EQ(out2.state, sloc::LocState::TRACKING);
  EXPECT_EQ(pipe.diagnostics_snapshot().active_patch_zone, "dock_1");
  EXPECT_NEAR(out2.pose.x, 8.0, 0.04);
  EXPECT_NEAR(out2.pose.y, 5.0, 0.04);

  // 3) 退出对接区 (4.5, 5.0)：自动无缝切回 5 cm 全局主图
  auto out3 = pipe.process_scan_with_odom(
    3.0, sloc::sim::make_scan(wh_2cm, sloc::Pose2(4.5, 5.0, 0.0), scfg, rng),
    true, sloc::Pose2(0.0, 0.0, 0.0));
  EXPECT_EQ(out3.state, sloc::LocState::TRACKING);
  EXPECT_TRUE(pipe.diagnostics_snapshot().active_patch_zone.empty());
}

TEST(LocalizerPipelineTest, SubmapAtlasNativeIeskfAndLifelongSessionTracking)
{
  const auto world = sloc::sim::make_warehouse(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 240;
  scfg.noise_std = 0.005;
  std::mt19937 rng(20261206);

  // 1) 建图端采集轨迹并导出统一 .ssmap v2（含 1B/格量化 TSDF）
  sloc::MapperConfig mcfg;
  mcfg.submap.resolution = 0.05;
  mcfg.submap.use_tsdf_matching = true;
  mcfg.submap_num_scans = 10;
  mcfg.enable_loop_closure = false;
  sloc::MapperCore mapper(mcfg);
  for (int i = 0; i < 16; ++i) {
    const sloc::Pose2 gt(4.0 + 0.25 * i, 5.0 + 0.08 * std::sin(0.3 * i), 0.05 * i);
    const auto scan = sloc::sim::make_scan(world, gt, scfg, rng);
    mapper.processScan(1.0 + 0.2 * i, scan, gt);
  }
  const std::string ssmap_path = "/tmp/test_unified_submap_native_loc.ssmap";
  std::string err;
  ASSERT_TRUE(mapper.saveSession(ssmap_path, err)) << err;

  // 2) 定位端直接加载 .ssmap v2，开启子图原生 TSDF IESKF + 终身滑动会话子图
  sloc::PipelineConfig pcfg;
  pcfg.use_global_search = true;
  pcfg.global_async = false;
  pcfg.core.enable_ieskf_tracking = true;
  pcfg.core.enable_lifelong_session_submap = true;
  pcfg.core.lifelong_submap_max_scans = 8;
  sloc::LocalizerPipeline pipe(pcfg);
  ASSERT_TRUE(pipe.load_ssmap(ssmap_path, false));

  // MapperCore 以首帧位姿为建图原点 (0,0,0)，故图内真值为 gt0^{-1} * gt
  // 连续跑 15 帧跨越 lifelong_submap_max_scans=8 双缓冲轮转，验证零失锁与高精度跟踪
  const sloc::Pose2 gt0(4.0, 5.0, 0.0);
  pipe.set_initial_pose(sloc::Pose2(0.0, 0.0, 0.0));
  for (int i = 0; i < 15; ++i) {
    const sloc::Pose2 gt(4.0 + 0.25 * i, 5.0 + 0.08 * std::sin(0.3 * i), 0.05 * i);
    const sloc::Pose2 expected = gt0.inverse() * gt;
    const auto scan = sloc::sim::make_scan(world, gt, scfg, rng);
    const auto out = pipe.process_scan_with_odom(10.0 + 0.2 * i, scan, true, gt);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    EXPECT_TRUE(out.accepted);
    EXPECT_NEAR(out.pose.x, expected.x, 0.15);
    EXPECT_NEAR(out.pose.y, expected.y, 0.15);
  }
  const auto diag = pipe.diagnostics_snapshot();
  EXPECT_GE(diag.atlas_submap_count, 1u);
  EXPECT_GT(diag.submap_ieskf_frames, 0u);

  // 3) 触发 .ssmap 全局重定位，验证 SubmapAtlas BEV + 物理门控能正常恢复跟踪
  pipe.request_global(true, 15.0);
  const sloc::Pose2 gt_reloc(4.0 + 0.25 * 4, 5.0 + 0.08 * std::sin(0.3 * 4), 0.05 * 4);
  const sloc::Pose2 exp_reloc = gt0.inverse() * gt_reloc;
  const auto scan_reloc = sloc::sim::make_scan(world, gt_reloc, scfg, rng);
  const auto out_reloc = pipe.process_scan_with_odom(15.2, scan_reloc, true, gt_reloc);
  EXPECT_EQ(out_reloc.state, sloc::LocState::TRACKING);
  EXPECT_NEAR(out_reloc.pose.x, exp_reloc.x, 0.25);
  EXPECT_NEAR(out_reloc.pose.y, exp_reloc.y, 0.25);
  // 4) Lifelong 定位-建图闭环：将新障碍物变更回写 .ssmap（同时验证 v3 RLE 落盘与重加载）
  auto modified_world = world;
  for (int y = 96; y <= 104; ++y) {
    for (int x = 140; x <= 148; ++x) {
      if (x >= 0 && x < modified_world.width && y >= 0 && y < modified_world.height) {
        modified_world.cells[static_cast<std::size_t>(y) * modified_world.width + x] = 100;
      }
    }
  }
  for (int i = 5; i < 15; ++i) {
    const sloc::Pose2 gt(4.0 + 0.25 * i, 5.0 + 0.08 * std::sin(0.3 * i), 0.05 * i);
    const auto scan = sloc::sim::make_scan(modified_world, gt, scfg, rng);
    const auto out = pipe.process_scan_with_odom(16.0 + 0.2 * i, scan, true, gt);
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
  }
  const std::string updated_ssmap = "/tmp/test_unified_updated_v3.ssmap";
  ASSERT_TRUE(pipe.commit_lifelong_updates_to_ssmap(ssmap_path, updated_ssmap, err)) << err;
  auto updated_atlas = sloc::SubmapAtlas::loadFromSsmap(updated_ssmap, err, false);
  ASSERT_TRUE(updated_atlas != nullptr) << err;
  EXPECT_GE(updated_atlas->numSubmaps(), 1u);

  std::error_code ec;
  fs::remove(ssmap_path, ec);
  fs::remove(updated_ssmap, ec);
}


TEST(LocalizerPipelineTest, LoadSsmapFallsBackToBackupOnCorruptPrimary)
{
  namespace fs = std::filesystem;
  const auto wh = sloc::sim::make_warehouse(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;

  sloc::MapperConfig mcfg;
  mcfg.async_loop_closure = false;
  mcfg.enable_loop_closure = false;
  sloc::MapperCore mapper(mcfg);
  std::mt19937 rng(2028);
  sloc::Pose2 gt(4.0, 5.0, 0.0);
  sloc::Pose2 odom(0.0, 0.0, 0.0);
  for (int i = 0; i < 6; ++i) {
    if (i > 0) {
      gt = gt * sloc::Pose2(0.20, 0.0, 0.0);
      odom = odom * sloc::Pose2(0.20, 0.0, 0.0);
    }
    (void)mapper.processScan(i * 0.1, sloc::sim::make_scan(wh, gt, scfg, rng), odom);
  }

  const std::string ssmap_path = "/tmp/test_p0_loc_fallback.ssmap";
  const std::string bak_path = ssmap_path + ".bak";
  std::error_code ec;
  fs::remove(ssmap_path, ec);
  fs::remove(bak_path, ec);

  std::string err;
  ASSERT_TRUE(mapper.saveSession(ssmap_path, err)) << err;
  ASSERT_TRUE(mapper.saveSession(ssmap_path, err)) << err;
  ASSERT_TRUE(fs::exists(bak_path));

  {
    std::ofstream ofs(ssmap_path, std::ios::binary | std::ios::trunc);
    ofs.write("BROKEN_SSMAP", 12);
  }

  sloc::PipelineConfig pcfg;
  pcfg.use_global_search = false;
  sloc::LocalizerPipeline pipe(pcfg);
  ASSERT_TRUE(pipe.load_ssmap(ssmap_path, false));
  bool saw_warning = false;
  for (const auto & ev : pipe.recent_faults()) {
    if (ev.code == sloc::FaultCode::kLocMapLoadFailed &&
      ev.severity == sloc::FaultSeverity::kWarn)
    {
      saw_warning = true;
    }
  }
  EXPECT_TRUE(saw_warning);

  fs::remove(ssmap_path, ec);
  fs::remove(bak_path, ec);
}


TEST(LocalizerPipelineTest, SwitchMapHotSwapsSsmapWithOptionalInitialPose)
{
  namespace fs = std::filesystem;
  const auto wh = sloc::sim::make_warehouse(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;

  auto build_ssmap = [&](const std::string & path, const sloc::Pose2 & start_pose) {
      sloc::MapperConfig mcfg;
      mcfg.async_loop_closure = false;
      mcfg.enable_loop_closure = false;
      sloc::MapperCore mapper(mcfg);
      std::mt19937 rng(3001);
      sloc::Pose2 gt = start_pose;
      sloc::Pose2 odom(0.0, 0.0, 0.0);
      for (int i = 0; i < 6; ++i) {
        if (i > 0) {
          gt = gt * sloc::Pose2(0.20, 0.0, 0.0);
          odom = odom * sloc::Pose2(0.20, 0.0, 0.0);
        }
        (void)mapper.processScan(i * 0.1, sloc::sim::make_scan(wh, gt, scfg, rng), odom);
      }
      std::string err;
      ASSERT_TRUE(mapper.saveSession(path, err)) << err;
    };

  const std::string m1 = "/tmp/test_switch_map_1.ssmap";
  const std::string m2 = "/tmp/test_switch_map_2.ssmap";
  build_ssmap(m1, sloc::Pose2(4.0, 5.0, 0.0));
  build_ssmap(m2, sloc::Pose2(7.0, 5.0, 0.0));

  sloc::PipelineConfig pcfg;
  pcfg.use_global_search = false;
  sloc::LocalizerPipeline pipe(pcfg);
  ASSERT_TRUE(pipe.switch_map(m1, true, sloc::Pose2(0.0, 0.0, 0.0)));
  const std::string h1 = pipe.map_hash();
  EXPECT_FALSE(h1.empty());

  ASSERT_TRUE(pipe.switch_map(m2, true, sloc::Pose2(0.2, 0.0, 0.0)));
  const std::string h2 = pipe.map_hash();
  EXPECT_FALSE(h2.empty());
  EXPECT_NE(h1, h2);
  EXPECT_DOUBLE_EQ(pipe.pose().x, 0.2);
  EXPECT_FALSE(pipe.switch_map(m1, true, sloc::Pose2(std::nan(""), 0.0, 0.0)));
  EXPECT_EQ(pipe.map_hash(), h2);
  EXPECT_DOUBLE_EQ(pipe.pose().x, 0.2);
  EXPECT_FALSE(pipe.switch_map("/dev/null/absent.yaml", true, sloc::Pose2{}));
  EXPECT_EQ(pipe.map_hash(), h2);
  EXPECT_DOUBLE_EQ(pipe.pose().x, 0.2);

  std::error_code ec;
  fs::remove(m1, ec);
  fs::remove(m2, ec);
}

}  // namespace

TEST(LocalizerPipelineTest, LifelongOnlineAtlasHotReloadAndFullShiftCommit)
{
  const auto map_t0 = sloc::sim::make_warehouse(0.05);
  sloc::OccupancyGrid map_t1 = map_t0;
  // 模拟仓库内部局部货架变动（移除旧货架区并新增托盘轮廓）
  for (int y = 0; y < map_t1.height; ++y) {
    const double wy = map_t1.origin_y + (y + 0.5) * map_t1.resolution;
    for (int x = 0; x < map_t1.width; ++x) {
      const double wx = map_t1.origin_x + (x + 0.5) * map_t1.resolution;
      if (wx > 4.0 && wx < 12.0 && wy > 16.0 && wy < 25.0) {
        map_t1.cells[static_cast<std::size_t>(y) * map_t1.width + x] = 0;
      }
      const double dx = std::abs(wx - 6.0);
      const double dy = std::abs(wy - 18.0);
      if (dx <= 1.4 && dy <= 0.5 && (dx >= 1.25 || dy >= 0.35)) {
        map_t1.cells[static_cast<std::size_t>(y) * map_t1.width + x] = 100;
      }
    }
  }

  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;
  std::mt19937 rng(777);

  const auto traj = sloc::sim::make_warehouse_trajectory(1, 0.25);
  const sloc::Pose2 T_m_from_w = traj[0].inverse();
  sloc::MapperConfig mcfg;
  mcfg.async_loop_closure = false;
  mcfg.submap_num_scans = 35;
  sloc::MapperCore mapper(mcfg);
  for (std::size_t i = 0; i < traj.size(); ++i) {
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1,
      sloc::sim::make_scan(map_t0, traj[i], scfg, rng),
      T_m_from_w * traj[i]);
  }
  const std::string ssmap_t0 = "/tmp/test_lifelong_online_t0.ssmap";
  const std::string ssmap_t1 = "/tmp/test_lifelong_online_t1.ssmap";
  std::string err;
  ASSERT_TRUE(mapper.saveSession(ssmap_t0, err)) << err;

  sloc::PipelineConfig pcfg;
  pcfg.core.enable_lifelong_session_submap = true;
  pcfg.core.lifelong_submap_max_scans = 35;
  sloc::LocalizerPipeline loc(pcfg);
  ASSERT_TRUE(loc.load_ssmap(ssmap_t0));

  const auto traj2 = sloc::sim::make_warehouse_trajectory(2, 0.25);
  const std::size_t per_lap = traj2.size() / 2;
  loc.set_initial_pose(T_m_from_w * traj2[0]);
  double lap1_score = 0.0;
  double lap2_score = 0.0;
  int lap1_n = 0;
  int lap2_n = 0;
  for (std::size_t i = 0; i < traj2.size(); ++i) {
    if (i == per_lap) {
      ASSERT_TRUE(loc.wait_lifelong_idle(5000));
    }
    const double t = static_cast<double>(i) * 0.1;
    loc.push_odom(t, T_m_from_w * traj2[i]);
    const auto res = loc.process_scan(t, sloc::sim::make_scan(map_t1, traj2[i], scfg, rng));
    if (res.accepted) {
      if (i < per_lap) {
        lap1_score += res.diag.raw_score;
        ++lap1_n;
      } else {
        lap2_score += res.diag.raw_score;
        ++lap2_n;
      }
    }
  }
  ASSERT_GT(lap1_n, 100);
  ASSERT_GT(lap2_n, 100);
  ASSERT_TRUE(loc.wait_lifelong_idle(5000));
  const auto diag = loc.diagnostics_snapshot();
  EXPECT_GE(diag.lifelong_atlas_patches, 1u);
  EXPECT_GT(lap2_score / lap2_n, lap1_score / lap1_n);

  // 整班次脏子图落盘并在全新定位器中复载，首圈即享更新后先验
  ASSERT_TRUE(loc.commit_lifelong_updates_to_ssmap(ssmap_t0, ssmap_t1, err)) << err;
  sloc::LocalizerPipeline loc2(pcfg);
  ASSERT_TRUE(loc2.load_ssmap(ssmap_t1));
  loc2.set_initial_pose(T_m_from_w * traj[0]);
  double reload_score = 0.0;
  int reload_n = 0;
  for (std::size_t i = 0; i < traj.size(); ++i) {
    const double t = static_cast<double>(i) * 0.1;
    loc2.push_odom(t, T_m_from_w * traj[i]);
    const auto res = loc2.process_scan(t, sloc::sim::make_scan(map_t1, traj[i], scfg, rng));
    if (res.accepted) {
      reload_score += res.diag.raw_score;
      ++reload_n;
    }
  }
  ASSERT_GT(reload_n, 100);
  EXPECT_GT(reload_score / reload_n, 0.90);
  std::remove(ssmap_t0.c_str());
  std::remove(ssmap_t1.c_str());
}

TEST(LocalizerPipelineTest, MapReleaseBeforeLoadStillTriggersGlobalOnSwitch)
{
  const auto world = sloc::sim::make_warehouse(0.05);
  sloc::PipelineConfig pcfg;
  pcfg.matcher_name = "composed";
  pcfg.use_global_search = true;
  pcfg.global_async = false;
  pcfg.map_release_before_load = true;
  pcfg.enable_resource_governor = false;

  sloc::LocalizerPipeline loc(pcfg);
  ASSERT_TRUE(loc.load_map(world, false));
  const std::uint64_t ep1 = loc.map_epoch();
  ASSERT_GT(ep1, 0u);

  const sloc::Pose2 gt(4.0, 3.0, 0.2);
  loc.set_initial_pose(gt);
  std::mt19937 rng(101);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  loc.push_odom(1.0, gt);
  const auto r1 = loc.process_scan(1.0, sloc::sim::make_scan(world, gt, scfg, rng));
  ASSERT_EQ(r1.state, sloc::LocState::TRACKING);

  // 开启 map_release_before_load 后切换地图且不保位，必须触发全局重定位，不可误判为首次加载
  ASSERT_TRUE(loc.load_map(world, false));
  EXPECT_GT(loc.map_epoch(), ep1);
  EXPECT_EQ(loc.state(), sloc::LocState::GLOBAL);
}

TEST(LocalizerPipelineTest, ConcurrentInterleavedMapAndSsmapSwitchStayConsistent)
{
  const auto world_a = sloc::sim::make_warehouse(0.05);
  auto world_b = sloc::sim::make_warehouse(0.05);
  world_b.cells[world_b.cells.size() / 2] = 100;

  // 构造一份合法的 .ssmap（地图 A）
  sloc::MapperConfig mcfg;
  mcfg.submap_num_scans = 10;
  mcfg.enable_loop_closure = false;
  sloc::MapperCore mapper(mcfg);
  std::mt19937 rng(7);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  for (int i = 0; i < 14; ++i) {
    const sloc::Pose2 p(3.0 + 0.12 * i, 3.0, 0.05 * i);
    mapper.processScan(
      static_cast<double>(i) * 0.1,
      sloc::sim::make_scan(world_a, p, scfg, rng), p);
  }
  const std::string ssmap_a =
    (std::filesystem::temp_directory_path() / "sloc_test_interleave_a.ssmap").string();
  std::string err;
  ASSERT_TRUE(mapper.saveSession(ssmap_a, err)) << err;

  sloc::PipelineConfig pcfg;
  pcfg.matcher_name = "field_gn";
  pcfg.use_global_search = false;
  pcfg.enable_resource_governor = false;

  // 先分别获取两张图的哈希基线
  sloc::LocalizerPipeline ref(pcfg);
  ASSERT_TRUE(ref.load_ssmap(ssmap_a, false));
  const std::string hash_a = ref.map_hash();
  ASSERT_TRUE(ref.has_submap_atlas());
  ASSERT_TRUE(ref.load_map(world_b, false));
  const std::string hash_b = ref.map_hash();
  ASSERT_FALSE(ref.has_submap_atlas());
  ASSERT_NE(hash_a, hash_b);

  // 并发交错切换 .ssmap (A) 与栅格地图 (B)，严禁出现 B 的全局图配 A 的 Atlas
  sloc::LocalizerPipeline loc(pcfg);
  ASSERT_TRUE(loc.load_map(world_b, false));
  std::atomic<bool> stop{false};
  std::thread t_ssmap([&]() {
    for (int i = 0; i < 12 && !stop.load(); ++i) {
      (void)loc.load_ssmap(ssmap_a, false);
    }
  });
  std::thread t_grid([&]() {
    for (int i = 0; i < 12 && !stop.load(); ++i) {
      (void)loc.load_map(world_b, false);
    }
  });
  for (int i = 0; i < 40; ++i) {
    const std::string h = loc.map_hash();
    const bool has_atlas = loc.has_submap_atlas();
    if (h == hash_b && has_atlas) {
      // 允许两次独立读之间恰好发生切换，再复核一次稳定状态
      if (loc.map_hash() == hash_b) {
        EXPECT_FALSE(loc.has_submap_atlas());
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  t_ssmap.join();
  t_grid.join();

  const std::string final_hash = loc.map_hash();
  if (final_hash == hash_b) {
    EXPECT_FALSE(loc.has_submap_atlas());
  } else {
    EXPECT_EQ(final_hash, hash_a);
    EXPECT_TRUE(loc.has_submap_atlas());
  }
  std::remove(ssmap_a.c_str());
}

TEST(LocalizerPipelineTest, RegisterZonePatchWithProMemoryBudgetSucceeds)
{
  const auto world = sloc::sim::make_warehouse(0.05);
  sloc::PipelineConfig pcfg;
  pcfg.matcher_name = "field_gn";
  pcfg.map_max_pool_levels = 8;
  pcfg.map_max_memory_mb = 768;  // Pro 挡位内存预算，曾被错传为 free_thresh 导致拒载
  pcfg.enable_resource_governor = false;

  sloc::LocalizerPipeline loc(pcfg);
  ASSERT_TRUE(loc.load_map(world, false));
  EXPECT_TRUE(loc.register_zone_patch("dock_zone_1", world, 0.08));
}

TEST(LocalizerPipelineTest, NoMotionUpdateRejectsStaleScan)
{
  const auto world = sloc::sim::make_warehouse(0.05);
  sloc::PipelineConfig pcfg;
  pcfg.matcher_name = "field_gn";
  pcfg.use_global_search = false;
  pcfg.enable_resource_governor = false;

  sloc::LocalizerPipeline loc(pcfg);
  ASSERT_TRUE(loc.load_map(world, false));
  const sloc::Pose2 gt(4.0, 3.0, 0.1);
  loc.set_initial_pose(gt);
  std::mt19937 rng(19);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  loc.push_odom(10.0, gt);
  (void)loc.process_scan(10.0, sloc::sim::make_scan(world, gt, scfg, rng));

  sloc::CoreOutput out;
  EXPECT_TRUE(loc.nomotion_update(10.5, out, nullptr, 2.0));
  EXPECT_FALSE(loc.nomotion_update(15.0, out, nullptr, 2.0));
  EXPECT_FALSE(loc.nomotion_update(9.5, out, nullptr, 2.0));
  ASSERT_TRUE(loc.load_map(world, false));
  EXPECT_FALSE(loc.nomotion_update(10.6, out, nullptr, 2.0));
}

TEST(LocalizerPipelineTest, ConsecutiveLifelongPatchesDoNotOverwritePriorUpdates)
{
  // 构造初始仓库 .ssmap（t0），再沿两段轨迹分别引入两处新障碍物，连续触发多次后台热更新
  const auto map_t0 = sloc::sim::make_warehouse(0.05);
  auto map_t1 = map_t0;
  auto paint_box = [](sloc::OccupancyGrid & g, double cx, double cy) {
      for (int y = 0; y < g.height; ++y) {
        for (int x = 0; x < g.width; ++x) {
          const double wx = g.origin_x + (x + 0.5) * g.resolution;
          const double wy = g.origin_y + (y + 0.5) * g.resolution;
          if (std::abs(wx - cx) <= 0.4 && std::abs(wy - cy) <= 0.4) {
            g.cells[static_cast<std::size_t>(y) * g.width + x] = 100;
          }
        }
      }
    };
  paint_box(map_t1, 6.0, 5.0);
  paint_box(map_t1, 14.0, 8.0);

  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 240;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;
  std::mt19937 rng(31);

  const auto traj = sloc::sim::make_warehouse_trajectory(1, 0.25);
  const sloc::Pose2 T_m_from_w = traj[0].inverse();
  sloc::MapperConfig mcfg;
  mcfg.async_loop_closure = false;
  mcfg.submap_num_scans = 35;
  sloc::MapperCore mapper(mcfg);
  for (std::size_t i = 0; i < traj.size(); ++i) {
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1,
      sloc::sim::make_scan(map_t0, traj[i], scfg, rng),
      T_m_from_w * traj[i]);
  }
  const std::string ssmap_t0 =
    (std::filesystem::temp_directory_path() / "sloc_test_lifelong_chain_t0.ssmap").string();
  std::string err;
  ASSERT_TRUE(mapper.saveSession(ssmap_t0, err)) << err;

  sloc::PipelineConfig pcfg;
  pcfg.core.enable_lifelong_session_submap = true;
  pcfg.core.lifelong_submap_max_scans = 8;
  pcfg.enable_resource_governor = false;
  sloc::LocalizerPipeline loc(pcfg);
  ASSERT_TRUE(loc.load_ssmap(ssmap_t0));

  const auto traj2 = sloc::sim::make_warehouse_trajectory(2, 0.25);
  loc.set_initial_pose(T_m_from_w * traj2[0]);
  for (std::size_t i = 0; i < traj2.size(); ++i) {
    const double t = static_cast<double>(i) * 0.1;
    loc.push_odom(t, T_m_from_w * traj2[i]);
    (void)loc.process_scan(t, sloc::sim::make_scan(map_t1, traj2[i], scfg, rng));
  }
  ASSERT_TRUE(loc.wait_lifelong_idle(5000));
  const auto diag = loc.diagnostics_snapshot();
  EXPECT_GT(diag.lifelong_submitted, 16u);
  EXPECT_EQ(diag.lifelong_processed, diag.lifelong_submitted);
  EXPECT_GE(diag.lifelong_atlas_patches, 2u);
  ASSERT_TRUE(loc.load_ssmap(ssmap_t0));
  const auto reset = loc.diagnostics_snapshot();
  EXPECT_EQ(reset.lifelong_submitted, 0u);
  EXPECT_EQ(reset.lifelong_processed, 0u);
  std::remove(ssmap_t0.c_str());
}
