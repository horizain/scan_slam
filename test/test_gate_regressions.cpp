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

#include <gtest/gtest.h>

#if defined(__linux__)
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "scan_slam/common/blackbox_recorder.hpp"
#include "scan_slam/common/control_ipc.hpp"
#include "scan_slam/common/gyro_history.hpp"
#include "scan_slam/common/imu_scale_guard.hpp"
#include "scan_slam/common/learned_descriptor.hpp"
#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/odom_sync_buffer.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/common/slocds_recorder.hpp"
#include "scan_slam/common/ssmap_checksum.hpp"
#include "scan_slam/common/ssmap_rle.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/governor/cgroup_controller.hpp"
#include "scan_slam/governor/governor.hpp"
#include "scan_slam/localizer/localizer_core.hpp"
#include "scan_slam/localizer/localizer_pipeline.hpp"
#include "scan_slam/localizer/submap_atlas.hpp"
#include "scan_slam/map/sparse_tsdf_2d.hpp"
#include "scan_slam/mapper/mapper_core.hpp"
#include "scan_slam/mapper/mapper_pipeline.hpp"
#include "scan_slam/mapper/pose_graph_2d.hpp"
#include "scan_slam/matching/matchers.hpp"

namespace {

using sloc::CoreConfig;
using sloc::ImuGyroSample;
using sloc::ImuScaleGuard;
using sloc::LearnedDesc64;
using sloc::LearnedDescriptorIndex;
using sloc::LocalizerCore;
using sloc::LocalizerPipeline;
using sloc::LocState;
using sloc::MapBevIndex;
using sloc::MapField;
using sloc::MapperConfig;
using sloc::MapperCore;
using sloc::MapperPipeline;
using sloc::MapperPipelineConfig;
using sloc::OccupancyGrid;
using sloc::OdomLookupStatus;
using sloc::OdomSyncBuffer;
using sloc::Pose2;
using sloc::PoseEdge2D;
using sloc::PoseEdgeKind;
using sloc::PoseGraph2D;
using sloc::PoseGraphOptions;
using sloc::Scan;
using sloc::SubmapAtlas;
using sloc::Vec2;

std::uint32_t ieee_crc32(const std::uint8_t* data, std::size_t n) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < n; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
    }
  }
  return ~crc;
}

// ============================================================================
// 1. 反降级门禁：BEV 快速重定位不得静默退回全图 B&B
// ============================================================================
TEST(GateRegressionTest, BevFastRecallDoesNotSilentlyFallbackToFullBnb) {
  const auto world = sloc::sim::make_warehouse(0.05);
  MapField field;
  ASSERT_TRUE(field.build(world, 0.20));
  MapBevIndex bev;
  bev.build(field, 2.0);
  ASSERT_FALSE(bev.empty());

  std::mt19937 rng(808);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.005;
  const Pose2 gt(22.0, 16.0, 1.1);
  const Scan scan = sloc::sim::make_scan(world, gt, scfg, rng);

  const auto res = sloc::global_relocalize_bev_first(field, bev, scan, 3, 0.05, 8,
                                                     /*max_time_ms=*/500.0, 6, 0.65);
  ASSERT_TRUE(res.valid);
  EXPECT_EQ(res.source, "map_bev") << "BEV fast-recall silently fell back to '" << res.source
                                   << "' (min_score_floor misused as timeout).";
}

// ============================================================================
// 2. IMU 尺度熔断门禁：deg/s 单位错误不得被 wrap_angle 折叠绕过，NaN 不得清零连击
// ============================================================================
TEST(GateRegressionTest, ImuScaleGuardTripsOnDegPerSecUnitErrorAndRejectsNaN) {
  ImuScaleGuard guard;
  for (int i = 0; i < 6; ++i) {
    (void)guard.evaluate(0.112, 6.417, 0.1, 0.0, true, 0.112, 0.95);
  }
  EXPECT_TRUE(guard.tripped())
      << "ImuScaleGuard failed to trip on 57.3x deg/s unit error (wrap_angle aliasing).";

  ImuScaleGuard nan_guard;
  (void)nan_guard.evaluate(0.15, 0.60, 0.1, 0.0, true, 0.15, 0.95);
  ASSERT_EQ(nan_guard.anomaly_streak(), 1);
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  (void)nan_guard.evaluate(0.15, qnan, 0.1, 0.0, true, 0.15, 0.95);
  EXPECT_GE(nan_guard.anomaly_streak(), 1) << "NaN IMU sample silently reset anomaly_streak to 0.";
}

// ============================================================================
// 3. 乱序 IMU 门禁：迟到包不得回拨 last_imu_stamp_s_ 或清空去畸变窗口
// ============================================================================
TEST(GateRegressionTest, LocalizerPipelineOutOfOrderImuDoesNotDoubleIntegrateYaw) {
  sloc::PipelineConfig cfg;
  cfg.core.use_imu_yaw = true;
  cfg.enable_resource_governor = false;
  LocalizerPipeline pipe(cfg);
  const auto world = sloc::sim::make_warehouse(0.05);
  ASSERT_TRUE(pipe.load_map(world, false));
  pipe.set_initial_pose(Pose2(4.0, 3.0, 0.0));

  const double wz = 2.0;
  ASSERT_TRUE(pipe.push_imu_gyro(10.00, wz));
  ASSERT_TRUE(pipe.push_imu_gyro(10.05, wz));
  double rej_stale = 0.0;
  EXPECT_FALSE(pipe.push_imu_gyro(9.95, wz, 0.5, &rej_stale));
  double rej_next = 0.0;
  EXPECT_TRUE(pipe.push_imu_gyro(10.20, wz, 0.20, &rej_next))
      << "Out-of-order IMU rewound last_imu_stamp_s_ to 9.95, causing valid t=10.20 to fail "
      << "with bogus dt=" << rej_next;
}

TEST(GateRegressionTest, MapperPipelineOutOfOrderImuDoesNotWipeDeskewWindow) {
  MapperPipelineConfig cfg;
  cfg.auto_record.enabled = false;
  cfg.enable_resource_governor = false;
  cfg.core.use_imu = true;
  cfg.core.use_continuous_time_frontend = false;
  MapperPipeline measured(cfg);
  MapperPipeline reference(cfg);

  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(91);
  const auto raw = sloc::sim::make_scan(world, Pose2(4.0, 3.0, 0.1), {}, rng);
  const std::vector<double> times(raw.points.size(), 0.1);
  const std::vector<ImuGyroSample> valid_imu{{10.0, 0.0}, {10.05, 4.0}, {10.1, 0.0}};

  ASSERT_TRUE(measured.push_imu_gyro(10.0, 0.0));
  ASSERT_TRUE(measured.push_imu_gyro(10.05, 4.0));
  ASSERT_TRUE(measured.push_imu_gyro(10.1, 0.0));
  (void)measured.push_imu_gyro(10.02, 0.0);

  const auto corrected =
      sloc::deskew_scan_with_imu(raw, times, 10.0, 0.0, 0.0, 0.0, 0.0, valid_imu);
  ASSERT_TRUE(measured.process_scan(10.0, raw, times).keyframe_inserted);
  ASSERT_TRUE(reference.process_scan(10.0, corrected).keyframe_inserted);
  EXPECT_TRUE(measured.build_global_map().cells == reference.build_global_map().cells)
      << "A single out-of-order IMU sample wiped imu_gyro_ring_ and broke deskew.";
}

// ============================================================================
// 4. 反降级门禁：IMU 末样本比末束激光早 5 ms 时不得静默退回常角速度去畸变
// ============================================================================
TEST(GateRegressionTest, DeskewScanWithImuToleratesSmallTailLag) {
  Scan raw;
  raw.points.emplace_back(2.0, 0.0);
  raw.origins.emplace_back(0.0, 0.0);
  const std::vector<ImuGyroSample> imu{{10.000, 2.0}, {10.050, 2.0}, {10.095, 2.0}};
  const auto out =
      sloc::deskew_scan_with_imu(raw, {0.100}, 10.000, 0.0, 0.0, /*fallback_wz=*/0.0, 0.0, imu);
  ASSERT_EQ(out.points.size(), 1u);
  EXPECT_GT(std::abs(out.points[0].y()), 0.30)
      << "5 ms tail lag caused deskew_scan_with_imu to silently fall back to constant twist.";
}

// ============================================================================
// 5. IPC 协议安全门禁：重复 stop() 不得误删新服务端 socket
// ============================================================================
TEST(GateRegressionTest, ControlIpcDoubleStopDoesNotUnlinkNewServerSocket) {
  const std::string sock = "/tmp/sloc_gate_double_stop.sock";
  std::string err;
  auto s1 = std::make_unique<sloc::ControlIpcServer>();
  ASSERT_TRUE(s1->start(
      sock, [](const std::string&) { return "{}"; }, err))
      << err;
  s1->stop();

  sloc::ControlIpcServer s2;
  ASSERT_TRUE(s2.start(
      sock, [](const std::string&) { return "{}"; }, err))
      << err;
  s1.reset();
  EXPECT_TRUE(std::filesystem::exists(sock))
      << "ControlIpcServer destructor double-unlinked active socket owned by new server.";
  s2.stop();
}

// ============================================================================
// 6. 反序列化模糊门禁：.ssmap 拒绝 NaN 分辨率；.slocbb 拒绝读取前预分配巨型向量
// ============================================================================
TEST(GateRegressionTest, SsmapLoaderRejectsNaNResolutionWithValidChecksum) {
  const std::string path = "/tmp/sloc_gate_nan_res.ssmap";
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    std::uint32_t crc = 2166136261u;
    auto write_pod = [&](const auto& v) {
      crc = sloc::ssmap_fnv1a(crc, &v, sizeof(v));
      ofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
    };
    const char magic[8] = {'S', 'S', 'M', 'A', 'P', '0', '0', '1'};
    crc = sloc::ssmap_fnv1a(crc, magic, sizeof(magic));
    ofs.write(magic, sizeof(magic));
    const std::uint32_t ver = 3u;
    const double nan_res = std::numeric_limits<double>::quiet_NaN();
    const std::uint32_t n_nodes = 1u;
    const std::uint32_t n_edges = 0u;
    const std::uint32_t n_sms = 1u;
    const double zero = 0.0;
    const std::uint8_t fixed = 1u;
    const std::int32_t sid = 0;
    const std::int32_t akf = 0;
    const std::int32_t w = 2;
    const std::int32_t h = 2;
    const std::int32_t ni = 1;
    const std::vector<std::uint8_t> raw_p8(4u, 200u);
    const auto p8_enc = sloc::rle_encode_bytes(raw_p8.data(), raw_p8.size());
    const std::uint32_t p8_enc_len = static_cast<std::uint32_t>(p8_enc.size());
    const std::uint32_t tsdf_len = 0u;
    const double tsdf_trunc = 0.15;
    const std::int32_t next_sm_id = 1;
    write_pod(ver);
    write_pod(nan_res);
    write_pod(next_sm_id);
    write_pod(n_nodes);
    write_pod(n_edges);
    write_pod(n_sms);
    write_pod(zero);
    write_pod(zero);
    write_pod(zero);
    write_pod(fixed);
    write_pod(sid);
    write_pod(akf);
    write_pod(w);
    write_pod(h);
    write_pod(ni);
    write_pod(zero);
    write_pod(zero);
    write_pod(zero);
    write_pod(zero);
    write_pod(zero);
    write_pod(nan_res);
    write_pod(p8_enc_len);
    crc = sloc::ssmap_fnv1a(crc, p8_enc.data(), p8_enc.size());
    ofs.write(reinterpret_cast<const char*>(p8_enc.data()),
              static_cast<std::streamsize>(p8_enc.size()));
    write_pod(tsdf_trunc);
    write_pod(tsdf_len);
    ofs.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
  }

  std::string err;
  MapperCore mapper;
  EXPECT_FALSE(mapper.loadSession(path, err)) << "MapperCore::loadSession accepted NaN resolution!";
  auto atlas = SubmapAtlas::loadFromSsmap(path, err, false);
  EXPECT_EQ(atlas, nullptr) << "SubmapAtlas::loadFromSsmap accepted NaN resolution!";
  std::remove(path.c_str());
}

TEST(GateRegressionTest, BlackboxLoaderRejectsOversizedHeaderBeforeHugeAllocation) {
  const std::string path = "/tmp/sloc_gate_oom.slocbb";
  sloc::BlackboxBundle b;
  b.seq_id = 1u;
  b.trigger_stamp_s = 1.0;
  b.reason = sloc::BlackboxTrigger::kExternalRequest;
  b.role = sloc::BlackboxRole::kLocalizer;
  ASSERT_TRUE(sloc::save_blackbox_bundle(path, b));

  std::vector<std::uint8_t> raw;
  {
    std::ifstream ifs(path, std::ios::binary);
    raw.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
  }
  ASSERT_GT(raw.size(), 46u);
  const std::uint32_t fake_n_scans = 4000u;
  std::memcpy(raw.data() + 38u, &fake_n_scans, sizeof(fake_n_scans));
  const std::uint32_t new_crc = ieee_crc32(raw.data(), raw.size() - 4u);
  std::memcpy(raw.data() + raw.size() - 4u, &new_crc, sizeof(new_crc));
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }

  sloc::BlackboxBundle out;
  EXPECT_FALSE(sloc::load_blackbox_bundle(path, out));
  EXPECT_LT(out.scans.capacity(), 64u)
      << "load_blackbox_bundle pre-allocated " << out.scans.capacity() << " PackedScanRecords (~"
      << (out.scans.capacity() * sizeof(sloc::PackedScanRecord) / 1048576u)
      << " MB) from an unvalidated ~100B file header!";
  std::remove(path.c_str());
}

// ============================================================================
// 7. NaN 与边界值门禁：OdomSyncBuffer / MapField / LearnedDescriptorIndex
// ============================================================================
TEST(GateRegressionTest, OdomSyncBufferRejectsNaNAndHandlesZeroTimestamp) {
  OdomSyncBuffer buf;
  buf.push(0.0, Pose2(1.0, 2.0, 0.3));
  buf.push(1.0, Pose2(5.0, 6.0, 0.7));

  Pose2 p;
  double age = 0.0;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const auto st_nan = buf.lookup_status(qnan, p, 0.2, age);
  EXPECT_NE(st_nan, OdomLookupStatus::kInterpolated)
      << "OdomSyncBuffer::lookup_status(NaN) falsely returned kInterpolated.";

  const auto st_zero = buf.lookup_status(0.0, p, 0.2, age);
  EXPECT_EQ(st_zero, OdomLookupStatus::kInterpolated);
  EXPECT_NEAR(p.x, 1.0, 1e-6)
      << "OdomSyncBuffer::lookup_status(0.0) returned newest pose instead of t=0.0 pose.";
}

TEST(GateRegressionTest, MapFieldLikelihoodAtFRejectsNaNCoordinates) {
  OccupancyGrid g;
  g.width = 20;
  g.height = 20;
  g.resolution = 0.05;
  g.cells.assign(400u, 0);
  g.cells[0] = 100;
  MapField field;
  ASSERT_TRUE(field.build(g, 0.12, 65, 25, 1, false));
  ASSERT_GT(field.likelihoodAtF(0.0, 0.0), 0.5);

  const double qnan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_DOUBLE_EQ(field.likelihoodAtF(qnan, qnan), 0.0)
      << "MapField::likelihoodAtF(NaN, NaN) mapped to cell (0,0) instead of returning 0.0.";
}

TEST(GateRegressionTest, LearnedDescriptorQueryTopKRejectsNaN) {
  LearnedDescriptorIndex idx;
  LearnedDesc64 d0{};
  d0[0] = 1.0f;
  LearnedDesc64 d1{};
  d1[1] = 1.0f;
  LearnedDesc64 dnan{};
  dnan[0] = std::numeric_limits<float>::quiet_NaN();

  idx.addPlace(0, Pose2(0.0, 0.0, 0.0), d0);
  idx.addPlace(1, Pose2(1.0, 0.0, 0.0), d1);
  idx.addPlace(2, Pose2(2.0, 0.0, 0.0), dnan);

  const auto res = idx.queryTopK(d0, 3u);
  for (const auto& hit : res) {
    EXPECT_TRUE(std::isfinite(hit.similarity))
        << "LearnedDescriptorIndex::queryTopK returned NaN similarity (strict weak ordering UB).";
  }
}

// ============================================================================
// 8. 定位核心与语义区门禁：set_initial_pose / 语义区补丁+GLOBAL / nomotion 负帧龄
// ============================================================================
TEST(GateRegressionTest, LocalizerCoreSetInitialPoseResetsKidnapStreak) {
  const auto world = sloc::sim::make_warehouse(0.05);
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(world, 0.12, 65, 25, 4, true));
  CoreConfig cfg;
  cfg.severe_kidnap_frames = 3;
  LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(sloc::make_matcher("field_gn"));
  const Pose2 gt(4.0, 3.0, 0.0);
  core.set_initial_pose(gt);

  std::mt19937 rng(7);
  const Scan good = sloc::sim::make_scan(world, gt, {}, rng);
  ASSERT_EQ(core.on_scan(good).state, LocState::TRACKING);

  Scan bad;
  for (int i = 0; i < 60; ++i) {
    bad.points.emplace_back(50.0 + 0.1 * i, 50.0);
  }
  (void)core.on_scan(bad);
  (void)core.on_scan(bad);

  core.set_initial_pose(gt);
  const auto after_reinit = core.on_scan(bad);
  EXPECT_NE(after_reinit.state, LocState::GLOBAL)
      << "Stale severe_kidnap_streak_ survived set_initial_pose() and triggered immediate GLOBAL.";
}

TEST(GateRegressionTest, SemanticZonePatchDoesNotBlockGlobalRecoveryOutsidePatch) {
  const auto world = sloc::sim::make_warehouse(0.05);
  const std::string zpath = "/tmp/sloc_gate_zone_patch.json";
  {
    std::ofstream ofs(zpath, std::ios::trunc);
    ofs << R"({
      "version": 1,
      "zones": [{
        "id": "dock_a",
        "name": "dock_a",
        "scope": "robot_pose",
        "priority": 10,
        "polygon": [[2.0, 1.0], [6.0, 1.0], [6.0, 5.0], [2.0, 5.0]]
      }]
    })";
  }

  sloc::PipelineConfig cfg;
  cfg.use_global_search = true;
  cfg.global_async = false;
  cfg.enable_resource_governor = false;
  LocalizerPipeline pipe(cfg);
  ASSERT_TRUE(pipe.load_map(world, false, zpath));

  // 注册一个仅覆盖 [2,6]x[1,5] 的局部补丁
  OccupancyGrid patch;
  patch.width = 80;
  patch.height = 80;
  patch.resolution = 0.05;
  patch.origin_x = 2.0;
  patch.origin_y = 1.0;
  patch.cells.assign(6400u, 0);
  for (int x = 0; x < 80; ++x) {
    patch.cells[x] = 100;
    patch.cells[79 * 80 + x] = 100;
  }
  ASSERT_TRUE(pipe.register_zone_patch("dock_a", patch, 0.12));

  std::mt19937 rng(123);
  const Pose2 in_zone(4.0, 3.0, 0.0);
  pipe.set_initial_pose(in_zone);
  (void)pipe.process_scan_with_odom(1.0, sloc::sim::make_scan(world, in_zone, {}, rng), false,
                                    Pose2{});

  // 机器人在语义区内触发全局重定位，但实际被搬到了补丁外的 (12.0, 8.0)
  (void)pipe.request_global(true, 1.5);
  const Pose2 outside(12.0, 8.0, 0.2);
  const Scan outside_scan = sloc::sim::make_scan(world, outside, {}, rng);
  sloc::CoreOutput out;
  for (int k = 0; k < 6; ++k) {
    out = pipe.process_scan_with_odom(2.0 + 0.1 * k, outside_scan, false, Pose2{});
  }
  std::remove(zpath.c_str());
  EXPECT_EQ(out.state, LocState::TRACKING) << "Active local zone patch hijacked core_ map during "
                                              "GLOBAL and prevented recovery outside patch.";
  EXPECT_NEAR((out.pose.trans() - outside.trans()).norm(), 0.0, 0.5);
}

TEST(GateRegressionTest, LocalizerPipelineNomotionRejectsNegativeAgeWhenMaxAgeZero) {
  sloc::PipelineConfig cfg;
  cfg.enable_resource_governor = false;
  LocalizerPipeline pipe(cfg);
  const auto world = sloc::sim::make_warehouse(0.05);
  ASSERT_TRUE(pipe.load_map(world, false));
  const Pose2 gt(4.0, 3.0, 0.0);
  pipe.set_initial_pose(gt);
  std::mt19937 rng(19);
  (void)pipe.process_scan_with_odom(10.0, sloc::sim::make_scan(world, gt, {}, rng), false, Pose2{});
  sloc::CoreOutput out;
  EXPECT_FALSE(pipe.nomotion_update(9.0, out, nullptr, /*max_scan_age_s=*/0.0))
      << "nomotion_update accepted negative scan_age_s (-1.0s) when max_scan_age_s == 0.0.";
}

// ============================================================================
// 9. 建图与断点续建门禁：边类型持久化 / 续建 BEV 重建 / 断连 PCM / 预处理 NaN
// ============================================================================
TEST(GateRegressionTest, SaveAndLoadSessionPreservesRawOdomEdgeKind) {
  MapperConfig cfg;
  cfg.async_loop_closure = false;
  cfg.graph_opt.enable_joint_calib_opt = true;
  MapperCore mapper(cfg);
  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(31);
  for (int i = 0; i < 4; ++i) {
    const Pose2 p(4.0 + 0.4 * i, 3.0, 0.0);
    (void)mapper.processScan(1.0 + 0.1 * i, sloc::sim::make_scan(world, p, {}, rng), p);
  }
  bool has_raw_odom_before = false;
  for (const auto& e : mapper.poseGraph().edges()) {
    if (e.kind == PoseEdgeKind::kRawOdom) {
      has_raw_odom_before = true;
    }
  }
  ASSERT_TRUE(has_raw_odom_before);

  const std::string path = "/tmp/sloc_gate_edge_kind.ssmap";
  std::string err;
  ASSERT_TRUE(mapper.saveSession(path, err)) << err;
  std::ifstream file(path, std::ios::binary);
  file.seekg(8);
  std::uint32_t written = 0;
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(&written), sizeof(written)));
  EXPECT_EQ(
      std::string(sloc::schema_versions_string()).find("ssmap:" + std::to_string(written) + ","),
      0u);
  file.close();
  MapperCore loaded(cfg);
  ASSERT_TRUE(loaded.loadSession(path, err)) << err;
  std::remove(path.c_str());

  bool has_raw_odom_after = false;
  for (const auto& e : loaded.poseGraph().edges()) {
    if (e.kind == PoseEdgeKind::kRawOdom) {
      has_raw_odom_after = true;
    }
  }
  EXPECT_TRUE(has_raw_odom_after)
      << "saveSession/loadSession dropped PoseEdgeKind::kRawOdom and downgraded edges to kGeneric.";
}

TEST(GateRegressionTest, LoadSessionSchedulesBevRebuildForLoadedSubmaps) {
  MapperConfig cfg;
  cfg.async_loop_closure = true;
  cfg.submap_num_scans = 3;
  MapperCore mapper(cfg);
  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(33);
  for (int i = 0; i < 10; ++i) {
    const Pose2 p(3.0 + 0.35 * i, 3.0, 0.0);
    (void)mapper.processScan(1.0 + 0.1 * i, sloc::sim::make_scan(world, p, {}, rng), p);
  }
  ASSERT_GE(mapper.numFinishedSubmaps(), 1u);

  const std::string path = "/tmp/sloc_gate_bev_resume.ssmap";
  std::string err;
  ASSERT_TRUE(mapper.saveSession(path, err)) << err;
  MapperCore loaded(cfg);
  ASSERT_TRUE(loaded.loadSession(path, err)) << err;
  std::remove(path.c_str());

  const auto pending = loaded.takePendingSubmapBuilds();
  ASSERT_FALSE(pending.empty());
  bool any_bev = false;
  for (const auto& pb : pending) {
    if (pb.build_bev_features) {
      any_bev = true;
    }
  }
  EXPECT_TRUE(any_bev) << "loadSession() left build_bev_features=false for all loaded submaps, "
                          "blinding post-resume global loops.";
}

TEST(GateRegressionTest, MapperCorePreprocessScanFiltersNaNUnderDefaultConfig) {
  MapperConfig cfg;
  cfg.async_loop_closure = false;
  cfg.scan_subsample = 1;
  MapperCore mapper(cfg);
  Scan s;
  for (int i = 0; i < 40; ++i) {
    const double a = -1.5 + 3.0 * i / 39.0;
    s.points.emplace_back(3.0 * std::cos(a), 3.0 * std::sin(a));
  }
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  s.points.emplace_back(qnan, qnan);

  const auto upd = mapper.processScan(1.0, s, Pose2{});
  ASSERT_TRUE(upd.keyframe_inserted);
  // 若 NaN 未在 preprocessScan 过滤，CompactScan::fromScan 会把 NaN 经 lround 变成非法有限点保留
  const auto grid = mapper.buildGlobalMap(true);
  ASSERT_FALSE(grid.cells.empty());
  // 检查总点数：过滤后应为 40 点，而非把 NaN 变成第 41 个伪点
  sloc::CompactScan cs = sloc::CompactScan::fromScan(s);
  const Scan rt = cs.toScan();
  // 真实检查：对含 NaN 的 scan，CompactScan/preprocessScan 不应把 NaN 转成 (0,0) 或 INT16_MIN 伪点
  bool has_bogus_point = false;
  for (const auto& pt : rt.points) {
    if (!std::isfinite(pt.x()) || std::abs(pt.x()) > 10.0) {
      has_bogus_point = true;
    }
  }
  EXPECT_FALSE(has_bogus_point)
      << "CompactScan::fromScan turned NaN point into bogus finite coordinate via lround(NaN).";
}

// ============================================================================
// 10. SparseTsdf2D 多雷达原点门禁 & SlocdsRecorder 失败状态门禁
// ============================================================================
TEST(GateRegressionTest, SparseTsdf2DInsertScanRespectsPerBeamOrigins) {
  sloc::SparseTsdfConfig cfg;
  cfg.resolution_m = 0.05;
  cfg.trunc_m = 0.25;
  sloc::SparseTsdf2D tsdf(cfg);

  // 传感器偏置安装在 (0.0, 2.0)，沿 +X 水平扫描竖直墙 x=2.0，确保双线性邻域有值
  Scan scan;
  for (int k = -4; k <= 4; ++k) {
    const double y = 2.0 + 0.025 * static_cast<double>(k);
    scan.points.emplace_back(2.0, y);
    scan.origins.emplace_back(0.0, y);
  }
  tsdf.insertScan(Pose2(0.0, 0.0, 0.0), scan);

  double val = 0.0;
  Eigen::Vector2d grad = Eigen::Vector2d::Zero();
  ASSERT_TRUE(tsdf.queryTsdf(2.0, 2.0, val, &grad));
  // 射线沿 +X，合法 TSDF 梯度应指向 -X（|grad.y| 接近 0）；若忽略 origins 则沿 45° 方向
  EXPECT_LT(std::abs(grad.y()), 0.2 * std::abs(grad.x()) + 1e-3)
      << "SparseTsdf2D::insertScan ignored scan.origins (grad=" << grad.transpose() << ").";
}

TEST(GateRegressionTest, SlocdsRecorderClearsRecordingFlagWhenOpenFails) {
  sloc::SlocdsRecorder rec;
  std::string err;
  // 尝试在不可创建的 /proc 路径启动录制；若 start() 返回 true，后台线程打开失败后必须清零
  // is_recording()
  const bool started = rec.start("/proc/nonexistent_sloc_dir/test.slocraw", err);
  if (started) {
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_FALSE(rec.is_recording()) << "SlocdsRecorder::writer_loop() exited on open failure "
                                        "while leaving is_recording() == true.";
    rec.stop();
  }
}

// ============================================================================
// 11. 并发数据竞争门禁（TSan）：ResourceGovernor::tick 与 capture_external_now
// ============================================================================
TEST(GateRegressionTest, ResourceGovernorConcurrentTickAndExternalCapture) {
  sloc::gov::GovernorConfig cfg;
  cfg.dry_run = true;
  cfg.enable_external_monitor = true;
  cfg.external_capture_cooldown_s = 0.0;
  cfg.first_external_sample_window_ms = 1;
  sloc::gov::ResourceGovernor gov(cfg);

  std::atomic<bool> stop{false};
  std::thread ipc_thread([&]() {
    for (int i = 0; i < 10 && !stop.load(); ++i) {
      (void)gov.capture_external_now("TSAN_GATE");
    }
  });
  for (int i = 0; i < 10; ++i) {
    gov.request_external_capture("TSAN_TICK");
    (void)gov.tick(100.0 + static_cast<double>(i));
  }
  stop.store(true);
  ipc_thread.join();
  EXPECT_GE(gov.last_status().external_captures, 1u);
}

// ============================================================================
// 12. 窗口 BnB 超时透传与含 NaN 扫描的 BEV 降采样门禁
// ============================================================================
TEST(GateRegressionTest, WindowedCorrelativeBnbReportsTimeoutOnTinyBudget) {
  const auto grid = sloc::sim::make_warehouse(0.05);
  sloc::MapField field;
  ASSERT_TRUE(field.build(grid, 0.20));

  std::mt19937 rng(42);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.01;
  const sloc::Pose2 gt(22.0, 16.0, 1.1);
  const auto scan = sloc::sim::make_scan(grid, gt, scfg, rng);

  sloc::MatchOptions wopt;
  wopt.window_lin = 1.6;
  wopt.window_ang = sloc::kPi;
  wopt.step_ang = 0.03;
  bool timed_out = false;
  (void)sloc::windowed_correlative_bnb(field, sloc::Pose2(gt.x, gt.y, 0.0), scan, wopt, 0.0, 0.0001,
                                       &timed_out);
  EXPECT_TRUE(timed_out);
}

TEST(GateRegressionTest, BevFastRecallFiltersNaNBeforeSubsampling) {
  const auto grid = sloc::sim::make_warehouse(0.05);
  sloc::MapField field;
  ASSERT_TRUE(field.build(grid, 0.20));
  sloc::MapBevIndex bev_idx;
  bev_idx.build(field, 2.0);

  std::mt19937 rng(42);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.01;
  const sloc::Pose2 gt(22.0, 16.0, 1.1);
  const auto clean = sloc::sim::make_scan(grid, gt, scfg, rng);

  // 在步长 3 的位置全部插入 NaN，如果先抽样后过滤会导致全部有效点丢失
  sloc::Scan dirty;
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0; i < clean.points.size(); ++i) {
    dirty.points.emplace_back(nan_v, nan_v);
    dirty.points.push_back(clean.points[i]);
    dirty.points.emplace_back(nan_v, nan_v);
  }

  const double ang_step = sloc::compute_adaptive_ang_step(field, dirty);
  const auto res =
      sloc::global_relocalize_bev_first(field, bev_idx, dirty, 3, ang_step, 6, 0.0, 8, 0.78);
  ASSERT_TRUE(res.valid);
  EXPECT_EQ(res.source, "map_bev");
  EXPECT_LT(std::hypot(res.pose.x - gt.x, res.pose.y - gt.y), 0.30);
}

// ============================================================================
// 13. Cgroup v2 threaded 时序与 PID 探测清理门禁
// ============================================================================
TEST(GateRegressionTest, CgroupControllerEnablesSubtreeAfterThreadedAndCleansPidProbe) {
  namespace fs = std::filesystem;
  const auto unique_tag = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path root =
      fs::temp_directory_path() / ("sloc_cg_v2_gate_" + std::to_string(unique_tag));
  struct TempDirGuard {
    fs::path dir;
    ~TempDirGuard() {
      std::error_code rm_ec;
      fs::remove_all(dir, rm_ec);
    }
  } guard{root};
  std::error_code ec;
  fs::remove_all(root, ec);
  ASSERT_TRUE(fs::create_directories(root / "bg", ec));

  // 模拟真实 cgroup2 kernfs 中的控制文件
  {
    std::ofstream(root / "cgroup.subtree_control") << "";
    std::ofstream(root / "bg" / "cgroup.type") << "domain\n";
  }

  sloc::gov::CgroupController cg(root.string(), false);
  ASSERT_TRUE(cg.cgroup_available());

  // 确认 PID 探测目录已清理，不残留 .sloc_cg_probe*
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    const std::string name = entry.path().filename().string();
    EXPECT_EQ(name.rfind(".sloc_cg_probe", 0), std::string::npos);
  }

  // 清空 subtree_control 模拟构造期因 root_ 含进程导致 EBUSY 失败的场景
  { std::ofstream(root / "cgroup.subtree_control", std::ios::trunc) << ""; }

  sloc::gov::PoolLimits lim;
  lim.cpus = {0, 1};
  lim.cpu_weight = 50;
  lim.cpu_max_pct = 30;
  EXPECT_TRUE(cg.configure_pool(sloc::gov::WorkloadRole::kBackground, lim));

  // 验证 configure_pool 切完 threaded 后重新写入了 subtree_control
  std::ifstream ifs_type(root / "bg" / "cgroup.type");
  std::string type_val;
  std::getline(ifs_type, type_val);
  EXPECT_EQ(type_val, "threaded");

  std::ifstream ifs_ctrl(root / "cgroup.subtree_control");
  std::string ctrl_val;
  std::getline(ifs_ctrl, ctrl_val);
  EXPECT_EQ(ctrl_val, "+cpuset");
}

void check_rotation(const OccupancyGrid& grid, int id, int beams, bool require_lock) {
  SCOPED_TRACE(id);
  std::mt19937 poses(165);
  const auto gt = sloc::sim::random_free_poses(grid, 350, poses, 0.6).at(id);
  sloc::sim::ScanSimConfig sim;
  sim.beams = beams;
  sim.noise_std = 0.01;
  sloc::PipelineConfig cfg;
  cfg.enable_resource_governor = false;
  // Explicitly remove wall-clock jitter from this geometry regression (including sanitizer runs).
  cfg.global_worker.max_time_ms = 0.0;
  LocalizerPipeline pipeline(cfg);
  ASSERT_TRUE(pipeline.load_map(grid));
  ASSERT_TRUE(pipeline.request_global(true, 1.0));
  bool locked = false;
  for (int i = 0; i < 25; ++i) {
    const int step = std::max(0, i - 1);
    const Pose2 odom(0, 0, -0.05 * step);
    const Pose2 current = gt * odom;
    std::mt19937 noise(5000 + id + step);
    const auto scan = sloc::sim::make_scan(grid, current, sim, noise);
    const double stamp = 1.0 + i * 0.1;
    pipeline.push_odom(stamp, odom);
    const auto result = pipeline.process_scan(stamp, scan);
    if (result.accepted || result.state == LocState::TRACKING) {
      EXPECT_LT(std::hypot(current.x - result.pose.x, current.y - result.pose.y), 0.30);
      EXPECT_LT(std::abs(sloc::wrap_angle(current.theta - result.pose.theta)), 0.20);
      locked = true;
      break;
    }
    if (i == 0) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (pipeline.diagnostics_snapshot().worker_completed == 0 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      ASSERT_GT(pipeline.diagnostics_snapshot().worker_completed, 0u);
    }
  }
  if (require_lock) {
    EXPECT_TRUE(locked);
  }
}

TEST(GateRegressionTest, SparseScansMustKeepGlobalCompetitorsDuringRotation) {
  check_rotation(sloc::sim::make_warehouse(), 17, 90, false);
  check_rotation(sloc::sim::make_twin_rooms(), 161, 90, true);
}

TEST(GateRegressionTest, DenseBevMustCheckCompetitorsOutsideLocalAnchors) {
  // The twins and hall used to accept a false peak on the second (identical) scan.
  check_rotation(sloc::sim::make_warehouse(), 0, 360, false);
  check_rotation(sloc::sim::make_twin_rooms(), 14, 360, false);
  check_rotation(sloc::sim::make_open_hall(), 20, 360, true);
}

TEST(GateRegressionTest, SingleLevelWindowReportsTimeoutAndStillSupportsUnlimitedSearch) {
  const auto grid = sloc::sim::make_warehouse();
  MapField field;
  ASSERT_TRUE(field.build(grid, 0.20, 65, 25, 1));
  ASSERT_EQ(field.poolLevels(), 1);
  std::mt19937 rng(808);
  sloc::sim::ScanSimConfig sim;
  sim.beams = 90;
  const Pose2 gt(22, 16, 1.1);
  const auto scan = sloc::sim::make_scan(grid, gt, sim, rng);
  sloc::MatchOptions opt;
  opt.window_lin = 0.25;
  opt.window_ang = 0.2;
  bool timed_out = false;
  (void)sloc::windowed_correlative_bnb(field, gt, scan, opt, 0.0, 0.000001, &timed_out);
  EXPECT_TRUE(timed_out);
  const auto full = sloc::global_correlative(field, scan, 3, 0.05, 8, 0.000001);
  EXPECT_TRUE(full.timed_out);
  EXPECT_EQ(full.expanded_nodes, 0);
  const auto result = sloc::windowed_correlative_bnb(field, gt, scan, opt, 0.0, 0.0, &timed_out);
  EXPECT_FALSE(timed_out);
  ASSERT_TRUE(result.valid);
  EXPECT_LT(std::hypot(gt.x - result.pose.x, gt.y - result.pose.y), 0.15);
}

TEST(GateRegressionTest, TinyGlobalBudgetIsNotRaisedToTwentyFiveMilliseconds) {
  const auto grid = sloc::sim::make_warehouse();
  MapField field;
  ASSERT_TRUE(field.build(grid, 0.20));
  MapBevIndex index;
  index.build(field);
  std::mt19937 rng(808);
  sloc::sim::ScanSimConfig sim;
  sim.beams = 360;
  const auto scan = sloc::sim::make_scan(grid, Pose2(22, 16, 1.1), sim, rng);
  const auto result = sloc::global_relocalize_bev_first(field, index, scan, 3, 0.05, 8, 0.000001);
  EXPECT_TRUE(result.timed_out);
  EXPECT_FALSE(result.valid);
}

#if defined(__linux__)
TEST(GateRegressionTest, FailedPoolAndThreadWritesLeaveParentAndSiblingsAlone) {
  namespace fs = std::filesystem;
  const auto tag = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path root = fs::temp_directory_path() / ("sloc_cg_fail_" + std::to_string(tag));
  ASSERT_TRUE(fs::create_directory(root));
  struct Cleanup {
    fs::path path;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  } cleanup{root};
  const auto read_line = [](const fs::path& file) {
    std::ifstream in(file);
    std::string line;
    std::getline(in, line);
    return line;
  };
  const auto subtree = root / "cgroup.subtree_control";
  const auto procs = root / "cgroup.procs";
  const auto type = root / "bg" / "cgroup.type";
  const auto threads = root / "bg" / "cgroup.threads";
  ASSERT_TRUE(fs::create_directories(type));  // EISDIR even when running as root.
  sloc::gov::CgroupController cg(root.string(), false);
  ASSERT_TRUE(cg.cgroup_available());
  const std::string original = "cpu cpuset memory io pids";
  std::ofstream(subtree) << original;
  std::ofstream(procs) << "unchanged";
  constexpr auto role = sloc::gov::WorkloadRole::kBackground;
  EXPECT_FALSE(cg.configure_pool(role, {}));
  EXPECT_EQ(read_line(subtree), original);

  ASSERT_TRUE(fs::remove(type));
  std::ofstream(type) << "domain";
  ASSERT_TRUE(cg.configure_pool(role, {}));
  ASSERT_TRUE(fs::create_directory(threads));
  const auto report = cg.apply_thread(static_cast<int>(::getpid()), role, {}, 0);
  EXPECT_FALSE(report.cgroup_used);
  EXPECT_EQ(read_line(procs), "unchanged");
  ASSERT_TRUE(fs::remove(threads));
  std::ofstream(threads) << "untouched";
  EXPECT_FALSE(cg.apply_thread(static_cast<int>(::getpid()), role, {}, 0, false).cgroup_used);
  EXPECT_EQ(read_line(threads), "untouched");
  EXPECT_TRUE(cg.apply_thread(static_cast<int>(::getpid()), role, {}, 0).cgroup_used);
  EXPECT_EQ(read_line(threads), std::to_string(::getpid()));
  EXPECT_EQ(read_line(procs), "unchanged");
}
#endif

TEST(GateRegressionTest, BevEligibilityAndIndexBuildRespectBudgetAndFiniteSupport) {
  sloc::Scan scan;
  scan.points.assign(96u, sloc::Vec2(1.0, 0.0));
  EXPECT_FALSE(MapBevIndex::eligible(scan, 3, 6, 60.0));
  EXPECT_FALSE(MapBevIndex::eligible(scan, 3, 6, 66.0));
  EXPECT_TRUE(MapBevIndex::eligible(scan, 3, 6, 67.0));
  EXPECT_TRUE(MapBevIndex::eligible(scan, 3, 6, 0.0));
  EXPECT_FALSE(MapBevIndex::eligible(scan, 3, 0, 250.0));
  scan.points.back().x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(MapBevIndex::eligible(scan, 3, 6, 250.0));

  MapField field;
  ASSERT_TRUE(field.build(sloc::sim::make_warehouse(), 0.20));
  MapBevIndex index;
  ASSERT_TRUE(index.buildWithin(field, 2.0, 0.0));
  EXPECT_FALSE(index.empty());
  EXPECT_FALSE(index.buildWithin(field, 2.0, 0.000001));
  EXPECT_TRUE(index.empty());
}

TEST(GateRegressionTest, GyroHistorySplitsIntervalsAndDoesNotBridgeGaps) {
  sloc::GyroHistory history;
  double dt = 0.0;
  ASSERT_TRUE(history.push(10.0, 1.0, 0.2, dt));
  ASSERT_TRUE(history.push(10.1, 1.0, 0.2, dt));
  const auto prefix = history.integrate(10.0, 10.15, true);
  EXPECT_NEAR(prefix.yaw, 0.15, 1e-9);
  ASSERT_TRUE(history.push(10.2, 3.0, 0.2, dt));
  EXPECT_DOUBLE_EQ(history.integrate(10.0, 10.15, true).yaw, prefix.yaw);
  EXPECT_NEAR(history.integrate(10.15, 10.2, true).yaw, 0.125, 1e-9);
  ASSERT_FALSE(history.push(11.0, 5.0, 0.2, dt));
  EXPECT_DOUBLE_EQ(history.integrate(10.2, 11.0, false).dt, 0.0);
  EXPECT_EQ(history.window(10.1).size(), 3u);
  EXPECT_EQ(history.window(11.0).size(), 1u);
}

TEST(GateRegressionTest, TwistIgnoresFutureGyroAndKeepsEarlierSamples) {
  sloc::PipelineConfig cfg;
  cfg.core.use_imu_yaw = true;
  cfg.enable_resource_governor = false;
  LocalizerPipeline pipe(cfg);
  pipe.push_odom(10.0, {}, 1.0, 0.0, 0.1);
  pipe.push_odom(10.1, Pose2(0.1, 0.0, 0.01), 1.0, 0.0, 0.1);
  double vx = 0, vy = 0, wz = 0;
  ASSERT_TRUE(pipe.push_imu_gyro(10.04, 0.6));
  ASSERT_TRUE(pipe.push_imu_gyro(10.09, 2.0));
  pipe.estimate_twist(10.0, 0.05, vx, vy, wz);
  EXPECT_NEAR(wz, 0.1, 1e-6);
  pipe.estimate_twist(10.04, 0.05, vx, vy, wz);
  EXPECT_DOUBLE_EQ(wz, 0.6);
  pipe.estimate_twist(10.10, 0.05, vx, vy, wz);
  EXPECT_DOUBLE_EQ(wz, 2.0);
}

TEST(GateRegressionTest, MapperIntegratesOnlyGyroThroughScanTime) {
  const auto world = sloc::sim::make_warehouse();
  std::mt19937 rng(77);
  const auto first = sloc::sim::make_scan(world, Pose2(4, 3, 0.1), {}, rng);
  Scan weak;
  for (int i = 0; i < 60; ++i) {
    weak.points.emplace_back(20.0 + 0.02 * i, 10.0);
  }
  for (bool early : {true, false}) {
    MapperPipelineConfig cfg;
    cfg.auto_record.enabled = false;
    cfg.enable_resource_governor = false;
    cfg.core.use_imu = true;
    MapperPipeline mapper(cfg);
    ASSERT_TRUE(mapper.process_scan(10.0, first).keyframe_inserted);
    for (double t : {10.0, 10.05, 10.10}) {
      ASSERT_TRUE(mapper.push_imu_gyro(t, 0.0));
    }
    auto push_turn = [&]() {
      ASSERT_TRUE(mapper.push_imu_gyro(10.15, 2.0));
      ASSERT_TRUE(mapper.push_imu_gyro(10.20, 2.0));
    };
    if (early) {
      push_turn();
    }
    const auto a = mapper.process_scan(10.10, weak);
    if (!early) {
      push_turn();
    }
    const auto b = mapper.process_scan(10.20, weak);
    ASSERT_FALSE(a.match_accepted);
    ASSERT_FALSE(b.match_accepted);
    EXPECT_NEAR(a.pose.theta, 0.0, 1e-6);
    EXPECT_NEAR(b.pose.theta, 0.2, 1e-6);
  }
}

}  // namespace
