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
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/core_api.hpp"

namespace
{

namespace fs = std::filesystem;

struct ScopedTempDir
{
  fs::path path;
  explicit ScopedTempDir(const std::string & name)
  : path(fs::temp_directory_path() / ("sloc_bb_test_" + name))
  {
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path, ec);
  }
  ~ScopedTempDir()
  {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

sloc::Scan make_ring_scan(std::size_t n_pts, double radius)
{
  sloc::Scan s;
  s.points.reserve(n_pts);
  for (std::size_t i = 0; i < n_pts; ++i) {
    const double ang = static_cast<double>(i) * (sloc::kTwoPi / static_cast<double>(n_pts));
    s.points.emplace_back(radius * std::cos(ang), radius * std::sin(ang));
  }
  return s;
}

TEST(BlackboxRecorderTest, BinaryRoundTripAndCorruptRejection)
{
  ScopedTempDir tmp("roundtrip");
  const fs::path bin_path = tmp.path / "sample.slocbb";

  sloc::BlackboxBundle in;
  in.trigger_stamp_s = 123.456;
  in.reason = sloc::BlackboxTrigger::kWallPhysReject;
  in.role = sloc::BlackboxRole::kLocalizer;
  in.seq_id = 7u;
  in.map_hash = "0123456789abcdef";
  in.active_zones = "dock_1";
  in.config_json = "{\"min_score\":0.35}";

  sloc::PackedOdomRecord od;
  od.stamp_s = 123.40;
  od.odom_pose = sloc::Pose2(1.5, -2.25, 0.75);
  od.vx = 0.4f;
  od.vy = -0.05f;
  od.wz = 0.2f;
  od.imu_yaw = 0.78;
  od.has_imu = true;
  in.odoms.push_back(od);
  in.imus.push_back({123.41, 0.21});

  sloc::PackedScanRecord sc;
  sc.stamp_s = 123.456;
  sc.out_pose = sloc::Pose2(1.6, -2.2, 0.76);
  sc.state = sloc::LocState::DEGRADED;
  sc.accepted = false;
  sc.score = 0.12;
  sc.inlier_ratio = 0.79;
  sc.reject_streak = 3;
  sc.diag.reject_flags = sloc::GateFlag::kWallPhys | sloc::GateFlag::kScore;
  sc.diag.raw_score = 0.81;
  sc.diag.raw_inlier = 0.79;
  sc.diag.wall_visibility = 0.15;
  sc.diag.frontier_visibility = 0.92;
  sc.diag.short_ratio = 0.08;
  sc.diag.frontier_ratio = 0.03;
  sc.diag.mahal_dist = 1.42;
  sc.diag.odom_jump = true;
  sc.diag.ekf_update_clamped = true;
  sc.num_points = 3;
  sc.has_intensities = true;
  sc.xy[0] = 1.0f;
  sc.xy[1] = 2.0f;
  sc.xy[2] = -3.5f;
  sc.xy[3] = 4.25f;
  sc.xy[4] = 0.0f;
  sc.xy[5] = -1.25f;
  sc.intensities[0] = 100.0f;
  sc.intensities[1] = 250.5f;
  sc.intensities[2] = 42.0f;
  in.scans.push_back(sc);
  in.faults.push_back(sloc::make_fault(
    123.456, sloc::FaultSource::kLocalizer, sloc::FaultSeverity::kError,
    sloc::FaultCode::kLocGateWallPhys, 0.15, 0.12, "wall contradiction"));

  ASSERT_TRUE(sloc::save_blackbox_bundle(bin_path.string(), in));

  sloc::BlackboxBundle out;
  ASSERT_TRUE(sloc::load_blackbox_bundle(bin_path.string(), out));
  EXPECT_DOUBLE_EQ(out.trigger_stamp_s, in.trigger_stamp_s);
  EXPECT_EQ(out.reason, in.reason);
  ASSERT_EQ(out.odoms.size(), 1u);
  EXPECT_DOUBLE_EQ(out.odoms[0].odom_pose.x, 1.5);
  EXPECT_TRUE(out.odoms[0].has_imu);
  ASSERT_EQ(out.scans.size(), 1u);
  EXPECT_EQ(out.scans[0].state, sloc::LocState::DEGRADED);
  EXPECT_EQ(out.scans[0].diag.reject_flags, sc.diag.reject_flags);
  EXPECT_DOUBLE_EQ(out.scans[0].diag.wall_visibility, 0.15);
  EXPECT_DOUBLE_EQ(out.scans[0].diag.mahal_dist, 1.42);

  EXPECT_EQ(out.role, sloc::BlackboxRole::kLocalizer);
  EXPECT_EQ(out.seq_id, 7u);
  EXPECT_EQ(out.map_hash, "0123456789abcdef");
  EXPECT_EQ(out.config_json, "{\"min_score\":0.35}");
  EXPECT_FLOAT_EQ(out.odoms[0].vx, 0.4f);
  ASSERT_EQ(out.imus.size(), 1u);
  EXPECT_DOUBLE_EQ(out.imus[0].wz, 0.21);
  EXPECT_TRUE(out.scans[0].diag.odom_jump);
  EXPECT_TRUE(out.scans[0].diag.ekf_update_clamped);
  ASSERT_EQ(out.faults.size(), 1u);
  EXPECT_EQ(out.faults[0].code, sloc::FaultCode::kLocGateWallPhys);

  const sloc::Scan unpacked = sloc::unpack_scan(out.scans[0]);
  ASSERT_EQ(unpacked.points.size(), 3u);
  ASSERT_EQ(unpacked.intensities.size(), 3u);
  EXPECT_NEAR(unpacked.points[1].x(), -3.5, 1e-5);
  EXPECT_NEAR(unpacked.points[1].y(), 4.25, 1e-5);
  EXPECT_FLOAT_EQ(unpacked.intensities[1], 250.5f);

  // Single-bit flip anywhere in SLOCBB03 must be caught by CRC32
  {
    std::fstream fio(bin_path, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(fio.is_open());
    fio.seekg(32);
    char b = 0;
    fio.read(&b, 1);
    b ^= 0x01;
    fio.seekp(32);
    fio.write(&b, 1);
  }
  EXPECT_FALSE(sloc::load_blackbox_bundle(bin_path.string(), out));

  // Corrupt magic must fail cleanly
  const fs::path bad_path = tmp.path / "bad.slocbb";
  {
    std::ofstream bad(bad_path, std::ios::binary);
    bad << "NOTMAGIC12345678";
  }
  EXPECT_FALSE(sloc::load_blackbox_bundle(bad_path.string(), out));
}

TEST(BlackboxRecorderTest, CapturesPrePostWindowAndDownsamplesLargeScans)
{
  ScopedTempDir tmp("prepost");
  sloc::BlackboxConfig cfg;
  cfg.output_dir = tmp.path.string();
  cfg.pre_seconds = 1.0;
  cfg.post_seconds = 1.0;
  cfg.scan_hz = 10.0;
  cfg.odom_hz = 20.0;
  cfg.cooldown_s = 10.0;
  cfg.reject_streak_trigger = 5;

  sloc::BlackboxRecorder rec(cfg);
  // 1080-beam scan is stored losslessly (<= kMaxPoints=2048)
  const sloc::Scan big_scan = make_ring_scan(1080, 4.0);

  for (int i = 0; i <= 40; ++i) {
    const double t = 10.0 + 0.1 * i;
    rec.record_odom(t, sloc::Pose2(0.1 * i, 0.0, 0.0), 0.01 * i, true);
    sloc::CoreOutput out;
    out.pose = sloc::Pose2(0.1 * i, 0.0, 0.0);
    out.state = (i == 20) ? sloc::LocState::GLOBAL : sloc::LocState::TRACKING;
    out.accepted = (i != 20);
    out.score = (i == 20) ? 0.10 : 0.90;
    out.inlier_ratio = 0.88;
    out.diag.raw_score = 0.85;
    out.diag.wall_visibility = (i == 20) ? 0.12 : 1.0;
    out.diag.reject_flags = (i == 20) ? sloc::GateFlag::kWallPhys : sloc::GateFlag::kNone;
    rec.record_scan(t, big_scan, out);
  }
  rec.flush_and_wait();

  EXPECT_EQ(rec.dump_count(), 1u);

  std::vector<fs::path> bins;
  std::vector<fs::path> jsons;
  for (const auto & e : fs::directory_iterator(tmp.path)) {
    if (e.path().extension() == ".slocbb") {bins.push_back(e.path());}
    if (e.path().extension() == ".json") {jsons.push_back(e.path());}
  }
  ASSERT_EQ(bins.size(), 1u);
  ASSERT_EQ(jsons.size(), 1u);

  sloc::BlackboxBundle loaded;
  ASSERT_TRUE(sloc::load_blackbox_bundle(bins[0].string(), loaded));
  EXPECT_EQ(loaded.reason, sloc::BlackboxTrigger::kEnterGlobal);
  EXPECT_NEAR(loaded.trigger_stamp_s, 12.0, 1e-6);
  // Pre 1.0s [11.0..12.0] + Post 1.0s [12.0..13.0] at 10Hz => ~21 frames
  EXPECT_GE(loaded.scans.size(), 19u);
  EXPECT_LE(loaded.scans.size(), 22u);
  EXPECT_GE(loaded.odoms.size(), 19u);
  EXPECT_LE(loaded.scans[0].num_points, sloc::PackedScanRecord::kMaxPoints);
  EXPECT_EQ(loaded.scans[0].num_points, 1080u);
  // Chronological order check
  for (std::size_t k = 1; k < loaded.scans.size(); ++k) {
    EXPECT_GT(loaded.scans[k].stamp_s, loaded.scans[k - 1].stamp_s);
  }
}

TEST(BlackboxRecorderTest, GlobalCheckpointsBypassCooldownAndCaptureRecovery)
{
  ScopedTempDir tmp("global_checkpoint");
  sloc::BlackboxConfig cfg;
  cfg.output_dir = tmp.path.string();
  cfg.pre_seconds = 2.0;
  cfg.post_seconds = 30.0;
  cfg.cooldown_s = 60.0;
  sloc::BlackboxRecorder rec(cfg);
  const auto scan = make_ring_scan(100, 4.0);
  sloc::CoreOutput out;
  out.state = sloc::LocState::TRACKING;
  rec.record_scan(10.0, scan, out);
  rec.trigger(10.0, sloc::BlackboxTrigger::kWallPhysReject);
  rec.checkpoint_global(11.0, true);
  rec.flush_and_wait();
  out.state = sloc::LocState::GLOBAL;
  rec.record_odom(12.0, sloc::Pose2(1.0, 2.0, 0.1));
  rec.record_scan(12.0, scan, out);
  rec.record_scan(30.0, scan, out);
  rec.checkpoint_global(31.0, true);
  rec.flush_and_wait();
  rec.record_scan(32.0, scan, out);
  rec.record_scan(40.0, scan, out);
  rec.checkpoint_global(41.0, false);
  rec.flush_and_wait();
  std::vector<sloc::BlackboxBundle> bundles;
  for (const auto & e : fs::directory_iterator(tmp.path)) {
    if (e.path().extension() != ".slocbb") {continue;}
    sloc::BlackboxBundle b;
    ASSERT_TRUE(sloc::load_blackbox_bundle(e.path().string(), b));
    bundles.push_back(std::move(b));
  }
  ASSERT_EQ(bundles.size(), 3u);
  int global_bundles = 0;
  bool contains_12 = false, contains_40 = false;
  for (const auto & b : bundles) {
    if (b.reason != sloc::BlackboxTrigger::kGlobalCheckpoint) {continue;}
    ++global_bundles;
    for (const auto & frame : b.scans) {
      contains_12 |= frame.stamp_s == 12.0;
      contains_40 |= frame.stamp_s == 40.0;
    }
  }
  EXPECT_EQ(global_bundles, 2);
  EXPECT_TRUE(contains_12);
  EXPECT_TRUE(contains_40);
}

TEST(BlackboxRecorderTest, CooldownSuppressesStormAndQuotaRotatesOldestFiles)
{
  ScopedTempDir tmp("quota");
  sloc::BlackboxConfig cfg;
  cfg.output_dir = tmp.path.string();
  cfg.pre_seconds = 0.5;
  cfg.post_seconds = 0.2;
  cfg.scan_hz = 10.0;
  cfg.odom_hz = 10.0;
  cfg.cooldown_s = 2.0;
  cfg.max_files = 3;

  sloc::BlackboxRecorder rec(cfg);
  const sloc::Scan scan = make_ring_scan(36, 3.0);
  sloc::CoreOutput ok_out;
  ok_out.state = sloc::LocState::TRACKING;
  ok_out.accepted = true;
  ok_out.score = 0.90;

  // Trigger 5 times spaced by 3.0s (> cooldown 2.0s), plus an ignored storm trigger +0.5s after #1
  for (int k = 0; k < 5; ++k) {
    const double t0 = 100.0 + k * 3.0;
    rec.record_scan(t0, scan, ok_out);
    rec.trigger(t0, sloc::BlackboxTrigger::kExternalRequest);
    rec.record_scan(t0 + 0.25, scan, ok_out);  // finishes post window
    rec.flush_and_wait();
    if (k == 0) {
      // Within cooldown (t0 + 0.5 < t0 + 2.0): must be suppressed
      rec.trigger(t0 + 0.5, sloc::BlackboxTrigger::kWallPhysReject);
      EXPECT_FALSE(rec.is_capturing_post());
    }
  }

  EXPECT_EQ(rec.dump_count(), 5u);

  std::size_t bin_cnt = 0;
  std::size_t json_cnt = 0;
  for (const auto & e : fs::directory_iterator(tmp.path)) {
    if (e.path().extension() == ".slocbb") {++bin_cnt;}
    if (e.path().extension() == ".json") {++json_cnt;}
  }
  EXPECT_EQ(bin_cnt, 3u);
  EXPECT_EQ(json_cnt, 3u);
}

TEST(BlackboxRecorderTest, DisabledRecorderWritesNothing)
{
  ScopedTempDir tmp("disabled");
  sloc::BlackboxConfig cfg;
  cfg.output_dir = tmp.path.string();
  cfg.enabled = false;

  sloc::BlackboxRecorder rec(cfg);
  sloc::CoreOutput out;
  out.state = sloc::LocState::LOST;
  out.diag.reject_flags = sloc::GateFlag::kWallPhys;
  rec.record_scan(1.0, make_ring_scan(36, 2.0), out);
  rec.trigger(1.0, sloc::BlackboxTrigger::kExternalRequest);
  rec.flush_and_wait(true);
  EXPECT_EQ(rec.dump_count(), 0u);
}

TEST(BlackboxRecorderTest, IgnoresColdStartGlobalAndInvalidMatchFlag)
{
  ScopedTempDir tmp("coldstart_invalid");
  sloc::BlackboxConfig cfg;
  cfg.output_dir = tmp.path.string();
  cfg.pre_seconds = 0.5;
  cfg.post_seconds = 0.2;
  cfg.cooldown_s = 1.0;

  sloc::BlackboxRecorder rec(cfg);
  const sloc::Scan scan = make_ring_scan(36, 3.0);

  // Cold start UNINIT -> GLOBAL must not trigger a false-positive incident dump
  sloc::CoreOutput cold_global;
  cold_global.state = sloc::LocState::GLOBAL;
  rec.record_scan(1.0, scan, cold_global);
  EXPECT_FALSE(rec.is_capturing_post());

  // Enter normal tracking
  sloc::CoreOutput tracking;
  tracking.state = sloc::LocState::TRACKING;
  tracking.accepted = true;
  rec.record_scan(1.1, scan, tracking);

  // Invalid match frame must not masquerade as kWallPhysReject
  sloc::CoreOutput invalid_out;
  invalid_out.state = sloc::LocState::TRACKING;
  invalid_out.diag.reject_flags = sloc::GateFlag::kInvalid | sloc::GateFlag::kWallPhys;
  rec.record_scan(1.2, scan, invalid_out);
  EXPECT_FALSE(rec.is_capturing_post());

  // Genuine wall-piercing rejection (without kInvalid) must still trigger
  sloc::CoreOutput wall_out;
  wall_out.state = sloc::LocState::TRACKING;
  wall_out.diag.reject_flags = sloc::GateFlag::kWallPhys;
  rec.record_scan(1.3, scan, wall_out);
  EXPECT_TRUE(rec.is_capturing_post());
  rec.record_scan(1.6, scan, tracking);
  rec.flush_and_wait();
  EXPECT_EQ(rec.dump_count(), 1u);
}

TEST(BlackboxRecorderTest, DestructorFlushesInFlightCaptureAndSanitizesJsonNan)
{
  ScopedTempDir tmp("dtor_nan");
  {
    sloc::BlackboxConfig cfg;
    cfg.output_dir = tmp.path.string();
    cfg.pre_seconds = 0.5;
    cfg.post_seconds = 30.0;  // Still in post window when destroyed
    cfg.cooldown_s = 1.0;

    sloc::BlackboxRecorder rec(cfg);
    const sloc::Scan scan = make_ring_scan(36, 3.0);
    sloc::CoreOutput out;
    out.state = sloc::LocState::TRACKING;
    out.score = std::numeric_limits<double>::quiet_NaN();
    out.diag.mahal_dist = std::numeric_limits<double>::infinity();
    out.diag.reject_flags = sloc::GateFlag::kWallPhys;
    rec.record_scan(5.0, scan, out);
    EXPECT_TRUE(rec.is_capturing_post());
  }

  std::vector<fs::path> bins;
  std::vector<fs::path> jsons;
  std::size_t tmp_files = 0;
  for (const auto & e : fs::directory_iterator(tmp.path)) {
    if (e.path().extension() == ".slocbb") {bins.push_back(e.path());}
    if (e.path().extension() == ".json") {jsons.push_back(e.path());}
    if (e.path().extension() == ".tmp") {++tmp_files;}
  }
  EXPECT_EQ(tmp_files, 0u);
  ASSERT_EQ(bins.size(), 1u);
  ASSERT_EQ(jsons.size(), 1u);

  std::ifstream ifs(jsons[0]);
  const std::string jtxt(
    (std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  EXPECT_EQ(jtxt.find("nan"), std::string::npos);
  EXPECT_EQ(jtxt.find("inf"), std::string::npos);
  EXPECT_NE(jtxt.find(std::string("\"version\": \"") + sloc::version_string()), std::string::npos);
}

TEST(BlackboxRecorderTest, TimeRollbackResetsInFlightCaptureAndCooldown)
{
  ScopedTempDir tmp("rollback");
  sloc::BlackboxConfig cfg;
  cfg.output_dir = tmp.path.string();
  cfg.pre_seconds = 0.5;
  cfg.post_seconds = 2.0;
  cfg.cooldown_s = 30.0;

  sloc::BlackboxRecorder rec(cfg);
  const sloc::Scan scan = make_ring_scan(36, 3.0);
  sloc::CoreOutput ok_out;
  ok_out.state = sloc::LocState::TRACKING;
  ok_out.accepted = true;
  ok_out.score = 0.90;

  // Start a capture at t=100.0 (post window ends at 102.0)
  rec.record_scan(100.0, scan, ok_out);
  rec.trigger(100.0, sloc::BlackboxTrigger::kExternalRequest);
  EXPECT_TRUE(rec.is_capturing_post());

  // Clock rolls back to t=5.0 (e.g. rosbag loop): must unstick capture & cooldown
  rec.record_scan(5.0, scan, ok_out);
  EXPECT_FALSE(rec.is_capturing_post());

  rec.trigger(5.1, sloc::BlackboxTrigger::kExternalRequest);
  EXPECT_TRUE(rec.is_capturing_post());
  rec.record_scan(7.2, scan, ok_out);
  rec.flush_and_wait();
  EXPECT_EQ(rec.dump_count(), 1u);
}

TEST(BlackboxRecorderTest, RejectsInvalidEnumAndNonFiniteTimestampWithLogHook)
{
  ScopedTempDir tmp("corrupt_enum");
  const fs::path bad_enum = tmp.path / "bad_enum.slocbb";

  sloc::BlackboxBundle in;
  in.trigger_stamp_s = 12.0;
  in.reason = sloc::BlackboxTrigger::kExternalRequest;
  ASSERT_TRUE(sloc::save_blackbox_bundle(bad_enum.string(), in));

  // Corrupt reason byte (offset 8+4+8 = 20) to invalid enum value 99
  {
    std::fstream fs_io(bad_enum, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(fs_io.is_open());
    fs_io.seekp(20);
    const char invalid_reason = static_cast<char>(99);
    fs_io.write(&invalid_reason, 1);
  }

  int warn_hits = 0;
  sloc::set_log_callback(
    [&](sloc::LogLevel lvl, const char *, const std::string &) {
      if (lvl == sloc::LogLevel::kWarn) {++warn_hits;}
    });

  sloc::BlackboxBundle out;
  EXPECT_FALSE(sloc::load_blackbox_bundle(bad_enum.string(), out));
  EXPECT_GE(warn_hits, 1);

  sloc::set_log_callback(nullptr);
}

TEST(BlackboxRecorderTest, DeterministicFuzzMutationsNeverCrashOrLeak)
{
  ScopedTempDir tmp("fuzz_slocbb");
  const fs::path base_path = tmp.path / "seed.slocbb";
  sloc::BlackboxBundle seed;
  seed.trigger_stamp_s = 42.5;
  seed.reason = sloc::BlackboxTrigger::kRejectStreak;
  sloc::PackedOdomRecord od;
  od.stamp_s = 42.4;
  od.odom_pose = sloc::Pose2(1.0, 2.0, 0.3);
  seed.odoms.push_back(od);
  sloc::PackedScanRecord sc;
  sc.stamp_s = 42.5;
  sc.state = sloc::LocState::TRACKING;
  sc.num_points = 4;
  seed.scans.push_back(sc);
  ASSERT_TRUE(sloc::save_blackbox_bundle(base_path.string(), seed));

  std::ifstream ifs(base_path, std::ios::binary);
  const std::string raw(
    (std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  ASSERT_FALSE(raw.empty());

  std::mt19937 rng(20261129u);
  const fs::path mut_path = tmp.path / "mut.slocbb";
  for (int iter = 0; iter < 80; ++iter) {
    std::string buf = raw;
    const int mode = iter % 3;
    if (mode == 0 && buf.size() > 1) {
      buf.resize(rng() % buf.size());
    } else if (mode == 1) {
      const std::size_t n_flips = 1u + (rng() % 6u);
      for (std::size_t f = 0; f < n_flips; ++f) {
        buf[rng() % buf.size()] ^= static_cast<char>(1u << (rng() % 8u));
      }
    } else {
      buf.resize(rng() % 64u);
      for (char & ch : buf) {
        ch = static_cast<char>(rng() & 0xFFu);
      }
    }
    {
      std::ofstream ofs(mut_path, std::ios::binary | std::ios::trunc);
      ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }
    sloc::BlackboxBundle out;
    (void)sloc::load_blackbox_bundle(mut_path.string(), out);
  }
}

TEST(BlackboxRecorderTest, CompoundFaultEndToEndDrill)
{
  ScopedTempDir tmp("compound_fault_drill");

  const sloc::OccupancyGrid grid = sloc::sim::make_warehouse(0.05);
  auto field = std::make_shared<sloc::MapField>();
  ASSERT_TRUE(field->build(grid, 0.15));
  const std::string map_hash = field->map_hash();
  ASSERT_EQ(map_hash.size(), 16u);

  sloc::CoreConfig cfg;
  cfg.use_imu_yaw = true;
  cfg.degraded_after = 3;
  cfg.lost_after = 6;
  cfg.anomaly_window = 8;
  cfg.anomaly_bad_threshold = 5;
  sloc::LocalizerCore core(cfg);
  core.set_map(field);
  core.set_matcher(sloc::make_matcher("composed"));

  sloc::BlackboxConfig bb_cfg;
  bb_cfg.output_dir = tmp.path.string();
  bb_cfg.pre_seconds = 1.5;
  bb_cfg.post_seconds = 0.4;
  bb_cfg.cooldown_s = 1.0;
  sloc::BlackboxRecorder rec(bb_cfg);
  rec.set_map_hash(map_hash);

  sloc::ScanFilterConfig fcfg;
  fcfg.self_crop_radius = 0.25;
  fcfg.outlier_radius = 0.35;
  fcfg.outlier_min_neighbors = 2;

  const auto traj = sloc::sim::make_warehouse_trajectory(1, 0.12);
  ASSERT_GE(traj.size(), 60u);

  std::mt19937 rng(20261129u);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.noise_std = 0.01;

  sloc::Pose2 odom_pose(0.0, 0.0, 0.0);
  double imu_yaw = 0.0;
  double t = 10.0;
  constexpr double kDt = 0.1;

  core.on_odom(odom_pose);
  core.set_initial_pose(traj[0]);
  rec.record_odom(t, odom_pose, imu_yaw, true);

  // Phase 1 (10 frames, 1.0 s): healthy tracking with self-body & isolated outlier injection
  for (std::size_t i = 0; i < 10u; ++i) {
    t += kDt;
    const sloc::Pose2 delta = traj[i].inverse() * traj[i + 1u];
    odom_pose = odom_pose * delta;
    imu_yaw = sloc::wrap_angle(imu_yaw + delta.theta);
    core.on_odom(odom_pose);
    core.on_imu_gyro(delta.theta / kDt, kDt);
    rec.record_odom(t, odom_pose, imu_yaw, true);

    sloc::Scan raw_scan = sloc::sim::make_scan(grid, traj[i + 1u], scfg, rng);
    raw_scan.points.emplace_back(0.08, 0.05);   // Self-body point (< 0.25m)
    raw_scan.points.emplace_back(-0.10, -0.04);  // Self-body point (< 0.25m)
    raw_scan.points.emplace_back(9.50, 9.50);   // Isolated far outlier
    const sloc::Scan filtered = sloc::filter_scan(raw_scan, fcfg);
    EXPECT_LT(filtered.points.size(), raw_scan.points.size());

    const auto out = core.on_scan(filtered);
    rec.record_scan(t, filtered, out);
    EXPECT_TRUE(out.accepted) << "healthy frame " << i;
    EXPECT_EQ(out.state, sloc::LocState::TRACKING);
    const double err = std::hypot(
      out.pose.x - traj[i + 1u].x, out.pose.y - traj[i + 1u].y);
    EXPECT_LT(err, 0.08);
  }
  EXPECT_FALSE(rec.is_capturing_post());

  // Phase 2 (20 steps, 2.0 s): laser dropout + 50% wheel slip + 0.03 rad/s gyro bias
  for (std::size_t i = 10u; i < 30u; ++i) {
    t += kDt;
    const sloc::Pose2 true_delta = traj[i].inverse() * traj[i + 1u];
    const sloc::Pose2 slipped_delta(
      true_delta.x * 1.5, true_delta.y * 1.5, true_delta.theta);
    odom_pose = odom_pose * slipped_delta;
    const double biased_wz = (true_delta.theta / kDt) + 0.03;
    imu_yaw = sloc::wrap_angle(imu_yaw + biased_wz * kDt);
    core.on_odom(odom_pose);
    core.on_imu_gyro(biased_wz, kDt);
    rec.record_odom(t, odom_pose, imu_yaw, true);
  }

  // Phase 3 (12 frames, 1.2 s): kidnapped robot teleported to distant warehouse room
  const sloc::Pose2 kidnap_base(34.0, 22.0, 1.57);
  int rejected_frames = 0;
  bool left_tracking = false;
  for (std::size_t k = 0; k < 12u; ++k) {
    t += kDt;
    odom_pose = odom_pose * sloc::Pose2(0.05, 0.0, 0.0);
    imu_yaw = sloc::wrap_angle(imu_yaw + 0.03 * kDt);
    core.on_odom(odom_pose);
    core.on_imu_gyro(0.03, kDt);
    rec.record_odom(t, odom_pose, imu_yaw, true);

    const sloc::Pose2 kidnap_pose(
      kidnap_base.x, kidnap_base.y + 0.05 * static_cast<double>(k), kidnap_base.theta);
    const sloc::Scan raw_scan = sloc::sim::make_scan(grid, kidnap_pose, scfg, rng);
    const sloc::Scan filtered = sloc::filter_scan(raw_scan, fcfg);
    const auto out = core.on_scan(filtered);
    rec.record_scan(t, filtered, out);
    if (!out.accepted) {
      ++rejected_frames;
    }
    if (out.state != sloc::LocState::TRACKING) {
      left_tracking = true;
    }
  }
  EXPECT_GE(rejected_frames, 5);
  EXPECT_TRUE(left_tracking);

  // Phase 4: flush and verify .slocbb + .json bundle completeness & metadata
  rec.flush_and_wait();
  ASSERT_GE(rec.dump_count(), 1u);

  std::vector<fs::path> bins;
  std::vector<fs::path> jsons;
  std::size_t tmp_files = 0u;
  for (const auto & e : fs::directory_iterator(tmp.path)) {
    if (e.path().extension() == ".slocbb") {
      bins.push_back(e.path());
    } else if (e.path().extension() == ".json") {
      jsons.push_back(e.path());
    } else if (e.path().extension() == ".tmp") {
      ++tmp_files;
    }
  }
  EXPECT_EQ(tmp_files, 0u);
  ASSERT_EQ(bins.size(), 1u);
  ASSERT_EQ(jsons.size(), 1u);

  std::ifstream ifs(jsons[0]);
  const std::string jtxt(
    (std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  EXPECT_EQ(jtxt.find("nan"), std::string::npos);
  EXPECT_EQ(jtxt.find("inf"), std::string::npos);
  EXPECT_NE(
    jtxt.find(std::string("\"version\": \"") + sloc::version_string() + "\""),
    std::string::npos);
  EXPECT_NE(
    jtxt.find(std::string("\"map_hash\": \"") + map_hash + "\""),
    std::string::npos);

  sloc::BlackboxBundle bundle;
  ASSERT_TRUE(sloc::load_blackbox_bundle(bins[0].string(), bundle));
  EXPECT_GE(bundle.trigger_stamp_s, 13.0);
  EXPECT_GE(bundle.odoms.size(), 15u);
  EXPECT_GE(bundle.scans.size(), 4u);

  bool saw_imu = false;
  for (const auto & od : bundle.odoms) {
    if (od.has_imu) {
      saw_imu = true;
    }
  }
  EXPECT_TRUE(saw_imu);

  std::size_t bad_scans = 0u;
  for (const auto & sc : bundle.scans) {
    if (!sc.accepted && sc.diag.reject_flags != 0u) {
      ++bad_scans;
    }
  }
  EXPECT_GE(bad_scans, 1u);
}


TEST(BlackboxRecorderTest, V2BinaryRoundTripAndFaultJournalNeverDropsDuringCooldown)
{
  ScopedTempDir tmp("v2_fault_journal");
  sloc::BlackboxConfig cfg;
  cfg.output_dir = tmp.path.string();
  cfg.role = "localizer";
  cfg.pre_seconds = 0.5;
  cfg.post_seconds = 0.2;
  cfg.cooldown_s = 60.0;  // Long cooldown: only 1 .slocbb bundle, but ALL faults hit journal
  cfg.enable_fault_journal = true;

  sloc::BlackboxRecorder rec(cfg);
  const sloc::Scan scan = make_ring_scan(36, 3.0);
  sloc::CoreOutput ok_out;
  ok_out.state = sloc::LocState::TRACKING;
  ok_out.accepted = true;
  ok_out.score = 0.90;

  rec.record_scan(10.0, scan, ok_out);
  rec.record_fault(
    sloc::make_fault(
      10.1, sloc::FaultSource::kLocalizer, sloc::FaultSeverity::kWarn,
      sloc::FaultCode::kOdomStale, 1.5, 1.0, "odom stale"),
    true);
  rec.record_fault(
    sloc::make_fault(
      10.2, sloc::FaultSource::kLocalizer, sloc::FaultSeverity::kError,
      sloc::FaultCode::kImuDtRejected, -0.05, 0.5, "negative imu dt"),
    false);
  rec.record_scan(10.35, scan, ok_out);  // completes post window
  // Fault during cooldown must still be written to fault_events.jsonl
  rec.record_fault(
    sloc::make_fault(
      12.0, sloc::FaultSource::kLocalizer, sloc::FaultSeverity::kError,
      sloc::FaultCode::kCalibExtrinsicLoosened, 0.05, 0.04, "extrinsic drift"),
    true);
  rec.flush_and_wait();

  EXPECT_EQ(rec.dump_count(), 1u);
  EXPECT_GE(rec.fault_count(), 3u);

  const fs::path journal_path = tmp.path / "fault_events.jsonl";
  ASSERT_TRUE(fs::exists(journal_path));
  std::ifstream jfs(journal_path);
  const std::string jlines(
    (std::istreambuf_iterator<char>(jfs)), std::istreambuf_iterator<char>());
  EXPECT_NE(jlines.find("ODOM_STALE"), std::string::npos);
  EXPECT_NE(jlines.find("IMU_DT_REJECTED"), std::string::npos);
  EXPECT_NE(jlines.find("CALIB_EXTRINSIC_LOOSENED"), std::string::npos);

  fs::path bin_path;
  fs::path json_path;
  for (const auto & e : fs::directory_iterator(tmp.path)) {
    if (e.path().extension() == ".slocbb") {bin_path = e.path();}
    if (e.path().extension() == ".json") {json_path = e.path();}
  }
  ASSERT_FALSE(bin_path.empty());
  ASSERT_FALSE(json_path.empty());

  sloc::BlackboxBundle loaded;
  ASSERT_TRUE(sloc::load_blackbox_bundle(bin_path.string(), loaded));
  EXPECT_EQ(loaded.reason, sloc::BlackboxTrigger::kSensorAnomaly);
  ASSERT_GE(loaded.faults.size(), 2u);
  EXPECT_EQ(loaded.faults[0].code, sloc::FaultCode::kOdomStale);
  EXPECT_EQ(loaded.faults[1].code, sloc::FaultCode::kImuDtRejected);

  std::ifstream sfs(json_path);
  const std::string stxt(
    (std::istreambuf_iterator<char>(sfs)), std::istreambuf_iterator<char>());
  EXPECT_NE(stxt.find("\"role\": \"localizer\""), std::string::npos);
  EXPECT_NE(stxt.find("\"fault_counts\""), std::string::npos);
  EXPECT_NE(stxt.find("ODOM_STALE"), std::string::npos);
}

TEST(BlackboxRecorderTest, MapperPipelineRecordsAllIdentifiableFaultsToBlackboxAndSlocds)
{
  ScopedTempDir tmp("mapper_faults");
  const fs::path rec_path = tmp.path / "mapper_faults.slocds";

  sloc::MapperPipelineConfig mcfg;
  mcfg.core.submap.resolution = 0.05;
  mcfg.core.enable_loop_closure = false;
  mcfg.odom_timeout_s = 0.5;
  mcfg.blackbox.enabled = true;
  mcfg.blackbox.output_dir = tmp.path.string();
  mcfg.blackbox.pre_seconds = 1.0;
  mcfg.blackbox.post_seconds = 0.2;
  mcfg.blackbox.cooldown_s = 0.5;

  sloc::MapperPipeline mpipe(mcfg);
  std::string err;
  ASSERT_TRUE(mpipe.start_recording(rec_path.string(), err)) << err;

  // 1) IMU non-finite + dt reject
  EXPECT_FALSE(mpipe.push_imu_gyro(1.0, std::numeric_limits<double>::quiet_NaN()));
  EXPECT_TRUE(mpipe.push_imu_gyro(1.0, 0.0));
  EXPECT_FALSE(mpipe.push_imu_gyro(0.5, 0.0));  // negative dt

  // 2) Odom stale + empty scan
  mpipe.push_odom(1.0, sloc::Pose2(0.0, 0.0, 0.0));
  const sloc::Scan empty_scan;
  (void)mpipe.process_scan(5.0, empty_scan);

  // 3) Valid scan followed by anomalous rotation jump + save/load session error
  const auto wh = sloc::sim::make_warehouse(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;
  std::mt19937 rng(42);
  mpipe.push_odom(5.1, sloc::Pose2(0.0, 0.0, 0.0));
  (void)mpipe.process_scan(5.1, sloc::sim::make_scan(wh, sloc::Pose2(4.0, 5.0, 0.0), scfg, rng));
  mpipe.push_odom(5.2, sloc::Pose2(0.0, 0.0, 1.2));  // > 0.60 rad jump
  (void)mpipe.process_scan(5.2, sloc::sim::make_scan(wh, sloc::Pose2(4.0, 5.0, 1.2), scfg, rng));
  mpipe.push_odom(5.5, sloc::Pose2(0.1, 0.0, 1.2));
  (void)mpipe.process_scan(5.5, sloc::sim::make_scan(wh, sloc::Pose2(4.1, 5.0, 1.2), scfg, rng));

  EXPECT_FALSE(mpipe.load_session("/nonexistent/dir/missing.ssmap", err));

  mpipe.stop_recording();
  mpipe.flush_blackbox(true);

  EXPECT_GE(mpipe.total_faults(), 5u);
  EXPECT_GE(mpipe.diagnostics().blackbox_dumps, 1u);

  const fs::path journal_path = tmp.path / "fault_events.jsonl";
  ASSERT_TRUE(fs::exists(journal_path));
  std::ifstream jfs(journal_path);
  const std::string jtxt(
    (std::istreambuf_iterator<char>(jfs)), std::istreambuf_iterator<char>());
  EXPECT_NE(jtxt.find("IMU_NON_FINITE"), std::string::npos);
  EXPECT_NE(jtxt.find("IMU_DT_REJECTED"), std::string::npos);
  EXPECT_NE(jtxt.find("ODOM_STALE"), std::string::npos);
  EXPECT_NE(jtxt.find("EMPTY_OR_INVALID_SCAN"), std::string::npos);
  EXPECT_NE(jtxt.find("MAP_ANOMALOUS_ROT_JUMP"), std::string::npos);
  EXPECT_NE(jtxt.find("MAP_LOAD_SESSION_FAILED"), std::string::npos);

  sloc::SlocRawDataset raw_ds;
  ASSERT_TRUE(sloc::read_slocraw_file(rec_path.string(), raw_ds, err)) << err;
  EXPECT_EQ(raw_ds.crc_errors, 0u);
  EXPECT_FALSE(raw_ds.odoms.empty());
  EXPECT_FALSE(raw_ds.scans.empty());
  EXPECT_FALSE(raw_ds.mapper_results.empty());
  EXPECT_FALSE(raw_ds.faults.empty());
  bool found_role_meta = false;
  for (const auto & kv : raw_ds.metas) {
    if (kv.first == "role" && kv.second == "mapper") {
      found_role_meta = true;
    }
  }
  EXPECT_TRUE(found_role_meta);
  bool found_load_fail = false;
  for (const auto & fev : raw_ds.faults) {
    if (fev.code == sloc::FaultCode::kMapLoadSessionFailed) {
      found_load_fail = true;
    }
  }
  EXPECT_TRUE(found_load_fail);
}


TEST(BlackboxRecorderTest, SeverityEscalationBypassesNormalCooldown)
{
  ScopedTempDir tmp("severity_escalate");
  sloc::BlackboxConfig cfg;
  cfg.output_dir = tmp.path.string();
  cfg.pre_seconds = 0.5;
  cfg.post_seconds = 0.2;
  cfg.cooldown_s = 60.0;
  cfg.critical_cooldown_s = 2.0;

  sloc::BlackboxRecorder rec(cfg);
  const sloc::Scan scan = make_ring_scan(36, 3.0);
  sloc::CoreOutput ok_out;
  ok_out.state = sloc::LocState::TRACKING;
  ok_out.accepted = true;
  ok_out.score = 0.90;

  // 1) WARN triggers dump #1 at t=10.0
  rec.record_scan(10.0, scan, ok_out);
  rec.record_fault(
    sloc::make_fault(
      10.0, sloc::FaultSource::kLocalizer, sloc::FaultSeverity::kWarn,
      sloc::FaultCode::kOdomStale, 1.2, 1.0, "warn stale"),
    true);
  rec.record_scan(10.3, scan, ok_out);
  rec.flush_and_wait();
  EXPECT_EQ(rec.dump_count(), 1u);

  // 2) CRITICAL at t=13.0 (within 60s normal cooldown, > 2s critical cooldown) must escalate!
  rec.record_fault(
    sloc::make_fault(
      13.0, sloc::FaultSource::kLocalizer, sloc::FaultSeverity::kCritical,
      sloc::FaultCode::kLocEnterLost, 10.0, 0.1, "critical lost"),
    true);
  EXPECT_TRUE(rec.is_capturing_post());
  rec.record_scan(13.3, scan, ok_out);
  rec.flush_and_wait();
  EXPECT_EQ(rec.dump_count(), 2u);
}

TEST(BlackboxRecorderTest, CaptureCallbackCanReenterWithoutDeadlock)
{
  const std::string dir =
    (fs::temp_directory_path() / "sloc_bb_reenter_test").string();
  fs::remove_all(dir);
  sloc::BlackboxConfig cfg;
  cfg.enabled = true;
  cfg.output_dir = dir;
  cfg.pre_seconds = 1.0;
  cfg.post_seconds = 0.0;
  cfg.cooldown_s = 0.1;

  sloc::BlackboxRecorder rec(cfg);
  bool cb_ran = false;
  bool was_capturing = false;
  rec.set_capture_callback([&](sloc::BlackboxTrigger) {
    cb_ran = true;
    was_capturing = rec.is_capturing_post();
    sloc::gov::SystemProcessSnapshot snap;
    snap.stamp_s = 1.0;
    rec.record_sys_snapshot(snap);
  });

  rec.trigger(1.0, sloc::BlackboxTrigger::kExternalRequest);
  rec.flush_and_wait();
  EXPECT_TRUE(cb_ran);
  (void)was_capturing;
  fs::remove_all(dir);
}

}  // namespace
