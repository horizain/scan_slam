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

#ifdef __unix__
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>

#include "scan_slam/common/control_ipc.hpp"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/common/slocds_recorder.hpp"
#include "scan_slam/localizer/localizer_pipeline.hpp"
#include "scan_slam/mapper/mapper_pipeline.hpp"

namespace
{

std::string send_uds_line(const std::string & sock_path, const std::string & req)
{
#ifdef __unix__
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {return "";}
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1u);
  if (::connect(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return "";
  }
  const std::string wire = req + "\n";
  static_cast<void>(::send(fd, wire.data(), wire.size(), 0));
  std::string resp;
  char buf[1024];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {break;}
    resp.append(buf, static_cast<std::size_t>(n));
    if (resp.find('\n') != std::string::npos) {break;}
  }
  ::close(fd);
  return resp;
#else
  (void)sock_path;
  (void)req;
  return "";
#endif
}

TEST(ControlIpcTest, SlocdsRecorderWritesScanIntensityAndImuAsynchronously)
{
  const std::string out_path = "/tmp/test_slocds_recorder_out.slocraw";
  std::filesystem::remove(out_path);

  sloc::SlocdsRecorder rec;
  std::string err;
  ASSERT_TRUE(rec.start(out_path, err)) << err;
  ASSERT_TRUE(rec.is_recording());

  sloc::Scan sc;
  std::vector<double> rel_times;
  for (int i = 0; i < 10; ++i) {
    const double ang = -1.0 + 0.2 * static_cast<double>(i);
    sc.points.emplace_back(2.0 * std::cos(ang), 2.0 * std::sin(ang));
    sc.intensities.push_back(20.0f + 5.0f * static_cast<float>(i));
    sc.origins.emplace_back(0.15, -0.05);
    sc.sensor_ids.push_back(static_cast<std::uint8_t>(i % 2));
    rel_times.push_back(0.002 * static_cast<double>(i));
  }
  rec.record_imu(1.005, 0.12);
  rec.record_scan(1.010, sloc::Pose2(0.5, 0.2, 0.1), sc, true, rel_times);

  sloc::RecordedMapperResult mres{};
  mres.stamp_s = 1.010;
  mres.pose = sloc::Pose2(0.55, 0.21, 0.11);
  mres.match_score = 0.91f;
  mres.keyframe_inserted = true;
  mres.match_accepted = true;
  mres.map_write_allowed = true;
  rec.record_mapper_result(mres);
  rec.stop();

  EXPECT_FALSE(rec.is_recording());
  EXPECT_EQ(rec.recorded_scans(), 1u);
  EXPECT_EQ(rec.recorded_results(), 1u);
  EXPECT_EQ(rec.dropped_records(), 0u);
  EXPECT_TRUE(sloc::is_slocraw_file(out_path));

  sloc::SlocRawDataset ds;
  ASSERT_TRUE(sloc::read_slocraw_file(out_path, ds, err)) << err;
  EXPECT_EQ(ds.crc_errors, 0u);
  EXPECT_FALSE(ds.truncated_tail);
  ASSERT_EQ(ds.imus.size(), 1u);
  EXPECT_NEAR(ds.imus[0].stamp_s, 1.005, 1e-6);
  EXPECT_NEAR(ds.imus[0].wz, 0.12, 1e-6);
  ASSERT_EQ(ds.scans.size(), 1u);
  ASSERT_EQ(ds.scans[0].scan.points.size(), 10u);
  ASSERT_EQ(ds.scans[0].scan.intensities.size(), 10u);
  ASSERT_EQ(ds.scans[0].scan.origins.size(), 10u);
  ASSERT_EQ(ds.scans[0].scan.sensor_ids.size(), 10u);
  ASSERT_EQ(ds.scans[0].rel_times_s.size(), 10u);
  EXPECT_NEAR(ds.scans[0].rel_times_s[5], 0.010, 1e-5);
  EXPECT_NEAR(ds.scans[0].scan.origins[0].x(), 0.15, 1e-5);
  EXPECT_EQ(ds.scans[0].scan.sensor_ids[1], 1u);
  ASSERT_EQ(ds.mapper_results.size(), 1u);
  EXPECT_NEAR(ds.mapper_results[0].match_score, 0.91f, 1e-5f);
  EXPECT_TRUE(ds.mapper_results[0].keyframe_inserted);
  std::filesystem::remove(out_path);
}

TEST(ControlIpcTest, SlocdsRecorderPreservesTrueAnglesAcrossMissingSectors)
{
  const std::string out_path = "/tmp/test_scan_slam_recorder_gap.slocraw";
  std::filesystem::remove(out_path);

  sloc::SlocdsRecorder rec;
  std::string err;
  ASSERT_TRUE(rec.start(out_path, err)) << err;

  // 构造带 90 度大空洞（[-45°, +45°] 无回波）的扫描，验证 SLOCRAW1 100% 无损保留原始点云
  sloc::Scan sc;
  constexpr double kStep = 0.02;  // ~1.15 deg
  for (int i = 0; i < 40; ++i) {
    const double a = -1.6 + static_cast<double>(i) * kStep;
    sc.points.emplace_back(3.0 * std::cos(a), 3.0 * std::sin(a));
    sc.intensities.push_back(100.0f + static_cast<float>(i));
  }
  for (int i = 0; i < 40; ++i) {
    const double a = 0.8 + static_cast<double>(i) * kStep;
    sc.points.emplace_back(4.0 * std::cos(a), 4.0 * std::sin(a));
    sc.intensities.push_back(200.0f + static_cast<float>(i));
  }
  rec.record_scan(2.500, sloc::Pose2(1.0, -0.5, 0.25), sc);
  rec.stop();

  sloc::SlocRawDataset ds;
  ASSERT_TRUE(sloc::read_slocraw_file(out_path, ds, err)) << err;
  EXPECT_EQ(ds.crc_errors, 0u);
  ASSERT_EQ(ds.scans.size(), 1u);
  ASSERT_EQ(ds.scans[0].scan.points.size(), 80u);
  ASSERT_EQ(ds.scans[0].scan.intensities.size(), 80u);
  for (std::size_t i = 0; i < sc.points.size(); ++i) {
    EXPECT_NEAR(ds.scans[0].scan.points[i].x(), sc.points[i].x(), 1e-5);
    EXPECT_NEAR(ds.scans[0].scan.points[i].y(), sc.points[i].y(), 1e-5);
    EXPECT_FLOAT_EQ(ds.scans[0].scan.intensities[i], sc.intensities[i]);
  }

  // 验证断电半截尾帧可被安全跳过且已有记录完整无损
  {
    std::ofstream ofs(out_path, std::ios::out | std::ios::binary | std::ios::app);
    const char partial[5] = {0x03, 0x00, 0x00, 0x00, 0x10};
    ofs.write(partial, sizeof(partial));
  }
  sloc::SlocRawDataset ds_trunc;
  ASSERT_TRUE(sloc::read_slocraw_file(out_path, ds_trunc, err)) << err;
  EXPECT_TRUE(ds_trunc.truncated_tail);
  EXPECT_EQ(ds_trunc.crc_errors, 0u);
  EXPECT_EQ(ds_trunc.scans.size(), 1u);
  std::filesystem::remove(out_path);
}

TEST(ControlIpcTest, LocalizerAndMapperSidecarUdsControlPlaneEndToEnd)
{
  const auto wh = sloc::sim::make_warehouse(0.05);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;
  std::mt19937 rng(7);

  // 1) MapperPipeline 旁路 UDS 控制面：status / record / export_patch / save_map
  const std::string map_sock = "/tmp/test_scan_slam_mapper.sock";
  const std::string rec_path = "/tmp/test_mapper_ipc_rec.slocds";
  const std::string patch_base = "/tmp/test_mapper_ipc_patch";
  sloc::MapperPipelineConfig mcfg;
  mcfg.core.submap.resolution = 0.05;
  mcfg.core.enable_loop_closure = false;
  mcfg.control_socket_path = map_sock;
  sloc::MapperPipeline mpipe(mcfg);

  const std::string r_rec_on = send_uds_line(
    map_sock, std::string("{\"cmd\":\"record_start\",\"out\":\"") + rec_path + "\"}");
  EXPECT_NE(r_rec_on.find("\"ok\":true"), std::string::npos) << r_rec_on;

  for (int k = 0; k < 6; ++k) {
    const sloc::Pose2 pk(4.0 + 0.3 * k, 5.0, 0.0);
    mpipe.process_scan_with_odom(
      0.1 * k, sloc::sim::make_scan(wh, pk, scfg, rng),
      true, sloc::Pose2(0.3 * k, 0.0, 0.0));
  }

  const std::string r_rec_off = send_uds_line(map_sock, "{\"cmd\":\"record_stop\"}");
  EXPECT_NE(r_rec_off.find("\"ok\":true"), std::string::npos) << r_rec_off;

  const std::string r_mstatus = send_uds_line(map_sock, "{\"cmd\":\"status\"}");
  EXPECT_NE(r_mstatus.find("\"ok\":true"), std::string::npos) << r_mstatus;
  EXPECT_NE(r_mstatus.find("\"intensity_diag\""), std::string::npos) << r_mstatus;

  const std::string r_patch = send_uds_line(
    map_sock,
    std::string("{\"cmd\":\"export_patch\",\"min_x\":-1.0,\"max_x\":2.5,") +
    "\"min_y\":-2.0,\"max_y\":2.0,\"res\":0.02,\"margin\":0.5,\"out\":\"" +
    patch_base + "\"}");
  EXPECT_NE(r_patch.find("\"ok\":true"), std::string::npos) << r_patch;
  EXPECT_TRUE(std::filesystem::exists(patch_base + ".yaml"));

  // 2) LocalizerPipeline 旁路 UDS 控制面：status / set_param / register_patch / relocalize
  const std::string loc_sock = "/tmp/test_scan_slam_localizer.sock";
  sloc::PipelineConfig lcfg;
  lcfg.use_global_search = false;
  lcfg.control_socket_path = loc_sock;
  sloc::LocalizerPipeline lpipe(lcfg);
  ASSERT_TRUE(lpipe.load_map(wh, false));
  lpipe.set_initial_pose(sloc::Pose2(5.0, 5.0, 0.0));

  const std::string r_set = send_uds_line(
    loc_sock,
    "{\"cmd\":\"set_param\",\"jump_edge_thresh_m\":0.25,\"max_grazing_angle_deg\":78.0,"
    "\"scan_stack_frames\":4,\"use_intensity_frontend\":true,\"fine_mode\":true}");
  EXPECT_NE(r_set.find("\"ok\":true"), std::string::npos) << r_set;

  const std::string r_reg = send_uds_line(
    loc_sock,
    std::string("{\"cmd\":\"register_patch\",\"zone\":\"dock_1\",\"yaml\":\"") +
    patch_base + ".yaml\",\"sigma\":0.08}");
  EXPECT_NE(r_reg.find("\"ok\":true"), std::string::npos) << r_reg;

  const std::string r_lstatus = send_uds_line(loc_sock, "{\"cmd\":\"status\"}");
  EXPECT_NE(r_lstatus.find("\"ok\":true"), std::string::npos) << r_lstatus;
  EXPECT_NE(r_lstatus.find("\"fine_on\":true"), std::string::npos) << r_lstatus;

  const std::string r_clr = send_uds_line(loc_sock, "{\"cmd\":\"clear_patches\"}");
  EXPECT_NE(r_clr.find("\"ok\":true"), std::string::npos) << r_clr;

  // 触发一次定位错误并校验 UDS faults / blackbox_trigger / status 错误计数
  EXPECT_FALSE(lpipe.register_zone_patch_yaml("bad_zone", "/nonexistent/patch.yaml", 0.08));
  const std::string r_lfaults = send_uds_line(loc_sock, "{\"cmd\":\"faults\"}");
  EXPECT_NE(r_lfaults.find("\"ok\":true"), std::string::npos) << r_lfaults;
  EXPECT_NE(r_lfaults.find("LOC_ZONE_PATCH_FAILED"), std::string::npos) << r_lfaults;

  const std::string r_bb = send_uds_line(
    loc_sock, "{\"cmd\":\"blackbox_trigger\",\"detail\":\"manual_drill\"}");
  EXPECT_NE(r_bb.find("\"ok\":true"), std::string::npos) << r_bb;

  const std::string r_mfaults = send_uds_line(map_sock, "{\"cmd\":\"faults\"}");
  EXPECT_NE(r_mfaults.find("\"ok\":true"), std::string::npos) << r_mfaults;

  std::filesystem::remove(rec_path);
  std::filesystem::remove(patch_base + ".yaml");
  std::filesystem::remove(patch_base + ".pgm");
}


TEST(ControlIpcTest, SlocdsRecorderRotatesFilesOnByteLimitAndPreservesMeta)
{
  const std::string base = "/tmp/test_slocds_rot.slocds";
  std::filesystem::remove(base);
  std::filesystem::remove(base + ".1");
  std::filesystem::remove(base + ".2");

  sloc::SlocdsRecorder rec;
  std::string err;
  ASSERT_TRUE(rec.start(base, err, 256u, 2u)) << err;
  rec.record_meta("role", "mapper");
  for (int i = 0; i < 20; ++i) {
    rec.record_odom(1.0 + 0.1 * i, sloc::Pose2(0.1 * i, 0.0, 0.0), 0.5, 0.0, 0.0);
  }
  rec.stop();

  EXPECT_GE(rec.rotations(), 1u);
  EXPECT_TRUE(std::filesystem::exists(base));
  EXPECT_TRUE(std::filesystem::exists(base + ".1"));
  sloc::SlocRawDataset ds;
  ASSERT_TRUE(sloc::read_slocraw_file(base, ds, err)) << err;
  EXPECT_EQ(ds.crc_errors, 0u);
  bool found_role = false;
  for (const auto & kv : ds.metas) {
    if (kv.first == "role" && kv.second == "mapper") {
      found_role = true;
    }
  }
  EXPECT_TRUE(found_role);

  std::filesystem::remove(base);
  std::filesystem::remove(base + ".1");
  std::filesystem::remove(base + ".2");
}

TEST(ControlIpcTest, SlocdsRecorderWritesSysStatAndCompressesRotatedSegments)
{
  const std::string base = "/tmp/test_slocraw_sysstat_gz.slocraw";
  std::filesystem::remove(base);
  std::filesystem::remove(base + ".1");
  std::filesystem::remove(base + ".1.gz");
  std::filesystem::remove(base + ".2");
  std::filesystem::remove(base + ".2.gz");

  sloc::SlocdsRecorder rec;
  std::string err;
  ASSERT_TRUE(rec.start(base, err, 256u, 2u, true)) << err;
  sloc::RecordedSysStat st{};
  st.stamp_s = 12.34;
  st.rss_mb = 42.5f;
  st.match_cpu_ms = 3.2f;
  st.worker_cpu_ms = 1.1f;
  st.queue_depth = 5u;
  st.recorder_dropped = 0u;
  st.worker_dropped = 1u;
  st.total_faults = 2u;
  st.system_cpu_pct = 78.5f;
  st.max_temp_c = 69.2f;
  st.governor_state = 1u;
  st.shed_level = 1u;
  rec.record_sys_stat(st);
  for (int i = 0; i < 16; ++i) {
    rec.record_odom(12.4 + 0.1 * i, sloc::Pose2(0.1 * i, 0.0, 0.0), 0.5, 0.0, 0.0);
  }
  rec.record_sys_stat(st);
  rec.stop();

  EXPECT_GE(rec.rotations(), 1u);
  EXPECT_TRUE(
    std::filesystem::exists(base + ".1.gz") || std::filesystem::exists(base + ".1"));
  sloc::SlocRawDataset ds;
  ASSERT_TRUE(sloc::read_slocraw_file(base, ds, err)) << err;
  EXPECT_EQ(ds.crc_errors, 0u);
  EXPECT_FALSE(ds.sys_stats.empty());
  EXPECT_NEAR(ds.sys_stats.back().rss_mb, 42.5f, 1e-3f);

  std::filesystem::remove(base);
  std::filesystem::remove(base + ".1");
  std::filesystem::remove(base + ".1.gz");
  std::filesystem::remove(base + ".2");
  std::filesystem::remove(base + ".2.gz");
}


TEST(ControlIpcTest, SocketPermissionsAre0600AndSysProcsCommandWorks)
{
  const std::string sock = "/tmp/test_sloc_ipc_perm_sysprocs.sock";
  ::unlink(sock.c_str());

  sloc::PipelineConfig cfg;
  cfg.blackbox.enabled = false;
  cfg.governor.dry_run = true;
  cfg.governor.first_external_sample_window_ms = 0;
  cfg.control_socket_path = sock;
  sloc::LocalizerPipeline pipe(cfg);

  struct stat st {};
  ASSERT_EQ(::stat(sock.c_str(), &st), 0);
  EXPECT_EQ(st.st_mode & 0777, 0600);

  const std::string resp = send_uds_line(sock, R"({"cmd":"sys_procs","refresh":true})");
  EXPECT_NE(resp.find("\"ok\":true"), std::string::npos) << resp;
  EXPECT_NE(resp.find("\"governor_enabled\":true"), std::string::npos) << resp;
  EXPECT_NE(resp.find("\"top_cpu\":["), std::string::npos) << resp;
  EXPECT_NE(resp.find("\"top_mem\":["), std::string::npos) << resp;
  EXPECT_NE(resp.find("\"mem_avail_mb\":"), std::string::npos) << resp;

  pipe.stop_control_ipc();
  ::unlink(sock.c_str());
}


TEST(ControlIpcTest, SwitchMapCommandValidatesPath)
{
  sloc::PipelineConfig pcfg;
  pcfg.use_global_search = false;
  sloc::LocalizerPipeline pipe(pcfg);
  const std::string sock = "/tmp/test_ipc_switch_map.sock";
  ::unlink(sock.c_str());
  std::string err;
  ASSERT_TRUE(pipe.start_control_ipc(sock, err)) << err;

  const std::string resp_missing = send_uds_line(sock, R"({"cmd":"switch_map"})");
  EXPECT_NE(resp_missing.find(R"("ok":false)"), std::string::npos) << resp_missing;

  const std::string resp_bad = send_uds_line(
    sock, R"({"cmd":"switch_map","path":"/tmp/nonexistent_map_xyz.ssmap","x":1.0,"y":2.0})");
  EXPECT_NE(resp_bad.find(R"("ok":false)"), std::string::npos) << resp_bad;

  pipe.stop_control_ipc();
  ::unlink(sock.c_str());
}


#ifdef __unix__
TEST(ControlIpcTest, TotalDeadlinePreventsSlowLorisStarvation)
{
  const std::string sock = "/tmp/test_ipc_slowloris.sock";
  ::unlink(sock.c_str());

  std::atomic<int> handler_calls{0};
  sloc::ControlIpcServer srv;
  srv.set_io_timeout_ms(200);
  std::string err;
  ASSERT_TRUE(srv.start(sock, [&](const std::string & req) {
    handler_calls.fetch_add(1, std::memory_order_relaxed);
    return std::string(R"({"ok":true,"echo":")") + sloc::json_escape(req) + R"("})";
  }, err)) << err;

  // Slow client drips 1 byte every 40 ms without sending '\n'; total deadline must evict it.
  const int slow_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  ASSERT_GE(slow_fd, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock.c_str(), sizeof(addr.sun_path) - 1u);
  ASSERT_EQ(::connect(slow_fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)), 0);

  std::thread dripper([slow_fd]() {
    const char ch = '{';
    for (int i = 0; i < 12; ++i) {
      if (::send(slow_fd, &ch, 1, MSG_NOSIGNAL) <= 0) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
  });

  // Next legitimate client should succeed promptly once the 200 ms total deadline fires.
  const auto t0 = std::chrono::steady_clock::now();
  const std::string resp = send_uds_line(sock, R"({"cmd":"ping"})");
  const auto elapsed_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - t0).count();
  dripper.join();
  ::close(slow_fd);

  EXPECT_NE(resp.find(R"("ok":true)"), std::string::npos) << resp;
  EXPECT_LT(elapsed_ms, 1500);
  EXPECT_EQ(handler_calls.load(std::memory_order_relaxed), 1);

  srv.stop();
  ::unlink(sock.c_str());
}

TEST(ControlIpcTest, StopInterruptsStalledClientPromptly)
{
  const std::string sock = "/tmp/test_ipc_stop_fast.sock";
  ::unlink(sock.c_str());

  sloc::ControlIpcServer srv;
  srv.set_io_timeout_ms(2000);
  std::string err;
  ASSERT_TRUE(srv.start(sock, [](const std::string &) {
    return std::string(R"({"ok":true})");
  }, err)) << err;

  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock.c_str(), sizeof(addr.sun_path) - 1u);
  ASSERT_EQ(::connect(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)), 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));

  const auto t0 = std::chrono::steady_clock::now();
  srv.stop();
  const auto elapsed_ms =
    std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - t0).count();
  ::close(fd);
  ::unlink(sock.c_str());

  EXPECT_LT(elapsed_ms, 500);
}

TEST(ControlIpcTest, OversizedRequestWithoutNewlineIsRejected)
{
  const std::string sock = "/tmp/test_ipc_oversized.sock";
  ::unlink(sock.c_str());

  std::atomic<int> handler_calls{0};
  sloc::ControlIpcServer srv;
  srv.set_io_timeout_ms(1000);
  std::string err;
  ASSERT_TRUE(srv.start(sock, [&](const std::string &) {
    handler_calls.fetch_add(1, std::memory_order_relaxed);
    return std::string(R"({"ok":true})");
  }, err)) << err;

  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock.c_str(), sizeof(addr.sun_path) - 1u);
  ASSERT_EQ(::connect(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)), 0);

  const std::string big(70000u, 'a');
  std::size_t sent = 0u;
  while (sent < big.size()) {
    const ssize_t n = ::send(fd, big.data() + sent, big.size() - sent, MSG_NOSIGNAL);
    if (n <= 0) {
      break;
    }
    sent += static_cast<std::size_t>(n);
  }
  std::string resp;
  char buf[512];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      break;
    }
    resp.append(buf, static_cast<std::size_t>(n));
    if (resp.find('\n') != std::string::npos) {
      break;
    }
  }
  ::close(fd);

  EXPECT_EQ(handler_calls.load(std::memory_order_relaxed), 0);
  EXPECT_NE(resp.find("request too large"), std::string::npos) << resp;

  srv.stop();
  ::unlink(sock.c_str());
}
#endif

}  // namespace
