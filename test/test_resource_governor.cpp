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
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "scan_slam/governor/cgroup_controller.hpp"
#include "scan_slam/governor/cpu_topology.hpp"
#include "scan_slam/common/logging.hpp"
#include "scan_slam/governor/governor.hpp"
#include "scan_slam/governor/policy_engine.hpp"
#include "scan_slam/localizer/localizer_pipeline.hpp"
#include "scan_slam/mapper/mapper_pipeline.hpp"

namespace
{

namespace fs = std::filesystem;

void write_text_file(const fs::path & p, const std::string & content)
{
  fs::create_directories(p.parent_path());
  std::ofstream ofs(p);
  ofs << content;
}

TEST(ResourceGovernorTest, DetectsExternalMigrationAndReusedTid)
{
  const auto root = fs::temp_directory_path() /
    ("sloc_members_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(fs::create_directory(root));
  struct Cleanup {
    fs::path path;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  } cleanup{root};
  // 使用超出 Linux PID 范围的合成 TID，避免触碰宿主线程。
  const std::string tid = "2147483646";
  const auto proc = root / "proc" / std::to_string(::getpid());
  const auto task = proc / "task" / tid;
  const auto threads = root / "pool/bg/cgroup.threads";
  write_text_file(proc / "comm", "fake_worker");
  write_text_file(task / "comm", "fake_worker");
  auto set_start = [&](int start) {
      std::string stat = tid + " (fake_worker) S";
      for (int col = 4; col < 22; ++col) {
        stat += " 0";
      }
      write_text_file(task / "stat", stat + " " + std::to_string(start));
    };
  set_start(123);
  write_text_file(root / "pool/bg/cgroup.type", "domain");
  write_text_file(root / "pool/cgroup.subtree_control", "cpu");
  sloc::gov::GovernorConfig cfg;
  cfg.proc_root = (root / "proc").string();
  cfg.cgroup_root = (root / "pool").string();
  cfg.enable_external_monitor = false;
  cfg.enable_core_audit = false;
  cfg.rules = {{"fake_worker", sloc::gov::WorkloadRole::kBackground, 0, 0.0}};
  sloc::gov::ResourceGovernor governor(cfg);
  ASSERT_TRUE(governor.tick(1.0).cgroup_active);
  write_text_file(threads, "");
  EXPECT_FALSE(governor.tick(2.0).cgroup_active);
  EXPECT_TRUE(governor.tick(3.0).cgroup_active);
  set_start(456);
  write_text_file(threads, "");
  EXPECT_TRUE(governor.tick(4.0).cgroup_active);
  std::string actual_tid;
  std::ifstream(threads) >> actual_tid;
  EXPECT_EQ(actual_tid, tid);
  ASSERT_TRUE(fs::remove(threads));
  ASSERT_TRUE(fs::create_directory(threads));
  EXPECT_FALSE(governor.tick(5.0).cgroup_active);
  EXPECT_FALSE(governor.tick(6.0).cgroup_active);
}

TEST(ResourceGovernorTest, DetectsHeterogeneousRk3399Topology)
{
  const fs::path root = fs::temp_directory_path() / "sloc_gov_topo_rk3399";
  fs::remove_all(root);
  for (int i = 0; i < 4; ++i) {
    write_text_file(root / ("cpu" + std::to_string(i)) / "cpu_capacity", "446\n");
  }
  for (int i = 4; i < 6; ++i) {
    write_text_file(root / ("cpu" + std::to_string(i)) / "cpu_capacity", "1024\n");
  }

  const auto topo = sloc::gov::detect_cpu_topology(root.string());
  EXPECT_TRUE(topo.heterogeneous);
  EXPECT_EQ(topo.big_cores.size(), 2u);
  EXPECT_EQ(topo.little_cores.size(), 4u);
  EXPECT_EQ(topo.cores_for_role(sloc::gov::WorkloadRole::kRealtime), topo.big_cores);
  EXPECT_EQ(topo.cores_for_role(sloc::gov::WorkloadRole::kBackground), topo.little_cores);
  fs::remove_all(root);
}

TEST(ResourceGovernorTest, PolicyEngineHysteresisAndAnomalyWatchdog)
{
  sloc::gov::PolicyConfig pcfg;
  pcfg.cpu_high_pct = 85.0;
  pcfg.cpu_low_pct = 65.0;
  pcfg.temp_high_c = 80.0;
  pcfg.temp_low_c = 72.0;
  pcfg.enter_hold_s = 5.0;
  pcfg.exit_hold_s = 10.0;
  pcfg.runaway_thread_cpu_pct = 95.0;
  pcfg.runaway_consecutive_ticks = 2;
  pcfg.max_process_rss_mb = 256.0;

  sloc::gov::PolicyEngine eng(pcfg);
  sloc::gov::SystemSnapshot snap;
  snap.temp_valid = true;
  snap.max_temp_c = 84.0;
  snap.system_cpu_pct = 90.0;

  // 持续超过 enter_hold_s 后进入 OVERLOAD_SHEDDING
  snap.stamp_s = 10.0;
  auto dec = eng.evaluate(snap);
  EXPECT_EQ(dec.state, sloc::gov::GovernorState::kNormal);

  snap.stamp_s = 16.0;
  dec = eng.evaluate(snap);
  EXPECT_EQ(dec.state, sloc::gov::GovernorState::kOverloadShedding);
  EXPECT_TRUE(dec.state_changed);
  EXPECT_EQ(dec.shed_level, 2);

  // 注入 RSS 超限与单线程死循环
  sloc::gov::ProcessSample ps;
  ps.pid = 1234;
  ps.comm = "scan_mapper";
  ps.rss_mb = 300.0;
  sloc::gov::ThreadSample ts;
  ts.pid = 1234;
  ts.tid = 1235;
  ts.thread_comm = "smap_loop";
  ts.cpu_pct = 99.0;
  ps.threads.push_back(ts);
  snap.processes.push_back(ps);

  snap.stamp_s = 17.0;
  dec = eng.evaluate(snap);
  EXPECT_GE(dec.anomalies.size(), 1u);
  snap.stamp_s = 18.0;
  dec = eng.evaluate(snap);
  EXPECT_GE(dec.anomalies.size(), 2u);

  // 回落并保持超过 exit_hold_s 恢复 NORMAL
  snap.processes.clear();
  snap.max_temp_c = 60.0;
  snap.system_cpu_pct = 40.0;
  snap.stamp_s = 20.0;
  (void)eng.evaluate(snap);
  snap.stamp_s = 31.0;
  dec = eng.evaluate(snap);
  EXPECT_EQ(dec.state, sloc::gov::GovernorState::kNormal);
  EXPECT_TRUE(dec.state_changed);
}

TEST(ResourceGovernorTest, DryRunTickAndInstantStopWithCurrentProcessScope)
{
  sloc::gov::GovernorConfig cfg;
  cfg.dry_run = true;
  cfg.only_current_process = true;
  cfg.interval_ms = 5000;

  sloc::gov::ResourceGovernor gov(cfg);
  const auto st = gov.tick(1.0);
  EXPECT_EQ(st.state, sloc::gov::GovernorState::kNormal);
  EXPECT_FALSE(st.cgroup_active);

  gov.start();
  const auto t0 = std::chrono::steady_clock::now();
  gov.stop();
  const double stop_ms = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - t0).count();
  // condition_variable 唤醒退出应远快于 5000ms interval
  EXPECT_LT(stop_ms, 500.0);
}

TEST(ResourceGovernorTest, PipelinesDefaultEnabledAndConfigurableOff)
{
  // 默认开启
  {
    sloc::MapperPipelineConfig mcfg;
    mcfg.governor.dry_run = true;
    EXPECT_TRUE(mcfg.enable_resource_governor);
    sloc::MapperPipeline mpipe(mcfg);
    EXPECT_TRUE(mpipe.diagnostics().governor_enabled);
    EXPECT_EQ(mpipe.active_shed_level(), 0);
    mpipe.set_active_shed_level_for_test(2);
    EXPECT_EQ(mpipe.active_shed_level(), 2);
  }
  {
    sloc::PipelineConfig lcfg;
    lcfg.governor.dry_run = true;
    EXPECT_TRUE(lcfg.enable_resource_governor);
    sloc::LocalizerPipeline lpipe(lcfg);
    EXPECT_TRUE(lpipe.diagnostics_snapshot().governor_enabled);
  }
  // 可显式关闭
  {
    sloc::MapperPipelineConfig mcfg;
    mcfg.enable_resource_governor = false;
    sloc::MapperPipeline mpipe(mcfg);
    EXPECT_FALSE(mpipe.diagnostics().governor_enabled);
  }
  {
    sloc::PipelineConfig lcfg;
    lcfg.enable_resource_governor = false;
    sloc::LocalizerPipeline lpipe(lcfg);
    EXPECT_FALSE(lpipe.diagnostics_snapshot().governor_enabled);
  }
}

TEST(ResourceGovernorTest, ReadsSixSystemHealthDimensionsAndTopExternalProcs)
{
  const fs::path root = fs::temp_directory_path() / "sloc_gov_ext_monitor_test";
  fs::remove_all(root);
  const fs::path proc_root = root / "proc";
  const fs::path thermal_root = root / "thermal";
  const fs::path cpu_root = root / "cpu";
  const fs::path disk_dir = root / "disk";
  fs::create_directories(disk_dir);

  // CPU 降频：大核从 1800MHz 降到 600MHz (ratio = 0.333)
  write_text_file(cpu_root / "cpu0" / "cpu_capacity", "446\n");
  write_text_file(cpu_root / "cpu0" / "cpufreq" / "scaling_cur_freq", "1400000\n");
  write_text_file(cpu_root / "cpu0" / "cpufreq" / "cpuinfo_max_freq", "1400000\n");
  write_text_file(cpu_root / "cpu4" / "cpu_capacity", "1024\n");
  write_text_file(cpu_root / "cpu4" / "cpufreq" / "scaling_cur_freq", "600000\n");
  write_text_file(cpu_root / "cpu4" / "cpufreq" / "cpuinfo_max_freq", "1800000\n");
  write_text_file(thermal_root / "thermal_zone0" / "temp", "82500\n");

  // PSI / meminfo / vmstat / loadavg
  write_text_file(
    proc_root / "pressure" / "cpu",
    "some avg10=32.50 avg60=12.00 avg300=5.00 total=100\n");
  write_text_file(
    proc_root / "pressure" / "memory",
    "some avg10=28.00 avg60=10.00 avg300=2.00 total=200\n");
  write_text_file(
    proc_root / "pressure" / "io",
    "some avg10=35.00 avg60=15.00 avg300=4.00 total=300\n");
  write_text_file(
    proc_root / "meminfo",
    "MemTotal:       4096000 kB\n"
    "MemAvailable:    128000 kB\n"
    "SwapTotal:      1024000 kB\n"
    "SwapFree:        512000 kB\n");
  write_text_file(proc_root / "vmstat", "pgfault 1000\npgmajfault 100\n");
  write_text_file(proc_root / "loadavg", "4.25 3.10 2.05 3/210 5555\n");

  // 初始 /proc/stat 与外部进程（ai_detector 高 CPU、rosbag2 高内存、emmc_sync 处于 D 态）
  write_text_file(proc_root / "stat", "cpu  1000 0 200 800 50 0 0 0\n");

  auto write_fake_proc = [&](
    int pid, int tid, const std::string & comm, const std::string & cmd,
    char state, std::uint64_t utime, std::uint64_t stime, int rss_kb) {
      const fs::path pp = proc_root / std::to_string(pid);
      write_text_file(pp / "comm", comm + "\n");
      write_text_file(pp / "cmdline", cmd);
      write_text_file(
        pp / "status",
        "Name:\t" + comm + "\nVmRSS:\t" + std::to_string(rss_kb) + " kB\n");
      const fs::path tp = pp / "task" / std::to_string(tid);
      write_text_file(tp / "comm", comm + "\n");
      write_text_file(
        tp / "stat",
        std::to_string(tid) + " (" + comm + ") " + std::string(1, state) +
        " 1 1 1 0 -1 0 0 0 0 0 " + std::to_string(utime) + " " +
        std::to_string(stime) + " 0 0\n");
    };

  write_fake_proc(2001, 2001, "ai_detector", "/usr/bin/ai_detector --fp16", 'R', 100, 20, 150000);
  write_fake_proc(2002, 2002, "rosbag2", "ros2 bag record -a", 'S', 10, 5, 420000);
  write_fake_proc(2003, 2003, "emmc_sync", "kworker/emmc", 'D', 5, 2, 10240);

  sloc::gov::GovernorConfig cfg;
  cfg.proc_root = proc_root.string();
  cfg.thermal_root = thermal_root.string();
  cfg.sysfs_cpu_root = cpu_root.string();
  cfg.disk_watch_path = disk_dir.string();
  cfg.dry_run = true;
  cfg.only_current_process = true;
  cfg.first_external_sample_window_ms = 0;  // 确定性测试不睡眠
  cfg.external_capture_cooldown_s = 0.0;

  sloc::gov::ResourceGovernor gov(cfg);
  std::vector<sloc::gov::SystemProcessSnapshot> captured;
  gov.set_process_snapshot_callback([&](const sloc::gov::SystemProcessSnapshot & sn) {
    captured.push_back(sn);
  });

  // Tick 1：建立 /proc/stat 与外部进程基线（因为低内存会触发首次抓拍）
  (void)gov.tick(10.0, 2.5);

  // Tick 2：推进 CPU 占满 + 高 iowait + pgmajfault 增长 + ai_detector 消耗大量 ticks
  write_text_file(proc_root / "stat", "cpu  1800 0 300 850 300 0 0 0\n");
  write_text_file(proc_root / "vmstat", "pgfault 2000\npgmajfault 142\n");
  write_fake_proc(2001, 2001, "ai_detector", "/usr/bin/ai_detector --fp16", 'R', 260, 40, 150000);
  write_fake_proc(2002, 2002, "rosbag2", "ros2 bag record -a", 'S', 12, 6, 420000);
  write_fake_proc(2003, 2003, "emmc_sync", "kworker/emmc", 'D', 5, 2, 10240);

  gov.report_scan_dt_ms(320.0);
  const auto st = gov.tick(11.0, 4.2);

  EXPECT_TRUE(st.health.temp_valid);
  EXPECT_NEAR(st.health.max_temp_c, 82.5, 0.1);
  EXPECT_TRUE(st.health.cpu_freq_valid);
  EXPECT_NEAR(st.health.cpu_freq_ratio, 600000.0 / 1800000.0, 1e-3);
  EXPECT_NEAR(st.health.psi_cpu_some10, 32.5, 0.1);
  EXPECT_NEAR(st.health.psi_mem_some10, 28.0, 0.1);
  EXPECT_NEAR(st.health.psi_io_some10, 35.0, 0.1);
  EXPECT_NEAR(st.health.mem_available_mb, 125.0, 0.5);
  EXPECT_NEAR(st.health.swap_used_mb, 500.0, 0.5);
  EXPECT_EQ(st.health.pgmajfault_delta, 42u);
  EXPECT_NEAR(st.health.loadavg_1m, 4.25, 0.01);
  EXPECT_NEAR(st.health.wakeup_jitter_ms, 4.2, 0.01);
  EXPECT_NEAR(st.health.scan_dt_max_ms, 320.0, 0.01);
  EXPECT_GT(st.health.iowait_pct, 15.0);
  EXPECT_EQ(st.health.d_state_count, 1u);

  // 验证告警覆盖降频、IO 阻塞与内存压力
  bool saw_freq = false;
  bool saw_io = false;
  bool saw_mem = false;
  for (const auto & a : st.anomalies) {
    if (a.reason == "CPU_FREQ_THROTTLED") {saw_freq = true;}
    if (a.reason == "IO_STALL") {saw_io = true;}
    if (a.reason == "MEMORY_PRESSURE") {saw_mem = true;}
  }
  EXPECT_TRUE(saw_freq);
  EXPECT_TRUE(saw_io);
  EXPECT_TRUE(saw_mem);

  // 验证 Top-N 外部进程抓拍准确抓出 ai_detector (CPU Top1)、rosbag2 (Mem Top1) 与 emmc_sync (D态)
  ASSERT_GE(captured.size(), 2u);
  const auto & latest = captured.back();
  EXPECT_EQ(latest.trigger_reason, "SCAN_DT_ANOMALY");
  ASSERT_GE(latest.top_cpu.size(), 2u);
  EXPECT_EQ(latest.top_cpu[0].comm, "ai_detector");
  EXPECT_GT(latest.top_cpu[0].cpu_pct, 100.0);
  ASSERT_GE(latest.top_mem.size(), 1u);
  EXPECT_EQ(latest.top_mem[0].comm, "rosbag2");
  EXPECT_NEAR(latest.top_mem[0].rss_mb, 420000.0 / 1024.0, 1.0);
  bool saw_d_proc = false;
  for (const auto & e : latest.top_cpu) {
    if (e.comm == "emmc_sync" && e.state == 'D') {saw_d_proc = true;}
  }
  EXPECT_TRUE(saw_d_proc);

  fs::remove_all(root);
}

TEST(ResourceGovernorTest, BlackboxAndSlocrawRoundTripSysSnapshotsAndExtendedSysStat)
{
  const fs::path root = fs::temp_directory_path() / "sloc_bb_sys_snap_roundtrip";
  fs::remove_all(root);
  fs::create_directories(root);

  sloc::gov::SystemProcessSnapshot snap;
  snap.stamp_s = 100.5;
  snap.trigger_reason = "HIGH_CPU";
  snap.health.stamp_s = 100.5;
  snap.health.system_cpu_pct = 92.4;
  snap.health.iowait_pct = 18.2;
  snap.health.max_temp_c = 81.0;
  snap.health.temp_valid = true;
  snap.health.cpu_freq_ratio = 0.5;
  snap.health.cpu_freq_valid = true;
  snap.health.psi_cpu_some10 = 40.0;
  snap.health.psi_mem_some10 = 12.0;
  snap.health.psi_io_some10 = 22.0;
  snap.health.mem_total_mb = 4096.0;
  snap.health.mem_available_mb = 210.0;
  snap.health.swap_used_mb = 300.0;
  snap.health.loadavg_1m = 5.1;
  snap.health.disk_free_mb = 1200.0;
  snap.health.disk_valid = true;
  snap.health.wakeup_jitter_ms = 6.5;
  snap.health.clock_jump_ms = 0.2;
  snap.health.scan_dt_max_ms = 290.0;
  snap.health.d_state_count = 2u;
  snap.health.pgmajfault_delta = 15u;
  snap.top_cpu.push_back({3001, 3002, "vision_node", "vision_node --trt", 145.5, 310.0, 'R'});
  snap.top_mem.push_back({3003, 3003, "rosbag2", "ros2 bag record", 12.0, 512.0, 'S'});

  // 1. SLOCBB03 round-trip
  sloc::BlackboxBundle bb;
  bb.trigger_stamp_s = 100.5;
  bb.reason = sloc::BlackboxTrigger::kIoOrSystemError;
  bb.role = sloc::BlackboxRole::kLocalizer;
  bb.seq_id = 7u;
  bb.sys_snapshots.push_back(snap);

  const fs::path bb_path = root / "test_sys.slocbb";
  ASSERT_TRUE(sloc::save_blackbox_bundle(bb_path.string(), bb));
  sloc::BlackboxBundle loaded_bb;
  ASSERT_TRUE(sloc::load_blackbox_bundle(bb_path.string(), loaded_bb));
  ASSERT_EQ(loaded_bb.sys_snapshots.size(), 1u);
  EXPECT_EQ(loaded_bb.sys_snapshots[0].trigger_reason, "HIGH_CPU");
  EXPECT_NEAR(loaded_bb.sys_snapshots[0].health.system_cpu_pct, 92.4, 0.1);
  EXPECT_NEAR(loaded_bb.sys_snapshots[0].health.cpu_freq_ratio, 0.5, 0.01);
  EXPECT_EQ(loaded_bb.sys_snapshots[0].health.d_state_count, 2u);
  ASSERT_EQ(loaded_bb.sys_snapshots[0].top_cpu.size(), 1u);
  EXPECT_EQ(loaded_bb.sys_snapshots[0].top_cpu[0].comm, "vision_node");
  ASSERT_EQ(loaded_bb.sys_snapshots[0].top_mem.size(), 1u);
  EXPECT_EQ(loaded_bb.sys_snapshots[0].top_mem[0].comm, "rosbag2");

  // 2. SLOCRAW1 round-trip (extended kSysStat + kSysProcSnapshot)
  const fs::path raw_path = root / "test_sys.slocraw";
  {
    sloc::SlocdsRecorder rec;
    std::string err;
    ASSERT_TRUE(rec.start(raw_path.string(), err)) << err;
    sloc::RecordedSysStat st{};
    st.stamp_s = 100.5;
    st.rss_mb = 128.0f;
    st.system_cpu_pct = 92.4f;
    st.max_temp_c = 81.0f;
    st.governor_state = 2u;
    st.shed_level = 2u;
    st.temp_valid = true;
    st.iowait_pct = 18.2f;
    st.cpu_freq_ratio = 0.5f;
    st.cpu_freq_valid = true;
    st.psi_cpu_some10 = 40.0f;
    st.mem_available_mb = 210.0f;
    st.wakeup_jitter_ms = 6.5f;
    st.d_state_count = 2u;
    rec.record_sys_stat(st);
    rec.record_sys_proc_snapshot(snap);
    rec.stop();
  }

  sloc::SlocRawDataset ds;
  std::string err;
  ASSERT_TRUE(sloc::read_slocraw_file(raw_path.string(), ds, err)) << err;
  ASSERT_EQ(ds.sys_stats.size(), 1u);
  EXPECT_NEAR(ds.sys_stats[0].system_cpu_pct, 92.4f, 0.1f);
  EXPECT_NEAR(ds.sys_stats[0].max_temp_c, 81.0f, 0.1f);
  EXPECT_EQ(ds.sys_stats[0].shed_level, 2u);
  EXPECT_NEAR(ds.sys_stats[0].cpu_freq_ratio, 0.5f, 0.01f);
  EXPECT_EQ(ds.sys_stats[0].d_state_count, 2u);
  ASSERT_EQ(ds.sys_proc_snapshots.size(), 1u);
  EXPECT_EQ(ds.sys_proc_snapshots[0].trigger_reason, "HIGH_CPU");
  ASSERT_EQ(ds.sys_proc_snapshots[0].top_cpu.size(), 1u);
  EXPECT_EQ(ds.sys_proc_snapshots[0].top_cpu[0].comm, "vision_node");

  fs::remove_all(root);
}

TEST(ResourceGovernorTest, ConcurrentManualAndAutomaticStopFlushOneRecording)
{
  const auto path = fs::temp_directory_path() /
    ("sloc_stop_" + std::to_string(getpid()) + ".slocraw");
  sloc::SlocdsRecorder recorder;
  std::string err;
  for (int round = 0; round < 8; ++round) {
    ASSERT_TRUE(recorder.start(path.string(), err)) << err;
    for (int i = 0; i < 128; ++i) {
      recorder.record_imu(1. + i * .01, .1);
    }
    // Stop again while the first caller may still be flushing the writer.
    std::thread automatic([&recorder]() {recorder.stop();});
    while (recorder.is_recording()) {
      std::this_thread::yield();
    }
    recorder.stop();
    automatic.join();
    ASSERT_FALSE(recorder.is_recording());
    sloc::SlocRawDataset data;
    ASSERT_TRUE(sloc::read_slocraw_file(path.string(), data, err)) << err;
    EXPECT_EQ(data.imus.size(), 128u);
    EXPECT_EQ(data.crc_errors, 0u);
    EXPECT_FALSE(data.truncated_tail);
  }
  fs::remove(path);
}

TEST(ResourceGovernorTest, DiskLowAutoStopsActiveSlocrawRecording)
{
  const fs::path root = fs::temp_directory_path() / "sloc_gov_disk_brake";
  fs::remove_all(root);
  fs::create_directories(root);

  sloc::PipelineConfig cfg;
  cfg.blackbox.enabled = false;
  cfg.governor.dry_run = true;
  cfg.governor.interval_ms = 120;
  cfg.governor.disk_watch_path = root.string();
  cfg.governor.disk_low_mb = 1e12;  // 强制触发 SYS_DISK_LOW
  cfg.governor.first_external_sample_window_ms = 0;

  sloc::LocalizerPipeline pipe(cfg);
  std::string err;
  ASSERT_TRUE(pipe.start_recording((root / "rec.slocraw").string(), err)) << err;

  bool saw_disk_low = false;
  for (int i = 0; i < 30; ++i) {
    for (const auto & f : pipe.recent_faults(32)) {
      if (f.code == sloc::FaultCode::kSysDiskLow &&
        f.detail_str().find("auto-stopped") != std::string::npos)
      {
        saw_disk_low = true;
        break;
      }
    }
    if (saw_disk_low) {break;}
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  EXPECT_TRUE(saw_disk_low);
  pipe.stop_recording();
  fs::remove_all(root);
}


TEST(ResourceGovernorTest, CoreAuditDetectsComplianceMismatchAndContention)
{
  const fs::path root = fs::temp_directory_path() / "sloc_gov_core_audit_test";
  fs::remove_all(root);
  const fs::path proc_root = root / "proc";
  const fs::path sys_cpu = root / "sys_cpu";
  const fs::path thermal = root / "thermal";
  const fs::path cgroup = root / "cgroup";

  const int self_pid = static_cast<int>(::getpid());
  const std::string self_pid_s = std::to_string(self_pid);

  // 构造 6 核大小核拓扑 (0-3 小核, 4-5 大核)
  for (int c = 0; c < 6; ++c) {
    const std::string cap = (c < 4) ? "400" : "1024";
    write_text_file(
      sys_cpu / ("cpu" + std::to_string(c)) / "cpu_capacity", cap + "\n");
  }
  write_text_file(sys_cpu / "online", "0-5\n");
  write_text_file(sys_cpu / "isolated", "2-3\n");
  write_text_file(thermal / "thermal_zone0" / "temp", "45000\n");
  write_text_file(proc_root / "meminfo", "MemTotal: 4096000 kB\nMemAvailable: 2048000 kB\n");
  write_text_file(proc_root / "loadavg", "0.50 0.40 0.30 1/100 1000\n");
  write_text_file(
    proc_root / "stat",
    "cpu  1000 0 100 9000 0 0 0 0\n"
    "cpu0 200 0 20 1800 0 0 0 0\n"
    "cpu1 200 0 20 1800 0 0 0 0\n"
    "cpu2 100 0 0 1900 0 0 0 0\n"
    "cpu3 100 0 0 1900 0 0 0 0\n");

  // 本进程已正确绑定到 [2, 3]，且外部进程与 IRQ 均在 [0, 1]
  write_text_file(
    proc_root / self_pid_s / "status",
    "Name:\tscan_localizer\nVmSize:\t102400 kB\nCpus_allowed_list:\t2-3\n");
  write_text_file(
    proc_root / self_pid_s / "task" / self_pid_s / "comm", "sloc_match\n");
  write_text_file(
    proc_root / self_pid_s / "task" / self_pid_s / "status",
    "Name:\tsloc_match\nVmSize:\t102400 kB\nCpus_allowed_list:\t3\n"
    "nonvoluntary_ctxt_switches:\t2\n");
  auto make_stat = [](const std::string & tid_s, std::uint64_t ut, int cpu) {
    std::ostringstream oss;
    oss << tid_s << " (sloc_match) S";
    for (int i = 0; i <= 36; ++i) {
      if (i == 11) {
        oss << ' ' << ut;
      } else if (i == 36) {
        oss << ' ' << cpu;
      } else {
        oss << " 0";
      }
    }
    oss << '\n';
    return oss.str();
  };
  write_text_file(
    proc_root / self_pid_s / "task" / self_pid_s / "stat",
    make_stat(self_pid_s, 100, 3));

  write_text_file(
    proc_root / "9001" / "status",
    "Name:\tsystemd\nVmSize:\t50000 kB\nCpus_allowed_list:\t0-1\n");
  write_text_file(proc_root / "irq" / "42" / "smp_affinity_list", "0-1\n");

  std::vector<std::pair<sloc::LogLevel, std::string>> logs;
  sloc::set_log_callback(
    [&](sloc::LogLevel lv, const char * tag, const std::string & msg) {
      if (std::string(tag) == "governor") {
        logs.emplace_back(lv, msg);
      }
    });

  sloc::gov::GovernorConfig cfg;
  cfg.proc_root = proc_root.string();
  cfg.sysfs_cpu_root = sys_cpu.string();
  cfg.thermal_root = thermal.string();
  cfg.cgroup_root = cgroup.string();
  cfg.disk_watch_path = root.string();
  cfg.dry_run = true;
  cfg.only_current_process = true;
  cfg.enable_external_monitor = false;
  cfg.enable_core_audit = true;
  cfg.require_exclusive_core = true;
  cfg.expected_exclusive_cpus = {2, 3};
  cfg.core_stolen_warn_pct = 10.0;
  cfg.core_nonvoluntary_ctx_warn = 5u;
  cfg.static_audit_period_ticks = 1;

  sloc::gov::ResourceGovernor gov(cfg);

  // 1. 合规基线
  const auto st1 = gov.tick(1.0, 0.0);
  EXPECT_TRUE(st1.core_audit.audited);
  EXPECT_TRUE(st1.core_audit.compliant);
  EXPECT_FALSE(st1.core_audit.contention_active);
  EXPECT_EQ(st1.core_audit.external_overlapping_procs, 0u);
  EXPECT_EQ(st1.core_audit.overlapping_irqs, 0u);
  ASSERT_FALSE(logs.empty());
  EXPECT_EQ(logs.back().first, sloc::LogLevel::kInfo);
  EXPECT_NE(logs.back().second.find("core_audit OK"), std::string::npos);

  // 2. 模拟系统配置不合规 + 运行期核被抢占：
  //    外部进程与 IRQ 落入 CPU 3；CPU 3 产生大量外部 busy ticks；RT 线程非自愿切换暴涨
  write_text_file(
    proc_root / "9001" / "status",
    "Name:\tffmpeg\nVmSize:\t50000 kB\nCpus_allowed_list:\t0-5\n");
  write_text_file(proc_root / "irq" / "42" / "smp_affinity_list", "3\n");
  write_text_file(
    proc_root / self_pid_s / "task" / self_pid_s / "status",
    "Name:\tsloc_match\nVmSize:\t102400 kB\nCpus_allowed_list:\t3\n"
    "nonvoluntary_ctxt_switches:\t14\n");
  write_text_file(
    proc_root / self_pid_s / "task" / self_pid_s / "stat",
    make_stat(self_pid_s, 110, 3));
  write_text_file(
    proc_root / "stat",
    "cpu  1100 0 110 9050 0 0 0 0\n"
    "cpu0 210 0 20 1850 0 0 0 0\n"
    "cpu1 210 0 20 1850 0 0 0 0\n"
    "cpu2 100 0 0 1980 0 0 0 0\n"
    "cpu3 160 0 20 1910 0 0 0 0\n");

  const auto st2 = gov.tick(2.0, 0.0);
  EXPECT_FALSE(st2.core_audit.compliant);
  EXPECT_TRUE(st2.core_audit.contention_active);
  EXPECT_GE(st2.core_audit.external_overlapping_procs, 1u);
  EXPECT_GE(st2.core_audit.overlapping_irqs, 1u);
  EXPECT_EQ(st2.core_audit.rt_nonvoluntary_ctx_delta, 12u);
  EXPECT_GT(st2.core_audit.max_stolen_cpu_pct, 10.0);

  bool saw_core_anom = false;
  for (const auto & a : st2.anomalies) {
    if (a.reason == "CORE_CONTENTION") {saw_core_anom = true;}
  }
  EXPECT_TRUE(saw_core_anom);

  bool saw_mismatch_log = false;
  bool saw_contention_log = false;
  for (const auto & lg : logs) {
    if (lg.first == sloc::LogLevel::kWarn &&
      lg.second.find("core_audit MISMATCH") != std::string::npos)
    {
      saw_mismatch_log = true;
    }
    if (lg.first == sloc::LogLevel::kWarn &&
      lg.second.find("core_audit CONTENTION") != std::string::npos)
    {
      saw_contention_log = true;
    }
  }
  EXPECT_TRUE(saw_mismatch_log);
  EXPECT_TRUE(saw_contention_log);

  sloc::set_log_callback(nullptr);
  fs::remove_all(root);
}

TEST(ResourceGovernorTest, ConcurrentStartStopIsSafe)
{
  sloc::gov::GovernorConfig cfg;
  sloc::gov::ResourceGovernor gov(cfg);
  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&gov, i]() {
      for (int k = 0; k < 5; ++k) {
        if ((i + k) % 2 == 0) {
          gov.start();
        } else {
          gov.stop();
        }
      }
    });
  }
  for (auto & t : threads) {
    t.join();
  }
  gov.stop();
}

}  // namespace
