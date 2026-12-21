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

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "scan_slam/governor/cgroup_controller.hpp"
#include "scan_slam/governor/cpu_topology.hpp"
#include "scan_slam/governor/policy_engine.hpp"
#include "scan_slam/governor/proc_monitor.hpp"

namespace sloc::gov {

struct ThreadRule {
  std::string pattern;  // 进程名或线程名子串匹配（如 "scan_localizer", "sloc_global"）
  WorkloadRole role{WorkloadRole::kBackground};
  int nice_value{0};
  double rss_limit_mb{0.0};  // >0 时覆盖默认进程 RSS 上限
};

struct GovernorConfig {
  std::string sysfs_cpu_root{"/sys/devices/system/cpu"};
  std::string proc_root{"/proc"};
  std::string thermal_root{"/sys/class/thermal"};
  std::string cgroup_root{"/sys/fs/cgroup/robot_governor"};
  std::string disk_watch_path{"/tmp"};
  bool dry_run{false};
  bool only_current_process{true};  // 嵌入式默认仅治理本进程线程，降低 >95% /proc 扫描开销
  int interval_ms{1000};
  PolicyConfig policy{};

  // 轻量哨兵 + 按需全系统 Top-N 外部进程抓拍配置
  bool enable_external_monitor{true};
  double external_capture_cpu_pct{80.0};
  double external_capture_iowait_pct{15.0};
  double external_capture_mem_avail_mb{256.0};
  double external_capture_scan_dt_ms{250.0};
  double external_capture_cooldown_s{2.0};
  std::size_t top_cpu_count{8u};
  std::size_t top_mem_count{5u};
  int first_external_sample_window_ms{50};

  // 6 类整机健康告警阈值
  double freq_throttle_ratio{0.70};
  double io_stall_iowait_pct{20.0};
  double io_stall_psi_pct{25.0};
  double mem_pressure_avail_mb{256.0};
  double mem_pressure_psi_pct{25.0};
  double clock_jump_warn_ms{500.0};
  double disk_low_mb{512.0};

  // 运行时独占核与系统配置合规性自检
  bool enable_core_audit{true};
  bool require_exclusive_core{false};
  std::vector<int> expected_exclusive_cpus;
  double core_stolen_warn_pct{10.0};
  std::uint64_t core_nonvoluntary_ctx_warn{5u};
  int static_audit_period_ticks{30};

  std::vector<ThreadRule> rules{
      {"sloc_match", WorkloadRole::kRealtime, -5, 512.0},
      {"smap_match", WorkloadRole::kRealtime, -5, 512.0},
      {"scan_localizer", WorkloadRole::kRealtime, -5, 512.0},
      {"scan_mapper", WorkloadRole::kRealtime, -5, 512.0},
      {"sloc_global", WorkloadRole::kBackground, 10, 0.0},
      {"smap_loop", WorkloadRole::kBackground, 10, 0.0},
      {"sloc_loop", WorkloadRole::kBackground, 10, 0.0},
      {"sloc_blackbox", WorkloadRole::kBackground, 10, 0.0},
      {"sloc_bb", WorkloadRole::kBackground, 10, 0.0},
      {"sloc_rec", WorkloadRole::kBackground, 10, 0.0},
      {"sloc_ipc", WorkloadRole::kBackground, 10, 0.0},
      {"sloc_gov", WorkloadRole::kBackground, 10, 0.0},
      {"smap_mapbuild", WorkloadRole::kBackground, 10, 0.0},
      {"smap_patch", WorkloadRole::kBackground, 10, 0.0},
      {"controller_serv", WorkloadRole::kRealtime, -5, 512.0},
      {"planner_server", WorkloadRole::kNavigation, 0, 768.0},
      {"rosbag2", WorkloadRole::kBackground, 10, 512.0},
  };
};

struct GovernorStatus {
  double stamp_s{0.0};
  GovernorState state{GovernorState::kNormal};
  double system_cpu_pct{0.0};
  double max_temp_c{0.0};
  bool temp_valid{false};
  int bg_cpu_max_pct{50};
  int shed_level{0};
  bool cgroup_active{false};
  std::size_t managed_threads{0};
  SystemHealthMetrics health{};
  std::uint64_t external_captures{0};
  CoreAuditStatus core_audit{};
  std::vector<AnomalyEvent> anomalies;
};

class ResourceGovernor {
 public:
  using ShedCallback = std::function<void(int shed_level, GovernorState state)>;
  using AnomalyCallback = std::function<void(const std::vector<AnomalyEvent>& anomalies)>;
  using ProcessSnapshotCallback = std::function<void(const SystemProcessSnapshot& snap)>;

  explicit ResourceGovernor(GovernorConfig cfg = {});
  ~ResourceGovernor();

  ResourceGovernor(const ResourceGovernor&) = delete;
  ResourceGovernor& operator=(const ResourceGovernor&) = delete;

  void set_shed_callback(ShedCallback cb);
  void set_anomaly_callback(AnomalyCallback cb);
  void set_process_snapshot_callback(ProcessSnapshotCallback cb);

  // 由业务主线程上报最新激光帧间隔（用于触发 dt > 250ms 异常抓拍）
  void report_scan_dt_ms(double dt_ms);

  // 由黑匣子或控制面请求立即在后台线程抓拍一次外部进程 Top-N 快照
  void request_external_capture(const std::string& reason);

  // 执行单次采样、策略评估与资源治理（可由外部定时器或测试确定性驱动）
  GovernorStatus tick(double now_s, double wakeup_jitter_ms = 0.0);

  void start();
  void stop();

  const CpuTopology& topology() const {
    return topo_;
  }
  GovernorStatus last_status() const;
  SystemProcessSnapshot last_process_snapshot() const;
  // 同步执行一次按需全系统外部进程 Top-N 抓拍（供 UDS 控制面实时查询）
  SystemProcessSnapshot capture_external_now(const std::string& reason = "IPC_QUERY");

 private:
  void apply_pool_configs(int bg_cpu_max_pct);
  void run_loop();
  const ThreadRule* match_rule(const std::string& proc_comm, const std::string& thread_comm) const;

  GovernorConfig cfg_;
  CpuTopology topo_;
  ProcMonitor monitor_;
  CgroupController cgroup_;
  PolicyEngine policy_;

  mutable std::mutex mtx_;
  GovernorStatus last_status_{};
  SystemProcessSnapshot last_proc_snapshot_{};
  ShedCallback shed_cb_;
  AnomalyCallback anomaly_cb_;
  ProcessSnapshotCallback proc_snap_cb_;
  int last_bg_pct_{-1};
  struct ThreadBinding {
    WorkloadRole role;
    bool in_pool;
    std::uint64_t start_ticks;
  };
  std::unordered_map<WorkloadRole, bool> pool_ready_;
  std::unordered_map<int, ThreadBinding> pinned_tids_;
  double last_ext_capture_s_{-1e18};
  std::atomic<std::uint64_t> external_captures_{0};
  std::atomic<double> pending_scan_dt_ms_{0.0};
  std::string pending_capture_reason_;
  std::atomic<bool> force_capture_requested_{false};
  int core_audit_ticks_{0};
  bool has_logged_core_compliance_{false};
  bool last_core_compliant_{true};
  std::string last_core_audit_summary_;
  double last_core_contention_log_s_{-1e18};

  std::mutex lifecycle_mtx_;
  std::mutex stop_mtx_;
  std::condition_variable stop_cv_;
  std::atomic<bool> running_{false};
  std::thread worker_;
};

}  // namespace sloc::gov
