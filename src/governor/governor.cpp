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

#include "scan_slam/governor/governor.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/thread_utils.hpp"

namespace sloc::gov {

ResourceGovernor::ResourceGovernor(GovernorConfig cfg)
    : cfg_(std::move(cfg)),
      topo_(detect_cpu_topology(cfg_.sysfs_cpu_root)),
      monitor_(cfg_.proc_root, cfg_.thermal_root, cfg_.sysfs_cpu_root, cfg_.disk_watch_path),
      cgroup_(cfg_.cgroup_root, cfg_.dry_run),
      policy_(cfg_.policy) {
  apply_pool_configs(cfg_.policy.bg_cpu_max_normal_pct);
}

ResourceGovernor::~ResourceGovernor() {
  stop();
}

void ResourceGovernor::set_shed_callback(ShedCallback cb) {
  std::lock_guard<std::mutex> lk(mtx_);
  shed_cb_ = std::move(cb);
}

void ResourceGovernor::set_anomaly_callback(AnomalyCallback cb) {
  std::lock_guard<std::mutex> lk(mtx_);
  anomaly_cb_ = std::move(cb);
}

void ResourceGovernor::set_process_snapshot_callback(ProcessSnapshotCallback cb) {
  std::lock_guard<std::mutex> lk(mtx_);
  proc_snap_cb_ = std::move(cb);
}

void ResourceGovernor::report_scan_dt_ms(double dt_ms) {
  if (!std::isfinite(dt_ms) || dt_ms <= 0.0) {
    return;
  }
  double prev = pending_scan_dt_ms_.load(std::memory_order_relaxed);
  while (dt_ms > prev && !pending_scan_dt_ms_.compare_exchange_weak(
                             prev, dt_ms, std::memory_order_release, std::memory_order_relaxed)) {
  }
  if (cfg_.enable_external_monitor && dt_ms >= cfg_.external_capture_scan_dt_ms) {
    request_external_capture("SCAN_DT_ANOMALY");
  }
}

void ResourceGovernor::request_external_capture(const std::string& reason) {
  if (!cfg_.enable_external_monitor) {
    return;
  }
  {
    std::lock_guard<std::mutex> lk(stop_mtx_);
    force_capture_requested_.store(true, std::memory_order_release);
    pending_capture_reason_ = reason.empty() ? "EXTERNAL_REQUEST" : reason;
  }
  stop_cv_.notify_one();
}

void ResourceGovernor::apply_pool_configs(int bg_cpu_max_pct) {
  if (bg_cpu_max_pct == last_bg_pct_) {
    return;
  }
  last_bg_pct_ = bg_cpu_max_pct;

  PoolLimits rt;
  rt.cpus = topo_.cores_for_role(WorkloadRole::kRealtime);
  rt.cpu_weight = 1000;
  rt.cpu_max_pct = 0;  // 关键实时链路绝不硬限流
  pool_ready_[WorkloadRole::kRealtime] = cgroup_.configure_pool(WorkloadRole::kRealtime, rt);

  PoolLimits nav;
  nav.cpus = topo_.cores_for_role(WorkloadRole::kNavigation);
  nav.cpu_weight = 300;
  nav.cpu_max_pct = 0;
  pool_ready_[WorkloadRole::kNavigation] = cgroup_.configure_pool(WorkloadRole::kNavigation, nav);

  PoolLimits bg;
  bg.cpus = topo_.cores_for_role(WorkloadRole::kBackground);
  bg.cpu_weight = 50;
  bg.cpu_max_pct = bg_cpu_max_pct;
  pool_ready_[WorkloadRole::kBackground] = cgroup_.configure_pool(WorkloadRole::kBackground, bg);
}

const ThreadRule* ResourceGovernor::match_rule(const std::string& proc_comm,
                                               const std::string& thread_comm) const {
  // 优先匹配更精确的线程名（如 sloc_global 优先于父进程 scan_localizer）
  for (const auto& r : cfg_.rules) {
    if (!r.pattern.empty() && thread_comm.find(r.pattern) != std::string::npos) {
      return &r;
    }
  }
  for (const auto& r : cfg_.rules) {
    if (!r.pattern.empty() && proc_comm.find(r.pattern) != std::string::npos) {
      return &r;
    }
  }
  return nullptr;
}

GovernorStatus ResourceGovernor::tick(double now_s, double wakeup_jitter_ms) {
  std::vector<std::string> patterns;
  patterns.reserve(cfg_.rules.size());
  for (const auto& r : cfg_.rules) {
    patterns.push_back(r.pattern);
  }

  const int target_pid = cfg_.only_current_process ? static_cast<int>(::getpid()) : -1;
  SystemSnapshot snap = monitor_.sample(now_s, patterns, target_pid);
  snap.health.wakeup_jitter_ms = std::max(0.0, wakeup_jitter_ms);
  snap.health.scan_dt_max_ms = pending_scan_dt_ms_.exchange(0.0, std::memory_order_acq_rel);

  PolicyDecision dec = policy_.evaluate(snap);

  if (dec.bg_cpu_max_pct != last_bg_pct_) {
    apply_pool_configs(dec.bg_cpu_max_pct);
  }

  std::size_t managed = 0;
  std::size_t in_pool = 0;
  std::unordered_set<int> alive_tids;
  for (const auto& proc : snap.processes) {
    for (const auto& th : proc.threads) {
      const ThreadRule* rule = match_rule(proc.comm, th.thread_comm);
      if (rule == nullptr) {
        continue;
      }
      ++managed;
      alive_tids.insert(th.tid);
      // 仅对新发现或角色变更的线程执行一次绑核，绝不每周期重复迁核打穿缓存
      const bool ready = pool_ready_[rule->role];
      auto it = pinned_tids_.find(th.tid);
      if (it == pinned_tids_.end() || it->second.role != rule->role ||
          it->second.start_ticks != th.start_ticks) {
        const auto cpus = topo_.cores_for_role(rule->role);
        const auto rep = cgroup_.apply_thread(th.tid, rule->role, cpus, rule->nice_value, ready);
        pinned_tids_.insert_or_assign(th.tid,
                                      ThreadBinding{rule->role, rep.cgroup_used, th.start_ticks});
      } else if (ready && !it->second.in_pool) {
        // 仅重试入池，避免周期性重绑 CPU 和重设 nice。
        it->second.in_pool = cgroup_.apply_thread(th.tid, rule->role, {}, 0).cgroup_used;
      }
    }
  }

  // 低频治理周期每个池只读一次。外部迁组或读权限撤销时立即撤销成功状态，
  // 下一周期仅重试失效的线程，避免无条件重复写入 cgroup.threads。
  for (const auto& [role, ready] : pool_ready_) {
    if (!ready) {
      continue;
    }
    const auto members = cgroup_.pool_threads(role);
    for (int tid : alive_tids) {
      auto& binding = pinned_tids_.at(tid);
      if (binding.role == role) {
        binding.in_pool = members.contains(tid);
        if (binding.in_pool) {
          ++in_pool;
        }
      }
    }
  }
  for (auto it = pinned_tids_.begin(); it != pinned_tids_.end();) {
    if (alive_tids.find(it->first) == alive_tids.end()) {
      it = pinned_tids_.erase(it);
    } else {
      ++it;
    }
  }

  // 评估 6 类整机健康异常并并入 anomalies（复用现有故障闭环）
  const auto& h = snap.health;
  if (h.cpu_freq_valid && h.cpu_freq_ratio < cfg_.freq_throttle_ratio &&
      (h.system_cpu_pct >= 50.0 || (h.temp_valid && h.max_temp_c >= cfg_.policy.temp_low_c))) {
    dec.anomalies.push_back({0, 0, "cpu_freq_throttled", "CPU_FREQ_THROTTLED", h.cpu_freq_ratio});
  }
  if (h.iowait_pct >= cfg_.io_stall_iowait_pct || h.psi_io_some10 >= cfg_.io_stall_psi_pct) {
    dec.anomalies.push_back(
        {0, 0, "sys_io_stall", "IO_STALL", std::max(h.iowait_pct, h.psi_io_some10)});
  }
  const bool mem_low =
      (h.mem_available_mb > 0.0 && h.mem_available_mb < cfg_.mem_pressure_avail_mb) ||
      (h.mem_total_mb > 0.0 && h.mem_available_mb > 0.0 &&
       (h.mem_available_mb / h.mem_total_mb) < 0.10) ||
      (h.psi_mem_some10 >= cfg_.mem_pressure_psi_pct);
  if (mem_low) {
    dec.anomalies.push_back({0, 0, "sys_mem_pressure", "MEMORY_PRESSURE",
                             h.mem_available_mb > 0.0 ? h.mem_available_mb : h.psi_mem_some10});
  }
  if (h.clock_jump_ms >= cfg_.clock_jump_warn_ms) {
    dec.anomalies.push_back({0, 0, "sys_clock_jump", "CLOCK_JUMP", h.clock_jump_ms});
  }
  if (h.disk_valid && h.disk_free_mb < cfg_.disk_low_mb) {
    dec.anomalies.push_back({0, 0, "sys_disk_low", "DISK_LOW", h.disk_free_mb});
  }

  CoreAuditStatus core_audit;
  if (cfg_.enable_core_audit) {
    CoreAuditConfig acfg;
    acfg.require_exclusive_core = cfg_.require_exclusive_core;
    acfg.expected_exclusive_cpus = cfg_.expected_exclusive_cpus;
    acfg.stolen_warn_pct = cfg_.core_stolen_warn_pct;
    acfg.nonvoluntary_ctx_warn = cfg_.core_nonvoluntary_ctx_warn;
    for (const auto& r : cfg_.rules) {
      if (r.role == WorkloadRole::kRealtime && !r.pattern.empty()) {
        acfg.rt_thread_patterns.push_back(r.pattern);
      }
    }
    const int period = std::max(1, cfg_.static_audit_period_ticks);
    const bool scan_static = (core_audit_ticks_ == 0) || ((core_audit_ticks_ % period) == 0);
    ++core_audit_ticks_;
    core_audit = monitor_.audit_core_exclusivity(acfg, static_cast<int>(::getpid()), scan_static);

    if (!has_logged_core_compliance_ || core_audit.compliant != last_core_compliant_ ||
        (!core_audit.compliant && core_audit.summary != last_core_audit_summary_)) {
      if (core_audit.compliant) {
        sloc::log_message(sloc::LogLevel::kInfo, "governor",
                          "core_audit OK: " + core_audit.summary);
      } else {
        sloc::log_message(sloc::LogLevel::kWarn, "governor",
                          "core_audit MISMATCH: " + core_audit.summary);
      }
      has_logged_core_compliance_ = true;
      last_core_compliant_ = core_audit.compliant;
      last_core_audit_summary_ = core_audit.summary;
    }

    if (core_audit.contention_active) {
      dec.anomalies.push_back(
          {0, 0, core_audit.summary, "CORE_CONTENTION", core_audit.max_stolen_cpu_pct});
      if (last_core_contention_log_s_ < -1e17 || (now_s - last_core_contention_log_s_) >= 10.0) {
        sloc::log_message(sloc::LogLevel::kWarn, "governor",
                          "core_audit CONTENTION: " + core_audit.summary);
        last_core_contention_log_s_ = now_s;
      }
    }
  }

  // 条件触发按需全系统 Top-N 外部进程抓拍
  bool force_cap = false;
  std::string force_reason;
  {
    std::lock_guard<std::mutex> lk(stop_mtx_);
    if (force_capture_requested_.exchange(false, std::memory_order_acq_rel)) {
      force_cap = true;
      force_reason = std::move(pending_capture_reason_);
      pending_capture_reason_.clear();
    }
  }

  std::string trigger_reason;
  if (cfg_.enable_external_monitor) {
    if (force_cap) {
      trigger_reason = force_reason.empty() ? "FORCED" : force_reason;
    } else if (h.scan_dt_max_ms >= cfg_.external_capture_scan_dt_ms) {
      trigger_reason = "SCAN_DT_ANOMALY";
    } else if (h.system_cpu_pct >= cfg_.external_capture_cpu_pct) {
      trigger_reason = "HIGH_CPU";
    } else if (h.iowait_pct >= cfg_.external_capture_iowait_pct ||
               h.psi_io_some10 >= cfg_.io_stall_psi_pct) {
      trigger_reason = "HIGH_IOWAIT";
    } else if (mem_low || (h.mem_available_mb > 0.0 &&
                           h.mem_available_mb < cfg_.external_capture_mem_avail_mb)) {
      trigger_reason = "LOW_MEM";
    } else if (dec.shed_level >= 1) {
      trigger_reason = "GOV_SHED";
    }
  }

  bool captured_proc_snap = false;
  SystemProcessSnapshot proc_snap;
  const bool cooldown_ok = force_cap || (last_ext_capture_s_ < -1e17) ||
                           ((now_s - last_ext_capture_s_) >= cfg_.external_capture_cooldown_s);
  if (!trigger_reason.empty() && cooldown_ok) {
    proc_snap =
        monitor_.sample_top_processes(now_s, trigger_reason, snap.health, cfg_.top_cpu_count,
                                      cfg_.top_mem_count, cfg_.first_external_sample_window_ms);
    snap.health.d_state_count = proc_snap.health.d_state_count;
    last_ext_capture_s_ = now_s;
    external_captures_.fetch_add(1u, std::memory_order_acq_rel);
    captured_proc_snap = true;
  }

  GovernorStatus st;
  st.stamp_s = now_s;
  st.state = dec.state;
  st.system_cpu_pct = snap.system_cpu_pct;
  st.max_temp_c = snap.max_temp_c;
  st.temp_valid = snap.temp_valid;
  st.bg_cpu_max_pct = dec.bg_cpu_max_pct;
  st.shed_level = dec.shed_level;
  st.cgroup_active = managed > 0 && in_pool == managed;
  st.managed_threads = managed;
  st.health = snap.health;
  st.core_audit = std::move(core_audit);
  st.anomalies = dec.anomalies;

  ShedCallback cb;
  AnomalyCallback acb;
  ProcessSnapshotCallback pscb;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    st.external_captures = external_captures_.load(std::memory_order_acquire);
    last_status_ = st;
    if (captured_proc_snap) {
      last_proc_snapshot_ = proc_snap;
      pscb = proc_snap_cb_;
    }
    if (dec.state_changed) {
      cb = shed_cb_;
    }
    if (!dec.anomalies.empty()) {
      acb = anomaly_cb_;
    }
  }
  if (pscb) {
    pscb(proc_snap);
  }
  if (cb) {
    cb(dec.shed_level, dec.state);
  }
  if (acb) {
    acb(dec.anomalies);
  }
  return st;
}

void ResourceGovernor::run_loop() {
  (void)set_current_thread_name("sloc_gov");
  const int sleep_ms = (cfg_.interval_ms > 100) ? cfg_.interval_ms : 1000;
  double last_jitter_ms = 0.0;
  while (running_.load(std::memory_order_acquire)) {
    const double now_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    (void)tick(now_s, last_jitter_ms);
    const auto t_sleep0 = std::chrono::steady_clock::now();
    bool woken_early = false;
    {
      std::unique_lock<std::mutex> lk(stop_mtx_);
      woken_early = stop_cv_.wait_for(lk, std::chrono::milliseconds(sleep_ms), [this]() {
        return !running_.load(std::memory_order_acquire) ||
               force_capture_requested_.load(std::memory_order_acquire);
      });
    }
    if (!woken_early) {
      const double actual_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sleep0)
              .count();
      last_jitter_ms = std::max(0.0, actual_ms - static_cast<double>(sleep_ms));
    } else {
      last_jitter_ms = 0.0;
    }
  }
}

void ResourceGovernor::start() {
  std::lock_guard<std::mutex> life_lk(lifecycle_mtx_);
  if (running_.load(std::memory_order_acquire) || worker_.joinable()) {
    return;
  }
  running_.store(true, std::memory_order_release);
  worker_ = std::thread(&ResourceGovernor::run_loop, this);
}

void ResourceGovernor::stop() {
  std::lock_guard<std::mutex> life_lk(lifecycle_mtx_);
  if (!running_.exchange(false, std::memory_order_acq_rel) && !worker_.joinable()) {
    return;
  }
  { std::lock_guard<std::mutex> lk(stop_mtx_); }
  stop_cv_.notify_all();
  if (worker_.joinable()) {
    if (worker_.get_id() == std::this_thread::get_id()) {
      return;
    }
    worker_.join();
  }
}

GovernorStatus ResourceGovernor::last_status() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return last_status_;
}

SystemProcessSnapshot ResourceGovernor::last_process_snapshot() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return last_proc_snapshot_;
}

SystemProcessSnapshot ResourceGovernor::capture_external_now(const std::string& reason) {
  const double now_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  SystemHealthMetrics health;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    health = last_status_.health;
  }
  ProcMonitor tmp_mon(cfg_.proc_root, cfg_.thermal_root, cfg_.sysfs_cpu_root, cfg_.disk_watch_path);
  tmp_mon.read_system_health(now_s, health);
  SystemProcessSnapshot snap = tmp_mon.sample_top_processes(
      now_s, reason.empty() ? "IPC_QUERY" : reason, health, cfg_.top_cpu_count, cfg_.top_mem_count,
      cfg_.first_external_sample_window_ms);
  {
    std::lock_guard<std::mutex> lk(mtx_);
    last_proc_snapshot_ = snap;
    const std::uint64_t cap_cnt = external_captures_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    last_status_.external_captures = cap_cnt;
  }
  return snap;
}

}  // namespace sloc::gov
