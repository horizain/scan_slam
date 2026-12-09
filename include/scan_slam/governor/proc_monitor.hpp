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

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sloc::gov
{

struct ThreadSample
{
  int pid{0};
  int tid{0};
  std::string proc_comm;
  std::string thread_comm;
  std::uint64_t cpu_ticks{0};
  double cpu_pct{0.0};
  char state{'?'};
};

struct ProcessSample
{
  int pid{0};
  std::string comm;
  double rss_mb{0.0};
  std::vector<ThreadSample> threads;
};

// 轻量 1 Hz 整机健康哨兵指标（零全系统 /proc/<pid> 扫描）
struct SystemHealthMetrics
{
  double stamp_s{0.0};
  double system_cpu_pct{0.0};
  double iowait_pct{0.0};
  double max_temp_c{0.0};
  bool temp_valid{false};
  double cpu_freq_ratio{1.0};        // min(scaling_cur_freq / cpuinfo_max_freq) across CPUs
  bool cpu_freq_valid{false};
  double psi_cpu_some10{0.0};        // /proc/pressure/cpu some avg10 (%)
  double psi_mem_some10{0.0};        // /proc/pressure/memory some avg10 (%)
  double psi_io_some10{0.0};         // /proc/pressure/io some avg10 (%)
  double mem_total_mb{0.0};          // /proc/meminfo MemTotal
  double mem_available_mb{0.0};      // /proc/meminfo MemAvailable
  double swap_used_mb{0.0};          // /proc/meminfo SwapTotal - SwapFree
  std::uint64_t pgmajfault_delta{0};  // /proc/vmstat pgmajfault delta
  double loadavg_1m{0.0};            // /proc/loadavg 1-min load
  double disk_free_mb{0.0};          // statvfs available space (MB)
  bool disk_valid{false};
  double wakeup_jitter_ms{0.0};      // timer wakeup overshoot (ms)
  double clock_jump_ms{0.0};         // |delta(CLOCK_REALTIME - CLOCK_MONOTONIC)| (ms)
  std::uint32_t d_state_count{0};    // count of D-state threads observed during external scan
  double scan_dt_max_ms{0.0};        // max scan interval reported by pipeline since last tick
};

// 按需全系统抓拍到的外部进程/线程资源占用条目
struct ExternalProcEntry
{
  int pid{0};
  int tid{0};
  std::string comm;
  std::string cmdline;
  double cpu_pct{0.0};
  double rss_mb{0.0};
  char state{'?'};
};

// 异常/高负载触发的整机健康 + Top-N 外部进程快照（供黑匣子与 SLOCRAW1 落盘）
struct SystemProcessSnapshot
{
  double stamp_s{0.0};
  std::string trigger_reason;
  SystemHealthMetrics health{};
  std::vector<ExternalProcEntry> top_cpu;  // Top-8 耗 CPU 线程/进程（含 D 态阻塞线程）
  std::vector<ExternalProcEntry> top_mem;  // Top-5 耗内存进程
};

struct CoreAuditConfig
{
  bool require_exclusive_core{false};
  std::vector<int> expected_exclusive_cpus;
  double stolen_warn_pct{10.0};
  std::uint64_t nonvoluntary_ctx_warn{5u};
  std::vector<std::string> rt_thread_patterns{"sloc_match", "smap_match"};
};

struct CoreAuditStatus
{
  bool audited{false};
  bool compliant{true};
  bool contention_active{false};
  std::vector<int> process_allowed_cpus;
  std::vector<int> expected_exclusive_cpus;
  std::vector<int> isolated_cpus;
  std::uint32_t external_overlapping_procs{0};
  std::uint32_t overlapping_irqs{0};
  double max_stolen_cpu_pct{0.0};
  double max_irq_cpu_pct{0.0};
  std::uint64_t rt_nonvoluntary_ctx_delta{0};
  std::string summary;
};

struct SystemSnapshot
{
  double stamp_s{0.0};
  double system_cpu_pct{0.0};
  double max_temp_c{0.0};
  bool temp_valid{false};
  SystemHealthMetrics health{};
  std::vector<ProcessSample> processes;
};

class ProcMonitor {
public:
  ProcMonitor(
    std::string proc_root = "/proc",
    std::string thermal_root = "/sys/class/thermal",
    std::string sysfs_cpu_root = "/sys/devices/system/cpu",
    std::string disk_watch_path = "/tmp");

  // 采样系统总 CPU、6 类整机健康指标、SoC 最高温度，以及命中过滤条件的进程与线程
  SystemSnapshot sample(
    double now_s,
    const std::vector<std::string> & match_patterns,
    int target_pid = -1);

  // 按需全系统扫描：抓取 Top-N 耗 CPU 线程/进程与 Top-N 耗内存进程（含 D 态统计）
  SystemProcessSnapshot sample_top_processes(
    double now_s,
    const std::string & trigger_reason,
    const SystemHealthMetrics & base_health,
    std::size_t top_cpu_n = 8u,
    std::size_t top_mem_n = 5u,
    int first_sample_window_ms = 0);

  double read_max_thermal_c(bool & valid) const;
  double read_min_cpu_freq_ratio(bool & valid) const;
  void read_system_health(double now_s, SystemHealthMetrics & out);

  // 检查系统 CPU 隔离/亲和性/IRQ 配置合规性及运行期独占核抢占状态
  CoreAuditStatus audit_core_exclusivity(
    const CoreAuditConfig & cfg,
    int self_pid = -1,
    bool scan_static_fences = true);

private:
  bool read_total_cpu_ticks(
    std::uint64_t & total, std::uint64_t & idle, std::uint64_t & iowait) const;
  double read_psi_some10(const std::string & resource) const;
  void read_meminfo(double & total_mb, double & avail_mb, double & swap_used_mb) const;
  bool read_pgmajfault(std::uint64_t & out_val) const;
  double read_loadavg_1m() const;
  bool read_disk_free_mb(double & out_mb) const;
  double measure_clock_jump_ms();

  std::string proc_root_;
  std::string thermal_root_;
  std::string sysfs_cpu_root_;
  std::string disk_watch_path_;
  bool has_prev_sys_{false};
  std::uint64_t prev_total_ticks_{0};
  std::uint64_t prev_idle_ticks_{0};
  std::uint64_t prev_iowait_ticks_{0};
  bool has_prev_pgmajfault_{false};
  std::uint64_t prev_pgmajfault_{0};
  bool has_prev_rt_mono_offset_{false};
  double prev_rt_mono_offset_s_{0.0};
  double prev_stamp_s_{0.0};
  std::unordered_map<int, std::uint64_t> prev_thread_ticks_;
  double prev_ext_stamp_s_{0.0};
  std::unordered_map<int, std::uint64_t> prev_ext_thread_ticks_;
  struct PerCpuTicks
  {
    std::uint64_t total{0};
    std::uint64_t busy{0};
    std::uint64_t irq{0};
  };
  std::unordered_map<int, PerCpuTicks> prev_per_cpu_ticks_;
  std::unordered_map<int, std::uint64_t> prev_self_tid_ticks_;
  std::unordered_map<int, std::uint64_t> prev_rt_nonvol_ctx_;
  std::uint32_t cached_ext_overlap_procs_{0};
  std::uint32_t cached_overlap_irqs_{0};
  bool has_cached_static_audit_{false};
};

}  // namespace sloc::gov
