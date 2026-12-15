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

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sloc::gov
{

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

}  // namespace sloc::gov
