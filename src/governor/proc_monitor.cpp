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

#include "scan_slam/governor/proc_monitor.hpp"

#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <string_view>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <utility>

namespace sloc::gov
{

namespace
{

bool is_all_digits(const std::string & s)
{
  if (s.empty()) {return false;}
  for (char ch : s) {
    if (!std::isdigit(static_cast<unsigned char>(ch))) {return false;}
  }
  return true;
}

bool parse_nonneg_int(std::string_view s, int & out)
{
  while (!s.empty() &&
    (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
  {
    s.remove_prefix(1u);
  }
  while (!s.empty() &&
    (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
  {
    s.remove_suffix(1u);
  }
  if (s.empty()) {return false;}
  int val = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
  if (ec != std::errc{} || ptr != s.data() + s.size() || val < 0) {
    return false;
  }
  out = val;
  return true;
}

std::string read_first_line_trimmed(const std::filesystem::path & p)
{
  std::ifstream ifs(p);
  if (!ifs.is_open()) {return "";}
  std::string line;
  std::getline(ifs, line);
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
    line.pop_back();
  }
  return line;
}

std::string read_cmdline_trimmed(const std::filesystem::path & p, std::size_t max_len = 96u)
{
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs.is_open()) {return "";}
  std::string raw(max_len, '\0');
  ifs.read(raw.data(), static_cast<std::streamsize>(max_len));
  const auto got = static_cast<std::size_t>(std::max<std::streamsize>(0, ifs.gcount()));
  raw.resize(got);
  std::string out;
  out.reserve(got);
  bool prev_space = true;
  for (char c : raw) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (c == '\0' || c == '\n' || c == '\r' || c == '\t' || c == ' ') {
      if (!prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
    } else if (uc >= 0x20u && uc < 0x7Fu) {
      out.push_back(c);
      prev_space = false;
    }
  }
  while (!out.empty() && out.back() == ' ') {
    out.pop_back();
  }
  return out;
}

double read_vm_rss_mb(const std::filesystem::path & status_path)
{
  std::ifstream ifs(status_path);
  if (!ifs.is_open()) {return 0.0;}
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.compare(0, 6, "VmRSS:") == 0) {
      std::istringstream iss(line.substr(6));
      double kb = 0.0;
      if (iss >> kb) {return kb / 1024.0;}
    }
  }
  return 0.0;
}

bool read_thread_stat(
  const std::filesystem::path & stat_path,
  std::uint64_t & ticks_out,
  char & state_out, std::uint64_t * start_ticks = nullptr)
{
  std::ifstream ifs(stat_path);
  if (!ifs.is_open()) {return false;}
  std::string line;
  if (!std::getline(ifs, line)) {return false;}
  const auto rparen = line.rfind(')');
  if (rparen == std::string::npos || rparen + 2 >= line.size()) {return false;}
  std::istringstream iss(line.substr(rparen + 2));
  // After ") ": index 0 is state, index 11 is utime, index 12 is stime
  std::string tok;
  std::uint64_t utime = 0;
  std::uint64_t stime = 0;
  state_out = '?';
  for (int idx = 0; idx <= 12; ++idx) {
    if (!(iss >> tok)) {return false;}
    if (idx == 0 && !tok.empty()) {
      state_out = tok[0];
    } else if (idx == 11) {
      char * endp = nullptr;
      utime = std::strtoull(tok.c_str(), &endp, 10);
      if (endp == tok.c_str()) {return false;}
    } else if (idx == 12) {
      char * endp = nullptr;
      stime = std::strtoull(tok.c_str(), &endp, 10);
      if (endp == tok.c_str()) {return false;}
    }
  }
  // /proc/<pid>/task/<tid>/stat 的第 22 列 starttime 用于识别 TID 复用。
  if (start_ticks != nullptr) {
    for (int idx = 13; idx < 19 && iss; ++idx) {
      iss >> tok;
    }
    if (!(iss >> *start_ticks)) {
      *start_ticks = 0;
    }
  }
  ticks_out = utime + stime;
  return true;
}

bool matches_any(
  const std::string & name, const std::vector<std::string> & patterns)
{
  for (const auto & pat : patterns) {
    if (!pat.empty() && name.find(pat) != std::string::npos) {
      return true;
    }
  }
  return false;
}

}  // namespace

ProcMonitor::ProcMonitor(
  std::string proc_root,
  std::string thermal_root,
  std::string sysfs_cpu_root,
  std::string disk_watch_path)
: proc_root_(std::move(proc_root)),
  thermal_root_(std::move(thermal_root)),
  sysfs_cpu_root_(std::move(sysfs_cpu_root)),
  disk_watch_path_(std::move(disk_watch_path))
{
}

bool ProcMonitor::read_total_cpu_ticks(
  std::uint64_t & total, std::uint64_t & idle, std::uint64_t & iowait) const
{
  std::ifstream ifs(std::filesystem::path(proc_root_) / "stat");
  if (!ifs.is_open()) {return false;}
  std::string label;
  if (!(ifs >> label) || label != "cpu") {return false;}
  std::uint64_t vals[8] = {0};
  int count = 0;
  for (int i = 0; i < 8 && (ifs >> vals[i]); ++i) {
    ++count;
  }
  if (count < 4) {return false;}
  total = 0;
  for (int i = 0; i < count; ++i) {
    total += vals[i];
  }
  iowait = (count > 4) ? vals[4] : 0u;
  idle = vals[3] + iowait;
  return true;
}

double ProcMonitor::read_max_thermal_c(bool & valid) const
{
  namespace fs = std::filesystem;
  valid = false;
  double max_c = -1000.0;
  std::error_code ec;
  if (!fs::exists(thermal_root_, ec) || !fs::is_directory(thermal_root_, ec)) {
    return 0.0;
  }
  for (const auto & entry : fs::directory_iterator(thermal_root_, ec)) {
    const std::string name = entry.path().filename().string();
    if (name.compare(0, 12, "thermal_zone") != 0) {continue;}
    std::ifstream ifs(entry.path() / "temp");
    if (!ifs.is_open()) {continue;}
    double raw = 0.0;
    if (ifs >> raw) {
      // Linux thermal sysfs 通常以毫摄氏度（如 62500 = 62.5°C）表示
      const double c = (raw > 200.0) ? (raw / 1000.0) : raw;
      if (c > -40.0 && c < 150.0) {
        max_c = std::max(max_c, c);
        valid = true;
      }
    }
  }
  return valid ? max_c : 0.0;
}

double ProcMonitor::read_min_cpu_freq_ratio(bool & valid) const
{
  namespace fs = std::filesystem;
  valid = false;
  double min_ratio = 1.0;
  std::error_code ec;
  if (!fs::exists(sysfs_cpu_root_, ec) || !fs::is_directory(sysfs_cpu_root_, ec)) {
    return 1.0;
  }
  for (const auto & entry : fs::directory_iterator(sysfs_cpu_root_, ec)) {
    if (!entry.is_directory(ec)) {continue;}
    const std::string name = entry.path().filename().string();
    if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0 || !is_all_digits(name.substr(3))) {
      continue;
    }
    const fs::path cpufreq = entry.path() / "cpufreq";
    std::ifstream cur_ifs(cpufreq / "scaling_cur_freq");
    std::ifstream max_ifs(cpufreq / "cpuinfo_max_freq");
    double cur_khz = 0.0;
    double max_khz = 0.0;
    if (cur_ifs.is_open() && max_ifs.is_open() && (cur_ifs >> cur_khz) && (max_ifs >> max_khz)) {
      if (cur_khz > 0.0 && max_khz > 0.0) {
        const double ratio = std::clamp(cur_khz / max_khz, 0.0, 1.0);
        min_ratio = valid ? std::min(min_ratio, ratio) : ratio;
        valid = true;
      }
    }
  }
  return valid ? min_ratio : 1.0;
}

double ProcMonitor::read_psi_some10(const std::string & resource) const
{
  const auto p = std::filesystem::path(proc_root_) / "pressure" / resource;
  std::ifstream ifs(p);
  if (!ifs.is_open()) {return 0.0;}
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.compare(0, 5, "some ") == 0) {
      const auto pos = line.find("avg10=");
      if (pos != std::string::npos) {
        std::istringstream iss(line.substr(pos + 6));
        double val = 0.0;
        if (iss >> val && std::isfinite(val)) {
          return std::clamp(val, 0.0, 100.0);
        }
      }
    }
  }
  return 0.0;
}

void ProcMonitor::read_meminfo(
  double & total_mb, double & avail_mb, double & swap_used_mb) const
{
  total_mb = 0.0;
  avail_mb = 0.0;
  swap_used_mb = 0.0;
  std::ifstream ifs(std::filesystem::path(proc_root_) / "meminfo");
  if (!ifs.is_open()) {return;}
  double swap_total_kb = 0.0;
  double swap_free_kb = 0.0;
  bool got_total = false;
  bool got_avail = false;
  bool got_st = false;
  bool got_sf = false;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.compare(0, 9, "MemTotal:") == 0) {
      std::istringstream iss(line.substr(9));
      double kb = 0.0;
      if (iss >> kb) {
        total_mb = kb / 1024.0;
        got_total = true;
      }
    } else if (line.compare(0, 13, "MemAvailable:") == 0) {
      std::istringstream iss(line.substr(13));
      double kb = 0.0;
      if (iss >> kb) {
        avail_mb = kb / 1024.0;
        got_avail = true;
      }
    } else if (line.compare(0, 10, "SwapTotal:") == 0) {
      std::istringstream iss(line.substr(10));
      if (iss >> swap_total_kb) {got_st = true;}
    } else if (line.compare(0, 9, "SwapFree:") == 0) {
      std::istringstream iss(line.substr(9));
      if (iss >> swap_free_kb) {got_sf = true;}
    }
    if (got_total && got_avail && got_st && got_sf) {
      break;
    }
  }
  if (got_st && got_sf && swap_total_kb >= swap_free_kb) {
    swap_used_mb = (swap_total_kb - swap_free_kb) / 1024.0;
  }
}

bool ProcMonitor::read_pgmajfault(std::uint64_t & out_val) const
{
  std::ifstream ifs(std::filesystem::path(proc_root_) / "vmstat");
  if (!ifs.is_open()) {return false;}
  std::string key;
  std::uint64_t val = 0u;
  while (ifs >> key >> val) {
    if (key == "pgmajfault") {
      out_val = val;
      return true;
    }
  }
  return false;
}

double ProcMonitor::read_loadavg_1m() const
{
  std::ifstream ifs(std::filesystem::path(proc_root_) / "loadavg");
  if (!ifs.is_open()) {return 0.0;}
  double v = 0.0;
  if (ifs >> v && std::isfinite(v) && v >= 0.0) {
    return v;
  }
  return 0.0;
}

bool ProcMonitor::read_disk_free_mb(double & out_mb) const
{
  out_mb = 0.0;
  if (disk_watch_path_.empty()) {return false;}
  struct statvfs st {};
  if (::statvfs(disk_watch_path_.c_str(), &st) != 0) {
    return false;
  }
  const double bytes = static_cast<double>(st.f_bavail) * static_cast<double>(st.f_frsize);
  if (!std::isfinite(bytes) || bytes < 0.0) {return false;}
  out_mb = bytes / (1024.0 * 1024.0);
  return true;
}

double ProcMonitor::measure_clock_jump_ms()
{
  struct timespec rt {};
  struct timespec mono {};
  if (::clock_gettime(CLOCK_REALTIME, &rt) != 0 ||
    ::clock_gettime(CLOCK_MONOTONIC, &mono) != 0)
  {
    return 0.0;
  }
  const double rt_s = static_cast<double>(rt.tv_sec) + static_cast<double>(rt.tv_nsec) * 1e-9;
  const double mono_s = static_cast<double>(mono.tv_sec) +
    static_cast<double>(mono.tv_nsec) * 1e-9;
  const double offset = rt_s - mono_s;
  double jump_ms = 0.0;
  if (has_prev_rt_mono_offset_) {
    jump_ms = std::abs(offset - prev_rt_mono_offset_s_) * 1000.0;
  }
  prev_rt_mono_offset_s_ = offset;
  has_prev_rt_mono_offset_ = true;
  return std::isfinite(jump_ms) ? jump_ms : 0.0;
}

void ProcMonitor::read_system_health(double now_s, SystemHealthMetrics & out)
{
  out.stamp_s = now_s;
  out.max_temp_c = read_max_thermal_c(out.temp_valid);
  out.cpu_freq_ratio = read_min_cpu_freq_ratio(out.cpu_freq_valid);

  std::uint64_t total = 0;
  std::uint64_t idle = 0;
  std::uint64_t iowait = 0;
  if (read_total_cpu_ticks(total, idle, iowait)) {
    if (has_prev_sys_ && total > prev_total_ticks_) {
      const std::uint64_t dtot = total - prev_total_ticks_;
      const std::uint64_t didle =
        (idle >= prev_idle_ticks_) ? (idle - prev_idle_ticks_) : 0u;
      const std::uint64_t diow =
        (iowait >= prev_iowait_ticks_) ? (iowait - prev_iowait_ticks_) : 0u;
      const double busy = static_cast<double>(dtot > didle ? (dtot - didle) : 0u);
      out.system_cpu_pct = std::clamp(
        100.0 * busy / static_cast<double>(dtot), 0.0, 100.0);
      out.iowait_pct = std::clamp(
        100.0 * static_cast<double>(diow) / static_cast<double>(dtot), 0.0, 100.0);
    }
    prev_total_ticks_ = total;
    prev_idle_ticks_ = idle;
    prev_iowait_ticks_ = iowait;
    has_prev_sys_ = true;
  }

  out.psi_cpu_some10 = read_psi_some10("cpu");
  out.psi_mem_some10 = read_psi_some10("memory");
  out.psi_io_some10 = read_psi_some10("io");
  read_meminfo(out.mem_total_mb, out.mem_available_mb, out.swap_used_mb);

  std::uint64_t pgmaj = 0u;
  if (read_pgmajfault(pgmaj)) {
    if (has_prev_pgmajfault_ && pgmaj >= prev_pgmajfault_) {
      out.pgmajfault_delta = pgmaj - prev_pgmajfault_;
    }
    prev_pgmajfault_ = pgmaj;
    has_prev_pgmajfault_ = true;
  }

  out.loadavg_1m = read_loadavg_1m();
  out.disk_valid = read_disk_free_mb(out.disk_free_mb);
  out.clock_jump_ms = measure_clock_jump_ms();
}

SystemSnapshot ProcMonitor::sample(
  double now_s, const std::vector<std::string> & match_patterns, int target_pid)
{
  namespace fs = std::filesystem;
  SystemSnapshot snap;
  snap.stamp_s = now_s;
  read_system_health(now_s, snap.health);
  snap.system_cpu_pct = snap.health.system_cpu_pct;
  snap.max_temp_c = snap.health.max_temp_c;
  snap.temp_valid = snap.health.temp_valid;

  const double dt_s = (prev_stamp_s_ > 0.0 && now_s > prev_stamp_s_) ?
    (now_s - prev_stamp_s_) : 0.0;
  const auto clk_tck_raw = ::sysconf(_SC_CLK_TCK);
  const double clk_tck = clk_tck_raw > 0 ? static_cast<double>(clk_tck_raw) : 100.0;

  std::unordered_map<int, std::uint64_t> next_ticks;
  std::error_code ec;
  std::vector<fs::path> candidate_pids;
  if (target_pid > 0) {
    const fs::path sp = fs::path(proc_root_) / std::to_string(target_pid);
    if (fs::exists(sp, ec) && fs::is_directory(sp, ec)) {
      candidate_pids.push_back(sp);
    }
  } else if (fs::exists(proc_root_, ec) && fs::is_directory(proc_root_, ec)) {
    for (const auto & pentry : fs::directory_iterator(proc_root_, ec)) {
      if (!pentry.is_directory(ec)) {continue;}
      const std::string pid_str = pentry.path().filename().string();
      if (is_all_digits(pid_str)) {
        candidate_pids.push_back(pentry.path());
      }
    }
  }
  for (const auto & ppath : candidate_pids) {
    const std::string pid_str = ppath.filename().string();
    int pid = 0;
    if (!parse_nonneg_int(pid_str, pid)) {continue;}
    const std::string pcomm = read_first_line_trimmed(ppath / "comm");
    if (pcomm.empty()) {continue;}
    const bool proc_matched = matches_any(pcomm, match_patterns);

    ProcessSample ps;
    ps.pid = pid;
    ps.comm = pcomm;

    const fs::path task_dir = ppath / "task";
    if (fs::exists(task_dir, ec) && fs::is_directory(task_dir, ec)) {
      for (const auto & tentry : fs::directory_iterator(task_dir, ec)) {
        if (!tentry.is_directory(ec)) {continue;}
        const std::string tid_str = tentry.path().filename().string();
        int tid = 0;
        if (!parse_nonneg_int(tid_str, tid)) {continue;}
        const std::string tcomm = read_first_line_trimmed(tentry.path() / "comm");
        if (!proc_matched && !matches_any(tcomm, match_patterns)) {continue;}
        ThreadSample ts;
        ts.pid = pid;
        ts.tid = tid;
        ts.proc_comm = pcomm;
        ts.thread_comm = tcomm.empty() ? pcomm : tcomm;
        if (read_thread_stat(tentry.path() / "stat", ts.cpu_ticks, ts.state, &ts.start_ticks)) {
          next_ticks[tid] = ts.cpu_ticks;
          auto it = prev_thread_ticks_.find(tid);
          if (it != prev_thread_ticks_.end() && dt_s > 0.0 &&
            ts.cpu_ticks >= it->second)
          {
            const double dticks = static_cast<double>(ts.cpu_ticks - it->second);
            ts.cpu_pct = 100.0 * (dticks / clk_tck) / dt_s;
          }
        }
        ps.threads.push_back(std::move(ts));
      }
    }
    if (proc_matched || !ps.threads.empty()) {
      ps.rss_mb = read_vm_rss_mb(ppath / "status");
      snap.processes.push_back(std::move(ps));
    }
  }

  prev_thread_ticks_ = std::move(next_ticks);
  prev_stamp_s_ = now_s;
  return snap;
}

SystemProcessSnapshot ProcMonitor::sample_top_processes(
  double now_s,
  const std::string & trigger_reason,
  const SystemHealthMetrics & base_health,
  std::size_t top_cpu_n,
  std::size_t top_mem_n,
  int first_sample_window_ms)
{
  namespace fs = std::filesystem;
  SystemProcessSnapshot out;
  out.stamp_s = now_s;
  out.trigger_reason = trigger_reason;
  out.health = base_health;
  out.health.stamp_s = now_s;

  std::error_code ec;
  if (!fs::exists(proc_root_, ec) || !fs::is_directory(proc_root_, ec)) {
    return out;
  }

  const auto clk_tck_raw = ::sysconf(_SC_CLK_TCK);
  const double clk_tck = clk_tck_raw > 0 ? static_cast<double>(clk_tck_raw) : 100.0;

  // 若尚无外部进程基线或基线过期（>10s）且配置了短窗采样，则先快速建立基线再测增量 CPU%
  const bool need_baseline =
    (prev_ext_thread_ticks_.empty() || prev_ext_stamp_s_ <= 0.0 ||
    (now_s - prev_ext_stamp_s_) > 10.0) &&
    first_sample_window_ms > 0;
  double dt_s = (prev_ext_stamp_s_ > 0.0 && now_s > prev_ext_stamp_s_) ?
    (now_s - prev_ext_stamp_s_) : 0.0;

  if (need_baseline) {
    std::unordered_map<int, std::uint64_t> base_ticks;
    for (const auto & pentry : fs::directory_iterator(proc_root_, ec)) {
      if (!pentry.is_directory(ec)) {continue;}
      const std::string pid_str = pentry.path().filename().string();
      if (!is_all_digits(pid_str)) {continue;}
      const fs::path task_dir = pentry.path() / "task";
      if (fs::exists(task_dir, ec) && fs::is_directory(task_dir, ec)) {
        for (const auto & tentry : fs::directory_iterator(task_dir, ec)) {
          if (!tentry.is_directory(ec)) {continue;}
          const std::string tid_str = tentry.path().filename().string();
          if (!is_all_digits(tid_str)) {continue;}
          std::uint64_t ticks = 0;
          char st = '?';
          int tid_val = 0;
          if (parse_nonneg_int(tid_str, tid_val) &&
            read_thread_stat(tentry.path() / "stat", ticks, st))
          {
            base_ticks[tid_val] = ticks;
          }
        }
      } else {
        std::uint64_t ticks = 0;
        char st = '?';
        int pid_val = 0;
        if (parse_nonneg_int(pid_str, pid_val) &&
          read_thread_stat(pentry.path() / "stat", ticks, st))
        {
          base_ticks[pid_val] = ticks;
        }
      }
    }
    prev_ext_thread_ticks_ = std::move(base_ticks);
    const auto t0 = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(first_sample_window_ms));
    dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  std::unordered_map<int, std::uint64_t> next_ext_ticks;
  std::vector<ExternalProcEntry> all_threads;
  std::vector<ExternalProcEntry> all_procs;
  std::uint32_t d_state_count = 0u;

  for (const auto & pentry : fs::directory_iterator(proc_root_, ec)) {
    if (!pentry.is_directory(ec)) {continue;}
    const std::string pid_str = pentry.path().filename().string();
    int pid = 0;
    if (!parse_nonneg_int(pid_str, pid)) {continue;}
    const std::string pcomm = read_first_line_trimmed(pentry.path() / "comm");
    if (pcomm.empty()) {continue;}
    const double rss_mb = read_vm_rss_mb(pentry.path() / "status");
    const std::string cmdline = read_cmdline_trimmed(pentry.path() / "cmdline");

    double proc_cpu_sum = 0.0;
    char proc_state = '?';
    bool has_tasks = false;
    const fs::path task_dir = pentry.path() / "task";
    if (fs::exists(task_dir, ec) && fs::is_directory(task_dir, ec)) {
      for (const auto & tentry : fs::directory_iterator(task_dir, ec)) {
        if (!tentry.is_directory(ec)) {continue;}
        const std::string tid_str = tentry.path().filename().string();
        int tid = 0;
        if (!parse_nonneg_int(tid_str, tid)) {continue;}
        has_tasks = true;
        std::uint64_t ticks = 0;
        char st = '?';
        if (!read_thread_stat(tentry.path() / "stat", ticks, st)) {continue;}
        next_ext_ticks[tid] = ticks;
        if (st == 'D') {++d_state_count;}
        if (tid == pid || proc_state == '?') {proc_state = st;}

        double cpu_pct = 0.0;
        auto it = prev_ext_thread_ticks_.find(tid);
        if (it != prev_ext_thread_ticks_.end() && dt_s > 0.0 && ticks >= it->second) {
          const double dticks = static_cast<double>(ticks - it->second);
          cpu_pct = 100.0 * (dticks / clk_tck) / dt_s;
        }
        proc_cpu_sum += cpu_pct;

        ExternalProcEntry entry;
        entry.pid = pid;
        entry.tid = tid;
        const std::string tcomm = read_first_line_trimmed(tentry.path() / "comm");
        entry.comm = tcomm.empty() ? pcomm : tcomm;
        entry.cmdline = cmdline.empty() ? pcomm : cmdline;
        entry.cpu_pct = cpu_pct;
        entry.rss_mb = rss_mb;
        entry.state = st;
        all_threads.push_back(std::move(entry));
      }
    }
    if (!has_tasks) {
      std::uint64_t ticks = 0;
      char st = '?';
      if (read_thread_stat(pentry.path() / "stat", ticks, st)) {
        next_ext_ticks[pid] = ticks;
        if (st == 'D') {++d_state_count;}
        proc_state = st;
        double cpu_pct = 0.0;
        auto it = prev_ext_thread_ticks_.find(pid);
        if (it != prev_ext_thread_ticks_.end() && dt_s > 0.0 && ticks >= it->second) {
          const double dticks = static_cast<double>(ticks - it->second);
          cpu_pct = 100.0 * (dticks / clk_tck) / dt_s;
        }
        proc_cpu_sum = cpu_pct;
        ExternalProcEntry entry;
        entry.pid = pid;
        entry.tid = pid;
        entry.comm = pcomm;
        entry.cmdline = cmdline.empty() ? pcomm : cmdline;
        entry.cpu_pct = cpu_pct;
        entry.rss_mb = rss_mb;
        entry.state = st;
        all_threads.push_back(std::move(entry));
      }
    }

    if (rss_mb > 0.0 || proc_cpu_sum > 0.0) {
      ExternalProcEntry pentry_out;
      pentry_out.pid = pid;
      pentry_out.tid = pid;
      pentry_out.comm = pcomm;
      pentry_out.cmdline = cmdline.empty() ? pcomm : cmdline;
      pentry_out.cpu_pct = proc_cpu_sum;
      pentry_out.rss_mb = rss_mb;
      pentry_out.state = proc_state;
      all_procs.push_back(std::move(pentry_out));
    }
  }

  prev_ext_thread_ticks_ = std::move(next_ext_ticks);
  prev_ext_stamp_s_ = now_s;
  out.health.d_state_count = d_state_count;

  std::sort(
    all_threads.begin(), all_threads.end(),
    [](const ExternalProcEntry & a, const ExternalProcEntry & b) {
      if (a.cpu_pct != b.cpu_pct) {return a.cpu_pct > b.cpu_pct;}
      if ((a.state == 'D') != (b.state == 'D')) {return a.state == 'D';}
      return a.rss_mb > b.rss_mb;
    });

  if (top_cpu_n > 0u) {
    const std::size_t take = std::min(top_cpu_n, all_threads.size());
    out.top_cpu.assign(all_threads.begin(), all_threads.begin() + static_cast<std::ptrdiff_t>(take));
    // 确保处于 D 态（不可中断 IO 阻塞）的线程不会被低 CPU% 挤出 Top-N
    std::unordered_set<int> included_tids;
    for (const auto & e : out.top_cpu) {
      included_tids.insert(e.tid);
    }
    for (std::size_t i = take; i < all_threads.size(); ++i) {
      if (all_threads[i].state == 'D' && included_tids.find(all_threads[i].tid) == included_tids.end()) {
        for (auto it = out.top_cpu.rbegin(); it != out.top_cpu.rend(); ++it) {
          if (it->state != 'D') {
            *it = all_threads[i];
            included_tids.insert(all_threads[i].tid);
            break;
          }
        }
      }
    }
  }

  std::sort(
    all_procs.begin(), all_procs.end(),
    [](const ExternalProcEntry & a, const ExternalProcEntry & b) {
      if (a.rss_mb != b.rss_mb) {return a.rss_mb > b.rss_mb;}
      return a.cpu_pct > b.cpu_pct;
    });
  if (top_mem_n > 0u) {
    const std::size_t take = std::min(top_mem_n, all_procs.size());
    out.top_mem.assign(all_procs.begin(), all_procs.begin() + static_cast<std::ptrdiff_t>(take));
  }

  return out;
}


namespace
{

std::vector<int> parse_cpu_list(const std::string & spec)
{
  std::vector<int> out;
  std::stringstream ss(spec);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const auto dash = item.find('-');
    if (dash == std::string::npos) {
      int cpu = 0;
      if (parse_nonneg_int(item, cpu)) {
        out.push_back(cpu);
      }
    } else {
      const std::string a = item.substr(0, dash);
      const std::string b = item.substr(dash + 1);
      int lo = 0;
      int hi = 0;
      if (parse_nonneg_int(a, lo) && parse_nonneg_int(b, hi) && lo <= hi) {
        for (int c = lo; c <= hi && c - lo < 256; ++c) {
          out.push_back(c);
        }
      }
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::string format_cpu_list_str(const std::vector<int> & cpus)
{
  if (cpus.empty()) {return "none";}
  std::ostringstream oss;
  for (std::size_t i = 0; i < cpus.size(); ++i) {
    if (i > 0u) {oss << ",";}
    oss << cpus[i];
  }
  return oss.str();
}

bool read_status_cpu_list_and_ctx(
  const std::filesystem::path & status_path,
  std::vector<int> & cpus_out,
  std::uint64_t & nonvol_ctx_out,
  bool & is_userspace_out)
{
  std::ifstream ifs(status_path);
  if (!ifs.is_open()) {return false;}
  cpus_out.clear();
  nonvol_ctx_out = 0u;
  is_userspace_out = false;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.compare(0, 7, "VmSize:") == 0) {
      is_userspace_out = true;
    } else if (line.compare(0, 18, "Cpus_allowed_list:") == 0) {
      std::string val = line.substr(18);
      const auto first = val.find_first_not_of(" \t");
      if (first != std::string::npos) {
        cpus_out = parse_cpu_list(val.substr(first));
      }
    } else if (line.compare(0, 27, "nonvoluntary_ctxt_switches:") == 0) {
      std::istringstream iss(line.substr(27));
      iss >> nonvol_ctx_out;
    }
  }
  return true;
}

bool read_thread_ticks_and_cpu(
  const std::filesystem::path & stat_path,
  std::uint64_t & ticks_out,
  int & cpu_out)
{
  std::ifstream ifs(stat_path);
  if (!ifs.is_open()) {return false;}
  std::string line;
  if (!std::getline(ifs, line)) {return false;}
  const auto rparen = line.rfind(')');
  if (rparen == std::string::npos || rparen + 2 >= line.size()) {return false;}
  std::istringstream iss(line.substr(rparen + 2));
  std::string tok;
  std::uint64_t utime = 0;
  std::uint64_t stime = 0;
  cpu_out = -1;
  for (int idx = 0; idx <= 36; ++idx) {
    if (!(iss >> tok)) {return false;}
    if (idx == 11) {
      utime = std::strtoull(tok.c_str(), nullptr, 10);
    } else if (idx == 12) {
      stime = std::strtoull(tok.c_str(), nullptr, 10);
    } else if (idx == 36) {
      cpu_out = std::atoi(tok.c_str());
    }
  }
  ticks_out = utime + stime;
  return true;
}

bool vectors_overlap(const std::vector<int> & a, const std::vector<int> & b)
{
  for (int x : a) {
    if (std::binary_search(b.begin(), b.end(), x)) {
      return true;
    }
  }
  return false;
}

}  // namespace

CoreAuditStatus ProcMonitor::audit_core_exclusivity(
  const CoreAuditConfig & cfg,
  int self_pid,
  bool scan_static_fences)
{
  namespace fs = std::filesystem;
  CoreAuditStatus st;
  st.audited = true;
  st.expected_exclusive_cpus = cfg.expected_exclusive_cpus;
  std::sort(st.expected_exclusive_cpus.begin(), st.expected_exclusive_cpus.end());
  st.expected_exclusive_cpus.erase(
    std::unique(st.expected_exclusive_cpus.begin(), st.expected_exclusive_cpus.end()),
    st.expected_exclusive_cpus.end());

  const int pid = (self_pid > 0) ? self_pid : static_cast<int>(::getpid());
  const fs::path self_dir = fs::path(proc_root_) / std::to_string(pid);
  std::uint64_t dummy_ctx = 0u;
  bool dummy_user = false;
  if (!read_status_cpu_list_and_ctx(
      self_dir / "status", st.process_allowed_cpus, dummy_ctx, dummy_user))
  {
    (void)read_status_cpu_list_and_ctx(
      fs::path(proc_root_) / "self" / "status",
      st.process_allowed_cpus, dummy_ctx, dummy_user);
  }

  st.isolated_cpus = parse_cpu_list(
    read_first_line_trimmed(fs::path(sysfs_cpu_root_) / "isolated"));
  std::vector<int> online_cpus = parse_cpu_list(
    read_first_line_trimmed(fs::path(sysfs_cpu_root_) / "online"));
  if (online_cpus.empty()) {
    std::error_code ec;
    for (const auto & entry : fs::directory_iterator(sysfs_cpu_root_, ec)) {
      const std::string name = entry.path().filename().string();
      int cpu_idx = 0;
      if (name.size() > 3 && name.compare(0, 3, "cpu") == 0 &&
        parse_nonneg_int(std::string_view(name).substr(3), cpu_idx))
      {
        online_cpus.push_back(cpu_idx);
      }
    }
    std::sort(online_cpus.begin(), online_cpus.end());
  }

  const std::vector<int> audited_cpus = !st.expected_exclusive_cpus.empty() ?
    st.expected_exclusive_cpus : st.process_allowed_cpus;

  std::vector<std::string> issues;
  if (!st.expected_exclusive_cpus.empty() && st.process_allowed_cpus != st.expected_exclusive_cpus) {
    st.compliant = false;
    issues.push_back(
      "allowed_cpus=[" + format_cpu_list_str(st.process_allowed_cpus) +
      "]!=expected=[" + format_cpu_list_str(st.expected_exclusive_cpus) + "]");
  } else if (cfg.require_exclusive_core && !online_cpus.empty() &&
    st.process_allowed_cpus.size() >= online_cpus.size()) {
    st.compliant = false;
    issues.push_back(
      "process_unpinned(allowed=[" + format_cpu_list_str(st.process_allowed_cpus) +
      "]/" + std::to_string(online_cpus.size()) + ")");
  }

  if (scan_static_fences || !has_cached_static_audit_) {
    std::uint32_t ext_overlap = 0u;
    std::uint32_t irq_overlap = 0u;
    std::error_code ec;
    if (!audited_cpus.empty() &&
      fs::exists(proc_root_, ec) && fs::is_directory(proc_root_, ec))
    {
      for (const auto & entry : fs::directory_iterator(proc_root_, ec)) {
        if (!entry.is_directory(ec)) {continue;}
        const std::string name = entry.path().filename().string();
        int other_pid = 0;
        if (!parse_nonneg_int(name, other_pid)) {continue;}
        if (other_pid == pid) {continue;}
        std::vector<int> other_cpus;
        std::uint64_t octx = 0u;
        bool is_user = false;
        if (read_status_cpu_list_and_ctx(
            entry.path() / "status", other_cpus, octx, is_user) &&
          is_user && vectors_overlap(other_cpus, audited_cpus))
        {
          ++ext_overlap;
        }
      }
    }
    const fs::path irq_dir = fs::path(proc_root_) / "irq";
    if (!audited_cpus.empty() && fs::exists(irq_dir, ec) && fs::is_directory(irq_dir, ec)) {
      for (const auto & entry : fs::directory_iterator(irq_dir, ec)) {
        if (!entry.is_directory(ec)) {continue;}
        const std::string name = entry.path().filename().string();
        if (!is_all_digits(name)) {continue;}
        const auto irq_cpus = parse_cpu_list(
          read_first_line_trimmed(entry.path() / "smp_affinity_list"));
        if (vectors_overlap(irq_cpus, audited_cpus)) {
          ++irq_overlap;
        }
      }
    }
    cached_ext_overlap_procs_ = ext_overlap;
    cached_overlap_irqs_ = irq_overlap;
    has_cached_static_audit_ = true;
  }

  st.external_overlapping_procs = cached_ext_overlap_procs_;
  st.overlapping_irqs = cached_overlap_irqs_;
  if ((cfg.require_exclusive_core || !st.expected_exclusive_cpus.empty()) &&
    st.external_overlapping_procs > 0u)
  {
    st.compliant = false;
    issues.push_back(
      "ext_proc_overlap=" + std::to_string(st.external_overlapping_procs));
  }
  if ((cfg.require_exclusive_core || !st.expected_exclusive_cpus.empty()) &&
    st.overlapping_irqs > 0u)
  {
    st.compliant = false;
    issues.push_back(
      "irq_overlap=" + std::to_string(st.overlapping_irqs));
  }

  // 读取本进程各线程在各核上的 CPU 消耗与实时线程非自愿抢占增量
  std::unordered_map<int, std::uint64_t> self_ticks_delta_by_cpu;
  std::unordered_map<int, std::uint64_t> next_self_tid_ticks;
  std::unordered_map<int, std::uint64_t> next_rt_nonvol_ctx;
  std::error_code ec;
  const fs::path task_dir = self_dir / "task";
  if (fs::exists(task_dir, ec) && fs::is_directory(task_dir, ec)) {
    for (const auto & tentry : fs::directory_iterator(task_dir, ec)) {
      if (!tentry.is_directory(ec)) {continue;}
      const std::string tid_s = tentry.path().filename().string();
      int tid = 0;
      if (!parse_nonneg_int(tid_s, tid)) {continue;}
      std::uint64_t tticks = 0u;
      int tcpu = -1;
      if (read_thread_ticks_and_cpu(tentry.path() / "stat", tticks, tcpu)) {
        next_self_tid_ticks[tid] = tticks;
        const auto pit = prev_self_tid_ticks_.find(tid);
        if (pit != prev_self_tid_ticks_.end() && tticks >= pit->second && tcpu >= 0) {
          self_ticks_delta_by_cpu[tcpu] += (tticks - pit->second);
        }
      }
      const std::string tcomm = read_first_line_trimmed(tentry.path() / "comm");
      if (matches_any(tcomm, cfg.rt_thread_patterns)) {
        std::vector<int> tcpus;
        std::uint64_t nonvol = 0u;
        bool tuser = false;
        if (read_status_cpu_list_and_ctx(
            tentry.path() / "status", tcpus, nonvol, tuser))
        {
          next_rt_nonvol_ctx[tid] = nonvol;
          const auto cit = prev_rt_nonvol_ctx_.find(tid);
          if (cit != prev_rt_nonvol_ctx_.end() && nonvol >= cit->second) {
            st.rt_nonvoluntary_ctx_delta += (nonvol - cit->second);
          }
        }
      }
    }
  }
  prev_self_tid_ticks_.swap(next_self_tid_ticks);
  prev_rt_nonvol_ctx_.swap(next_rt_nonvol_ctx);

  // 读取 /proc/stat 单核 cpu<N> 统计并计算被外部抢占比例
  std::unordered_map<int, PerCpuTicks> next_per_cpu;
  std::ifstream stat_ifs(fs::path(proc_root_) / "stat");
  std::string sline;
  while (std::getline(stat_ifs, sline)) {
    if (sline.size() < 4 || sline.compare(0, 3, "cpu") != 0 ||
      !std::isdigit(static_cast<unsigned char>(sline[3])))
    {
      continue;
    }
    std::istringstream iss(sline);
    std::string label;
    iss >> label;
    const int cpu_id = std::atoi(label.substr(3).c_str());
    std::uint64_t vals[8] = {0};
    int count = 0;
    for (int i = 0; i < 8 && (iss >> vals[i]); ++i) {
      ++count;
    }
    if (count < 4) {continue;}
    PerCpuTicks cur;
    for (int i = 0; i < count; ++i) {cur.total += vals[i];}
    const std::uint64_t idle_all = vals[3] + (count > 4 ? vals[4] : 0u);
    cur.busy = (cur.total > idle_all) ? (cur.total - idle_all) : 0u;
    cur.irq = (count > 5 ? vals[5] : 0u) + (count > 6 ? vals[6] : 0u);
    next_per_cpu[cpu_id] = cur;

    if (std::binary_search(audited_cpus.begin(), audited_cpus.end(), cpu_id)) {
      const auto pit = prev_per_cpu_ticks_.find(cpu_id);
      if (pit != prev_per_cpu_ticks_.end() && cur.total > pit->second.total) {
        const std::uint64_t dtot = cur.total - pit->second.total;
        const std::uint64_t dbusy =
          (cur.busy >= pit->second.busy) ? (cur.busy - pit->second.busy) : 0u;
        const std::uint64_t dirq =
          (cur.irq >= pit->second.irq) ? (cur.irq - pit->second.irq) : 0u;
        const std::uint64_t self_dt = self_ticks_delta_by_cpu[cpu_id];
        const std::uint64_t stolen = (dbusy > self_dt) ? (dbusy - self_dt) : 0u;
        const double stolen_pct = std::clamp(
          100.0 * static_cast<double>(stolen) / static_cast<double>(dtot), 0.0, 100.0);
        const double irq_pct = std::clamp(
          100.0 * static_cast<double>(dirq) / static_cast<double>(dtot), 0.0, 100.0);
        st.max_stolen_cpu_pct = std::max(st.max_stolen_cpu_pct, stolen_pct);
        st.max_irq_cpu_pct = std::max(st.max_irq_cpu_pct, irq_pct);
      }
    }
  }
  prev_per_cpu_ticks_.swap(next_per_cpu);

  if ((cfg.require_exclusive_core || !st.expected_exclusive_cpus.empty()) &&
    (st.max_stolen_cpu_pct >= cfg.stolen_warn_pct ||
    st.rt_nonvoluntary_ctx_delta >= cfg.nonvoluntary_ctx_warn))
  {
    st.contention_active = true;
    issues.push_back(
      "stolen=" + std::to_string(static_cast<int>(std::round(st.max_stolen_cpu_pct))) +
      "% nonvol_ctx=" + std::to_string(st.rt_nonvoluntary_ctx_delta));
  }

  if (issues.empty()) {
    st.summary = "OK(allowed=[" + format_cpu_list_str(st.process_allowed_cpus) +
      "],isolated=[" + format_cpu_list_str(st.isolated_cpus) + "])";
  } else {
    std::ostringstream oss;
    for (std::size_t i = 0; i < issues.size(); ++i) {
      if (i > 0u) {oss << "; ";}
      oss << issues[i];
    }
    st.summary = oss.str();
  }
  return st;
}

}  // namespace sloc::gov
