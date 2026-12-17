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

#include "scan_slam/governor/cgroup_controller.hpp"

#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sloc::gov {

namespace {

int resolve_tgid_for_tid(int tid) {
#if defined(__linux__)
  if (tid <= 0) {
    return -1;
  }
  std::ifstream ifs("/proc/" + std::to_string(tid) + "/status");
  if (ifs.is_open()) {
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.rfind("Tgid:", 0) == 0) {
        std::size_t pos = 5;
        while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) {
          ++pos;
        }
        try {
          const int tgid = std::stoi(line.substr(pos));
          if (tgid > 0) {
            return tgid;
          }
        } catch (...) {
          return -1;
        }
        break;
      }
    }
  }
  const int self_pid = static_cast<int>(::getpid());
  return (tid == self_pid) ? self_pid : -1;
#else
  (void)tid;
  return -1;
#endif
}

bool process_already_in_root_subtree(int tgid, const std::string& root) {
#if defined(__linux__)
  constexpr std::string_view kCgroupFsPrefix = "/sys/fs/cgroup";
  std::string_view root_sv(root);
  if (tgid <= 0 || !root_sv.starts_with(kCgroupFsPrefix)) {
    return false;
  }
  std::string_view root_rel = root_sv.substr(kCgroupFsPrefix.size());
  while (root_rel.size() > 1 && root_rel.back() == '/') {
    root_rel.remove_suffix(1);
  }
  if (root_rel.empty()) {
    root_rel = "/";
  } else if (root_rel.front() != '/') {
    return false;
  }
  std::ifstream ifs("/proc/" + std::to_string(tgid) + "/cgroup");
  if (!ifs.is_open()) {
    return false;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    std::string_view line_sv(line);
    if (line_sv.starts_with("0::")) {
      std::string_view proc_rel = line_sv.substr(3);
      while (proc_rel.size() > 1 && proc_rel.back() == '/') {
        proc_rel.remove_suffix(1);
      }
      if (proc_rel == root_rel) {
        return true;
      }
      if (root_rel == "/") {
        return !proc_rel.empty() && proc_rel.front() == '/';
      }
      return proc_rel.size() > root_rel.size() && proc_rel.starts_with(root_rel) &&
             proc_rel[root_rel.size()] == '/';
    }
  }
  return false;
#else
  (void)tgid;
  (void)root;
  return false;
#endif
}

std::atomic<std::uint64_t> g_probe_seq{0};

}  // namespace

CgroupController::CgroupController(std::string cgroup_root, bool dry_run)
    : root_(std::move(cgroup_root)), dry_run_(dry_run) {
  if (dry_run_ || root_.empty()) {
    cgroup_writable_ = false;
    return;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::create_directories(root_, ec);
  if (!ec && fs::exists(root_, ec)) {
    // cgroup2 kernfs 不允许创建任意普通文件，改用带 PID+原子序号后缀的子目录探测写权限，
    // 避免多进程及同进程多线程组件并发构造竞争
    const std::uint64_t seq = g_probe_seq.fetch_add(1, std::memory_order_relaxed);
#if defined(__linux__)
    const std::string probe_name = ".sloc_cg_probe_" +
                                   std::to_string(static_cast<std::int64_t>(::getpid())) + "_" +
                                   std::to_string(seq);
#else
    const std::string probe_name = ".sloc_cg_probe_" + std::to_string(seq);
#endif
    const fs::path probe_dir = fs::path(root_) / probe_name;
    std::error_code probe_ec;
    if (fs::create_directory(probe_dir, probe_ec) && !probe_ec) {
      fs::remove(probe_dir, probe_ec);
      cgroup_writable_ = true;
    } else if (fs::exists(probe_dir, probe_ec) && !probe_ec && fs::remove(probe_dir, probe_ec) &&
               !probe_ec) {
      cgroup_writable_ = true;
    }
    if (cgroup_writable_) {
      enable_subtree_controllers();
    }
  }
}

void CgroupController::enable_subtree_controllers() const {
  namespace fs = std::filesystem;
  std::error_code ctrl_ec;
  const fs::path subtree_ctrl = fs::path(root_) / "cgroup.subtree_control";
  if (fs::exists(subtree_ctrl, ctrl_ec) && !ctrl_ec) {
    // 逐项委托线程级 cgroup2 控制器（memory 属于 domain-only 控制器，不与 threaded 混用）
    (void)write_text(subtree_ctrl.string(), "+cpu");
    (void)write_text(subtree_ctrl.string(), "+cpuset");
  }
}

bool CgroupController::ensure_thread_domain(int tid) const {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path root_procs = fs::path(root_) / "cgroup.procs";
  if (!fs::exists(root_procs, ec) || ec) {
    return false;
  }
  const int tgid = resolve_tgid_for_tid(tid);
  if (tgid <= 0) {
    return false;
  }
  // 进程已在 root_ 或其子组内时不再重写 root_/cgroup.procs，避免将已分池的兄弟线程驱逐回 root_
  if (process_already_in_root_subtree(tgid, root_)) {
    return false;
  }
  return write_text(root_procs.string(), std::to_string(tgid));
}

std::string CgroupController::pool_dir(WorkloadRole role) const {
  return (std::filesystem::path(root_) / role_name(role)).string();
}

bool CgroupController::write_text(const std::string& path, const std::string& val) const {
  if (dry_run_) {
    return true;
  }
  std::ofstream ofs(path, std::ios::trunc);
  if (!ofs.is_open()) {
    return false;
  }
  ofs << val << "\n";
  ofs.flush();
  return ofs.good();
}

bool CgroupController::configure_pool(WorkloadRole role, const PoolLimits& limits) {
  if (!cgroup_writable_ || dry_run_) {
    return false;
  }
  namespace fs = std::filesystem;
  const std::string dir = pool_dir(role);
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) {
    return false;
  }

  // cgroup2 线程级迁移要求目标子组为 threaded 类型：先切 threaded 让 root_ 进入 domain threaded，
  // 再委托 root_/cgroup.subtree_control（避免 root_ 已有进程时构造期写 subtree_control 报 EBUSY）
  std::error_code type_ec;
  const std::string cgroup_type_path = dir + "/cgroup.type";
  const bool has_cgroup_type = fs::exists(cgroup_type_path, type_ec) && !type_ec;
  if (has_cgroup_type) {
    if (!write_text(cgroup_type_path, "threaded")) {
      // 若父级 root_ 残留 domain-only 控制器（memory/io/pids）导致切 threaded 报 EOPNOTSUPP，
      // 尝试关闭后再重试一次
      std::error_code sub_ec;
      const fs::path subtree_ctrl = fs::path(root_) / "cgroup.subtree_control";
      if (fs::exists(subtree_ctrl, sub_ec) && !sub_ec) {
        (void)write_text(subtree_ctrl.string(), "-memory");
        (void)write_text(subtree_ctrl.string(), "-io");
        (void)write_text(subtree_ctrl.string(), "-pids");
      }
      if (!write_text(cgroup_type_path, "threaded")) {
        return false;
      }
    }
    enable_subtree_controllers();
  }

  bool ok = true;
  if (!limits.cpus.empty()) {
    const std::string cpuset = CpuTopology::format_cpuset(limits.cpus);
    ok = write_text(dir + "/cpuset.cpus", cpuset) && ok;
  }
  const int weight = std::clamp(limits.cpu_weight, 1, 10000);
  ok = write_text(dir + "/cpu.weight", std::to_string(weight)) && ok;

  if (limits.cpu_max_pct > 0) {
    // 100ms 周期（100000 us），如 30% -> "30000 100000"
    const int quota_us = std::clamp(limits.cpu_max_pct, 5, 400) * 1000;
    ok = write_text(dir + "/cpu.max", std::to_string(quota_us) + " 100000") && ok;
  } else {
    ok = write_text(dir + "/cpu.max", "max 100000") && ok;
  }

  if (limits.memory_high_mb > 0) {
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(limits.memory_high_mb) * 1024ULL * 1024ULL;
    // threaded 子组在真实 cgroup2 kernfs 中不含 memory.high；存在该文件或处于非 cgroup2
    // 测试目录时写入
    std::error_code mem_ec;
    const std::string mem_path = dir + "/memory.high";
    const bool has_mem_high = fs::exists(mem_path, mem_ec) && !mem_ec;
    if ((!has_cgroup_type && !type_ec) || has_mem_high) {
      ok = write_text(mem_path, std::to_string(bytes)) && ok;
    }
  }
  return ok;
}

ApplyReport CgroupController::apply_thread(int tid, WorkloadRole role,
                                           const std::vector<int>& fallback_cpus, int nice_val) {
  ApplyReport rep;
  if (tid <= 0 || dry_run_) {
    rep.detail = dry_run_ ? "dry_run" : "invalid_tid";
    return rep;
  }
  if (cgroup_writable_) {
    const std::string dir = pool_dir(role);
    const std::string threads_path = dir + "/cgroup.threads";
    if (write_text(threads_path, std::to_string(tid))) {
      rep.cgroup_used = true;
    } else if (ensure_thread_domain(tid) && write_text(threads_path, std::to_string(tid))) {
      // cgroup2 要求跨 domain 迁移线程前先将所属进程（tgid）迁入 root_ threaded domain
      rep.cgroup_used = true;
    }
  }
#if defined(__linux__)
  if (!fallback_cpus.empty()) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu : fallback_cpus) {
      if (cpu >= 0 && cpu < CPU_SETSIZE) {
        CPU_SET(cpu, &set);
      }
    }
    if (::sched_setaffinity(tid, sizeof(set), &set) == 0) {
      rep.affinity_applied = true;
    }
  }
  if (nice_val != 0) {
    const int clamped = std::clamp(nice_val, -20, 19);
    (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), clamped);
  }
#else
  (void)fallback_cpus;
  (void)nice_val;
#endif
  return rep;
}

}  // namespace sloc::gov
