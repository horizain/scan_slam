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
#endif

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <utility>

namespace sloc::gov {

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
    // cgroup2 kernfs 不允许创建任意普通文件，改用子目录创建/删除探测目录写权限
    const fs::path probe_dir = fs::path(root_) / ".sloc_cg_probe";
    std::error_code probe_ec;
    if (fs::create_directory(probe_dir, probe_ec) && !probe_ec) {
      fs::remove(probe_dir, probe_ec);
      cgroup_writable_ = true;
    } else if (fs::exists(probe_dir, probe_ec) && !probe_ec && fs::remove(probe_dir, probe_ec) &&
               !probe_ec) {
      cgroup_writable_ = true;
    }
    if (cgroup_writable_) {
      // 逐项委托线程级 cgroup2 控制器（memory 属于 domain-only 控制器，不与 threaded 混用）
      const fs::path subtree_ctrl = fs::path(root_) / "cgroup.subtree_control";
      if (fs::exists(subtree_ctrl, probe_ec) && !probe_ec) {
        (void)write_text(subtree_ctrl.string(), "+cpu");
        (void)write_text(subtree_ctrl.string(), "+cpuset");
      }
    }
  }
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

  // cgroup2 线程级迁移要求目标子组为 threaded 类型（普通文件系统测试目录下不存在该文件则跳过）
  std::error_code type_ec;
  const std::string cgroup_type_path = dir + "/cgroup.type";
  if (fs::exists(cgroup_type_path, type_ec) && !type_ec) {
    (void)write_text(cgroup_type_path, "threaded");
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
    if (!fs::exists(cgroup_type_path, mem_ec) || fs::exists(mem_path, mem_ec)) {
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
    if (write_text(dir + "/cgroup.threads", std::to_string(tid))) {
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
