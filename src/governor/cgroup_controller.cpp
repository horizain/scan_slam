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
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sloc::gov {

namespace {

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
      cgroup_writable_ = fs::remove(probe_dir, probe_ec) && !probe_ec;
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

  // 仅配置受委托的线程池。拓扑、权限或委托不满足时退回亲和性，不能改动兄弟组的限制。
  const std::string type_path = dir + "/cgroup.type";
  if (!fs::exists(type_path, ec) || ec || !write_text(type_path, "threaded")) {
    return false;
  }
  const auto subtree = (fs::path(root_) / "cgroup.subtree_control").string();
  if (!write_text(subtree, "+cpu") || (!limits.cpus.empty() && !write_text(subtree, "+cpuset"))) {
    return false;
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
    // threaded 子组通常没有 memory.high。区分缺失和访问错误。
    const std::string mem_path = dir + "/memory.high";
    if (fs::exists(mem_path, ec)) {
      ok = write_text(mem_path, std::to_string(bytes)) && ok;
    } else if (ec) {
      return false;
    }
  }
  return ok;
}

std::unordered_set<int> CgroupController::pool_threads(WorkloadRole role) const {
  std::unordered_set<int> members;
  if (cgroup_writable_ && !dry_run_) {
    std::ifstream file(pool_dir(role) + "/cgroup.threads");
    int tid = 0;
    while (file >> tid) {
      members.insert(tid);
    }
    if (!file.eof() || file.bad()) {
      members.clear();
    }
  }
  return members;
}

ApplyReport CgroupController::apply_thread(int tid, WorkloadRole role,
                                           const std::vector<int>& fallback_cpus, int nice_val,
                                           bool pool_ready) {
  ApplyReport rep;
  if (tid <= 0 || dry_run_) {
    rep.detail = dry_run_ ? "dry_run" : "invalid_tid";
    return rep;
  }
  if (cgroup_writable_ && pool_ready) {
    // cgroup.threads 只能在同一资源域内移动线程。跨域安置由启动方负责，
    // 写 cgroup.procs 会连同其他线程一起迁移，线程分池失败时不能以此重试。
    rep.cgroup_used = write_text(pool_dir(role) + "/cgroup.threads", std::to_string(tid));
    if (!rep.cgroup_used) {
      rep.detail = "cgroup.threads write failed";
    }
  } else {
    rep.detail = "pool unavailable";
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
