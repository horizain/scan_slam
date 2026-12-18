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
#include <string>
#include <unordered_set>
#include <vector>

#include "scan_slam/governor/cpu_topology.hpp"

namespace sloc::gov {

struct PoolLimits {
  std::vector<int> cpus;
  int cpu_weight{100};            // cgroup v2 cpu.weight [1..10000]
  int cpu_max_pct{0};             // 0 = max (不限流); >0 如 30 表示单核 30%
  std::size_t memory_high_mb{0};  // 0 = 不限制
};

struct ApplyReport {
  bool cgroup_used{false};
  bool affinity_applied{false};
  std::string detail;
};

class CgroupController {
 public:
  explicit CgroupController(std::string cgroup_root = "/sys/fs/cgroup/robot_governor",
                            bool dry_run = false);

  // 为指定角色池创建/更新 cgroup v2 配额（无权限时优雅降级不抛异常）
  bool configure_pool(WorkloadRole role, const PoolLimits& limits);

  // 将指定线程归入角色池（优先 cgroup v2，无权限时回退 sched_setaffinity + setpriority）
  ApplyReport apply_thread(int tid, WorkloadRole role, const std::vector<int>& fallback_cpus,
                           int nice_val, bool pool_ready = true);

  std::unordered_set<int> pool_threads(WorkloadRole role) const;

  bool cgroup_available() const {
    return cgroup_writable_;
  }
  const std::string& root() const {
    return root_;
  }

 private:
  std::string pool_dir(WorkloadRole role) const;
  bool write_text(const std::string& path, const std::string& val) const;

  std::string root_;
  bool dry_run_{false};
  bool cgroup_writable_{false};
};

}  // namespace sloc::gov
