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

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <geometry_msgs/msg/quaternion.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>

#include "scan_slam/common/se2.hpp"
#include "scan_slam/governor/governor.hpp"

namespace sloc
{

struct RosGovernorParams
{
  bool enable_resource_governor{true};
  bool enable_active_shedding{true};
  bool dry_run{false};
  int interval_ms{1000};
  bool only_current_process{true};
  bool enable_external_monitor{true};
  bool enable_core_audit{true};
  bool require_exclusive_core{false};
  std::vector<int> expected_exclusive_cpus;
  double core_stolen_warn_pct{10.0};
};

inline double quat_to_yaw(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

inline Pose2 odom_to_pose(const nav_msgs::msg::Odometry & msg)
{
  return Pose2(
    msg.pose.pose.position.x,
    msg.pose.pose.position.y,
    quat_to_yaw(msg.pose.pose.orientation));
}

inline void declare_governor_parameters(
  rclcpp_lifecycle::LifecycleNode * node,
  const RosGovernorParams & defaults = RosGovernorParams{})
{
  node->declare_parameter<bool>("enable_resource_governor", defaults.enable_resource_governor);
  node->declare_parameter<bool>("governor_dry_run", defaults.dry_run);
  node->declare_parameter<int>("governor_interval_ms", defaults.interval_ms);
  node->declare_parameter<bool>("governor_only_current_process", defaults.only_current_process);
  node->declare_parameter<bool>("enable_active_shedding", defaults.enable_active_shedding);
  node->declare_parameter<bool>(
    "governor_enable_external_monitor", defaults.enable_external_monitor);
  node->declare_parameter<bool>("governor_enable_core_audit", defaults.enable_core_audit);
  node->declare_parameter<bool>(
    "governor_require_exclusive_core", defaults.require_exclusive_core);
  std::vector<int64_t> default_cpus;
  default_cpus.reserve(defaults.expected_exclusive_cpus.size());
  for (int cpu : defaults.expected_exclusive_cpus) {
    default_cpus.push_back(static_cast<int64_t>(cpu));
  }
  node->declare_parameter<std::vector<int64_t>>("governor_expected_exclusive_cpus", default_cpus);
  node->declare_parameter<double>("governor_core_stolen_warn_pct", defaults.core_stolen_warn_pct);
}

inline bool read_governor_parameters(
  const rclcpp_lifecycle::LifecycleNode & node,
  RosGovernorParams * out,
  std::string * err_out = nullptr)
{
  out->enable_resource_governor = node.get_parameter("enable_resource_governor").as_bool();
  out->dry_run = node.get_parameter("governor_dry_run").as_bool();
  out->interval_ms = static_cast<int>(node.get_parameter("governor_interval_ms").as_int());
  out->only_current_process = node.get_parameter("governor_only_current_process").as_bool();
  out->enable_active_shedding = node.get_parameter("enable_active_shedding").as_bool();
  out->enable_external_monitor =
    node.get_parameter("governor_enable_external_monitor").as_bool();
  out->enable_core_audit = node.get_parameter("governor_enable_core_audit").as_bool();
  out->require_exclusive_core = node.get_parameter("governor_require_exclusive_core").as_bool();
  out->core_stolen_warn_pct = node.get_parameter("governor_core_stolen_warn_pct").as_double();
  const auto raw_cpus = node.get_parameter("governor_expected_exclusive_cpus").as_integer_array();
  out->expected_exclusive_cpus.clear();
  out->expected_exclusive_cpus.reserve(raw_cpus.size());
  for (int64_t cpu : raw_cpus) {
    if (cpu < 0 || cpu > 1023) {
      if (err_out != nullptr) {
        *err_out =
          "governor_expected_exclusive_cpus entry " + std::to_string(cpu) + " out of [0, 1023]";
      }
      return false;
    }
    out->expected_exclusive_cpus.push_back(static_cast<int>(cpu));
  }
  return true;
}

inline void apply_governor_params(
  const RosGovernorParams & p,
  bool * enable_resource_governor,
  bool * enable_active_shedding,
  gov::GovernorConfig * gov_cfg)
{
  *enable_resource_governor = p.enable_resource_governor;
  *enable_active_shedding = p.enable_active_shedding;
  gov_cfg->dry_run = p.dry_run;
  gov_cfg->interval_ms = p.interval_ms;
  gov_cfg->only_current_process = p.only_current_process;
  gov_cfg->enable_external_monitor = p.enable_external_monitor;
  gov_cfg->enable_core_audit = p.enable_core_audit;
  gov_cfg->require_exclusive_core = p.require_exclusive_core;
  gov_cfg->expected_exclusive_cpus = p.expected_exclusive_cpus;
  gov_cfg->core_stolen_warn_pct = p.core_stolen_warn_pct;
}

}  // namespace sloc
