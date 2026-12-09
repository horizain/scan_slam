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

#include <string>
#include <utility>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>

#include "scan_slam/governor/governor.hpp"

namespace sloc
{

// 供 LocalizerNode 与 MapperNode 共用的 ROS 2 /diagnostics 资源治理与系统健康字段追加器
inline void append_governor_diagnostics(
  diagnostic_msgs::msg::DiagnosticStatus & st,
  const gov::GovernorStatus & gs,
  const std::string & shedding_msg_override = "")
{
  const auto & gh = gs.health;
  if (st.level == diagnostic_msgs::msg::DiagnosticStatus::OK && gs.shed_level >= 1) {
    st.level = diagnostic_msgs::msg::DiagnosticStatus::WARN;
    if (!shedding_msg_override.empty()) {
      st.message = shedding_msg_override;
    } else {
      st.message += " (governor shedding)";
    }
  } else if (st.level == diagnostic_msgs::msg::DiagnosticStatus::OK &&
    gs.core_audit.audited && (!gs.core_audit.compliant || gs.core_audit.contention_active))
  {
    st.level = diagnostic_msgs::msg::DiagnosticStatus::WARN;
    st.message += " (core_audit: " + gs.core_audit.summary + ")";
  }
  auto add_kv = [&](const char * k, const std::string & v) {
      diagnostic_msgs::msg::KeyValue item;
      item.key = k;
      item.value = v;
      st.values.push_back(std::move(item));
    };
  add_kv("governor_state", gov::governor_state_name(gs.state));
  add_kv("shed_level", std::to_string(gs.shed_level));
  add_kv("system_cpu_pct", std::to_string(gs.system_cpu_pct));
  add_kv("max_temp_c", std::to_string(gs.max_temp_c));
  add_kv("cpu_freq_ratio", std::to_string(gh.cpu_freq_ratio));
  add_kv("iowait_pct", std::to_string(gh.iowait_pct));
  add_kv("psi_cpu10", std::to_string(gh.psi_cpu_some10));
  add_kv("psi_mem10", std::to_string(gh.psi_mem_some10));
  add_kv("psi_io10", std::to_string(gh.psi_io_some10));
  add_kv("mem_avail_mb", std::to_string(gh.mem_available_mb));
  add_kv("disk_free_mb", std::to_string(gh.disk_free_mb));
  add_kv("wakeup_jitter_ms", std::to_string(gh.wakeup_jitter_ms));
  add_kv("d_state_count", std::to_string(gh.d_state_count));
  add_kv("external_captures", std::to_string(gs.external_captures));
  add_kv("core_audit_ok", gs.core_audit.compliant ? "true" : "false");
  add_kv("core_audit_contention", gs.core_audit.contention_active ? "true" : "false");
  add_kv("core_stolen_pct", std::to_string(gs.core_audit.max_stolen_cpu_pct));
  add_kv("rt_nonvol_ctx_delta", std::to_string(gs.core_audit.rt_nonvoluntary_ctx_delta));
  add_kv("core_audit_summary", gs.core_audit.summary);
}

}  // namespace sloc
