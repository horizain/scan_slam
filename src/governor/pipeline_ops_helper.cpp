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

#include "scan_slam/governor/pipeline_ops_helper.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <utility>

#include "scan_slam/common/control_ipc.hpp"

namespace sloc
{

std::string resolve_disk_watch_path(
  const std::string & current_watch_path,
  const std::string & blackbox_output_dir)
{
  if (current_watch_path != "/tmp" || blackbox_output_dir.empty()) {
    return current_watch_path;
  }
  std::error_code ec;
  std::filesystem::path watch_p(blackbox_output_dir);
  while (!watch_p.empty() && !std::filesystem::exists(watch_p, ec)) {
    const auto parent = watch_p.parent_path();
    if (parent == watch_p) {break;}
    watch_p = parent;
  }
  if (!watch_p.empty() && std::filesystem::exists(watch_p, ec)) {
    return watch_p.string();
  }
  return current_watch_path;
}

void wire_pipeline_governor(
  gov::ResourceGovernor & governor,
  FaultSource fault_source,
  std::atomic<int> & shed_level_out,
  const std::atomic<double> & latest_scan_stamp_s,
  const std::shared_ptr<BlackboxRecorder> & blackbox,
  SlocdsRecorder & recorder,
  EmitFaultFn emit_fault_fn)
{
  auto shared_emit = std::make_shared<EmitFaultFn>(std::move(emit_fault_fn));

  governor.set_shed_callback(
    [fault_source, &shed_level_out, &latest_scan_stamp_s, shared_emit](
      int shed_level, gov::GovernorState st) {
      shed_level_out.store(shed_level, std::memory_order_release);
      const double latest_ts = latest_scan_stamp_s.load(std::memory_order_acquire);
      const double ts = (latest_ts > 0.0) ? latest_ts : std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
      if (st == gov::GovernorState::kThermalThrottle) {
        (*shared_emit)(make_fault(
            ts, fault_source, FaultSeverity::kWarn,
            FaultCode::kGovThermalThrottle, static_cast<double>(shed_level), 0.0,
            "resource governor entered THERMAL_THROTTLE"), false);
      } else if (st == gov::GovernorState::kOverloadShedding) {
        (*shared_emit)(make_fault(
            ts, fault_source, FaultSeverity::kError,
            FaultCode::kGovOverloadShedding, static_cast<double>(shed_level), 0.0,
            "resource governor entered OVERLOAD_SHEDDING"), true);
      }
    });

  governor.set_anomaly_callback(
    [fault_source, &latest_scan_stamp_s, &recorder, shared_emit](
      const std::vector<gov::AnomalyEvent> & anoms) {
      const double latest_ts = latest_scan_stamp_s.load(std::memory_order_acquire);
      const double ts = (latest_ts > 0.0) ? latest_ts : std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
      for (const auto & a : anoms) {
        FaultCode fc = FaultCode::kGovRunawayThread;
        FaultSeverity sev = FaultSeverity::kError;
        bool trigger_bb = true;
        if (a.reason == "RSS_LIMIT_EXCEEDED") {
          fc = FaultCode::kGovRssLimitExceeded;
        } else if (a.reason == "CPU_FREQ_THROTTLED") {
          fc = FaultCode::kSysCpuFreqThrottled;
          sev = FaultSeverity::kWarn;
          trigger_bb = false;
        } else if (a.reason == "IO_STALL") {
          fc = FaultCode::kSysIoStall;
        } else if (a.reason == "MEMORY_PRESSURE") {
          fc = FaultCode::kSysMemoryPressure;
        } else if (a.reason == "CLOCK_JUMP") {
          fc = FaultCode::kSysClockJump;
          sev = FaultSeverity::kWarn;
        } else if (a.reason == "CORE_CONTENTION") {
          fc = FaultCode::kSysCoreContention;
          sev = FaultSeverity::kWarn;
          trigger_bb = false;
        } else if (a.reason == "DISK_LOW") {
          fc = FaultCode::kSysDiskLow;
          trigger_bb = false;
          if (recorder.is_recording()) {
            recorder.stop();
            (*shared_emit)(make_fault(
                ts, fault_source, sev, fc,
                a.value, static_cast<double>(a.tid),
                "sys_disk_low: auto-stopped SLOCRAW1 recording"), false);
            continue;
          }
        }
        (*shared_emit)(make_fault(
            ts, fault_source, sev, fc,
            a.value, static_cast<double>(a.tid), a.name.c_str()), trigger_bb);
      }
    });

  governor.set_process_snapshot_callback(
    [&latest_scan_stamp_s, blackbox, &recorder](const gov::SystemProcessSnapshot & snap) {
      gov::SystemProcessSnapshot aligned = snap;
      const double latest_ts = latest_scan_stamp_s.load(std::memory_order_acquire);
      if (latest_ts > 0.0) {
        aligned.stamp_s = latest_ts;
        aligned.health.stamp_s = latest_ts;
      }
      if (blackbox) {
        blackbox->record_sys_snapshot(aligned);
      }
      if (recorder.is_recording()) {
        recorder.record_sys_proc_snapshot(aligned);
      }
    });

  if (blackbox) {
    gov::ResourceGovernor * gov_ptr = &governor;
    blackbox->set_capture_callback([gov_ptr](BlackboxTrigger reason) {
      gov_ptr->request_external_capture(
        std::string("BLACKBOX_") + blackbox_trigger_name(reason));
    });
  }
}

void populate_sys_stat_from_governor(
  const gov::GovernorStatus & gst,
  RecordedSysStat & st)
{
  const auto & h = gst.health;
  st.system_cpu_pct = static_cast<float>(gst.system_cpu_pct);
  st.max_temp_c = static_cast<float>(gst.max_temp_c);
  st.governor_state = static_cast<std::uint8_t>(gst.state);
  st.shed_level = static_cast<std::uint8_t>(std::max(0, gst.shed_level));
  st.temp_valid = gst.temp_valid;
  st.iowait_pct = static_cast<float>(h.iowait_pct);
  st.cpu_freq_ratio = static_cast<float>(h.cpu_freq_ratio);
  st.cpu_freq_valid = h.cpu_freq_valid;
  st.psi_cpu_some10 = static_cast<float>(h.psi_cpu_some10);
  st.psi_mem_some10 = static_cast<float>(h.psi_mem_some10);
  st.psi_io_some10 = static_cast<float>(h.psi_io_some10);
  st.mem_available_mb = static_cast<float>(h.mem_available_mb);
  st.swap_used_mb = static_cast<float>(h.swap_used_mb);
  st.disk_free_mb = static_cast<float>(h.disk_free_mb);
  st.disk_valid = h.disk_valid;
  st.loadavg_1m = static_cast<float>(h.loadavg_1m);
  st.wakeup_jitter_ms = static_cast<float>(h.wakeup_jitter_ms);
  st.clock_jump_ms = static_cast<float>(h.clock_jump_ms);
  st.d_state_count = h.d_state_count;
  st.pgmajfault_delta = static_cast<std::uint32_t>(
    std::min<std::uint64_t>(h.pgmajfault_delta, 0xFFFFFFFFu));
}

void append_governor_status_json(
  std::ostringstream & oss,
  bool governor_enabled,
  const gov::GovernorStatus & gst,
  bool enable_active_shedding)
{
  oss << ",\"governor_enabled\":" << (governor_enabled ? "true" : "false")
      << ",\"governor_state\":\"" << gov::governor_state_name(gst.state)
      << "\",\"system_cpu_pct\":" << gst.system_cpu_pct
      << ",\"max_temp_c\":" << gst.max_temp_c
      << ",\"shed_level\":" << gst.shed_level
      << ",\"active_shedding\":"
      << ((enable_active_shedding && gst.shed_level >= 2) ? "true" : "false")
      << ",\"iowait_pct\":" << gst.health.iowait_pct
      << ",\"cpu_freq_ratio\":" << gst.health.cpu_freq_ratio
      << ",\"psi_cpu10\":" << gst.health.psi_cpu_some10
      << ",\"psi_mem10\":" << gst.health.psi_mem_some10
      << ",\"psi_io10\":" << gst.health.psi_io_some10
      << ",\"mem_avail_mb\":" << gst.health.mem_available_mb
      << ",\"disk_free_mb\":" << gst.health.disk_free_mb
      << ",\"loadavg_1m\":" << gst.health.loadavg_1m
      << ",\"jitter_ms\":" << gst.health.wakeup_jitter_ms
      << ",\"d_state_count\":" << gst.health.d_state_count
      << ",\"external_captures\":" << gst.external_captures
      << ",\"core_audit_ok\":" << (gst.core_audit.compliant ? "true" : "false")
      << ",\"core_audit_contention\":" << (gst.core_audit.contention_active ? "true" : "false")
      << ",\"core_stolen_pct\":" << gst.core_audit.max_stolen_cpu_pct
      << ",\"rt_nonvol_ctx_delta\":" << gst.core_audit.rt_nonvoluntary_ctx_delta
      << ",\"core_audit_summary\":\"" << json_escape(gst.core_audit.summary) << "\"";
}

std::string format_sys_procs_json(
  gov::ResourceGovernor * governor,
  const std::string & req_json)
{
  if (governor == nullptr) {
    return "{\"ok\":true,\"governor_enabled\":false,\"top_cpu\":[],\"top_mem\":[]}";
  }
  bool refresh = false;
  (void)json_get_bool(req_json, "refresh", refresh);
  const gov::SystemProcessSnapshot snap = refresh ?
    governor->capture_external_now("IPC_QUERY") :
    governor->last_process_snapshot();
  const auto & h = snap.health;
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2)
      << "{\"ok\":true,\"governor_enabled\":true"
      << ",\"stamp_s\":" << snap.stamp_s
      << ",\"trigger_reason\":\"" << json_escape(snap.trigger_reason) << "\""
      << ",\"health\":{"
      << "\"system_cpu_pct\":" << h.system_cpu_pct
      << ",\"iowait_pct\":" << h.iowait_pct
      << ",\"max_temp_c\":" << h.max_temp_c
      << ",\"cpu_freq_ratio\":" << std::setprecision(3) << h.cpu_freq_ratio
      << std::setprecision(2)
      << ",\"psi_cpu10\":" << h.psi_cpu_some10
      << ",\"psi_mem10\":" << h.psi_mem_some10
      << ",\"psi_io10\":" << h.psi_io_some10
      << ",\"mem_avail_mb\":" << h.mem_available_mb
      << ",\"swap_used_mb\":" << h.swap_used_mb
      << ",\"disk_free_mb\":" << h.disk_free_mb
      << ",\"loadavg_1m\":" << h.loadavg_1m
      << ",\"wakeup_jitter_ms\":" << h.wakeup_jitter_ms
      << ",\"clock_jump_ms\":" << h.clock_jump_ms
      << ",\"d_state_count\":" << h.d_state_count
      << "},\"top_cpu\":[";
  for (std::size_t i = 0; i < snap.top_cpu.size(); ++i) {
    const auto & e = snap.top_cpu[i];
    if (i > 0u) {oss << ",";}
    oss << "{\"pid\":" << e.pid << ",\"tid\":" << e.tid
        << ",\"comm\":\"" << json_escape(e.comm) << "\""
        << ",\"cmdline\":\"" << json_escape(e.cmdline) << "\""
        << ",\"cpu_pct\":" << e.cpu_pct
        << ",\"rss_mb\":" << e.rss_mb
        << ",\"state\":\"" << e.state << "\"}";
  }
  oss << "],\"top_mem\":[";
  for (std::size_t i = 0; i < snap.top_mem.size(); ++i) {
    const auto & e = snap.top_mem[i];
    if (i > 0u) {oss << ",";}
    oss << "{\"pid\":" << e.pid
        << ",\"comm\":\"" << json_escape(e.comm) << "\""
        << ",\"cmdline\":\"" << json_escape(e.cmdline) << "\""
        << ",\"rss_mb\":" << e.rss_mb
        << ",\"cpu_pct\":" << e.cpu_pct
        << ",\"state\":\"" << e.state << "\"}";
  }
  oss << "]}";
  return oss.str();
}

std::string format_faults_json_str(
  const std::deque<FaultEvent> & recent_faults,
  std::uint64_t total_faults)
{
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4)
      << "{\"ok\":true,\"total_faults\":" << total_faults
      << ",\"count\":" << recent_faults.size() << ",\"faults\":[";
  for (std::size_t i = 0; i < recent_faults.size(); ++i) {
    const auto & f = recent_faults[i];
    if (i > 0u) {oss << ",";}
    oss << "{\"stamp_s\":" << f.stamp_s
        << ",\"source\":\"" << fault_source_name(f.source) << "\""
        << ",\"severity\":\"" << fault_severity_name(f.severity) << "\""
        << ",\"code\":\"" << fault_code_name(f.code) << "\""
        << ",\"v1\":" << f.value1
        << ",\"v2\":" << f.value2
        << ",\"detail\":\"" << json_escape(f.detail_str()) << "\"}";
  }
  oss << "]}";
  return oss.str();
}

}  // namespace sloc
