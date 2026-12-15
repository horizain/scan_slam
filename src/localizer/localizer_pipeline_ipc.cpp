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

#include "scan_slam/localizer/localizer_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "scan_slam/common/control_ipc.hpp"
#include "scan_slam/governor/pipeline_ops_helper.hpp"
#include "scan_slam/common/version.hpp"

namespace sloc
{

bool LocalizerPipeline::start_control_ipc(const std::string & socket_path, std::string & err)
{
  return control_ipc_.start(
    socket_path,
    [this](const std::string & req) {return handle_control_json(req);},
    err);
}

void LocalizerPipeline::stop_control_ipc()
{
  control_ipc_.stop();
}

bool LocalizerPipeline::start_recording(
  const std::string & out_path, std::string & err,
  std::size_t max_file_bytes, std::size_t max_rotated_files,
  bool compress_rotated)
{
  if (!recorder_.start(
      out_path, err, max_file_bytes, max_rotated_files, compress_rotated))
  {
    return false;
  }
  recorder_.record_meta("role", "localizer");
  recorder_.record_meta("format", "SLOCRAW1");
  const std::string mh = map_hash();
  if (!mh.empty()) {
    recorder_.record_meta("map_hash", mh);
  }
  return true;
}

void LocalizerPipeline::stop_recording()
{
  recorder_.stop();
}

void LocalizerPipeline::record_meta(const std::string & key, const std::string & value)
{
  recorder_.record_meta(key, value);
}

void LocalizerPipeline::report_external_fault(
  const FaultEvent & ev, bool trigger_blackbox_bundle)
{
  emit_fault(ev, trigger_blackbox_bundle);
}

std::string LocalizerPipeline::handle_control_json(const std::string & req_json)
{
  std::string cmd;
  if (!json_get_string(req_json, "cmd", cmd)) {
    return "{\"ok\":false,\"error\":\"missing cmd\"}";
  }
  if (cmd == "status") {
    const auto d = diagnostics_snapshot();
    const Pose2 p = pose();
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5)
        << "{\"ok\":true,\"version\":\"" << json_escape(version_string()) << "\""
        << ",\"branch\":\"" << json_escape(git_branch_string()) << "\""
        << ",\"commit\":\"" << json_escape(git_commit_string()) << "\""
        << ",\"state\":" << static_cast<int>(d.state)
        << ",\"pose\":[" << p.x << "," << p.y << "," << p.theta << "]"
        << ",\"fine_on\":" << (d.fine_on ? "true" : "false")
        << ",\"active_zones\":\"" << json_escape(d.active_zones) << "\""
        << ",\"active_patch_zone\":\"" << json_escape(d.active_patch_zone) << "\""
        << ",\"gyro_bias\":" << d.gyro_bias
        << ",\"match_cpu_ms\":" << d.match_cpu_ms
        << ",\"global_cpu_ms\":" << d.global_cpu_ms
        << ",\"worker_dropped\":" << d.worker_dropped
        << ",\"blackbox_dumps\":" << d.blackbox_dumps
        << ",\"total_faults\":" << d.total_faults;
    append_governor_status_json(
      oss, d.governor_enabled, d.governor_status, cfg_.enable_active_shedding);
    oss
        << ",\"recording\":" << (recorder_.is_recording() ? "true" : "false")
        << ",\"recorded_scans\":" << recorder_.recorded_scans()
        << ",\"recorded_results\":" << recorder_.recorded_results()
        << ",\"recorded_faults\":" << recorder_.recorded_faults()
        << ",\"recorder_dropped\":" << recorder_.dropped_records()
        << "}";
    return oss.str();
  }
  if (cmd == "set_param") {
    bool fine_v = false;
    if (json_get_bool(req_json, "fine_mode", fine_v)) {
      set_fine_mode(fine_v);
    }
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      double dv = 0.0;
      int iv = 0;
      bool bv = false;
      if (json_get_double(req_json, "jump_edge_thresh_m", dv)) {
        cfg_.filter.jump_edge_thresh_m = std::max(0.0, dv);
      }
      if (json_get_double(req_json, "max_grazing_angle_deg", dv)) {
        cfg_.filter.max_grazing_angle_deg = std::clamp(dv, 0.0, 89.5);
      }
      if (json_get_int(req_json, "scan_stack_frames", iv)) {
        cfg_.scan_stack_frames = std::clamp(iv, 1, 8);
      }
      if (json_get_bool(req_json, "use_intensity_frontend", bv)) {
        cfg_.core.use_intensity_frontend = bv;
      }
      if (json_get_double(req_json, "min_score", dv)) {
        cfg_.core.min_score = std::clamp(dv, 0.05, 0.99);
      }
      if (json_get_double(req_json, "min_inlier_ratio", dv)) {
        cfg_.core.min_inlier_ratio = std::clamp(dv, 0.05, 0.99);
      }
      sync_effective_config_locked();
    }
    return "{\"ok\":true}";
  }
  if (cmd == "register_patch") {
    std::string zone_id;
    std::string yaml_path;
    double sigma = 0.08;
    json_get_double(req_json, "sigma", sigma);
    if (!json_get_string(req_json, "zone", zone_id) ||
      !json_get_string(req_json, "yaml", yaml_path))
    {
      return "{\"ok\":false,\"error\":\"missing zone or yaml\"}";
    }
    if (!register_zone_patch_yaml(zone_id, yaml_path, sigma)) {
      return "{\"ok\":false,\"error\":\"failed to register patch\"}";
    }
    return "{\"ok\":true}";
  }
  if (cmd == "clear_patches") {
    clear_zone_patches();
    return "{\"ok\":true}";
  }
  if (cmd == "relocalize") {
    const bool ok = request_global(true, 0.0);
    return ok ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"relocalize rejected\"}";
  }
  if (cmd == "switch_map") {
    std::string map_path;
    if (!json_get_string(req_json, "path", map_path) || map_path.empty()) {
      return "{\"ok\":false,\"error\":\"missing path\"}";
    }
    std::string zones_path;
    (void)json_get_string(req_json, "zones", zones_path);
    double ix = 0.0;
    double iy = 0.0;
    double ith = 0.0;
    const bool has_xy = json_get_double(req_json, "x", ix) &&
      json_get_double(req_json, "y", iy);
    (void)json_get_double(req_json, "theta", ith);
    if (!switch_map(map_path, has_xy, Pose2(ix, iy, ith), zones_path)) {
      return "{\"ok\":false,\"error\":\"switch_map failed\"}";
    }
    return "{\"ok\":true,\"map_hash\":\"" + json_escape(map_hash()) + "\"}";
  }
  if (cmd == "record_start") {
    std::string out_path;
    if (!json_get_string(req_json, "out", out_path)) {
      return "{\"ok\":false,\"error\":\"missing out\"}";
    }
    double max_mb = 0.0;
    int max_files = 5;
    json_get_double(req_json, "max_mb", max_mb);
    json_get_int(req_json, "max_files", max_files);
    const std::size_t max_bytes = (max_mb > 0.0) ?
      static_cast<std::size_t>(max_mb * 1024.0 * 1024.0) : 0u;
    std::string err;
    if (!start_recording(out_path, err, max_bytes, static_cast<std::size_t>(std::max(1, max_files)))) {
      return "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
    }
    return "{\"ok\":true}";
  }
  if (cmd == "record_stop") {
    stop_recording();
    return "{\"ok\":true}";
  }
  if (cmd == "faults") {
    return format_faults_json();
  }
  if (cmd == "sys_procs") {
    return format_sys_procs_json(governor_.get(), req_json);
  }
  if (cmd == "blackbox_trigger") {
    std::string detail;
    json_get_string(req_json, "detail", detail);
    trigger_blackbox(BlackboxTrigger::kExternalRequest, detail);
    return "{\"ok\":true}";
  }
  return "{\"ok\":false,\"error\":\"unknown cmd: " + json_escape(cmd) + "\"}";
}

void LocalizerPipeline::trigger_blackbox(BlackboxTrigger reason, const std::string & detail)
{
  double stamp_s = 0.0;
  std::shared_ptr<BlackboxRecorder> bb;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    stamp_s = active_scan_stamp_s_;
    bb = blackbox_;
  }
  if (!detail.empty()) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kInfo,
      FaultCode::kManualBlackboxTrigger, 0.0, 0.0, detail), false, BlackboxTrigger::kNone, true);
  }
  if (bb) {
    bb->trigger(stamp_s, reason);
  }
}

std::vector<FaultEvent> LocalizerPipeline::recent_faults(std::size_t max_count) const
{
  std::lock_guard<std::mutex> flk(fault_mtx_);
  std::vector<FaultEvent> out;
  if (recent_faults_.empty() || max_count == 0u) {
    return out;
  }
  const std::size_t n = std::min(max_count, recent_faults_.size());
  out.assign(recent_faults_.end() - static_cast<std::ptrdiff_t>(n), recent_faults_.end());
  return out;
}

std::uint64_t LocalizerPipeline::total_faults() const
{
  std::lock_guard<std::mutex> flk(fault_mtx_);
  return total_faults_;
}

void LocalizerPipeline::emit_fault(
  const FaultEvent & ev, bool trigger_blackbox_bundle,
  BlackboxTrigger trig, bool also_blackbox)
{
  if (ev.code == FaultCode::kNone) {
    return;
  }
  {
    std::lock_guard<std::mutex> flk(fault_mtx_);
    ++total_faults_;
    recent_faults_.push_back(ev);
    while (recent_faults_.size() > 256u) {
      recent_faults_.pop_front();
    }
  }
  if (recorder_.is_recording()) {
    recorder_.record_fault(ev);
  }
  if (also_blackbox && blackbox_) {
    blackbox_->record_fault(ev, trigger_blackbox_bundle, trig);
  }
}

void LocalizerPipeline::record_core_output_faults(
  double stamp_s, const CoreOutput & out, LocState prev_state)
{
  const std::uint32_t rf = out.diag.reject_flags;
  if ((rf & GateFlag::kInvalid) != 0u) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocGateInvalid, out.score, out.inlier_ratio, "matcher invalid/non-finite"),
      false, BlackboxTrigger::kNone, false);
  } else {
    if ((rf & GateFlag::kWallPhys) != 0u) {
      emit_fault(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
        FaultCode::kLocGateWallPhys, out.diag.wall_visibility, out.score,
        "wall physical visibility contradiction"), false, BlackboxTrigger::kNone, false);
    }
    if ((rf & GateFlag::kInlier) != 0u) {
      emit_fault(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
        FaultCode::kLocGateInlier, out.inlier_ratio, out.diag.raw_inlier,
        "inlier ratio below gate"), false, BlackboxTrigger::kNone, false);
    }
    if ((rf & GateFlag::kScore) != 0u) {
      emit_fault(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
        FaultCode::kLocGateScore, out.score, out.diag.raw_score, "match score below gate"),
        false, BlackboxTrigger::kNone, false);
    }
    if ((rf & GateFlag::kCov) != 0u) {
      emit_fault(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
        FaultCode::kLocGateCov, out.score, out.inlier_ratio, "match covariance ill-conditioned"),
        false, BlackboxTrigger::kNone, false);
    }
    if ((rf & GateFlag::kMahal) != 0u) {
      emit_fault(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
        FaultCode::kLocGateMahal, out.diag.mahal_dist, out.score,
        "mahalanobis distance exceeded gate"), false, BlackboxTrigger::kNone, false);
    }
  }
  if (out.diag.odom_jump) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
      FaultCode::kOdomJump, out.score, out.inlier_ratio, "odom step jump detected"),
      false, BlackboxTrigger::kNone, false);
  }
  if (out.diag.odom_jump_fallback) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocOdomJumpFallback, out.score, out.inlier_ratio,
      "odom jump fallback to stationary prior"), false, BlackboxTrigger::kNone, false);
  }
  if (out.diag.ekf_solve_failed) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocEkfSolveFailed, out.score, out.diag.mahal_dist,
      "EKF LDLT solve failed or non-finite"), false, BlackboxTrigger::kNone, false);
  }
  if (out.diag.ekf_update_clamped) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
      FaultCode::kLocEkfUpdateClamped, out.score, out.inlier_ratio,
      "EKF pose update step clamped"), false, BlackboxTrigger::kNone, false);
  }
  if (out.diag.gyro_bias_saturated) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
      FaultCode::kGyroBiasSaturated, out.score, out.inlier_ratio,
      "gyro bias hit clamp limit"), false, BlackboxTrigger::kNone, false);
  }
  if (out.diag.imu_scale_anomaly) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocImuScaleAnomaly, core_ ? core_->last_imu_scale_ratio() : 1.0, 1.0,
      "IMU gyro scale mismatch detected, tripped to odom/lidar yaw"),
      false, BlackboxTrigger::kNone, true);
  }
  if (out.diag.kidnap_triggered) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocKidnapAnomalyTrigger, out.score, out.inlier_ratio,
      "sliding anomaly window triggered GLOBAL"), false, BlackboxTrigger::kNone, false);
  }
  if (out.diag.global_timeout_lost) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocGlobalTimeoutEscalatedLost, out.score, out.inlier_ratio,
      "GLOBAL timed out without recovery -> LOST"), false, BlackboxTrigger::kNone, false);
  }
  const bool initialized = prev_state != LocState::UNINIT;
  if (initialized && out.state == LocState::DEGRADED && prev_state != LocState::DEGRADED) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
      FaultCode::kLocEnterDegraded, static_cast<double>(out.reject_streak), out.score,
      "state transition -> DEGRADED"), false, BlackboxTrigger::kNone, false);
  } else if (initialized && out.state == LocState::LOST && prev_state != LocState::LOST) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocEnterLost, static_cast<double>(out.reject_streak), out.score,
      "state transition -> LOST"), false, BlackboxTrigger::kNone, false);
  } else if (initialized && out.state == LocState::GLOBAL && prev_state != LocState::GLOBAL) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocEnterGlobal, static_cast<double>(out.reject_streak), out.score,
      "state transition -> GLOBAL"), false, BlackboxTrigger::kNone, false);
  }
  if (cfg_.blackbox.reject_streak_trigger > 0 &&
    out.reject_streak >= cfg_.blackbox.reject_streak_trigger)
  {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocRejectStreak, static_cast<double>(out.reject_streak),
      static_cast<double>(cfg_.blackbox.reject_streak_trigger),
      "reject streak threshold reached"), false, BlackboxTrigger::kNone, false);
  }
}

std::string LocalizerPipeline::format_faults_json() const
{
  std::lock_guard<std::mutex> lk(fault_mtx_);
  return format_faults_json_str(recent_faults_, total_faults_);
}

}  // namespace sloc
