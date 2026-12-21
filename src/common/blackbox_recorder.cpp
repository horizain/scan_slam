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

#include "scan_slam/common/blackbox_recorder.hpp"

#ifdef __unix__
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <utility>

#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/thread_utils.hpp"
#include "scan_slam/common/version.hpp"

namespace sloc {
namespace {

constexpr std::size_t kMaxPendingJournalFaults = 4096u;

void fsync_file_best_effort(const std::string& path) {
#ifdef __unix__
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    (void)::fsync(fd);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

void fsync_dir_best_effort(const std::filesystem::path& dir) {
#ifdef __unix__
  const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
  if (fd >= 0) {
    (void)::fsync(fd);
    ::close(fd);
  }
#else
  (void)dir;
#endif
}

double json_safe(double v) {
  return std::isfinite(v) ? v : 0.0;
}

std::string sanitize_json_str(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
    }
    if (static_cast<unsigned char>(c) >= 0x20u) {
      out.push_back(c);
    }
  }
  return out;
}

const char* loc_state_name(LocState st) {
  switch (st) {
    case LocState::UNINIT:
      return "UNINIT";
    case LocState::TRACKING:
      return "TRACKING";
    case LocState::DEGRADED:
      return "DEGRADED";
    case LocState::LOST:
      return "LOST";
    case LocState::GLOBAL:
      return "GLOBAL";
  }
  return "UNKNOWN";
}

void pack_scan_points(const Scan& scan, PackedScanRecord& rec) {
  rec.num_points = 0;
  const bool has_int = scan.hasIntensities();
  rec.has_intensities = has_int;
  const std::size_t n = scan.points.size();
  if (n == 0) {
    return;
  }
  const std::size_t stride = std::max<std::size_t>(
      1u, (n + PackedScanRecord::kMaxPoints - 1u) / PackedScanRecord::kMaxPoints);
  std::uint16_t out_n = 0;
  for (std::size_t i = 0; i < n && out_n < PackedScanRecord::kMaxPoints; i += stride) {
    const auto& pt = scan.points[i];
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    rec.xy[static_cast<std::size_t>(out_n) * 2u] = static_cast<float>(pt.x());
    rec.xy[static_cast<std::size_t>(out_n) * 2u + 1u] = static_cast<float>(pt.y());
    if (has_int) {
      const float iv = scan.intensities[i];
      rec.intensities[out_n] = std::isfinite(iv) ? iv : 0.0f;
    }
    ++out_n;
  }
  rec.num_points = out_n;
}

}  // namespace

BlackboxRecorder::BlackboxRecorder(BlackboxConfig cfg) : cfg_(std::move(cfg)), role_(cfg_.role) {
  const double total_s = std::max(1.0, cfg_.pre_seconds + cfg_.post_seconds);
  const std::size_t scan_cap = std::max<std::size_t>(
      16u, static_cast<std::size_t>(std::ceil(total_s * std::max(1.0, cfg_.scan_hz))) + 8u);
  const std::size_t odom_cap = std::max<std::size_t>(
      32u, static_cast<std::size_t>(std::ceil(total_s * std::max(1.0, cfg_.odom_hz))) + 16u);
  const std::size_t imu_cap = std::max<std::size_t>(
      64u, static_cast<std::size_t>(std::ceil(total_s * std::max(1.0, cfg_.imu_hz))) + 32u);
  const std::size_t fault_cap = std::max<std::size_t>(32u, cfg_.fault_ring_capacity);
  scan_ring_.resize(scan_cap);
  odom_ring_.resize(odom_cap);
  imu_ring_.resize(imu_cap);
  fault_ring_.resize(fault_cap);
  const std::size_t sys_cap = std::max<std::size_t>(4u, cfg_.sys_snapshot_ring_capacity);
  sys_snapshot_ring_.resize(sys_cap);

  if (cfg_.enabled) {
    writer_thread_ = std::thread(&BlackboxRecorder::writer_loop, this);
  }
}

BlackboxRecorder::~BlackboxRecorder() {
  if (cfg_.enabled) {
    flush_and_wait(true);
  }
  {
    std::lock_guard<std::mutex> lk(job_mtx_);
    stop_writer_ = true;
  }
  job_cv_.notify_all();
  if (writer_thread_.joinable()) {
    writer_thread_.join();
  }
}

void BlackboxRecorder::push_fault_locked(const FaultEvent& ev) {
  if (ev.code == FaultCode::kNone || fault_ring_.empty()) {
    return;
  }
  fault_ring_[fault_head_] = ev;
  fault_head_ = (fault_head_ + 1u) % fault_ring_.size();
  if (fault_count_in_ring_ < fault_ring_.size()) {
    ++fault_count_in_ring_;
  }
  fault_count_.fetch_add(1u, std::memory_order_release);

  if (cfg_.enable_fault_journal) {
    bool notify = false;
    {
      std::lock_guard<std::mutex> lk(job_mtx_);
      if (pending_fault_journal_.size() < kMaxPendingJournalFaults) {
        pending_fault_journal_.push_back(ev);
        notify = true;
      }
    }
    if (notify) {
      job_cv_.notify_one();
    }
  }
}

void BlackboxRecorder::set_capture_callback(CaptureCallback cb) {
  std::lock_guard<std::mutex> rlk(ring_mtx_);
  capture_cb_ = std::move(cb);
}

void BlackboxRecorder::record_sys_snapshot(const gov::SystemProcessSnapshot& snap) {
  if (!cfg_.enabled) {
    return;
  }
  std::lock_guard<std::mutex> rlk(ring_mtx_);
  if (sys_snapshot_ring_.empty()) {
    return;
  }
  sys_snapshot_ring_[sys_snap_head_] = snap;
  sys_snap_head_ = (sys_snap_head_ + 1u) % sys_snapshot_ring_.size();
  if (sys_snap_count_ < sys_snapshot_ring_.size()) {
    ++sys_snap_count_;
  }
}

void BlackboxRecorder::record_fault(const FaultEvent& ev, bool trigger_bundle,
                                    BlackboxTrigger override_reason) {
  if (!cfg_.enabled || ev.code == FaultCode::kNone) {
    return;
  }
  CaptureCallback cb;
  BlackboxTrigger cb_reason = BlackboxTrigger::kNone;
  {
    std::lock_guard<std::mutex> rlk(ring_mtx_);
    push_fault_locked(ev);
    if (trigger_bundle) {
      const BlackboxTrigger trig = (override_reason != BlackboxTrigger::kNone)
                                       ? override_reason
                                       : default_trigger_for_fault(ev.code);
      const double trig_s =
          (ev.stamp_s > 0.0) ? ev.stamp_s : (last_scan_stamp_s_ > -1e17 ? last_scan_stamp_s_ : 0.0);
      cb = start_capture(trig_s, trig, ev.severity);
      cb_reason = trig;
      if (capturing_post_ && cfg_.post_seconds <= 0.0) {
        dispatch_snapshot();
      }
    }
  }
  if (cb) {
    cb(cb_reason);
  }
}

void BlackboxRecorder::record_odom(double stamp_s, const Pose2& odom_pose, double imu_yaw,
                                   bool has_imu, double vx, double vy, double wz) {
  if (!cfg_.enabled) {
    return;
  }
  std::lock_guard<std::mutex> rlk(ring_mtx_);
  if (odom_ring_.empty()) {
    return;
  }
  auto& slot = odom_ring_[odom_head_];
  slot.stamp_s = stamp_s;
  slot.odom_pose = odom_pose;
  slot.vx = std::isfinite(vx) ? static_cast<float>(vx) : 0.0f;
  slot.vy = std::isfinite(vy) ? static_cast<float>(vy) : 0.0f;
  slot.wz = std::isfinite(wz) ? static_cast<float>(wz) : 0.0f;
  slot.imu_yaw = imu_yaw;
  slot.has_imu = has_imu;
  odom_head_ = (odom_head_ + 1u) % odom_ring_.size();
  if (odom_count_ < odom_ring_.size()) {
    ++odom_count_;
  }
}

void BlackboxRecorder::record_imu(double stamp_s, double wz) {
  if (!cfg_.enabled || !std::isfinite(stamp_s) || !std::isfinite(wz)) {
    return;
  }
  std::lock_guard<std::mutex> rlk(ring_mtx_);
  if (imu_ring_.empty()) {
    return;
  }
  auto& slot = imu_ring_[imu_head_];
  slot.stamp_s = stamp_s;
  slot.wz = wz;
  imu_head_ = (imu_head_ + 1u) % imu_ring_.size();
  if (imu_count_ < imu_ring_.size()) {
    ++imu_count_;
  }
}

void BlackboxRecorder::record_scan_faults_locked(double stamp_s, const CoreOutput& out,
                                                 bool initialized, bool streak_hit) {
  const std::uint32_t rf = out.diag.reject_flags;
  if ((rf & GateFlag::kInvalid) != 0u) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                                 FaultCode::kLocGateInvalid, out.score, out.inlier_ratio,
                                 "matcher invalid/non-finite"));
  } else {
    if ((rf & GateFlag::kWallPhys) != 0u) {
      push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                                   FaultCode::kLocGateWallPhys, out.diag.wall_visibility, out.score,
                                   "wall physical visibility contradiction"));
    }
    if ((rf & GateFlag::kInlier) != 0u) {
      push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                   FaultCode::kLocGateInlier, out.inlier_ratio, out.diag.raw_inlier,
                                   "inlier ratio below gate"));
    }
    if ((rf & GateFlag::kScore) != 0u) {
      push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                   FaultCode::kLocGateScore, out.score, out.diag.raw_score,
                                   "match score below gate"));
    }
    if ((rf & GateFlag::kCov) != 0u) {
      push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                   FaultCode::kLocGateCov, out.score, out.inlier_ratio,
                                   "match covariance ill-conditioned"));
    }
    if ((rf & GateFlag::kMahal) != 0u) {
      push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                   FaultCode::kLocGateMahal, out.diag.mahal_dist, out.score,
                                   "mahalanobis distance exceeded gate"));
    }
  }
  if (out.diag.odom_jump) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                 FaultCode::kOdomJump, out.score, out.inlier_ratio,
                                 "odom step jump detected"));
  }
  if (out.diag.odom_jump_fallback) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                                 FaultCode::kLocOdomJumpFallback, out.score, out.inlier_ratio,
                                 "odom jump fallback to stationary prior"));
  }
  if (out.diag.ekf_solve_failed) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                                 FaultCode::kLocEkfSolveFailed, out.score, out.diag.mahal_dist,
                                 "EKF LDLT solve failed or non-finite"));
  }
  if (out.diag.ekf_update_clamped) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                 FaultCode::kLocEkfUpdateClamped, out.score, out.inlier_ratio,
                                 "EKF pose update step clamped"));
  }
  if (out.diag.gyro_bias_saturated) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                 FaultCode::kGyroBiasSaturated, out.score, out.inlier_ratio,
                                 "gyro bias hit clamp limit"));
  }
  if (out.diag.kidnap_triggered) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kCritical,
                                 FaultCode::kLocKidnapAnomalyTrigger, out.score, out.inlier_ratio,
                                 "sliding anomaly window triggered GLOBAL"));
  }
  if (out.diag.global_timeout_lost) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kCritical,
                                 FaultCode::kLocGlobalTimeoutEscalatedLost, out.score,
                                 out.inlier_ratio, "GLOBAL timed out without recovery -> LOST"));
  }
  if (initialized && out.state == LocState::DEGRADED && prev_state_ != LocState::DEGRADED) {
    push_fault_locked(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn, FaultCode::kLocEnterDegraded,
        static_cast<double>(out.reject_streak), out.score, "state transition -> DEGRADED"));
  } else if (initialized && out.state == LocState::LOST && prev_state_ != LocState::LOST) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kCritical,
                                 FaultCode::kLocEnterLost, static_cast<double>(out.reject_streak),
                                 out.score, "state transition -> LOST"));
  } else if (initialized && out.state == LocState::GLOBAL && prev_state_ != LocState::GLOBAL) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                                 FaultCode::kLocEnterGlobal, static_cast<double>(out.reject_streak),
                                 out.score, "state transition -> GLOBAL"));
  }
  if (streak_hit) {
    push_fault_locked(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kError, FaultCode::kLocRejectStreak,
        static_cast<double>(out.reject_streak), static_cast<double>(cfg_.reject_streak_trigger),
        "reject streak threshold reached"));
  }
}

void BlackboxRecorder::record_scan(double stamp_s, const Scan& scan, const CoreOutput& out) {
  if (!cfg_.enabled) {
    return;
  }
  CaptureCallback cb;
  BlackboxTrigger cb_reason = BlackboxTrigger::kNone;
  {
    std::lock_guard<std::mutex> rlk(ring_mtx_);
  if (scan_ring_.empty()) {
    return;
  }
  if (last_scan_stamp_s_ > -1e17 && stamp_s < last_scan_stamp_s_) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                 FaultCode::kTimestampRollback, stamp_s, last_scan_stamp_s_,
                                 "scan timestamp rolled back"));
  }
  last_scan_stamp_s_ = stamp_s;

  auto& slot = scan_ring_[scan_head_];
  slot.stamp_s = stamp_s;
  slot.out_pose = out.pose;
  slot.state = out.state;
  slot.accepted = out.accepted;
  slot.score = out.score;
  slot.inlier_ratio = out.inlier_ratio;
  slot.reject_streak = out.reject_streak;
  slot.diag = out.diag;
  pack_scan_points(scan, slot);

  scan_head_ = (scan_head_ + 1u) % scan_ring_.size();
  if (scan_count_ < scan_ring_.size()) {
    ++scan_count_;
  }

  const bool initialized = prev_state_ != LocState::UNINIT;
  const bool streak_hit =
      cfg_.reject_streak_trigger > 0 && out.reject_streak >= cfg_.reject_streak_trigger;
  record_scan_faults_locked(stamp_s, out, initialized, streak_hit);

  if (capturing_post_ && stamp_s < trigger_stamp_s_) {
    capturing_post_ = false;
    last_dump_stamp_s_ = -1e18;
  }

  if (!capturing_post_) {
    const bool wall_phys_hit = (out.diag.reject_flags & GateFlag::kInvalid) == 0u &&
                               (out.diag.reject_flags & GateFlag::kWallPhys) != 0u;
    const bool degraded_hit = cfg_.trigger_on_degraded && initialized &&
                              out.state == LocState::DEGRADED && prev_state_ != LocState::DEGRADED;
    BlackboxTrigger auto_reason = BlackboxTrigger::kNone;
    if (initialized && out.state == LocState::GLOBAL && prev_state_ != LocState::GLOBAL) {
      auto_reason = BlackboxTrigger::kEnterGlobal;
    } else if (initialized && out.state == LocState::LOST && prev_state_ != LocState::LOST) {
      auto_reason = BlackboxTrigger::kEnterLost;
    } else if (wall_phys_hit) {
      auto_reason = BlackboxTrigger::kWallPhysReject;
    } else if (streak_hit) {
      auto_reason = BlackboxTrigger::kRejectStreak;
    } else if (degraded_hit) {
      auto_reason = BlackboxTrigger::kEnterDegraded;
    } else if (out.diag.ekf_solve_failed) {
      auto_reason = BlackboxTrigger::kIoOrSystemError;
    } else if (out.diag.odom_jump_fallback) {
      auto_reason = BlackboxTrigger::kSensorAnomaly;
    }
    if (auto_reason != BlackboxTrigger::kNone) {
      cb = start_capture(stamp_s, auto_reason, default_trigger_severity(auto_reason));
      cb_reason = auto_reason;
    }
  }
  prev_state_ = out.state;

  if (capturing_post_ && (stamp_s - trigger_stamp_s_) >= cfg_.post_seconds) {
    dispatch_snapshot();
  }
  }
  if (cb) {
    cb(cb_reason);
  }
}

void BlackboxRecorder::record_mapper_scan(double stamp_s, const Scan& scan, const Pose2& pose,
                                          bool match_accepted, double match_score,
                                          double match_inlier_ratio, double known_overlap_ratio,
                                          int consecutive_failures,
                                          std::uint32_t mapper_fault_flags,
                                          bool map_write_allowed) {
  if (!cfg_.enabled) {
    return;
  }
  std::lock_guard<std::mutex> rlk(ring_mtx_);
  if (scan_ring_.empty()) {
    return;
  }
  if (last_scan_stamp_s_ > -1e17 && stamp_s < last_scan_stamp_s_) {
    push_fault_locked(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                                 FaultCode::kTimestampRollback, stamp_s, last_scan_stamp_s_,
                                 "mapper scan timestamp rolled back"));
  }
  last_scan_stamp_s_ = stamp_s;

  auto& slot = scan_ring_[scan_head_];
  slot.stamp_s = stamp_s;
  slot.out_pose = pose;
  slot.state = map_write_allowed ? LocState::TRACKING
                                 : (match_accepted ? LocState::DEGRADED : LocState::LOST);
  slot.accepted = match_accepted;
  slot.score = match_score;
  slot.inlier_ratio = match_inlier_ratio;
  slot.reject_streak = consecutive_failures;
  slot.diag = FrameDiagnostics{};
  slot.diag.reject_flags = mapper_fault_flags;
  slot.diag.raw_score = match_score;
  slot.diag.raw_inlier = match_inlier_ratio;
  slot.diag.wall_visibility = known_overlap_ratio;
  pack_scan_points(scan, slot);

  scan_head_ = (scan_head_ + 1u) % scan_ring_.size();
  if (scan_count_ < scan_ring_.size()) {
    ++scan_count_;
  }

  if (capturing_post_ && stamp_s < trigger_stamp_s_) {
    capturing_post_ = false;
    last_dump_stamp_s_ = -1e18;
  }
  if (capturing_post_ && (stamp_s - trigger_stamp_s_) >= cfg_.post_seconds) {
    dispatch_snapshot();
  }
}

void BlackboxRecorder::trigger(double stamp_s, BlackboxTrigger reason) {
  if (!cfg_.enabled || reason == BlackboxTrigger::kNone) {
    return;
  }
  CaptureCallback cb;
  {
    std::lock_guard<std::mutex> rlk(ring_mtx_);
    cb = start_capture(stamp_s, reason, default_trigger_severity(reason));
    if (capturing_post_ && cfg_.post_seconds <= 0.0) {
      dispatch_snapshot();
    }
  }
  if (cb) {
    cb(reason);
  }
}

void BlackboxRecorder::checkpoint_global(double stamp_s, bool continue_capture) {
  if (!cfg_.enabled || !std::isfinite(stamp_s)) {
    return;
  }
  std::lock_guard<std::mutex> rlk(ring_mtx_);
  if (capturing_post_) {
    dispatch_snapshot();
  }
  if (continue_capture) {
    capturing_post_ = true;
    active_reason_ = BlackboxTrigger::kGlobalCheckpoint;
    active_severity_ = FaultSeverity::kError;
    trigger_stamp_s_ = stamp_s;
  }
}

BlackboxRecorder::CaptureCallback BlackboxRecorder::start_capture(
    double stamp_s, BlackboxTrigger reason, FaultSeverity severity) {
  if (capturing_post_) {
    return {};
  }
  if (stamp_s < last_dump_stamp_s_) {
    last_dump_stamp_s_ = -1e18;
  }
  const double elapsed = stamp_s - last_dump_stamp_s_;
  // 严重度升级或 CRITICAL 事件允许在更短的 critical_cooldown_s
  // 后穿透常规冷却，防轻微告警遮蔽严重事故
  const bool escalate =
      (severity == FaultSeverity::kCritical && elapsed >= cfg_.critical_cooldown_s) ||
      (static_cast<int>(severity) > static_cast<int>(last_dump_severity_) &&
       elapsed >= cfg_.critical_cooldown_s);
  if (elapsed < cfg_.cooldown_s && !escalate) {
    return {};
  }
  capturing_post_ = true;
  active_reason_ = reason;
  active_severity_ = severity;
  trigger_stamp_s_ = stamp_s;
  return capture_cb_;
}

void BlackboxRecorder::dispatch_snapshot() {
  const double win_start = trigger_stamp_s_ - cfg_.pre_seconds;
  const double win_end = trigger_stamp_s_ + cfg_.post_seconds;
  const std::size_t max_jobs = std::max<std::size_t>(1u, cfg_.max_pending_jobs);
  {
    std::lock_guard<std::mutex> lk(job_mtx_);
    if (pending_jobs_.size() >= max_jobs) {
      dropped_snapshots_.fetch_add(1u, std::memory_order_relaxed);
      log_message(LogLevel::kWarn, "BlackboxRecorder", "snapshot dropped: writer queue full");
      if (cfg_.enable_fault_journal && pending_fault_journal_.size() < kMaxPendingJournalFaults) {
        pending_fault_journal_.push_back(make_fault(
            trigger_stamp_s_, FaultSource::kSystem, FaultSeverity::kError,
            FaultCode::kBlackboxSnapshotDropped, static_cast<double>(pending_jobs_.size()),
            static_cast<double>(max_jobs), "blackbox writer queue full"));
      }
      capturing_post_ = false;
      return;
    }

    BlackboxBundle job;
    job.trigger_stamp_s = trigger_stamp_s_;
    job.reason = active_reason_;
    job.role = parse_blackbox_role(role_);
    job.seq_id = next_seq_id_++;
    job.sw_version = version_string();
    job.map_hash = map_hash_;
    job.active_zones = active_zones_;
    job.config_json = config_json_;

    const std::size_t s_cap = scan_ring_.size();
    const std::size_t s_start = (scan_head_ + s_cap - scan_count_) % s_cap;
    job.scans.reserve(scan_count_);
    for (std::size_t i = 0; i < scan_count_; ++i) {
      const auto& rec = scan_ring_[(s_start + i) % s_cap];
      if (rec.stamp_s >= win_start && rec.stamp_s <= win_end + 1e-6) {
        job.scans.push_back(rec);
      }
    }

    const std::size_t o_cap = odom_ring_.size();
    const std::size_t o_start = (odom_head_ + o_cap - odom_count_) % o_cap;
    job.odoms.reserve(odom_count_);
    for (std::size_t i = 0; i < odom_count_; ++i) {
      const auto& rec = odom_ring_[(o_start + i) % o_cap];
      if (rec.stamp_s >= win_start && rec.stamp_s <= win_end + 1e-6) {
        job.odoms.push_back(rec);
      }
    }

    const std::size_t i_cap = imu_ring_.size();
    if (i_cap > 0u && imu_count_ > 0u) {
      const std::size_t i_start = (imu_head_ + i_cap - imu_count_) % i_cap;
      job.imus.reserve(imu_count_);
      for (std::size_t i = 0; i < imu_count_; ++i) {
        const auto& rec = imu_ring_[(i_start + i) % i_cap];
        if (rec.stamp_s >= win_start && rec.stamp_s <= win_end + 1e-6) {
          job.imus.push_back(rec);
        }
      }
    }

    const std::size_t f_cap = fault_ring_.size();
    if (f_cap > 0u && fault_count_in_ring_ > 0u) {
      const std::size_t f_start = (fault_head_ + f_cap - fault_count_in_ring_) % f_cap;
      job.faults.reserve(fault_count_in_ring_);
      for (std::size_t i = 0; i < fault_count_in_ring_; ++i) {
        const auto& ev = fault_ring_[(f_start + i) % f_cap];
        if ((ev.stamp_s >= win_start && ev.stamp_s <= win_end + 1e-6) ||
            (ev.stamp_s == 0.0 && trigger_stamp_s_ <= 0.0)) {
          job.faults.push_back(ev);
        }
      }
    }

    const std::size_t sys_cap = sys_snapshot_ring_.size();
    if (sys_cap > 0u && sys_snap_count_ > 0u) {
      const std::size_t sys_start = (sys_snap_head_ + sys_cap - sys_snap_count_) % sys_cap;
      job.sys_snapshots.reserve(sys_snap_count_);
      for (std::size_t i = 0; i < sys_snap_count_; ++i) {
        const auto& sn = sys_snapshot_ring_[(sys_start + i) % sys_cap];
        if (sn.stamp_s >= win_start && sn.stamp_s <= win_end + 1e-6) {
          job.sys_snapshots.push_back(sn);
        }
      }
      // 若系统快照与业务扫描不在同一时钟域，仍保留环形缓冲内最近的抓拍快照，避免现场证据丢失
      if (job.sys_snapshots.empty()) {
        for (std::size_t i = 0; i < sys_snap_count_; ++i) {
          job.sys_snapshots.push_back(sys_snapshot_ring_[(sys_start + i) % sys_cap]);
        }
      }
    }

    pending_jobs_.push_back(std::move(job));
    last_dump_stamp_s_ = trigger_stamp_s_;
    last_dump_severity_ = active_severity_;
    capturing_post_ = false;
  }
  job_cv_.notify_one();
}

bool BlackboxRecorder::is_capturing_post() const {
  std::lock_guard<std::mutex> rlk(ring_mtx_);
  return capturing_post_;
}

std::vector<FaultEvent> BlackboxRecorder::recent_faults(std::size_t max_count) const {
  std::lock_guard<std::mutex> rlk(ring_mtx_);
  std::vector<FaultEvent> out;
  const std::size_t f_cap = fault_ring_.size();
  if (f_cap == 0u || fault_count_in_ring_ == 0u || max_count == 0u) {
    return out;
  }
  const std::size_t n = std::min(max_count, fault_count_in_ring_);
  const std::size_t f_start = (fault_head_ + f_cap - n) % f_cap;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    out.push_back(fault_ring_[(f_start + i) % f_cap]);
  }
  return out;
}

void BlackboxRecorder::set_map_hash(std::string hash) {
  std::lock_guard<std::mutex> lk(job_mtx_);
  map_hash_ = std::move(hash);
}

void BlackboxRecorder::set_active_zones(std::string zones) {
  std::lock_guard<std::mutex> lk(job_mtx_);
  active_zones_ = std::move(zones);
}

void BlackboxRecorder::set_role(std::string role) {
  std::lock_guard<std::mutex> lk(job_mtx_);
  role_ = std::move(role);
}

void BlackboxRecorder::set_config_json(std::string config_json) {
  std::lock_guard<std::mutex> lk(job_mtx_);
  config_json_ = std::move(config_json);
}

void BlackboxRecorder::flush_and_wait(bool force_finalize) {
  if (!cfg_.enabled) {
    return;
  }
  if (force_finalize) {
    std::lock_guard<std::mutex> rlk(ring_mtx_);
    if (capturing_post_) {
      dispatch_snapshot();
    }
  }
  std::unique_lock<std::mutex> lk(job_mtx_);
  idle_cv_.wait(lk, [&]() {
    return pending_jobs_.empty() && !writer_busy_ && pending_fault_journal_.empty();
  });
}

void BlackboxRecorder::writer_loop() {
  (void)set_current_thread_name("sloc_blackbox");
  std::vector<FaultEvent> journal_batch;
  journal_batch.reserve(64u);
  while (true) {
    bool has_bundle = false;
    BlackboxBundle local_job;
    journal_batch.clear();
    {
      std::unique_lock<std::mutex> lk(job_mtx_);
      job_cv_.wait(lk, [&]() {
        return stop_writer_ || !pending_jobs_.empty() || !pending_fault_journal_.empty();
      });
      if (stop_writer_ && pending_jobs_.empty() && pending_fault_journal_.empty()) {
        break;
      }
      if (!pending_jobs_.empty()) {
        local_job = std::move(pending_jobs_.front());
        pending_jobs_.pop_front();
        has_bundle = true;
      }
      if (!pending_fault_journal_.empty()) {
        journal_batch.swap(pending_fault_journal_);
      }
      writer_busy_ = true;
    }

    if (!journal_batch.empty()) {
      append_fault_journal_batch(journal_batch);
    }
    if (has_bundle) {
      if (write_bundle_to_disk(local_job)) {
        dump_count_.fetch_add(1u, std::memory_order_release);
        enforce_disk_quota();
      } else {
        write_errors_.fetch_add(1u, std::memory_order_relaxed);
      }
    }

    {
      std::lock_guard<std::mutex> lk(job_mtx_);
      writer_busy_ = false;
    }
    idle_cv_.notify_all();
  }
}

void BlackboxRecorder::append_fault_journal_batch(const std::vector<FaultEvent>& batch) {
  if (!cfg_.enable_fault_journal || batch.empty()) {
    return;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::create_directories(cfg_.output_dir, ec);
  if (ec) {
    write_errors_.fetch_add(1u, std::memory_order_relaxed);
    return;
  }

  const fs::path journal_path = fs::path(cfg_.output_dir) / "fault_events.jsonl";
  if (cfg_.max_fault_journal_bytes > 0u && fs::exists(journal_path, ec) && !ec) {
    const auto sz = fs::file_size(journal_path, ec);
    if (!ec && sz >= cfg_.max_fault_journal_bytes) {
      const fs::path prev_path = fs::path(cfg_.output_dir) / "fault_events.jsonl.prev";
      fs::remove(prev_path, ec);
      fs::rename(journal_path, prev_path, ec);
    }
  }

  bool has_high_sev = false;
  std::ofstream ofs(journal_path, std::ios::out | std::ios::app);
  if (!ofs.is_open()) {
    write_errors_.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  ofs << std::fixed;
  for (const auto& ev : batch) {
    if (ev.severity == FaultSeverity::kError || ev.severity == FaultSeverity::kCritical) {
      has_high_sev = true;
    }
    ofs << "{\"stamp_s\":" << std::setprecision(6) << json_safe(ev.stamp_s) << ",\"source\":\""
        << fault_source_name(ev.source) << "\""
        << ",\"severity\":\"" << fault_severity_name(ev.severity) << "\""
        << ",\"code_id\":" << static_cast<std::uint16_t>(ev.code) << ",\"code\":\""
        << fault_code_name(ev.code) << "\""
        << ",\"v1\":" << std::setprecision(4) << json_safe(ev.value1)
        << ",\"v2\":" << json_safe(ev.value2) << ",\"detail\":\""
        << sanitize_json_str(ev.detail_str()) << "\"}\n";
  }
  ofs.flush();
  const bool ok = ofs.good();
  ofs.close();
  if (!ok) {
    write_errors_.fetch_add(1u, std::memory_order_relaxed);
  } else if (cfg_.fsync_on_write && has_high_sev) {
    fsync_file_best_effort(journal_path.string());
  }
}

bool BlackboxRecorder::write_bundle_to_disk(const BlackboxBundle& job) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::create_directories(cfg_.output_dir, ec);
  if (ec) {
    return false;
  }

  const std::int64_t stamp_ms = static_cast<std::int64_t>(std::llround(job.trigger_stamp_s * 1e3));
  std::ostringstream base;
  base << "bb_" << std::setw(13) << std::setfill('0') << std::max<std::int64_t>(0, stamp_ms) << "_"
       << std::setw(4) << std::setfill('0') << job.seq_id << "_"
       << blackbox_trigger_name(job.reason);
  const fs::path bin_path = fs::path(cfg_.output_dir) / (base.str() + ".slocbb");
  const fs::path bin_tmp = fs::path(cfg_.output_dir) / (base.str() + ".slocbb.tmp");
  const fs::path json_path = fs::path(cfg_.output_dir) / (base.str() + ".json");
  const fs::path json_tmp = fs::path(cfg_.output_dir) / (base.str() + ".json.tmp");

  if (!save_blackbox_bundle(bin_tmp.string(), job)) {
    fs::remove(bin_tmp, ec);
    return false;
  }
  if (cfg_.fsync_on_write) {
    fsync_file_best_effort(bin_tmp.string());
  }
  fs::rename(bin_tmp, bin_path, ec);
  if (ec) {
    fs::remove(bin_tmp, ec);
    return false;
  }

  bool json_ok = false;
  {
    std::ofstream jfs(json_tmp, std::ios::trunc);
    if (jfs.is_open()) {
      jfs << std::fixed << std::setprecision(4);
      jfs << "{\n"
          << "  \"format\": \"SLOCBB03\",\n"
          << "  \"version\": \"" << sanitize_json_str(job.sw_version) << "\",\n"
          << "  \"role\": \"" << blackbox_role_name(job.role) << "\",\n"
          << "  \"seq_id\": " << job.seq_id << ",\n"
          << "  \"map_hash\": \"" << sanitize_json_str(job.map_hash) << "\",\n"
          << "  \"active_zones\": \"" << sanitize_json_str(job.active_zones) << "\",\n"
          << "  \"trigger_stamp_s\": " << json_safe(job.trigger_stamp_s) << ",\n"
          << "  \"reason\": \"" << blackbox_trigger_name(job.reason) << "\",\n"
          << "  \"num_scans\": " << job.scans.size() << ",\n"
          << "  \"num_odoms\": " << job.odoms.size() << ",\n"
          << "  \"num_imus\": " << job.imus.size() << ",\n"
          << "  \"num_faults\": " << job.faults.size() << ",\n"
          << "  \"num_sys_snapshots\": " << job.sys_snapshots.size() << ",\n"
          << "  \"binary_file\": \"" << bin_path.filename().string() << "\"";
      if (!job.config_json.empty()) {
        jfs << ",\n  \"config_json\": \"" << sanitize_json_str(job.config_json) << "\"";
      }
      if (!job.scans.empty()) {
        const auto it = std::min_element(job.scans.begin(), job.scans.end(),
                                         [&](const PackedScanRecord& a, const PackedScanRecord& b) {
                                           return std::abs(a.stamp_s - job.trigger_stamp_s) <
                                                  std::abs(b.stamp_s - job.trigger_stamp_s);
                                         });
        jfs << ",\n  \"trigger_frame\": {\n"
            << "    \"stamp_s\": " << json_safe(it->stamp_s) << ",\n"
            << "    \"state\": \"" << loc_state_name(it->state) << "\",\n"
            << "    \"accepted\": " << (it->accepted ? "true" : "false") << ",\n"
            << "    \"score\": " << json_safe(it->score) << ",\n"
            << "    \"inlier_ratio\": " << json_safe(it->inlier_ratio) << ",\n"
            << "    \"reject_streak\": " << it->reject_streak << ",\n"
            << "    \"reject_flags\": " << it->diag.reject_flags << ",\n"
            << "    \"raw_score\": " << json_safe(it->diag.raw_score) << ",\n"
            << "    \"wall_visibility\": " << json_safe(it->diag.wall_visibility) << ",\n"
            << "    \"frontier_visibility\": " << json_safe(it->diag.frontier_visibility) << ",\n"
            << "    \"short_ratio\": " << json_safe(it->diag.short_ratio) << ",\n"
            << "    \"frontier_ratio\": " << json_safe(it->diag.frontier_ratio) << ",\n"
            << "    \"mahal_dist\": " << json_safe(it->diag.mahal_dist) << "\n"
            << "  }";
      }
      if (!job.faults.empty()) {
        std::map<std::string, std::size_t> counts;
        for (const auto& f : job.faults) {
          ++counts[fault_code_name(f.code)];
        }
        jfs << ",\n  \"fault_counts\": {";
        bool first_c = true;
        for (const auto& kv : counts) {
          if (!first_c) {
            jfs << ", ";
          }
          first_c = false;
          jfs << "\"" << kv.first << "\": " << kv.second;
        }
        jfs << "},\n  \"faults\": [\n";
        const std::size_t start_idx = (job.faults.size() > 64u) ? (job.faults.size() - 64u) : 0u;
        for (std::size_t i = start_idx; i < job.faults.size(); ++i) {
          const auto& f = job.faults[i];
          jfs << "    {\"stamp_s\": " << json_safe(f.stamp_s) << ", \"source\": \""
              << fault_source_name(f.source) << "\""
              << ", \"severity\": \"" << fault_severity_name(f.severity) << "\""
              << ", \"code\": \"" << fault_code_name(f.code) << "\""
              << ", \"v1\": " << json_safe(f.value1) << ", \"v2\": " << json_safe(f.value2)
              << ", \"detail\": \"" << sanitize_json_str(f.detail_str()) << "\"}";
          if (i + 1u < job.faults.size()) {
            jfs << ",";
          }
          jfs << "\n";
        }
        jfs << "  ]";
      }
      if (!job.sys_snapshots.empty()) {
        jfs << ",\n  \"sys_snapshots\": [\n";
        const std::size_t s_start_idx =
            (job.sys_snapshots.size() > 16u) ? (job.sys_snapshots.size() - 16u) : 0u;
        for (std::size_t i = s_start_idx; i < job.sys_snapshots.size(); ++i) {
          const auto& sn = job.sys_snapshots[i];
          const auto& h = sn.health;
          jfs << "    {\"stamp_s\": " << json_safe(sn.stamp_s) << ", \"trigger\": \""
              << sanitize_json_str(sn.trigger_reason) << "\""
              << ", \"cpu_pct\": " << json_safe(h.system_cpu_pct)
              << ", \"iowait_pct\": " << json_safe(h.iowait_pct)
              << ", \"temp_c\": " << json_safe(h.max_temp_c)
              << ", \"cpu_freq_ratio\": " << json_safe(h.cpu_freq_ratio)
              << ", \"psi_cpu10\": " << json_safe(h.psi_cpu_some10)
              << ", \"psi_mem10\": " << json_safe(h.psi_mem_some10)
              << ", \"psi_io10\": " << json_safe(h.psi_io_some10)
              << ", \"mem_avail_mb\": " << json_safe(h.mem_available_mb)
              << ", \"swap_used_mb\": " << json_safe(h.swap_used_mb)
              << ", \"disk_free_mb\": " << json_safe(h.disk_free_mb)
              << ", \"loadavg_1m\": " << json_safe(h.loadavg_1m)
              << ", \"jitter_ms\": " << json_safe(h.wakeup_jitter_ms)
              << ", \"clock_jump_ms\": " << json_safe(h.clock_jump_ms)
              << ", \"d_state\": " << h.d_state_count << ", \"top_cpu\": [";
          for (std::size_t j = 0; j < sn.top_cpu.size(); ++j) {
            const auto& e = sn.top_cpu[j];
            if (j > 0u) {
              jfs << ", ";
            }
            jfs << "{\"pid\": " << e.pid << ", \"tid\": " << e.tid << ", \"comm\": \""
                << sanitize_json_str(e.comm) << "\""
                << ", \"cmd\": \"" << sanitize_json_str(e.cmdline) << "\""
                << ", \"cpu_pct\": " << json_safe(e.cpu_pct)
                << ", \"rss_mb\": " << json_safe(e.rss_mb) << ", \"state\": \"" << e.state << "\"}";
          }
          jfs << "], \"top_mem\": [";
          for (std::size_t j = 0; j < sn.top_mem.size(); ++j) {
            const auto& e = sn.top_mem[j];
            if (j > 0u) {
              jfs << ", ";
            }
            jfs << "{\"pid\": " << e.pid << ", \"comm\": \"" << sanitize_json_str(e.comm) << "\""
                << ", \"cmd\": \"" << sanitize_json_str(e.cmdline) << "\""
                << ", \"rss_mb\": " << json_safe(e.rss_mb)
                << ", \"cpu_pct\": " << json_safe(e.cpu_pct) << "}";
          }
          jfs << "]}";
          if (i + 1u < job.sys_snapshots.size()) {
            jfs << ",";
          }
          jfs << "\n";
        }
        jfs << "  ]\n";
      } else {
        jfs << "\n";
      }
      jfs << "}\n";
      jfs.flush();
      json_ok = jfs.good();
    }
  }
  if (json_ok) {
    if (cfg_.fsync_on_write) {
      fsync_file_best_effort(json_tmp.string());
    }
    fs::rename(json_tmp, json_path, ec);
    if (ec) {
      fs::remove(json_tmp, ec);
    }
  } else {
    fs::remove(json_tmp, ec);
  }
  if (cfg_.fsync_on_write) {
    fsync_dir_best_effort(fs::path(cfg_.output_dir));
  }
  return true;
}

void BlackboxRecorder::enforce_disk_quota() {
  if (cfg_.max_files == 0u && cfg_.max_total_bytes == 0u) {
    return;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  struct Entry {
    fs::path path;
    std::uint64_t bytes{0};
  };
  std::vector<Entry> bundles;
  std::uint64_t total_bytes = 0u;
  for (const auto& entry : fs::directory_iterator(cfg_.output_dir, ec)) {
    if (ec) {
      return;
    }
    std::error_code entry_ec;
    if (entry.is_regular_file(entry_ec) && !entry_ec && entry.path().extension() == ".slocbb") {
      std::uint64_t sz = fs::file_size(entry.path(), entry_ec);
      if (entry_ec) {
        sz = 0u;
      }
      bundles.push_back({entry.path(), sz});
      total_bytes += sz;
    }
  }
  // 文件名以零填充毫秒时间戳+序号前缀排序，字典序即严格时间先后顺序
  std::sort(bundles.begin(), bundles.end(),
            [](const Entry& a, const Entry& b) { return a.path < b.path; });

  std::size_t idx = 0u;
  while (idx < bundles.size()) {
    const std::size_t remain = bundles.size() - idx;
    const bool over_files = (cfg_.max_files > 0u && remain > cfg_.max_files);
    const bool over_bytes =
        (cfg_.max_total_bytes > 0u && total_bytes > cfg_.max_total_bytes && remain > 1u);
    if (!over_files && !over_bytes) {
      break;
    }
    fs::remove(bundles[idx].path, ec);
    fs::path companion_json = bundles[idx].path;
    companion_json.replace_extension(".json");
    fs::remove(companion_json, ec);
    total_bytes = (total_bytes >= bundles[idx].bytes) ? (total_bytes - bundles[idx].bytes) : 0u;
    ++idx;
  }
}

}  // namespace sloc
