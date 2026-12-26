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
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <utility>

#include "cold_start.hpp"
#include "global_retry_budget.hpp"
#include "localizer_core_internal.hpp"
#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/thread_utils.hpp"
#include "scan_slam/governor/pipeline_ops_helper.hpp"

namespace sloc {

namespace {

constexpr double kExternalHypWindowLin = 0.30;
constexpr double kExternalHypWindowAng = 0.20;
constexpr double kExternalHypMinScore = 0.85;
constexpr double kAlternateMinSepM = 0.30;
constexpr int kStableTrackingClearFrames = 3;

}  // namespace

CoreConfig LocalizerPipeline::build_fine_config(const CoreConfig& base) {
  CoreConfig fine = base;
  fine.match_opt.window_lin = 0.10;
  fine.match_opt.window_ang = 0.05;
  fine.match_opt.huber_delta = 0.05;
  fine.match_opt.trim_dist = 0.20;
  fine.match_opt.max_iterations = 30;
  fine.min_inlier_ratio = 0.75;
  return fine;
}

LocalizerPipeline::LocalizerPipeline(PipelineConfig cfg)
    : cfg_(std::move(cfg)), calib_monitor_(cfg_.online_calib) {
  if (cfg_.lock_memory) {
    std::string mlock_err;
    if (lock_process_memory(&mlock_err)) {
      log_message(LogLevel::kInfo, "localizer", "mlockall(MCL_CURRENT|MCL_FUTURE) enabled");
    } else {
      log_message(LogLevel::kWarn, "localizer",
                  "mlockall failed (continuing without memory lock): " + mlock_err);
    }
  }
  effective_filter_cfg_ = cfg_.filter;
  core_ = std::make_unique<LocalizerCore>(cfg_.core);
  core_->set_global_multi_fn([this](const Scan& s) {
    if (cfg_.use_global_search) {
      return run_global_locked(s, active_scan_stamp_s_);
    }
    return GlobalResult{};
  });
  if (cfg_.use_global_search && cfg_.global_async) {
    global_worker_ = std::make_unique<AsyncGlobalWorker>(cfg_.global_worker);
    cold_start_ = std::make_unique<detail::ColdStartRecovery>();
    core_->cold_start_fn_ = [this](const Scan& scan, const Pose2& odom,
                                  const CoreConfig& core) -> detail::ColdStartStep {
      if (!cfg_.use_global_search || !pending_hypotheses_.empty()) {
        cold_start_->reset();
        return {};
      }
      return cold_start_->update(scan, odom, core, active_scan_stamp_s_, field_, *global_worker_,
                                 cfg_.global_worker.max_time_ms, global_timeout_streak_);
    };
  }
  if (cfg_.blackbox.enabled) {
    BlackboxConfig bb_cfg = cfg_.blackbox;
    if (bb_cfg.role.empty()) {
      bb_cfg.role = "localizer";
    }
    blackbox_ = std::make_shared<BlackboxRecorder>(bb_cfg);
    std::ostringstream coss;
    coss << "{\"matcher\":\"" << cfg_.matcher_name << "\",\"min_score\":" << cfg_.core.min_score
         << ",\"min_inlier\":" << cfg_.core.min_inlier_ratio
         << ",\"use_imu\":" << (cfg_.core.use_imu_yaw ? "true" : "false")
         << ",\"use_intensity\":" << (cfg_.core.use_intensity_frontend ? "true" : "false")
         << ",\"odom_timeout_s\":" << cfg_.odom_timeout_s << "}";
    blackbox_->set_config_json(coss.str());
  }
  if (cfg_.enable_resource_governor) {
    cfg_.governor.disk_watch_path =
        resolve_disk_watch_path(cfg_.governor.disk_watch_path, cfg_.blackbox.output_dir);
    governor_ = std::make_unique<gov::ResourceGovernor>(cfg_.governor);
    wire_pipeline_governor(
        *governor_, FaultSource::kLocalizer, governor_shed_level_, latest_scan_stamp_s_, blackbox_,
        recorder_, [this](const FaultEvent& ev, bool trigger_bb) { emit_fault(ev, trigger_bb); });
    governor_->start();
  }
  if (!cfg_.control_socket_path.empty()) {
    std::string ipc_err;
    static_cast<void>(start_control_ipc(cfg_.control_socket_path, ipc_err));
  }
}

LocalizerPipeline::~LocalizerPipeline() {
  if (governor_) {
    governor_->stop();
  }
  stop_control_ipc();
  stop_recording();
  stop_lifelong_worker();
  global_worker_.reset();
  blackbox_.reset();
}

void LocalizerPipeline::push_imu_tilt(double roll_rad, double pitch_rad) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (core_) {
    core_->on_imu_tilt(roll_rad, pitch_rad);
  }
}

void LocalizerPipeline::set_external_anchor(const Pose2& pose, double radius_m,
                                            double score_bonus) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (core_) {
    if (cold_start_) cold_start_->reset();
    core_->set_external_anchor(pose, radius_m, score_bonus);
  }
}

void LocalizerPipeline::clear_external_anchor() {
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (core_) {
    core_->clear_external_anchor();
  }
}

void LocalizerPipeline::set_initial_pose(const Pose2& pose, const Cov3& cov) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (global_worker_) {
    global_worker_->invalidate();
  }
  retry_gate_.reset();
  global_timeout_streak_ = 0;
  calib_monitor_.break_continuity();
  pending_hypotheses_.clear();
  global_alternates_.clear();
  stable_tracking_count_ = 0;
  if (cold_start_) cold_start_->reset();
  core_->set_initial_pose(pose, cov);
}

void LocalizerPipeline::add_hypotheses(const std::vector<Pose2>& poses) {
  if (poses.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lk(state_mtx_);
  stable_tracking_count_ = 0;
  if (cold_start_) cold_start_->reset();
  if (core_->state() == LocState::TRACKING || core_->state() == LocState::DEGRADED) {
    core_->add_hypotheses(poses);
    pending_hypotheses_.clear();
  } else {
    pending_hypotheses_ = poses;
    if (core_->state() == LocState::UNINIT && field_ != nullptr) {
      core_->request_global(true);
    }
  }
}

bool LocalizerPipeline::request_global(bool manual, double trigger_stamp_s) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  const bool ok = core_->request_global(manual);
  if (ok) {
    if (cold_start_) cold_start_->reset();
    stable_tracking_count_ = 0;
    if (global_worker_) {
      global_worker_->invalidate();
    }
    retry_gate_.reset();
    calib_monitor_.break_continuity();
    sync_effective_config_locked();
    last_zone_eval_state_ = core_->state();
    last_zone_manual_global_ = core_->is_manual_global();
    if (blackbox_) {
      double stamp_s = trigger_stamp_s;
      if (active_scan_stamp_s_ > 0.0) {
        stamp_s = active_scan_stamp_s_;
      }
      blackbox_->trigger(stamp_s, BlackboxTrigger::kExternalRequest);
    }
  }
  return ok;
}

void LocalizerPipeline::set_fine_mode(bool on) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  fine_on_ = on;
  sync_effective_config_locked();
}

bool LocalizerPipeline::set_matcher(const std::string& name) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (field_) {
    auto m = make_matcher(name, &field_->grid(), cfg_.ndt_voxel);
    if (!m) {
      return false;
    }
    matcher_ = std::move(m);
    core_->set_matcher(matcher_);
  }
  if (cold_start_) cold_start_->reset();
  cfg_.matcher_name = name;
  return true;
}

void LocalizerPipeline::update_runtime_config(
    const CoreConfig& core_cfg, const ScanFilterConfig& filter_cfg, bool use_global_search,
    double global_retry_cooldown_s, double global_retry_move_m, double odom_timeout_s,
    double pose_persist_interval_s, bool semantic_zones_strict_hash) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (cold_start_) cold_start_->reset();
  cfg_.core = core_cfg;
  cfg_.filter = filter_cfg;
  cfg_.use_global_search = use_global_search;
  cfg_.global_retry_cooldown_s = std::max(0.0, global_retry_cooldown_s);
  cfg_.global_retry_move_m = std::max(0.0, global_retry_move_m);
  cfg_.odom_timeout_s = odom_timeout_s;
  cfg_.pose_persist_interval_s = pose_persist_interval_s;
  cfg_.semantic_zones_strict_hash = semantic_zones_strict_hash;
  sync_effective_config_locked();
}

void LocalizerPipeline::update_global_worker(const GlobalWorkerConfig& wcfg) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  cfg_.global_worker = wcfg;
  global_timeout_streak_ = 0;
  if (global_worker_) {
    global_worker_->update_config(wcfg);
  }
}

void LocalizerPipeline::set_online_calib_config(const OnlineCalibConfig& cfg) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  cfg_.online_calib = cfg;
  calib_monitor_.set_config(cfg);
}

void LocalizerPipeline::reset_online_calib() {
  std::lock_guard<std::mutex> lk(state_mtx_);
  calib_monitor_.reset();
}

void LocalizerPipeline::push_odom(double stamp_s, const Pose2& odom_pose, double vx, double vy,
                                  double wz) {
  double iy = 0.0;
  bool ist = false;
  std::shared_ptr<BlackboxRecorder> bb;
  if (recorder_.is_recording()) {
    recorder_.record_odom(stamp_s, odom_pose, vx, vy, wz);
  }
  {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    odom_sync_.push(stamp_s, odom_pose, vx, vy, wz);
    odom_ever_received_ = true;
    iy = imu_yaw_;
    ist = imu_started_;
    bb = blackbox_;
  }
  if (bb) {
    bb->record_odom(stamp_s, odom_pose, iy, ist, vx, vy, wz);
  }
}

bool LocalizerPipeline::push_imu_gyro(double stamp_s, double wz, double max_dt_s,
                                      double* rejected_dt_out) {
  recorder_.record_imu(stamp_s, wz);
  if (!std::isfinite(stamp_s) || !std::isfinite(wz)) {
    emit_fault(make_fault(0.0, FaultSource::kLocalizer, FaultSeverity::kError,
                          FaultCode::kImuNonFinite, 0.0, 0.0, "non-finite IMU stamp or wz"));
    return true;
  }
  if (blackbox_) {
    blackbox_->record_imu(stamp_s, wz);
  }
  double dt = 0.0;
  bool dt_rejected = false;
  {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    dt_rejected = !gyro_history_.push(stamp_s, wz, max_dt_s, dt);
    if (!dt_rejected) {
      imu_yaw_ += 0.5 * (last_imu_wz_ + wz) * dt;
    } else if (rejected_dt_out != nullptr) {
      *rejected_dt_out = dt;
    }
    if (!dt_rejected || dt > 0.0) {
      last_imu_wz_ = wz;
      imu_started_ = true;
    }
  }
  if (dt_rejected) {
    emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                          FaultCode::kImuDtRejected, dt, max_dt_s, "IMU dt out of valid range"));
    return false;
  }
  return true;
}

bool LocalizerPipeline::lookup_odom(double stamp_s, Pose2& out, double timeout_s, bool& stale,
                                    double& stale_age_s) const {
  std::lock_guard<std::mutex> slk(sensor_mtx_);
  return odom_sync_.lookup(stamp_s, out, timeout_s, stale, stale_age_s);
}

void LocalizerPipeline::estimate_twist(double stamp_s, double max_imu_dt_s, double& vx, double& vy,
                                       double& wz) const {
  bool use_imu = false;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    use_imu = cfg_.core.use_imu_yaw && (!core_ || !core_->imu_scale_anomaly_detected());
  }
  std::lock_guard<std::mutex> slk(sensor_mtx_);
  const double query_s = stamp_s > 0.0 ? stamp_s : odom_sync_.latest_stamp();
  odom_sync_.estimate_twist(query_s, vx, vy, wz);
  if (use_imu) {
    gyro_history_.rateAt(query_s, max_imu_dt_s, wz);
  }
}

CoreOutput LocalizerPipeline::process_scan(double stamp_s, const Scan& scan,
                                           const std::vector<double>& rel_times_s) {
  Scan active_scan = scan;
  if (rel_times_s.size() == scan.points.size() && !rel_times_s.empty()) {
    double vx = 0.0;
    double vy = 0.0;
    double wz = 0.0;
    {
      std::lock_guard<std::mutex> slk(sensor_mtx_);
      odom_sync_.estimate_twist(stamp_s, vx, vy, wz);
    }
    active_scan = deskew_scan(active_scan, rel_times_s, vx, vy, wz);
  }

  Pose2 odom_at_scan{};
  bool odom_stale = false;
  double stale_age_s = 0.0;
  bool have_odom = false;
  bool found = false;
  bool ever_odom = false;
  {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    found = odom_sync_.lookup(stamp_s, odom_at_scan, cfg_.odom_timeout_s, odom_stale, stale_age_s);
    ever_odom = odom_ever_received_;
    have_odom = found && !odom_stale;
  }
  if (odom_stale) {
    emit_fault(
        make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn, FaultCode::kOdomStale,
                   stale_age_s, cfg_.odom_timeout_s, "odom lookup stale"),
        true);
  } else if (!found && ever_odom) {
    emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                          FaultCode::kOdomUnavailable, 0.0, 0.0, "odom unavailable at scan stamp"));
  }
  return process_scan_with_odom(stamp_s, active_scan, have_odom, odom_at_scan, false, nullptr);
}

namespace {
Scan fuse_stacked_scans(const Pose2& cur_odom, const std::deque<std::pair<Pose2, Scan>>& entries) {
  if (entries.size() <= 1u) {
    return entries.empty() ? Scan{} : entries.back().second;
  }
  // 以当前帧各束为锚点，仅融合历史帧中落在同一物理表面（距离 <= 0.12 m）的近邻观测，
  // 杜绝墙角/遮挡边界跨深度平均产生悬空鬼影，同时保持束数与顺序不变。
  const Scan& cur = entries.back().second;
  if (cur.points.empty()) {
    return cur;
  }
  constexpr int kBins = 720;
  constexpr double kInvBin = static_cast<double>(kBins) / (2.0 * M_PI);
  constexpr double kGate2 = 0.08 * 0.08;

  std::vector<Vec2> sum_pts = cur.points;
  std::vector<int> cnt(cur.points.size(), 1);
  const bool has_int = cur.hasIntensities();
  std::vector<double> sum_int(cur.points.size(), 0.0);
  if (has_int) {
    for (std::size_t i = 0; i < cur.points.size(); ++i) {
      sum_int[i] = static_cast<double>(cur.intensities[i]);
    }
  }

  // 建立当前帧极角桶索引（每桶 1°）
  std::vector<std::vector<std::size_t>> bin_anchors(static_cast<std::size_t>(kBins));
  for (std::size_t i = 0; i < cur.points.size(); ++i) {
    double ang = std::atan2(cur.points[i].y(), cur.points[i].x()) + M_PI;
    if (ang >= 2.0 * M_PI) {
      ang -= 2.0 * M_PI;
    }
    const int b = std::clamp(static_cast<int>(ang * kInvBin), 0, kBins - 1);
    bin_anchors[static_cast<std::size_t>(b)].push_back(i);
  }

  const Pose2 inv_cur = cur_odom.inverse();
  for (std::size_t ei = 0; ei + 1u < entries.size(); ++ei) {
    const Pose2 rel = inv_cur * entries[ei].first;
    const double c = std::cos(rel.theta);
    const double s_ang = std::sin(rel.theta);
    const Scan& hist = entries[ei].second;
    const bool hist_int = has_int && hist.hasIntensities();
    for (std::size_t j = 0; j < hist.points.size(); ++j) {
      const Vec2 hp(rel.x + c * hist.points[j].x() - s_ang * hist.points[j].y(),
                    rel.y + s_ang * hist.points[j].x() + c * hist.points[j].y());
      double ang = std::atan2(hp.y(), hp.x()) + M_PI;
      if (ang >= 2.0 * M_PI) {
        ang -= 2.0 * M_PI;
      }
      const int b0 = std::clamp(static_cast<int>(ang * kInvBin), 0, kBins - 1);
      int best_idx = -1;
      double best_d2 = kGate2;
      for (int db = -1; db <= 1; ++db) {
        const int b = (b0 + db + kBins) % kBins;
        for (const std::size_t ai : bin_anchors[static_cast<std::size_t>(b)]) {
          const double d2 = (cur.points[ai] - hp).squaredNorm();
          if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = static_cast<int>(ai);
          }
        }
      }
      if (best_idx >= 0) {
        const auto bi = static_cast<std::size_t>(best_idx);
        sum_pts[bi] += hp;
        if (hist_int) {
          sum_int[bi] += static_cast<double>(hist.intensities[j]);
        }
        ++cnt[bi];
      }
    }
  }

  Scan out = cur;
  for (std::size_t i = 0; i < out.points.size(); ++i) {
    const double inv_n = 1.0 / static_cast<double>(cnt[i]);
    out.points[i] = sum_pts[i] * inv_n;
    if (has_int) {
      out.intensities[i] = static_cast<float>(sum_int[i] * inv_n);
    }
  }
  return out;
}
}  // namespace

CoreOutput LocalizerPipeline::process_scan_with_odom(double stamp_s, const Scan& scan,
                                                     bool have_odom, const Pose2& odom_at_scan,
                                                     bool prefiltered_base_scan,
                                                     double* scan_ms_out) {
  const ScopedThreadName scoped_name("sloc_match");
  std::string rt_err;
  const ScopedRealtimePriority scoped_rt(cfg_.rt_sched_fifo_priority, &rt_err);
  if (cfg_.rt_sched_fifo_priority > 0 &&
      !rt_fifo_logged_.exchange(true, std::memory_order_acq_rel)) {
    if (scoped_rt.active()) {
      log_message(LogLevel::kInfo, "localizer",
                  "sloc_match scoped SCHED_FIFO enabled (priority=" +
                      std::to_string(cfg_.rt_sched_fifo_priority) + ")");
    } else {
      log_message(LogLevel::kWarn, "localizer",
                  "sloc_match scoped SCHED_FIFO failed (falling back to CFS): " + rt_err);
    }
  }
  Scan active_scan = scan;
  CoreOutput out;
  bool should_persist = false;
  LifelongBuildJob pending_lifelong_job;
  bool has_lifelong_job = false;
  std::string persist_path;
  std::string persist_hash;
  Pose2 persist_pose{};
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    if (!field_) {
      emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                            FaultCode::kLocNoMap, 0.0, 0.0, "scan received before map loaded"));
      return out;
    }
    if (last_scan_stamp_s_ > -1e17) {
      if (stamp_s < last_scan_stamp_s_) {
        emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                              FaultCode::kTimestampRollback, stamp_s, last_scan_stamp_s_,
                              "scan timestamp rolled back"),
                   false, BlackboxTrigger::kNone, false);
      } else if (governor_) {
        governor_->report_scan_dt_ms((stamp_s - last_scan_stamp_s_) * 1000.0);
      }
    }
    const double previous_scan = last_scan_stamp_s_;
    // Use the same discontinuity bound as cold-start view collection.
    // A paused sensor otherwise costs only one frame of reference age.
    if (!(stamp_s > previous_scan && stamp_s - previous_scan <= 1.0)) {
      core_->reset_local_recovery();
    }
    last_scan_stamp_s_ = stamp_s;
    latest_scan_stamp_s_.store(stamp_s, std::memory_order_release);
    if (scan.points.empty()) {
      emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                            FaultCode::kEmptyOrInvalidScan, 0.0, 0.0, "empty input scan"),
                 true);
    }
    active_scan_stamp_s_ = stamp_s;
    have_odom = have_odom && detail::is_finite_pose(odom_at_scan);
    if (have_odom) {
      core_->on_odom(odom_at_scan);
    } else {
      if (cold_start_) cold_start_->reset();
      core_->on_odom_unavailable();
    }
    {
      std::lock_guard<std::mutex> slk(sensor_mtx_);
      const auto delta = previous_scan > -1e17
                             ? gyro_history_.integrate(previous_scan, stamp_s, true)
                             : GyroHistory::Integral{};
      if (delta.dt > 1e-6) {
        core_->on_imu_gyro(delta.yaw / delta.dt, delta.dt);
      }
    }
    if (zone_map_) {
      Pose2 pose_pred = core_->pose();
      if (have_odom) {
        pose_pred = core_->map_to_odom() * odom_at_scan;
      }
      const LocState cur_state = core_->state();
      const bool cur_manual = core_->is_manual_global();
      const auto cov = core_->last_cov();
      const double pos_sigma = std::sqrt(std::max(0.0, std::max(cov(0, 0), cov(1, 1))));
      const ZoneMask new_mask = zone_map_->evaluate_robot_zones(pose_pred, active_zone_mask_);
      if (new_mask != active_zone_mask_ || cur_state != last_zone_eval_state_ ||
          cur_manual != last_zone_manual_global_) {
        const bool mask_changed = (new_mask != active_zone_mask_);
        active_zone_mask_ = new_mask;
        last_zone_eval_state_ = cur_state;
        last_zone_manual_global_ = cur_manual;
        if (mask_changed) {
          active_zones_str_ = zone_map_->format_active_names(active_zone_mask_);
          if (blackbox_) {
            blackbox_->set_active_zones(active_zones_str_);
          }
        }
        sync_effective_config_locked();
      }
      if (prefiltered_base_scan) {
        if (effective_filter_cfg_.range_max > 0.0 ||
            effective_filter_cfg_.outlier_radius != cfg_.filter.outlier_radius ||
            effective_filter_cfg_.jump_edge_thresh_m != cfg_.filter.jump_edge_thresh_m ||
            effective_filter_cfg_.max_grazing_angle_deg != cfg_.filter.max_grazing_angle_deg) {
          active_scan = filter_scan(active_scan, effective_filter_cfg_);
        }
      }
      if (zone_map_->has_scan_mask_zones()) {
        active_scan = zone_map_->apply_scan_mask(active_scan, pose_pred, cur_state, pos_sigma);
      }
    }
    if (!prefiltered_base_scan && effective_filter_cfg_.active()) {
      active_scan = filter_scan(active_scan, effective_filter_cfg_);
    }

    last_scan_ = active_scan;
    has_last_scan_ = !last_scan_.points.empty();

    const auto t_scan0 = std::chrono::steady_clock::now();
    const ThreadCpuTimer match_cpu;
    const int eff_stack =
        std::clamp(zone_map_ ? active_stack_frames_ : cfg_.scan_stack_frames, 1, 8);
    if (eff_stack > 1 && have_odom) {
      bool low_speed = true;
      if (!scan_stack_buf_.empty()) {
        const auto& prev = scan_stack_buf_.back();
        const double dt = stamp_s - prev.stamp_s;
        if (dt > 1e-3 && dt < 2.0) {
          const Pose2 d = prev.odom.inverse() * odom_at_scan;
          const double lin_v = std::hypot(d.x, d.y) / dt;
          const double ang_v = std::abs(d.theta) / dt;
          if (lin_v > cfg_.scan_stack_max_speed_mps || ang_v > cfg_.scan_stack_max_yaw_rate_rps) {
            low_speed = false;
          }
        } else if (dt <= 0.0 || dt >= 2.0) {
          low_speed = false;
        }
      }
      if (!low_speed) {
        scan_stack_buf_.clear();
      }
      scan_stack_buf_.push_back({stamp_s, odom_at_scan, active_scan});
      while (static_cast<int>(scan_stack_buf_.size()) > eff_stack) {
        scan_stack_buf_.pop_front();
      }
      if (scan_stack_buf_.size() >= 2u) {
        std::deque<std::pair<Pose2, Scan>> pairs;
        for (const auto& e : scan_stack_buf_) {
          pairs.emplace_back(e.odom, e.scan);
        }
        active_scan = fuse_stacked_scans(odom_at_scan, pairs);
      }
    } else if (!scan_stack_buf_.empty()) {
      scan_stack_buf_.clear();
    }
    if (recorder_.is_recording()) {
      recorder_.record_scan(stamp_s, have_odom ? odom_at_scan : Pose2{}, scan, have_odom);
    }
    if (cfg_.enable_active_shedding && governor_shed_level_.load(std::memory_order_acquire) >= 2 &&
        !fine_on_ && active_scan.points.size() > 180u) {
      Scan shed_scan;
      const std::size_t npts = active_scan.points.size();
      const bool has_int = active_scan.hasIntensities();
      shed_scan.points.reserve((npts + 1u) / 2u);
      if (has_int) {
        shed_scan.intensities.reserve((npts + 1u) / 2u);
      }
      for (std::size_t i = 0; i < npts; i += 2u) {
        shed_scan.points.push_back(active_scan.points[i]);
        if (has_int) {
          shed_scan.intensities.push_back(active_scan.intensities[i]);
        }
        if (active_scan.origins.size() == npts) {
          shed_scan.origins.push_back(active_scan.origins[i]);
        }
        if (active_scan.sensor_ids.size() == npts) {
          shed_scan.sensor_ids.push_back(active_scan.sensor_ids[i]);
        }
      }
      out = core_->on_scan(shed_scan);
    } else {
      out = core_->on_scan(active_scan);
    }
    last_match_cpu_ms_ = match_cpu.elapsed_ms();
    apply_ready_lifelong_patch_locked();
    if (atlas_) {
      if (auto patch = core_->take_completed_session_patch()) {
        has_lifelong_job =
            prepare_lifelong_patch_locked(std::move(patch), pending_lifelong_job);
      }
    }
    const double scan_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_scan0)
            .count();
    if (scan_ms_out != nullptr) {
      *scan_ms_out = scan_ms;
    }
    finalize_scan_telemetry_locked(stamp_s, have_odom, odom_at_scan, active_scan, out,
                                   should_persist, persist_path, persist_hash, persist_pose);
  }
  if (has_lifelong_job) {
    enqueue_lifelong_job(std::move(pending_lifelong_job));
  }
  if (should_persist) {
    if (!save_persisted_pose(persist_path, persist_hash, persist_pose, stamp_s)) {
      emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                            FaultCode::kLocPosePersistSaveFailed, 0.0, 0.0,
                            "save_persisted_pose failed: " + persist_path));
    }
  }
  return out;
}

void LocalizerPipeline::finalize_scan_telemetry_locked(
    double stamp_s, bool have_odom, const Pose2& odom_at_scan, const Scan& active_scan,
    const CoreOutput& out, bool& should_persist, std::string& persist_path,
    std::string& persist_hash, Pose2& persist_pose) {
  if (recorder_.is_recording()) {
    RecordedLocalizerResult lres{};
    lres.stamp_s = stamp_s;
    lres.pose = out.pose;
    lres.map_to_odom = core_->map_to_odom();
    lres.score = static_cast<float>(out.score);
    lres.inlier_ratio = static_cast<float>(out.inlier_ratio);
    lres.raw_score = static_cast<float>(out.diag.raw_score);
    lres.raw_inlier = static_cast<float>(out.diag.raw_inlier);
    lres.wall_visibility = static_cast<float>(out.diag.wall_visibility);
    lres.frontier_visibility = static_cast<float>(out.diag.frontier_visibility);
    lres.short_ratio = static_cast<float>(out.diag.short_ratio);
    lres.frontier_ratio = static_cast<float>(out.diag.frontier_ratio);
    lres.mahal_dist = static_cast<float>(out.diag.mahal_dist);
    lres.match_cpu_ms = static_cast<float>(last_match_cpu_ms_);
    lres.gyro_bias = static_cast<float>(core_->gyro_bias());
    lres.reject_streak = out.reject_streak;
    lres.reject_flags = out.diag.reject_flags;
    lres.state = static_cast<std::uint8_t>(out.state);
    lres.accepted = out.accepted;
    lres.fine_on = fine_on_;
    lres.odom_jump = out.diag.odom_jump;
    lres.kidnap_triggered = out.diag.kidnap_triggered;
    lres.ekf_solve_failed = out.diag.ekf_solve_failed;
    lres.ekf_update_clamped = out.diag.ekf_update_clamped;
    lres.gyro_bias_saturated = out.diag.gyro_bias_saturated;
    lres.global_timeout_lost = out.diag.global_timeout_lost;
    recorder_.record_localizer_result(lres);
    if (last_sys_stat_stamp_s_ < -1e17 || (stamp_s - last_sys_stat_stamp_s_) >= 1.0) {
      last_sys_stat_stamp_s_ = stamp_s;
      RecordedSysStat st{};
      st.stamp_s = stamp_s;
      st.rss_mb = read_process_rss_mb();
      st.match_cpu_ms = static_cast<float>(last_match_cpu_ms_);
      st.worker_cpu_ms = static_cast<float>(global_worker_ ? global_worker_->last_cpu_ms() : 0.0);
      st.queue_depth = static_cast<std::uint32_t>(recorder_.queue_depth());
      st.recorder_dropped = recorder_.dropped_records();
      st.worker_dropped = global_worker_ ? global_worker_->dropped_count() : 0u;
      st.total_faults = total_faults();
      if (governor_) {
        populate_sys_stat_from_governor(governor_->last_status(), st);
      }
      recorder_.record_sys_stat(st);
    }
  }
  if (out.state == LocState::TRACKING && out.accepted) {
    if (out.diag.local_recovery && global_worker_) {
      global_worker_->invalidate();
    }
    if (cold_start_) cold_start_->reset();
    retry_gate_.reset();
  }
  calib_monitor_.update(out.pose, odom_at_scan,
                        have_odom && out.state == LocState::TRACKING && out.accepted, out.score,
                        out.inlier_ratio);
  const auto cstat = calib_monitor_.status();
  if (cstat.alarm != last_calib_alarm_) {
    if (cstat.alarm == CalibAlarm::kOdomScaleDrift || cstat.alarm == CalibAlarm::kBoth) {
      emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                            FaultCode::kCalibOdomScaleDrift, cstat.odom_linear_scale,
                            cstat.odom_angular_scale, "online calib alarm: odom scale drift"),
                 true);
    }
    if (cstat.alarm == CalibAlarm::kExtrinsicLoosened || cstat.alarm == CalibAlarm::kBoth) {
      emit_fault(
          make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                     FaultCode::kCalibExtrinsicLoosened,
                     std::hypot(cstat.extrinsic_dx_m, cstat.extrinsic_dy_m),
                     cstat.extrinsic_dyaw_rad, "online calib alarm: lidar extrinsic loosened"),
          true);
    }
    last_calib_alarm_ = cstat.alarm;
  }
  if (global_worker_) {
    const std::uint64_t wd = global_worker_->dropped_count();
    if (wd > last_worker_dropped_) {
      emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                            FaultCode::kLocGlobalWorkerDropped,
                            static_cast<double>(wd - last_worker_dropped_), static_cast<double>(wd),
                            "async global worker dropped request"));
      last_worker_dropped_ = wd;
    }
  }
  {
    const std::uint64_t rd = recorder_.dropped_records();
    if (rd > last_recorder_dropped_) {
      emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                            FaultCode::kRecorderDropped,
                            static_cast<double>(rd - last_recorder_dropped_),
                            static_cast<double>(rd), "slocds recorder queue full dropped records"));
      last_recorder_dropped_ = rd;
    }
    const std::uint64_t rw = recorder_.write_errors();
    if (rw > last_recorder_write_errors_) {
      emit_fault(make_fault(stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                            FaultCode::kRecorderWriteFailed,
                            static_cast<double>(rw - last_recorder_write_errors_),
                            static_cast<double>(rw), "slocds recorder write error"));
      last_recorder_write_errors_ = rw;
    }
  }
  record_core_output_faults(stamp_s, out, last_reported_state_);
  last_reported_state_ = out.state;
  if (blackbox_) {
    const bool recovering = out.state == LocState::GLOBAL || out.state == LocState::LOST;
    if (recovering && (!global_capture_active_ || stamp_s < last_global_checkpoint_s_ ||
                       stamp_s - last_global_checkpoint_s_ >= 20.0)) {
      blackbox_->checkpoint_global(stamp_s, true);
      global_capture_active_ = true;
      last_global_checkpoint_s_ = stamp_s;
    }
    blackbox_->record_scan(stamp_s, active_scan, out);
    if (!recovering && global_capture_active_) {
      blackbox_->checkpoint_global(stamp_s, false);
      global_capture_active_ = false;
    }
  }
  if (out.state == LocState::TRACKING && out.accepted && out.reject_streak == 0) {
    ++stable_tracking_count_;
    if (stable_tracking_count_ >= kStableTrackingClearFrames) {
      global_timeout_streak_ = 0;
      if (!pending_hypotheses_.empty() || !global_alternates_.empty()) {
        pending_hypotheses_.clear();
        global_alternates_.clear();
      }
    }
    if (!cfg_.pose_persist_path.empty() && out.score >= 0.65 &&
        (stamp_s < last_pose_persist_s_ ||
         (stamp_s - last_pose_persist_s_) >= cfg_.pose_persist_interval_s)) {
      should_persist = true;
      persist_path = cfg_.pose_persist_path;
      persist_hash = field_->map_hash();
      persist_pose = out.pose;
      last_pose_persist_s_ = stamp_s;
    }
  } else {
    stable_tracking_count_ = 0;
  }
}

bool LocalizerPipeline::nomotion_update(double stamp_s, CoreOutput& out, double* scan_ms_out,
                                        double max_scan_age_s) {
  const ScopedThreadName scoped_name("sloc_match");
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (!field_ || !has_last_scan_ || !std::isfinite(stamp_s)) {
    return false;
  }
  if (last_scan_stamp_s_ > -1e17) {
    const double scan_age_s = stamp_s - last_scan_stamp_s_;
    if (!std::isfinite(scan_age_s) || scan_age_s < 0.0 ||
        (max_scan_age_s > 0.0 && scan_age_s > max_scan_age_s)) {
      return false;
    }
  }
  active_scan_stamp_s_ = stamp_s;
  const auto t_scan0 = std::chrono::steady_clock::now();
  const ThreadCpuTimer match_cpu;
  // A cached scan is not a fresh independent reference.
  core_->reset_local_recovery();
  out = core_->on_scan(last_scan_);
  core_->reset_local_recovery();
  last_match_cpu_ms_ = match_cpu.elapsed_ms();
  const double scan_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_scan0).count();
  if (scan_ms_out != nullptr) {
    *scan_ms_out = scan_ms;
  }
  if (out.state == LocState::TRACKING && out.accepted) {
    if (out.diag.local_recovery && global_worker_) {
      global_worker_->invalidate();
    }
    if (cold_start_) cold_start_->reset();
    retry_gate_.reset();
    if (last_reported_state_ == LocState::GLOBAL || last_reported_state_ == LocState::LOST ||
        last_reported_state_ == LocState::UNINIT) {
      global_timeout_streak_ = 0;
      global_alternates_.clear();
      pending_hypotheses_.clear();
    }
    if (blackbox_ && global_capture_active_) {
      blackbox_->checkpoint_global(stamp_s, false);
      global_capture_active_ = false;
    }
    if (out.reject_streak == 0) {
      ++stable_tracking_count_;
      apply_ready_lifelong_patch_locked();
    } else {
      stable_tracking_count_ = 0;
    }
  } else {
    stable_tracking_count_ = 0;
  }
  record_core_output_faults(stamp_s, out, last_reported_state_);
  last_reported_state_ = out.state;
  if (blackbox_) {
    blackbox_->record_scan(stamp_s, last_scan_, out);
  }
  return true;
}

GlobalResult LocalizerPipeline::run_global_locked(const Scan& scan, double cur_stamp_s) {
  GlobalResult out;
  if (!field_ || !matcher_) {
    return out;
  }

  if (!pending_hypotheses_.empty()) {
    MatchOptions vo = cfg_.core.match_opt;
    vo.window_lin = kExternalHypWindowLin;
    vo.window_ang = kExternalHypWindowAng;
    struct ExtCand {
      double score;
      Pose2 pose;
    };
    std::vector<ExtCand> verified;
    for (const auto& h : pending_hypotheses_) {
      const auto r = matcher_->match(*field_, h, scan, vo);
      if (r.valid && std::isfinite(r.score)) {
        double vis = 1.0;
        if (cfg_.core.use_visibility_check && scan.points.size() >= 16u) {
          vis = beam_visibility_consistency(*field_, r.pose, scan, true);
        }
        const double eff_s = r.score * vis;
        if (eff_s >= cfg_.core.hyp_min_score) {
          verified.push_back({eff_s, r.pose});
        }
      }
    }
    pending_hypotheses_.clear();
    std::sort(verified.begin(), verified.end(),
              [](const ExtCand& a, const ExtCand& b) { return a.score > b.score; });
    if (!verified.empty() && verified[0].score >= kExternalHypMinScore) {
      out.valid = true;
      out.pose = verified[0].pose;
      out.score = verified[0].score;
      global_alternates_.clear();
      for (std::size_t i = 1; i < verified.size(); ++i) {
        out.alternates.push_back(verified[i].pose);
        if (std::hypot(verified[i].pose.x - out.pose.x, verified[i].pose.y - out.pose.y) >
            kAlternateMinSepM) {
          global_alternates_.push_back(verified[i].pose);
        }
      }
      return out;
    }
  }

  GlobalResult g;
  if (cfg_.global_async && global_worker_) {
    GlobalWorkerResult wres;
    if (global_worker_->poll_normal_result(wres)) {
      const bool extended = wres.request_id == stationary_request_id_;
      const auto delta = cold_start_->request_delta(cur_stamp_s);
      if (extended && !delta) {
        retry_gate_.reset();
        return out;
      }
      global_timeout_streak_ =
          detail::timeout_streak_after_result(global_timeout_streak_, wres.result);
      if (wres.result.timed_out) {
        const bool stationary = cold_start_->stationary_since(wres.stamp_s, cur_stamp_s);
        // During braking only retain the CPU estimate. A larger budget
        // cannot be used until a fresh quiet interval has been observed.
        if (stationary || cold_start_->settling(cur_stamp_s))
          cold_start_->note_timeout(wres, cfg_.global_worker.max_time_ms);
        if (stationary && global_timeout_streak_ == 1) retry_gate_.reset();
      }
      const double next_budget_ms = cold_start_->single_frame_budget(
          cur_stamp_s, effective_global_budget_ms_locked()).value_or(0.);
      if (wres.result.valid) {
        g = std::move(wres.result);
        g.request_id = wres.request_id;
        Pose2 odom_delta{};
        bool has_delta = false;
        if (extended) {
          odom_delta = *delta;
          has_delta = true;
        } else {
          std::lock_guard<std::mutex> slk(sensor_mtx_);
          has_delta = odom_sync_.compute_delta(wres.stamp_s, cur_stamp_s, odom_delta);
        }
        const Pose2 raw_pose = g.pose;
        if (has_delta) {
          OdomSyncBuffer::extrapolate_global_result(g, odom_delta);
        }
        std::ostringstream result_log;
        result_log << "id=" << wres.request_id
                   << " source=" << (g.source.empty() ? "unknown" : g.source)
                   << " timed_out=" << g.timed_out << " expanded=" << g.expanded_nodes
                   << " raw_score=" << g.score << " raw_pose=" << raw_pose.x << "," << raw_pose.y
                   << "," << raw_pose.theta << " odom_ok=" << has_delta
                   << " odom_delta=" << odom_delta.x << "," << odom_delta.y << ","
                   << odom_delta.theta << " pose=" << g.pose.x << "," << g.pose.y << ","
                   << g.pose.theta << " alternates=" << g.alternates.size()
                   << " age_s=" << cur_stamp_s - wres.stamp_s
                   << " timeout_streak=" << global_timeout_streak_
                   << " next_budget_ms=" << next_budget_ms;
        log_message(LogLevel::kInfo, "GLOBAL_RESULT", result_log.str());
      } else {
        if (wres.result.timed_out) {
          emit_fault(make_fault(cur_stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                FaultCode::kLocGlobalSearchTimeout, wres.elapsed_ms,
                                static_cast<double>(global_timeout_streak_),
                                "async global search timed out"),
                     true);
        }
        emit_fault(make_fault(cur_stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                              FaultCode::kLocGlobalSearchFailed, wres.elapsed_ms,
                              static_cast<double>(wres.result.expanded_nodes),
                              "async global search returned invalid result"),
                   true);
        if (cur_stamp_s < last_global_fail_log_s_ ||
            (cur_stamp_s - last_global_fail_log_s_) >= 1.0) {
          last_global_fail_log_s_ = cur_stamp_s;
          log_message(LogLevel::kWarn, "LocalizerPipeline",
                      "async global search returned invalid result (elapsed_ms=" +
                          std::to_string(wres.elapsed_ms) +
                          ", timed_out=" + std::string(wres.result.timed_out ? "true" : "false") +
                          ", expanded=" + std::to_string(wres.result.expanded_nodes) +
                          ", timeout_streak=" + std::to_string(global_timeout_streak_) +
                          ", next_budget_ms=" + std::to_string(next_budget_ms) + ")");
        }
      }
    }
    if (!g.valid) {
      Pose2 cur_odom{};
      bool has_cur = false;
      {
        std::lock_guard<std::mutex> slk(sensor_mtx_);
        has_cur = odom_sync_.latest_pose(cur_odom);
      }
      const auto budget =
          cold_start_->single_frame_budget(cur_stamp_s, effective_global_budget_ms_locked());
      if (budget && retry_gate_.should_submit(cur_stamp_s, has_cur, cur_odom,
                                              global_worker_->is_busy(),
                                              cfg_.global_retry_cooldown_s,
                                              cfg_.global_retry_move_m)) {
        // A stationary retry has already exhausted its first search. The
        // BEV anchors also require a full-map check, even without contention.
        const bool stationary_retry = cold_start_->stationary(cur_stamp_s) &&
                                      cfg_.global_worker.max_time_ms > 0. &&
                                      *budget > cfg_.global_worker.max_time_ms;
        const auto id = global_worker_->submit(cur_stamp_s, field_, scan, *budget, atlas_, {},
                                               stationary_retry);
        if (*budget > effective_global_budget_ms_locked()) {
          stationary_request_id_ = id;
          cold_start_->mark_stationary_request();
        }
        retry_gate_.mark_submitted(cur_stamp_s, has_cur, cur_odom);
      }
      return out;
    }
  } else {
    const ThreadCpuTimer global_cpu;
    const double budget_ms = effective_global_budget_ms_locked();
    if (atlas_ && !atlas_->empty() && cfg_.global_worker.enable_bev_recall &&
        cfg_.global_worker.enable_atlas_bev_single_scan) {
      g = try_atlas_bev_relocalize(*atlas_, *field_, scan, std::min(80.0, budget_ms),
                                   cfg_.global_worker.bev_top_k);
    }
    if (!g.valid) {
      const double ang_step = compute_adaptive_ang_step(*field_, scan);
      g = global_correlative(*field_, scan, std::max(1, cfg_.global_worker.beams_subsample),
                             ang_step, 8, budget_ms);
    }
    last_sync_global_cpu_ms_ = global_cpu.elapsed_ms();
    global_timeout_streak_ = detail::timeout_streak_after_result(global_timeout_streak_, g);
    if (g.timed_out) {
      emit_fault(
          make_fault(cur_stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
                     FaultCode::kLocGlobalSearchTimeout, last_sync_global_cpu_ms_,
                     static_cast<double>(global_timeout_streak_), "sync global search timed out"),
          true);
    }
    if (!g.valid) {
      emit_fault(make_fault(cur_stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
                            FaultCode::kLocGlobalSearchFailed, last_sync_global_cpu_ms_,
                            static_cast<double>(g.expanded_nodes),
                            "sync global search returned invalid result"),
                 true);
    }
  }
  if (!g.valid) {
    return out;
  }

  global_alternates_.clear();
  for (const auto& a : g.alternates) {
    const double d = std::hypot(a.x - g.pose.x, a.y - g.pose.y);
    if (d > kAlternateMinSepM) {
      global_alternates_.push_back(a);
    }
  }
  return g;
}

double LocalizerPipeline::effective_global_budget_ms_locked() const {
  const bool require_complete = cfg_.global_async && !core_->first_fix_ && core_->has_odom_ &&
                                core_->cfg_.use_visibility_check && !core_->has_external_anchor_;
  return detail::retry_budget_ms(cfg_.global_worker.max_time_ms, global_timeout_streak_,
                                 require_complete);
}

void LocalizerPipeline::sync_effective_config_locked() {
  CoreConfig eff_core = cfg_.core;
  ScanFilterConfig eff_filter = cfg_.filter;
  active_stack_frames_ = cfg_.scan_stack_frames;
  if (zone_map_ && active_zone_mask_.any()) {
    const auto cov = core_->last_cov();
    const double pos_sigma = std::sqrt(std::max(0.0, std::max(cov(0, 0), cov(1, 1))));
    zone_map_->apply_policy(active_zone_mask_, core_->state(), core_->is_manual_global(), pos_sigma,
                            eff_core, eff_filter);
  }
  if (fine_on_) {
    eff_core = build_fine_config(eff_core);
  }
  effective_filter_cfg_ = eff_filter;
  core_->set_options(eff_core);
  if (field_ && !zone_patches_.empty()) {
    std::string target_patch_id;
    std::shared_ptr<const MapField> target_patch_field;
    int best_prio = -1000000;
    const bool allow_patch = (core_->state() == LocState::TRACKING);
    if (allow_patch && zone_map_ && active_zone_mask_.any()) {
      const auto& zs = zone_map_->zones();
      for (std::size_t i = 0; i < zs.size() && i < kMaxSemanticZones; ++i) {
        if (!active_zone_mask_.test(i) || zs[i].scope != ZoneScope::kRobotPose) {
          continue;
        }
        auto it = zone_patches_.find(zs[i].id);
        if (it == zone_patches_.end()) {
          it = zone_patches_.find(zs[i].name);
        }
        if (it != zone_patches_.end() && zs[i].priority >= best_prio) {
          best_prio = zs[i].priority;
          target_patch_id = it->first;
          target_patch_field = it->second;
        }
      }
    }
    if (target_patch_field) {
      if (active_patch_zone_ != target_patch_id) {
        active_patch_zone_ = target_patch_id;
        core_->hot_swap_lifelong_map(nullptr, target_patch_field);
      }
    } else if (!active_patch_zone_.empty()) {
      active_patch_zone_.clear();
      core_->hot_swap_lifelong_map(nullptr, field_);
    }
  }
}

bool LocalizerPipeline::has_map() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return field_ != nullptr;
}

bool LocalizerPipeline::has_submap_atlas() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return atlas_ != nullptr;
}

std::uint64_t LocalizerPipeline::map_epoch() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return map_epoch_;
}

bool LocalizerPipeline::fine_mode() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return fine_on_;
}

LocState LocalizerPipeline::state() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_->state();
}

Pose2 LocalizerPipeline::pose() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_->pose();
}

Pose2 LocalizerPipeline::map_to_odom() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_->map_to_odom();
}

std::string LocalizerPipeline::map_hash() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return field_ ? field_->map_hash() : std::string{};
}

std::string LocalizerPipeline::active_zones() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return active_zones_str_;
}

PipelineDiagnostics LocalizerPipeline::diagnostics_snapshot(const CoreOutput* out) const {
  PipelineDiagnostics diag;
  std::lock_guard<std::mutex> lk(state_mtx_);
  diag.state = core_->state();
  if (diag.state != LocState::UNINIT) {
    diag.map_to_odom = core_->map_to_odom();
  }
  diag.fine_on = fine_on_;
  diag.gyro_bias = core_->gyro_bias();
  diag.ieskf_direct_frames = core_->ieskf_direct_frames();
  diag.ieskf_fallback_frames = core_->ieskf_fallback_frames();
  diag.submap_ieskf_frames = core_->submap_ieskf_frames();
  diag.lifelong_session_frames = core_->lifelong_session_frames();
  diag.lifelong_atlas_patches = atlas_ ? atlas_->lifelongPatchCount() : 0u;
  {
    std::lock_guard<std::mutex> qlk(lifelong_mtx_);
    diag.lifelong_submitted = lifelong_submitted_;
    diag.lifelong_processed = lifelong_processed_;
    diag.lifelong_queue_waits = lifelong_queue_waits_;
  }
  diag.atlas_submap_count = atlas_ ? atlas_->numSubmaps() : 0u;
  if (global_worker_) {
    diag.worker_busy = global_worker_->is_busy();
    diag.worker_completed = global_worker_->completed_count();
    diag.worker_dropped = global_worker_->dropped_count();
  }
  if (blackbox_) {
    diag.blackbox_dumps = blackbox_->dump_count();
  }
  diag.total_faults = total_faults();
  diag.governor_enabled = (governor_ != nullptr);
  if (governor_) {
    diag.governor_status = governor_->last_status();
  }
  if (field_) {
    diag.map_hash = field_->map_hash();
  }
  diag.active_zones = active_zones_str_;
  diag.active_patch_zone = active_patch_zone_;
  diag.last_map_load_ok = last_map_load_ok_;
  diag.last_map_load_error = last_map_load_error_;

  if (out != nullptr && out->state != LocState::UNINIT) {
    diag.hypotheses.push_back(out->pose);
  }
  for (const auto& h : pending_hypotheses_) {
    diag.hypotheses.push_back(h);
  }
  for (const auto& h : global_alternates_) {
    diag.hypotheses.push_back(h);
  }
  const auto core_hyps = core_->hypothesis_poses();
  diag.hypotheses.insert(diag.hypotheses.end(), core_hyps.begin(), core_hyps.end());
  diag.calib = calib_monitor_.status();
  diag.match_cpu_ms = last_match_cpu_ms_;
  diag.global_cpu_ms = global_worker_ ? global_worker_->last_cpu_ms() : last_sync_global_cpu_ms_;
  diag.mapbuild_cpu_ms = last_mapbuild_cpu_ms_;
  return diag;
}

}  // namespace sloc
