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

// ============================================================================
// LocalizerCore 实现：4 状态 [x, y, theta, b_g] 各向异性 EKF 预测、门控与更新
// （多假设序贯贝叶斯晋升与全局恢复已拆分至 src/hypothesis_tracker.cpp）
// ============================================================================
#include "scan_slam/localizer/localizer_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "cold_start.hpp"
#include "localizer_core_internal.hpp"
#include "tracking_support.hpp"
#include "scan_slam/common/version.hpp"

namespace sloc {

namespace {

using detail::clamp_cov_upper_spd;
using detail::evaluate_observation;
using detail::is_finite_pose;
using detail::is_valid_spd_cov3;
using detail::ScanObservation;

Pose2 propagate_pose_se2(const Pose2& p, const Pose2& delta) {
  const double c = std::cos(p.theta);
  const double s = std::sin(p.theta);
  return Pose2(p.x + c * delta.x - s * delta.y, p.y + s * delta.x + c * delta.y,
               wrap_angle(p.theta + delta.theta));
}

bool eval_mahal_ldlt(const Cov3& S_raw, const Eigen::Vector3d& innov, Cov3& S_out,
                     Eigen::LDLT<Cov3>& ldlt, double& mahal_out) {
  S_out = 0.5 * (S_raw + S_raw.transpose()) + Cov3::Identity() * 1e-9;
  ldlt.compute(S_out);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
    return false;
  }
  const Eigen::Vector3d S_inv_innov = ldlt.solve(innov);
  if (ldlt.info() != Eigen::Success || !S_inv_innov.allFinite()) {
    return false;
  }
  const double mahal = innov.dot(S_inv_innov);
  if (!std::isfinite(mahal) || mahal < 0.0) {
    return false;
  }
  mahal_out = mahal;
  return true;
}

}  // namespace

LocalizerCore::LocalizerCore(CoreConfig cfg) : cfg_(std::move(cfg)) {
  (void)version_banner();
  P4_ = Cov4::Identity();
  P4_(3, 3) = std::max(1e-9, cfg_.gyro_bias_init_var);
}

static void apply_intensity_corridor_refine(const IntensityLayer2D* layer, const Scan& scan,
                                            const IntensityFrontendConfig& cfg,
                                            const Eigen::Vector2d& tdir, double xy_max,
                                            Pose2& pose_io, Cov3& R_io) {
  if (!layer || layer->empty() || !scan.hasIntensities()) {
    return;
  }
  const IntensityRefineResult ir = layer->refineAlongDirection(pose_io, scan, tdir, cfg);
  if (!ir.accepted) {
    return;
  }
  pose_io = Pose2(pose_io.x + ir.delta_s_m * tdir.x(), pose_io.y + ir.delta_s_m * tdir.y(),
                  pose_io.theta);
  const double new_var = std::min(xy_max, ir.sigma_s_m * ir.sigma_s_m);
  const Eigen::Vector3d u3(tdir.x(), tdir.y(), 0.0);
  R_io.noalias() -= (xy_max - new_var) * (u3 * u3.transpose());
}

void LocalizerCore::set_intensity_layer(std::shared_ptr<const IntensityLayer2D> layer) {
  intensity_layer_ = std::move(layer);
}

void LocalizerCore::set_map(std::shared_ptr<const MapField> f) {
  field_ = std::move(f);
  unverified_travel_m_ = -1.0;
  reset_local_recovery();
  recovery_views_.clear();
  session_submap_.reset();
  prev_session_submap_.reset();
  completed_session_patch_.reset();
  degraded_streak_ = 0;
  severe_kidnap_streak_ = 0;
  has_session_kf_ = false;
  has_mahal_soft_cand_ = false;
  clear_hypotheses();
  anomaly_window_.clear();
}

void LocalizerCore::set_submap_atlas(std::shared_ptr<const SubmapAtlas> atlas) {
  atlas_ = std::move(atlas);
  session_submap_.reset();
  prev_session_submap_.reset();
  completed_session_patch_.reset();
  degraded_streak_ = 0;
  severe_kidnap_streak_ = 0;
  has_session_kf_ = false;
}

void LocalizerCore::hot_swap_lifelong_map(std::shared_ptr<const SubmapAtlas> atlas,
                                          std::shared_ptr<const MapField> field) {
  if (atlas) {
    atlas_ = std::move(atlas);
  }
  if (field) {
    reset_local_recovery();
    field_ = std::move(field);
  }
}

void LocalizerCore::set_matcher(std::shared_ptr<const Matcher> m) {
  reset_local_recovery();
  matcher_ = std::move(m);
}

void LocalizerCore::set_options(const CoreConfig& cfg) {
  reset_local_recovery();
  cfg_ = cfg;
  if (cfg_.anomaly_window <= 0) {
    degraded_streak_ = 0;
    severe_kidnap_streak_ = 0;
    anomaly_window_.clear();
  } else {
    while (static_cast<int>(anomaly_window_.size()) > cfg_.anomaly_window) {
      anomaly_window_.pop_front();
    }
  }
}

void LocalizerCore::set_initial_pose(const Pose2& p) {
  set_initial_pose(p, Cov3::Identity() * 1e-4);
}

void LocalizerCore::set_initial_pose(const Pose2& p, const Cov3& cov) {
  if (!is_finite_pose(p)) {
    return;
  }
  last_pose_ = Pose2(p.x, p.y, wrap_angle(p.theta));
  first_fix_ = true;
  unverified_travel_m_ = -1.0;
  reset_local_recovery();
  recovery_views_.clear();
  manual_global_ = false;
  reject_streak_ = 0;
  degraded_streak_ = 0;
  severe_kidnap_streak_ = 0;
  global_fail_streak_ = 0;
  stable_tracking_streak_ = 0;
  has_mahal_soft_cand_ = false;
  gyro_bias_ = 0.0;
  P4_ = Cov4::Zero();
  if (is_valid_spd_cov3(cov)) {
    P4_.topLeftCorner<3, 3>() = 0.5 * (cov + cov.transpose());
  } else {
    P4_.topLeftCorner<3, 3>() = Cov3::Identity() * 1e-4;
  }
  P4_(3, 3) = std::max(1e-9, cfg_.gyro_bias_init_var);
  clear_hypotheses();
  anomaly_window_.clear();

  if (has_odom_) {
    odom_at_last_scan_ = last_odom_;
    state_ = LocState::TRACKING;
  } else if (cfg_.allow_odomless) {
    state_ = LocState::TRACKING;
  } else {
    state_ = LocState::UNINIT;
  }
  if (has_imu_) {
    imu_yaw_at_last_scan_ = imu_yaw_;
  }
  imu_dt_accum_ = 0.0;
  imu_consumed_ = true;
}

bool LocalizerCore::request_global(bool manual) {
  if (!field_ || !matcher_) {
    return false;
  }
  // An operator may supersede automatic recovery once. Duplicate requests
  // must not keep resetting a running manual search.
  if (state_ == LocState::GLOBAL && (!manual || manual_global_)) {
    return false;
  }
  state_ = LocState::GLOBAL;
  manual_global_ = manual;
  reset_local_recovery();
  recovery_views_.clear();
  reject_streak_ = 0;
  degraded_streak_ = 0;
  severe_kidnap_streak_ = 0;
  global_fail_streak_ = 0;
  stable_tracking_streak_ = 0;
  has_mahal_soft_cand_ = false;
  anomaly_window_.clear();
  return true;
}

void LocalizerCore::set_global_fn(GlobalFn fn) {
  global_fn_ = std::move(fn);
}

void LocalizerCore::set_global_multi_fn(GlobalMultiFn fn) {
  global_multi_fn_ = std::move(fn);
}

void LocalizerCore::enable_builtin_global(bool enable, int beams_subsample, double ang_step,
                                          int n_hypotheses, double max_time_ms) {
  builtin_global_enabled_ = enable;
  builtin_beams_sub_ = std::max(1, beams_subsample);
  builtin_ang_step_ = (std::isfinite(ang_step) && ang_step > 0.0) ? ang_step : 0.0;
  builtin_n_hyps_ = std::max(1, n_hypotheses);
  builtin_max_time_ms_ = (std::isfinite(max_time_ms) && max_time_ms > 0.0) ? max_time_ms : 0.0;
}

void LocalizerCore::on_odom(const Pose2& odom_pose) {
  if (!is_finite_pose(odom_pose)) {
    on_odom_unavailable();
    return;
  }
  const Pose2 clean_odom(odom_pose.x, odom_pose.y, wrap_angle(odom_pose.theta));
  if (!has_odom_) {
    odom_at_last_scan_ = clean_odom;
    if (state_ == LocState::UNINIT && first_fix_) {
      state_ = LocState::TRACKING;
    }
  }
  last_odom_ = clean_odom;
  has_odom_ = true;
}

void LocalizerCore::on_odom_unavailable() {
  has_odom_ = false;
  unverified_travel_m_ = -1.0;
  reset_local_recovery();
  recovery_views_.clear();
}

void LocalizerCore::on_imu_yaw(double integrated_yaw) {
  on_imu_yaw(integrated_yaw, 0.0);
}

void LocalizerCore::on_imu_yaw(double integrated_yaw, double dt) {
  if (!cfg_.use_imu_yaw || !std::isfinite(integrated_yaw) || !std::isfinite(dt)) {
    return;
  }
  if (!has_imu_) {
    // 首帧双锚定，杜绝非零初始 yaw 造成的首帧航向跳变
    imu_yaw_ = integrated_yaw;
    imu_yaw_at_last_scan_ = integrated_yaw;
    imu_dt_accum_ = 0.0;
    imu_consumed_ = true;
    has_imu_ = true;
    return;
  }
  if (imu_consumed_) {
    imu_yaw_at_last_scan_ = imu_yaw_;
    imu_dt_accum_ = 0.0;
    imu_consumed_ = false;
  }
  imu_yaw_ = integrated_yaw;
  if (dt > 0.0) {
    imu_dt_accum_ += dt;
  }
}

void LocalizerCore::on_imu_tilt(double roll_rad, double pitch_rad) {
  if (!std::isfinite(roll_rad) || !std::isfinite(pitch_rad)) {
    return;
  }
  imu_roll_ = roll_rad;
  imu_pitch_ = pitch_rad;
  has_imu_tilt_ = true;
}

void LocalizerCore::set_external_anchor(const Pose2& pose, double radius_m, double score_bonus) {
  if (!is_finite_pose(pose) || !std::isfinite(radius_m) || radius_m <= 0.0 ||
      !std::isfinite(score_bonus) || score_bonus <= 0.0) {
    return;
  }
  external_anchor_pose_ = Pose2(pose.x, pose.y, wrap_angle(pose.theta));
  external_anchor_radius_m_ = radius_m;
  external_anchor_bonus_ = std::clamp(score_bonus, 0.0, 0.30);
  reset_local_recovery();
  has_external_anchor_ = true;
}

void LocalizerCore::clear_external_anchor() {
  has_external_anchor_ = false;
}

void LocalizerCore::on_imu_gyro(double wz, double dt) {
  if (!cfg_.use_imu_yaw || !std::isfinite(wz) || !std::isfinite(dt) || dt <= 0.0) {
    return;
  }
  if (!has_imu_) {
    imu_yaw_at_last_scan_ = 0.0;
    imu_yaw_ = wz * dt;
    imu_dt_accum_ = dt;
    imu_consumed_ = false;
    has_imu_ = true;
    return;
  }
  if (imu_consumed_) {
    imu_yaw_at_last_scan_ = imu_yaw_;
    imu_dt_accum_ = 0.0;
    imu_consumed_ = false;
  }
  imu_yaw_ += wz * dt;
  imu_dt_accum_ += dt;
}

Pose2 LocalizerCore::map_to_odom() const {
  // 无里程计时 odom_at_last_scan_ 为单位位姿，断流期保持相对最后有效里程计的 TF 连续性
  return last_pose_ * odom_at_last_scan_.inverse();
}

void LocalizerCore::reset_local_recovery() {
  local_recovery_ = {};
  tracking_anchor_ = {};
}

void LocalizerCore::remember_tracking_scan(const Scan& scan, const FrameDiagnostics& diag) {
  if (!has_odom_ || diag.odom_jump || diag.tilt_guarded || !cfg_.enable_ieskf_tracking ||
      !cfg_.use_visibility_check || !detail::supports_cold_scan(scan) ||
      !(diag.wall_visibility >= .90) || cfg_.min_inlier_ratio > CoreConfig{}.min_inlier_ratio) {
    tracking_anchor_ = {};
    return;
  }
  if (diag.raw_inlier >= .35) {
    tracking_anchor_.reference_only = false;
    tracking_anchor_.points = scan.points;
    tracking_anchor_.pose = last_pose_;
    tracking_anchor_.odom = last_odom_;
    tracking_anchor_.frames = 0;
    tracking_anchor_.travel = 0.;
  } else if (tracking_anchor_.frames >= 0) {
    // A low-support update cannot enable a map-only retry or renew
    // the frame count and distance from the last strong observation.
    const auto& a = tracking_anchor_;
    const auto wheel = a.pose * a.odom.inverse() * last_odom_;
    if (a.points.empty() || diag.wall_visibility < .92 ||
        !detail::agrees_with_wheel(last_pose_, wheel)) {
      tracking_anchor_ = {};
    } else {
      // At most once per strong reference, take a more recent view of
      // a turn. Require the ordinary map update and an independent fit
      // to the original scan to agree. Keep its coordinate system, age
      // and wheel bound, so successive weak frames cannot form a chain.
      if (!a.reference_only) {
        if (detail::fit_reference(*field_, wheel, scan, cfg_, a.points, a.pose, wheel,
                                  &last_pose_)) {
          tracking_anchor_.points = transform_scan(a.pose.inverse() * last_pose_, scan);
        }
      }
      tracking_anchor_.reference_only = true;
    }
  }
}

bool LocalizerCore::retry_tracking(const Pose2& pred, const Cov4& predicted_cov, const Scan& scan,
                                   CoreOutput& out) {
  const auto& anchor = tracking_anchor_;
  if (anchor.frames < 0 || !cfg_.enable_ieskf_tracking || !cfg_.use_visibility_check ||
      !dynamic_cast<const ComposedMatcher*>(matcher_.get()))
    return false;
  const Pose2 wheel = anchor.pose * anchor.odom.inverse() * last_odom_;
  auto fit = detail::fit_reference(*field_, pred, scan, cfg_, anchor.points, anchor.pose, wheel);
  const bool relative = fit.has_value();
  if (!fit && !anchor.reference_only)
    fit = detail::fit_balanced(*field_, pred, scan, cfg_, false);
  // A map-only retry must not bypass the wheel consistency check when
  // the IMU replaces wheel yaw in the prediction.
  if (!fit || (!relative && !detail::agrees_with_wheel(fit->pose, wheel)))
    return false;

  // This observation shares information with the prior. Keep a noise
  // floor of 5 cm and 0.03 rad and run a fresh innovation test.
  Cov3 noise = Cov3::Identity() * .0025;
  noise(2, 2) = .0009;
  Eigen::Vector3d change(fit->pose.x - pred.x, fit->pose.y - pred.y,
                         wrap_angle(fit->pose.theta - pred.theta));
  Cov3 S;
  Eigen::LDLT<Cov3> ldlt;
  double mahal = 0.;
  if (!eval_mahal_ldlt(predicted_cov.topLeftCorner<3, 3>() + noise, change, S, ldlt, mahal) ||
      !(mahal < cfg_.mahal_gate))
    return false;
  auto retry = out;
  const auto& obs = fit->observation;
  retry.score = obs.static_score;
  retry.inlier_ratio = obs.static_inlier;
  retry.diag.reference_overlap = fit->reference_overlap;
  retry.diag.scan_reference = relative;
  retry.diag.balanced_scan = !relative;
  retry.diag.retry_flags = out.diag.reject_flags;
  retry.diag.reject_flags = GateFlag::kNone;
  retry.diag.mahal_dist = mahal;
  retry.diag.raw_inlier = obs.geom_inlier;
  retry.diag.raw_score = obs.geom_score;
  retry.diag.wall_visibility = obs.wall_visibility;
  retry.diag.frontier_visibility = obs.frontier_visibility;
  retry.diag.short_ratio = obs.short_ratio;
  retry.diag.frontier_ratio = obs.frontier_ratio;
  if (!apply_ekf_posterior(pred, predicted_cov, change, noise, ldlt, false, scan, retry))
    return false;
  out = retry;
  return true;
}

CoreOutput LocalizerCore::on_scan(const Scan& scan) {
  CoreOutput out;
  out.pose = last_pose_;
  out.covariance = last_cov();
  out.state = state_;
  if (!field_ || !matcher_) {
    return out;
  }
  if (!has_odom_ && !cfg_.allow_odomless) {
    return out;
  }

  // 防护：过滤扫描中的 NaN / ±inf 点（全有限时零拷贝快路径）
  bool all_finite = true;
  for (const auto& pt : scan.points) {
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      all_finite = false;
      break;
    }
  }
  Scan filtered_scan;
  const Scan* active_scan = &scan;
  if (!all_finite) {
    const std::size_t n = scan.points.size();
    const bool keep_orig = (scan.origins.size() == n);
    const bool keep_int = scan.hasIntensities();
    const bool keep_sid = (scan.sensor_ids.size() == n);
    filtered_scan.points.reserve(n);
    if (keep_orig) {
      filtered_scan.origins.reserve(n);
    }
    if (keep_int) {
      filtered_scan.intensities.reserve(n);
    }
    if (keep_sid) {
      filtered_scan.sensor_ids.reserve(n);
    }
    for (std::size_t i = 0; i < n; ++i) {
      const auto& pt = scan.points[i];
      if (std::isfinite(pt.x()) && std::isfinite(pt.y())) {
        filtered_scan.points.push_back(pt);
        if (keep_orig) {
          filtered_scan.origins.push_back(scan.origins[i]);
        }
        if (keep_int) {
          filtered_scan.intensities.push_back(scan.intensities[i]);
        }
        if (keep_sid) {
          filtered_scan.sensor_ids.push_back(scan.sensor_ids[i]);
        }
      }
    }
    active_scan = &filtered_scan;
  }

  // ---------- UNINIT / LOST / GLOBAL：尝试多假设验证或全局搜索 ----------
  if (state_ == LocState::UNINIT || state_ == LocState::LOST || state_ == LocState::GLOBAL) {
    tracking_anchor_ = {};
    const bool warm = first_fix_;
    handle_recovery_scan(*active_scan, out);
    if (out.accepted && out.diag.balanced_scan) {
      // Only map observations can continue this confirmed local fix.
      tracking_anchor_.pose = last_pose_;
      tracking_anchor_.odom = last_odom_;
      tracking_anchor_.frames = 0;
    } else if (warm && out.accepted && out.diag.local_recovery) {
      // A live, multi-frame map confirmation can supply the reference
      // even if the very next scan is occluded. Do not renew odometry.
      remember_tracking_scan(*active_scan, out.diag);
    }
    return out;
  }

  // ---------- 预测：SE(2) + 陀螺零偏 4D EKF 预测 ----------
  const PredictionStep ps = predict_pose_and_cov();
  const Pose2& delta = ps.delta;
  const bool imu_used = ps.imu_used;
  const double dt_imu = ps.dt_imu;
  const double raw_odom_dyaw = ps.raw_odom_dyaw;
  const double raw_imu_dyaw = ps.raw_imu_dyaw;
  const double raw_dtrans = ps.raw_dtrans;
  const double raw_drot = ps.raw_drot;
  const bool odom_jump = ps.odom_jump;
  const double th = ps.prev_theta;
  Pose2 pred = ps.pred;
  Cov4 P4_pred = ps.P4_pred;

  // ---------- 协方差驱动自适应搜窗 + 匹配 ----------
  auto adapt_wide_coarse_step = [](MatchOptions& opt, const MatchOptions& base) {
    constexpr double kMaxWideStepLin = 0.06;
    constexpr double kMaxWideStepAng = 0.04;
    if (opt.window_lin > 0.25 && base.step_lin > 0.0) {
      opt.step_lin = std::clamp(opt.window_lin / 10.0, base.step_lin,
                                std::max(base.step_lin, kMaxWideStepLin));
    }
    if (opt.window_ang > 0.15 && base.step_ang > 0.0) {
      opt.step_ang = std::clamp(opt.window_ang / 15.0, base.step_ang,
                                std::max(base.step_ang, kMaxWideStepAng));
    }
  };
  MatchOptions active_opt =
      build_adaptive_match_options(odom_jump, imu_used, dt_imu, raw_dtrans, raw_drot, P4_pred);
  const double base_wlin = cfg_.match_opt.window_lin;
  const double base_wang = cfg_.match_opt.window_ang;
  MatchResult mr;
  bool used_ieskf = false;
  FieldGnMatcher::IeskfResult ieskf_res;
  const bool tilt_guarded = has_imu_tilt_ && (cfg_.max_tilt_rad > 0.0) &&
                            (std::hypot(imu_roll_, imu_pitch_) > cfg_.max_tilt_rad);
  const std::uint64_t prev_lifelong_frames = lifelong_session_frames_;
  const bool try_ieskf = cfg_.enable_ieskf_tracking && first_fix_ && !odom_jump && !tilt_guarded &&
                         state_ == LocState::TRACKING && raw_drot <= 0.15;
  if (try_ieskf && try_ieskf_fast_path(pred, P4_pred, *active_scan, active_opt, ieskf_res)) {
    mr = ieskf_res.match;
    used_ieskf = true;
  }
  if (!used_ieskf) {
    std::optional<MatchResult> fast;
    if (try_ieskf && has_odom_ && !reject_streak_ && hypotheses_.empty() &&
        !has_mahal_soft_cand_ && !has_external_anchor_) {
      fast = detail::try_single_grid_fit(*matcher_, *field_, *active_scan, pred, ieskf_res,
                                         active_opt, cfg_);
    }
    mr = fast ? *fast : matcher_->match(*field_, pred, *active_scan, active_opt);
  }
  auto is_mr_finite = [](const MatchResult& r) {
    return r.valid && is_finite_pose(r.pose) && std::isfinite(r.score) &&
           std::isfinite(r.inlier_ratio) && r.covariance.allFinite();
  };
  bool odom_jump_fallback = false;
  ScanObservation obs;
  bool obs_evaluated = false;
  if (odom_jump && first_fix_) {
    const bool narrow_in_box =
        is_mr_finite(mr) && mr.score >= cfg_.min_score &&
        mr.inlier_ratio >= cfg_.min_inlier_ratio &&
        std::hypot(mr.pose.x - pred.x, mr.pose.y - pred.y) <= active_opt.window_lin + 1e-6 &&
        std::abs(wrap_angle(mr.pose.theta - pred.theta)) <= active_opt.window_ang + 1e-6;
    bool narrow_ok = false;
    if (narrow_in_box) {
      obs = evaluate_observation(*field_, mr.pose, *active_scan, mr.score, mr.inlier_ratio,
                                 cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
      obs_evaluated = true;
      const double probe_min_score = std::max(cfg_.min_score, 0.70);
      const double probe_min_inlier = std::max(cfg_.min_inlier_ratio, 0.70);
      narrow_ok = (obs.wall_visibility >= cfg_.min_wall_visibility) &&
                  (obs.static_score >= probe_min_score) && (obs.static_inlier >= probe_min_inlier);
    }
    if (!narrow_ok) {
      obs_evaluated = false;
      MatchOptions wide_opt = cfg_.match_opt;
      wide_opt.window_lin =
          std::clamp(std::max(2.0 * base_wlin, raw_dtrans + 0.10), base_wlin, 0.60);
      wide_opt.window_ang = std::clamp(std::max(2.0 * base_wang, raw_drot + 0.10), base_wang, 0.60);
      adapt_wide_coarse_step(wide_opt, cfg_.match_opt);
      active_opt = wide_opt;

      const MatchResult mr_wide = matcher_->match(*field_, pred, *active_scan, wide_opt);
      if (is_mr_finite(mr_wide) && (!is_mr_finite(mr) || mr_wide.score >= mr.score)) {
        mr = mr_wide;
      }
      const bool pred_ok =
          is_mr_finite(mr) && mr.score >= cfg_.min_score &&
          mr.inlier_ratio >= cfg_.min_inlier_ratio &&
          std::hypot(mr.pose.x - pred.x, mr.pose.y - pred.y) <= wide_opt.window_lin;
      if (!pred_ok) {
        const MatchResult fb = matcher_->match(*field_, last_pose_, *active_scan, wide_opt);
        if (is_mr_finite(fb) && (!is_mr_finite(mr) || fb.score > mr.score + 0.05 ||
                                 std::hypot(fb.pose.x - last_pose_.x, fb.pose.y - last_pose_.y) <
                                     std::hypot(mr.pose.x - pred.x, mr.pose.y - pred.y))) {
          mr = fb;
          pred = last_pose_;
          odom_jump_fallback = true;
          // 回退至静止先验 last_pose_ 时不应用 delta.theta，因此不做 b_g->theta 交叉耦合
          Eigen::Matrix4d Q_fb = Eigen::Matrix4d::Zero();
          const double q_fb_t = std::max(0.0, cfg_.odomless_trans_var);
          const double q_fb_r = std::max(0.0, cfg_.odomless_rot_var);
          Q_fb(0, 0) = q_fb_t;
          Q_fb(1, 1) = q_fb_t;
          Q_fb(2, 2) = q_fb_r;
          if (imu_used && dt_imu > 0.0) {
            Q_fb(3, 3) = std::max(0.0, cfg_.gyro_bias_rw_var_per_s) * dt_imu;
          }
          P4_pred = P4_ + Q_fb;
          if (cfg_.min_pred_trans_var > 0.0) {
            P4_pred(0, 0) = std::max(P4_pred(0, 0), cfg_.min_pred_trans_var);
            P4_pred(1, 1) = std::max(P4_pred(1, 1), cfg_.min_pred_trans_var);
          }
          if (cfg_.min_pred_rot_var > 0.0) {
            P4_pred(2, 2) = std::max(P4_pred(2, 2), cfg_.min_pred_rot_var);
          }
          P4_pred = 0.5 * (P4_pred + P4_pred.transpose());
        }
      }
    }
  }
  if (!hypotheses_.empty() && first_fix_ && !odom_jump_fallback) {
    propagate_hypotheses(delta);
  }
  if (has_mahal_soft_cand_ && first_fix_ && !odom_jump_fallback) {
    mahal_soft_cand_pose_ = propagate_pose_se2(mahal_soft_cand_pose_, delta);
  }
  const bool mr_finite = is_mr_finite(mr);
  // 正交观测评估：几何贴合、前景动态遮挡、硬穿墙矛盾、前沿覆盖度完全解耦
  if (mr_finite && !obs_evaluated) {
    obs = evaluate_observation(*field_, mr.pose, *active_scan, mr.score, mr.inlier_ratio,
                               cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
  }

  // ---------- 五道正交门控（valid / wall_phys / inlier / score / cov / mahal） ----------
  // 硬物理门控独立判别穿墙/穿墙入未知矛盾；纯自由前沿外溢不再乘进几何分污染 min_score 门限
  const bool gate_wall = mr_finite && (obs.wall_visibility >= cfg_.min_wall_visibility);
  const double track_score = gate_wall ? obs.static_score : (obs.geom_score * obs.wall_visibility);
  const double track_inlier = gate_wall ? obs.static_inlier : obs.geom_inlier;

  out.score = std::isfinite(track_score) ? track_score : 0.0;
  out.inlier_ratio = std::isfinite(track_inlier) ? track_inlier : 0.0;
  out.pose = pred;

  const bool gate_inlier = mr_finite && (track_inlier >= cfg_.min_inlier_ratio);
  const bool gate_score = mr_finite && (track_score >= cfg_.min_score);

  Cov3 R = Cov3::Identity();
  bool gate_cov = false;
  double cov_cond = std::numeric_limits<double>::infinity();
  if (mr_finite) {
    R = 0.5 * (mr.covariance + mr.covariance.transpose());
    Eigen::SelfAdjointEigenSolver<Cov3> es(R);
    if (es.info() == Eigen::Success && es.eigenvalues().size() == 3) {
      const double min_eig = es.eigenvalues().minCoeff();
      gate_cov = std::isfinite(min_eig) && (min_eig > 0.0) && (min_eig < cfg_.max_cov_eig);
      if (gate_cov) {
        // 用 2x2 平移子块条件数（量纲统一为 m²）判断几何退化，避免 m² 与 rad² 混算
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es_xy(R.topLeftCorner<2, 2>());
        if (es_xy.info() == Eigen::Success && es_xy.eigenvalues().size() == 2) {
          const double xy_min = es_xy.eigenvalues().minCoeff();
          const double xy_max = es_xy.eigenvalues().maxCoeff();
          if (std::isfinite(xy_min) && std::isfinite(xy_max) && xy_min > 1e-12) {
            cov_cond = xy_max / xy_min;
            out.diag.cov_max_trans_sigma_m = std::sqrt(std::max(0.0, xy_max));
            if (cfg_.longitudinal_degrade_sigma_m > 0.0 && cov_cond > 4.0 &&
                out.diag.cov_max_trans_sigma_m >= cfg_.longitudinal_degrade_sigma_m) {
              out.diag.longitudinal_degraded = true;
            }
            if (cfg_.use_intensity_frontend && cov_cond > 12.5) {
              apply_intensity_corridor_refine(intensity_layer_.get(), *active_scan,
                                              cfg_.intensity_frontend, es_xy.eigenvectors().col(1),
                                              xy_max, mr.pose, R);
              if (used_ieskf) {
                ieskf_res.match.pose = mr.pose;
              }
            }
          }
        }
      }
    }
    if (tilt_guarded) {
      R *= 4.0;
    }
  }
  out.diag.tilt_guarded = tilt_guarded;

  Eigen::Vector3d innov = Eigen::Vector3d::Zero();
  Cov3 S = Cov3::Identity();
  Eigen::LDLT<Cov3> ldlt;
  bool gate_mahal = false;
  double mahal_val = 0.0;
  if (mr_finite) {
    innov = Eigen::Vector3d(mr.pose.x - pred.x, mr.pose.y - pred.y,
                            wrap_angle(mr.pose.theta - pred.theta));
    if (eval_mahal_ldlt(P4_pred.topLeftCorner<3, 3>() + R, innov, S, ldlt, mahal_val)) {
      gate_mahal = mahal_val < cfg_.mahal_gate;
    }
  }

  // 高几何置信度且非退化下的 kMahal 软门控：
  // 仅当其余四门全通过、几何贴合极佳且匹配非退化（排除对称走廊沿墙滑移），
  // 且连续两帧确认落入同一里程计外推局部吸引盆后，才软膨胀 P4_pred 放行，根治静止/高漂移误拒锁死
  // Occlusion compensation may sustain a track but cannot justify a large innovation.
  const bool high_geom_conf =
      mr_finite && gate_wall && gate_inlier && gate_score && gate_cov &&
      (obs.geom_score >= cfg_.mahal_soft_min_score) &&
      (obs.geom_inlier >= cfg_.mahal_soft_min_inlier) &&
      (obs.wall_visibility >= 0.99) && (cov_cond <= cfg_.mahal_soft_max_cond);
  const double max_local_xy = std::min(0.75, std::max(0.50, 2.0 * active_opt.window_lin));
  const double max_local_th = std::min(0.60, std::max(0.35, 2.0 * active_opt.window_ang));
  constexpr double kSameBasinMaxXy = 0.15;
  constexpr double kSameBasinMaxTh = 0.12;
  const bool same_soft_basin =
      mr_finite && has_mahal_soft_cand_ &&
      std::hypot(mr.pose.x - mahal_soft_cand_pose_.x, mr.pose.y - mahal_soft_cand_pose_.y) <=
          kSameBasinMaxXy &&
      std::abs(wrap_angle(mr.pose.theta - mahal_soft_cand_pose_.theta)) <= kSameBasinMaxTh;

  if (high_geom_conf && !gate_mahal && reject_streak_ >= 1 && same_soft_basin) {
    const double innov_xy = std::hypot(innov(0), innov(1));
    if (innov_xy <= max_local_xy && std::abs(innov(2)) <= max_local_th) {
      P4_pred.topLeftCorner<3, 3>() += innov * innov.transpose();
      P4_pred = 0.5 * (P4_pred + P4_pred.transpose());
      if (eval_mahal_ldlt(P4_pred.topLeftCorner<3, 3>() + R, innov, S, ldlt, mahal_val)) {
        gate_mahal = mahal_val < cfg_.mahal_gate;
      }
    }
  }

  // 填充结构化诊断快照，任一门控拒绝均可通过位掩码直接定因
  std::uint32_t reject_flags = GateFlag::kNone;
  if (!mr_finite) {
    reject_flags |= GateFlag::kInvalid;
  } else {
    if (!gate_wall) {
      reject_flags |= GateFlag::kWallPhys;
    }
    if (!gate_inlier) {
      reject_flags |= GateFlag::kInlier;
    }
    if (!gate_score) {
      reject_flags |= GateFlag::kScore;
    }
    if (!gate_cov) {
      reject_flags |= GateFlag::kCov;
    }
    if (!gate_mahal) {
      reject_flags |= GateFlag::kMahal;
    }
  }

  out.diag.reject_flags = reject_flags;
  out.diag.raw_score = mr_finite ? obs.geom_score : 0.0;
  out.diag.raw_inlier = mr_finite ? obs.geom_inlier : 0.0;
  out.diag.wall_visibility = obs.wall_visibility;
  out.diag.frontier_visibility = obs.frontier_visibility;
  out.diag.short_ratio = obs.short_ratio;
  out.diag.frontier_ratio = obs.frontier_ratio;
  out.diag.mahal_dist = mahal_val;
  out.diag.odom_jump = odom_jump;
  out.diag.odom_jump_fallback = odom_jump_fallback;

  const bool accept = mr_finite && gate_wall && gate_inlier && gate_score && gate_mahal && gate_cov;

  // A retry must not confirm a global hypothesis, mask a failed covariance
  // check, renew its own anchor or extend the distance allowed for recovery.
  if (tracking_anchor_.frames >= 0) {
    tracking_anchor_.travel += raw_dtrans;
    // Spinning in place can preserve a high overlap with the same wall
    // while losing sight of the returns that constrained translation.
    const bool spinning = raw_drot > .05 && raw_dtrans < .015;
    if (state_ != LocState::TRACKING || !has_odom_ || odom_jump || tilt_guarded || spinning ||
        ++tracking_anchor_.frames > 80 || !(tracking_anchor_.travel <= 2.5)) {
      tracking_anchor_ = {};
    } else if (!accept && gate_cov && mr_finite && first_fix_ &&
               retry_tracking(pred, P4_pred, *active_scan, out)) {
      if (unverified_travel_m_ >= 0.) unverified_travel_m_ += raw_dtrans;
      record_anomaly(false);
      return out;
    }
  }

  if (first_fix_ && imu_used && mr_finite && gate_wall && gate_inlier && gate_score) {
    check_imu_scale_anomaly(th, mr.pose.theta, raw_imu_dyaw, dt_imu, raw_odom_dyaw, mr.inlier_ratio,
                            P4_pred, out.diag);
  }

  // 滑动窗口异常监测（绑架主动触发）：仅将匹配失效、极低分或得分与内点率均不达标
  // 视作绑架异常；高分高内点率但仅因马氏门控拒绝属于正常局部抖动/转弯，绝非绑架。
  const bool is_anomaly =
      !accept && (!mr_finite || !gate_wall || track_score < cfg_.anomaly_low_score ||
                  (!gate_inlier && !gate_score));
  record_anomaly(is_anomaly);

  if (odom_jump) {
    unverified_travel_m_ = -1.0;
  } else if (unverified_travel_m_ >= 0.0) {
    unverified_travel_m_ += raw_dtrans;
  }
  if (accept && used_ieskf) {
    const bool used_sess_only = (lifelong_session_frames_ > prev_lifelong_frames);
    CoreOutput res = apply_ieskf_posterior(pred, ieskf_res, out);
    if (out.diag.imu_scale_anomaly) {
      gyro_bias_ = 0.0;
      P4_.row(3).setZero();
      P4_.col(3).setZero();
      P4_(3, 3) = std::max(1e-9, cfg_.gyro_bias_init_var);
    }
    severe_kidnap_streak_ = 0;
    if (res.state == LocState::TRACKING) {
      unverified_travel_m_ = has_odom_ ? 0.0 : -1.0;
      if (!used_sess_only)
        remember_tracking_scan(*active_scan, out.diag);
      else
        tracking_anchor_ = {};
      degraded_streak_ = 0;
      severe_kidnap_streak_ = 0;
    } else if (res.state == LocState::DEGRADED) {
      ++degraded_streak_;
    }
    update_session_submap(last_pose_, *active_scan, !used_sess_only, out.diag.raw_score,
                          out.diag.raw_inlier, out.diag.wall_visibility, odom_jump);
    return res;
  }

  if (accept) {
    if (apply_ekf_posterior(pred, P4_pred, innov, R, ldlt, odom_jump, *active_scan, out)) {
      if (out.state == LocState::TRACKING && !odom_jump) {
        unverified_travel_m_ = has_odom_ ? 0.0 : -1.0;
        remember_tracking_scan(*active_scan, out.diag);
      }
      return out;
    }
    out.diag.ekf_solve_failed = true;
  }

  return finalize_rejected_frame(pred, P4_pred, *active_scan, delta, high_geom_conf, gate_mahal,
                                 innov, max_local_xy, max_local_th, mr.pose, out);
}

CoreOutput LocalizerCore::finalize_rejected_frame(const Pose2& pred, const Cov4& P4_pred,
                                                  const Scan& active_scan, const Pose2& delta,
                                                  bool high_geom_conf, bool gate_mahal,
                                                  const Eigen::Vector3d& innov, double max_local_xy,
                                                  double max_local_th, const Pose2& mr_pose,
                                                  CoreOutput& out) {
  // ---------- 拒绝分支：纯预测外推 + 状态降级 + 多假设/绑架检测 ----------
  last_pose_ = pred;
  P4_ = P4_pred;
  clamp_cov_upper_spd(P4_, cfg_);
  // 仅记录高几何置信度且非退化的局部吸引盆候选，供下一帧同盆地确认后软放行；
  // 绝不对低置信度/遮挡/退化 kMahal 拒帧执行无界秩 1 协方差膨胀，避免 P4_ 被错峰毒化导致单帧误跳
  if (high_geom_conf && !gate_mahal && std::hypot(innov(0), innov(1)) <= max_local_xy &&
      std::abs(innov(2)) <= max_local_th) {
    has_mahal_soft_cand_ = true;
    mahal_soft_cand_pose_ = mr_pose;
  } else {
    has_mahal_soft_cand_ = false;
  }
  stable_tracking_streak_ = 0;
  ++reject_streak_;

  const int deg_thr = std::max(1, cfg_.degraded_after);
  const int lost_thr = std::max(deg_thr, cfg_.lost_after);
  if (reject_streak_ >= deg_thr) {
    state_ = LocState::DEGRADED;
  }
  if (reject_streak_ >= lost_thr) {
    state_ = LocState::LOST;
    manual_global_ = false;
    reject_streak_ = 0;
    has_mahal_soft_cand_ = false;
  }

  // DEGRADED 阶段若存在候选假设，尝试多帧验证晋升
  if ((state_ == LocState::DEGRADED || state_ == LocState::LOST) && !hypotheses_.empty()) {
    if (try_promote_hypotheses(active_scan, delta, out)) {
      degraded_streak_ = 0;
      severe_kidnap_streak_ = 0;
      has_mahal_soft_cand_ = false;
      first_fix_ = true;
      return out;
    }
  }

  if (state_ == LocState::DEGRADED) {
    ++degraded_streak_;
  } else {
    degraded_streak_ = 0;
  }
  if (out.diag.raw_score < cfg_.anomaly_low_score && out.diag.wall_visibility < 0.25) {
    ++severe_kidnap_streak_;
  } else {
    severe_kidnap_streak_ = 0;
  }
  const bool severe_kidnap =
      (cfg_.severe_kidnap_frames > 0 && severe_kidnap_streak_ >= cfg_.severe_kidnap_frames);
  const bool degraded_stuck = (state_ == LocState::DEGRADED && cfg_.degraded_to_global_frames > 0 &&
                               degraded_streak_ >= cfg_.degraded_to_global_frames);

  // 主动绑架检测：连续穿墙硬矛盾、持续 DEGRADED 无法自愈或滑动窗口异常超限 → 触发 GLOBAL
  if (severe_kidnap || degraded_stuck ||
      (cfg_.anomaly_window > 0 && cfg_.anomaly_bad_threshold > 0 &&
       anomaly_count() >= cfg_.anomaly_bad_threshold)) {
    state_ = LocState::GLOBAL;
    reset_local_recovery();
    recovery_views_.clear();
    out.diag.kidnap_triggered = true;
    manual_global_ = false;
    reject_streak_ = 0;
    degraded_streak_ = 0;
    severe_kidnap_streak_ = 0;
    global_fail_streak_ = 0;
    has_mahal_soft_cand_ = false;
    anomaly_window_.clear();
  }

  out.pose = last_pose_;
  out.covariance = last_cov();
  out.state = state_;
  out.accepted = false;
  out.reject_streak = reject_streak_;
  first_fix_ = true;
  return out;
}

}  // namespace sloc
