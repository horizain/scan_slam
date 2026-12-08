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

#include "localizer_core_internal.hpp"
#include "scan_slam/common/version.hpp"

namespace sloc
{

namespace
{

using detail::evaluate_observation;
using detail::is_finite_pose;
using detail::is_valid_spd_cov3;
using detail::ScanObservation;

Pose2 propagate_pose_se2(const Pose2 & p, const Pose2 & delta)
{
  const double c = std::cos(p.theta);
  const double s = std::sin(p.theta);
  return Pose2(
    p.x + c * delta.x - s * delta.y,
    p.y + s * delta.x + c * delta.y,
    wrap_angle(p.theta + delta.theta));
}

bool eval_mahal_ldlt(
  const Cov3 & S_raw, const Eigen::Vector3d & innov,
  Cov3 & S_out, Eigen::LDLT<Cov3> & ldlt, double & mahal_out)
{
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

LocalizerCore::LocalizerCore(CoreConfig cfg)
: cfg_(cfg)
{
  (void)version_banner();
  P4_ = Cov4::Identity();
  P4_(3, 3) = std::max(1e-9, cfg_.gyro_bias_init_var);
}


static void apply_intensity_corridor_refine(
  const IntensityLayer2D * layer,
  const Scan & scan,
  const IntensityFrontendConfig & cfg,
  const Eigen::Vector2d & tdir,
  double xy_max,
  Pose2 & pose_io,
  Cov3 & R_io)
{
  if (!layer || layer->empty() || !scan.hasIntensities()) {
    return;
  }
  const IntensityRefineResult ir = layer->refineAlongDirection(pose_io, scan, tdir, cfg);
  if (!ir.accepted) {
    return;
  }
  pose_io = Pose2(
    pose_io.x + ir.delta_s_m * tdir.x(),
    pose_io.y + ir.delta_s_m * tdir.y(),
    pose_io.theta);
  const double new_var = std::min(xy_max, ir.sigma_s_m * ir.sigma_s_m);
  const Eigen::Vector3d u3(tdir.x(), tdir.y(), 0.0);
  R_io.noalias() -= (xy_max - new_var) * (u3 * u3.transpose());
}

void LocalizerCore::set_intensity_layer(std::shared_ptr<const IntensityLayer2D> layer)
{
  intensity_layer_ = std::move(layer);
}

void LocalizerCore::set_map(std::shared_ptr<const MapField> f)
{
  field_ = std::move(f);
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

void LocalizerCore::set_submap_atlas(std::shared_ptr<const SubmapAtlas> atlas)
{
  atlas_ = std::move(atlas);
  session_submap_.reset();
  prev_session_submap_.reset();
  completed_session_patch_.reset();
  degraded_streak_ = 0;
  severe_kidnap_streak_ = 0;
  has_session_kf_ = false;
}

void LocalizerCore::hot_swap_lifelong_map(
  std::shared_ptr<const SubmapAtlas> atlas, std::shared_ptr<const MapField> field)
{
  if (atlas) {
    atlas_ = std::move(atlas);
  }
  if (field) {
    field_ = std::move(field);
  }
}

void LocalizerCore::set_matcher(std::shared_ptr<const Matcher> m)
{
  matcher_ = std::move(m);
}

void LocalizerCore::set_options(const CoreConfig & cfg)
{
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

void LocalizerCore::set_initial_pose(const Pose2 & p)
{
  set_initial_pose(p, Cov3::Identity() * 1e-4);
}

void LocalizerCore::set_initial_pose(const Pose2 & p, const Cov3 & cov)
{
  if (!is_finite_pose(p)) {
    return;
  }
  last_pose_ = Pose2(p.x, p.y, wrap_angle(p.theta));
  first_fix_ = true;
  manual_global_ = false;
  reject_streak_ = 0;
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

bool LocalizerCore::request_global(bool manual)
{
  if (!field_ || !matcher_) {
    return false;
  }
  if (state_ == LocState::GLOBAL) {
    return false;
  }
  state_ = LocState::GLOBAL;
  manual_global_ = manual;
  reject_streak_ = 0;
  global_fail_streak_ = 0;
  stable_tracking_streak_ = 0;
  has_mahal_soft_cand_ = false;
  anomaly_window_.clear();
  return true;
}

void LocalizerCore::set_global_fn(GlobalFn fn)
{
  global_fn_ = std::move(fn);
}

void LocalizerCore::set_global_multi_fn(GlobalMultiFn fn)
{
  global_multi_fn_ = std::move(fn);
}

void LocalizerCore::enable_builtin_global(
  bool enable, int beams_subsample, double ang_step, int n_hypotheses,
  double max_time_ms)
{
  builtin_global_enabled_ = enable;
  builtin_beams_sub_ = std::max(1, beams_subsample);
  builtin_ang_step_ = (std::isfinite(ang_step) && ang_step > 0.0) ? ang_step : 0.0;
  builtin_n_hyps_ = std::max(1, n_hypotheses);
  builtin_max_time_ms_ = (std::isfinite(max_time_ms) && max_time_ms > 0.0) ? max_time_ms : 0.0;
}

void LocalizerCore::on_odom(const Pose2 & odom_pose)
{
  if (!is_finite_pose(odom_pose)) {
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

void LocalizerCore::on_odom_unavailable()
{
  has_odom_ = false;
}

void LocalizerCore::on_imu_yaw(double integrated_yaw)
{
  on_imu_yaw(integrated_yaw, 0.0);
}

void LocalizerCore::on_imu_yaw(double integrated_yaw, double dt)
{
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

void LocalizerCore::on_imu_tilt(double roll_rad, double pitch_rad)
{
  if (!std::isfinite(roll_rad) || !std::isfinite(pitch_rad)) {
    return;
  }
  imu_roll_ = roll_rad;
  imu_pitch_ = pitch_rad;
  has_imu_tilt_ = true;
}

void LocalizerCore::set_external_anchor(
  const Pose2 & pose, double radius_m, double score_bonus)
{
  if (!is_finite_pose(pose) || !std::isfinite(radius_m) || radius_m <= 0.0 ||
    !std::isfinite(score_bonus) || score_bonus <= 0.0)
  {
    return;
  }
  external_anchor_pose_ = Pose2(pose.x, pose.y, wrap_angle(pose.theta));
  external_anchor_radius_m_ = radius_m;
  external_anchor_bonus_ = std::clamp(score_bonus, 0.0, 0.30);
  has_external_anchor_ = true;
}

void LocalizerCore::clear_external_anchor()
{
  has_external_anchor_ = false;
}

void LocalizerCore::on_imu_gyro(double wz, double dt)
{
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

Pose2 LocalizerCore::map_to_odom() const
{
  // 无里程计时 odom_at_last_scan_ 为单位位姿，断流期保持相对最后有效里程计的 TF 连续性
  return last_pose_ * odom_at_last_scan_.inverse();
}

void LocalizerCore::compute_motion_delta(
  Pose2 & delta, bool & imu_used, double & dt_imu,
  double * raw_odom_dyaw_out, double * raw_imu_dyaw_out)
{
  delta = Pose2{};
  imu_used = false;
  dt_imu = 0.0;
  double raw_odom_dyaw = 0.0;
  double raw_imu_dyaw = 0.0;

  if (has_odom_) {
    const Pose2 odom_now = last_odom_;
    if (first_fix_ || !hypotheses_.empty()) {
      delta = odom_at_last_scan_.inverse() * odom_now;
      raw_odom_dyaw = delta.theta;
    }
    odom_at_last_scan_ = odom_now;
  }

  if (cfg_.use_imu_yaw && has_imu_ && !imu_consumed_) {
    const double dth_raw = wrap_angle(imu_yaw_ - imu_yaw_at_last_scan_);
    raw_imu_dyaw = dth_raw;
    const double step_dt = imu_dt_accum_;
    imu_yaw_at_last_scan_ = imu_yaw_;
    imu_dt_accum_ = 0.0;
    imu_consumed_ = true;
    if (!imu_scale_guard_.tripped()) {
      dt_imu = step_dt;
      const double dth_corr = (dt_imu > 0.0) ?
        wrap_angle(dth_raw - gyro_bias_ * dt_imu) :
        dth_raw;
      delta.theta = dth_corr;
      imu_used = true;
    }
  }
  if (raw_odom_dyaw_out != nullptr) {
    *raw_odom_dyaw_out = raw_odom_dyaw;
  }
  if (raw_imu_dyaw_out != nullptr) {
    *raw_imu_dyaw_out = raw_imu_dyaw;
  }
}

namespace
{

void clamp_cov_upper_spd(Cov4 & P, const CoreConfig & cfg)
{
  const double cap_t = (cfg.max_pred_trans_var > 0.0 &&
    cfg.max_pred_trans_var >= cfg.min_pred_trans_var) ? cfg.max_pred_trans_var : 0.0;
  const double cap_r = (cfg.max_pred_rot_var > 0.0 &&
    cfg.max_pred_rot_var >= cfg.min_pred_rot_var) ? cfg.max_pred_rot_var : 0.0;
  const bool need_x = cap_t > 0.0 && P(0, 0) > cap_t;
  const bool need_y = cap_t > 0.0 && P(1, 1) > cap_t;
  const bool need_th = cap_r > 0.0 && P(2, 2) > cap_r;
  if (!need_x && !need_y && !need_th) {return;}
  Eigen::Vector4d d(1.0, 1.0, 1.0, 1.0);
  if (need_x) {d(0) = std::sqrt(cap_t / P(0, 0));}
  if (need_y) {d(1) = std::sqrt(cap_t / P(1, 1));}
  if (need_th) {d(2) = std::sqrt(cap_r / P(2, 2));}
  P = d.asDiagonal() * P * d.asDiagonal();
  P = 0.5 * (P + P.transpose());
}

}  // namespace

MatchOptions LocalizerCore::build_adaptive_match_options(
  bool odom_jump, bool imu_used, double dt_imu,
  double raw_dtrans, double raw_drot, const Cov4 & P4_pred) const
{
  MatchOptions active_opt = cfg_.match_opt;
  const double base_wlin = cfg_.match_opt.window_lin;
  const double base_wang = cfg_.match_opt.window_ang;
  if (odom_jump) {
    if (cfg_.adaptive_window && state_ == LocState::TRACKING && reject_streak_ == 0) {
      const double nq_t = raw_dtrans * cfg_.odom_trans_var_per_m +
        raw_drot * cfg_.odom_trans_var_per_rad;
      const double nq_r = raw_dtrans * cfg_.odom_rot_var_per_m +
        raw_drot * (imu_used ? cfg_.imu_rot_var_per_rad : cfg_.odom_rot_var_per_rad) +
        ((imu_used && dt_imu > 0.0) ? dt_imu * cfg_.imu_rot_var_per_rad : 0.0);
      const double base_p_var = std::max(0.0, std::max(P4_(0, 0), P4_(1, 1)));
      const double base_a_var = std::max(0.0, P4_(2, 2));
      const double n_pos_std = std::sqrt(
        std::max(
          cfg_.min_pred_trans_var,
          base_p_var + nq_t + raw_dtrans * raw_dtrans * base_a_var));
      const double n_ang_std = std::sqrt(
        std::max(cfg_.min_pred_rot_var, base_a_var + nq_r));
      active_opt.window_lin = std::clamp(
        3.5 * n_pos_std + 0.03, std::max(0.06, 0.55 * base_wlin), base_wlin);
      active_opt.window_ang = std::clamp(
        3.5 * n_ang_std + 0.02, std::max(0.04, 0.55 * base_wang), base_wang);
    }
  } else if (cfg_.adaptive_window) {
    const double pos_std = std::sqrt(
      std::max(0.0, std::max(P4_pred(0, 0), P4_pred(1, 1))));
    const double ang_std = std::sqrt(std::max(0.0, P4_pred(2, 2)));
    if (state_ == LocState::TRACKING && reject_streak_ == 0) {
      if (has_odom_) {
        active_opt.window_lin = std::clamp(
          3.5 * pos_std + 0.03, std::max(0.06, 0.55 * base_wlin), base_wlin);
        active_opt.window_ang = std::clamp(
          3.5 * ang_std + 0.02, std::max(0.04, 0.55 * base_wang), base_wang);
      }
    } else {
      const double streak_scale = 1.0 + 0.25 * std::min(reject_streak_, 8);
      const double max_wlin = std::min(0.50, std::max(base_wlin, 3.0 * base_wlin));
      const double max_wang = std::min(0.45, std::max(base_wang, 3.0 * base_wang));
      active_opt.window_lin = std::clamp(
        std::max(3.5 * pos_std + 0.05, streak_scale * base_wlin), base_wlin, max_wlin);
      active_opt.window_ang = std::clamp(
        std::max(3.5 * ang_std + 0.04, streak_scale * base_wang), base_wang, max_wang);
      constexpr double kMaxWideStepLin = 0.06;
      constexpr double kMaxWideStepAng = 0.04;
      if (active_opt.window_lin > 0.25 && cfg_.match_opt.step_lin > 0.0) {
        active_opt.step_lin = std::clamp(
          active_opt.window_lin / 10.0,
          cfg_.match_opt.step_lin,
          std::max(cfg_.match_opt.step_lin, kMaxWideStepLin));
      }
      if (active_opt.window_ang > 0.15 && cfg_.match_opt.step_ang > 0.0) {
        active_opt.step_ang = std::clamp(
          active_opt.window_ang / 15.0,
          cfg_.match_opt.step_ang,
          std::max(cfg_.match_opt.step_ang, kMaxWideStepAng));
      }
    }
  }
  return active_opt;
}

CoreOutput LocalizerCore::apply_ieskf_posterior(
  const Pose2 & pred, const FieldGnMatcher::IeskfResult & ieskf_res, CoreOutput & out)
{
  Eigen::Vector4d dx(
    ieskf_res.match.pose.x - pred.x,
    ieskf_res.match.pose.y - pred.y,
    wrap_angle(ieskf_res.match.pose.theta - pred.theta),
    ieskf_res.gyro_bias_delta);
  if (cfg_.max_update_trans > 0.0) {
    const double tn = std::hypot(dx(0), dx(1));
    if (tn > cfg_.max_update_trans) {
      const double sc = cfg_.max_update_trans / tn;
      dx(0) *= sc;
      dx(1) *= sc;
      out.diag.ekf_update_clamped = true;
    }
  }
  if (cfg_.max_update_rot > 0.0 && std::abs(dx(2)) > cfg_.max_update_rot) {
    dx(2) *= cfg_.max_update_rot / std::abs(dx(2));
    out.diag.ekf_update_clamped = true;
  }
  last_pose_ = Pose2(pred.x + dx(0), pred.y + dx(1), wrap_angle(pred.theta + dx(2)));
  const double max_b = std::max(0.0, cfg_.max_gyro_bias);
  if (out.diag.imu_scale_anomaly) {
    gyro_bias_ = 0.0;
  } else {
    const double raw_next_b = gyro_bias_ + dx(3);
    out.diag.gyro_bias_saturated = (max_b > 0.0 && std::abs(raw_next_b) > max_b + 1e-9);
    gyro_bias_ = std::clamp(raw_next_b, -max_b, max_b);
  }
  P4_ = 0.5 * (ieskf_res.posterior_P4 + ieskf_res.posterior_P4.transpose());
  reject_streak_ = 0;
  global_fail_streak_ = 0;
  has_mahal_soft_cand_ = false;
  ++stable_tracking_streak_;
  if (state_ == LocState::TRACKING && !hypotheses_.empty() &&
    stable_tracking_streak_ >= std::max(1, cfg_.hyp_confirm_frames))
  {
    clear_hypotheses();
  }
  out.pose = last_pose_;
  out.covariance = last_cov();
  out.state = state_;
  out.accepted = true;
  out.reject_streak = 0;
  first_fix_ = true;
  return out;
}

bool LocalizerCore::try_submap_native_ieskf(
  const Pose2 & pred, const Cov4 & P4_pred, const Scan & scan,
  const MatchOptions & opt, FieldGnMatcher::IeskfResult & out_res,
  bool & used_session_submap) const
{
  used_session_submap = false;
  const double min_sc = std::max(cfg_.min_score, cfg_.ieskf_fallback_min_score);
  const double min_in = std::max(cfg_.min_inlier_ratio, cfg_.ieskf_fallback_min_inlier);

  if (atlas_ && !atlas_->empty()) {
    // 边界容错：先查最近子图，未过门限时最多再尝试次近重叠子图
    const auto candidates = atlas_->findCandidateSubmaps(pred, 2u);
    for (const AtlasSubmap * sm : candidates) {
      if (sm == nullptr || sm->grid == nullptr || sm->grid->empty()) {
        continue;
      }
      const Pose2 prior_sm = sm->world_to_sm * pred;
      const double c = std::cos(sm->world_to_sm.theta);
      const double s = std::sin(sm->world_to_sm.theta);
      Eigen::Matrix4d J4 = Eigen::Matrix4d::Identity();
      J4(0, 0) = c;
      J4(0, 1) = -s;
      J4(1, 0) = s;
      J4(1, 1) = c;
      const Cov4 P4_sm = J4 * P4_pred * J4.transpose();

      const auto sm_res = sm->grid->matchScanIeskf(
        prior_sm, P4_sm, scan, opt, cfg_.ieskf_sdf_obs_var);
      if (sm_res.match.valid && sm_res.converged &&
        sm_res.match.score >= min_sc && sm_res.match.inlier_ratio >= min_in)
      {
        const Eigen::Matrix4d J4_inv = J4.transpose();
        const Eigen::Matrix3d J3_inv = J4_inv.topLeftCorner<3, 3>();
        out_res.match = sm_res.match;
        out_res.match.pose = sm->sm_to_world * sm_res.match.pose;
        out_res.match.covariance = J3_inv * sm_res.match.covariance * J3_inv.transpose();
        out_res.gyro_bias_delta = sm_res.gyro_bias_delta;
        out_res.posterior_P4 = J4_inv * sm_res.posterior_P4 * J4_inv.transpose();
        out_res.iterations = sm_res.iterations;
        out_res.converged = true;
        return true;
      }
    }
  }

  if (cfg_.enable_lifelong_session_submap) {
    const double sess_min_sc = std::max(cfg_.min_score, cfg_.lifelong_fallback_min_score);
    const std::array<const SubmapGrid *, 2> sess_grids{
      session_submap_.get(), prev_session_submap_.get()};
    for (const SubmapGrid * sg : sess_grids) {
      if (sg == nullptr || sg->numInserts() < 2) {
        continue;
      }
      const auto sess_res = sg->matchScanIeskf(
        pred, P4_pred, scan, opt, cfg_.ieskf_sdf_obs_var);
      if (sess_res.match.valid && sess_res.converged &&
        sess_res.match.score >= sess_min_sc &&
        sess_res.match.inlier_ratio >= cfg_.min_inlier_ratio)
      {
        out_res.match = sess_res.match;
        // 临时会话子图承接半静态变化区，后验协方差保守放大 1.5x 防漂移过度自信
        out_res.match.covariance = sess_res.match.covariance * 1.5;
        out_res.gyro_bias_delta = sess_res.gyro_bias_delta;
        out_res.posterior_P4 = sess_res.posterior_P4;
        out_res.posterior_P4.topLeftCorner<3, 3>() *= 1.5;
        out_res.iterations = sess_res.iterations;
        out_res.converged = true;
        used_session_submap = true;
        return true;
      }
    }
  }
  return false;
}

bool LocalizerCore::try_ieskf_fast_path(
  const Pose2 & pred, const Cov4 & P4_pred, const Scan & scan,
  const MatchOptions & opt, FieldGnMatcher::IeskfResult & out_res)
{
  bool used_session_submap = false;
  if ((atlas_ || cfg_.enable_lifelong_session_submap) &&
    try_submap_native_ieskf(pred, P4_pred, scan, opt, out_res, used_session_submap))
  {
    ++ieskf_direct_frames_;
    ++submap_ieskf_frames_;
    if (used_session_submap) {++lifelong_session_frames_;}
    return true;
  }
  out_res = FieldGnMatcher{}.matchIeskf(
    *field_, pred, P4_pred, scan, opt, cfg_.ieskf_sdf_obs_var);
  if (out_res.match.valid && out_res.converged &&
    out_res.match.score >= std::max(cfg_.min_score, cfg_.ieskf_fallback_min_score) &&
    out_res.match.inlier_ratio >=
      std::max(cfg_.min_inlier_ratio, cfg_.ieskf_fallback_min_inlier))
  {
    ++ieskf_direct_frames_;
    return true;
  }
  ++ieskf_fallback_frames_;
  return false;
}

std::shared_ptr<const SubmapGrid> LocalizerCore::session_submap_snapshot() const
{
  auto clean_copy = [](const std::shared_ptr<SubmapGrid> & g) -> std::shared_ptr<const SubmapGrid> {
      if (!g || g->numInserts() < 2) {
        return nullptr;
      }
      SubmapGrid tmp = *g;
      tmp.compressOnFreeze();
      return tmp.createCompressedCopy();
    };
  if (auto snap = clean_copy(session_submap_)) {
    return snap;
  }
  return clean_copy(prev_session_submap_);
}

std::shared_ptr<const SubmapGrid> LocalizerCore::take_completed_session_patch()
{
  auto out = std::move(completed_session_patch_);
  completed_session_patch_.reset();
  return out;
}

void LocalizerCore::update_session_submap(
  const Pose2 & pose, const Scan & scan, bool verified_by_static_map,
  double raw_score, double raw_inlier, double wall_vis, bool odom_jump)
{
  // 严格门控：仅在静态先验锚定、无里程计跳变且高置信 TRACKING 帧写入，杜绝绑架错位自强化
  if (!cfg_.enable_lifelong_session_submap || state_ != LocState::TRACKING ||
    scan.points.empty() || !verified_by_static_map || odom_jump || reject_streak_ > 0 ||
    raw_score < 0.60 || raw_inlier < 0.50 || wall_vis < 0.62)
  {
    return;
  }
  const int max_scans = std::max(5, cfg_.lifelong_submap_max_scans);
  const bool need_new = !session_submap_ || session_submap_->numInserts() >= max_scans;
  bool need_kf = need_new || !has_session_kf_;
  if (!need_kf) {
    const double dlin = std::hypot(
      pose.x - last_session_kf_pose_.x, pose.y - last_session_kf_pose_.y);
    const double dang = std::abs(wrap_angle(pose.theta - last_session_kf_pose_.theta));
    need_kf = (dlin >= cfg_.lifelong_keyframe_dist_m) ||
      (dang >= cfg_.lifelong_keyframe_ang_rad);
  }
  if (!need_kf) {
    return;
  }
  if (need_new) {
    if (session_submap_) {
      // 满窗轮转前执行动态鬼影净化，并生成在线补丁供 Pipeline 热更新 SubmapAtlas
      session_submap_->compressOnFreeze();
      completed_session_patch_ = session_submap_->createCompressedCopy();
      prev_session_submap_ = std::move(session_submap_);
    }
    SubmapConfig scfg;
    scfg.resolution = atlas_ ? atlas_->resolution() : (field_ ? field_->grid().resolution : 0.05);
    scfg.use_tsdf_matching = true;
    scfg.enable_dynamic_filter = true;
    session_submap_ = std::make_shared<SubmapGrid>(-1, Pose2{}, scfg);
  }
  session_submap_->insertScan(pose, scan);
  last_session_kf_pose_ = pose;
  has_session_kf_ = true;
}

void LocalizerCore::check_imu_scale_anomaly(
  double prev_theta, double matched_theta, double raw_imu_dyaw,
  double dt_imu, double raw_odom_dyaw, double inlier_ratio,
  Cov4 & P4_pred, FrameDiagnostics & diag)
{
  if (!cfg_.enable_imu_scale_guard || imu_scale_guard_.tripped()) {
    return;
  }
  const double scan_dyaw = wrap_angle(matched_theta - prev_theta);
  if (imu_scale_guard_.evaluate(
      scan_dyaw, raw_imu_dyaw, dt_imu, gyro_bias_,
      has_odom_, raw_odom_dyaw, inlier_ratio))
  {
    gyro_bias_ = 0.0;
    P4_.row(3).setZero();
    P4_.col(3).setZero();
    P4_(3, 3) = cfg_.gyro_bias_init_var;
    P4_pred.row(3).setZero();
    P4_pred.col(3).setZero();
    P4_pred(3, 3) = cfg_.gyro_bias_init_var;
    diag.imu_scale_anomaly = true;
  }
}

CoreOutput LocalizerCore::on_scan(const Scan & scan)
{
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
  for (const auto & pt : scan.points) {
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      all_finite = false;
      break;
    }
  }
  Scan filtered_scan;
  const Scan * active_scan = &scan;
  if (!all_finite) {
    filtered_scan.points.reserve(scan.points.size());
    for (const auto & pt : scan.points) {
      if (std::isfinite(pt.x()) && std::isfinite(pt.y())) {
        filtered_scan.points.push_back(pt);
      }
    }
    active_scan = &filtered_scan;
  }

  // ---------- UNINIT / LOST / GLOBAL：尝试多假设验证或全局搜索 ----------
  if (state_ == LocState::UNINIT || state_ == LocState::LOST ||
    state_ == LocState::GLOBAL)
  {
    handle_recovery_scan(*active_scan, out);
    return out;
  }

  // ---------- 预测：SE(2) + 陀螺零偏 4D EKF 预测 ----------
  Pose2 delta{};
  bool imu_used = false;
  double dt_imu = 0.0;
  double raw_odom_dyaw = 0.0;
  double raw_imu_dyaw = 0.0;
  compute_motion_delta(delta, imu_used, dt_imu, &raw_odom_dyaw, &raw_imu_dyaw);

  // /odom 瞬时跳变/断流突变防护：单周期增量超过物理合理上限时，
  // 保留里程计先验以兼容真实长步长/断流位移，但自动膨胀过程噪声、放宽搜窗，
  // 且当里程计先验匹配不佳时自动回退至无里程计静止先验 last_pose_ 兜底。
  const double raw_dtrans = std::hypot(delta.x, delta.y);
  const double raw_drot = std::abs(delta.theta);
  const bool odom_noise_enabled =
    cfg_.odom_trans_var_per_m > 0.0 || cfg_.odom_rot_var_per_rad > 0.0;
  const bool odom_trans_jump = has_odom_ && first_fix_ && odom_noise_enabled &&
    cfg_.odom_jump_max_trans > 0.0 && raw_dtrans > cfg_.odom_jump_max_trans;
  const bool odom_rot_jump = has_odom_ && first_fix_ && !imu_used && odom_noise_enabled &&
    cfg_.odom_jump_max_rot > 0.0 && raw_drot > cfg_.odom_jump_max_rot;
  const bool odom_jump = odom_trans_jump || odom_rot_jump;

  const double th = last_pose_.theta;
  const double c = std::cos(th);
  const double s = std::sin(th);
  Pose2 pred = first_fix_ ?
    Pose2(
      last_pose_.x + c * delta.x - s * delta.y,
      last_pose_.y + s * delta.x + c * delta.y,
      wrap_angle(th + delta.theta)) :
    last_pose_;

  // 4×4 状态转移雅可比 F4（航向不确定性向 x,y 传播；IMU 零偏向航向传播）
  Eigen::Matrix4d F4 = Eigen::Matrix4d::Identity();
  if (first_fix_) {
    F4(0, 2) = -(delta.x * s + delta.y * c);
    F4(1, 2) = delta.x * c - delta.y * s;
    if (imu_used && dt_imu > 0.0) {
      F4(2, 3) = -dt_imu;
    }
  }

  // 过程噪声 Q4：本体系噪声经 G 旋转至 map 系 + 陀螺零偏随机游走
  double q_trans = 0.0;
  double q_rot = 0.0;
  if (has_odom_ && !odom_jump) {
    const double dtrans = std::hypot(delta.x, delta.y);
    const double drot = std::abs(delta.theta);
    q_trans = dtrans * cfg_.odom_trans_var_per_m + drot * cfg_.odom_trans_var_per_rad;
    q_rot = dtrans * cfg_.odom_rot_var_per_m +
      drot * (imu_used ? cfg_.imu_rot_var_per_rad : cfg_.odom_rot_var_per_rad);
    if (imu_used && dt_imu > 0.0) {
      q_rot += dt_imu * cfg_.imu_rot_var_per_rad;
    }
  } else if (odom_jump) {
    const double dtrans = std::hypot(delta.x, delta.y);
    const double drot = std::abs(delta.theta);
    q_trans = std::max(
      std::max(0.0, cfg_.odomless_trans_var),
      dtrans * cfg_.odom_trans_var_per_m + drot * cfg_.odom_trans_var_per_rad +
      0.25 * raw_dtrans * raw_dtrans);
    q_rot = imu_used ?
      (drot * cfg_.imu_rot_var_per_rad + dt_imu * cfg_.imu_rot_var_per_rad) :
      std::max(
        std::max(0.0, cfg_.odomless_rot_var),
        dtrans * cfg_.odom_rot_var_per_m + drot * cfg_.odom_rot_var_per_rad +
        0.25 * raw_drot * raw_drot);
  } else {
    q_trans = std::max(0.0, cfg_.odomless_trans_var);
    q_rot = imu_used ?
      (std::abs(delta.theta) * cfg_.imu_rot_var_per_rad + dt_imu * cfg_.imu_rot_var_per_rad) :
      std::max(0.0, cfg_.odomless_rot_var);
  }

  Eigen::Matrix3d G = Eigen::Matrix3d::Identity();
  G(0, 0) = c;
  G(0, 1) = -s;
  G(1, 0) = s;
  G(1, 1) = c;
  Eigen::Matrix3d Q_body = Eigen::Matrix3d::Zero();
  Q_body(0, 0) = q_trans;
  Q_body(1, 1) = q_trans;
  Q_body(2, 2) = q_rot;
  // 速度耦合时序抖动噪声 Q_sync = (σ_t/Δt)² · Δu · Δuᵀ：静止时严格为 0，高速/急转时仅沿运动矢量放宽
  if (has_odom_ && cfg_.sync_jitter_ratio > 0.0 &&
    (cfg_.odom_trans_var_per_m > 0.0 || cfg_.odom_rot_var_per_rad > 0.0))
  {
    const double s2 = cfg_.sync_jitter_ratio * cfg_.sync_jitter_ratio;
    const Eigen::Vector3d du(delta.x, delta.y, delta.theta);
    Q_body += s2 * (du * du.transpose());
  }

  Eigen::Matrix4d Q4 = Eigen::Matrix4d::Zero();
  Q4.topLeftCorner<3, 3>() = G * Q_body * G.transpose();
  // MapPrior 退化区前瞻整形：进入走廊/单墙低可定位区时，
  // 仅沿退化主轴温和放宽过程不确定度，横向强轴保持紧锁
  if (cfg_.use_map_prior && has_odom_ && q_trans > 0.0) {
    const LocalMapPrior mp = field_->queryPrior(pred.x, pred.y);
    if (mp.localizability < 0.15) {
      const double deg_ratio = 1.0 - mp.localizability / 0.15;
      const double q_deg = 0.5 * deg_ratio * q_trans;
      Q4.topLeftCorner<2, 2>() +=
        q_deg * (mp.degenerate_axis * mp.degenerate_axis.transpose());
    }
  }
  if (imu_used && dt_imu > 0.0) {
    Q4(3, 3) = std::max(0.0, cfg_.gyro_bias_rw_var_per_s) * dt_imu;
  }

  Cov4 P4_pred = F4 * P4_ * F4.transpose() + Q4;
  if (cfg_.min_pred_trans_var > 0.0) {
    P4_pred(0, 0) = std::max(P4_pred(0, 0), cfg_.min_pred_trans_var);
    P4_pred(1, 1) = std::max(P4_pred(1, 1), cfg_.min_pred_trans_var);
  }
  if (cfg_.min_pred_rot_var > 0.0) {
    P4_pred(2, 2) = std::max(P4_pred(2, 2), cfg_.min_pred_rot_var);
  }
  P4_pred = 0.5 * (P4_pred + P4_pred.transpose());

  // ---------- 协方差驱动自适应搜窗 + 匹配 ----------
  auto adapt_wide_coarse_step = [](MatchOptions & opt, const MatchOptions & base) {
      constexpr double kMaxWideStepLin = 0.06;
      constexpr double kMaxWideStepAng = 0.04;
      if (opt.window_lin > 0.25 && base.step_lin > 0.0) {
        opt.step_lin = std::clamp(
          opt.window_lin / 10.0, base.step_lin, std::max(base.step_lin, kMaxWideStepLin));
      }
      if (opt.window_ang > 0.15 && base.step_ang > 0.0) {
        opt.step_ang = std::clamp(
          opt.window_ang / 15.0, base.step_ang, std::max(base.step_ang, kMaxWideStepAng));
      }
    };
  MatchOptions active_opt = build_adaptive_match_options(
    odom_jump, imu_used, dt_imu, raw_dtrans, raw_drot, P4_pred);
  const double base_wlin = cfg_.match_opt.window_lin;
  const double base_wang = cfg_.match_opt.window_ang;
  MatchResult mr;
  bool used_ieskf = false;
  FieldGnMatcher::IeskfResult ieskf_res;
  const bool tilt_guarded =
    has_imu_tilt_ &&
    (cfg_.max_tilt_rad > 0.0) &&
    (std::hypot(imu_roll_, imu_pitch_) > cfg_.max_tilt_rad);
  const std::uint64_t prev_lifelong_frames = lifelong_session_frames_;
  const bool try_ieskf =
    cfg_.enable_ieskf_tracking && first_fix_ && !odom_jump && !tilt_guarded &&
    state_ == LocState::TRACKING && raw_drot <= 0.15;
  if (try_ieskf && try_ieskf_fast_path(pred, P4_pred, *active_scan, active_opt, ieskf_res)) {
    mr = ieskf_res.match;
    used_ieskf = true;
  }
  if (!used_ieskf) {
    mr = matcher_->match(*field_, pred, *active_scan, active_opt);
  }
  auto is_mr_finite = [](const MatchResult & r) {
      return r.valid &&
             is_finite_pose(r.pose) &&
             std::isfinite(r.score) &&
             std::isfinite(r.inlier_ratio) &&
             r.covariance.allFinite();
    };
  bool odom_jump_fallback = false;
  ScanObservation obs;
  bool obs_evaluated = false;
  if (odom_jump && first_fix_) {
    const bool narrow_in_box = is_mr_finite(mr) &&
      mr.score >= cfg_.min_score &&
      mr.inlier_ratio >= cfg_.min_inlier_ratio &&
      std::hypot(mr.pose.x - pred.x, mr.pose.y - pred.y) <= active_opt.window_lin + 1e-6 &&
      std::abs(wrap_angle(mr.pose.theta - pred.theta)) <= active_opt.window_ang + 1e-6;
    bool narrow_ok = false;
    if (narrow_in_box) {
      obs = evaluate_observation(
        *field_, mr.pose, *active_scan, mr.score, mr.inlier_ratio,
        cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
      obs_evaluated = true;
      const double probe_min_score = std::max(cfg_.min_score, 0.70);
      const double probe_min_inlier = std::max(cfg_.min_inlier_ratio, 0.70);
      narrow_ok = (obs.wall_visibility >= cfg_.min_wall_visibility) &&
        (obs.static_score >= probe_min_score) &&
        (obs.static_inlier >= probe_min_inlier);
    }
    if (!narrow_ok) {
      obs_evaluated = false;
      MatchOptions wide_opt = cfg_.match_opt;
      wide_opt.window_lin = std::clamp(
        std::max(2.0 * base_wlin, raw_dtrans + 0.10), base_wlin, 0.60);
      wide_opt.window_ang = std::clamp(
        std::max(2.0 * base_wang, raw_drot + 0.10), base_wang, 0.60);
      adapt_wide_coarse_step(wide_opt, cfg_.match_opt);
      active_opt = wide_opt;

      const MatchResult mr_wide = matcher_->match(*field_, pred, *active_scan, wide_opt);
      if (is_mr_finite(mr_wide) && (!is_mr_finite(mr) || mr_wide.score >= mr.score)) {
        mr = mr_wide;
      }
      const bool pred_ok = is_mr_finite(mr) &&
        mr.score >= cfg_.min_score &&
        mr.inlier_ratio >= cfg_.min_inlier_ratio &&
        std::hypot(mr.pose.x - pred.x, mr.pose.y - pred.y) <= wide_opt.window_lin;
      if (!pred_ok) {
        const MatchResult fb = matcher_->match(*field_, last_pose_, *active_scan, wide_opt);
        if (is_mr_finite(fb) &&
          (!is_mr_finite(mr) || fb.score > mr.score + 0.05 ||
          std::hypot(fb.pose.x - last_pose_.x, fb.pose.y - last_pose_.y) <
          std::hypot(mr.pose.x - pred.x, mr.pose.y - pred.y)))
        {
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
    obs = evaluate_observation(
      *field_, mr.pose, *active_scan, mr.score, mr.inlier_ratio,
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
      gate_cov = std::isfinite(min_eig) && (min_eig > 0.0) &&
        (min_eig < cfg_.max_cov_eig);
      if (gate_cov) {
        // 用 2x2 平移子块条件数（量纲统一为 m²）判断几何退化，避免 m² 与 rad² 混算
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es_xy(R.topLeftCorner<2, 2>());
        if (es_xy.info() == Eigen::Success && es_xy.eigenvalues().size() == 2) {
          const double xy_min = es_xy.eigenvalues().minCoeff();
          const double xy_max = es_xy.eigenvalues().maxCoeff();
          if (std::isfinite(xy_min) && std::isfinite(xy_max) && xy_min > 1e-12) {
            cov_cond = xy_max / xy_min;
            out.diag.cov_max_trans_sigma_m = std::sqrt(std::max(0.0, xy_max));
            if (cfg_.longitudinal_degrade_sigma_m > 0.0 &&
              cov_cond > 4.0 &&
              out.diag.cov_max_trans_sigma_m >= cfg_.longitudinal_degrade_sigma_m)
            {
              out.diag.longitudinal_degraded = true;
            }
            if (cfg_.use_intensity_frontend && cov_cond > 12.5) {
              apply_intensity_corridor_refine(
                intensity_layer_.get(), *active_scan, cfg_.intensity_frontend,
                es_xy.eigenvectors().col(1), xy_max, mr.pose, R);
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
    innov = Eigen::Vector3d(
      mr.pose.x - pred.x,
      mr.pose.y - pred.y,
      wrap_angle(mr.pose.theta - pred.theta));
    if (eval_mahal_ldlt(P4_pred.topLeftCorner<3, 3>() + R, innov, S, ldlt, mahal_val)) {
      gate_mahal = mahal_val < cfg_.mahal_gate;
    }
  }

  // 高几何置信度且非退化下的 kMahal 软门控：
  // 仅当其余四门全通过、几何贴合极佳且匹配非退化（排除对称走廊沿墙滑移），
  // 且连续两帧确认落入同一里程计外推局部吸引盆后，才软膨胀 P4_pred 放行，根治静止/高漂移误拒锁死
  const bool high_geom_conf = mr_finite && gate_wall && gate_inlier && gate_score &&
    gate_cov &&
    (track_score >= cfg_.mahal_soft_min_score) &&
    (track_inlier >= cfg_.mahal_soft_min_inlier) &&
    (obs.wall_visibility >= 0.99) &&
    (cov_cond <= cfg_.mahal_soft_max_cond);
  const double max_local_xy = std::min(0.75, std::max(0.50, 2.0 * active_opt.window_lin));
  const double max_local_th = std::min(0.60, std::max(0.35, 2.0 * active_opt.window_ang));
  constexpr double kSameBasinMaxXy = 0.15;
  constexpr double kSameBasinMaxTh = 0.12;
  const bool same_soft_basin = mr_finite && has_mahal_soft_cand_ &&
    std::hypot(
    mr.pose.x - mahal_soft_cand_pose_.x,
    mr.pose.y - mahal_soft_cand_pose_.y) <= kSameBasinMaxXy &&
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
    if (!gate_wall) {reject_flags |= GateFlag::kWallPhys;}
    if (!gate_inlier) {reject_flags |= GateFlag::kInlier;}
    if (!gate_score) {reject_flags |= GateFlag::kScore;}
    if (!gate_cov) {reject_flags |= GateFlag::kCov;}
    if (!gate_mahal) {reject_flags |= GateFlag::kMahal;}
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

  const bool accept = mr_finite && gate_wall && gate_inlier && gate_score &&
    gate_mahal && gate_cov;

  if (first_fix_ && imu_used && mr_finite && gate_wall && gate_inlier && gate_score) {
    check_imu_scale_anomaly(
      th, mr.pose.theta, raw_imu_dyaw, dt_imu, raw_odom_dyaw,
      mr.inlier_ratio, P4_pred, out.diag);
  }

  // 滑动窗口异常监测（绑架主动触发）：仅将匹配失效、极低分或得分与内点率均不达标
  // 视作绑架异常；高分高内点率但仅因马氏门控拒绝属于正常局部抖动/转弯，绝非绑架。
  const bool is_anomaly = !accept &&
    (!mr_finite || !gate_wall || track_score < cfg_.anomaly_low_score ||
    (!gate_inlier && !gate_score));
  record_anomaly(is_anomaly);

  if (accept && used_ieskf) {
    const bool used_sess_only = (lifelong_session_frames_ > prev_lifelong_frames);
    CoreOutput res = apply_ieskf_posterior(pred, ieskf_res, out);
    severe_kidnap_streak_ = 0;
    if (res.state == LocState::TRACKING) {
      degraded_streak_ = 0;
  severe_kidnap_streak_ = 0;
    } else if (res.state == LocState::DEGRADED) {
      ++degraded_streak_;
    }
    update_session_submap(
      last_pose_, *active_scan, !used_sess_only,
      out.diag.raw_score, out.diag.raw_inlier, out.diag.wall_visibility, odom_jump);
    return res;
  }

  if (accept) {
    // ---------- 各向异性 4D Joseph 形式 EKF 更新 ----------
    // H = [I_3 | 0], K4 = P4_pred * H^T * S^{-1} = (S^{-1} * H * P4_pred)^T
    const Eigen::Matrix<double, 3, 4> S_inv_HP = ldlt.solve(P4_pred.topRows<3>());
    if (ldlt.info() == Eigen::Success && S_inv_HP.allFinite()) {
      const Eigen::Matrix<double, 4, 3> K4 = S_inv_HP.transpose();
      Eigen::Vector4d dx = K4 * innov;
      double scale_xy = 1.0;
      double scale_th = 1.0;

      if (cfg_.max_update_trans > 0.0) {
        const double tn = std::hypot(dx(0), dx(1));
        if (tn > cfg_.max_update_trans) {
          scale_xy = cfg_.max_update_trans / tn;
          dx(0) *= scale_xy; dx(1) *= scale_xy; out.diag.ekf_update_clamped = true;
        }
      }
      if (cfg_.max_update_rot > 0.0 && std::abs(dx(2)) > cfg_.max_update_rot) {
        scale_th = cfg_.max_update_rot / std::abs(dx(2));
        dx(2) *= scale_th; out.diag.ekf_update_clamped = true;
      }
      last_pose_ = Pose2(pred.x + dx(0), pred.y + dx(1), wrap_angle(pred.theta + dx(2)));
      const double max_b = std::max(0.0, cfg_.max_gyro_bias);
      double scale_b = 1.0;
      if (out.diag.imu_scale_anomaly) {
        gyro_bias_ = 0.0;
        scale_b = 0.0;
      } else {
        const double raw_next_b = gyro_bias_ + dx(3);
        const double next_b = std::clamp(raw_next_b, -max_b, max_b);
        out.diag.gyro_bias_saturated = (max_b > 0.0 && std::abs(raw_next_b) > max_b + 1e-9);
        if (std::abs(dx(3)) > 1e-12) {
          scale_b = std::clamp((next_b - gyro_bias_) / dx(3), 0.0, 1.0);
        }
        gyro_bias_ = next_b;
      }

      // 步长/零偏限幅时按实际生效比例缩放增益再做 Joseph 更新，避免协方差过度收缩
      Eigen::Matrix<double, 4, 3> K_eff = K4;
      K_eff.row(0) *= scale_xy;
      K_eff.row(1) *= scale_xy;
      K_eff.row(2) *= scale_th;
      K_eff.row(3) *= scale_b;

      Eigen::Matrix<double, 3, 4> H = Eigen::Matrix<double, 3, 4>::Zero();
      H.leftCols<3>() = Eigen::Matrix3d::Identity();
      const Eigen::Matrix4d I_KH = Eigen::Matrix4d::Identity() - K_eff * H;
      P4_ = I_KH * P4_pred * I_KH.transpose() + K_eff * R * K_eff.transpose();
      P4_ = 0.5 * (P4_ + P4_.transpose());

      reject_streak_ = 0;
      global_fail_streak_ = 0;
      has_mahal_soft_cand_ = false;
      ++stable_tracking_streak_;
      if (state_ != LocState::DEGRADED ||
        stable_tracking_streak_ >= std::max(1, cfg_.recover_confirm_frames))
      {
        state_ = LocState::TRACKING;
      }
      if (state_ == LocState::TRACKING && !hypotheses_.empty() &&
        stable_tracking_streak_ >= std::max(1, cfg_.hyp_confirm_frames))
      {
        clear_hypotheses();
      }
      out.pose = last_pose_;
      out.covariance = last_cov();
      out.state = state_;
      out.accepted = true;
      out.reject_streak = 0;
      first_fix_ = true;
      severe_kidnap_streak_ = 0;
      if (state_ == LocState::TRACKING) {
        degraded_streak_ = 0;
  severe_kidnap_streak_ = 0;
      } else if (state_ == LocState::DEGRADED) {
        ++degraded_streak_;
      }
      update_session_submap(
        last_pose_, *active_scan, true,
        out.diag.raw_score, out.diag.raw_inlier, out.diag.wall_visibility, odom_jump);
      return out;
    }
    out.diag.ekf_solve_failed = true;
  }

  return finalize_rejected_frame(
    pred, P4_pred, *active_scan, delta, high_geom_conf, gate_mahal,
    innov, max_local_xy, max_local_th, mr.pose, out);
}

CoreOutput LocalizerCore::finalize_rejected_frame(
  const Pose2 & pred, const Cov4 & P4_pred, const Scan & active_scan,
  const Pose2 & delta, bool high_geom_conf, bool gate_mahal,
  const Eigen::Vector3d & innov, double max_local_xy, double max_local_th,
  const Pose2 & mr_pose, CoreOutput & out)
{
  // ---------- 拒绝分支：纯预测外推 + 状态降级 + 多假设/绑架检测 ----------
  last_pose_ = pred;
  P4_ = P4_pred;
  clamp_cov_upper_spd(P4_, cfg_);
  // 仅记录高几何置信度且非退化的局部吸引盆候选，供下一帧同盆地确认后软放行；
  // 绝不对低置信度/遮挡/退化 kMahal 拒帧执行无界秩 1 协方差膨胀，避免 P4_ 被错峰毒化导致单帧误跳
  if (high_geom_conf && !gate_mahal &&
    std::hypot(innov(0), innov(1)) <= max_local_xy &&
    std::abs(innov(2)) <= max_local_th)
  {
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
  if ((state_ == LocState::DEGRADED || state_ == LocState::LOST) &&
    !hypotheses_.empty())
  {
    if (try_promote_hypotheses(active_scan, delta, out)) {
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
  const bool severe_kidnap = (cfg_.severe_kidnap_frames > 0 &&
    severe_kidnap_streak_ >= cfg_.severe_kidnap_frames);
  const bool degraded_stuck = (state_ == LocState::DEGRADED &&
    cfg_.degraded_to_global_frames > 0 &&
    degraded_streak_ >= cfg_.degraded_to_global_frames);

  // 主动绑架检测：连续穿墙硬矛盾、持续 DEGRADED 无法自愈或滑动窗口异常超限 → 触发 GLOBAL
  if (severe_kidnap || degraded_stuck ||
    (cfg_.anomaly_window > 0 && cfg_.anomaly_bad_threshold > 0 &&
    anomaly_count() >= cfg_.anomaly_bad_threshold))
  {
    state_ = LocState::GLOBAL;
    out.diag.kidnap_triggered = true;
    manual_global_ = false;
    reject_streak_ = 0;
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
