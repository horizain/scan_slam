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

#include "scan_slam/localizer/localizer_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <utility>

#include "localizer_core_internal.hpp"

namespace sloc
{

using detail::clamp_cov_upper_spd;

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
  // A dense, occluded scan can explain the prior even when the raw ratio
  // would send it to a different peak in the correlative search.
  if (has_odom_ && cfg_.use_visibility_check && out_res.match.valid && out_res.converged &&
    out_res.match.inlier_ratio >= 0.35 && scan.points.size() >= 160)
  {
    const auto & mr = out_res.match;
    const auto obs = detail::evaluate_observation(
      *field_, mr.pose, scan, mr.score, mr.inlier_ratio, opt.inlier_gate, true);
    if (obs.wall_visibility >= cfg_.min_wall_visibility &&
      obs.static_score >= std::max(cfg_.min_score, cfg_.ieskf_fallback_min_score) &&
      obs.static_inlier >= std::max(cfg_.min_inlier_ratio, cfg_.ieskf_fallback_min_inlier))
    {
      ++ieskf_direct_frames_;
      return true;
    }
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

LocalizerCore::PredictionStep LocalizerCore::predict_pose_and_cov()
{
  PredictionStep ps;
  compute_motion_delta(
    ps.delta, ps.imu_used, ps.dt_imu, &ps.raw_odom_dyaw, &ps.raw_imu_dyaw);

  // /odom 瞬时跳变/断流突变防护：单周期增量超过物理合理上限时，
  // 保留里程计先验以兼容真实长步长/断流位移，但自动膨胀过程噪声、放宽搜窗，
  // 且当里程计先验匹配不佳时自动回退至无里程计静止先验 last_pose_ 兜底。
  ps.raw_dtrans = std::hypot(ps.delta.x, ps.delta.y);
  ps.raw_drot = std::abs(ps.delta.theta);
  const bool odom_noise_enabled =
    cfg_.odom_trans_var_per_m > 0.0 || cfg_.odom_rot_var_per_rad > 0.0;
  const bool odom_trans_jump = has_odom_ && first_fix_ && odom_noise_enabled &&
    cfg_.odom_jump_max_trans > 0.0 && ps.raw_dtrans > cfg_.odom_jump_max_trans;
  const bool odom_rot_jump = has_odom_ && first_fix_ && !ps.imu_used && odom_noise_enabled &&
    cfg_.odom_jump_max_rot > 0.0 && ps.raw_drot > cfg_.odom_jump_max_rot;
  ps.odom_jump = odom_trans_jump || odom_rot_jump;

  ps.prev_theta = last_pose_.theta;
  const double c = std::cos(ps.prev_theta);
  const double s = std::sin(ps.prev_theta);
  ps.pred = first_fix_ ?
    Pose2(
      last_pose_.x + c * ps.delta.x - s * ps.delta.y,
      last_pose_.y + s * ps.delta.x + c * ps.delta.y,
      wrap_angle(ps.prev_theta + ps.delta.theta)) :
    last_pose_;

  // 4×4 状态转移雅可比 F4（航向不确定性向 x,y 传播；IMU 零偏向航向传播）
  Eigen::Matrix4d F4 = Eigen::Matrix4d::Identity();
  if (first_fix_) {
    F4(0, 2) = -(ps.delta.x * s + ps.delta.y * c);
    F4(1, 2) = ps.delta.x * c - ps.delta.y * s;
    if (ps.imu_used && ps.dt_imu > 0.0) {
      F4(2, 3) = -ps.dt_imu;
    }
  }

  // 过程噪声 Q4：本体系噪声经 G 旋转至 map 系 + 陀螺零偏随机游走
  double q_trans = 0.0;
  double q_rot = 0.0;
  if (has_odom_ && !ps.odom_jump) {
    q_trans = ps.raw_dtrans * cfg_.odom_trans_var_per_m + ps.raw_drot * cfg_.odom_trans_var_per_rad;
    q_rot = ps.raw_dtrans * cfg_.odom_rot_var_per_m +
      ps.raw_drot * (ps.imu_used ? cfg_.imu_rot_var_per_rad : cfg_.odom_rot_var_per_rad);
    if (ps.imu_used && ps.dt_imu > 0.0) {
      q_rot += ps.dt_imu * cfg_.imu_rot_var_per_rad;
    }
  } else if (ps.odom_jump) {
    q_trans = std::max(
      std::max(0.0, cfg_.odomless_trans_var),
      ps.raw_dtrans * cfg_.odom_trans_var_per_m + ps.raw_drot * cfg_.odom_trans_var_per_rad +
      0.25 * ps.raw_dtrans * ps.raw_dtrans);
    q_rot = ps.imu_used ?
      (ps.raw_drot * cfg_.imu_rot_var_per_rad + ps.dt_imu * cfg_.imu_rot_var_per_rad) :
      std::max(
        std::max(0.0, cfg_.odomless_rot_var),
        ps.raw_dtrans * cfg_.odom_rot_var_per_m + ps.raw_drot * cfg_.odom_rot_var_per_rad +
        0.25 * ps.raw_drot * ps.raw_drot);
  } else {
    q_trans = std::max(0.0, cfg_.odomless_trans_var);
    q_rot = ps.imu_used ?
      (ps.raw_drot * cfg_.imu_rot_var_per_rad + ps.dt_imu * cfg_.imu_rot_var_per_rad) :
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
    const Eigen::Vector3d du(ps.delta.x, ps.delta.y, ps.delta.theta);
    Q_body += s2 * (du * du.transpose());
  }

  Eigen::Matrix4d Q4 = Eigen::Matrix4d::Zero();
  Q4.topLeftCorner<3, 3>() = G * Q_body * G.transpose();
  // MapPrior 退化区前瞻整形：进入走廊/单墙低可定位区时，
  // 仅沿退化主轴温和放宽过程不确定度，横向强轴保持紧锁
  if (cfg_.use_map_prior && has_odom_ && q_trans > 0.0) {
    const LocalMapPrior mp = field_->queryPrior(ps.pred.x, ps.pred.y);
    if (mp.localizability < 0.15) {
      const double deg_ratio = 1.0 - mp.localizability / 0.15;
      const double q_deg = 0.5 * deg_ratio * q_trans;
      Q4.topLeftCorner<2, 2>() +=
        q_deg * (mp.degenerate_axis * mp.degenerate_axis.transpose());
    }
  }
  if (ps.imu_used && ps.dt_imu > 0.0) {
    Q4(3, 3) = std::max(0.0, cfg_.gyro_bias_rw_var_per_s) * ps.dt_imu;
  }

  ps.P4_pred = F4 * P4_ * F4.transpose() + Q4;
  if (cfg_.min_pred_trans_var > 0.0) {
    ps.P4_pred(0, 0) = std::max(ps.P4_pred(0, 0), cfg_.min_pred_trans_var);
    ps.P4_pred(1, 1) = std::max(ps.P4_pred(1, 1), cfg_.min_pred_trans_var);
  }
  if (cfg_.min_pred_rot_var > 0.0) {
    ps.P4_pred(2, 2) = std::max(ps.P4_pred(2, 2), cfg_.min_pred_rot_var);
  }
  ps.P4_pred = 0.5 * (ps.P4_pred + ps.P4_pred.transpose());
  return ps;
}

bool LocalizerCore::apply_ekf_posterior(
  const Pose2 & pred, const Cov4 & P4_pred, const Eigen::Vector3d & innov,
  const Cov3 & R, const Eigen::LDLT<Cov3> & ldlt, bool odom_jump,
  const Scan & active_scan, CoreOutput & out)
{
  // ---------- 各向异性 4D Joseph 形式 EKF 更新 ----------
  // H = [I_3 | 0], K4 = P4_pred * H^T * S^{-1} = (S^{-1} * H * P4_pred)^T
  const Eigen::Matrix<double, 3, 4> S_inv_HP = ldlt.solve(P4_pred.topRows<3>());
  if (ldlt.info() != Eigen::Success || !S_inv_HP.allFinite()) {
    return false;
  }
  const Eigen::Matrix<double, 4, 3> K4 = S_inv_HP.transpose();
  Eigen::Vector4d dx = K4 * innov;
  double scale_xy = 1.0;
  double scale_th = 1.0;

  if (cfg_.max_update_trans > 0.0) {
    const double tn = std::hypot(dx(0), dx(1));
    if (tn > cfg_.max_update_trans) {
      scale_xy = cfg_.max_update_trans / tn;
      dx(0) *= scale_xy;
      dx(1) *= scale_xy;
      out.diag.ekf_update_clamped = true;
    }
  }
  if (cfg_.max_update_rot > 0.0 && std::abs(dx(2)) > cfg_.max_update_rot) {
    scale_th = cfg_.max_update_rot / std::abs(dx(2));
    dx(2) *= scale_th;
    out.diag.ekf_update_clamped = true;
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
  // A retry can maintain an existing lock but cannot confirm a new one
  // or eliminate competing hypotheses.
  if (out.diag.scan_reference || out.diag.balanced_scan) {
    stable_tracking_streak_ = 0;
  } else {
    ++stable_tracking_streak_;
  }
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
  } else if (state_ == LocState::DEGRADED) {
    ++degraded_streak_;
  }
  if (!out.diag.scan_reference && !out.diag.balanced_scan) {
    update_session_submap(
      last_pose_, active_scan, true,
      out.diag.raw_score, out.diag.raw_inlier, out.diag.wall_visibility, odom_jump);
  }
  return true;
}

}  // namespace sloc
