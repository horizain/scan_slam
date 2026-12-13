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

#include "scan_slam/common/online_calib_monitor.hpp"

#include <algorithm>
#include <cmath>

namespace sloc
{

OnlineCalibMonitor::OnlineCalibMonitor(OnlineCalibConfig cfg)
: cfg_(cfg)
{
  st_.enabled = cfg_.enabled;
}

void OnlineCalibMonitor::set_config(const OnlineCalibConfig & cfg)
{
  const bool was_enabled = cfg_.enabled;
  cfg_ = cfg;
  st_.enabled = cfg_.enabled;
  if (!cfg_.enabled) {
    break_continuity();
    st_.alarm = CalibAlarm::kNone;
    odom_alarm_streak_ = 0;
    ext_alarm_streak_ = 0;
  } else if (!was_enabled) {
    break_continuity();
  }
}

void OnlineCalibMonitor::reset()
{
  has_prev_ = false;
  s_oo_lin_ = 0.0;
  s_ol_lin_ = 0.0;
  s_oo_ang_ = 0.0;
  s_ol_ang_ = 0.0;
  str_cos_sum_ = 0.0;
  str_sin_sum_ = 0.0;
  ata_xy_ = 0.0;
  atb_x_ = 0.0;
  atb_y_ = 0.0;
  odom_alarm_streak_ = 0;
  ext_alarm_streak_ = 0;
  st_ = OnlineCalibStatus{};
  st_.enabled = cfg_.enabled;
}

void OnlineCalibMonitor::break_continuity()
{
  has_prev_ = false;
}

void OnlineCalibMonitor::update(
  const Pose2 & loc_pose, const Pose2 & odom_pose,
  bool tracking_accepted, double score, double inlier_ratio)
{
  if (!cfg_.enabled) {return;}
  if (!tracking_accepted || score < cfg_.min_score ||
    inlier_ratio < cfg_.min_inlier_ratio ||
    !std::isfinite(loc_pose.x) || !std::isfinite(loc_pose.y) ||
    !std::isfinite(loc_pose.theta) || !std::isfinite(odom_pose.x) ||
    !std::isfinite(odom_pose.y) || !std::isfinite(odom_pose.theta))
  {
    has_prev_ = false;
    return;
  }

  if (!has_prev_) {
    prev_loc_ = loc_pose;
    prev_odom_ = odom_pose;
    has_prev_ = true;
    return;
  }

  const Pose2 d_loc = prev_loc_.inverse() * loc_pose;
  const Pose2 d_odom = prev_odom_.inverse() * odom_pose;
  const double loc_dist = std::hypot(d_loc.x, d_loc.y);
  const double odom_dist = std::hypot(d_odom.x, d_odom.y);
  const double dth_l = wrap_angle(d_loc.theta);
  const double dth_o = wrap_angle(d_odom.theta);

  if (loc_dist > cfg_.max_step_trans_m || odom_dist > cfg_.max_step_trans_m ||
    std::abs(dth_l) > cfg_.max_step_rot_rad ||
    std::abs(dth_o) > cfg_.max_step_rot_rad)
  {
    prev_loc_ = loc_pose;
    prev_odom_ = odom_pose;
    return;
  }

  const double lambda = std::clamp(cfg_.forgetting_factor, 0.90, 1.0);
  bool updated_any = false;

  // 1) 直行激励段：同时辨识里程计线速度比例因子与雷达偏航角松动量
  if (std::abs(d_odom.x) >= cfg_.min_trans_m &&
    std::abs(dth_o) <= cfg_.max_straight_rot_rad &&
    std::abs(dth_l) <= cfg_.max_straight_rot_rad &&
    std::abs(d_odom.y) <= 0.25 * std::abs(d_odom.x))
  {
    const double sgn = d_odom.x >= 0.0 ? 1.0 : -1.0;
    const double loc_signed = (d_loc.x >= 0.0 ? 1.0 : -1.0) * loc_dist;
    s_oo_lin_ = lambda * s_oo_lin_ + d_odom.x * d_odom.x;
    s_ol_lin_ = lambda * s_ol_lin_ + d_odom.x * loc_signed;
    if (s_oo_lin_ > 1e-9) {
      st_.odom_linear_scale = s_ol_lin_ / s_oo_lin_;
    }
    str_cos_sum_ = lambda * str_cos_sum_ + sgn * d_loc.x;
    str_sin_sum_ = lambda * str_sin_sum_ - sgn * d_loc.y;
    if (std::hypot(str_cos_sum_, str_sin_sum_) > 1e-6) {
      st_.extrinsic_dyaw_rad = std::atan2(str_sin_sum_, str_cos_sum_);
    }
    ++st_.linear_samples;
    updated_any = true;
  }

  // 2) 旋转激励段：同时辨识里程计角速度比例因子与雷达平移杆臂偏移 (dx, dy)
  if (std::abs(dth_o) >= cfg_.min_rot_rad &&
    std::abs(dth_l) >= cfg_.min_rot_rad)
  {
    s_oo_ang_ = lambda * s_oo_ang_ + dth_o * dth_o;
    s_ol_ang_ = lambda * s_ol_ang_ + dth_o * dth_l;
    if (s_oo_ang_ > 1e-9) {
      st_.odom_angular_scale = s_ol_ang_ / s_oo_ang_;
    }

    const double ce = std::cos(st_.extrinsic_dyaw_rad);
    const double se = std::sin(st_.extrinsic_dyaw_rad);
    const double rx =
      ce * d_loc.x - se * d_loc.y - st_.odom_linear_scale * d_odom.x;
    const double ry =
      se * d_loc.x + ce * d_loc.y - st_.odom_linear_scale * d_odom.y;

    const double a00 = std::cos(dth_l) - 1.0;
    const double a10 = std::sin(dth_l);
    const double a01 = -a10;
    const double a11 = a00;
    const double w = a00 * a00 + a10 * a10;

    ata_xy_ = lambda * ata_xy_ + w;
    atb_x_ = lambda * atb_x_ + (a00 * rx + a10 * ry);
    atb_y_ = lambda * atb_y_ + (a01 * rx + a11 * ry);
    if (ata_xy_ > 1e-9) {
      st_.extrinsic_dx_m = atb_x_ / ata_xy_;
      st_.extrinsic_dy_m = atb_y_ / ata_xy_;
    }
    ++st_.angular_samples;
    updated_any = true;
  }

  if (updated_any) {
    prev_loc_ = loc_pose;
    prev_odom_ = odom_pose;
    evaluate_alarms();
  }
}

void OnlineCalibMonitor::evaluate_alarms()
{
  const std::uint64_t min_n =
    static_cast<std::uint64_t>(std::max(1, cfg_.min_samples));
  const int confirm_n = std::max(1, cfg_.alarm_confirm_count);

  bool odom_exceed = false;
  if (st_.linear_samples >= min_n &&
    std::abs(st_.odom_linear_scale - 1.0) > cfg_.max_odom_linear_scale_err)
  {
    odom_exceed = true;
  }
  if (st_.angular_samples >= min_n &&
    std::abs(st_.odom_angular_scale - 1.0) > cfg_.max_odom_angular_scale_err)
  {
    odom_exceed = true;
  }

  bool ext_exceed = false;
  if (st_.linear_samples >= min_n &&
    std::abs(st_.extrinsic_dyaw_rad) > cfg_.max_extrinsic_yaw_rad)
  {
    ext_exceed = true;
  }
  if (st_.angular_samples >= min_n &&
    std::hypot(st_.extrinsic_dx_m, st_.extrinsic_dy_m) > cfg_.max_extrinsic_xy_m)
  {
    ext_exceed = true;
  }

  if (odom_exceed) {
    ++odom_alarm_streak_;
  } else {
    odom_alarm_streak_ = 0;
  }
  if (ext_exceed) {
    ++ext_alarm_streak_;
  } else {
    ext_alarm_streak_ = 0;
  }

  const bool odom_alarm = odom_alarm_streak_ >= confirm_n;
  const bool ext_alarm = ext_alarm_streak_ >= confirm_n;
  if (odom_alarm && ext_alarm) {
    st_.alarm = CalibAlarm::kBoth;
  } else if (odom_alarm) {
    st_.alarm = CalibAlarm::kOdomScaleDrift;
  } else if (ext_alarm) {
    st_.alarm = CalibAlarm::kExtrinsicLoosened;
  } else {
    st_.alarm = CalibAlarm::kNone;
  }
}

OnlineCalibStatus OnlineCalibMonitor::status() const
{
  return st_;
}

}  // namespace sloc
