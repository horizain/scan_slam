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

#include "scan_slam/mapper/continuous_time_spline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "Eigen/Cholesky"
#include "Eigen/Dense"

namespace sloc {

ContinuousTimeSe2Spline::ContinuousTimeSe2Spline(ContinuousTimeConfig cfg) : cfg_(cfg) {}

void ContinuousTimeSe2Spline::evalCubicBasis(double u, double inv_dt, double B[4], double dB[4]) {
  const double uc = std::clamp(u, 0.0, 1.0);
  const double u2 = uc * uc;
  const double u3 = u2 * uc;
  const double om = 1.0 - uc;
  constexpr double kInv6 = 1.0 / 6.0;

  B[0] = (om * om * om) * kInv6;
  B[1] = (3.0 * u3 - 6.0 * u2 + 4.0) * kInv6;
  B[2] = (-3.0 * u3 + 3.0 * u2 + 3.0 * uc + 1.0) * kInv6;
  B[3] = u3 * kInv6;

  dB[0] = (-3.0 * om * om) * kInv6 * inv_dt;
  dB[1] = (9.0 * u2 - 12.0 * uc) * kInv6 * inv_dt;
  dB[2] = (-9.0 * u2 + 6.0 * uc + 3.0) * kInv6 * inv_dt;
  dB[3] = (3.0 * u2) * kInv6 * inv_dt;
}

ContinuousTimeResult ContinuousTimeSe2Spline::optimizeScan(
    const SubmapGrid& grid, double scan_stamp_s, const Scan& raw_scan,
    const std::vector<double>& rel_times_s, const Pose2& prior_pose_in_sm, double vx, double vy,
    double wz, double gyro_bias, const std::vector<ImuGyroSample>& imu_samples,
    double init_time_offset_s) const {
  ContinuousTimeResult res;
  if (raw_scan.points.size() < 16u || rel_times_s.size() != raw_scan.points.size() ||
      grid.empty() || !std::isfinite(scan_stamp_s)) {
    return res;
  }

  // 1. 确定扫描时间跨度 [t_min, t_max] 并构造均匀三次 B 样条控制点网格
  double min_rel = 0.0;
  double max_rel = 0.0;
  for (double dt : rel_times_s) {
    if (std::isfinite(dt)) {
      min_rel = std::min(min_rel, dt);
      max_rel = std::max(max_rel, dt);
    }
  }
  const double span = max_rel - min_rel;
  if (span < 1e-4 || span > 1.0) {
    return res;
  }

  const double knot_dt = std::clamp(cfg_.knot_dt_s, 0.015, 0.25);
  const double inv_dt = 1.0 / knot_dt;
  const double margin = cfg_.estimate_time_offset ? std::abs(cfg_.max_time_offset_s) : 0.0;
  const double t0 = scan_stamp_s + min_rel - margin - 1e-4;
  const double t1 = scan_stamp_s + max_rel + margin + 1e-4;
  const int n_segs = std::clamp(static_cast<int>(std::ceil((t1 - t0) * inv_dt)), 1, 16);
  const int M = n_segs + 3;  // 均匀三次 B 样条所需控制点数

  // 用先验速度 + IMU 陀螺积分初始化控制点（保证第 0 次迭代与开环去畸变对齐）
  auto integrate_imu_yaw = [&](double ta, double tb) -> double {
    if (imu_samples.size() < 2u || !std::isfinite(gyro_bias) || std::abs(tb - ta) < 1e-9) {
      return wz * (tb - ta);
    }
    const double t_first = imu_samples.front().stamp_s;
    const double t_last = imu_samples.back().stamp_s;
    if (!std::isfinite(t_first) || !std::isfinite(t_last) || t_first >= t_last ||
        std::min(ta, tb) < t_first - 0.1 || std::max(ta, tb) > t_last + 0.1) {
      return wz * (tb - ta);
    }
    const double sign = (tb >= ta) ? 1.0 : -1.0;
    const double a = std::min(ta, tb);
    const double b = std::max(ta, tb);
    double yaw = 0.0;
    double covered = 0.0;
    if (a < t_first) {
      if (!std::isfinite(imu_samples.front().wz)) {
        return wz * (tb - ta);
      }
      const double hi = std::min(b, t_first);
      yaw += (imu_samples.front().wz - gyro_bias) * (hi - a);
      covered += (hi - a);
    }
    if (b > t_last) {
      if (!std::isfinite(imu_samples.back().wz)) {
        return wz * (tb - ta);
      }
      const double lo = std::max(a, t_last);
      yaw += (imu_samples.back().wz - gyro_bias) * (b - lo);
      covered += (b - lo);
    }
    const double a_in = std::max(a, t_first);
    const double b_in = std::min(b, t_last);
    for (std::size_t k = 0; k + 1u < imu_samples.size() && b_in > a_in; ++k) {
      const double s0 = imu_samples[k].stamp_s;
      const double s1 = imu_samples[k + 1u].stamp_s;
      if (!std::isfinite(s0) || !std::isfinite(s1) || s1 <= a_in || s0 >= b_in || s1 <= s0) {
        continue;
      }
      const double w0 = imu_samples[k].wz - gyro_bias;
      const double w1 = imu_samples[k + 1u].wz - gyro_bias;
      if (!std::isfinite(w0) || !std::isfinite(w1)) {
        return wz * (tb - ta);
      }
      const double lo = std::max(a_in, s0);
      const double hi = std::min(b_in, s1);
      const double fl = (lo - s0) / (s1 - s0);
      const double fh = (hi - s0) / (s1 - s0);
      yaw += 0.5 * ((w0 + (w1 - w0) * fl) + (w0 + (w1 - w0) * fh)) * (hi - lo);
      covered += (hi - lo);
    }
    if (!std::isfinite(yaw) || covered + 1e-9 < b - a) {
      return wz * (tb - ta);
    }
    return sign * yaw;
  };

  // 控制点向量布局：[x_0, y_0, th_0, ..., x_{M-1}, y_{M-1}, th_{M-1}, (optional t_L)]
  const bool est_tl = cfg_.estimate_time_offset;
  const int dim = 3 * M + (est_tl ? 1 : 0);
  Eigen::VectorXd ctrl(dim);
  Eigen::VectorXd ctrl_prior(3 * M);
  const double c0 = std::cos(prior_pose_in_sm.theta);
  const double s0 = std::sin(prior_pose_in_sm.theta);
  const double vx_w = c0 * vx - s0 * vy;
  const double vy_w = s0 * vx + c0 * vy;

  for (int k = 0; k < M; ++k) {
    // 第 k 个控制点对应的中心时间节点为 t0 + (k - 1) * knot_dt
    const double tk = t0 + static_cast<double>(k - 1) * knot_dt;
    const double dt_from_scan = tk - scan_stamp_s;
    const double xk = prior_pose_in_sm.x + vx_w * dt_from_scan;
    const double yk = prior_pose_in_sm.y + vy_w * dt_from_scan;
    const double thk = prior_pose_in_sm.theta + integrate_imu_yaw(scan_stamp_s, tk);
    ctrl(3 * k + 0) = xk;
    ctrl(3 * k + 1) = yk;
    ctrl(3 * k + 2) = thk;
    ctrl_prior(3 * k + 0) = xk;
    ctrl_prior(3 * k + 1) = yk;
    ctrl_prior(3 * k + 2) = thk;
  }
  if (est_tl) {
    ctrl(3 * M) = std::clamp(init_time_offset_s, -cfg_.max_time_offset_s, cfg_.max_time_offset_s);
  }

  auto eval_state = [&](const Eigen::VectorXd& xvec, double t_query, int& seg, double B[4],
                        double dB[4], double& px, double& py, double& pth, double& dpx, double& dpy,
                        double& dpth) {
    const double raw_s = std::isfinite(t_query) ? ((t_query - t0) * inv_dt) : 0.0;
    const double s_rel = std::clamp(raw_s, 0.0, static_cast<double>(n_segs) - 1e-9);
    seg = std::clamp(static_cast<int>(std::floor(s_rel)), 0, n_segs - 1);
    const double u = s_rel - static_cast<double>(seg);
    evalCubicBasis(u, inv_dt, B, dB);
    px = py = pth = 0.0;
    dpx = dpy = dpth = 0.0;
    for (int k = 0; k < 4; ++k) {
      const int base = 3 * (seg + k);
      px += B[k] * xvec(base + 0);
      py += B[k] * xvec(base + 1);
      pth += B[k] * xvec(base + 2);
      dpx += dB[k] * xvec(base + 0);
      dpy += dB[k] * xvec(base + 1);
      dpth += dB[k] * xvec(base + 2);
    }
  };

  // 收集落入当前滑窗内的有效 IMU 陀螺观测
  std::vector<ImuGyroSample> active_imu;
  for (const auto& s : imu_samples) {
    if (s.stamp_s >= t0 && s.stamp_s <= t1 && std::isfinite(s.wz)) {
      active_imu.push_back(s);
    }
  }

  // 2. Huber-LM 联合优化控制点（+ 可选 t_L）
  const double tau = grid.tsdfTruncM();
  const double huber_d = std::max(0.02, cfg_.huber_delta_m);
  const int max_iters = std::max(1, cfg_.max_iterations);
  double lambda = 1e-2;
  int last_used = 0;

  auto build_system = [&](const Eigen::VectorXd& xvec, Eigen::MatrixXd* H_out,
                          Eigen::VectorXd* b_out, int& used_pts_out) -> double {
    if (H_out) {
      H_out->setZero(dim, dim);
    }
    if (b_out) {
      b_out->setZero(dim);
    }
    double total_cost = 0.0;
    used_pts_out = 0;
    const double tl = est_tl ? xvec(3 * M) : 0.0;

    // 2a. 激光逐束 TSDF 残差
    const std::size_t np = raw_scan.points.size();
    const std::size_t step_p = std::max<std::size_t>(1u, np / 240u);
    for (std::size_t i = 0; i < np; i += step_p) {
      const Vec2& pt = raw_scan.points[i];
      if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
        continue;
      }
      int seg = 0;
      double B[4];
      double dB[4];
      double px, py, pth, dpx, dpy, dpth;
      eval_state(xvec, scan_stamp_s + rel_times_s[i] + tl, seg, B, dB, px, py, pth, dpx, dpy, dpth);
      const double ct = std::cos(pth);
      const double st = std::sin(pth);
      const double rx = ct * pt.x() - st * pt.y();
      const double ry = st * pt.x() + ct * pt.y();
      const double wx = px + rx;
      const double wy = py + ry;

      double d = 0.0;
      Eigen::Vector2d grad;
      if (!grid.tsdfAtWorld(wx, wy, d, &grad) || std::abs(d) >= 0.95 * tau) {
        continue;
      }
      const double ad = std::abs(d);
      const double w = (ad <= huber_d) ? 1.0 : (huber_d / ad);
      total_cost += w * d * d;
      ++used_pts_out;

      if (H_out && b_out) {
        const double jx = grad.x();
        const double jy = grad.y();
        const double jth = -grad.x() * ry + grad.y() * rx;
        const double jtl = est_tl ? (jx * (dpx - dpth * ry) + jy * (dpy + dpth * rx)) : 0.0;

        // 局部 4 控制点（12 维 + 可选 1 维 t_L）直接累加进小稠密 Hessian
        for (int ka = 0; ka < 4; ++ka) {
          const int ba = 3 * (seg + ka);
          const double ja[3] = {B[ka] * jx, B[ka] * jy, B[ka] * jth};
          for (int da = 0; da < 3; ++da) {
            (*b_out)(ba + da) += w * ja[da] * d;
          }
          for (int kb = ka; kb < 4; ++kb) {
            const int bb = 3 * (seg + kb);
            const double jb[3] = {B[kb] * jx, B[kb] * jy, B[kb] * jth};
            for (int da = 0; da < 3; ++da) {
              for (int db = 0; db < 3; ++db) {
                const double v = w * ja[da] * jb[db];
                (*H_out)(ba + da, bb + db) += v;
                if (ka != kb) {
                  (*H_out)(bb + db, ba + da) += v;
                }
              }
            }
          }
          if (est_tl) {
            for (int da = 0; da < 3; ++da) {
              const double v = w * ja[da] * jtl;
              (*H_out)(ba + da, 3 * M) += v;
              (*H_out)(3 * M, ba + da) += v;
            }
          }
        }
        if (est_tl) {
          (*H_out)(3 * M, 3 * M) += w * jtl * jtl;
          (*b_out)(3 * M) += w * jtl * d;
        }
      }
    }

    // 2b. 高频 IMU 陀螺角速度残差：r = θ'(t_k) - (ω_k - b_g)
    if (!active_imu.empty() && cfg_.imu_weight > 0.0) {
      const double w_imu = cfg_.imu_weight / static_cast<double>(active_imu.size());
      for (const auto& s : active_imu) {
        int seg = 0;
        double B[4];
        double dB[4];
        double px, py, pth, dpx, dpy, dpth;
        eval_state(xvec, s.stamp_s, seg, B, dB, px, py, pth, dpx, dpy, dpth);
        const double r_imu = dpth - (s.wz - gyro_bias);
        total_cost += w_imu * r_imu * r_imu;
        if (H_out && b_out) {
          for (int ka = 0; ka < 4; ++ka) {
            const int ia = 3 * (seg + ka) + 2;
            (*b_out)(ia) += w_imu * dB[ka] * r_imu;
            for (int kb = 0; kb < 4; ++kb) {
              const int ib = 3 * (seg + kb) + 2;
              (*H_out)(ia, ib) += w_imu * dB[ka] * dB[kb];
            }
          }
        }
      }
    }

    // 2c. 先验弱锚定 + 控制点二阶差分加速度平滑正则（防止无特征走廊欠约束发散）
    const double w_p = std::max(0.0, cfg_.prior_pose_weight) / static_cast<double>(M);
    if (w_p > 0.0) {
      for (int k = 0; k < M; ++k) {
        for (int d_idx = 0; d_idx < 3; ++d_idx) {
          const int idx = 3 * k + d_idx;
          const double diff = xvec(idx) - ctrl_prior(idx);
          total_cost += w_p * diff * diff;
          if (H_out && b_out) {
            (*H_out)(idx, idx) += w_p;
            (*b_out)(idx) += w_p * diff;
          }
        }
      }
    }
    const double w_s = std::max(0.0, cfg_.smooth_weight);
    if (w_s > 0.0 && M >= 3) {
      for (int k = 1; k + 1 < M; ++k) {
        for (int d_idx = 0; d_idx < 3; ++d_idx) {
          const int i0 = 3 * (k - 1) + d_idx;
          const int i1 = 3 * k + d_idx;
          const int i2 = 3 * (k + 1) + d_idx;
          const double acc = xvec(i0) - 2.0 * xvec(i1) + xvec(i2);
          total_cost += w_s * acc * acc;
          if (H_out && b_out) {
            const int ids[3] = {i0, i1, i2};
            const double cf[3] = {1.0, -2.0, 1.0};
            for (int a = 0; a < 3; ++a) {
              (*b_out)(ids[a]) += w_s * cf[a] * acc;
              for (int b = 0; b < 3; ++b) {
                (*H_out)(ids[a], ids[b]) += w_s * cf[a] * cf[b];
              }
            }
          }
        }
      }
    }
    if (est_tl) {
      const double w_tl = 10.0;
      const double dtl = xvec(3 * M) - init_time_offset_s;
      total_cost += w_tl * dtl * dtl;
      if (H_out && b_out) {
        (*H_out)(3 * M, 3 * M) += w_tl;
        (*b_out)(3 * M) += w_tl * dtl;
      }
    }
    return total_cost;
  };

  Eigen::MatrixXd H(dim, dim);
  Eigen::VectorXd b(dim);
  int iters_done = 0;
  for (int iter = 0; iter < max_iters; ++iter) {
    int used_pts = 0;
    const double cur_cost = build_system(ctrl, &H, &b, used_pts);
    last_used = used_pts;
    if (used_pts < 12) {
      break;
    }
    Eigen::MatrixXd H_damped = H;
    for (int d_idx = 0; d_idx < dim; ++d_idx) {
      H_damped(d_idx, d_idx) += lambda * std::max(1.0, H(d_idx, d_idx));
    }
    const Eigen::VectorXd dx = H_damped.ldlt().solve(-b);
    if (!dx.allFinite()) {
      break;
    }
    Eigen::VectorXd cand = ctrl + dx;
    if (est_tl) {
      cand(3 * M) = std::clamp(cand(3 * M), -cfg_.max_time_offset_s, cfg_.max_time_offset_s);
    }
    int cand_used = 0;
    const double cand_cost = build_system(cand, nullptr, nullptr, cand_used);
    if (cand_used >= 12 && cand_cost <= cur_cost + 1e-9) {
      ctrl = cand;
      ++iters_done;
      lambda = std::max(1e-5, lambda * 0.5);
      if (dx.norm() < 1e-4) {
        break;
      }
    } else {
      lambda = std::min(1e4, lambda * 5.0);
    }
  }

  if (last_used < 12) {
    return res;
  }

  // 3. 导出 scan_stamp_s 处精修位姿，并用闭环 B 样条逐束重投影生成无畸变扫描
  const double tl_final = est_tl ? ctrl(3 * M) : 0.0;
  int seg_ref = 0;
  double B_ref[4];
  double dB_ref[4];
  double rx_ref, ry_ref, rth_ref, drx, dry, drth;
  eval_state(ctrl, scan_stamp_s + tl_final, seg_ref, B_ref, dB_ref, rx_ref, ry_ref, rth_ref, drx,
             dry, drth);
  const Pose2 T_ref(rx_ref, ry_ref, wrap_angle(rth_ref));
  const Pose2 T_ref_inv = T_ref.inverse();

  Scan deskewed;
  deskewed.points.reserve(raw_scan.points.size());
  const bool has_origins = (raw_scan.origins.size() == raw_scan.points.size());
  if (has_origins) {
    deskewed.origins.reserve(raw_scan.origins.size());
  }
  for (std::size_t i = 0; i < raw_scan.points.size(); ++i) {
    int seg_i = 0;
    double B_i[4];
    double dB_i[4];
    double px, py, pth, dpx, dpy, dpth;
    eval_state(ctrl, scan_stamp_s + rel_times_s[i] + tl_final, seg_i, B_i, dB_i, px, py, pth, dpx,
               dpy, dpth);
    const Pose2 T_rel = T_ref_inv * Pose2(px, py, wrap_angle(pth));
    const double cr = std::cos(T_rel.theta);
    const double sr = std::sin(T_rel.theta);
    const Vec2& pt = raw_scan.points[i];
    deskewed.points.emplace_back(T_rel.x + cr * pt.x() - sr * pt.y(),
                                 T_rel.y + sr * pt.x() + cr * pt.y());
    if (has_origins) {
      const Vec2& org = raw_scan.origins[i];
      deskewed.origins.emplace_back(T_rel.x + cr * org.x() - sr * org.y(),
                                    T_rel.y + sr * org.x() + cr * org.y());
    }
  }

  res.valid = true;
  res.pose_at_scan = T_ref;
  if (raw_scan.intensities.size() == deskewed.points.size()) {
    deskewed.intensities = raw_scan.intensities;
  }
  if (raw_scan.sensor_ids.size() == deskewed.points.size()) {
    deskewed.sensor_ids = raw_scan.sensor_ids;
  }
  res.deskewed_scan = std::move(deskewed);
  res.estimated_time_offset_s = tl_final;
  res.used_points = last_used;
  res.iterations = iters_done;
  return res;
}

ContinuousTimeResult ContinuousTimeSe2Spline::optimizeWindow(
    const SubmapGrid& grid, const std::vector<ContinuousTimeWindowScan>& window_scans,
    double gyro_bias, const std::vector<ImuGyroSample>& imu_samples,
    const std::vector<ContinuousTimeOdomSample>& odom_samples, double init_time_offset_s) const {
  ContinuousTimeResult res;
  if (window_scans.empty() || grid.empty()) {
    return res;
  }
  const auto& latest = window_scans.back();
  if (latest.raw_scan.points.size() < 16u ||
      latest.rel_times_s.size() != latest.raw_scan.points.size() ||
      !std::isfinite(latest.stamp_s)) {
    return res;
  }

  // 1. 统计多帧滑窗总时间跨度 [t_min, t_max]
  double t_min = std::numeric_limits<double>::infinity();
  double t_max = -std::numeric_limits<double>::infinity();
  std::vector<std::size_t> valid_scan_ids;
  valid_scan_ids.reserve(window_scans.size());
  for (std::size_t si = 0; si < window_scans.size(); ++si) {
    const auto& ws = window_scans[si];
    if (ws.raw_scan.points.size() < 16u || ws.rel_times_s.size() != ws.raw_scan.points.size() ||
        !std::isfinite(ws.stamp_s)) {
      continue;
    }
    valid_scan_ids.push_back(si);
    for (double dt : ws.rel_times_s) {
      if (std::isfinite(dt)) {
        const double ts = ws.stamp_s + dt;
        t_min = std::min(t_min, ts);
        t_max = std::max(t_max, ts);
      }
    }
  }
  if (valid_scan_ids.empty() || !std::isfinite(t_min) || !std::isfinite(t_max)) {
    return res;
  }
  const double span = t_max - t_min;
  if (span < 1e-4 || span > 2.5) {
    return res;
  }

  const double knot_dt = std::clamp(cfg_.knot_dt_s, 0.02, 0.25);
  const double inv_dt = 1.0 / knot_dt;
  const double margin = cfg_.estimate_time_offset ? std::abs(cfg_.max_time_offset_s) : 0.0;
  const double t0 = t_min - margin - 1e-4;
  const double t1 = t_max + margin + 1e-4;
  const int n_segs = std::clamp(static_cast<int>(std::ceil((t1 - t0) * inv_dt)), 1, 28);
  const int M = n_segs + 3;
  const bool est_tl = cfg_.estimate_time_offset;
  const int dim = 3 * M + (est_tl ? 1 : 0);

  // 2. 用滑窗各帧先验位姿做连续展开与分段线性插值初始化控制点
  std::vector<double> ref_t;
  std::vector<Pose2> ref_p;
  ref_t.reserve(valid_scan_ids.size());
  ref_p.reserve(valid_scan_ids.size());
  double prev_unwrapped_th = 0.0;
  for (std::size_t idx = 0; idx < valid_scan_ids.size(); ++idx) {
    const auto& ws = window_scans[valid_scan_ids[idx]];
    Pose2 p = ws.prior_pose_in_sm;
    if (idx == 0u) {
      prev_unwrapped_th = p.theta;
    } else {
      prev_unwrapped_th += wrap_angle(p.theta - prev_unwrapped_th);
      p.theta = prev_unwrapped_th;
    }
    ref_t.push_back(ws.stamp_s);
    ref_p.push_back(p);
  }

  auto interp_prior = [&](double tq) -> Pose2 {
    if (ref_t.size() == 1u) {
      return ref_p[0];
    }
    if (tq <= ref_t.front()) {
      const double dt = std::max(1e-4, ref_t[1] - ref_t[0]);
      const double a = (tq - ref_t[0]) / dt;
      return Pose2(ref_p[0].x + a * (ref_p[1].x - ref_p[0].x),
                   ref_p[0].y + a * (ref_p[1].y - ref_p[0].y),
                   ref_p[0].theta + a * (ref_p[1].theta - ref_p[0].theta));
    }
    if (tq >= ref_t.back()) {
      const std::size_t n = ref_t.size();
      const double dt = std::max(1e-4, ref_t[n - 1u] - ref_t[n - 2u]);
      const double a = (tq - ref_t[n - 1u]) / dt;
      return Pose2(ref_p[n - 1u].x + a * (ref_p[n - 1u].x - ref_p[n - 2u].x),
                   ref_p[n - 1u].y + a * (ref_p[n - 1u].y - ref_p[n - 2u].y),
                   ref_p[n - 1u].theta + a * (ref_p[n - 1u].theta - ref_p[n - 2u].theta));
    }
    for (std::size_t k = 0; k + 1u < ref_t.size(); ++k) {
      if (tq >= ref_t[k] && tq <= ref_t[k + 1u]) {
        const double dt = std::max(1e-4, ref_t[k + 1u] - ref_t[k]);
        const double a = (tq - ref_t[k]) / dt;
        return Pose2(ref_p[k].x + a * (ref_p[k + 1u].x - ref_p[k].x),
                     ref_p[k].y + a * (ref_p[k + 1u].y - ref_p[k].y),
                     ref_p[k].theta + a * (ref_p[k + 1u].theta - ref_p[k].theta));
      }
    }
    return ref_p.back();
  };

  Eigen::VectorXd ctrl(dim);
  Eigen::VectorXd ctrl_prior(3 * M);
  for (int k = 0; k < M; ++k) {
    const double tk = t0 + static_cast<double>(k - 1) * knot_dt;
    const Pose2 pk = interp_prior(tk);
    ctrl(3 * k + 0) = pk.x;
    ctrl(3 * k + 1) = pk.y;
    ctrl(3 * k + 2) = pk.theta;
    ctrl_prior(3 * k + 0) = pk.x;
    ctrl_prior(3 * k + 1) = pk.y;
    ctrl_prior(3 * k + 2) = pk.theta;
  }
  if (est_tl) {
    ctrl(3 * M) = std::clamp(init_time_offset_s, -cfg_.max_time_offset_s, cfg_.max_time_offset_s);
  }

  auto eval_state = [&](const Eigen::VectorXd& xvec, double t_query, int& seg, double B[4],
                        double dB[4], double& px, double& py, double& pth, double& dpx, double& dpy,
                        double& dpth) {
    const double raw_s = std::isfinite(t_query) ? ((t_query - t0) * inv_dt) : 0.0;
    const double s_rel = std::clamp(raw_s, 0.0, static_cast<double>(n_segs) - 1e-9);
    seg = std::clamp(static_cast<int>(std::floor(s_rel)), 0, n_segs - 1);
    const double u = s_rel - static_cast<double>(seg);
    evalCubicBasis(u, inv_dt, B, dB);
    px = py = pth = 0.0;
    dpx = dpy = dpth = 0.0;
    for (int k = 0; k < 4; ++k) {
      const int base = 3 * (seg + k);
      px += B[k] * xvec(base + 0);
      py += B[k] * xvec(base + 1);
      pth += B[k] * xvec(base + 2);
      dpx += dB[k] * xvec(base + 0);
      dpy += dB[k] * xvec(base + 1);
      dpth += dB[k] * xvec(base + 2);
    }
  };

  std::vector<ImuGyroSample> active_imu;
  for (const auto& s : imu_samples) {
    if (s.stamp_s >= t0 && s.stamp_s <= t1 && std::isfinite(s.wz)) {
      active_imu.push_back(s);
    }
  }
  std::vector<ContinuousTimeOdomSample> active_odom;
  for (const auto& o : odom_samples) {
    if (o.stamp_s >= t0 && o.stamp_s <= t1 && std::isfinite(o.vx) && std::isfinite(o.vy)) {
      active_odom.push_back(o);
    }
  }

  const double tau = grid.tsdfTruncM();
  const double huber_d = std::max(0.02, cfg_.huber_delta_m);
  const int max_iters = std::max(1, cfg_.max_iterations);
  double lambda = 1e-2;
  int last_used = 0;

  auto build_system = [&](const Eigen::VectorXd& xvec, Eigen::MatrixXd* H_out,
                          Eigen::VectorXd* b_out, int& used_pts_out) -> double {
    if (H_out) {
      H_out->setZero(dim, dim);
    }
    if (b_out) {
      b_out->setZero(dim);
    }
    double total_cost = 0.0;
    used_pts_out = 0;
    const double tl = est_tl ? xvec(3 * M) : 0.0;

    // 3a. 滑窗内多帧逐束激光 TSDF 残差（每帧按预算均匀采样，控制总算力在 1-2 ms 级）
    const std::size_t per_scan_budget =
        std::max<std::size_t>(80u, 280u / std::max<std::size_t>(1u, valid_scan_ids.size()));
    for (std::size_t si : valid_scan_ids) {
      const auto& ws = window_scans[si];
      const std::size_t np = ws.raw_scan.points.size();
      const std::size_t step_p = std::max<std::size_t>(1u, np / per_scan_budget);
      for (std::size_t i = 0; i < np; i += step_p) {
        const Vec2& pt = ws.raw_scan.points[i];
        if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
          continue;
        }
        int seg = 0;
        double B[4];
        double dB[4];
        double px, py, pth, dpx, dpy, dpth;
        eval_state(xvec, ws.stamp_s + ws.rel_times_s[i] + tl, seg, B, dB, px, py, pth, dpx, dpy,
                   dpth);
        const double ct = std::cos(pth);
        const double st = std::sin(pth);
        const double rx = ct * pt.x() - st * pt.y();
        const double ry = st * pt.x() + ct * pt.y();
        const double wx = px + rx;
        const double wy = py + ry;

        double d = 0.0;
        Eigen::Vector2d grad;
        if (!grid.tsdfAtWorld(wx, wy, d, &grad) || std::abs(d) >= 0.95 * tau) {
          continue;
        }
        const double ad = std::abs(d);
        const double w = (ad <= huber_d) ? 1.0 : (huber_d / ad);
        total_cost += w * d * d;
        ++used_pts_out;

        if (H_out && b_out) {
          const double jx = grad.x();
          const double jy = grad.y();
          const double jth = -grad.x() * ry + grad.y() * rx;
          const double jtl = est_tl ? (jx * (dpx - dpth * ry) + jy * (dpy + dpth * rx)) : 0.0;
          for (int ka = 0; ka < 4; ++ka) {
            const int ba = 3 * (seg + ka);
            const double ja[3] = {B[ka] * jx, B[ka] * jy, B[ka] * jth};
            for (int da = 0; da < 3; ++da) {
              (*b_out)(ba + da) += w * ja[da] * d;
            }
            for (int kb = ka; kb < 4; ++kb) {
              const int bb = 3 * (seg + kb);
              const double jb[3] = {B[kb] * jx, B[kb] * jy, B[kb] * jth};
              for (int da = 0; da < 3; ++da) {
                for (int db = 0; db < 3; ++db) {
                  const double v = w * ja[da] * jb[db];
                  (*H_out)(ba + da, bb + db) += v;
                  if (ka != kb) {
                    (*H_out)(bb + db, ba + da) += v;
                  }
                }
              }
            }
            if (est_tl) {
              for (int da = 0; da < 3; ++da) {
                const double v = w * ja[da] * jtl;
                (*H_out)(ba + da, 3 * M) += v;
                (*H_out)(3 * M, ba + da) += v;
              }
            }
          }
          if (est_tl) {
            (*H_out)(3 * M, 3 * M) += w * jtl * jtl;
            (*b_out)(3 * M) += w * jtl * d;
          }
        }
      }
    }

    // 3b. 高频 IMU 陀螺角速度残差
    if (!active_imu.empty() && cfg_.imu_weight > 0.0) {
      const double w_imu = cfg_.imu_weight / static_cast<double>(active_imu.size());
      for (const auto& s : active_imu) {
        int seg = 0;
        double B[4];
        double dB[4];
        double px, py, pth, dpx, dpy, dpth;
        eval_state(xvec, s.stamp_s, seg, B, dB, px, py, pth, dpx, dpy, dpth);
        const double r_imu = dpth - (s.wz - gyro_bias);
        total_cost += w_imu * r_imu * r_imu;
        if (H_out && b_out) {
          for (int ka = 0; ka < 4; ++ka) {
            const int ia = 3 * (seg + ka) + 2;
            (*b_out)(ia) += w_imu * dB[ka] * r_imu;
            for (int kb = 0; kb < 4; ++kb) {
              const int ib = 3 * (seg + kb) + 2;
              (*H_out)(ia, ib) += w_imu * dB[ka] * dB[kb];
            }
          }
        }
      }
    }

    // 3c. 轮速车体系线速度残差：r_v = R(θ)^T [x', y']^T - [v_x, v_y]^T
    if (!active_odom.empty() && cfg_.odom_vel_weight > 0.0) {
      const double w_ov = cfg_.odom_vel_weight / static_cast<double>(active_odom.size());
      for (const auto& o : active_odom) {
        int seg = 0;
        double B[4];
        double dB[4];
        double px, py, pth, dpx, dpy, dpth;
        eval_state(xvec, o.stamp_s, seg, B, dB, px, py, pth, dpx, dpy, dpth);
        const double ct = std::cos(pth);
        const double st = std::sin(pth);
        const double vbx = ct * dpx + st * dpy;
        const double vby = -st * dpx + ct * dpy;
        const double rx = vbx - o.vx;
        const double ry = vby - o.vy;
        total_cost += w_ov * (rx * rx + ry * ry);
        if (H_out && b_out) {
          for (int ka = 0; ka < 4; ++ka) {
            const int ba = 3 * (seg + ka);
            const double jxa[3] = {ct * dB[ka], st * dB[ka], vby * B[ka]};
            const double jya[3] = {-st * dB[ka], ct * dB[ka], -vbx * B[ka]};
            for (int da = 0; da < 3; ++da) {
              (*b_out)(ba + da) += w_ov * (jxa[da] * rx + jya[da] * ry);
            }
            for (int kb = ka; kb < 4; ++kb) {
              const int bb = 3 * (seg + kb);
              const double jxb[3] = {ct * dB[kb], st * dB[kb], vby * B[kb]};
              const double jyb[3] = {-st * dB[kb], ct * dB[kb], -vbx * B[kb]};
              for (int da = 0; da < 3; ++da) {
                for (int db = 0; db < 3; ++db) {
                  const double v = w_ov * (jxa[da] * jxb[db] + jya[da] * jyb[db]);
                  (*H_out)(ba + da, bb + db) += v;
                  if (ka != kb) {
                    (*H_out)(bb + db, ba + da) += v;
                  }
                }
              }
            }
          }
        }
      }
    }

    // 3d. 先验弱锚定 + 二阶差分平滑正则
    const double w_p = std::max(0.0, cfg_.prior_pose_weight) / static_cast<double>(M);
    if (w_p > 0.0) {
      for (int k = 0; k < M; ++k) {
        for (int d_idx = 0; d_idx < 3; ++d_idx) {
          const int idx = 3 * k + d_idx;
          const double diff = xvec(idx) - ctrl_prior(idx);
          total_cost += w_p * diff * diff;
          if (H_out && b_out) {
            (*H_out)(idx, idx) += w_p;
            (*b_out)(idx) += w_p * diff;
          }
        }
      }
    }
    const double w_s = std::max(0.0, cfg_.smooth_weight);
    if (w_s > 0.0 && M >= 3) {
      for (int k = 1; k + 1 < M; ++k) {
        for (int d_idx = 0; d_idx < 3; ++d_idx) {
          const int i0 = 3 * (k - 1) + d_idx;
          const int i1 = 3 * k + d_idx;
          const int i2 = 3 * (k + 1) + d_idx;
          const double acc = xvec(i0) - 2.0 * xvec(i1) + xvec(i2);
          total_cost += w_s * acc * acc;
          if (H_out && b_out) {
            const int ids[3] = {i0, i1, i2};
            const double cf[3] = {1.0, -2.0, 1.0};
            for (int a = 0; a < 3; ++a) {
              (*b_out)(ids[a]) += w_s * cf[a] * acc;
              for (int b_i = 0; b_i < 3; ++b_i) {
                (*H_out)(ids[a], ids[b_i]) += w_s * cf[a] * cf[b_i];
              }
            }
          }
        }
      }
    }
    if (est_tl) {
      const double w_tl = 10.0;
      const double dtl = xvec(3 * M) - init_time_offset_s;
      total_cost += w_tl * dtl * dtl;
      if (H_out && b_out) {
        (*H_out)(3 * M, 3 * M) += w_tl;
        (*b_out)(3 * M) += w_tl * dtl;
      }
    }
    return total_cost;
  };

  Eigen::MatrixXd H(dim, dim);
  Eigen::VectorXd b(dim);
  int iters_done = 0;
  for (int iter = 0; iter < max_iters; ++iter) {
    int used_pts = 0;
    const double cur_cost = build_system(ctrl, &H, &b, used_pts);
    last_used = used_pts;
    if (used_pts < 12) {
      break;
    }
    Eigen::MatrixXd H_damped = H;
    for (int d_idx = 0; d_idx < dim; ++d_idx) {
      H_damped(d_idx, d_idx) += lambda * std::max(1.0, H(d_idx, d_idx));
    }
    const Eigen::VectorXd dx = H_damped.ldlt().solve(-b);
    if (!dx.allFinite()) {
      break;
    }
    Eigen::VectorXd cand = ctrl + dx;
    if (est_tl) {
      cand(3 * M) = std::clamp(cand(3 * M), -cfg_.max_time_offset_s, cfg_.max_time_offset_s);
    }
    int cand_used = 0;
    const double cand_cost = build_system(cand, nullptr, nullptr, cand_used);
    if (cand_used >= 12 && cand_cost <= cur_cost + 1e-9) {
      ctrl = cand;
      ++iters_done;
      lambda = std::max(1e-5, lambda * 0.5);
      if (dx.norm() < 1e-4) {
        break;
      }
    } else {
      lambda = std::min(1e4, lambda * 5.0);
    }
  }

  if (last_used < 12) {
    return res;
  }

  // 4. 导出最新帧基准时刻精修位姿并重投影生成无畸变扫描
  const double tl_final = est_tl ? ctrl(3 * M) : 0.0;
  int seg_ref = 0;
  double B_ref[4];
  double dB_ref[4];
  double rx_ref, ry_ref, rth_ref, drx, dry, drth;
  eval_state(ctrl, latest.stamp_s + tl_final, seg_ref, B_ref, dB_ref, rx_ref, ry_ref, rth_ref, drx,
             dry, drth);
  const Pose2 T_ref(rx_ref, ry_ref, wrap_angle(rth_ref));
  const Pose2 T_ref_inv = T_ref.inverse();

  Scan deskewed;
  deskewed.points.reserve(latest.raw_scan.points.size());
  const bool has_origins = (latest.raw_scan.origins.size() == latest.raw_scan.points.size());
  if (has_origins) {
    deskewed.origins.reserve(latest.raw_scan.origins.size());
  }
  for (std::size_t i = 0; i < latest.raw_scan.points.size(); ++i) {
    int seg_i = 0;
    double B_i[4];
    double dB_i[4];
    double px, py, pth, dpx, dpy, dpth;
    eval_state(ctrl, latest.stamp_s + latest.rel_times_s[i] + tl_final, seg_i, B_i, dB_i, px, py,
               pth, dpx, dpy, dpth);
    const Pose2 T_rel = T_ref_inv * Pose2(px, py, wrap_angle(pth));
    const double cr = std::cos(T_rel.theta);
    const double sr = std::sin(T_rel.theta);
    const Vec2& pt = latest.raw_scan.points[i];
    deskewed.points.emplace_back(T_rel.x + cr * pt.x() - sr * pt.y(),
                                 T_rel.y + sr * pt.x() + cr * pt.y());
    if (has_origins) {
      const Vec2& org = latest.raw_scan.origins[i];
      deskewed.origins.emplace_back(T_rel.x + cr * org.x() - sr * org.y(),
                                    T_rel.y + sr * org.x() + cr * org.y());
    }
  }

  res.valid = true;
  res.pose_at_scan = T_ref;
  if (latest.raw_scan.intensities.size() == deskewed.points.size()) {
    deskewed.intensities = latest.raw_scan.intensities;
  }
  if (latest.raw_scan.sensor_ids.size() == deskewed.points.size()) {
    deskewed.sensor_ids = latest.raw_scan.sensor_ids;
  }
  res.deskewed_scan = std::move(deskewed);
  res.estimated_time_offset_s = tl_final;
  res.used_points = last_used;
  res.iterations = iters_done;
  res.window_scans_used = static_cast<int>(valid_scan_ids.size());
  return res;
}

}  // namespace sloc
