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

#include "scan_slam/mapper/local_fixed_lag_smoother.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace sloc
{

namespace
{

Eigen::Vector3d poseBoxMinus(const Pose2 & a, const Pose2 & b)
{
  return Eigen::Vector3d(a.x - b.x, a.y - b.y, wrap_angle(a.theta - b.theta));
}

Pose2 poseBoxPlus(const Pose2 & p, const Eigen::Vector3d & dx)
{
  return Pose2(p.x + dx(0), p.y + dx(1), wrap_angle(p.theta + dx(2)));
}

Eigen::Matrix3d rotMatZ(double theta)
{
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  R(0, 0) = c;
  R(0, 1) = -s;
  R(1, 0) = s;
  R(1, 1) = c;
  return R;
}

void computeRelativeEdgeErrorAndJacobians(
  const Pose2 & pi,
  const Pose2 & pj,
  const Pose2 & meas,
  Eigen::Vector3d & e,
  Eigen::Matrix3d & Ji,
  Eigen::Matrix3d & Jj)
{
  const double c = std::cos(pi.theta);
  const double s = std::sin(pi.theta);
  const double dx = pj.x - pi.x;
  const double dy = pj.y - pi.y;

  e(0) = c * dx + s * dy - meas.x;
  e(1) = -s * dx + c * dy - meas.y;
  e(2) = wrap_angle(pj.theta - pi.theta - meas.theta);

  Ji << -c, -s, -s * dx + c * dy,
    s, -c, -c * dx - s * dy,
    0.0, 0.0, -1.0;

  Jj << c, s, 0.0,
    -s, c, 0.0,
    0.0, 0.0, 1.0;
}

double huberWeight(double maha_norm, double delta)
{
  if (delta <= 0.0 || maha_norm <= delta) {
    return 1.0;
  }
  return delta / maha_norm;
}

double huberCost(double maha_sq, double delta)
{
  if (delta <= 0.0) {
    return 0.5 * maha_sq;
  }
  const double maha = std::sqrt(std::max(0.0, maha_sq));
  if (maha <= delta) {
    return 0.5 * maha_sq;
  }
  return delta * (maha - 0.5 * delta);
}

double cauchyWeight(double maha_sq, double delta)
{
  if (delta <= 0.0) {
    return 1.0;
  }
  const double d2 = delta * delta;
  return 1.0 / (1.0 + std::max(0.0, maha_sq) / d2);
}

double cauchyCost(double maha_sq, double delta)
{
  if (delta <= 0.0) {
    return 0.5 * maha_sq;
  }
  const double d2 = delta * delta;
  return 0.5 * d2 * std::log1p(std::max(0.0, maha_sq) / d2);
}

}  // namespace

LocalFixedLagSmoother::LocalFixedLagSmoother(const LocalFixedLagConfig & cfg)
{
  setConfig(cfg);
}

void LocalFixedLagSmoother::setConfig(const LocalFixedLagConfig & cfg)
{
  cfg_ = cfg;
  cfg_.window_size = std::clamp(cfg_.window_size, 3, 12);
  cfg_.max_iterations = std::clamp(cfg_.max_iterations, 1, 15);
  cfg_.tsdf_point_subsample = std::clamp(cfg_.tsdf_point_subsample, 1, 8);
  cfg_.unary_match_prior_weight = std::isfinite(cfg_.unary_match_prior_weight) ?
    std::clamp(cfg_.unary_match_prior_weight, 0.0, 1.0) : 0.50;
  cfg_.well_constrained_motion_scale = std::isfinite(cfg_.well_constrained_motion_scale) ?
    std::clamp(cfg_.well_constrained_motion_scale, 0.01, 1.0) : 0.08;
}

void LocalFixedLagSmoother::reset()
{
  window_.clear();
  has_prior_ = false;
  prior_lin_pose_ = Pose2{};
  prior_info_.setZero();
  prior_grad_.setZero();
  diag_ = LocalSmootherDiagnostics{};
}

Eigen::Matrix3d LocalFixedLagSmoother::buildMotionInformation(
  const Pose2 & rel_motion,
  bool has_odom,
  bool has_imu,
  double imu_dt_s,
  double base_trans_var,
  double base_rot_var)
{
  const double ds = std::hypot(rel_motion.x, rel_motion.y);
  const double dth = std::abs(rel_motion.theta);
  double var_x = 0.04;
  double var_y = 0.04;
  double var_th = 0.04;
  if (has_odom) {
    const double t0 = std::max(1e-4, base_trans_var);
    const double r0 = std::max(1e-4, base_rot_var);
    var_x = std::max(1.0e-3, 2.0 * t0 + 0.01 * ds * ds);
    var_y = std::max(2.5e-4, 0.5 * t0 + 0.0010 * ds * ds);
    var_th = std::max(2.5e-4, r0 + 0.0025 * dth * dth);
  }
  if (has_imu && imu_dt_s > 1e-4) {
    const double imu_var = std::max(1.0e-4, 2.0e-5 * dth + 5.0e-4 * imu_dt_s);
    var_th = has_odom ? std::min(var_th, imu_var) : imu_var;
  }
  Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
  info(0, 0) = std::clamp(1.0 / var_x, 5.0, 2000.0);
  info(1, 1) = std::clamp(1.0 / var_y, 5.0, 2000.0);
  info(2, 2) = std::clamp(1.0 / var_th, 10.0, 4000.0);
  return info;
}

Eigen::Matrix3d LocalFixedLagSmoother::clampPriorInfo(
  const Eigen::Matrix3d & info, double min_eig, double max_eig)
{
  const Eigen::Matrix3d sym = 0.5 * (info + info.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(sym);
  if (eig.info() != Eigen::Success) {
    return Eigen::Matrix3d::Identity() * std::max(1.0, min_eig);
  }
  Eigen::Vector3d vals = eig.eigenvalues();
  for (int k = 0; k < 3; ++k) {
    vals(k) = std::clamp(vals(k), min_eig, max_eig);
  }
  return eig.eigenvectors() * vals.asDiagonal() * eig.eigenvectors().transpose();
}

double LocalFixedLagSmoother::computeNodeObservabilityHealth(
  const Eigen::Matrix3d & match_info_world)
{
  if (!match_info_world.allFinite()) {
    return 0.0;
  }
  const double a = match_info_world(0, 0);
  const double d = match_info_world(1, 1);
  const double b = 0.5 * (match_info_world(0, 1) + match_info_world(1, 0));
  const double half_tr = 0.5 * (a + d);
  const double half_diff = 0.5 * std::hypot(a - d, 2.0 * b);
  const double lmin = std::max(0.0, half_tr - half_diff);
  const double lmax = std::max(1e-6, half_tr + half_diff);
  const double aniso = lmin / lmax;
  const double aniso_score = std::clamp((aniso - 0.10) / (0.32 - 0.10), 0.0, 1.0);
  const double mag_score = std::clamp((lmin - 3.0) / (25.0 - 3.0), 0.0, 1.0);
  const double yaw_info = std::max(0.0, match_info_world(2, 2));
  const double yaw_score = std::clamp((yaw_info - 2.0) / (10.0 - 2.0), 0.0, 1.0);
  return aniso_score * mag_score * yaw_score;
}

double LocalFixedLagSmoother::computeAdaptiveMotionScale(
  const LocalSmootherNode & prev_node, const LocalSmootherNode & cur_node) const
{
  const double floor_scale = std::isfinite(cfg_.well_constrained_motion_scale) ?
    std::clamp(cfg_.well_constrained_motion_scale, 0.01, 1.0) : 0.08;
  const double h_prev = computeNodeObservabilityHealth(prev_node.match_info_world);
  const double h_cur = computeNodeObservabilityHealth(cur_node.match_info_world);
  const double edge_obs = std::min(h_prev, h_cur);
  // C0 分段线性插值：任一端退化保持 1.0 全权重；双端强可观降权至 floor_scale
  return 1.0 - edge_obs * (1.0 - floor_scale);
}

LocalFixedLagSmoother::UnaryTerm LocalFixedLagSmoother::evaluateNodeUnaryFactor(
  const LocalSmootherNode & node,
  const Pose2 & pose_world,
  const SubmapGrid * active_submap,
  const Pose2 & world_to_sm,
  int active_submap_id,
  bool is_newest_node) const
{
  UnaryTerm term;
  bool used_tsdf = false;

  if (cfg_.use_direct_tsdf_factors &&
    active_submap != nullptr &&
    active_submap->hasActiveTsdf() &&
    active_submap->numInserts() >= 4 &&
    !node.scan.points.empty() &&
    (active_submap_id < 0 || node.submap_id == active_submap_id || is_newest_node))
  {
    const Pose2 pose_in_sm = world_to_sm * pose_world;
    const int stride = is_newest_node ? 1 : cfg_.tsdf_point_subsample;
    const auto eq = active_submap->evaluateTsdfNormalEquations(
      pose_in_sm, node.scan, cfg_.huber_delta_tsdf, stride, /*apply_degeneracy_guard=*/true);
    if (eq.used_points >= 12 && eq.H.allFinite() && eq.b.allFinite()) {
      // 按有效点数归一化尺度，避免高密雷达压垮先验/运动项，同时保持与 IESKF 一致的米制量纲
      const double inv_obs_var = 1.0 / std::max(1e-3, cfg_.tsdf_obs_var);
      const double density_norm = std::min(1.0, 90.0 / static_cast<double>(eq.used_points));
      const double scale = inv_obs_var * density_norm * (is_newest_node ? 1.0 : 0.65);
      const Eigen::Matrix3d R_sm2w = rotMatZ(-world_to_sm.theta);
      term.H.noalias() += scale * (R_sm2w * eq.H * R_sm2w.transpose());
      term.b.noalias() += scale * (R_sm2w * eq.b);
      term.cost += scale * eq.cost;
      used_tsdf = true;
    }
  }

  // 一元配准观测因子：无 TSDF 时以 1.0 兜底，有 TSDF 时作为弱锚定防止远离局部吸引盆
  const double unary_w = used_tsdf ?
    std::clamp(cfg_.unary_match_prior_weight, 0.0, 1.0) : 1.0;
  if (unary_w > 1e-6) {
    const Eigen::Vector3d e = poseBoxMinus(pose_world, node.match_obs_world);
    const Eigen::Matrix3d omega = unary_w * node.match_info_world;
    const double maha_sq = std::max(0.0, e.dot(omega * e));
    const double maha = std::sqrt(maha_sq);
    const double rw = huberWeight(maha, 3.0);
    term.H.noalias() += rw * omega;
    term.b.noalias() += rw * (omega * e);
    term.cost += huberCost(maha_sq, 3.0);
  }
  return term;
}

void LocalFixedLagSmoother::marginalizeOldest(
  const SubmapGrid * active_submap,
  const Pose2 & world_to_sm,
  int active_submap_id)
{
  if (window_.size() < 2u) {
    return;
  }
  const LocalSmootherNode & n0 = window_[0];
  const LocalSmootherNode & n1 = window_[1];

  Eigen::Matrix3d H00 = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d H01 = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d H11 = Eigen::Matrix3d::Zero();
  Eigen::Vector3d b0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d b1 = Eigen::Vector3d::Zero();

  // 1. 当前窗口首节点的边缘化先验
  if (has_prior_) {
    const Eigen::Vector3d e0 = poseBoxMinus(n0.pose, prior_lin_pose_);
    H00.noalias() += prior_info_;
    b0.noalias() += prior_grad_ + prior_info_ * e0;
  } else {
    // 首个历史关键帧作为强锚点
    H00.noalias() += Eigen::Matrix3d::Identity() * cfg_.prior_info_max_eig;
  }

  // 2. 被滑出节点 n0 自身的一元观测因子
  const UnaryTerm u0 = evaluateNodeUnaryFactor(
    n0, n0.pose, active_submap, world_to_sm, active_submap_id, /*is_newest_node=*/false);
  H00.noalias() += u0.H;
  b0.noalias() += u0.b;

  // 3. 连接 n0 与 n1 的相对运动因子
  if (n1.has_odom_edge) {
    Eigen::Vector3d e;
    Eigen::Matrix3d J0;
    Eigen::Matrix3d J1;
    computeRelativeEdgeErrorAndJacobians(n0.pose, n1.pose, n1.odom_rel_from_prev, e, J0, J1);
    const double mot_scale = computeAdaptiveMotionScale(n0, n1);
    const double maha_sq = std::max(0.0, e.dot(n1.odom_info_local * e));
    const double rw = mot_scale * cauchyWeight(maha_sq, cfg_.cauchy_delta_odom);
    const Eigen::Matrix3d W = rw * n1.odom_info_local;
    H00.noalias() += J0.transpose() * W * J0;
    H01.noalias() += J0.transpose() * W * J1;
    H11.noalias() += J1.transpose() * W * J1;
    b0.noalias() += J0.transpose() * W * e;
    b1.noalias() += J1.transpose() * W * e;
  }

  // 固定节点的增量恒为零，保留相对因子对 n1 的完整约束。
  if (n0.fixed) {
    H01.setZero();
  }

  // 4. 精确 Schur 补消元 n0，将信息无重复计权地传递至新首节点 n1
  H00 = 0.5 * (H00 + H00.transpose()) + Eigen::Matrix3d::Identity() * 1e-9;
  Eigen::LDLT<Eigen::Matrix3d> ldlt(H00);
  if (ldlt.info() == Eigen::Success) {
    const Eigen::Matrix3d H00_inv_H01 = ldlt.solve(H01);
    const Eigen::Vector3d H00_inv_b0 = ldlt.solve(b0);
    if (H00_inv_H01.allFinite() && H00_inv_b0.allFinite()) {
      const Eigen::Matrix3d schur_H = H11 - H01.transpose() * H00_inv_H01;
      const Eigen::Vector3d schur_b = b1 - H01.transpose() * H00_inv_b0;
      prior_info_ = clampPriorInfo(schur_H, cfg_.prior_info_min_eig, cfg_.prior_info_max_eig);
      // 限幅先验梯度幅度防止离群值沿窗口永久传播
      const double grad_norm = schur_b.norm();
      prior_grad_ = (grad_norm > 50.0) ? (schur_b * (50.0 / grad_norm)) : schur_b;
      prior_lin_pose_ = n1.pose;
      has_prior_ = true;
      ++diag_.marginalizations;
      window_.pop_front();
      return;
    }
  }

  // 极端数值异常兜底：弱锚定 n1 当前位姿
  prior_info_ = Eigen::Matrix3d::Identity() * std::max(10.0, cfg_.prior_info_min_eig);
  prior_grad_.setZero();
  prior_lin_pose_ = n1.pose;
  has_prior_ = true;
  ++diag_.marginalizations;
  window_.pop_front();
}

void LocalFixedLagSmoother::pushKeyframe(
  LocalSmootherNode node,
  const SubmapGrid * active_submap,
  const Pose2 & world_to_sm,
  int active_submap_id)
{
  if (window_.empty()) {
    node.has_odom_edge = false;
    prior_lin_pose_ = node.pose;
    prior_info_ = Eigen::Matrix3d::Identity() * cfg_.prior_info_max_eig;
    prior_grad_.setZero();
    has_prior_ = true;
  }
  window_.push_back(std::move(node));
  while (static_cast<int>(window_.size()) > cfg_.window_size) {
    marginalizeOldest(active_submap, world_to_sm, active_submap_id);
  }
}

LocalSmootherResult LocalFixedLagSmoother::optimize(
  const SubmapGrid * active_submap,
  const Pose2 & world_to_sm,
  int active_submap_id)
{
  LocalSmootherResult res;
  const std::size_t n = window_.size();
  if (!cfg_.enabled || n < 2u) {
    return res;
  }

  const auto t0 = std::chrono::steady_clock::now();
  ++diag_.total_solves;

  std::vector<Pose2> orig_poses(n);
  std::vector<Pose2> cur_poses(n);
  for (std::size_t i = 0; i < n; ++i) {
    orig_poses[i] = window_[i].pose;
    cur_poses[i] = window_[i].pose;
  }

  const int dim = static_cast<int>(n * 3u);
  Eigen::MatrixXd H(dim, dim);
  Eigen::VectorXd b(dim);

  std::vector<double> mot_scales(n, 1.0);
  for (std::size_t i = 1; i < n; ++i) {
    if (window_[i].has_odom_edge) {
      mot_scales[i] = computeAdaptiveMotionScale(window_[i - 1u], window_[i]);
    }
  }

  // 预计算先验等效偏移 d0 = Λ_0^-1 η_0 以构造严格非负的 LM 目标代价
  Eigen::Vector3d prior_offset = Eigen::Vector3d::Zero();
  if (has_prior_) {
    Eigen::LDLT<Eigen::Matrix3d> p_ldlt(prior_info_ + Eigen::Matrix3d::Identity() * 1e-9);
    if (p_ldlt.info() == Eigen::Success) {
      const Eigen::Vector3d off = p_ldlt.solve(prior_grad_);
      if (off.allFinite()) {
        prior_offset = off;
      }
    }
  }

  auto assemble = [&](
    const std::vector<Pose2> & poses,
    Eigen::MatrixXd * H_out,
    Eigen::VectorXd * b_out) -> double {
      double total_cost = 0.0;
      if (H_out != nullptr) {
        H_out->setZero();
      }
      if (b_out != nullptr) {
        b_out->setZero();
      }

      // 1. 首节点边缘化先验
      if (has_prior_) {
        const Eigen::Vector3d e0 = poseBoxMinus(poses[0], prior_lin_pose_);
        const Eigen::Vector3d e0_eff = e0 + prior_offset;
        total_cost += 0.5 * std::max(0.0, e0_eff.dot(prior_info_ * e0_eff));
        if (H_out != nullptr && b_out != nullptr) {
          H_out->block<3, 3>(0, 0).noalias() += prior_info_;
          b_out->segment<3>(0).noalias() += prior_info_ * e0_eff;
        }
      }

      // 2. 连续关键帧相对运动因子
      for (std::size_t i = 1; i < n; ++i) {
        if (!window_[i].has_odom_edge) {
          continue;
        }
        Eigen::Vector3d e;
        Eigen::Matrix3d Ji;
        Eigen::Matrix3d Jj;
        computeRelativeEdgeErrorAndJacobians(
          poses[i - 1u], poses[i], window_[i].odom_rel_from_prev, e, Ji, Jj);
        const double mot_scale = mot_scales[i];
        const double maha_sq = std::max(0.0, e.dot(window_[i].odom_info_local * e));
        total_cost += mot_scale * cauchyCost(maha_sq, cfg_.cauchy_delta_odom);
        if (H_out != nullptr && b_out != nullptr) {
          const double rw = mot_scale * cauchyWeight(maha_sq, cfg_.cauchy_delta_odom);
          const Eigen::Matrix3d W = rw * window_[i].odom_info_local;
          const int i0 = static_cast<int>((i - 1u) * 3u);
          const int i1 = static_cast<int>(i * 3u);
          H_out->block<3, 3>(i0, i0).noalias() += Ji.transpose() * W * Ji;
          H_out->block<3, 3>(i1, i1).noalias() += Jj.transpose() * W * Jj;
          const Eigen::Matrix3d Hij = Ji.transpose() * W * Jj;
          H_out->block<3, 3>(i0, i1).noalias() += Hij;
          H_out->block<3, 3>(i1, i0).noalias() += Hij.transpose();
          b_out->segment<3>(i0).noalias() += Ji.transpose() * W * e;
          b_out->segment<3>(i1).noalias() += Jj.transpose() * W * e;
        }
      }

      // 3. 逐节点直接 TSDF + 各向异性一元观测因子
      for (std::size_t i = 0; i < n; ++i) {
        const UnaryTerm u = evaluateNodeUnaryFactor(
          window_[i], poses[i], active_submap, world_to_sm, active_submap_id,
          /*is_newest_node=*/(i + 1u == n));
        total_cost += u.cost;
        if (H_out != nullptr && b_out != nullptr) {
          const int idx = static_cast<int>(i * 3u);
          H_out->block<3, 3>(idx, idx).noalias() += u.H;
          b_out->segment<3>(idx).noalias() += u.b;
        }
      }
      if (H_out != nullptr && b_out != nullptr) {
        for (std::size_t i = 0; i < n; ++i) {
          if (!window_[i].fixed) {continue;}
          const int idx = static_cast<int>(i * 3u);
          H_out->middleRows<3>(idx).setZero();
          H_out->middleCols<3>(idx).setZero();
          H_out->block<3, 3>(idx, idx).setIdentity();
          b_out->segment<3>(idx).setZero();
        }
      }
      return total_cost;
    };

  double lambda = std::max(1e-6, cfg_.lm_init_lambda);
  double cur_cost = assemble(cur_poses, &H, &b);
  res.initial_cost = cur_cost;
  res.final_cost = cur_cost;

  bool accepted_any = false;
  for (int iter = 0; iter < cfg_.max_iterations; ++iter) {
    Eigen::MatrixXd H_damped = 0.5 * (H + H.transpose());
    for (int d = 0; d < dim; ++d) {
      H_damped(d, d) += lambda * std::max(1.0, H_damped(d, d)) + 1e-6;
    }
    Eigen::LDLT<Eigen::MatrixXd> ldlt(H_damped);
    if (ldlt.info() != Eigen::Success) {
      lambda = std::min(1e4, lambda * 5.0);
      continue;
    }
    const Eigen::VectorXd dx = ldlt.solve(-b);
    if (!dx.allFinite()) {
      lambda = std::min(1e4, lambda * 5.0);
      continue;
    }

    std::vector<Pose2> cand_poses(n);
    for (std::size_t i = 0; i < n; ++i) {
      cand_poses[i] = poseBoxPlus(cur_poses[i], dx.segment<3>(static_cast<int>(i * 3u)));
    }
    const double cand_cost = assemble(cand_poses, nullptr, nullptr);
    if (cand_cost <= cur_cost + 1e-9) {
      cur_poses = std::move(cand_poses);
      cur_cost = cand_cost;
      accepted_any = true;
      res.iterations = iter + 1;
      res.final_cost = cur_cost;
      lambda = std::max(1e-6, lambda * 0.5);
      if (dx.norm() < 1e-4) {
        break;
      }
      if (iter + 1 < cfg_.max_iterations) {
        cur_cost = assemble(cur_poses, &H, &b);
      }
    } else {
      lambda = std::min(1e4, lambda * 5.0);
    }
  }

  // 安全信任域门控：拦截单次滑窗异常大跳变，保证零发散风险
  double max_lin = 0.0;
  double max_ang = 0.0;
  bool safe = accepted_any;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(cur_poses[i].x) || !std::isfinite(cur_poses[i].y) ||
      !std::isfinite(cur_poses[i].theta))
    {
      safe = false;
      break;
    }
    const double dlin = std::hypot(
      cur_poses[i].x - orig_poses[i].x, cur_poses[i].y - orig_poses[i].y);
    const double dang = std::abs(wrap_angle(cur_poses[i].theta - orig_poses[i].theta));
    max_lin = std::max(max_lin, dlin);
    max_ang = std::max(max_ang, dang);
  }
  if (max_lin > cfg_.max_pose_correction_lin_m || max_ang > cfg_.max_pose_correction_ang_rad) {
    safe = false;
  }

  const auto t1 = std::chrono::steady_clock::now();
  diag_.last_solve_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  diag_.last_iterations = res.iterations;

  if (safe) {
    for (std::size_t i = 0; i < n; ++i) {
      window_[i].pose = cur_poses[i];
    }
    res.applied = true;
    res.max_lin_correction_m = max_lin;
    res.max_ang_correction_rad = max_ang;
    diag_.last_max_correction_m = max_lin;
    diag_.last_max_correction_rad = max_ang;
    ++diag_.accepted_solves;
  } else if (accepted_any) {
    ++diag_.rejected_solves;
  }
  return res;
}

void LocalFixedLagSmoother::rebaseFromGraph(const PoseGraph2D & graph)
{
  if (window_.empty()) {
    return;
  }
  const Pose2 old_front = window_.front().pose;
  for (auto & node : window_) {
    if (node.kf_id >= 0 && static_cast<std::size_t>(node.kf_id) < graph.numNodes()) {
      const Pose2 new_pose = graph.nodePose(node.kf_id);
      const Pose2 delta = new_pose * node.pose.inverse();
      node.pose = new_pose;
      node.match_obs_world = delta * node.match_obs_world;
      const Eigen::Matrix3d R_d = rotMatZ(delta.theta);
      node.match_info_world = 0.5 * (
        R_d * node.match_info_world * R_d.transpose() +
        (R_d * node.match_info_world * R_d.transpose()).transpose());
    }
  }
  if (has_prior_) {
    const double dth = wrap_angle(window_.front().pose.theta - old_front.theta);
    const Eigen::Matrix3d R_d = rotMatZ(dth);
    prior_info_ = 0.5 * (
      R_d * prior_info_ * R_d.transpose() +
      (R_d * prior_info_ * R_d.transpose()).transpose());
    prior_lin_pose_ = window_.front().pose;
    prior_grad_.setZero();
  }
}

}  // namespace sloc
