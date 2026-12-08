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

#include "scan_slam/mapper/pose_graph_2d.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <Eigen/SparseCholesky>

#include "pose_graph_2d_internal.hpp"

namespace sloc
{

PoseGraphStats PoseGraph2D::optimizeGncTls(const PoseGraphOptions & opt)
{
  PoseGraphStats total_stats;
  if (nodes_.size() < 2 || edges_.empty()) {
    total_stats.converged = true;
    return total_stats;
  }
  if (numLoopEdges() == 0u) {
    PoseGraphOptions inner_opt = opt;
    inner_opt.use_gnc_tls = false;
    return optimize(inner_opt);
  }

  const double barc2 = std::max(1e-3, opt.gnc_barc2);
  const double div_factor = std::max(1.05, opt.gnc_div_factor);
  const int max_outer = std::clamp(opt.gnc_max_outer_iters, 1, 30);
  const bool dormancy_enabled = (opt.gnc_dormant_after > 0);

  struct LoopMeta
  {
    std::size_t idx{0};
    bool dormant{false};
  };
  std::vector<LoopMeta> all_loops;
  std::vector<std::size_t> active_loops;
  all_loops.reserve(numLoopEdges());
  active_loops.reserve(numLoopEdges());
  for (std::size_t i = 0; i < edges_.size(); ++i) {
    if (!edges_[i].is_loop_closure) {
      continue;
    }
    const bool is_dormant = dormancy_enabled && edges_[i].gnc_dormant;
    all_loops.push_back({i, is_dormant});
    if (!is_dormant) {
      active_loops.push_back(i);
    }
  }

  // 两阶段稳态快路径：先以标准 Cauchy + PCM 求解（跳过休眠边）；
  // 若求解后所有活跃回环残差均在各自 GNC 终态门限内，直接返回（零精度回退、零退火开销）。
  std::vector<Pose2> saved_init_poses(nodes_.size());
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    saved_init_poses[i] = nodes_[i].pose;
  }
  const JointCalibState saved_init_calib = calib_state_;
  {
    PoseGraphOptions fast_opt = opt;
    fast_opt.use_gnc_tls = false;
    std::vector<Eigen::Matrix3d> saved_dormant_info;
    saved_dormant_info.reserve(all_loops.size());
    for (const auto & lm : all_loops) {
      if (lm.dormant) {
        saved_dormant_info.push_back(edges_[lm.idx].information);
        edges_[lm.idx].information.setZero();
      }
    }
    total_stats = optimize(fast_opt);
    std::size_t di = 0;
    for (const auto & lm : all_loops) {
      if (lm.dormant) {
        edges_[lm.idx].information = saved_dormant_info[di++];
      }
    }
  }

  bool has_post_outlier = false;
  for (std::size_t ei : active_loops) {
    const Eigen::Vector3d e = edgeError(
      nodes_[static_cast<std::size_t>(edges_[ei].from_id)].pose,
      nodes_[static_cast<std::size_t>(edges_[ei].to_id)].pose,
      edges_[ei].measurement);
    const double r2 = std::max(0.0, e.dot(edges_[ei].information * e));
    const double edge_barc2 = edges_[ei].multi_frame_confirmed ?
      std::max(barc2 * 2.5, 36.0) : barc2;
    if (r2 > edge_barc2) {
      has_post_outlier = true;
      break;
    }
  }
  if (active_loops.empty() || !has_post_outlier) {
    for (std::size_t ei : active_loops) {
      edges_[ei].gnc_reject_streak = 0u;
    }
    return total_stats;
  }

  // 存在求解后仍越界的冲突/离群回环：回退至初始位姿进入 GNC-TLS 渐进非凸判拒
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    nodes_[i].pose = saved_init_poses[i];
  }
  calib_state_ = saved_init_calib;
  total_stats = PoseGraphStats{};
  double max_r2 = 0.0;
  for (std::size_t ei : active_loops) {
    const Eigen::Vector3d e = edgeError(
      nodes_[static_cast<std::size_t>(edges_[ei].from_id)].pose,
      nodes_[static_cast<std::size_t>(edges_[ei].to_id)].pose,
      edges_[ei].measurement);
    max_r2 = std::max(max_r2, std::max(0.0, e.dot(edges_[ei].information * e)));
  }

  std::vector<int> free_idx;
  const int num_free = pg_detail::buildFreeNodeMap(nodes_, free_idx);
  if (num_free == 0) {
    total_stats.converged = true;
    return total_stats;
  }

  std::vector<std::size_t> active_edges;
  active_edges.reserve(edges_.size());
  for (std::size_t ei = 0; ei < edges_.size(); ++ei) {
    if (edges_[ei].is_loop_closure && dormancy_enabled && edges_[ei].gnc_dormant) {
      continue;
    }
    active_edges.push_back(ei);
  }

  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower> solver;
  pg_detail::LowerSparseLayout layout;
  layout.build(num_free, false, free_idx, edges_, active_edges, solver);

  bool has_calib_edges = false;
  if (opt.enable_joint_calib_opt) {
    for (const auto & e : edges_) {
      if (pg_detail::edgeUsesCalib(e)) {
        has_calib_edges = true;
        break;
      }
    }
  }
  const Eigen::Vector3d c_vec(
    has_calib_edges ? calib_state_.wheel_scale_delta : 0.0,
    has_calib_edges ? calib_state_.wheel_straight_yaw_rad_per_m : 0.0,
    has_calib_edges ? calib_state_.imu_gyro_bias_delta : 0.0);

  std::vector<double> edge_weight(edges_.size(), 1.0);
  double * const h_vals = layout.H.valuePtr();
  const Eigen::Index nnz = layout.H.nonZeros();
  const int dim = layout.dim;
  Eigen::VectorXd b(dim);
  Eigen::VectorXd diag_h(dim);
  std::vector<Pose2> backup(nodes_.size());

  auto eval_weighted_cost = [&]() {
      double total = 0.0;
      for (std::size_t ei : active_edges) {
        const double w = edge_weight[ei];
        if (w <= 0.0) {
          continue;
        }
        const auto & edge = edges_[ei];
        const Eigen::Vector3d e = pg_detail::edgeErrorCalib(
          nodes_[static_cast<std::size_t>(edge.from_id)].pose,
          nodes_[static_cast<std::size_t>(edge.to_id)].pose,
          edge, c_vec, has_calib_edges);
        total += 0.5 * w * std::max(0.0, e.dot(edge.information * e));
      }
      return total;
    };

  auto run_weighted_lm = [&](int max_iters, bool record_init) {
      double cur_cost = eval_weighted_cost();
      if (record_init) {
        total_stats.initial_cost = cur_cost;
      }
      total_stats.final_cost = cur_cost;
      total_stats.converged = false;
      double lambda = std::max(1e-8, opt.lm_init_lambda);

      for (int iter = 0; iter < max_iters; ++iter) {
        std::fill_n(h_vals, nnz, 0.0);
        b.setZero();
        diag_h.setZero();

        for (const auto & es : layout.edge_slots) {
          const double w = edge_weight[es.ei];
          if (w <= 0.0) {
            continue;
          }
          const auto & edge = edges_[es.ei];
          const Pose2 & pi = nodes_[static_cast<std::size_t>(edge.from_id)].pose;
          const Pose2 & pj = nodes_[static_cast<std::size_t>(edge.to_id)].pose;
          const Eigen::Vector3d e = pg_detail::edgeErrorCalib(pi, pj, edge, c_vec, has_calib_edges);
          const Eigen::Matrix3d Omega = w * edge.information;

          const double c = std::cos(pi.theta);
          const double s = std::sin(pi.theta);
          const double dx = pj.x - pi.x;
          const double dy = pj.y - pi.y;
          Eigen::Matrix3d Ji;
          Ji << -c, -s, -s * dx + c * dy,
            s, -c, -c * dx - s * dy,
            0.0, 0.0, -1.0;
          Eigen::Matrix3d Jj;
          Jj << c, s, 0.0,
            -s, c, 0.0,
            0.0, 0.0, 1.0;

          if (es.fi >= 0) {
            const Eigen::Matrix3d Hii = Ji.transpose() * Omega * Ji;
            int idx = 0;
            for (int r = 0; r < 3; ++r) {
              for (int col = 0; col <= r; ++col) {
                h_vals[es.ii[idx++]] += Hii(r, col);
              }
              diag_h(3 * es.fi + r) += Hii(r, r);
            }
            b.segment<3>(3 * es.fi) -= Ji.transpose() * (Omega * e);
          }
          if (es.fj >= 0) {
            const Eigen::Matrix3d Hjj = Jj.transpose() * Omega * Jj;
            int idx = 0;
            for (int r = 0; r < 3; ++r) {
              for (int col = 0; col <= r; ++col) {
                h_vals[es.jj[idx++]] += Hjj(r, col);
              }
              diag_h(3 * es.fj + r) += Hjj(r, r);
            }
            b.segment<3>(3 * es.fj) -= Jj.transpose() * (Omega * e);
          }
          if (es.fi >= 0 && es.fj >= 0) {
            const Eigen::Matrix3d Hij = Ji.transpose() * Omega * Jj;
            for (int r = 0; r < 3; ++r) {
              for (int col = 0; col < 3; ++col) {
                h_vals[es.off[r * 3 + col]] += es.off_transposed ? Hij(col, r) : Hij(r, col);
              }
            }
          }
        }

        for (int k = 0; k < dim; ++k) {
          const double damp = std::max(1e-6, lambda * std::max(1.0, diag_h(k)));
          h_vals[layout.diag_slots[static_cast<std::size_t>(k)]] += damp;
        }
        solver.factorize(layout.H);
        if (solver.info() != Eigen::Success) {
          lambda = std::min(opt.lm_max_lambda, lambda * 10.0);
          continue;
        }
        const Eigen::VectorXd delta = solver.solve(b);
        if (solver.info() != Eigen::Success || !delta.allFinite()) {
          lambda = std::min(opt.lm_max_lambda, lambda * 10.0);
          continue;
        }

        for (std::size_t i = 0; i < nodes_.size(); ++i) {
          backup[i] = nodes_[i].pose;
          const int f = free_idx[i];
          if (f >= 0) {
            nodes_[i].pose.x += delta(3 * f + 0);
            nodes_[i].pose.y += delta(3 * f + 1);
            nodes_[i].pose.theta = wrap_angle(nodes_[i].pose.theta + delta(3 * f + 2));
          }
        }
        ++total_stats.iterations;
        const double cand_cost = eval_weighted_cost();
        if (cand_cost <= cur_cost) {
          const double rel_drop = (cur_cost - cand_cost) / std::max(1.0, cur_cost);
          cur_cost = cand_cost;
          total_stats.final_cost = cur_cost;
          lambda = std::max(1e-7, lambda * 0.35);
          if (delta.norm() < opt.step_norm_tol || rel_drop < opt.rel_cost_tol) {
            total_stats.converged = true;
            break;
          }
        } else {
          for (std::size_t i = 0; i < nodes_.size(); ++i) {
            nodes_[i].pose = backup[i];
          }
          lambda = std::min(opt.lm_max_lambda, lambda * 5.0);
          if (lambda >= opt.lm_max_lambda) {
            break;
          }
        }
      }
    };

  std::vector<double> weights(active_loops.size(), 1.0);
  double mu = (2.0 * max_r2 > barc2) ? (barc2 / std::max(1e-6, 2.0 * max_r2 - barc2)) : 1.0;
  mu = std::clamp(mu, 1e-4, 1.0);
  // 保证在 max_outer 预算内 mu 至少能退火至 >= 10.0，避免高初始残差时停在极小 mu 误杀内点
  const double target_mu = 10.0;
  const double min_step = std::pow(target_mu / mu, 1.0 / static_cast<double>(std::max(1, max_outer - 1)));
  const double step_factor = std::max(div_factor, min_step);
  const int inner_iters = std::max(6, opt.max_iterations / 5);

  for (int outer = 0; outer < max_outer; ++outer) {
    for (std::size_t k = 0; k < active_loops.size(); ++k) {
      edge_weight[active_loops[k]] = weights[k];
    }
    run_weighted_lm(inner_iters, outer == 0);

    bool all_binary = true;
    const bool early_stage = (outer * 2 < max_outer);
    for (std::size_t k = 0; k < active_loops.size(); ++k) {
      const auto & edge = edges_[active_loops[k]];
      const Eigen::Vector3d e = edgeError(
        nodes_[static_cast<std::size_t>(edge.from_id)].pose,
        nodes_[static_cast<std::size_t>(edge.to_id)].pose,
        edge.measurement);
      const double r2 = std::max(0.0, e.dot(edge.information * e));
      // 经 PCM 多帧确认的大环路回环放宽截断尺度，防止位姿尚未拉回前被提前截断归零
      const double eff_barc2 = edge.multi_frame_confirmed ?
        (early_stage ? std::max(barc2 * 4.0, 100.0) : std::max(barc2 * 2.5, 36.0)) : barc2;
      weights[k] = gncTlsWeight(r2, eff_barc2, mu);
      if (weights[k] > 1e-3 && weights[k] < 1.0 - 1e-3) {
        all_binary = false;
      }
    }
    if (all_binary && !early_stage && mu >= 1.0) {
      break;
    }
    mu = std::min(1e6, mu * step_factor);
  }

  // 最终按收敛权重精修（保留 Cauchy + PCM，仅清零判拒或休眠边信息矩阵）
  for (std::size_t k = 0; k < active_loops.size(); ++k) {
    weights[k] = (weights[k] < 1e-3) ? 0.0 : weights[k];
    edge_weight[active_loops[k]] = weights[k];
  }
  const int polish_iters = std::max(10, opt.max_iterations);
  {
    std::vector<Eigen::Matrix3d> saved_infos(all_loops.size());
    for (std::size_t i = 0; i < all_loops.size(); ++i) {
      const std::size_t ei = all_loops[i].idx;
      saved_infos[i] = edges_[ei].information;
      const double w = all_loops[i].dormant ? 0.0 : edge_weight[ei];
      if (w <= 0.0) {
        edges_[ei].information.setZero();
      } else if (w < 1.0) {
        edges_[ei].information = w * saved_infos[i];
      }
    }
    PoseGraphOptions polish_opt = opt;
    polish_opt.use_gnc_tls = false;
    polish_opt.max_iterations = polish_iters;
    const PoseGraphStats final_st = optimize(polish_opt);
    total_stats.iterations += final_st.iterations;
    total_stats.final_cost = final_st.final_cost;
    total_stats.converged = final_st.converged;
    for (std::size_t i = 0; i < all_loops.size(); ++i) {
      const std::size_t ei = all_loops[i].idx;
      edges_[ei].information = saved_infos[i];
    }
  }

  // 更新连续判拒休眠状态并记录判拒边诊断明细
  std::size_t rejected = 0u;
  for (std::size_t k = 0; k < active_loops.size(); ++k) {
    auto & edge = edges_[active_loops[k]];
    if (weights[k] == 0.0) {
      ++rejected;
      const Eigen::Vector3d e = edgeError(
        nodes_[static_cast<std::size_t>(edge.from_id)].pose,
        nodes_[static_cast<std::size_t>(edge.to_id)].pose,
        edge.measurement);
      const double r2 = std::max(0.0, e.dot(edge.information * e));
      if (edge.gnc_reject_streak < 255u) {
        ++edge.gnc_reject_streak;
      }
      bool newly_dormant = false;
      if (dormancy_enabled && static_cast<int>(edge.gnc_reject_streak) >= opt.gnc_dormant_after) {
        edge.gnc_dormant = true;
        newly_dormant = true;
      }
      total_stats.gnc_rejected_details.push_back(GncRejectedEdge{
        edge.from_id, edge.to_id, std::sqrt(r2), edge.multi_frame_confirmed, newly_dormant});
    } else {
      edge.gnc_reject_streak = 0u;
      edge.gnc_dormant = false;
    }
  }
  total_stats.gnc_rejected_loops = rejected;
  return total_stats;
}

}  // namespace sloc
