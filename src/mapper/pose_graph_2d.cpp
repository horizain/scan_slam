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

#include "scan_slam/mapper/pose_graph_2d.hpp"

#include <algorithm>
#include <cmath>

#include "Eigen/SparseCholesky"
#include "Eigen/SparseCore"

namespace sloc
{

int PoseGraph2D::addNode(const Pose2 & pose, bool fixed)
{
  const int id = static_cast<int>(nodes_.size());
  nodes_.push_back({pose, fixed});
  return id;
}

void PoseGraph2D::addEdge(const PoseEdge2D & edge)
{
  if (edge.from_id < 0 || edge.to_id < 0 ||
    static_cast<std::size_t>(edge.from_id) >= nodes_.size() ||
    static_cast<std::size_t>(edge.to_id) >= nodes_.size() ||
    edge.from_id == edge.to_id)
  {
    return;
  }
  edges_.push_back(edge);
  if (edge.is_loop_closure) {
    ++num_loop_edges_;
    if (edge.multi_frame_confirmed && std::abs(edge.to_id - edge.from_id) >= 50 &&
      (edge.to_id - last_gnc_revive_to_id_) >= 50)
    {
      bool has_dormant = false;
      for (const auto & e : edges_) {
        if (e.is_loop_closure && e.gnc_dormant) {
          has_dormant = true;
          break;
        }
      }
      if (has_dormant) {
        reviveDormantLoops();
        last_gnc_revive_to_id_ = edge.to_id;
      }
    }
  }
}

void PoseGraph2D::reviveDormantLoops()
{
  for (auto & e : edges_) {
    if (e.is_loop_closure) {
      e.gnc_dormant = false;
      e.gnc_reject_streak = 0u;
    }
  }
}

void PoseGraph2D::syncGncStateFrom(const PoseGraph2D & other)
{
  const std::size_t n = std::min(edges_.size(), other.edges_.size());
  for (std::size_t i = 0; i < n; ++i) {
    auto & dst = edges_[i];
    const auto & src = other.edges_[i];
    if (dst.is_loop_closure && src.is_loop_closure &&
      dst.from_id == src.from_id && dst.to_id == src.to_id)
    {
      dst.gnc_reject_streak = src.gnc_reject_streak;
      dst.gnc_dormant = src.gnc_dormant;
    }
  }
}

bool PoseGraph2D::removeEdgeByIndex(std::size_t edge_index)
{
  if (edge_index >= edges_.size()) {
    return false;
  }
  if (edges_[edge_index].is_loop_closure && num_loop_edges_ > 0u) {
    --num_loop_edges_;
  }
  edges_.erase(edges_.begin() + static_cast<std::ptrdiff_t>(edge_index));
  return true;
}

void PoseGraph2D::setNodePose(int node_id, const Pose2 & pose)
{
  if (node_id >= 0 && static_cast<std::size_t>(node_id) < nodes_.size()) {
    nodes_[static_cast<std::size_t>(node_id)].pose = pose;
  }
}

Pose2 PoseGraph2D::nodePose(int node_id) const
{
  if (node_id >= 0 && static_cast<std::size_t>(node_id) < nodes_.size()) {
    return nodes_[static_cast<std::size_t>(node_id)].pose;
  }
  return Pose2{};
}

bool PoseGraph2D::isNodeFixed(int node_id) const
{
  if (node_id >= 0 && static_cast<std::size_t>(node_id) < nodes_.size()) {
    return nodes_[static_cast<std::size_t>(node_id)].fixed;
  }
  return false;
}

void PoseGraph2D::clear()
{
  nodes_.clear();
  edges_.clear();
  num_loop_edges_ = 0;
  last_gnc_revive_to_id_ = -1000;
  calib_state_ = JointCalibState{};
}

Eigen::Vector3d PoseGraph2D::edgeError(
  const Pose2 & pi, const Pose2 & pj, const Pose2 & z_ij)
{
  const double c = std::cos(pi.theta);
  const double s = std::sin(pi.theta);
  const double dx = pj.x - pi.x;
  const double dy = pj.y - pi.y;

  // e = [R_i^T (t_j - t_i) - z_t; wrap(theta_j - theta_i - z_theta)]
  Eigen::Vector3d e;
  e(0) = c * dx + s * dy - z_ij.x;
  e(1) = -s * dx + c * dy - z_ij.y;
  e(2) = wrap_angle(pj.theta - pi.theta - z_ij.theta);
  return e;
}

double PoseGraph2D::robustCost(double e_omega_e, bool use_cauchy, double delta)
{
  if (!use_cauchy) {
    return 0.5 * e_omega_e;
  }
  const double d2 = std::max(1e-6, delta * delta);
  return 0.5 * d2 * std::log(1.0 + e_omega_e / d2);
}

double PoseGraph2D::robustWeight(double e_omega_e, bool use_cauchy, double delta)
{
  if (!use_cauchy) {
    return 1.0;
  }
  const double d2 = std::max(1e-6, delta * delta);
  return 1.0 / (1.0 + e_omega_e / d2);
}

double PoseGraph2D::gncTlsWeight(double r2, double barc2, double mu)
{
  const double c2 = std::max(1e-6, barc2);
  const double m = std::max(1e-6, mu);
  const double r2_pos = std::max(0.0, r2);
  const double lo = (m / (m + 1.0)) * c2;
  const double hi = ((m + 1.0) / m) * c2;
  if (r2_pos <= lo) {
    return 1.0;
  }
  if (r2_pos >= hi) {
    return 0.0;
  }
  const double w = std::sqrt(c2 * m * (m + 1.0) / r2_pos) - m;
  return std::clamp(w, 0.0, 1.0);
}

double PoseGraph2D::evaluateCost(double cauchy_delta) const
{
  double total = 0.0;
  for (const auto & edge : edges_) {
    const Eigen::Vector3d e = edgeError(
      nodes_[static_cast<std::size_t>(edge.from_id)].pose,
      nodes_[static_cast<std::size_t>(edge.to_id)].pose,
      edge.measurement);
    const double e_omega_e = std::max(0.0, e.dot(edge.information * e));
    total += robustCost(e_omega_e, edge.is_loop_closure, cauchy_delta);
  }
  return total;
}

namespace
{

// PCM（成对一致性最大化）离群闭环边预筛选：
// 沿里程计链检查闭环对 (e_a, e_b) 构成的 4 边环路闭合误差 z_a * D_v * z_b^-1 * D_u^-1。
// - 互为一致的真闭环会形成高连通团（neighbors >= 2），放宽其 Cauchy 尺度充分拉回大环路；
// - 局部邻域内存在其他闭环却与所有邻近闭环冲突的孤立误闭环直接剔除（权重置 0）。
void computePcmLoopWeights(
  std::size_t num_nodes,
  const std::vector<PoseEdge2D> & edges,
  std::vector<double> & loop_delta_scale)
{
  loop_delta_scale.assign(edges.size(), 1.0);
  std::vector<std::size_t> loop_indices;
  for (std::size_t i = 0; i < edges.size(); ++i) {
    if (edges[i].is_loop_closure) {
      loop_indices.push_back(i);
    }
  }
  const std::size_t L = loop_indices.size();
  if (L < 3u || num_nodes < 2u) {
    return;
  }

  // 1. 沿顺序里程计边积分得到无闭环里程计链位姿与累计里程
  std::vector<Pose2> odom_pose(num_nodes);
  std::vector<double> odom_dist(num_nodes, 0.0);
  std::vector<bool> has_step(num_nodes, false);
  std::vector<Pose2> step_meas(num_nodes);
  for (const auto & e : edges) {
    if (!e.is_loop_closure && e.kind == PoseEdgeKind::kGeneric &&
      e.to_id == e.from_id + 1 && e.information(0, 0) > 0.0 &&
      e.from_id >= 0 && static_cast<std::size_t>(e.to_id) < num_nodes)
    {
      has_step[static_cast<std::size_t>(e.to_id)] = true;
      step_meas[static_cast<std::size_t>(e.to_id)] = e.measurement;
    }
  }
  for (std::size_t i = 1; i < num_nodes; ++i) {
    if (has_step[i]) {
      odom_pose[i] = odom_pose[i - 1u] * step_meas[i];
      odom_dist[i] = odom_dist[i - 1u] +
        std::hypot(step_meas[i].x, step_meas[i].y);
    } else {
      odom_pose[i] = odom_pose[i - 1u];
      odom_dist[i] = odom_dist[i - 1u];
    }
  }

  // 2. 计算邻近闭环对的环路成对一致性
  std::vector<int> consistent_cnt(L, 0);
  std::vector<int> nearby_cnt(L, 0);
  for (std::size_t a = 0; a < L; ++a) {
    const auto & ea = edges[loop_indices[a]];
    const auto u1 = static_cast<std::size_t>(ea.from_id);
    const auto v1 = static_cast<std::size_t>(ea.to_id);
    for (std::size_t b = a + 1u; b < L; ++b) {
      const auto & eb = edges[loop_indices[b]];
      const auto u2 = static_cast<std::size_t>(eb.from_id);
      const auto v2 = static_cast<std::size_t>(eb.to_id);
      const double seg_u = std::abs(odom_dist[u2] - odom_dist[u1]);
      const double seg_v = std::abs(odom_dist[v2] - odom_dist[v1]);
      const double seg_len = seg_u + seg_v;
      if (seg_len > 35.0) {
        continue;
      }
      if (seg_len <= 18.0) {
        ++nearby_cnt[a];
        ++nearby_cnt[b];
      }
      const Pose2 d_u = odom_pose[u1].inverse() * odom_pose[u2];
      const Pose2 d_v = odom_pose[v1].inverse() * odom_pose[v2];
      const Pose2 cyc = ea.measurement * d_v * eb.measurement.inverse() * d_u.inverse();
      const double t_err = std::hypot(cyc.x, cyc.y);
      const double r_err = std::abs(wrap_angle(cyc.theta));
      const double t_lim = std::max(0.35, 0.06 * seg_len);
      const double r_lim = std::max(0.12, 0.015 * seg_len);
      if (t_err <= t_lim && r_err <= r_lim) {
        ++consistent_cnt[a];
        ++consistent_cnt[b];
      }
    }
  }

  for (std::size_t a = 0; a < L; ++a) {
    const std::size_t ei = loop_indices[a];
    if (nearby_cnt[a] >= 2 && consistent_cnt[a] == 0) {
      // 邻近有 >=2 条闭环但与全部邻近闭环均不一致 -> 判定为离群误闭环并剔除
      loop_delta_scale[ei] = 0.0;
    }
  }
}


inline bool edgeUsesCalib(const PoseEdge2D & edge)
{
  return !edge.is_loop_closure &&
         (edge.kind == PoseEdgeKind::kRawOdom || edge.kind == PoseEdgeKind::kImuYaw);
}

inline Eigen::Vector3d edgeErrorCalib(
  const Pose2 & pi, const Pose2 & pj, const PoseEdge2D & edge,
  const Eigen::Vector3d & c_vec, bool use_calib)
{
  const double c = std::cos(pi.theta);
  const double s = std::sin(pi.theta);
  const double dx = pj.x - pi.x;
  const double dy = pj.y - pi.y;
  Eigen::Vector3d e;
  if (use_calib && edge.kind == PoseEdgeKind::kRawOdom) {
    const double scale = 1.0 + c_vec(0);
    e(0) = c * dx + s * dy - edge.measurement.x * scale;
    e(1) = -s * dx + c * dy - edge.measurement.y * scale;
    e(2) = wrap_angle(
      pj.theta - pi.theta - edge.measurement.theta + c_vec(1) * edge.odom_forward_m);
  } else if (use_calib && edge.kind == PoseEdgeKind::kImuYaw) {
    e(0) = c * dx + s * dy - edge.measurement.x;
    e(1) = -s * dx + c * dy - edge.measurement.y;
    e(2) = wrap_angle(
      pj.theta - pi.theta - edge.measurement.theta + c_vec(2) * edge.imu_dt_s);
  } else {
    e(0) = c * dx + s * dy - edge.measurement.x;
    e(1) = -s * dx + c * dy - edge.measurement.y;
    e(2) = wrap_angle(pj.theta - pi.theta - edge.measurement.theta);
  }
  return e;
}

inline Eigen::Matrix3d calibJacobian(const PoseEdge2D & edge)
{
  Eigen::Matrix3d Jc = Eigen::Matrix3d::Zero();
  if (edge.kind == PoseEdgeKind::kRawOdom) {
    Jc(0, 0) = -edge.measurement.x;
    Jc(1, 0) = -edge.measurement.y;
    Jc(2, 1) = edge.odom_forward_m;
  } else if (edge.kind == PoseEdgeKind::kImuYaw) {
    Jc(2, 2) = edge.imu_dt_s;
  }
  return Jc;
}

inline void clampCalibVec(Eigen::Vector3d & c_vec)
{
  c_vec(0) = std::clamp(c_vec(0), -0.25, 0.25);
  c_vec(1) = std::clamp(c_vec(1), -0.02, 0.02);
  c_vec(2) = std::clamp(c_vec(2), -0.10, 0.10);
}

}  // namespace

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

  // 构建紧凑自由节点映射，供全退火阶段复用单次稀疏符号分解
  std::vector<int> free_idx(nodes_.size(), -1);
  int num_free = 0;
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    if (!nodes_[i].fixed) {
      free_idx[i] = num_free++;
    }
  }
  if (num_free == static_cast<int>(nodes_.size())) {
    free_idx[0] = -1;
    num_free = 0;
    for (std::size_t i = 1; i < nodes_.size(); ++i) {
      free_idx[i] = num_free++;
    }
  }
  if (num_free == 0) {
    total_stats.converged = true;
    return total_stats;
  }

  const int dim = 3 * num_free;
  std::vector<std::size_t> active_edges;
  active_edges.reserve(edges_.size());
  for (std::size_t ei = 0; ei < edges_.size(); ++ei) {
    if (edges_[ei].is_loop_closure && dormancy_enabled && edges_[ei].gnc_dormant) {
      continue;
    }
    active_edges.push_back(ei);
  }

  using Triplet = Eigen::Triplet<double>;
  std::vector<Triplet> pat_triplets;
  pat_triplets.reserve(active_edges.size() * 21u + static_cast<std::size_t>(dim));
  for (int k = 0; k < dim; ++k) {
    pat_triplets.emplace_back(k, k, 0.0);
  }
  auto add_lower_pat = [&](int r_blk, int c_blk) {
      const int r0 = 3 * r_blk;
      const int c0 = 3 * c_blk;
      if (r_blk == c_blk) {
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c <= r; ++c) {
            pat_triplets.emplace_back(r0 + r, c0 + c, 0.0);
          }
        }
      } else {
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            pat_triplets.emplace_back(r0 + r, c0 + c, 0.0);
          }
        }
      }
    };
  for (std::size_t ei : active_edges) {
    const int fi = free_idx[static_cast<std::size_t>(edges_[ei].from_id)];
    const int fj = free_idx[static_cast<std::size_t>(edges_[ei].to_id)];
    if (fi >= 0) {
      add_lower_pat(fi, fi);
    }
    if (fj >= 0) {
      add_lower_pat(fj, fj);
    }
    if (fi >= 0 && fj >= 0) {
      add_lower_pat(std::max(fi, fj), std::min(fi, fj));
    }
  }

  Eigen::SparseMatrix<double> H(dim, dim);
  H.setFromTriplets(pat_triplets.begin(), pat_triplets.end());
  H.makeCompressed();
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower> solver;
  solver.analyzePattern(H);

  const int * outer_ptr = H.outerIndexPtr();
  const int * inner_ptr = H.innerIndexPtr();
  auto find_slot = [&](int row, int col) -> int {
      const int beg = outer_ptr[col];
      const int end = outer_ptr[col + 1];
      const int * it = std::lower_bound(inner_ptr + beg, inner_ptr + end, row);
      return static_cast<int>(it - inner_ptr);
    };

  std::vector<int> diag_slots(static_cast<std::size_t>(dim));
  for (int k = 0; k < dim; ++k) {
    diag_slots[static_cast<std::size_t>(k)] = find_slot(k, k);
  }

  struct GncEdgeSlots
  {
    std::size_t ei{0};
    int fi{-1};
    int fj{-1};
    bool off_transposed{false};
    int ii[6]{};
    int jj[6]{};
    int off[9]{};
  };
  std::vector<GncEdgeSlots> edge_slots;
  edge_slots.reserve(active_edges.size());
  for (std::size_t ei : active_edges) {
    GncEdgeSlots es;
    es.ei = ei;
    es.fi = free_idx[static_cast<std::size_t>(edges_[ei].from_id)];
    es.fj = free_idx[static_cast<std::size_t>(edges_[ei].to_id)];
    if (es.fi >= 0) {
      const int r0 = 3 * es.fi;
      int idx = 0;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c <= r; ++c) {
          es.ii[idx++] = find_slot(r0 + r, r0 + c);
        }
      }
    }
    if (es.fj >= 0) {
      const int r0 = 3 * es.fj;
      int idx = 0;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c <= r; ++c) {
          es.jj[idx++] = find_slot(r0 + r, r0 + c);
        }
      }
    }
    if (es.fi >= 0 && es.fj >= 0) {
      const int rb = std::max(es.fi, es.fj);
      const int cb = std::min(es.fi, es.fj);
      es.off_transposed = (es.fi < es.fj);
      const int r0 = 3 * rb;
      const int c0 = 3 * cb;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          es.off[r * 3 + c] = find_slot(r0 + r, c0 + c);
        }
      }
    }
    edge_slots.push_back(es);
  }

  bool has_calib_edges = false;
  if (opt.enable_joint_calib_opt) {
    for (const auto & e : edges_) {
      if (edgeUsesCalib(e)) {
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
  double * const h_vals = H.valuePtr();
  const Eigen::Index nnz = H.nonZeros();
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
        const Eigen::Vector3d e = edgeErrorCalib(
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

        for (const auto & es : edge_slots) {
          const double w = edge_weight[es.ei];
          if (w <= 0.0) {
            continue;
          }
          const auto & edge = edges_[es.ei];
          const Pose2 & pi = nodes_[static_cast<std::size_t>(edge.from_id)].pose;
          const Pose2 & pj = nodes_[static_cast<std::size_t>(edge.to_id)].pose;
          const Eigen::Vector3d e = edgeErrorCalib(pi, pj, edge, c_vec, has_calib_edges);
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
            const Eigen::Matrix3d JiT_O = Ji.transpose() * Omega;
            const Eigen::Matrix3d Hii = JiT_O * Ji;
            h_vals[es.ii[0]] += Hii(0, 0);
            h_vals[es.ii[1]] += Hii(1, 0);
            h_vals[es.ii[2]] += Hii(1, 1);
            h_vals[es.ii[3]] += Hii(2, 0);
            h_vals[es.ii[4]] += Hii(2, 1);
            h_vals[es.ii[5]] += Hii(2, 2);
            b.segment<3>(3 * es.fi).noalias() += JiT_O * e;
            diag_h.segment<3>(3 * es.fi) += Hii.diagonal();
          }
          if (es.fj >= 0) {
            const Eigen::Matrix3d JjT_O = Jj.transpose() * Omega;
            const Eigen::Matrix3d Hjj = JjT_O * Jj;
            h_vals[es.jj[0]] += Hjj(0, 0);
            h_vals[es.jj[1]] += Hjj(1, 0);
            h_vals[es.jj[2]] += Hjj(1, 1);
            h_vals[es.jj[3]] += Hjj(2, 0);
            h_vals[es.jj[4]] += Hjj(2, 1);
            h_vals[es.jj[5]] += Hjj(2, 2);
            b.segment<3>(3 * es.fj).noalias() += JjT_O * e;
            diag_h.segment<3>(3 * es.fj) += Hjj.diagonal();
          }
          if (es.fi >= 0 && es.fj >= 0) {
            const Eigen::Matrix3d Hij = Ji.transpose() * Omega * Jj;
            if (!es.off_transposed) {
              for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                  h_vals[es.off[r * 3 + col]] += Hij(r, col);
                }
              }
            } else {
              for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                  h_vals[es.off[r * 3 + col]] += Hij(col, r);
                }
              }
            }
          }
        }

        for (int k = 0; k < dim; ++k) {
          h_vals[diag_slots[static_cast<std::size_t>(k)]] +=
            lambda * std::max(1.0, diag_h(k));
        }

        solver.factorize(H);
        if (solver.info() != Eigen::Success) {
          lambda = std::min(opt.lm_max_lambda, lambda * 10.0);
          continue;
        }
        const Eigen::VectorXd delta = solver.solve(-b);
        if (solver.info() != Eigen::Success || !delta.allFinite()) {
          lambda = std::min(opt.lm_max_lambda, lambda * 10.0);
          continue;
        }

        for (std::size_t i = 0; i < nodes_.size(); ++i) {
          backup[i] = nodes_[i].pose;
          const int fi = free_idx[i];
          if (fi >= 0) {
            nodes_[i].pose.x += delta(3 * fi);
            nodes_[i].pose.y += delta(3 * fi + 1);
            nodes_[i].pose.theta = wrap_angle(nodes_[i].pose.theta + delta(3 * fi + 2));
          }
        }

        const double cand_cost = eval_weighted_cost();
        ++total_stats.iterations;
        if (cand_cost <= cur_cost + 1e-12) {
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

  // 最终按收敛权重精修（启用联合外参标定时回退至 optimize 同步更新标定后验协方差）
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

PoseGraphStats PoseGraph2D::optimize(const PoseGraphOptions & opt)
{
  if (opt.use_gnc_tls && numLoopEdges() > 0u) {
    return optimizeGncTls(opt);
  }
  PoseGraphStats stats;
  if (nodes_.size() < 2 || edges_.empty()) {
    stats.converged = true;
    return stats;
  }
  bool has_calib_edges = false;
  if (opt.enable_joint_calib_opt) {
    for (const auto & e : edges_) {
      if (edgeUsesCalib(e)) {
        has_calib_edges = true;
        break;
      }
    }
  }
  const bool use_calib = opt.enable_joint_calib_opt && has_calib_edges;

  if (numLoopEdges() == 0u && !use_calib) {
    const double init_c = evaluateCost(opt.cauchy_delta);
    if (init_c < 1e-12) {
      stats.initial_cost = init_c;
      stats.final_cost = init_c;
      stats.converged = true;
      return stats;
    }
  }

  // 将所有未固定节点映射到紧凑的自由变量索引 [0, num_free)
  std::vector<int> free_idx(nodes_.size(), -1);
  int num_free = 0;
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    if (!nodes_[i].fixed) {
      free_idx[i] = num_free++;
    }
  }
  // 若所有节点均未固定，默认锚定 0 号节点防止全局零空间漂移
  if (num_free == static_cast<int>(nodes_.size())) {
    free_idx[0] = -1;
    num_free = 0;
    for (std::size_t i = 1; i < nodes_.size(); ++i) {
      free_idx[i] = num_free++;
    }
  }
  if (num_free == 0) {
    stats.converged = true;
    return stats;
  }

  const int c_blk = use_calib ? num_free : -1;
  const int c_base = 3 * num_free;
  const int dim = use_calib ? (c_base + 3) : c_base;
  const Eigen::Vector3d prior_std(
    std::max(1e-4, opt.calib_wheel_scale_prior_std),
    std::max(1e-5, opt.calib_wheel_yaw_prior_std),
    std::max(1e-5, opt.calib_imu_bias_prior_std));
  const Eigen::Vector3d prior_info(
    1.0 / (prior_std(0) * prior_std(0)),
    1.0 / (prior_std(1) * prior_std(1)),
    1.0 / (prior_std(2) * prior_std(2)));
  Eigen::Vector3d c_vec(
    calib_state_.wheel_scale_delta,
    calib_state_.wheel_straight_yaw_rad_per_m,
    calib_state_.imu_gyro_bias_delta);
  if (!use_calib) {
    c_vec.setZero();
  }
  std::vector<double> loop_delta_scale;
  computePcmLoopWeights(nodes_.size(), edges_, loop_delta_scale);

  // 对经多帧一致性确认且初值残差较大的大环路闭环，GNC 第一阶段按初始残差放宽 Cauchy 尺度，
  // 使其在数米级大环路处仍能提供足够梯度拉回位姿，随后第二阶段切回标准 cauchy_delta 精细收敛。
  std::vector<double> stage1_scale = loop_delta_scale;
  bool has_large_confirmed_loop = false;
  for (std::size_t ei = 0; ei < edges_.size(); ++ei) {
    const auto & edge = edges_[ei];
    if (!edge.is_loop_closure || !edge.multi_frame_confirmed || loop_delta_scale[ei] <= 0.0) {
      continue;
    }
    const Eigen::Vector3d e = edgeError(
      nodes_[static_cast<std::size_t>(edge.from_id)].pose,
      nodes_[static_cast<std::size_t>(edge.to_id)].pose,
      edge.measurement);
    const double e_omega_e = std::max(0.0, e.dot(edge.information * e));
    const double maha = std::sqrt(e_omega_e);
    if (maha > 5.0 * std::max(0.1, opt.cauchy_delta)) {
      stage1_scale[ei] = std::max(
        loop_delta_scale[ei],
        2.0 * maha / std::max(0.1, opt.cauchy_delta));
      has_large_confirmed_loop = true;
    }
  }

  using Triplet = Eigen::Triplet<double>;
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower> solver;

  // 预构建下三角稀疏矩阵结构与直接写入偏移，避免每轮 LM 迭代重复 setFromTriplets 排序与分配
  auto run_lm_stage = [&](const std::vector<double> & scales, int max_iters,
    bool record_init, bool compute_calib_cov) {
      std::vector<std::size_t> active_edges;
      active_edges.reserve(edges_.size());
      for (std::size_t ei = 0; ei < edges_.size(); ++ei) {
        if (edges_[ei].is_loop_closure && scales[ei] <= 0.0) {
          continue;
        }
        active_edges.push_back(ei);
      }

      std::vector<Triplet> pat_triplets;
      pat_triplets.reserve(active_edges.size() * 39u + static_cast<std::size_t>(dim) + 6u);
      for (int k = 0; k < dim; ++k) {
        pat_triplets.emplace_back(k, k, 0.0);
      }
      auto add_lower_pat = [&](int r_blk, int c_blk) {
          const int r0 = 3 * r_blk;
          const int c0 = 3 * c_blk;
          if (r_blk == c_blk) {
            for (int r = 0; r < 3; ++r) {
              for (int c = 0; c <= r; ++c) {
                pat_triplets.emplace_back(r0 + r, c0 + c, 0.0);
              }
            }
          } else {
            for (int r = 0; r < 3; ++r) {
              for (int c = 0; c < 3; ++c) {
                pat_triplets.emplace_back(r0 + r, c0 + c, 0.0);
              }
            }
          }
        };
      if (use_calib) {
        add_lower_pat(c_blk, c_blk);
      }
      for (std::size_t ei : active_edges) {
        const int fi = free_idx[static_cast<std::size_t>(edges_[ei].from_id)];
        const int fj = free_idx[static_cast<std::size_t>(edges_[ei].to_id)];
        if (fi >= 0) {add_lower_pat(fi, fi);}
        if (fj >= 0) {add_lower_pat(fj, fj);}
        if (fi >= 0 && fj >= 0) {
          if (fi >= fj) {
            add_lower_pat(fi, fj);
          } else {
            add_lower_pat(fj, fi);
          }
        }
        if (use_calib && edgeUsesCalib(edges_[ei])) {
          if (fi >= 0) {add_lower_pat(c_blk, fi);}
          if (fj >= 0) {add_lower_pat(c_blk, fj);}
        }
      }

      Eigen::SparseMatrix<double> H(dim, dim);
      H.setFromTriplets(pat_triplets.begin(), pat_triplets.end());
      H.makeCompressed();
      solver.analyzePattern(H);

      const int * outer = H.outerIndexPtr();
      const int * inner = H.innerIndexPtr();
      auto find_slot = [&](int row, int col) -> int {
          const int beg = outer[col];
          const int end = outer[col + 1];
          const int * it = std::lower_bound(inner + beg, inner + end, row);
          return static_cast<int>(it - inner);
        };

      std::vector<int> diag_slots(static_cast<std::size_t>(dim));
      for (int k = 0; k < dim; ++k) {
        diag_slots[static_cast<std::size_t>(k)] = find_slot(k, k);
      }

      int cc_slots[6]{};
      if (use_calib) {
        int idx = 0;
        for (int r = 0; r < 3; ++r) {
          for (int col = 0; col <= r; ++col) {
            cc_slots[idx++] = find_slot(c_base + r, c_base + col);
          }
        }
      }

      struct EdgeSlots
      {
        std::size_t ei{0};
        int fi{-1};
        int fj{-1};
        bool off_transposed{false};
        bool has_calib{false};
        int ii[6]{};
        int jj[6]{};
        int off[9]{};
        int ci[9]{};
        int cj[9]{};
      };
      std::vector<EdgeSlots> edge_slots;
      edge_slots.reserve(active_edges.size());
      for (std::size_t ei : active_edges) {
        EdgeSlots es;
        es.ei = ei;
        es.fi = free_idx[static_cast<std::size_t>(edges_[ei].from_id)];
        es.fj = free_idx[static_cast<std::size_t>(edges_[ei].to_id)];
        if (es.fi >= 0) {
          const int r0 = 3 * es.fi;
          int idx = 0;
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c <= r; ++c) {
              es.ii[idx++] = find_slot(r0 + r, r0 + c);
            }
          }
        }
        if (es.fj >= 0) {
          const int r0 = 3 * es.fj;
          int idx = 0;
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c <= r; ++c) {
              es.jj[idx++] = find_slot(r0 + r, r0 + c);
            }
          }
        }
        if (es.fi >= 0 && es.fj >= 0) {
          const int rb = std::max(es.fi, es.fj);
          const int cb = std::min(es.fi, es.fj);
          es.off_transposed = (es.fi < es.fj);
          const int r0 = 3 * rb;
          const int c0 = 3 * cb;
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
              es.off[r * 3 + c] = find_slot(r0 + r, c0 + c);
            }
          }
        }
        if (use_calib && edgeUsesCalib(edges_[ei])) {
          es.has_calib = true;
          if (es.fi >= 0) {
            const int c0 = 3 * es.fi;
            for (int r = 0; r < 3; ++r) {
              for (int col = 0; col < 3; ++col) {
                es.ci[r * 3 + col] = find_slot(c_base + r, c0 + col);
              }
            }
          }
          if (es.fj >= 0) {
            const int c0 = 3 * es.fj;
            for (int r = 0; r < 3; ++r) {
              for (int col = 0; col < 3; ++col) {
                es.cj[r * 3 + col] = find_slot(c_base + r, c0 + col);
              }
            }
          }
        }
        edge_slots.push_back(es);
      }

      auto eval_weighted_cost = [&]() {
          double total = 0.0;
          for (std::size_t ei : active_edges) {
            const auto & edge = edges_[ei];
            const double sc = scales[ei];
            const Eigen::Vector3d e = edgeErrorCalib(
              nodes_[static_cast<std::size_t>(edge.from_id)].pose,
              nodes_[static_cast<std::size_t>(edge.to_id)].pose,
              edge, c_vec, use_calib);
            const double e_omega_e = std::max(0.0, e.dot(edge.information * e));
            total += robustCost(e_omega_e, edge.is_loop_closure, opt.cauchy_delta * sc);
          }
          if (use_calib) {
            total += 0.5 * (
              prior_info(0) * c_vec(0) * c_vec(0) +
              prior_info(1) * c_vec(1) * c_vec(1) +
              prior_info(2) * c_vec(2) * c_vec(2));
          }
          return total;
        };

      double cur_cost = eval_weighted_cost();
      if (record_init) {
        stats.initial_cost = cur_cost;
      }
      stats.final_cost = cur_cost;
      double lambda = std::max(1e-8, opt.lm_init_lambda);

      double * const h_vals = H.valuePtr();
      const Eigen::Index nnz = H.nonZeros();
      Eigen::VectorXd b(dim);
      Eigen::VectorXd diag_h(dim);

      for (int iter = 0; iter < max_iters; ++iter) {
        std::fill_n(h_vals, nnz, 0.0);
        b.setZero();
        diag_h.setZero();

        for (const auto & es : edge_slots) {
          const auto & edge = edges_[es.ei];
          const double sc = scales[es.ei];
          const Pose2 & pi = nodes_[static_cast<std::size_t>(edge.from_id)].pose;
          const Pose2 & pj = nodes_[static_cast<std::size_t>(edge.to_id)].pose;

          const Eigen::Vector3d e = edgeErrorCalib(pi, pj, edge, c_vec, use_calib);
          const double e_omega_e = std::max(0.0, e.dot(edge.information * e));
          const double w = robustWeight(e_omega_e, edge.is_loop_closure, opt.cauchy_delta * sc);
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
            const Eigen::Matrix3d JiT_O = Ji.transpose() * Omega;
            const Eigen::Matrix3d Hii = JiT_O * Ji;
            h_vals[es.ii[0]] += Hii(0, 0);
            h_vals[es.ii[1]] += Hii(1, 0);
            h_vals[es.ii[2]] += Hii(1, 1);
            h_vals[es.ii[3]] += Hii(2, 0);
            h_vals[es.ii[4]] += Hii(2, 1);
            h_vals[es.ii[5]] += Hii(2, 2);
            b.segment<3>(3 * es.fi).noalias() += JiT_O * e;
            diag_h.segment<3>(3 * es.fi) += Hii.diagonal();
          }
          if (es.fj >= 0) {
            const Eigen::Matrix3d JjT_O = Jj.transpose() * Omega;
            const Eigen::Matrix3d Hjj = JjT_O * Jj;
            h_vals[es.jj[0]] += Hjj(0, 0);
            h_vals[es.jj[1]] += Hjj(1, 0);
            h_vals[es.jj[2]] += Hjj(1, 1);
            h_vals[es.jj[3]] += Hjj(2, 0);
            h_vals[es.jj[4]] += Hjj(2, 1);
            h_vals[es.jj[5]] += Hjj(2, 2);
            b.segment<3>(3 * es.fj).noalias() += JjT_O * e;
            diag_h.segment<3>(3 * es.fj) += Hjj.diagonal();
          }
          if (es.fi >= 0 && es.fj >= 0) {
            const Eigen::Matrix3d Hij = Ji.transpose() * Omega * Jj;
            if (!es.off_transposed) {
              for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                  h_vals[es.off[r * 3 + col]] += Hij(r, col);
                }
              }
            } else {
              for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                  h_vals[es.off[r * 3 + col]] += Hij(col, r);
                }
              }
            }
          }
          if (es.has_calib) {
            const Eigen::Matrix3d Jc = calibJacobian(edge);
            const Eigen::Matrix3d JcT_O = Jc.transpose() * Omega;
            const Eigen::Matrix3d Hcc = JcT_O * Jc;
            h_vals[cc_slots[0]] += Hcc(0, 0);
            h_vals[cc_slots[1]] += Hcc(1, 0);
            h_vals[cc_slots[2]] += Hcc(1, 1);
            h_vals[cc_slots[3]] += Hcc(2, 0);
            h_vals[cc_slots[4]] += Hcc(2, 1);
            h_vals[cc_slots[5]] += Hcc(2, 2);
            b.segment<3>(c_base).noalias() += JcT_O * e;
            diag_h.segment<3>(c_base) += Hcc.diagonal();
            if (es.fi >= 0) {
              const Eigen::Matrix3d Hci = JcT_O * Ji;
              for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                  h_vals[es.ci[r * 3 + col]] += Hci(r, col);
                }
              }
            }
            if (es.fj >= 0) {
              const Eigen::Matrix3d Hcj = JcT_O * Jj;
              for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                  h_vals[es.cj[r * 3 + col]] += Hcj(r, col);
                }
              }
            }
          }
        }

        if (use_calib) {
          h_vals[cc_slots[0]] += prior_info(0);
          h_vals[cc_slots[2]] += prior_info(1);
          h_vals[cc_slots[5]] += prior_info(2);
          b(c_base + 0) += prior_info(0) * c_vec(0);
          b(c_base + 1) += prior_info(1) * c_vec(1);
          b(c_base + 2) += prior_info(2) * c_vec(2);
          diag_h.segment<3>(c_base) += prior_info;
        }

        for (int k = 0; k < dim; ++k) {
          h_vals[diag_slots[static_cast<std::size_t>(k)]] +=
            lambda * std::max(1.0, diag_h(k));
        }

        solver.factorize(H);
        if (solver.info() != Eigen::Success) {
          lambda = std::min(opt.lm_max_lambda, lambda * 10.0);
          continue;
        }

        const Eigen::VectorXd delta = solver.solve(-b);
        if (solver.info() != Eigen::Success || !delta.allFinite()) {
          lambda = std::min(opt.lm_max_lambda, lambda * 10.0);
          continue;
        }

        std::vector<Pose2> backup(nodes_.size());
        const Eigen::Vector3d c_backup = c_vec;
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
          backup[i] = nodes_[i].pose;
          const int fi = free_idx[i];
          if (fi >= 0) {
            nodes_[i].pose.x += delta(3 * fi);
            nodes_[i].pose.y += delta(3 * fi + 1);
            nodes_[i].pose.theta = wrap_angle(nodes_[i].pose.theta + delta(3 * fi + 2));
          }
        }
        if (use_calib) {
          c_vec += delta.segment<3>(c_base);
          clampCalibVec(c_vec);
        }

        const double cand_cost = eval_weighted_cost();
        ++stats.iterations;

        if (cand_cost <= cur_cost + 1e-12) {
          const double rel_drop =
            (cur_cost - cand_cost) / std::max(1.0, cur_cost);
          cur_cost = cand_cost;
          stats.final_cost = cur_cost;
          lambda = std::max(1e-7, lambda * 0.35);

          if (delta.norm() < opt.step_norm_tol || rel_drop < opt.rel_cost_tol) {
            stats.converged = true;
            break;
          }
        } else {
          for (std::size_t i = 0; i < nodes_.size(); ++i) {
            nodes_[i].pose = backup[i];
          }
          c_vec = c_backup;
          lambda = std::min(opt.lm_max_lambda, lambda * 5.0);
          if (lambda >= opt.lm_max_lambda) {
            break;
          }
        }
      }

      if (use_calib && compute_calib_cov) {
        // 利用最后一次收敛后的稀疏 Cholesky 分解做 3 次回代，结合后验单位权方差因子 σ_0
        // 计算精确边际后验标准差，使显著性检验不受保守图权重人为放大的影响
        double chi2_odom_xy = 0.0;
        double chi2_odom_yaw = 0.0;
        double chi2_imu_yaw = 0.0;
        int n_odom = 0;
        int n_imu = 0;
        for (std::size_t ei : active_edges) {
          const auto & edge = edges_[ei];
          if (edge.kind == PoseEdgeKind::kRawOdom) {
            const Eigen::Vector3d e = edgeErrorCalib(
              nodes_[static_cast<std::size_t>(edge.from_id)].pose,
              nodes_[static_cast<std::size_t>(edge.to_id)].pose,
              edge, c_vec, true);
            chi2_odom_xy += e(0) * e(0) * edge.information(0, 0) +
              e(1) * e(1) * edge.information(1, 1);
            chi2_odom_yaw += e(2) * e(2) * edge.information(2, 2);
            ++n_odom;
          } else if (edge.kind == PoseEdgeKind::kImuYaw) {
            const Eigen::Vector3d e = edgeErrorCalib(
              nodes_[static_cast<std::size_t>(edge.from_id)].pose,
              nodes_[static_cast<std::size_t>(edge.to_id)].pose,
              edge, c_vec, true);
            chi2_imu_yaw += e(2) * e(2) * edge.information(2, 2);
            ++n_imu;
          }
        }
        const Eigen::Vector3d sigma0(
          (n_odom >= 10) ? std::clamp(std::sqrt(chi2_odom_xy / (2.0 * (n_odom - 1))), 0.01, 5.0) : 1.0,
          (n_odom >= 10) ? std::clamp(std::sqrt(chi2_odom_yaw / (n_odom - 1)), 0.01, 5.0) : 1.0,
          (n_imu >= 10) ? std::clamp(std::sqrt(chi2_imu_yaw / (n_imu - 1)), 0.01, 5.0) : 1.0);
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(dim);
        Eigen::Vector3d std_out = prior_std;
        for (int k = 0; k < 3; ++k) {
          rhs.setZero();
          rhs(c_base + k) = 1.0;
          const Eigen::VectorXd col = solver.solve(rhs);
          if (solver.info() == Eigen::Success && std::isfinite(col(c_base + k)) &&
            col(c_base + k) > 0.0)
          {
            std_out(k) = std::min(prior_std(k), sigma0(k) * std::sqrt(col(c_base + k)));
          }
        }
        calib_state_.wheel_scale_delta = c_vec(0);
        calib_state_.wheel_straight_yaw_rad_per_m = c_vec(1);
        calib_state_.imu_gyro_bias_delta = c_vec(2);
        calib_state_.wheel_scale_std = std_out(0);
        calib_state_.wheel_straight_yaw_std = std_out(1);
        calib_state_.imu_gyro_bias_std = std_out(2);
        calib_state_.valid = true;
      }
    };

  if (has_large_confirmed_loop) {
    const int stage1_iters = std::max(8, opt.max_iterations / 2);
    run_lm_stage(stage1_scale, stage1_iters, true, false);
    stats.converged = false;
    run_lm_stage(loop_delta_scale, opt.max_iterations, false, true);
  } else {
    run_lm_stage(loop_delta_scale, opt.max_iterations, true, true);
  }



  return stats;
}

PoseGraphStats PoseGraph2D::optimizeLocalSpan(
  int min_node_id, int max_node_id, const PoseGraphOptions & opt)
{
  PoseGraphStats stats;
  const int n_total = static_cast<int>(nodes_.size());
  if (n_total < 2 || edges_.empty()) {
    stats.converged = true;
    return stats;
  }
  const int lo = std::clamp(min_node_id, 0, n_total - 1);
  const int hi = std::clamp(max_node_id, lo, n_total - 1);
  if (lo == 0 && hi == n_total - 1) {
    return optimize(opt);
  }
  if (hi - lo < 1) {
    stats.converged = true;
    return stats;
  }

  // 构建局部子图：锚定 lo 节点，纳入两端均落在 [lo, hi] 内的全部约束边
  PoseGraph2D sub;
  for (int id = lo; id <= hi; ++id) {
    const bool fix = (id == lo) || nodes_[static_cast<std::size_t>(id)].fixed;
    sub.addNode(nodes_[static_cast<std::size_t>(id)].pose, fix);
  }
  for (const auto & e : edges_) {
    if (e.from_id >= lo && e.from_id <= hi && e.to_id >= lo && e.to_id <= hi) {
      PoseEdge2D se = e;
      se.from_id -= lo;
      se.to_id -= lo;
      sub.addEdge(se);
    }
  }
  stats = sub.optimize(opt);

  const Pose2 old_hi = nodes_[static_cast<std::size_t>(hi)].pose;
  for (int id = lo; id <= hi; ++id) {
    nodes_[static_cast<std::size_t>(id)].pose = sub.nodePose(id - lo);
  }
  const Pose2 new_hi = nodes_[static_cast<std::size_t>(hi)].pose;
  const Pose2 tail_corr = new_hi * old_hi.inverse();
  for (int id = hi + 1; id < n_total; ++id) {
    nodes_[static_cast<std::size_t>(id)].pose =
      tail_corr * nodes_[static_cast<std::size_t>(id)].pose;
  }
  return stats;
}

PoseGraphStats PoseGraph2D::optimizeSubmapCondensed(
  const std::vector<int> & anchor_kf_ids, const PoseGraphOptions & opt)
{
  PoseGraphStats stats;
  const int n_total = static_cast<int>(nodes_.size());
  if (n_total < 2 || edges_.empty()) {
    stats.converged = true;
    return stats;
  }

  // 1. 清洗、排序并去重子图锚点列表，确保节点 0 始终作为首个子图锚点
  std::vector<int> anchors;
  anchors.reserve(anchor_kf_ids.size() + 1u);
  anchors.push_back(0);
  for (int id : anchor_kf_ids) {
    if (id >= 0 && id < n_total) {
      anchors.push_back(id);
    }
  }
  std::sort(anchors.begin(), anchors.end());
  anchors.erase(std::unique(anchors.begin(), anchors.end()), anchors.end());

  const std::size_t m = anchors.size();
  if (m < 2u || m >= static_cast<std::size_t>(n_total)) {
    return optimize(opt);
  }

  // 2. O(N) 归属映射与子图内刚性相对偏移缓存
  std::vector<int> owner(static_cast<std::size_t>(n_total), 0);
  std::vector<Pose2> rel_in_sm(static_cast<std::size_t>(n_total));
  std::vector<bool> sm_fixed(m, false);
  std::size_t cur_sm = 0;
  for (int k = 0; k < n_total; ++k) {
    while (cur_sm + 1u < m && k >= anchors[cur_sm + 1u]) {
      ++cur_sm;
    }
    owner[static_cast<std::size_t>(k)] = static_cast<int>(cur_sm);
    const int anchor_id = anchors[cur_sm];
    rel_in_sm[static_cast<std::size_t>(k)] =
      nodes_[static_cast<std::size_t>(anchor_id)].pose.inverse() *
      nodes_[static_cast<std::size_t>(k)].pose;
    if (nodes_[static_cast<std::size_t>(k)].fixed) {
      sm_fixed[cur_sm] = true;
    }
  }

  // 3. 构建 M 节点子图级位姿图，利用 SE(2) 伴随矩阵精确变换跨子图边信息矩阵
  PoseGraph2D condensed;
  for (std::size_t s = 0; s < m; ++s) {
    const int aid = anchors[s];
    (void)condensed.addNode(nodes_[static_cast<std::size_t>(aid)].pose, sm_fixed[s]);
  }
  std::vector<std::size_t> cond_to_orig_edge;
  cond_to_orig_edge.reserve(edges_.size());
  for (std::size_t orig_ei = 0; orig_ei < edges_.size(); ++orig_ei) {
    const auto & e = edges_[orig_ei];
    if (e.kind != PoseEdgeKind::kGeneric) {
      continue;
    }
    if (e.from_id < 0 || e.from_id >= n_total || e.to_id < 0 || e.to_id >= n_total) {
      continue;
    }
    const int si = owner[static_cast<std::size_t>(e.from_id)];
    const int sj = owner[static_cast<std::size_t>(e.to_id)];
    if (si == sj) {
      continue;
    }
    const Pose2 & ti_rel = rel_in_sm[static_cast<std::size_t>(e.from_id)];
    const Pose2 & tj_rel = rel_in_sm[static_cast<std::size_t>(e.to_id)];
    const Pose2 tj_inv = tj_rel.inverse();

    PoseEdge2D ce;
    ce.from_id = si;
    ce.to_id = sj;
    ce.measurement = ti_rel * e.measurement * tj_inv;
    ce.is_loop_closure = e.is_loop_closure;
    ce.multi_frame_confirmed = e.multi_frame_confirmed;
    ce.kind = PoseEdgeKind::kGeneric;

    // 精确一阶误差雅可比 J = d(e_orig) / d(e_cond)（严格匹配 PoseGraph2D::edgeError 定义）
    const double ci = std::cos(ti_rel.theta);
    const double si_r = std::sin(ti_rel.theta);
    const double phi = e.measurement.theta - tj_rel.theta;
    const double cp = std::cos(phi);
    const double sp = std::sin(phi);
    const double px = cp * tj_rel.x - sp * tj_rel.y;
    const double py = sp * tj_rel.x + cp * tj_rel.y;
    Eigen::Matrix3d jac;
    jac << ci, si_r, -py,
      -si_r, ci, px,
      0.0, 0.0, 1.0;
    double span_scale = 1.0;
    if (!e.is_loop_closure && std::abs(sj - si) == 1) {
      const int s_lo = std::min(si, sj);
      const int span_kfs = std::max(
        1, anchors[static_cast<std::size_t>(s_lo + 1)] - anchors[static_cast<std::size_t>(s_lo)]);
      span_scale = 1.0 / static_cast<double>(span_kfs);
    }
    const Eigen::Matrix3d info_c =
      span_scale * (jac.transpose() * e.information * jac);
    ce.information = 0.5 * (info_c + info_c.transpose());
    condensed.addEdge(ce);
    cond_to_orig_edge.push_back(orig_ei);
  }
  if (condensed.numEdges() == 0u) {
    stats.converged = true;
    return stats;
  }

  // 同步原图休眠与连续判拒计数（避免 condensed.addEdge 误触发旧全局回环唤醒）
  for (std::size_t ci = 0; ci < cond_to_orig_edge.size(); ++ci) {
    const auto & oe = edges_[cond_to_orig_edge[ci]];
    condensed.edges_[ci].gnc_reject_streak = oe.gnc_reject_streak;
    condensed.edges_[ci].gnc_dormant = oe.gnc_dormant;
  }

  PoseGraphOptions sub_opt = opt;
  sub_opt.enable_joint_calib_opt = false;
  stats = condensed.optimize(sub_opt);

  // 将凝聚图更新后的 GNC 休眠状态写回原图，并将判拒明细映射回原始关键帧 ID
  for (std::size_t ci = 0; ci < cond_to_orig_edge.size(); ++ci) {
    auto & oe = edges_[cond_to_orig_edge[ci]];
    oe.gnc_reject_streak = condensed.edges_[ci].gnc_reject_streak;
    oe.gnc_dormant = condensed.edges_[ci].gnc_dormant;
  }
  if (!stats.gnc_rejected_details.empty()) {
    std::vector<bool> matched(cond_to_orig_edge.size(), false);
    for (auto & d : stats.gnc_rejected_details) {
      for (std::size_t ci = 0; ci < cond_to_orig_edge.size(); ++ci) {
        if (matched[ci]) {
          continue;
        }
        const auto & ce = condensed.edges_[ci];
        if (ce.is_loop_closure && ce.from_id == d.from_id && ce.to_id == d.to_id &&
          ce.multi_frame_confirmed == d.multi_frame_confirmed && ce.gnc_reject_streak > 0u)
        {
          const auto & oe = edges_[cond_to_orig_edge[ci]];
          d.from_id = oe.from_id;
          d.to_id = oe.to_id;
          matched[ci] = true;
          break;
        }
      }
    }
  }

  // 4. 将优化后的子图锚点位姿刚性传播回全量关键帧
  for (int k = 0; k < n_total; ++k) {
    const int s = owner[static_cast<std::size_t>(k)];
    nodes_[static_cast<std::size_t>(k)].pose =
      condensed.nodePose(s) * rel_in_sm[static_cast<std::size_t>(k)];
  }
  return stats;
}

}  // namespace sloc
