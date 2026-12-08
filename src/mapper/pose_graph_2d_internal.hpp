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

#pragma once
// ============================================================================
// PoseGraph2D 内部共享稀疏槽位构建与 SE(2) 标定雅可比工具
// （供 pose_graph_2d.cpp 与 pose_graph_2d_gnc.cpp 共用，不对外安装）
// ============================================================================
#include <algorithm>
#include <cmath>
#include <vector>

#include "Eigen/SparseCholesky"
#include "Eigen/SparseCore"

#include "scan_slam/mapper/pose_graph_2d.hpp"

namespace sloc::pg_detail
{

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

template<typename NodeT>
inline int buildFreeNodeMap(
  const std::vector<NodeT> & nodes,
  std::vector<int> & free_idx)
{
  free_idx.assign(nodes.size(), -1);
  int num_free = 0;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (!nodes[i].fixed) {
      free_idx[i] = num_free++;
    }
  }
  // 若所有节点均未固定，默认锚定 0 号节点防止全局零空间漂移
  if (num_free == static_cast<int>(nodes.size()) && !nodes.empty()) {
    free_idx[0] = -1;
    num_free = 0;
    for (std::size_t i = 1; i < nodes.size(); ++i) {
      free_idx[i] = num_free++;
    }
  }
  return num_free;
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

struct LowerSparseLayout
{
  int dim{0};
  int c_blk{-1};
  int c_base{0};
  Eigen::SparseMatrix<double> H;
  std::vector<int> diag_slots;
  int cc_slots[6]{};
  std::vector<EdgeSlots> edge_slots;

  inline void build(
    int num_free,
    bool use_calib,
    const std::vector<int> & free_idx,
    const std::vector<PoseEdge2D> & edges,
    const std::vector<std::size_t> & active_edges,
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower> & solver)
  {
    c_blk = use_calib ? num_free : -1;
    c_base = 3 * num_free;
    dim = use_calib ? (c_base + 3) : c_base;

    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> pat_triplets;
    pat_triplets.reserve(active_edges.size() * 39u + static_cast<std::size_t>(dim) + 6u);
    for (int k = 0; k < dim; ++k) {
      pat_triplets.emplace_back(k, k, 0.0);
    }
    auto add_lower_pat = [&](int r_blk, int c_blk_arg) {
        const int r0 = 3 * r_blk;
        const int c0 = 3 * c_blk_arg;
        if (r_blk == c_blk_arg) {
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
      const int fi = free_idx[static_cast<std::size_t>(edges[ei].from_id)];
      const int fj = free_idx[static_cast<std::size_t>(edges[ei].to_id)];
      if (fi >= 0) {add_lower_pat(fi, fi);}
      if (fj >= 0) {add_lower_pat(fj, fj);}
      if (fi >= 0 && fj >= 0) {
        add_lower_pat(std::max(fi, fj), std::min(fi, fj));
      }
      if (use_calib && edgeUsesCalib(edges[ei])) {
        if (fi >= 0) {add_lower_pat(c_blk, fi);}
        if (fj >= 0) {add_lower_pat(c_blk, fj);}
      }
    }

    H.resize(dim, dim);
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

    diag_slots.resize(static_cast<std::size_t>(dim));
    for (int k = 0; k < dim; ++k) {
      diag_slots[static_cast<std::size_t>(k)] = find_slot(k, k);
    }
    if (use_calib) {
      int idx = 0;
      for (int r = 0; r < 3; ++r) {
        for (int col = 0; col <= r; ++col) {
          cc_slots[idx++] = find_slot(c_base + r, c_base + col);
        }
      }
    }

    edge_slots.clear();
    edge_slots.reserve(active_edges.size());
    for (std::size_t ei : active_edges) {
      EdgeSlots es;
      es.ei = ei;
      es.fi = free_idx[static_cast<std::size_t>(edges[ei].from_id)];
      es.fj = free_idx[static_cast<std::size_t>(edges[ei].to_id)];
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
      if (use_calib && edgeUsesCalib(edges[ei])) {
        es.has_calib = true;
        if (es.fi >= 0) {
          const int c0 = 3 * es.fi;
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
              es.ci[r * 3 + c] = find_slot(c_base + r, c0 + c);
            }
          }
        }
        if (es.fj >= 0) {
          const int c0 = 3 * es.fj;
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
              es.cj[r * 3 + c] = find_slot(c_base + r, c0 + c);
            }
          }
        }
      }
      edge_slots.push_back(es);
    }
  }
};

}  // namespace sloc::pg_detail
