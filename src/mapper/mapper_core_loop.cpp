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

#include <algorithm>
#include <cmath>
#include <utility>

#include "scan_slam/common/thread_utils.hpp"
#include "scan_slam/mapper/mapper_core.hpp"

namespace sloc {

namespace {

double descriptorCosineSim(const MapperCore::ScanDescriptor& a,
                           const MapperCore::ScanDescriptor& b) {
  double dot = 0.0;
  for (std::size_t i = 0; i < MapperCore::kDescriptorDim; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return std::clamp(dot, 0.0, 1.0);
}
}  // namespace

std::int64_t MapperCore::spatialBucketKey(int bx, int by) {
  return (static_cast<std::int64_t>(bx) << 32) ^
         static_cast<std::int64_t>(static_cast<std::uint32_t>(by));
}

Vec2 MapperCore::submapWorldCenter(std::size_t sm_idx) const {
  const auto& sm = finished_submaps_[sm_idx];
  const Pose2 sm_anchor_opt = graph_.nodePose(sm.anchor_kf_id);
  const Pose2 sm_to_world = sm_anchor_opt * sm.anchor_pose_at_creation.inverse();
  const Vec2 sm_center_local = sm.grid->centerWorld();
  const double c = std::cos(sm_to_world.theta);
  const double s = std::sin(sm_to_world.theta);
  return Vec2(sm_to_world.x + c * sm_center_local.x() - s * sm_center_local.y(),
              sm_to_world.y + s * sm_center_local.x() + c * sm_center_local.y());
}

void MapperCore::indexFinishedSubmap(std::size_t sm_idx) {
  auto add_point = [&](const Vec2& pt) {
    const int bx = static_cast<int>(std::floor(pt.x() / spatial_cell_size_m_));
    const int by = static_cast<int>(std::floor(pt.y() / spatial_cell_size_m_));
    auto& bucket = submap_spatial_hash_[spatialBucketKey(bx, by)];
    if (std::find(bucket.begin(), bucket.end(), sm_idx) == bucket.end()) {
      bucket.push_back(sm_idx);
    }
  };
  add_point(submapWorldCenter(sm_idx));
  const auto& sm = finished_submaps_[sm_idx];
  if (sm.anchor_kf_id >= 0 && static_cast<std::size_t>(sm.anchor_kf_id) < graph_.numNodes()) {
    add_point(graph_.nodePose(sm.anchor_kf_id).trans());
  }
  if (sm.member_kfs) {
    for (const auto& mkf : *sm.member_kfs) {
      if (mkf.kf_id >= 0 && static_cast<std::size_t>(mkf.kf_id) < graph_.numNodes()) {
        add_point(graph_.nodePose(mkf.kf_id).trans());
      }
    }
  }
}

void MapperCore::updateLoopFieldCache(const LoopWorkerResult& res) {
  // Update recency before attaching any reconstructed fields. The foreground
  // owns the cache. An evicted field from a stale snapshot stays evicted.
  if (cfg_.max_cached_loop_fields > 0) {
    for (int id : res.local_evaluated_ids) {
      const auto it = std::find(field_lru_order_.begin(), field_lru_order_.end(), id);
      if (it != field_lru_order_.end()) {
        std::rotate(it, it + 1, field_lru_order_.end());
      }
    }
  }
  for (const auto& bf : res.built_fields) {
    if (!bf.field || !bf.field->valid()) {
      continue;
    }
    for (auto& sm : finished_submaps_) {
      if (sm.id == bf.submap_id &&
          (bf.grid_generation == 0 || bf.grid_generation == sm.grid_generation)) {
        sm.field = bf.field;
        field_lru_order_.erase(std::remove(field_lru_order_.begin(), field_lru_order_.end(), sm.id),
                               field_lru_order_.end());
        field_lru_order_.push_back(sm.id);
        enforceLoopFieldLru(sm.id);
        break;
      }
    }
  }
  for (const auto& feat : res.built_intensity_features) {
    for (const auto& sm : finished_submaps_) {
      if (sm.id == feat.submap_id &&
          (feat.grid_generation == 0 || feat.grid_generation == sm.grid_generation)) {
        intensity_loop_index_.addFeatures(feat);
        break;
      }
    }
  }
}

void MapperCore::enforceLoopFieldLru(int keep_submap_id) {
  if (cfg_.max_cached_loop_fields <= 0) {
    return;
  }
  const std::size_t cap = static_cast<std::size_t>(cfg_.max_cached_loop_fields);
  while (field_lru_order_.size() > cap) {
    const int evict_id = field_lru_order_.front();
    field_lru_order_.pop_front();
    if (evict_id == keep_submap_id) {
      field_lru_order_.push_back(evict_id);
      break;
    }
    for (auto& sm : finished_submaps_) {
      if (sm.id == evict_id) {
        sm.field.reset();
        if (sm.grid) {
          sm.grid->releaseCachedMapField();
        }
        break;
      }
    }
  }
}

void MapperCore::pruneStaleSubmapsIfNeeded() {
  if (cfg_.max_finished_submaps <= 0 ||
      finished_submaps_.size() <= static_cast<std::size_t>(cfg_.max_finished_submaps)) {
    return;
  }
  const double overlap_r = std::max(0.5, cfg_.lifelong_overlap_radius_m);
  while (finished_submaps_.size() > static_cast<std::size_t>(cfg_.max_finished_submaps)) {
    // 优先淘汰被较新子图高重叠覆盖的最老子图（Lifelong 环境更新），否则淘汰最老子图
    std::size_t victim = 0u;
    bool found_overlap = false;
    const std::size_t n = finished_submaps_.size();
    for (std::size_t i = 0; i + 4u < n && !found_overlap; ++i) {
      const Vec2 ci = submapWorldCenter(i);
      for (std::size_t j = n - 1u; j > i + 3u; --j) {
        const Vec2 cj = submapWorldCenter(j);
        if ((ci - cj).norm() <= overlap_r) {
          victim = i;
          found_overlap = true;
          break;
        }
      }
    }
    const int victim_id = finished_submaps_[victim].id;
    bev_index_.removeSubmap(victim_id);
    intensity_loop_index_.removeSubmap(victim_id);
    finished_submaps_.erase(finished_submaps_.begin() + static_cast<std::ptrdiff_t>(victim));
    field_lru_order_.erase(std::remove(field_lru_order_.begin(), field_lru_order_.end(), victim_id),
                           field_lru_order_.end());
    ++pruned_submaps_;
  }
  rebuildSubmapSpatialHash();
  ++map_version_;
}

void MapperCore::rebuildSubmapSpatialHash() {
  submap_spatial_hash_.clear();
  for (std::size_t i = 0; i < finished_submaps_.size(); ++i) {
    indexFinishedSubmap(i);
  }
}

bool MapperCore::buildLoopJob(int kf_id, LoopJob& out, bool allow_global_fallback,
                              bool incremental_graph_sync) const {
  if (!cfg_.enable_loop_closure || finished_submaps_.empty() || active_submaps_.empty() ||
      keyframes_.empty() || kf_id < keyframes_.front().id) {
    return false;
  }
  const auto index = static_cast<std::size_t>(kf_id - keyframes_.front().id);
  if (keyframeIdAt(index) != kf_id) {
    return false;
  }

  const int cur_sm_id = active_submaps_.front().id;
  const Pose2 cur_pose = graph_.nodePose(kf_id);

  out = LoopJob{};
  out.kf_id = kf_id;
  out.scan = keyframes_[index].scan.toScan();
  // 粗精分离：out.scan 保持全量供 Field-GN 精修与 beam_physics 校验；
  // 高点数雷达额外构造空间体素粗搜点云 out.coarse_scan（按闭环地图分辨率合并近处同格冗余点，
  // 100% 保留远处稀疏结构点），供宽窗 Correlative 与全局 B&B 粗搜提速。
  constexpr std::size_t kCoarseVoxelMinPoints = 360u;
  const double coarse_voxel_m = std::max(cfg_.loop_map_resolution_m, 0.06);
  if (out.scan.points.size() > kCoarseVoxelMinPoints && coarse_voxel_m > 1e-3) {
    const std::size_t n = out.scan.points.size();
    const double inv_v = 1.0 / coarse_voxel_m;
    const bool has_org = (out.scan.origins.size() == n);
    const bool has_int = out.scan.hasIntensities();
    const bool has_sid = (out.scan.sensor_ids.size() == n);
    std::unordered_map<std::int64_t, std::size_t> seen_voxels;
    seen_voxels.reserve(n / 2u);
    Scan coarse;
    coarse.points.reserve(n / 2u);
    if (has_org) {
      coarse.origins.reserve(n / 2u);
    }
    if (has_int) {
      coarse.intensities.reserve(n / 2u);
    }
    if (has_sid) {
      coarse.sensor_ids.reserve(n / 2u);
    }
    for (std::size_t i = 0; i < n; ++i) {
      const Vec2& pt = out.scan.points[i];
      const std::int64_t vx = static_cast<std::int64_t>(std::floor(pt.x() * inv_v));
      const std::int64_t vy = static_cast<std::int64_t>(std::floor(pt.y() * inv_v));
      const std::int64_t key =
          (vx << 32) ^ static_cast<std::int64_t>(static_cast<std::uint32_t>(vy));
      if (seen_voxels.emplace(key, coarse.points.size()).second) {
        coarse.points.push_back(pt);
        if (has_org) {
          coarse.origins.push_back(out.scan.origins[i]);
        }
        if (has_int) {
          coarse.intensities.push_back(out.scan.intensities[i]);
        }
        if (has_sid) {
          coarse.sensor_ids.push_back(out.scan.sensor_ids[i]);
        }
      }
    }
    if (coarse.points.size() >= 64u && coarse.points.size() < n) {
      out.coarse_scan = std::move(coarse);
    }
  }
  const bool enable_global_pass = allow_global_fallback && cfg_.enable_global_loop_fallback;
  ScanDescriptor query_desc{};
  if (enable_global_pass) {
    query_desc = computeScanDescriptor(out.scan);
  }
  ScanDescriptor query_bev_desc{};
  bool has_query_bev = false;
  std::unordered_map<int, BevMatchResult> bev_hints;
  std::unordered_map<int, IntensityLoopMatch> intensity_hints;
  Pose2 q_in_active_sm{};
  if (enable_global_pass && !active_submaps_.empty() && active_submaps_.front().grid &&
      active_submaps_.front().grid->numInserts() >= 8) {
    const auto& psm = active_submaps_.front();
    const Pose2 psm_anchor_now = graph_.nodePose(psm.anchor_kf_id);
    q_in_active_sm = psm.anchor_pose_at_creation * (psm_anchor_now.inverse() * cur_pose);
    query_bev_desc = psm.grid->computeBevDescriptor(q_in_active_sm.trans());
    has_query_bev = true;
    if (bev_index_.numIndexedSubmaps() > 0u) {
      const int max_cand_sm_id = psm.id - std::max(1, cfg_.loop_min_submap_gap);
      if (max_cand_sm_id >= 0) {
        const auto q_kps = bev_index_.extract(*psm.grid, psm.id);
        for (const auto& hm : bev_index_.query(q_kps, max_cand_sm_id, 3)) {
          bev_hints[hm.submap_id] = hm;
        }
      }
    }
    if (cfg_.use_intensity_loop && intensity_loop_index_.numIndexedSubmaps() > 0u) {
      const int max_cand_sm_id = psm.id - std::max(1, cfg_.loop_min_submap_gap);
      if (max_cand_sm_id >= 0) {
        const auto q_int_feats =
            IntensityLoopIndex::extract(psm.id, *psm.grid, cfg_.intensity_loop);
        for (const auto& im : intensity_loop_index_.query(q_int_feats, max_cand_sm_id,
                                                          cfg_.intensity_loop.max_candidates)) {
          intensity_hints[im.submap_id] = im;
        }
      }
    }
  }
  out.match_opt.window_lin = cfg_.loop_window_lin;
  out.match_opt.window_ang = cfg_.loop_window_ang;
  out.match_opt.step_lin = cfg_.loop_step_lin;
  out.match_opt.step_ang = cfg_.loop_step_ang;
  out.match_opt.correlative_two_stage = false;
  out.match_opt.smooth_wall_back_unknown = false;
  out.match_opt.max_iterations = 20;
  out.match_opt.huber_delta = 0.10;
  out.match_opt.trim_dist = 0.40;
  out.match_opt.inlier_gate = 0.12;
  out.min_score = cfg_.loop_min_score;
  out.min_inlier_ratio = cfg_.loop_min_inlier_ratio;
  out.min_visibility = cfg_.loop_min_visibility;
  out.max_cov_eig = cfg_.loop_max_cov_eig;
  out.info_scale = cfg_.loop_info_scale;
  out.max_local_candidates_eval = cfg_.loop_max_local_candidates;
  out.max_loop_edges_per_job = cfg_.loop_max_edges_per_check;

  out.allow_global_fallback = allow_global_fallback && cfg_.enable_global_loop_fallback;
  out.global_confirm_only = next_global_confirm_only_;
  out.global_beams_subsample = cfg_.global_loop_beams_subsample;
  out.global_max_time_ms = cfg_.global_loop_max_time_ms;
  out.global_min_score = cfg_.global_loop_min_score;
  out.global_min_inlier_ratio = cfg_.global_loop_min_inlier_ratio;
  out.global_min_visibility = cfg_.global_loop_min_visibility;
  out.global_min_peak_margin = cfg_.global_loop_min_peak_margin;
  out.global_max_candidates = cfg_.global_loop_max_candidates;
  out.global_min_submap_sep = cfg_.global_loop_min_submap_sep;
  out.global_min_descriptor_sim = cfg_.global_loop_min_descriptor_sim;

  struct DistCand {
    double dist;
    LoopCandidateSnapshot snap;
  };
  std::vector<DistCand> scored;

  if (cfg_.async_loop_closure) {
    out.run_async_opt = true;
    out.pending_unoptimized_loop_edges = pending_unoptimized_loop_edges_;
    out.async_opt_batch_edges = cfg_.async_opt_batch_edges;
    out.async_opt_immediate_trans_m = cfg_.async_opt_immediate_trans_m;
    out.async_opt_immediate_rot_rad = cfg_.async_opt_immediate_rot_rad;
    out.graph_opt = cfg_.graph_opt;
    out.submap_anchor_kf_ids.reserve(finished_submaps_.size() + active_submaps_.size());
    for (const auto& sm : finished_submaps_) {
      out.submap_anchor_kf_ids.push_back(sm.anchor_kf_id);
    }
    for (const auto& sm : active_submaps_) {
      out.submap_anchor_kf_ids.push_back(sm.anchor_kf_id);
    }
  }

  // 通过 2D 空间哈希按检索半径 O(1) 收集候选子图索引（仅在全局无界兜底时全表扫描）
  std::vector<std::size_t> candidate_indices;
  const bool need_full_scan = out.allow_global_fallback && cfg_.global_loop_search_radius_m <= 0.0;
  if (need_full_scan) {
    candidate_indices.resize(finished_submaps_.size());
    for (std::size_t i = 0; i < finished_submaps_.size(); ++i) {
      candidate_indices[i] = i;
    }
  } else {
    const double query_r = out.allow_global_fallback ? std::max(cfg_.loop_search_radius_m,
                                                                cfg_.global_loop_search_radius_m)
                                                     : cfg_.loop_search_radius_m;
    const int r_cells = std::max(1, static_cast<int>(std::ceil(query_r / spatial_cell_size_m_)));
    const int cx = static_cast<int>(std::floor(cur_pose.x / spatial_cell_size_m_));
    const int cy = static_cast<int>(std::floor(cur_pose.y / spatial_cell_size_m_));
    for (int dy = -r_cells; dy <= r_cells; ++dy) {
      for (int dx = -r_cells; dx <= r_cells; ++dx) {
        const auto it = submap_spatial_hash_.find(spatialBucketKey(cx + dx, cy + dy));
        if (it != submap_spatial_hash_.end()) {
          candidate_indices.insert(candidate_indices.end(), it->second.begin(), it->second.end());
        }
      }
    }
  }

  std::vector<std::uint8_t> seen_sm(finished_submaps_.size(), 0u);
  for (std::size_t sm_idx : candidate_indices) {
    if (sm_idx >= finished_submaps_.size() || seen_sm[sm_idx] != 0u) {
      continue;
    }
    seen_sm[sm_idx] = 1u;
    const auto& sm = finished_submaps_[sm_idx];
    if (cur_sm_id - sm.id < cfg_.loop_min_submap_gap) {
      continue;
    }
    const bool has_field = (sm.field && sm.field->valid());
    if (!has_field && (!sm.grid || sm.grid->empty())) {
      continue;
    }

    const Pose2 sm_anchor_opt = graph_.nodePose(sm.anchor_kf_id);
    const Vec2 sm_center_world = submapWorldCenter(sm_idx);
    const double center_dist = (cur_pose.trans() - sm_center_world).norm();
    double traj_dist = (cur_pose.trans() - sm_anchor_opt.trans()).norm();
    if (sm.member_kfs) {
      for (const auto& mkf : *sm.member_kfs) {
        if (mkf.kf_id >= 0 && static_cast<std::size_t>(mkf.kf_id) < graph_.numNodes()) {
          traj_dist =
              std::min(traj_dist, (cur_pose.trans() - graph_.nodePose(mkf.kf_id).trans()).norm());
        }
      }
    }
    const bool traj_revisit_ok =
        (cur_sm_id - sm.id >= 6) && (traj_dist <= 0.5 * cfg_.loop_search_radius_m);
    const double dist = traj_revisit_ok ? std::min(center_dist, traj_dist) : center_dist;
    const bool local_ok = (center_dist <= cfg_.loop_search_radius_m) || traj_revisit_ok;
    const bool global_ok = out.allow_global_fallback && (cfg_.global_loop_search_radius_m <= 0.0 ||
                                                         dist <= cfg_.global_loop_search_radius_m);

    if (!local_ok && !global_ok) {
      continue;
    }

    LoopCandidateSnapshot snap;
    snap.submap_id = sm.id;
    snap.anchor_kf_id = sm.anchor_kf_id;
    snap.anchor_pose_at_creation = sm.anchor_pose_at_creation;
    snap.member_kfs = sm.member_kfs;
    snap.prior_in_sm = sm.anchor_pose_at_creation * (sm_anchor_opt.inverse() * cur_pose);
    snap.local_window_eligible = local_ok;
    snap.dist_to_prior = dist;
    snap.submap_gap = cur_sm_id - sm.id;
    if (enable_global_pass) {
      double best_dsim = 0.0;
      for (const auto& sd : sm.descriptors) {
        best_dsim = std::max(best_dsim, descriptorCosineSim(query_desc, sd));
      }
      if (has_query_bev && sm.has_bev_descriptor) {
        best_dsim = std::max(best_dsim, descriptorCosineSim(query_bev_desc, sm.bev_descriptor));
      }
      snap.descriptor_sim = best_dsim;
    }
    for (const auto& pg : pending_global_loops_) {
      if (((pg.submap_id >= 0 && pg.submap_id == sm.id) || pg.from_id == sm.anchor_kf_id) &&
          std::abs(kf_id - pg.to_id) <= 25) {
        snap.pending_global_confirm = true;
        break;
      }
    }
    auto bh_it = bev_hints.find(sm.id);
    if (bh_it != bev_hints.end()) {
      snap.has_bev_pose_hint = true;
      snap.bev_pose_hint_in_sm = bh_it->second.T_cand_from_query * q_in_active_sm;
      snap.bev_inlier_count = bh_it->second.inliers;
    }
    auto ih_it = intensity_hints.find(sm.id);
    if (ih_it != intensity_hints.end()) {
      snap.has_intensity_pose_hint = true;
      snap.intensity_pose_hint_in_sm = ih_it->second.T_target_query * q_in_active_sm;
      snap.intensity_inlier_count = ih_it->second.inlier_count;
      if (ih_it->second.has_competing_hint) {
        snap.has_intensity_competing_hint = true;
        snap.intensity_competing_hint_in_sm =
            ih_it->second.competing_T_target_query * q_in_active_sm;
      }
    }
    snap.field = sm.field;
    scored.push_back({dist, std::move(snap)});
  }

  std::sort(scored.begin(), scored.end(),
            [](const DistCand& a, const DistCand& b) { return a.dist < b.dist; });

  out.candidates.reserve(scored.size());
  std::size_t reload_local = 0;
  std::size_t reload_global = 0;
  for (auto& item : scored) {
    if (!item.snap.field || !item.snap.field->valid()) {
      const bool is_loc = item.snap.local_window_eligible;
      if ((is_loc && reload_local >= 2u) || (!is_loc && reload_global >= 2u)) {
        continue;
      }
      for (const auto& sm : finished_submaps_) {
        if (sm.id == item.snap.submap_id && sm.grid && !sm.grid->empty()) {
          out.pending_submap_builds.push_back(
              {sm.id, cfg_.map_field_sigma, cfg_.loop_map_resolution_m, sm.grid,
               sm.grid_generation});
          if (is_loc) {
            ++reload_local;
          } else {
            ++reload_global;
          }
          break;
        }
      }
    }
    out.candidates.push_back(std::move(item.snap));
  }
  if (out.candidates.empty()) {
    return false;
  }
  if (cfg_.async_loop_closure) {
    if (incremental_graph_sync) {
      const std::size_t n_nodes = graph_.numNodes();
      const std::size_t n_edges = graph_.numEdges();
      const bool need_full = !has_synced_graph_ || synced_graph_epoch_ != graph_epoch_ ||
                             synced_node_count_ > n_nodes || synced_edge_count_ > n_edges;
      const std::size_t start_node = need_full ? 0u : synced_node_count_;
      const std::size_t start_edge = need_full ? 0u : synced_edge_count_;
      out.has_graph_delta = true;
      out.graph_delta.graph_epoch = graph_epoch_;
      out.graph_delta.full_reset = need_full;
      out.graph_delta.base_node_count = start_node;
      out.graph_delta.base_edge_count = start_edge;
      out.graph_delta.added_nodes.reserve(n_nodes - start_node);
      for (std::size_t i = start_node; i < n_nodes; ++i) {
        const int nid = static_cast<int>(i);
        out.graph_delta.added_nodes.push_back(
            GraphNodeDelta{graph_.nodePose(nid), graph_.isNodeFixed(nid)});
      }
      const auto& all_edges = graph_.edges();
      out.graph_delta.added_edges.reserve(n_edges - start_edge);
      for (std::size_t i = start_edge; i < n_edges; ++i) {
        out.graph_delta.added_edges.push_back(all_edges[i]);
      }
      if (!need_full) {
        out.graph_delta.revisions = std::move(pending_graph_revisions_);
      }
      pending_graph_revisions_ = {};
      has_synced_graph_ = true;
      synced_graph_epoch_ = graph_epoch_;
      synced_node_count_ = n_nodes;
      synced_edge_count_ = n_edges;
    } else {
      out.graph_snapshot = graph_;
    }
  }
  return true;
}

int MapperCore::applyLoopClosureEdges(const std::vector<PoseEdge2D>& edges) {
  int added = 0;
  for (const auto& e : edges) {
    if (e.from_id >= 0 && e.to_id >= 0 && static_cast<std::size_t>(e.from_id) < graph_.numNodes() &&
        static_cast<std::size_t>(e.to_id) < graph_.numNodes() && e.from_id != e.to_id) {
      graph_.addEdge(e);
      ++added;
    }
  }
  if (added > 0) {
    (void)optimizeGraph();
  }
  return added;
}

std::vector<PendingSubmapBuild> MapperCore::takePendingSubmapBuilds() {
  std::vector<PendingSubmapBuild> out;
  for (auto& sm : finished_submaps_) {
    if (!sm.build_dispatched && (sm.freeze_pending || !sm.field || !sm.field->valid()) &&
        sm.grid && !sm.grid->empty()) {
      sm.build_dispatched = true;
      PendingSubmapBuild pb;
      pb.submap_id = sm.id;
      pb.sigma_m = cfg_.map_field_sigma;
      pb.target_res = cfg_.loop_map_resolution_m;
      pb.grid = sm.grid;
      pb.grid_generation = sm.grid_generation;
      pb.compress_on_build = sm.freeze_pending;
      pb.build_bev_features = sm.freeze_pending;
      pb.build_intensity_features = cfg_.use_intensity_loop;
      pb.intensity_loop_cfg = cfg_.intensity_loop;
      out.push_back(std::move(pb));
    }
  }
  return out;
}

bool MapperCore::verifySubmapOverlapConsistency(const PoseEdge2D& edge, int matched_submap_id,
                                                bool is_global) const {
  if (matched_submap_id < 0 || active_submaps_.empty()) {
    return true;
  }
  const auto& act = active_submaps_.front();
  if (!act.grid || act.grid->numInserts() < 6) {
    return true;
  }
  const SubmapRecord* target_sm = nullptr;
  for (const auto& sm : finished_submaps_) {
    if (sm.id == matched_submap_id && sm.field && sm.field->valid()) {
      target_sm = &sm;
      break;
    }
  }
  if (target_sm == nullptr) {
    return true;
  }
  if (edge.from_id < 0 || edge.to_id < 0 ||
      static_cast<std::size_t>(edge.from_id) >= graph_.numNodes() ||
      static_cast<std::size_t>(edge.to_id) >= graph_.numNodes() ||
      static_cast<std::size_t>(act.anchor_kf_id) >= graph_.numNodes()) {
    return true;
  }

  Pose2 from_in_target = target_sm->anchor_pose_at_creation;
  bool found_ref = (edge.from_id == target_sm->anchor_kf_id);
  if (!found_ref && target_sm->member_kfs) {
    for (const auto& mk : *target_sm->member_kfs) {
      if (mk.kf_id == edge.from_id) {
        from_in_target = mk.pose_in_sm;
        found_ref = true;
        break;
      }
    }
  }
  if (!found_ref) {
    return true;
  }

  const Pose2 to_in_target = from_in_target * edge.measurement;
  const Pose2 to_in_active =
      act.anchor_pose_at_creation *
      (graph_.nodePose(act.anchor_kf_id).inverse() * graph_.nodePose(edge.to_id));
  const Pose2 T_act_to_tgt = to_in_target * to_in_active.inverse();

  const auto& prob = act.grid->quantizedProbData();
  const int aw = act.grid->width();
  const int ah = act.grid->height();
  if (aw <= 0 || ah <= 0 || prob.size() != static_cast<std::size_t>(aw) * ah) {
    return true;
  }
  const double a_res = act.grid->resolution();
  const double a_ox = act.grid->originX();
  const double a_oy = act.grid->originY();

  const OccupancyGrid& tgrid = target_sm->field->grid();
  const double t_inv_res = 1.0 / tgrid.resolution;
  const double c_t = std::cos(T_act_to_tgt.theta);
  const double s_t = std::sin(T_act_to_tgt.theta);

  int known_cnt = 0;
  int hit_cnt = 0;
  int conflict_cnt = 0;
  for (int y = 0; y < ah; y += 2) {
    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(aw);
    const double ay = a_oy + (static_cast<double>(y) + 0.5) * a_res;
    for (int x = 0; x < aw; x += 2) {
      const std::uint8_t p = prob[row + static_cast<std::size_t>(x)];
      if (p == 255u || p < 165u) {
        continue;
      }
      const double ax = a_ox + (static_cast<double>(x) + 0.5) * a_res;
      const double tx = c_t * ax - s_t * ay + T_act_to_tgt.x;
      const double ty = s_t * ax + c_t * ay + T_act_to_tgt.y;
      const double gx = (tx - tgrid.origin_x) * t_inv_res - 0.5;
      const double gy = (ty - tgrid.origin_y) * t_inv_res - 0.5;
      const int ix = static_cast<int>(std::floor(gx + 0.5));
      const int iy = static_cast<int>(std::floor(gy + 0.5));
      if (ix < 0 || iy < 0 || ix >= tgrid.width || iy >= tgrid.height) {
        continue;
      }
      const std::int8_t occ =
          tgrid.cells[static_cast<std::size_t>(iy) * static_cast<std::size_t>(tgrid.width) +
                      static_cast<std::size_t>(ix)];
      if (occ < 0) {
        continue;
      }
      ++known_cnt;
      const double lik = target_sm->field->likelihoodAtF(gx, gy);
      if (lik >= 0.30) {
        ++hit_cnt;
      } else if (occ <= 25 && lik <= 0.05) {
        ++conflict_cnt;
      }
    }
  }
  if (known_cnt < 40) {
    return true;
  }
  const double hit_ratio = static_cast<double>(hit_cnt) / static_cast<double>(known_cnt);
  const double conflict_ratio = static_cast<double>(conflict_cnt) / static_cast<double>(known_cnt);
  const double min_hit = is_global ? 0.58 : 0.48;
  const double max_conflict = is_global ? 0.25 : 0.34;
  return (hit_ratio >= min_hit) && (conflict_ratio <= max_conflict);
}

bool MapperCore::verifyGlobalLoopConsistency(const PoseEdge2D& edge, int submap_id) {
  // 全局闭环兜底要求至少两条近邻关键帧闭环成对几何一致
  // （拦截对称走廊单帧 180° 假闭环）
  const Pose2 cur_from = graph_.nodePose(edge.from_id);
  const Pose2 cur_to = graph_.nodePose(edge.to_id);
  const Pose2 pred_to_world = cur_from * edge.measurement;
  const Pose2 corr_new = pred_to_world * cur_to.inverse();

  bool confirmed = false;
  for (const auto& prev : pending_global_loops_) {
    if (prev.to_id == edge.to_id) {
      continue;
    }
    if (std::abs(edge.to_id - prev.to_id) > 25) {
      continue;
    }
    const Pose2 prev_from = graph_.nodePose(prev.from_id);
    const Pose2 prev_to = graph_.nodePose(prev.to_id);
    const Pose2 prev_pred_to = prev_from * prev.measurement;
    const Pose2 corr_prev = prev_pred_to * prev_to.inverse();
    const Pose2 diff = corr_prev.inverse() * corr_new;
    if (std::hypot(diff.x, diff.y) <= 0.50 && std::abs(wrap_angle(diff.theta)) <= 0.20) {
      confirmed = true;
      break;
    }
  }
  if (confirmed) {
    pending_global_loops_.erase(
        std::remove_if(pending_global_loops_.begin(), pending_global_loops_.end(),
                       [&](const PendingGlobalLoop& p) {
                         return (submap_id >= 0 && p.submap_id == submap_id) ||
                                p.from_id == edge.from_id;
                       }),
        pending_global_loops_.end());
    return true;
  }
  pending_global_loops_.push_back({submap_id, edge.from_id, edge.to_id, edge.measurement});
  while (pending_global_loops_.size() > 12u) {
    pending_global_loops_.pop_front();
  }
  return confirmed;
}

bool MapperCore::verifyLocalLoopConsistency(const PoseEdge2D& edge, int submap_id,
                                            std::vector<PoseEdge2D>& out_confirmed_edges) {
  out_confirmed_edges.clear();
  if (!cfg_.require_local_loop_consistency) {
    out_confirmed_edges.push_back(edge);
    return true;
  }

  const Pose2 cur_from = graph_.nodePose(edge.from_id);
  const Pose2 cur_to = graph_.nodePose(edge.to_id);
  const Pose2 corr_new = (cur_from * edge.measurement) * cur_to.inverse();
  const int win = std::max(5, cfg_.local_loop_pcm_kf_window);

  // 1) 若邻域内已有已确认的局部/全局回环边，要求新回环与之几何一致，否则直接拦截错边
  bool has_accepted_neighbor = false;
  bool agrees_with_accepted = false;
  for (const auto& e : graph_.edges()) {
    if (!e.is_loop_closure) {
      continue;
    }
    if (std::abs(e.to_id - edge.to_id) <= win && std::abs(e.from_id - edge.from_id) <= win * 2) {
      has_accepted_neighbor = true;
      const Pose2 pf = graph_.nodePose(e.from_id);
      const Pose2 pt = graph_.nodePose(e.to_id);
      const Pose2 corr_acc = (pf * e.measurement) * pt.inverse();
      const Pose2 diff = corr_acc.inverse() * corr_new;
      if (std::hypot(diff.x, diff.y) <= cfg_.local_loop_pcm_trans_m &&
          std::abs(wrap_angle(diff.theta)) <= cfg_.local_loop_pcm_rot_rad) {
        agrees_with_accepted = true;
        break;
      }
    }
  }
  if (has_accepted_neighbor) {
    if (agrees_with_accepted) {
      PoseEdge2D confirmed = edge;
      confirmed.multi_frame_confirmed = true;
      out_confirmed_edges.push_back(std::move(confirmed));
      return true;
    }
    return false;
  }

  // 2) 邻域尚无已入图回环：在挂起队列中寻找另一条不同关键帧的成对一致边，双确认后一起放行
  int matched_idx = -1;
  for (int idx = static_cast<int>(pending_local_loops_.size()) - 1; idx >= 0; --idx) {
    const auto& prev = pending_local_loops_[static_cast<std::size_t>(idx)];
    if (prev.edge.to_id == edge.to_id) {
      continue;
    }
    if (std::abs(edge.to_id - prev.edge.to_id) > win ||
        std::abs(edge.from_id - prev.edge.from_id) > win * 2) {
      continue;
    }
    const Pose2 pf = graph_.nodePose(prev.edge.from_id);
    const Pose2 pt = graph_.nodePose(prev.edge.to_id);
    const Pose2 corr_prev = (pf * prev.edge.measurement) * pt.inverse();
    const Pose2 diff = corr_prev.inverse() * corr_new;
    if (std::hypot(diff.x, diff.y) <= cfg_.local_loop_pcm_trans_m &&
        std::abs(wrap_angle(diff.theta)) <= cfg_.local_loop_pcm_rot_rad) {
      matched_idx = idx;
      break;
    }
  }

  if (matched_idx >= 0) {
    PoseEdge2D prev_edge = pending_local_loops_[static_cast<std::size_t>(matched_idx)].edge;
    prev_edge.multi_frame_confirmed = true;
    out_confirmed_edges.push_back(prev_edge);

    PoseEdge2D cur_edge = edge;
    cur_edge.multi_frame_confirmed = true;
    out_confirmed_edges.push_back(cur_edge);

    pending_local_loops_.erase(pending_local_loops_.begin() + matched_idx);
    return true;
  }

  pending_local_loops_.push_back(PendingLocalLoop{submap_id, edge});
  if (pending_local_loops_.size() > 24u) {
    pending_local_loops_.pop_front();
  }
  return false;
}

void MapperCore::rebuildDeformedActiveSubmaps() {
  if (!cfg_.rebuild_active_submaps_on_loop || keyframes_.empty()) {
    return;
  }

  const double dist_thresh = std::max(0.0, cfg_.active_submap_rebuild_dist_m);
  const double dist_thresh_sq = dist_thresh * dist_thresh;
  const std::size_t num_nodes = graph_.numNodes();
  bool writer_flushed = false;
  auto rebuild = [&](SubmapRecord& sm, bool write_async) {
    if (!sm.member_kfs || sm.member_kfs->empty() || sm.anchor_kf_id < 0 ||
        static_cast<std::size_t>(sm.anchor_kf_id) >= num_nodes) {
      return false;
    }

    const Pose2 world_to_sm =
        sm.anchor_pose_at_creation * graph_.nodePose(sm.anchor_kf_id).inverse();
    const double c = std::cos(world_to_sm.theta);
    const double s = std::sin(world_to_sm.theta);
    bool deformed = false;
    for (const auto& m : *sm.member_kfs) {
      const Keyframe* kf = findKeyframeById(m.kf_id);
      if (!kf || kf->scan.pointCount() == 0 || static_cast<std::size_t>(m.kf_id) >= num_nodes) {
        return false;
      }
      if (!deformed) {
        const Pose2 pose = graph_.nodePose(m.kf_id);
        // The relative rotation preserves the norm of the translation difference.
        const double dx = world_to_sm.x + c * pose.x - s * pose.y - m.pose_in_sm.x;
        const double dy = world_to_sm.y + s * pose.x + c * pose.y - m.pose_in_sm.y;
        const double yaw_delta = world_to_sm.theta + pose.theta - m.pose_in_sm.theta;
        const double dyaw = std::abs(yaw_delta) <= kPi ? std::abs(yaw_delta)
                                                      : std::abs(wrap_angle(yaw_delta));
        deformed = dx * dx + dy * dy > dist_thresh_sq ||
                   dyaw > cfg_.active_submap_rebuild_ang_rad;
      }
    }
    if (!deformed) {
      return false;
    }

    if (!writer_flushed) {
      flushSecondarySubmapWriter();
      writer_flushed = true;
    }
    auto rebuilt = std::make_shared<SubmapGrid>(sm.id, sm.anchor_pose_at_creation, cfg_.submap);
    auto members = std::make_shared<std::vector<SubmapMemberKf>>(*sm.member_kfs);
    bool has_inserted_ray = false;
    for (auto& m : *members) {
      m.pose_in_sm = world_to_sm * graph_.nodePose(m.kf_id);
      const Scan scan = findKeyframeById(m.kf_id)->scan.toScan();
      // Seed a nonempty grid before handing its remaining inserts to the writer.
      if (write_async && has_inserted_ray) {
        enqueueSecondarySubmapInsert(rebuilt, m.pose_in_sm, scan);
      } else {
        rebuilt->insertScan(m.pose_in_sm, scan);
        has_inserted_ray = !rebuilt->empty();
      }
    }
    if (!has_inserted_ray) {
      return false;
    }
    sm.scheduled_inserts = static_cast<int>(members->size());
    sm.member_kfs = std::move(members);
    ++sm.grid_generation;
    sm.grid = std::move(rebuilt);
    ++active_submap_rebuilds_;
    return true;
  };

  for (std::size_t sm_i = 0; sm_i < active_submaps_.size(); ++sm_i) {
    rebuild(active_submaps_[sm_i], sm_i > 0 && cfg_.async_loop_closure);
  }
  if (finished_submaps_.empty() || !rebuild(finished_submaps_.back(), false)) {
    return;
  }

  auto& sm = finished_submaps_.back();
  sm.field.reset();
  field_lru_order_.erase(std::remove(field_lru_order_.begin(), field_lru_order_.end(), sm.id),
                         field_lru_order_.end());
  sm.has_bev_descriptor = false;
  bev_index_.removeSubmap(sm.id);
  intensity_loop_index_.removeSubmap(sm.id);
  if (cfg_.async_loop_closure && cfg_.enable_loop_closure) {
    sm.freeze_pending = true;
    sm.build_dispatched = false;
    return;
  }

  sm.grid->compressOnFreeze();
  buildFrozenSubmapDerivatives(sm);
}

void MapperCore::buildFrozenSubmapDerivatives(SubmapRecord& sm) {
  sm.bev_descriptor = sm.grid->computeBevDescriptor(sm.grid->centerWorld());
  sm.has_bev_descriptor = true;
  bev_index_.addSubmap(sm.id, *sm.grid);
  if (cfg_.use_intensity_loop) {
    intensity_loop_index_.addSubmap(sm.id, *sm.grid);
  }
  sm.field = sm.grid->freezeToMapField(cfg_.map_field_sigma, cfg_.loop_map_resolution_m);
  sm.build_dispatched = sm.field && sm.field->valid();
  if (sm.build_dispatched) {
    field_lru_order_.push_back(sm.id);
    enforceLoopFieldLru(sm.id);
  }
}

void MapperCore::finalizePendingFrozenSubmaps() {
  for (auto& sm : finished_submaps_) {
    if (!sm.freeze_pending || !sm.grid || sm.grid->empty()) {
      continue;
    }
    // A worker or map snapshot may still be reading the old grid.
    sm.grid = sm.grid->createCompressedCopy();
    ++sm.grid_generation;
    buildFrozenSubmapDerivatives(sm);
    sm.freeze_pending = false;
    ++map_version_;
  }
}

int MapperCore::applyAsyncLoopResults(const std::vector<LoopWorkerResult>& results) {
  last_async_loop_fault_flags_ = MapFaultFlag::kNone;
  // 1. 回挂后台已构建完成的子图 MapField
  for (const auto& r : results) {
    intensity_diag_.loop_hints_evaluated +=
        static_cast<std::uint64_t>(std::max(0, r.intensity_hints_evaluated));
    intensity_diag_.loop_hints_blocked_by_obs +=
        static_cast<std::uint64_t>(std::max(0, r.intensity_hints_blocked_by_obs));
    if (r.intensity_hints_blocked_by_obs > 0) {
      last_async_loop_fault_flags_ |= MapFaultFlag::kIntensityLoopBlockedByObs;
    }
    if (r.found && r.used_intensity_pose_hint) {
      ++intensity_diag_.loop_hints_accepted;
    }
    intensity_diag_.loop_retrieval_total_ms += r.intensity_retrieval_ms;
    for (const auto& fz : r.built_freezes) {
      for (auto& sm : finished_submaps_) {
        if (sm.id == fz.submap_id &&
            (fz.grid_generation == 0 || fz.grid_generation == sm.grid_generation)) {
          if (fz.compressed_grid) {
            sm.grid = fz.compressed_grid;
            sm.freeze_pending = false;
            ++map_version_;
          }
          if (fz.has_bev_descriptor) {
            sm.bev_descriptor = fz.bev_descriptor;
            sm.has_bev_descriptor = true;
          }
          if (!fz.bev_keypoints.empty()) {
            bev_index_.addSubmapFeatures(sm.id, fz.bev_keypoints);
          }
          break;
        }
      }
    }
    updateLoopFieldCache(r);
  }

  // 2. 插入新闭环边并直接应用后台稀疏 LM 求解结果（前端 O(N) 刚体尾段传播，零求解阻塞）
  int added = 0;
  const LoopWorkerResult* latest = nullptr;
  bool any_deferred_opt = false;
  for (const auto& r : results) {
    if (!r.found) {
      continue;
    }
    const auto& e = r.edge;
    if (e.from_id >= 0 && e.to_id >= 0 && static_cast<std::size_t>(e.from_id) < graph_.numNodes() &&
        static_cast<std::size_t>(e.to_id) < graph_.numNodes() && e.from_id != e.to_id) {
      if (!verifySubmapOverlapConsistency(e, r.matched_submap_id, r.used_global_fallback)) {
        last_async_loop_fault_flags_ |= r.used_global_fallback
                                            ? MapFaultFlag::kGlobalLoopConsistencyRejected
                                            : MapFaultFlag::kLocalLoopPcmRejected;
        continue;
      }
      std::vector<PoseEdge2D> edges_to_add;
      if (r.used_global_fallback) {
        if (!verifyGlobalLoopConsistency(e, r.matched_submap_id)) {
          last_async_loop_fault_flags_ |= MapFaultFlag::kGlobalLoopConsistencyRejected;
          continue;
        }
        PoseEdge2D confirmed = e;
        confirmed.multi_frame_confirmed = true;
        edges_to_add.push_back(std::move(confirmed));
      } else {
        if (!verifyLocalLoopConsistency(e, r.matched_submap_id, edges_to_add)) {
          last_async_loop_fault_flags_ |= MapFaultFlag::kLocalLoopPcmRejected;
          continue;
        }
      }
      for (const auto& ea : edges_to_add) {
        graph_.addEdge(ea);
        ++added;
      }
      if (r.used_global_fallback) {
        ++global_loop_closures_;
      }
      for (const auto& ex : r.extra_edges) {
        if (ex.from_id >= 0 && ex.to_id >= 0 &&
            static_cast<std::size_t>(ex.from_id) < graph_.numNodes() &&
            static_cast<std::size_t>(ex.to_id) < graph_.numNodes() && ex.from_id != ex.to_id) {
          graph_.addEdge(ex);
          ++added;
        }
      }
      if (!r.optimized_poses.empty() && r.optimized_poses.size() <= graph_.numNodes()) {
        latest = &r;
      } else if (r.deferred_opt) {
        any_deferred_opt = true;
      }
    }
  }
  if (added == 0) {
    return 0;
  }

  if (latest != nullptr) {
    const auto& latest_poses = latest->optimized_poses;
    const std::size_t n_opt = latest_poses.size();
    const Pose2 old_anchor = graph_.nodePose(static_cast<int>(n_opt - 1u));
    const Pose2 new_anchor = latest_poses[n_opt - 1u];
    const Pose2 tail_corr = new_anchor * old_anchor.inverse();
    for (std::size_t i = 0; i < n_opt; ++i) {
      graph_.setNodePose(static_cast<int>(i), latest_poses[i]);
    }
    const std::size_t n_total = graph_.numNodes();
    for (std::size_t k = n_opt; k < n_total; ++k) {
      graph_.setNodePose(static_cast<int>(k), tail_corr * graph_.nodePose(static_cast<int>(k)));
    }
    current_pose_ = tail_corr * current_pose_;
    if (!keyframes_.empty()) {
      last_kf_pose_ = graph_.nodePose(keyframes_.back().id);
      local_smoother_.rebaseFromGraph(graph_);
      rebuildDeformedActiveSubmaps();
      resetPoseCovarianceKeepBias();
      if (n_opt == n_total && latest->kf_id == keyframes_.back().id &&
          latest->edge.to_id == latest->kf_id) {
        reconcileFrontendTail(tail_corr, latest->kf_id);
      }
    }
    online_calib_.break_continuity();
    // 异步后端单次仅把当前 r.edge 纳入 worker_graph 优化，批次中其余边或 PCM 历史边需待下次全图优化
    pending_unoptimized_loop_edges_ = std::max(0, added - 1);
    invalidateLoopGraphSync();
    rebuildSubmapSpatialHash();
    ++map_version_;
  } else if (any_deferred_opt) {
    pending_unoptimized_loop_edges_ += added;
  } else {
    const PoseGraphStats pgo_stats = optimizeGraphImpl();
    if (!pgo_stats.converged) {
      last_async_loop_fault_flags_ |= MapFaultFlag::kPoseGraphNotConverged;
    }
  }
  return added;
}

int MapperCore::detectAndAddLoopClosures(int kf_id, bool allow_global_fallback) {
  LoopJob job;
  if (!buildLoopJob(kf_id, job, allow_global_fallback)) {
    return 0;
  }

  const LoopWorkerResult res =
      AsyncLoopWorker::evaluateJob(job, *loop_matcher_, *loop_fine_matcher_);
  intensity_diag_.loop_hints_evaluated +=
      static_cast<std::uint64_t>(std::max(0, res.intensity_hints_evaluated));
  intensity_diag_.loop_hints_blocked_by_obs +=
      static_cast<std::uint64_t>(std::max(0, res.intensity_hints_blocked_by_obs));
  if (res.intensity_hints_blocked_by_obs > 0) {
    last_loop_fault_flags_ |= MapFaultFlag::kIntensityLoopBlockedByObs;
  }
  if (res.found && res.used_intensity_pose_hint) {
    ++intensity_diag_.loop_hints_accepted;
  }
  intensity_diag_.loop_retrieval_total_ms += res.intensity_retrieval_ms;
  updateLoopFieldCache(res);
  if (!res.found) {
    return 0;
  }
  if (!verifySubmapOverlapConsistency(res.edge, res.matched_submap_id, res.used_global_fallback)) {
    last_loop_fault_flags_ |= res.used_global_fallback
                                  ? MapFaultFlag::kGlobalLoopConsistencyRejected
                                  : MapFaultFlag::kLocalLoopPcmRejected;
    return 0;
  }
  std::vector<PoseEdge2D> edges_to_add;
  if (res.used_global_fallback) {
    if (!verifyGlobalLoopConsistency(res.edge, res.matched_submap_id)) {
      last_loop_fault_flags_ |= MapFaultFlag::kGlobalLoopConsistencyRejected;
      return 0;
    }
    PoseEdge2D confirmed = res.edge;
    confirmed.multi_frame_confirmed = true;
    edges_to_add.push_back(std::move(confirmed));
  } else {
    if (!verifyLocalLoopConsistency(res.edge, res.matched_submap_id, edges_to_add)) {
      last_loop_fault_flags_ |= MapFaultFlag::kLocalLoopPcmRejected;
      return 0;
    }
  }
  int added = 0;
  for (const auto& ea : edges_to_add) {
    graph_.addEdge(ea);
    ++added;
  }
  for (const auto& ex : res.extra_edges) {
    if (ex.from_id >= 0 && ex.to_id >= 0 &&
        static_cast<std::size_t>(ex.from_id) < graph_.numNodes() &&
        static_cast<std::size_t>(ex.to_id) < graph_.numNodes() && ex.from_id != ex.to_id) {
      graph_.addEdge(ex);
      ++added;
    }
  }
  if (res.used_global_fallback) {
    ++global_loop_closures_;
  }
  return added;
}

PoseGraphStats MapperCore::optimizeGraph() {
  const PoseGraphStats stats = optimizeGraphImpl();
  finalizePendingFrozenSubmaps();
  return stats;
}

PoseGraphStats MapperCore::optimizeGraphImpl() {
  Pose2 rel_since_last_kf{};
  if (!keyframes_.empty()) {
    rel_since_last_kf = last_kf_pose_.inverse() * current_pose_;
  }
  const PoseGraphStats stats = graph_.optimize(cfg_.graph_opt);
  if (!keyframes_.empty()) {
    last_kf_pose_ = graph_.nodePose(keyframes_.back().id);
    current_pose_ = last_kf_pose_ * rel_since_last_kf;
    current_pose_.theta = wrap_angle(current_pose_.theta);
    local_smoother_.rebaseFromGraph(graph_);
    resetPoseCovarianceKeepBias();
  }
  online_calib_.break_continuity();
  pending_unoptimized_loop_edges_ = 0;
  invalidateLoopGraphSync();
  if (stats.iterations > 0) {
    rebuildDeformedActiveSubmaps();
  }
  rebuildSubmapSpatialHash();
  ++map_version_;
  return stats;
}

}  // namespace sloc
