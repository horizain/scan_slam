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

#include "scan_slam/localizer/submap_atlas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

#include "scan_slam/common/ssmap_checksum.hpp"
#include "scan_slam/common/ssmap_rle.hpp"
#include "scan_slam/map/global_map_stitcher.hpp"

namespace sloc {

namespace {

constexpr char kAtlasSsmapMagic[8] = {'S', 'S', 'M', 'A', 'P', '0', '0', '1'};
constexpr std::uint32_t kAtlasSsmapMinVer = 1u;
constexpr std::uint32_t kAtlasSsmapMaxVer = 4u;

template <typename T>
bool atlas_read_pod(std::istream& is, T& v, std::uint32_t& crc) {
  if (!is.read(reinterpret_cast<char*>(&v), sizeof(T))) {
    return false;
  }
  crc = ssmap_fnv1a(crc, &v, sizeof(T));
  return true;
}

}  // namespace

std::int64_t SubmapAtlas::bucketKey(int bx, int by) {
  return (static_cast<std::int64_t>(bx) << 32) ^
         static_cast<std::int64_t>(static_cast<std::uint32_t>(by));
}

void SubmapAtlas::buildSpatialHash() {
  spatial_hash_.clear();
  id_to_idx_.clear();
  for (std::size_t i = 0; i < submaps_.size(); ++i) {
    const auto& sm = submaps_[i];
    id_to_idx_[sm.id] = i;
    const int bx = static_cast<int>(std::floor(sm.center_world.x() / spatial_cell_size_m_));
    const int by = static_cast<int>(std::floor(sm.center_world.y() / spatial_cell_size_m_));
    spatial_hash_[bucketKey(bx, by)].push_back(i);
  }
}

std::shared_ptr<SubmapAtlas> SubmapAtlas::loadFromSsmap(const std::string& ssmap_path,
                                                        std::string& err, bool build_bev_index) {
  std::ifstream ifs(ssmap_path, std::ios::binary);
  if (!ifs) {
    err = "SubmapAtlas::loadFromSsmap: cannot open file";
    return nullptr;
  }

  if (!check_ssmap_checksum(ifs)) {
    err = "SubmapAtlas::loadFromSsmap: checksum mismatch";
    return nullptr;
  }
  char magic[8]{};
  if (!ifs.read(magic, sizeof(magic)) || std::memcmp(magic, kAtlasSsmapMagic, sizeof(magic)) != 0) {
    err = "SubmapAtlas::loadFromSsmap: invalid magic header";
    return nullptr;
  }
  std::uint32_t crc = ssmap_fnv1a(2166136261u, magic, sizeof(magic));

  std::uint32_t ver = 0u;
  double res = 0.05;
  std::int32_t next_sm_id = 0;
  std::uint32_t n_nodes = 0u;
  std::uint32_t n_edges = 0u;
  std::uint32_t n_sms = 0u;
  if (!atlas_read_pod(ifs, ver, crc) || ver < kAtlasSsmapMinVer || ver > kAtlasSsmapMaxVer ||
      !atlas_read_pod(ifs, res, crc) || !std::isfinite(res) || res <= 0.0 ||
      !atlas_read_pod(ifs, next_sm_id, crc) || !atlas_read_pod(ifs, n_nodes, crc) ||
      n_nodes == 0u || n_nodes > 1000000u || !atlas_read_pod(ifs, n_edges, crc) ||
      n_edges > 5000000u || !atlas_read_pod(ifs, n_sms, crc) || n_sms == 0u || n_sms > 100000u) {
    err = "SubmapAtlas::loadFromSsmap: invalid header fields";
    return nullptr;
  }
  (void)next_sm_id;

  std::vector<Pose2> node_poses;
  node_poses.reserve(n_nodes);
  for (std::uint32_t i = 0; i < n_nodes; ++i) {
    double x = 0.0, y = 0.0, th = 0.0;
    std::uint8_t fixed = 0u;
    if (!atlas_read_pod(ifs, x, crc) || !atlas_read_pod(ifs, y, crc) ||
        !atlas_read_pod(ifs, th, crc) || !atlas_read_pod(ifs, fixed, crc) || !std::isfinite(x) ||
        !std::isfinite(y) || !std::isfinite(th)) {
      err = "SubmapAtlas::loadFromSsmap: truncated node data";
      return nullptr;
    }
    node_poses.emplace_back(x, y, th);
  }

  for (std::uint32_t i = 0; i < n_edges; ++i) {
    std::int32_t fid = 0, tid = 0;
    double mx = 0.0, my = 0.0, mth = 0.0;
    std::uint8_t is_loop = 0u;
    if (!atlas_read_pod(ifs, fid, crc) || !atlas_read_pod(ifs, tid, crc) ||
        !atlas_read_pod(ifs, mx, crc) || !atlas_read_pod(ifs, my, crc) ||
        !atlas_read_pod(ifs, mth, crc)) {
      err = "SubmapAtlas::loadFromSsmap: truncated edge data";
      return nullptr;
    }
    for (int k = 0; k < 9; ++k) {
      double v = 0.0;
      if (!atlas_read_pod(ifs, v, crc)) {
        err = "SubmapAtlas::loadFromSsmap: truncated edge info";
        return nullptr;
      }
    }
    if (!atlas_read_pod(ifs, is_loop, crc)) {
      err = "SubmapAtlas::loadFromSsmap: truncated edge flag";
      return nullptr;
    }
    if (ver >= 4u) {
      std::uint8_t kind_u8 = 0u, mfc_u8 = 0u, streak_u8 = 0u, dormant_u8 = 0u;
      double odom_fwd = 0.0, imu_dt = 0.0;
      if (!atlas_read_pod(ifs, kind_u8, crc) || !atlas_read_pod(ifs, mfc_u8, crc) ||
          !atlas_read_pod(ifs, streak_u8, crc) || !atlas_read_pod(ifs, dormant_u8, crc) ||
          !atlas_read_pod(ifs, odom_fwd, crc) || !atlas_read_pod(ifs, imu_dt, crc)) {
        err = "SubmapAtlas::loadFromSsmap: truncated v4 edge metadata";
        return nullptr;
      }
    }
  }

  auto atlas = std::make_shared<SubmapAtlas>();
  atlas->resolution_ = res;
  atlas->submaps_.reserve(n_sms);

  for (std::uint32_t i = 0; i < n_sms; ++i) {
    std::int32_t sid = 0, akf = 0, w = 0, h = 0, ni = 0;
    Pose2 ap{};
    double ox = 0.0, oy = 0.0, sres = 0.05;
    if (!atlas_read_pod(ifs, sid, crc) || !atlas_read_pod(ifs, akf, crc) ||
        !atlas_read_pod(ifs, w, crc) || !atlas_read_pod(ifs, h, crc) ||
        !atlas_read_pod(ifs, ni, crc) || !atlas_read_pod(ifs, ap.x, crc) ||
        !atlas_read_pod(ifs, ap.y, crc) || !atlas_read_pod(ifs, ap.theta, crc) ||
        !atlas_read_pod(ifs, ox, crc) || !atlas_read_pod(ifs, oy, crc) ||
        !atlas_read_pod(ifs, sres, crc) || akf < 0 || static_cast<std::uint32_t>(akf) >= n_nodes ||
        w <= 0 || h <= 0 || w > 65536 || h > 65536 || !std::isfinite(sres) || sres <= 0.0 ||
        !std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(ap.x) || !std::isfinite(ap.y) ||
        !std::isfinite(ap.theta)) {
      err = "SubmapAtlas::loadFromSsmap: truncated or invalid submap header";
      return nullptr;
    }
    constexpr std::uint64_t kMaxSubmapCells = 64ull * 1024ull * 1024ull;
    const std::uint64_t n_cells_u64 = static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
    if (n_cells_u64 == 0u || n_cells_u64 > kMaxSubmapCells) {
      err = "SubmapAtlas::loadFromSsmap: submap grid too large";
      return nullptr;
    }
    const std::size_t n_bytes = static_cast<std::size_t>(n_cells_u64);
    const std::size_t max_rle_bytes = n_bytes * 2u + 16u;
    std::vector<std::uint8_t> p8(n_bytes);
    if (ver >= 3u) {
      std::uint32_t p8_enc_len = 0u;
      if (!atlas_read_pod(ifs, p8_enc_len, crc) || p8_enc_len == 0u ||
          static_cast<std::size_t>(p8_enc_len) > max_rle_bytes) {
        err = "SubmapAtlas::loadFromSsmap: invalid v3 rle header";
        return nullptr;
      }
      std::vector<std::uint8_t> p8_enc(p8_enc_len);
      if (!ifs.read(reinterpret_cast<char*>(p8_enc.data()),
                    static_cast<std::streamsize>(p8_enc_len))) {
        err = "SubmapAtlas::loadFromSsmap: truncated v3 rle payload";
        return nullptr;
      }
      crc = ssmap_fnv1a(crc, p8_enc.data(), p8_enc.size());
      if (!rle_decode_bytes(p8_enc.data(), p8_enc.size(), n_bytes, p8)) {
        err = "SubmapAtlas::loadFromSsmap: corrupt v3 rle payload";
        return nullptr;
      }
    } else {
      if (!ifs.read(reinterpret_cast<char*>(p8.data()), static_cast<std::streamsize>(n_bytes))) {
        err = "SubmapAtlas::loadFromSsmap: truncated submap payload";
        return nullptr;
      }
      crc = ssmap_fnv1a(crc, p8.data(), p8.size());
    }

    double tsdf_trunc_m = 0.15;
    std::vector<std::int8_t> tsdf_i8;
    if (ver >= 2u) {
      std::uint32_t tsdf_len = 0u;
      if (!atlas_read_pod(ifs, tsdf_trunc_m, crc) || !atlas_read_pod(ifs, tsdf_len, crc) ||
          !std::isfinite(tsdf_trunc_m) || tsdf_trunc_m <= 0.0 ||
          (tsdf_len != 0u && tsdf_len != n_bytes)) {
        err = "SubmapAtlas::loadFromSsmap: invalid tsdf header";
        return nullptr;
      }
      if (tsdf_len > 0u) {
        if (ver >= 3u) {
          std::uint32_t tsdf_enc_len = 0u;
          if (!atlas_read_pod(ifs, tsdf_enc_len, crc) || tsdf_enc_len == 0u ||
              static_cast<std::size_t>(tsdf_enc_len) > max_rle_bytes) {
            err = "SubmapAtlas::loadFromSsmap: invalid v3 tsdf rle header";
            return nullptr;
          }
          std::vector<std::uint8_t> tsdf_enc(tsdf_enc_len);
          if (!ifs.read(reinterpret_cast<char*>(tsdf_enc.data()),
                        static_cast<std::streamsize>(tsdf_enc_len))) {
            err = "SubmapAtlas::loadFromSsmap: truncated v3 tsdf rle payload";
            return nullptr;
          }
          crc = ssmap_fnv1a(crc, tsdf_enc.data(), tsdf_enc.size());
          std::vector<std::uint8_t> tsdf_u8;
          if (!rle_decode_bytes(tsdf_enc.data(), tsdf_enc.size(), tsdf_len, tsdf_u8)) {
            err = "SubmapAtlas::loadFromSsmap: corrupt v3 tsdf rle payload";
            return nullptr;
          }
          tsdf_i8.resize(tsdf_len);
          std::memcpy(tsdf_i8.data(), tsdf_u8.data(), tsdf_len);
        } else {
          tsdf_i8.resize(tsdf_len);
          if (!ifs.read(reinterpret_cast<char*>(tsdf_i8.data()),
                        static_cast<std::streamsize>(tsdf_len))) {
            err = "SubmapAtlas::loadFromSsmap: truncated v2 tsdf payload";
            return nullptr;
          }
          crc = ssmap_fnv1a(crc, tsdf_i8.data(), tsdf_i8.size());
        }
      }
    }

    SubmapConfig sc;
    sc.resolution = sres;
    sc.tsdf_trunc_m = tsdf_trunc_m;
    auto grid = SubmapGrid::fromCompressed(sid, ap, sc, w, h, ox, oy, ni, std::move(p8),
                                           std::move(tsdf_i8), static_cast<float>(tsdf_trunc_m));

    const Pose2 anchor_opt = (akf >= 0 && static_cast<std::size_t>(akf) < node_poses.size())
                                 ? node_poses[static_cast<std::size_t>(akf)]
                                 : ap;
    const Pose2 sm_to_w = anchor_opt * ap.inverse();
    const Vec2 c_local = grid->centerWorld();
    const double cs = std::cos(sm_to_w.theta);
    const double sn = std::sin(sm_to_w.theta);
    const Vec2 c_world(sm_to_w.x + cs * c_local.x() - sn * c_local.y(),
                       sm_to_w.y + sn * c_local.x() + cs * c_local.y());

    AtlasSubmap rec;
    rec.id = sid;
    rec.anchor_kf_id = akf;
    rec.anchor_pose_at_creation = ap;
    rec.sm_to_world = sm_to_w;
    rec.world_to_sm = sm_to_w.inverse();
    rec.center_world = c_world;
    rec.radius_m = 0.5 * std::hypot(static_cast<double>(w) * sres, static_cast<double>(h) * sres);
    rec.grid = std::move(grid);
    if (build_bev_index) {
      atlas->bev_index_.addSubmap(rec.id, *rec.grid);
    }
    atlas->submaps_.push_back(std::move(rec));
  }

  std::uint32_t stored_crc = 0u;
  if (!ifs.read(reinterpret_cast<char*>(&stored_crc), sizeof(stored_crc)) || stored_crc != crc) {
    err = "SubmapAtlas::loadFromSsmap: checksum mismatch";
    return nullptr;
  }

  atlas->buildSpatialHash();
  return atlas;
}

std::vector<const AtlasSubmap*> SubmapAtlas::findCandidateSubmaps(
    const Pose2& world_pose, std::size_t max_candidates, double max_search_radius_m) const {
  std::vector<const AtlasSubmap*> result;
  if (submaps_.empty() || max_candidates == 0u) {
    return result;
  }
  struct ScoredSubmap {
    const AtlasSubmap* ptr{nullptr};
    bool has_tsdf{false};
    double d2{0.0};
  };
  std::vector<ScoredSubmap> cands;
  std::vector<std::uint8_t> seen(submaps_.size(), 0u);
  const int r_cells =
      std::max(1, static_cast<int>(std::ceil(max_search_radius_m / spatial_cell_size_m_)));
  const int cx = static_cast<int>(std::floor(world_pose.x / spatial_cell_size_m_));
  const int cy = static_cast<int>(std::floor(world_pose.y / spatial_cell_size_m_));

  for (int dy = -r_cells; dy <= r_cells; ++dy) {
    for (int dx = -r_cells; dx <= r_cells; ++dx) {
      const auto it = spatial_hash_.find(bucketKey(cx + dx, cy + dy));
      if (it == spatial_hash_.end()) {
        continue;
      }
      for (std::size_t idx : it->second) {
        if (seen[idx] != 0u) {
          continue;
        }
        seen[idx] = 1u;
        const auto& sm = submaps_[idx];
        if (!sm.grid || sm.grid->empty()) {
          continue;
        }
        const double ddx = world_pose.x - sm.center_world.x();
        const double ddy = world_pose.y - sm.center_world.y();
        const double d2 = ddx * ddx + ddy * ddy;
        const double max_r = sm.radius_m + 2.0;
        if (d2 > max_r * max_r) {
          continue;
        }
        cands.push_back(ScoredSubmap{&sm, !sm.grid->quantizedTsdfData().empty(), d2});
      }
    }
  }
  if (cands.empty()) {
    // 空间哈希窗口外兜底全表扫描（处理超大子图或边界外推）
    for (const auto& sm : submaps_) {
      if (!sm.grid || sm.grid->empty()) {
        continue;
      }
      const double ddx = world_pose.x - sm.center_world.x();
      const double ddy = world_pose.y - sm.center_world.y();
      cands.push_back(
          ScoredSubmap{&sm, !sm.grid->quantizedTsdfData().empty(), ddx * ddx + ddy * ddy});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const ScoredSubmap& a, const ScoredSubmap& b) {
    if (a.has_tsdf != b.has_tsdf) {
      return a.has_tsdf;
    }
    return a.d2 < b.d2;
  });
  const std::size_t n = std::min(max_candidates, cands.size());
  result.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    result.push_back(cands[i].ptr);
  }
  return result;
}

const AtlasSubmap* SubmapAtlas::findBestSubmap(const Pose2& world_pose,
                                               double max_search_radius_m) const {
  const auto cands = findCandidateSubmaps(world_pose, 1u, max_search_radius_m);
  return cands.empty() ? nullptr : cands[0];
}

const AtlasSubmap* SubmapAtlas::findById(int submap_id) const {
  const auto it = id_to_idx_.find(submap_id);
  if (it == id_to_idx_.end()) {
    return nullptr;
  }
  return &submaps_[it->second];
}

std::vector<Pose2> SubmapAtlas::queryGlobalCandidates(const Scan& scan, int max_results) const {
  std::vector<Pose2> out;
  if (submaps_.empty() || scan.points.size() < 16u || bev_index_.numIndexedSubmaps() == 0u ||
      max_results <= 0) {
    return out;
  }
  SubmapConfig scfg;
  scfg.resolution = resolution_;
  scfg.use_tsdf_matching = false;
  scfg.enable_dynamic_filter = false;
  SubmapGrid tmp_grid(-1, Pose2{}, scfg);
  tmp_grid.insertScan(Pose2{}, scan);
  const auto q_kps = bev_index_.extract(tmp_grid, -1);
  if (q_kps.empty()) {
    return out;
  }
  const auto matches = bev_index_.query(q_kps, std::numeric_limits<int>::max(), max_results);
  out.reserve(matches.size());
  for (const auto& m : matches) {
    const AtlasSubmap* sm = findById(m.submap_id);
    if (sm != nullptr) {
      out.push_back(sm->sm_to_world * m.T_cand_from_query);
    }
  }
  return out;
}

std::shared_ptr<SubmapAtlas> SubmapAtlas::withSessionSubmapPatch(
    const SubmapGrid& world_session_grid, double blend_alpha,
    const SubmapGrid::LifelongMergeOptions& opt, int* updated_count_out,
    bool* guard_tripped_out) const {
  if (updated_count_out != nullptr) {
    *updated_count_out = 0;
  }
  if (guard_tripped_out != nullptr) {
    *guard_tripped_out = false;
  }
  if (submaps_.empty() || world_session_grid.empty()) {
    return nullptr;
  }

  const double wx_min = world_session_grid.originX();
  const double wy_min = world_session_grid.originY();
  const double wx_max = wx_min + world_session_grid.width() * world_session_grid.resolution();
  const double wy_max = wy_min + world_session_grid.height() * world_session_grid.resolution();
  const double wcx = 0.5 * (wx_min + wx_max);
  const double wcy = 0.5 * (wy_min + wy_max);
  const double wr = 0.5 * std::hypot(wx_max - wx_min, wy_max - wy_min);

  auto next = std::make_shared<SubmapAtlas>();
  next->resolution_ = resolution_;
  next->spatial_cell_size_m_ = spatial_cell_size_m_;
  next->submaps_ = submaps_;
  next->dirty_submap_ids_ = dirty_submap_ids_;
  next->lifelong_patch_count_ = lifelong_patch_count_;

  int updated = 0;
  bool any_tripped = false;
  for (auto& sm : next->submaps_) {
    if (!sm.grid || sm.grid->empty()) {
      continue;
    }
    if (std::hypot(sm.center_world.x() - wcx, sm.center_world.y() - wcy) > sm.radius_m + wr + 0.5) {
      continue;
    }
    bool changed = false;
    bool tripped = false;
    auto merged = sm.grid->mergeWorldGridAndCompress(sm.sm_to_world, world_session_grid,
                                                     blend_alpha, &changed, opt, &tripped);
    if (tripped) {
      any_tripped = true;
    }
    if (changed && merged) {
      sm.grid = std::move(merged);
      if (std::find(next->dirty_submap_ids_.begin(), next->dirty_submap_ids_.end(), sm.id) ==
          next->dirty_submap_ids_.end()) {
        next->dirty_submap_ids_.push_back(sm.id);
      }
      ++updated;
    }
  }
  if (guard_tripped_out != nullptr) {
    *guard_tripped_out = any_tripped;
  }
  if (updated_count_out != nullptr) {
    *updated_count_out = updated;
  }
  if (updated == 0) {
    return nullptr;
  }
  next->buildSpatialHash();
  for (const auto& sm : next->submaps_) {
    if (sm.grid && !sm.grid->empty()) {
      next->bev_index_.addSubmap(sm.id, *sm.grid);
    }
  }
  ++next->lifelong_patch_count_;
  return next;
}

OccupancyGrid SubmapAtlas::buildGlobalOccupancyGrid() const {
  GlobalMapSnapshot snap;
  snap.version = 1u;
  snap.resolution = std::max(1e-3, resolution_);
  snap.occ_thresh = 0.55;
  snap.free_thresh = 0.45;
  snap.slices.reserve(submaps_.size());
  for (const auto& sm : submaps_) {
    if (!sm.grid || sm.grid->empty()) {
      continue;
    }
    GlobalMapSubmapSlice sl;
    sl.immutable_grid = sm.grid;
    sl.width = sm.grid->width();
    sl.height = sm.grid->height();
    sl.origin_x = sm.grid->originX();
    sl.origin_y = sm.grid->originY();
    sl.resolution = sm.grid->resolution();
    sl.sm_to_world = sm.sm_to_world;
    snap.slices.push_back(std::move(sl));
  }
  return build_global_map_from_snapshot(snap);
}

std::shared_ptr<MapField> SubmapAtlas::buildGlobalMapField(double sigma_m, int max_pool_levels,
                                                           std::size_t max_memory_mb) const {
  auto occ = std::make_shared<OccupancyGrid>(buildGlobalOccupancyGrid());
  if (occ->width <= 0 || occ->height <= 0 || occ->cells.empty()) {
    return nullptr;
  }
  auto field = std::make_shared<MapField>();
  if (!field->build(occ, sigma_m, 65, 25, max_pool_levels, true, max_memory_mb)) {
    return nullptr;
  }
  return field;
}

}  // namespace sloc
