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
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "scan_slam/common/thread_utils.hpp"
#include "scan_slam/mapper/mapper_core.hpp"

namespace sloc {

GlobalMapSnapshot MapperCore::captureGlobalMapSnapshot() const {
  GlobalMapSnapshot snap;
  snap.version = map_version_;
  snap.resolution = std::max(1e-3, cfg_.submap.resolution);
  snap.occ_thresh = cfg_.submap.occ_thresh;
  snap.free_thresh = cfg_.submap.free_thresh;
  if (keyframes_.empty() && finished_submaps_.empty()) {
    return snap;
  }

  snap.slices.reserve(finished_submaps_.size() + active_submaps_.size());
  for (const auto& sm : finished_submaps_) {
    if (!sm.grid || sm.grid->empty()) {
      continue;
    }
    GlobalMapSubmapSlice sl;
    sl.immutable_grid = sm.grid;
    sl.grid_generation = sm.grid_generation;
    sl.width = sm.grid->width();
    sl.height = sm.grid->height();
    sl.origin_x = sm.grid->originX();
    sl.origin_y = sm.grid->originY();
    sl.resolution = sm.grid->resolution();
    const Pose2 anchor_now = graph_.nodePose(sm.anchor_kf_id);
    sl.sm_to_world = anchor_now * sm.anchor_pose_at_creation.inverse();
    snap.slices.push_back(std::move(sl));
  }
  flushSecondarySubmapWriter();
  for (const auto& sm : active_submaps_) {
    if (!sm.grid || sm.grid->empty()) {
      continue;
    }
    GlobalMapSubmapSlice sl;
    sl.copied_prob_u8 = sm.grid->quantizedProbData();
    sl.width = sm.grid->width();
    sl.height = sm.grid->height();
    sl.origin_x = sm.grid->originX();
    sl.origin_y = sm.grid->originY();
    sl.resolution = sm.grid->resolution();
    const Pose2 anchor_now = graph_.nodePose(sm.anchor_kf_id);
    sl.sm_to_world = anchor_now * sm.anchor_pose_at_creation.inverse();
    snap.slices.push_back(std::move(sl));
  }
  return snap;
}

namespace {

struct StitchedSubmapItem {
  const std::uint8_t* p8{nullptr};
  int sw{0};
  int sh{0};
  double s_ox{0.0};
  double s_oy{0.0};
  double s_inv_res{1.0};
  Pose2 w2sm{};
  double min_wx{0.0};
  double min_wy{0.0};
  double max_wx{0.0};
  double max_wy{0.0};
  bool is_frozen{false};
};

inline void fnv1a_mix(std::uint64_t& h, std::uint64_t v) {
  h ^= v;
  h *= 1099511628211ull;
}

inline std::uint64_t double_bits(double v) {
  std::uint64_t b = 0u;
  static_assert(sizeof(b) == sizeof(v), "double must be 64-bit");
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

std::uint64_t compute_frozen_signature(const GlobalMapSnapshot& snap) {
  std::uint64_t h = 14695981039346656037ull;
  fnv1a_mix(h, double_bits(snap.resolution));
  fnv1a_mix(h, double_bits(snap.occ_thresh));
  fnv1a_mix(h, double_bits(snap.free_thresh));
  std::uint64_t frozen_cnt = 0u;
  for (const auto& sl : snap.slices) {
    if (!sl.immutable_grid || sl.width <= 0 || sl.height <= 0) {
      continue;
    }
    ++frozen_cnt;
    fnv1a_mix(
        h, static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(sl.immutable_grid.get())));
    fnv1a_mix(h, sl.grid_generation);
    fnv1a_mix(h, static_cast<std::uint64_t>(sl.width));
    fnv1a_mix(h, static_cast<std::uint64_t>(sl.height));
    fnv1a_mix(h, double_bits(sl.sm_to_world.x));
    fnv1a_mix(h, double_bits(sl.sm_to_world.y));
    fnv1a_mix(h, double_bits(sl.sm_to_world.theta));
  }
  fnv1a_mix(h, frozen_cnt);
  return (h == 0u) ? 1u : h;
}

void build_stitched_items(const GlobalMapSnapshot& snap, std::vector<StitchedSubmapItem>& items,
                          double& g_min_x, double& g_min_y, double& g_max_x, double& g_max_y) {
  items.clear();
  items.reserve(snap.slices.size());
  g_min_x = std::numeric_limits<double>::infinity();
  g_min_y = std::numeric_limits<double>::infinity();
  g_max_x = -std::numeric_limits<double>::infinity();
  g_max_y = -std::numeric_limits<double>::infinity();

  for (const auto& sl : snap.slices) {
    const bool is_frozen = (sl.immutable_grid != nullptr);
    const std::uint8_t* p8 =
        is_frozen ? sl.immutable_grid->quantizedProbData().data() : sl.copied_prob_u8.data();
    const std::size_t expected = static_cast<std::size_t>(std::max(0, sl.width)) *
                                 static_cast<std::size_t>(std::max(0, sl.height));
    if (p8 == nullptr || expected == 0u) {
      continue;
    }
    const Pose2& sm_to_w = sl.sm_to_world;
    const Pose2 w_to_sm = sm_to_w.inverse();
    const double sx0 = sl.origin_x;
    const double sy0 = sl.origin_y;
    const double sx1 = sx0 + static_cast<double>(sl.width) * sl.resolution;
    const double sy1 = sy0 + static_cast<double>(sl.height) * sl.resolution;
    const double c = std::cos(sm_to_w.theta);
    const double sn = std::sin(sm_to_w.theta);
    const double cx_arr[4] = {sx0, sx1, sx0, sx1};
    const double cy_arr[4] = {sy0, sy0, sy1, sy1};

    StitchedSubmapItem item;
    item.p8 = p8;
    item.sw = sl.width;
    item.sh = sl.height;
    item.s_ox = sl.origin_x;
    item.s_oy = sl.origin_y;
    item.s_inv_res = 1.0 / std::max(1e-3, sl.resolution);
    item.w2sm = w_to_sm;
    item.is_frozen = is_frozen;
    item.min_wx = std::numeric_limits<double>::infinity();
    item.min_wy = std::numeric_limits<double>::infinity();
    item.max_wx = -std::numeric_limits<double>::infinity();
    item.max_wy = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < 4; ++k) {
      const double wx = sm_to_w.x + c * cx_arr[k] - sn * cy_arr[k];
      const double wy = sm_to_w.y + sn * cx_arr[k] + c * cy_arr[k];
      item.min_wx = std::min(item.min_wx, wx);
      item.min_wy = std::min(item.min_wy, wy);
      item.max_wx = std::max(item.max_wx, wx);
      item.max_wy = std::max(item.max_wy, wy);
    }
    g_min_x = std::min(g_min_x, item.min_wx);
    g_min_y = std::min(g_min_y, item.min_wy);
    g_max_x = std::max(g_max_x, item.max_wx);
    g_max_y = std::max(g_max_y, item.max_wy);
    items.push_back(item);
  }
}

void accumulate_item_into_region(const StitchedSubmapItem& it, double ox, double oy, double res,
                                 double inv_res, int reg_x0, int reg_y0, int reg_w, int reg_h,
                                 const std::array<float, 256>& u8_to_lo, float lo_occ,
                                 std::vector<float>& sum_lo, std::vector<float>& sum_w) {
  const int gy0 = std::max(reg_y0, static_cast<int>(std::floor((it.min_wy - oy) * inv_res)));
  const int gy1 =
      std::min(reg_y0 + reg_h - 1, static_cast<int>(std::ceil((it.max_wy - oy) * inv_res)));
  if (gy0 > gy1) {
    return;
  }
  const int gx0 = std::max(reg_x0, static_cast<int>(std::floor((it.min_wx - ox) * inv_res)));
  const int gx1 =
      std::min(reg_x0 + reg_w - 1, static_cast<int>(std::ceil((it.max_wx - ox) * inv_res)));
  if (gx0 > gx1) {
    return;
  }

  // 预计算加权 LUT，消除内层 lo_v >= lo_occ 分支与乘法；
  // 保持 v != 255 跳过写回，避免旋转 AABB 空白区对大数组 sum_lo/sum_w 造成无效缓存写脏与带宽抖动
  std::array<float, 256> u8_to_wlo{};
  std::array<float, 256> u8_to_w{};
  const float lo_strong_occ = std::log(0.80f / 0.20f);
  for (std::size_t v = 0; v < 255u; ++v) {
    const float lo_v = u8_to_lo[v];
    // 适度提高已确认占据子图的融合权重，防止早期远距/漂移白区子图把后发现的墙体稀释为自由区
    const float w_v = (lo_v >= lo_strong_occ) ? 2.5f : ((lo_v >= lo_occ) ? 1.8f : 1.0f);
    u8_to_wlo[v] = lo_v * w_v;
    u8_to_w[v] = w_v;
  }

  const double c = std::cos(it.w2sm.theta);
  const double sn = std::sin(it.w2sm.theta);
  const double step_sx = c * res * it.s_inv_res;
  const double step_sy = sn * res * it.s_inv_res;
  const unsigned sw_u = static_cast<unsigned>(it.sw);
  const unsigned sh_u = static_cast<unsigned>(it.sh);
  const std::size_t sw_sz = static_cast<std::size_t>(it.sw);
  const double sw_d = static_cast<double>(it.sw);
  const double sh_d = static_cast<double>(it.sh);
  const int n_cols = gx1 - gx0 + 1;

  constexpr int kFpShift = 24;
  constexpr double kFpScale = static_cast<double>(1LL << kFpShift);
  const std::int64_t step_sx_fp = static_cast<std::int64_t>(std::llround(step_sx * kFpScale));
  const std::int64_t step_sy_fp = static_cast<std::int64_t>(std::llround(step_sy * kFpScale));

  auto clip_axis = [](double v0, double dv, double hi, double& t_lo, double& t_hi) -> bool {
    if (std::abs(dv) < 1e-12) {
      return v0 >= 0.0 && v0 < hi;
    }
    double a = (0.0 - v0) / dv;
    double b = (hi - v0) / dv;
    if (a > b) {
      std::swap(a, b);
    }
    t_lo = std::max(t_lo, a);
    t_hi = std::min(t_hi, b);
    return t_lo <= t_hi;
  };

  const double wx0 = ox + (static_cast<double>(gx0) + 0.5) * res;
  const int gx_base_off = gx0 - reg_x0;
  for (int gy = gy0; gy <= gy1; ++gy) {
    const double wy = oy + (static_cast<double>(gy) + 0.5) * res;
    const double sx0 = (it.w2sm.x + c * wx0 - sn * wy - it.s_ox) * it.s_inv_res;
    const double sy0 = (it.w2sm.y + sn * wx0 + c * wy - it.s_oy) * it.s_inv_res;

    // 逐行解析裁剪旋转子图有效列区间，跳过 AABB 越界角区并消除内层每像素越界判断
    double t_lo = 0.0;
    double t_hi = static_cast<double>(n_cols - 1);
    if (!clip_axis(sx0, step_sx, sw_d, t_lo, t_hi) || !clip_axis(sy0, step_sy, sh_d, t_lo, t_hi)) {
      continue;
    }
    int t_start = std::max(0, static_cast<int>(std::ceil(t_lo - 1e-9)));
    int t_end = std::min(n_cols - 1, static_cast<int>(std::floor(t_hi + 1e-9)));
    if (t_start > t_end) {
      continue;
    }

    const std::int64_t sx0_fp = static_cast<std::int64_t>(std::floor(sx0 * kFpScale));
    const std::int64_t sy0_fp = static_cast<std::int64_t>(std::floor(sy0 * kFpScale));
    auto fp_in_bounds = [&](int t) -> bool {
      const int sx =
          static_cast<int>((sx0_fp + static_cast<std::int64_t>(t) * step_sx_fp) >> kFpShift);
      const int sy =
          static_cast<int>((sy0_fp + static_cast<std::int64_t>(t) * step_sy_fp) >> kFpShift);
      return static_cast<unsigned>(sx) < sw_u && static_cast<unsigned>(sy) < sh_u;
    };
    while (t_start <= t_end && !fp_in_bounds(t_start)) {
      ++t_start;
    }
    while (t_end >= t_start && !fp_in_bounds(t_end)) {
      --t_end;
    }
    if (t_start > t_end) {
      continue;
    }

    const std::size_t local_row =
        static_cast<std::size_t>(gy - reg_y0) * static_cast<std::size_t>(reg_w);
    float* const lo_row = sum_lo.data() + local_row;
    float* const w_row = sum_w.data() + local_row;
    std::int64_t sx_fp = sx0_fp + static_cast<std::int64_t>(t_start) * step_sx_fp;
    std::int64_t sy_fp = sy0_fp + static_cast<std::int64_t>(t_start) * step_sy_fp;
    for (int t = t_start; t <= t_end; ++t) {
      const int sx = static_cast<int>(sx_fp >> kFpShift);
      const int sy = static_cast<int>(sy_fp >> kFpShift);
      const std::uint8_t v =
          it.p8[static_cast<std::size_t>(sy) * sw_sz + static_cast<std::size_t>(sx)];
      if (v != 255u) {
        const std::size_t col = static_cast<std::size_t>(gx_base_off + t);
        lo_row[col] += u8_to_wlo[v];
        w_row[col] += u8_to_w[v];
      }
      sx_fp += step_sx_fp;
      sy_fp += step_sy_fp;
    }
  }
}

}  // namespace

OccupancyGrid build_global_map_from_snapshot(const GlobalMapSnapshot& snap) {
  return MapperCore::buildGlobalMapFromSnapshot(snap, nullptr, nullptr);
}

OccupancyGrid build_global_map_from_snapshot(const GlobalMapSnapshot& snap,
                                             FrozenGlobalMapCache* frozen_cache,
                                             bool* cache_hit_out) {
  return MapperCore::buildGlobalMapFromSnapshot(snap, frozen_cache, cache_hit_out);
}

OccupancyGrid MapperCore::buildGlobalMapFromSnapshot(const GlobalMapSnapshot& snap) {
  return buildGlobalMapFromSnapshot(snap, nullptr, nullptr);
}

OccupancyGrid MapperCore::buildGlobalMapFromSnapshot(const GlobalMapSnapshot& snap,
                                                     FrozenGlobalMapCache* frozen_cache,
                                                     bool* cache_hit_out) {
  const ScopedThreadName scoped_name("smap_mapbuild");
  if (cache_hit_out != nullptr) {
    *cache_hit_out = false;
  }
  if (snap.slices.empty()) {
    return OccupancyGrid{};
  }

  std::vector<StitchedSubmapItem> items;
  double g_min_x = 0.0;
  double g_min_y = 0.0;
  double g_max_x = 0.0;
  double g_max_y = 0.0;
  build_stitched_items(snap, items, g_min_x, g_min_y, g_max_x, g_max_y);
  if (items.empty()) {
    return OccupancyGrid{};
  }

  const double res = std::max(1e-3, snap.resolution);
  const double inv_res = 1.0 / res;
  const int min_ix = static_cast<int>(std::floor(g_min_x * inv_res));
  const int min_iy = static_cast<int>(std::floor(g_min_y * inv_res));
  const int max_ix = static_cast<int>(std::ceil(g_max_x * inv_res));
  const int max_iy = static_cast<int>(std::ceil(g_max_y * inv_res));
  const int W = std::max(1, max_ix - min_ix + 1);
  const int H = std::max(1, max_iy - min_iy + 1);
  const double ox = static_cast<double>(min_ix) * res;
  const double oy = static_cast<double>(min_iy) * res;

  std::array<float, 256> u8_to_lo{};
  for (int v = 0; v <= 254; ++v) {
    const double p = std::clamp(static_cast<double>(v) / 254.0, 1e-4, 1.0 - 1e-4);
    u8_to_lo[static_cast<std::size_t>(v)] = static_cast<float>(std::log(p / (1.0 - p)));
  }
  u8_to_lo[255] = 0.0f;

  auto to_lo = [](double pr) {
    const double c = std::clamp(pr, 1e-4, 1.0 - 1e-4);
    return static_cast<float>(std::log(c / (1.0 - c)));
  };
  const float lo_occ = to_lo(snap.occ_thresh);
  const float lo_free = to_lo(snap.free_thresh);

  // 冻结子图底图缓存 + 活跃子图增量叠加路径（仅当存在冻结子图且底图规模在内存上限内启用）
  constexpr std::size_t kMaxCachedFrozenCells = 6000000u;
  if (frozen_cache != nullptr) {
    double f_min_x = std::numeric_limits<double>::infinity();
    double f_min_y = std::numeric_limits<double>::infinity();
    double f_max_x = -std::numeric_limits<double>::infinity();
    double f_max_y = -std::numeric_limits<double>::infinity();
    std::size_t frozen_count = 0u;
    for (const auto& it : items) {
      if (it.is_frozen) {
        ++frozen_count;
        f_min_x = std::min(f_min_x, it.min_wx);
        f_min_y = std::min(f_min_y, it.min_wy);
        f_max_x = std::max(f_max_x, it.max_wx);
        f_max_y = std::max(f_max_y, it.max_wy);
      }
    }
    if (frozen_count > 0u) {
      const int f_min_ix = static_cast<int>(std::floor(f_min_x * inv_res));
      const int f_min_iy = static_cast<int>(std::floor(f_min_y * inv_res));
      const int f_max_ix = static_cast<int>(std::ceil(f_max_x * inv_res));
      const int f_max_iy = static_cast<int>(std::ceil(f_max_y * inv_res));
      const int fw = std::max(1, f_max_ix - f_min_ix + 1);
      const int fh = std::max(1, f_max_iy - f_min_iy + 1);
      const std::size_t f_cells = static_cast<std::size_t>(fw) * static_cast<std::size_t>(fh);
      if (f_cells <= kMaxCachedFrozenCells) {
        const std::uint64_t sig = compute_frozen_signature(snap);
        const bool hit =
            (frozen_cache->signature == sig && frozen_cache->width == fw &&
             frozen_cache->height == fh && frozen_cache->min_ix == f_min_ix &&
             frozen_cache->min_iy == f_min_iy && frozen_cache->sum_lo.size() == f_cells &&
             frozen_cache->sum_w.size() == f_cells && frozen_cache->cells.size() == f_cells);
        if (cache_hit_out != nullptr) {
          *cache_hit_out = hit;
        }
        if (!hit) {
          frozen_cache->signature = sig;
          frozen_cache->resolution = res;
          frozen_cache->occ_thresh = snap.occ_thresh;
          frozen_cache->free_thresh = snap.free_thresh;
          frozen_cache->min_ix = f_min_ix;
          frozen_cache->min_iy = f_min_iy;
          frozen_cache->width = fw;
          frozen_cache->height = fh;
          frozen_cache->sum_lo.assign(f_cells, 0.0f);
          frozen_cache->sum_w.assign(f_cells, 0.0f);
          frozen_cache->cells.assign(f_cells, static_cast<std::int8_t>(-1));
          const double f_ox = static_cast<double>(f_min_ix) * res;
          const double f_oy = static_cast<double>(f_min_iy) * res;
          for (const auto& it : items) {
            if (it.is_frozen) {
              accumulate_item_into_region(it, f_ox, f_oy, res, inv_res, 0, 0, fw, fh, u8_to_lo,
                                          lo_occ, frozen_cache->sum_lo, frozen_cache->sum_w);
            }
          }
          for (std::size_t i = 0; i < f_cells; ++i) {
            if (frozen_cache->sum_w[i] <= 0.0f) {
              continue;
            }
            const float avg_lo = frozen_cache->sum_lo[i] / frozen_cache->sum_w[i];
            if (avg_lo >= lo_occ) {
              frozen_cache->cells[i] = 100;
            } else if (avg_lo <= lo_free) {
              frozen_cache->cells[i] = 0;
            }
          }
        }

        // 复制冻结底图，并仅在活跃子图覆盖的局部 ROI 内增量叠加融合
        const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
        OccupancyGrid grid;
        grid.width = W;
        grid.height = H;
        grid.resolution = res;
        grid.origin_x = ox;
        grid.origin_y = oy;
        const int dx_f = f_min_ix - min_ix;
        const int dy_f = f_min_iy - min_iy;
        if (dx_f == 0 && dy_f == 0 && W == fw && H == fh) {
          grid.cells = frozen_cache->cells;
        } else {
          grid.cells.assign(n_cells, static_cast<std::int8_t>(-1));
          for (int fy = 0; fy < fh; ++fy) {
            const std::size_t dst_off =
                static_cast<std::size_t>(dy_f + fy) * static_cast<std::size_t>(W) +
                static_cast<std::size_t>(dx_f);
            const std::size_t src_off = static_cast<std::size_t>(fy) * static_cast<std::size_t>(fw);
            std::copy_n(frozen_cache->cells.begin() + static_cast<std::ptrdiff_t>(src_off), fw,
                        grid.cells.begin() + static_cast<std::ptrdiff_t>(dst_off));
          }
        }

        int act_x0 = W;
        int act_y0 = H;
        int act_x1 = -1;
        int act_y1 = -1;
        for (const auto& it : items) {
          if (it.is_frozen) {
            continue;
          }
          act_x0 = std::min(act_x0,
                            std::max(0, static_cast<int>(std::floor((it.min_wx - ox) * inv_res))));
          act_y0 = std::min(act_y0,
                            std::max(0, static_cast<int>(std::floor((it.min_wy - oy) * inv_res))));
          act_x1 = std::max(
              act_x1, std::min(W - 1, static_cast<int>(std::ceil((it.max_wx - ox) * inv_res))));
          act_y1 = std::max(
              act_y1, std::min(H - 1, static_cast<int>(std::ceil((it.max_wy - oy) * inv_res))));
        }
        if (act_x0 <= act_x1 && act_y0 <= act_y1) {
          const int rw = act_x1 - act_x0 + 1;
          const int rh = act_y1 - act_y0 + 1;
          const std::size_t r_cells = static_cast<std::size_t>(rw) * static_cast<std::size_t>(rh);
          std::vector<float> roi_lo(r_cells, 0.0f);
          std::vector<float> roi_w(r_cells, 0.0f);

          // 将冻结底图在活跃 ROI 内的累加值拷入作为基底
          const int ov_x0 = std::max(act_x0, dx_f);
          const int ov_y0 = std::max(act_y0, dy_f);
          const int ov_x1 = std::min(act_x1, dx_f + fw - 1);
          const int ov_y1 = std::min(act_y1, dy_f + fh - 1);
          if (ov_x0 <= ov_x1 && ov_y0 <= ov_y1) {
            const int ov_w = ov_x1 - ov_x0 + 1;
            for (int gy = ov_y0; gy <= ov_y1; ++gy) {
              const std::size_t f_off =
                  static_cast<std::size_t>(gy - dy_f) * static_cast<std::size_t>(fw) +
                  static_cast<std::size_t>(ov_x0 - dx_f);
              const std::size_t r_off =
                  static_cast<std::size_t>(gy - act_y0) * static_cast<std::size_t>(rw) +
                  static_cast<std::size_t>(ov_x0 - act_x0);
              std::copy_n(frozen_cache->sum_lo.begin() + static_cast<std::ptrdiff_t>(f_off), ov_w,
                          roi_lo.begin() + static_cast<std::ptrdiff_t>(r_off));
              std::copy_n(frozen_cache->sum_w.begin() + static_cast<std::ptrdiff_t>(f_off), ov_w,
                          roi_w.begin() + static_cast<std::ptrdiff_t>(r_off));
            }
          }

          for (const auto& it : items) {
            if (!it.is_frozen) {
              accumulate_item_into_region(it, ox, oy, res, inv_res, act_x0, act_y0, rw, rh,
                                          u8_to_lo, lo_occ, roi_lo, roi_w);
            }
          }

          for (int ry = 0; ry < rh; ++ry) {
            const std::size_t g_row =
                static_cast<std::size_t>(act_y0 + ry) * static_cast<std::size_t>(W) +
                static_cast<std::size_t>(act_x0);
            const std::size_t r_row = static_cast<std::size_t>(ry) * static_cast<std::size_t>(rw);
            for (int rx = 0; rx < rw; ++rx) {
              const std::size_t ridx = r_row + static_cast<std::size_t>(rx);
              if (roi_w[ridx] <= 0.0f) {
                grid.cells[g_row + static_cast<std::size_t>(rx)] = -1;
                continue;
              }
              const float avg_lo = roi_lo[ridx] / roi_w[ridx];
              if (avg_lo >= lo_occ) {
                grid.cells[g_row + static_cast<std::size_t>(rx)] = 100;
              } else if (avg_lo <= lo_free) {
                grid.cells[g_row + static_cast<std::size_t>(rx)] = 0;
              } else {
                grid.cells[g_row + static_cast<std::size_t>(rx)] = -1;
              }
            }
          }
        }
        return grid;
      }
      frozen_cache->clear();
    }
  }

  const std::size_t n_cells = static_cast<std::size_t>(W) * static_cast<std::size_t>(H);
  OccupancyGrid grid;
  grid.width = W;
  grid.height = H;
  grid.resolution = res;
  grid.origin_x = ox;
  grid.origin_y = oy;
  grid.cells.assign(n_cells, static_cast<std::int8_t>(-1));

  // 按行条带流式累加 Log-Odds，避免高分辨率大图一次性分配 W*H*(4+2) 字节瞬时内存峰值
  constexpr int kStripRows = 128;
  const int strip_h_max = std::min(H, kStripRows);
  const std::size_t strip_cap = static_cast<std::size_t>(W) * static_cast<std::size_t>(strip_h_max);
  std::vector<float> sum_lo(strip_cap, 0.0f);
  std::vector<float> sum_w(strip_cap, 0.0f);

  for (int strip_y0 = 0; strip_y0 < H; strip_y0 += kStripRows) {
    const int strip_y1 = std::min(H - 1, strip_y0 + kStripRows - 1);
    const int strip_h = strip_y1 - strip_y0 + 1;
    const std::size_t strip_cells = static_cast<std::size_t>(strip_h) * static_cast<std::size_t>(W);
    std::fill_n(sum_lo.begin(), strip_cells, 0.0f);
    std::fill_n(sum_w.begin(), strip_cells, 0.0f);

    for (const auto& it : items) {
      accumulate_item_into_region(it, ox, oy, res, inv_res, 0, strip_y0, W, strip_h, u8_to_lo,
                                  lo_occ, sum_lo, sum_w);
    }

    const std::size_t global_offset =
        static_cast<std::size_t>(strip_y0) * static_cast<std::size_t>(W);
    for (std::size_t i = 0; i < strip_cells; ++i) {
      if (sum_w[i] <= 0.0f) {
        continue;
      }
      const float avg_lo = sum_lo[i] / sum_w[i];
      if (avg_lo >= lo_occ) {
        grid.cells[global_offset + i] = 100;
      } else if (avg_lo <= lo_free) {
        grid.cells[global_offset + i] = 0;
      }
    }
  }
  return grid;
}

namespace {

void thinOccupiedWallsZhangSuen(OccupancyGrid& grid, int max_iters = 4) {
  const int w = grid.width;
  const int h = grid.height;
  if (w < 3 || h < 3 || grid.cells.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h)) {
    return;
  }
  const std::size_t n = grid.cells.size();
  std::vector<std::uint8_t> bw(n, 0u);
  for (std::size_t i = 0; i < n; ++i) {
    if (grid.cells[i] == 100) {
      bw[i] = 1u;
    }
  }
  std::vector<std::size_t> to_clear;
  to_clear.reserve(n / 16u);
  for (int iter = 0; iter < max_iters; ++iter) {
    bool changed = false;
    for (int step = 0; step < 2; ++step) {
      to_clear.clear();
      for (int y = 1; y + 1 < h; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        for (int x = 1; x + 1 < w; ++x) {
          const std::size_t idx = row + static_cast<std::size_t>(x);
          if (bw[idx] == 0u) {
            continue;
          }
          const std::uint8_t p2 = bw[idx - static_cast<std::size_t>(w)];
          const std::uint8_t p3 = bw[idx - static_cast<std::size_t>(w) + 1u];
          const std::uint8_t p4 = bw[idx + 1u];
          const std::uint8_t p5 = bw[idx + static_cast<std::size_t>(w) + 1u];
          const std::uint8_t p6 = bw[idx + static_cast<std::size_t>(w)];
          const std::uint8_t p7 = bw[idx + static_cast<std::size_t>(w) - 1u];
          const std::uint8_t p8 = bw[idx - 1u];
          const std::uint8_t p9 = bw[idx - static_cast<std::size_t>(w) - 1u];
          const int nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (nb < 2 || nb > 6) {
            continue;
          }
          const int tr = (p2 == 0u && p3 == 1u) + (p3 == 0u && p4 == 1u) +
                         (p4 == 0u && p5 == 1u) + (p5 == 0u && p6 == 1u) +
                         (p6 == 0u && p7 == 1u) + (p7 == 0u && p8 == 1u) +
                         (p8 == 0u && p9 == 1u) + (p9 == 0u && p2 == 1u);
          if (tr != 1) {
            continue;
          }
          const bool ok = (step == 0)
                              ? ((p2 * p4 * p6) == 0 && (p4 * p6 * p8) == 0)
                              : ((p2 * p4 * p8) == 0 && (p2 * p6 * p8) == 0);
          if (ok) {
            to_clear.push_back(idx);
          }
        }
      }
      if (!to_clear.empty()) {
        for (const std::size_t idx : to_clear) {
          bw[idx] = 0u;
        }
        changed = true;
      }
    }
    if (!changed) {
      break;
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (grid.cells[i] == 100 && bw[i] == 0u) {
      grid.cells[i] = 0;
    }
  }
}

}  // namespace

OccupancyGrid MapperCore::buildGlobalMap(bool force_reproject) const {
  const ScopedThreadName scoped_name("smap_mapbuild");
  if (keyframes_.empty() && finished_submaps_.empty()) {
    return OccupancyGrid{};
  }
  // 历史会话仅有压缩子图，单独重投影本次扫描会丢失整个历史区域。
  if (force_reproject && keyframes_.size() == graph_.numNodes()) {
    SubmapConfig reproj_cfg = cfg_.submap;
    reproj_cfg.enable_dynamic_filter = cfg_.reproj_enable_dynamic_filter;
    reproj_cfg.dynamic_min_static_ratio =
        std::clamp(cfg_.reproj_dynamic_min_static_ratio, 0.0, 1.0);
    reproj_cfg.dedup_log_odds_per_scan = true;
    reproj_cfg.use_tsdf_matching = false;
    if (cfg_.reproj_max_free_ray_range > 0.0) {
      reproj_cfg.max_free_ray_range = cfg_.reproj_max_free_ray_range;
    }
    if (cfg_.reproj_max_hit_range > 0.0) {
      reproj_cfg.max_ray_range = std::min(reproj_cfg.max_ray_range, cfg_.reproj_max_hit_range);
    }
    reproj_cfg.hit_prob = std::max(reproj_cfg.hit_prob, 0.68);
    reproj_cfg.miss_prob = std::max(reproj_cfg.miss_prob, 0.42);
    reproj_cfg.occ_thresh =
        std::max(reproj_cfg.occ_thresh, std::clamp(cfg_.reproj_occ_thresh, 0.50, 0.99));
    if (keyframes_.size() >= 10u && cfg_.reproj_min_occ_hits > 1) {
      reproj_cfg.min_occ_hits = std::max(reproj_cfg.min_occ_hits, cfg_.reproj_min_occ_hits);
    }
    ScanFilterConfig reproj_filter;
    reproj_filter.max_grazing_angle_deg = cfg_.reproj_grazing_angle_deg;
    const bool use_grazing =
        (cfg_.reproj_grazing_angle_deg > 10.0 && cfg_.reproj_grazing_angle_deg < 89.5);
    SubmapGrid global_grid(-1, Pose2{}, reproj_cfg);
    double min_wx = std::numeric_limits<double>::infinity();
    double min_wy = std::numeric_limits<double>::infinity();
    double max_wx = -std::numeric_limits<double>::infinity();
    double max_wy = -std::numeric_limits<double>::infinity();
    bool any_valid_ray = false;
    const double max_r2 = reproj_cfg.max_ray_range * reproj_cfg.max_ray_range;
    for (const auto& kf : keyframes_) {
      const Pose2 p = graph_.nodePose(kf.id);
      const double c = std::cos(p.theta);
      const double s = std::sin(p.theta);
      const std::size_t n_pts = kf.scan.pointCount();
      bool kf_has_ray = false;
      for (std::size_t i = 0; i < n_pts; ++i) {
        const double lx = kf.scan.use_float_fallback
                              ? static_cast<double>(kf.scan.xy_f32[2u * i])
                              : static_cast<double>(kf.scan.xy_mm[2u * i]) * 1e-3;
        const double ly = kf.scan.use_float_fallback
                              ? static_cast<double>(kf.scan.xy_f32[2u * i + 1u])
                              : static_cast<double>(kf.scan.xy_mm[2u * i + 1u]) * 1e-3;
        if (!std::isfinite(lx) || !std::isfinite(ly)) {
          continue;
        }
        const double r2 = lx * lx + ly * ly;
        if (r2 < 1e-4 || r2 > max_r2) {
          continue;
        }
        const double wx = p.x + c * lx - s * ly;
        const double wy = p.y + s * lx + c * ly;
        min_wx = std::min(min_wx, wx);
        min_wy = std::min(min_wy, wy);
        max_wx = std::max(max_wx, wx);
        max_wy = std::max(max_wy, wy);
        kf_has_ray = true;
      }
      if (kf_has_ray) {
        min_wx = std::min(min_wx, p.x);
        min_wy = std::min(min_wy, p.y);
        max_wx = std::max(max_wx, p.x);
        max_wy = std::max(max_wy, p.y);
        any_valid_ray = true;
      }
    }
    if (any_valid_ray) {
      global_grid.reserveBounds(min_wx, min_wy, max_wx, max_wy);
    }
    for (const auto& kf : keyframes_) {
      const Scan kf_scan = kf.scan.toScan();
      const Scan filtered = (use_grazing && kf_scan.points.size() >= 32u)
                                ? filter_scan(kf_scan, reproj_filter)
                                : kf_scan;
      global_grid.insertScan(graph_.nodePose(kf.id), filtered);
    }
    OccupancyGrid grid = global_grid.toOccupancyGrid();
    if (cfg_.reproj_thin_walls) {
      thinOccupiedWallsZhangSuen(grid);
    }
    return grid;
  }
  return buildGlobalMapFromSnapshot(captureGlobalMapSnapshot());
}

double MapperCore::alignToDominantWallAxis() {
  if (keyframes_.empty() || graph_.numNodes() == 0u) {
    return 0.0;
  }
  constexpr int kBins = 180;
  constexpr double kHalfPi = 0.5 * kPi;
  constexpr double kQuarterPi = 0.25 * kPi;
  std::array<double, kBins> hist{};
  hist.fill(0.0);
  int total_chords = 0;
  const std::size_t kf_step = std::max<std::size_t>(1u, keyframes_.size() / 200u);
  for (std::size_t ki = 0; ki < keyframes_.size(); ki += kf_step) {
    const auto& kf = keyframes_[ki];
    const Scan kf_scan = kf.scan.toScan();
    const std::size_t n = kf_scan.points.size();
    if (n < 16u) {
      continue;
    }
    const Pose2 p = graph_.nodePose(kf.id);
    const double c = std::cos(p.theta);
    const double s = std::sin(p.theta);
    const std::size_t stride = std::max<std::size_t>(1u, n / 180u);
    for (std::size_t i = 0; i + stride < n; i += stride) {
      const Vec2& a = kf_scan.points[i];
      const Vec2& b = kf_scan.points[i + stride];
      const double dxb = b.x() - a.x();
      const double dyb = b.y() - a.y();
      const double len = std::hypot(dxb, dyb);
      if (len < 0.10 || len > 0.80) {
        continue;
      }
      const double wx = c * dxb - s * dyb;
      const double wy = s * dxb + c * dyb;
      double ang = std::atan2(wy, wx);
      ang = std::fmod(ang + 2.0 * kPi, kHalfPi);
      if (ang >= kQuarterPi) {
        ang -= kHalfPi;
      }
      int bin = static_cast<int>(std::floor((ang + kQuarterPi) / kHalfPi * kBins));
      bin = std::clamp(bin, 0, kBins - 1);
      hist[static_cast<std::size_t>(bin)] += len;
      ++total_chords;
    }
  }
  if (total_chords < 64) {
    return 0.0;
  }
  std::array<double, kBins> smooth{};
  double sum = 0.0;
  int best_bin = 0;
  double best_val = -1.0;
  for (int i = 0; i < kBins; ++i) {
    const auto at = [&](int idx) { return hist[static_cast<std::size_t>((idx + kBins) % kBins)]; };
    const double v =
        (at(i - 2) + 4.0 * at(i - 1) + 6.0 * at(i) + 4.0 * at(i + 1) + at(i + 2)) / 16.0;
    smooth[static_cast<std::size_t>(i)] = v;
    sum += v;
    if (v > best_val) {
      best_val = v;
      best_bin = i;
    }
  }
  const double mean_val = sum / static_cast<double>(kBins);
  if (mean_val <= 1e-9 || (best_val / mean_val) < 2.0) {
    return 0.0;
  }
  const double y0 = smooth[static_cast<std::size_t>((best_bin - 1 + kBins) % kBins)];
  const double y1 = smooth[static_cast<std::size_t>(best_bin)];
  const double y2 = smooth[static_cast<std::size_t>((best_bin + 1) % kBins)];
  const double denom = (y0 - 2.0 * y1 + y2);
  const double delta =
      (std::abs(denom) > 1e-9) ? std::clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5) : 0.0;
  const double dom_ang =
      ((static_cast<double>(best_bin) + 0.5 + delta) / static_cast<double>(kBins)) * kHalfPi -
      kQuarterPi;
  const double rot_rad = -dom_ang;
  if (std::abs(rot_rad) < 0.0035) {
    return 0.0;
  }
  const Pose2 rot(0.0, 0.0, rot_rad);
  for (std::size_t i = 0; i < graph_.numNodes(); ++i) {
    const int nid = static_cast<int>(i);
    graph_.setNodePose(nid, rot * graph_.nodePose(nid));
  }
  invalidateLoopGraphSync();
  current_pose_ = rot * current_pose_;
  last_kf_pose_ = rot * last_kf_pose_;
  local_smoother_.rebaseFromGraph(graph_);
  online_calib_.break_continuity();
  rebuildSubmapSpatialHash();
  ++map_version_;
  return rot_rad;
}

bool MapperCore::saveMapYaml(const std::string& base_path, std::string& err,
                             bool force_auto_align) {
  optimizeGraph();
  if (cfg_.enable_map_auto_align || force_auto_align) {
    (void)alignToDominantWallAxis();
  }
  const OccupancyGrid grid = buildGlobalMap(cfg_.final_map_reproject);
  if (grid.width <= 0 || grid.height <= 0) {
    err = "MapperCore::saveMapYaml: empty global map";
    return false;
  }
  return save_map_yaml(grid, base_path, err);
}

OccupancyGrid MapperCore::buildRoiPatchMap(double min_x, double max_x, double min_y, double max_y,
                                           double resolution_m, double margin_m) const {
  const ScopedThreadName scoped_name("smap_patch");
  if (keyframes_.empty() || !std::isfinite(min_x) || !std::isfinite(max_x) ||
      !std::isfinite(min_y) || !std::isfinite(max_y) || max_x <= min_x || max_y <= min_y) {
    return OccupancyGrid{};
  }
  const double res = std::clamp(resolution_m, 0.01, 0.10);
  const double margin = std::max(0.0, margin_m);
  const double roi_x0 = min_x - margin;
  const double roi_x1 = max_x + margin;
  const double roi_y0 = min_y - margin;
  const double roi_y1 = max_y + margin;

  SubmapConfig pcfg = cfg_.submap;
  pcfg.resolution = res;
  pcfg.use_tsdf_matching = false;
  pcfg.use_intensity_layer = false;
  const double reach = std::max(2.0, std::min(pcfg.max_ray_range, 16.0));
  SubmapGrid fine_sm(-2, Pose2{}, pcfg);
  int inserted = 0;
  for (const auto& kf : keyframes_) {
    const Pose2 p = graph_.nodePose(kf.id);
    if (p.x < roi_x0 - reach || p.x > roi_x1 + reach || p.y < roi_y0 - reach ||
        p.y > roi_y1 + reach) {
      continue;
    }
    fine_sm.insertScan(p, kf.scan.toScan());
    ++inserted;
  }
  if (inserted == 0 || fine_sm.empty()) {
    return OccupancyGrid{};
  }

  const OccupancyGrid full = fine_sm.toOccupancyGrid();
  if (full.width <= 0 || full.height <= 0) {
    return OccupancyGrid{};
  }
  const int ix0 = std::clamp(
      static_cast<int>(std::floor((roi_x0 - full.origin_x) / full.resolution)), 0, full.width - 1);
  const int ix1 = std::clamp(
      static_cast<int>(std::ceil((roi_x1 - full.origin_x) / full.resolution)), ix0 + 1, full.width);
  const int iy0 = std::clamp(
      static_cast<int>(std::floor((roi_y0 - full.origin_y) / full.resolution)), 0, full.height - 1);
  const int iy1 =
      std::clamp(static_cast<int>(std::ceil((roi_y1 - full.origin_y) / full.resolution)), iy0 + 1,
                 full.height);

  OccupancyGrid patch;
  patch.resolution = full.resolution;
  patch.width = ix1 - ix0;
  patch.height = iy1 - iy0;
  patch.origin_x = full.origin_x + static_cast<double>(ix0) * full.resolution;
  patch.origin_y = full.origin_y + static_cast<double>(iy0) * full.resolution;
  patch.cells.assign(static_cast<std::size_t>(patch.width) * static_cast<std::size_t>(patch.height),
                     -1);
  for (int y = 0; y < patch.height; ++y) {
    const int sy = iy0 + y;
    for (int x = 0; x < patch.width; ++x) {
      const int sx = ix0 + x;
      patch.cells[static_cast<std::size_t>(y) * static_cast<std::size_t>(patch.width) +
                  static_cast<std::size_t>(x)] =
          full.cells[static_cast<std::size_t>(sy) * static_cast<std::size_t>(full.width) +
                     static_cast<std::size_t>(sx)];
    }
  }
  return patch;
}

bool MapperCore::saveRoiPatchMapYaml(const std::string& base_path, double min_x, double max_x,
                                     double min_y, double max_y, double resolution_m,
                                     std::string& err, double margin_m) {
  optimizeGraph();
  const OccupancyGrid patch = buildRoiPatchMap(min_x, max_x, min_y, max_y, resolution_m, margin_m);
  if (patch.width <= 0 || patch.height <= 0) {
    err = "MapperCore::saveRoiPatchMapYaml: empty ROI patch map";
    return false;
  }
  return save_map_yaml(patch, base_path, err);
}

}  // namespace sloc
