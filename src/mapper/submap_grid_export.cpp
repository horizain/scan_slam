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

#include "scan_slam/mapper/submap_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "scan_slam/common/thread_utils.hpp"

namespace sloc
{

std::array<float, 25> SubmapGrid::computeBevDescriptor(const Vec2 & center_world) const
{
  std::array<float, 25> desc{};
  desc.fill(0.0f);
  if (empty() || prob_u8_.empty()) {
    return desc;
  }
  constexpr double kMaxR = 16.0;
  constexpr int kRings = 16;
  constexpr int kSectors = 36;
  std::array<float, kRings> ring_hist{};
  ring_hist.fill(0.0f);
  std::array<float, kSectors> sector_sum{};
  std::array<int, kSectors> sector_cnt{};
  sector_sum.fill(0.0f);
  sector_cnt.fill(0);

  const std::uint8_t occ_u8 = static_cast<std::uint8_t>(
    std::clamp(std::lround(cfg_.occ_thresh * 254.0), 1L, 254L));
  const double res = cfg_.resolution;
  const int stride = std::max(1, static_cast<int>(std::lround(0.05 / res)));
  int occ_count = 0;

  for (int iy = 0; iy < height_; iy += stride) {
    const double wy = origin_y_ + (static_cast<double>(iy) + 0.5) * res;
    const double dy = wy - center_world.y();
    if (std::abs(dy) >= kMaxR) {
      continue;
    }
    const std::size_t row = static_cast<std::size_t>(iy) * width_;
    for (int ix = 0; ix < width_; ix += stride) {
      const std::uint8_t v = prob_u8_[row + static_cast<std::size_t>(ix)];
      if (v == 255u || v < occ_u8) {
        continue;
      }
      const double wx = origin_x_ + (static_cast<double>(ix) + 0.5) * res;
      const double dx = wx - center_world.x();
      const double r = std::hypot(dx, dy);
      if (r < 0.05 || r >= kMaxR) {
        continue;
      }
      const int rb = std::clamp(static_cast<int>(r), 0, kRings - 1);
      ring_hist[static_cast<std::size_t>(rb)] += 1.0f;

      double ang = std::atan2(dy, dx);
      if (ang < 0.0) {
        ang += 2.0 * kPi;
      }
      const int sb = std::clamp(
        static_cast<int>(ang * (static_cast<double>(kSectors) / (2.0 * kPi))),
        0, kSectors - 1);
      sector_sum[static_cast<std::size_t>(sb)] += static_cast<float>(r / kMaxR);
      sector_cnt[static_cast<std::size_t>(sb)] += 1;
      ++occ_count;
    }
  }
  if (occ_count < 16) {
    return desc;
  }

  const float inv_n = 1.0f / static_cast<float>(occ_count);
  for (int i = 0; i < kRings; ++i) {
    desc[static_cast<std::size_t>(i)] = ring_hist[static_cast<std::size_t>(i)] * inv_n;
  }
  std::array<double, kSectors> sector_r{};
  for (int m = 0; m < kSectors; ++m) {
    sector_r[static_cast<std::size_t>(m)] = (sector_cnt[static_cast<std::size_t>(m)] > 0) ?
      (static_cast<double>(sector_sum[static_cast<std::size_t>(m)]) /
      static_cast<double>(sector_cnt[static_cast<std::size_t>(m)])) : 0.0;
  }
  constexpr double kTwoPiOverM = 2.0 * kPi / static_cast<double>(kSectors);
  for (int k = 0; k < 9; ++k) {
    double re = 0.0;
    double im = 0.0;
    for (int m = 0; m < kSectors; ++m) {
      const double phi = kTwoPiOverM * static_cast<double>(k * m);
      re += sector_r[static_cast<std::size_t>(m)] * std::cos(phi);
      im -= sector_r[static_cast<std::size_t>(m)] * std::sin(phi);
    }
    desc[static_cast<std::size_t>(kRings + k)] =
      static_cast<float>(std::hypot(re, im) / static_cast<double>(kSectors));
  }
  double norm2 = 0.0;
  for (float v : desc) {
    norm2 += static_cast<double>(v) * static_cast<double>(v);
  }
  if (norm2 > 1e-12) {
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
    for (float & v : desc) {
      v *= inv_norm;
    }
  }
  return desc;
}

Vec2 SubmapGrid::centerWorld() const
{
  if (empty()) {
    return anchor_pose_.trans();
  }
  return Vec2(
    origin_x_ + 0.5 * width_ * cfg_.resolution,
    origin_y_ + 0.5 * height_ * cfg_.resolution);
}

OccupancyGrid SubmapGrid::toOccupancyGrid() const
{
  OccupancyGrid grid;
  grid.width = width_;
  grid.height = height_;
  grid.resolution = cfg_.resolution;
  grid.origin_x = origin_x_;
  grid.origin_y = origin_y_;
  const std::size_t n = static_cast<std::size_t>(width_) * height_;
  grid.cells.assign(n, static_cast<std::int8_t>(-1));

  for (std::size_t i = 0; i < n; ++i) {
    const std::uint8_t v = prob_u8_[i];
    if (v == 255u) {
      continue;
    }
    const double p = compressed_ ?
      (static_cast<double>(v) * (1.0 / 254.0)) :
      logOddsToProb(log_odds_[i]);
    if (p >= cfg_.occ_thresh) {
      const bool enough_hits = (cfg_.min_occ_hits <= 1) || hit_count_.empty() ||
        (static_cast<int>(hit_count_[i]) >= cfg_.min_occ_hits);
      if (enough_hits) {
        grid.cells[i] = isDynamicGhostCell(i) ? 0 : 100;
      }
    } else if (p <= cfg_.free_thresh) {
      grid.cells[i] = 0;
    }
  }
  return grid;
}

OccupancyGrid SubmapGrid::toOccupancyGridForLoop(double target_res) const
{
  if (empty() || target_res <= cfg_.resolution * 1.15) {
    return toOccupancyGrid();
  }
  const int factor = std::max(1, static_cast<int>(std::lround(target_res / cfg_.resolution)));
  if (factor <= 1) {
    return toOccupancyGrid();
  }
  const OccupancyGrid fine = toOccupancyGrid();
  OccupancyGrid coarse;
  coarse.resolution = cfg_.resolution * static_cast<double>(factor);
  coarse.origin_x = fine.origin_x;
  coarse.origin_y = fine.origin_y;
  coarse.width = (fine.width + factor - 1) / factor;
  coarse.height = (fine.height + factor - 1) / factor;
  coarse.cells.assign(
    static_cast<std::size_t>(coarse.width) * coarse.height, static_cast<std::int8_t>(-1));

  for (int cy = 0; cy < coarse.height; ++cy) {
    for (int cx = 0; cx < coarse.width; ++cx) {
      bool any_occ = false;
      bool any_free = false;
      const int y0 = cy * factor;
      const int x0 = cx * factor;
      const int y1 = std::min(fine.height, y0 + factor);
      const int x1 = std::min(fine.width, x0 + factor);
      for (int y = y0; y < y1 && !any_occ; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * fine.width;
        for (int x = x0; x < x1; ++x) {
          const std::int8_t c = fine.cells[row + static_cast<std::size_t>(x)];
          if (c == 100) {
            any_occ = true;
            break;
          } else if (c == 0) {
            any_free = true;
          }
        }
      }
      std::int8_t val = -1;
      if (any_occ) {
        val = 100;
      } else if (any_free) {
        val = 0;
      }
      coarse.cells[static_cast<std::size_t>(cy) * coarse.width + cx] = val;
    }
  }
  return coarse;
}

void SubmapGrid::compressOnFreeze()
{
  finished_ = true;
  if (compressed_) {
    return;
  }
  compressed_ = true;
  if (!tsdf_.empty() && tsdf_.size() == tsdf_w_.size() && tsdf_trunc_ > 1e-6f) {
    tsdf_i8_.assign(tsdf_.size(), static_cast<std::int8_t>(-128));
    const float inv_tau = 127.0f / tsdf_trunc_;
    for (std::size_t i = 0; i < tsdf_.size(); ++i) {
      if (tsdf_w_[i] > 0.0f) {
        const int q = static_cast<int>(std::lround(tsdf_[i] * inv_tau));
        tsdf_i8_[i] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
      }
    }
  }
  if (cfg_.enable_dynamic_filter && !hit_count_.empty()) {
    const std::uint8_t free_u8 = static_cast<std::uint8_t>(
      std::clamp(std::lround(cfg_.min_prob * 254.0), 0L, 254L));
    const std::size_t n_cells = prob_u8_.size();
    for (std::size_t i = 0; i < n_cells; ++i) {
      if (prob_u8_[i] != 255u && isDynamicGhostCell(i)) {
        const double p = static_cast<double>(prob_u8_[i]) * (1.0 / 254.0);
        if (p >= cfg_.occ_thresh) {
          prob_u8_[i] = free_u8;
        }
      }
    }
  }
  std::vector<float>().swap(log_odds_);
  std::vector<std::uint8_t>().swap(observed_);
  std::vector<std::uint8_t>().swap(hit_count_);
  std::vector<std::uint8_t>().swap(miss_count_);
  std::vector<std::uint8_t>().swap(hit_streak_);
  std::vector<std::uint16_t>().swap(hit_scan_stamp_);
  std::vector<std::uint16_t>().swap(miss_scan_stamp_);
  std::vector<float>().swap(tsdf_);
  std::vector<float>().swap(tsdf_w_);
}

std::shared_ptr<SubmapGrid> SubmapGrid::createCompressedCopy() const
{
  auto copy = std::make_shared<SubmapGrid>(id_, anchor_pose_, cfg_);
  copy->l_hit_ = l_hit_;
  copy->l_miss_ = l_miss_;
  copy->l_min_ = l_min_;
  copy->l_max_ = l_max_;
  copy->tsdf_trunc_ = tsdf_trunc_;
  copy->width_ = width_;
  copy->height_ = height_;
  copy->origin_x_ = origin_x_;
  copy->origin_y_ = origin_y_;
  copy->num_inserts_ = num_inserts_;
  copy->dynamic_points_filtered_ = dynamic_points_filtered_;
  copy->finished_ = true;
  copy->compressed_ = true;
  copy->prob_u8_ = prob_u8_;

  if (!tsdf_i8_.empty()) {
    copy->tsdf_i8_ = tsdf_i8_;
  } else if (!tsdf_.empty() && tsdf_.size() == tsdf_w_.size() && tsdf_trunc_ > 1e-6f) {
    copy->tsdf_i8_.assign(tsdf_.size(), static_cast<std::int8_t>(-128));
    const float inv_tau = 127.0f / tsdf_trunc_;
    for (std::size_t i = 0; i < tsdf_.size(); ++i) {
      if (tsdf_w_[i] > 0.0f) {
        const int q = static_cast<int>(std::lround(tsdf_[i] * inv_tau));
        copy->tsdf_i8_[i] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
      }
    }
  }

  if (!compressed_ && cfg_.enable_dynamic_filter && !hit_count_.empty()) {
    const std::uint8_t free_u8 = static_cast<std::uint8_t>(
      std::clamp(std::lround(cfg_.min_prob * 254.0), 0L, 254L));
    const std::size_t n_cells = copy->prob_u8_.size();
    for (std::size_t i = 0; i < n_cells; ++i) {
      if (copy->prob_u8_[i] != 255u && isDynamicGhostCell(i)) {
        const double p = static_cast<double>(copy->prob_u8_[i]) * (1.0 / 254.0);
        if (p >= cfg_.occ_thresh) {
          copy->prob_u8_[i] = free_u8;
        }
      }
    }
  }

  if (cfg_.use_intensity_layer) {
    copy->intensity_layer_ = intensity_layer_;
  }
  return copy;
}

std::shared_ptr<SubmapGrid> SubmapGrid::mergeWorldGridAndCompress(
  const Pose2 & sm_to_world,
  const SubmapGrid & world_grid,
  double blend_alpha,
  bool * changed_out,
  const LifelongMergeOptions & opt,
  bool * guard_tripped_out) const
{
  if (changed_out != nullptr) {
    *changed_out = false;
  }
  if (guard_tripped_out != nullptr) {
    *guard_tripped_out = false;
  }
  auto copy = createCompressedCopy();
  if (!copy || copy->empty() || world_grid.empty()) {
    return copy;
  }
  const double alpha = std::clamp(blend_alpha, 0.05, 1.0);
  const double res = cfg_.resolution;
  const double w_inv_res = 1.0 / world_grid.resolution();
  const auto & w_p8 = world_grid.quantizedProbData();
  if (w_p8.empty()) {
    return copy;
  }
  const int w_w = world_grid.width();
  const int w_h = world_grid.height();
  const double w_ox = world_grid.originX();
  const double w_oy = world_grid.originY();
  const double cs = std::cos(sm_to_world.theta);
  const double sn = std::sin(sm_to_world.theta);
  const float tau = copy->tsdf_trunc_;
  const bool has_w_tsdf = !world_grid.quantizedTsdfData().empty();
  if (copy->tsdf_i8_.empty() && has_w_tsdf) {
    copy->tsdf_i8_.assign(copy->prob_u8_.size(), static_cast<std::int8_t>(-128));
  }

  bool any_changed = false;
  std::size_t overlap_known = 0u;
  std::size_t sig_changed = 0u;
  for (int cy = 0; cy < copy->height_; ++cy) {
    const double ly = copy->origin_y_ + (static_cast<double>(cy) + 0.5) * res;
    for (int cx = 0; cx < copy->width_; ++cx) {
      const double lx = copy->origin_x_ + (static_cast<double>(cx) + 0.5) * res;
      const double wx = sm_to_world.x + cs * lx - sn * ly;
      const double wy = sm_to_world.y + sn * lx + cs * ly;
      const int wcx = static_cast<int>(std::floor((wx - w_ox) * w_inv_res));
      const int wcy = static_cast<int>(std::floor((wy - w_oy) * w_inv_res));
      if (static_cast<unsigned>(wcx) >= static_cast<unsigned>(w_w) ||
        static_cast<unsigned>(wcy) >= static_cast<unsigned>(w_h))
      {
        continue;
      }
      const std::uint8_t wu = w_p8[static_cast<std::size_t>(wcy) * w_w + wcx];
      if (wu == 255u) {
        continue;
      }
      const std::size_t idx = static_cast<std::size_t>(cy) * copy->width_ + cx;
      const std::uint8_t ou = copy->prob_u8_[idx];
      const double wp = static_cast<double>(wu) * (1.0 / 254.0);
      const double op = (ou == 255u) ? wp : (static_cast<double>(ou) * (1.0 / 254.0));
      double np = (ou == 255u) ? wp : ((1.0 - alpha) * op + alpha * wp);
      // 静态硬锚点保护：原始高置信结构墙体/立柱禁止单次会话大幅擦除
      const bool wall_protected =
        (ou != 255u && op >= opt.static_wall_protect_prob && wp < cfg_.free_thresh);
      if (wall_protected) {
        const double max_drop = std::clamp(opt.static_wall_max_drop, 0.0, 1.0);
        np = std::max(np, op - max_drop);
      }
      if (ou != 255u) {
        ++overlap_known;
        if (std::abs(wp - op) >= opt.significant_prob_delta) {
          ++sig_changed;
        }
      }
      const std::uint8_t nu = static_cast<std::uint8_t>(
        std::clamp(std::lround(np * 254.0), 0L, 254L));
      if (nu != ou) {
        copy->prob_u8_[idx] = nu;
        any_changed = true;
      }
      if (!copy->tsdf_i8_.empty() && has_w_tsdf && tau > 1e-6f && !wall_protected) {
        double wd = 0.0;
        if (world_grid.tsdfAtWorld(wx, wy, wd, nullptr)) {
          const std::int8_t old_q = copy->tsdf_i8_[idx];
          double nd = wd;
          if (old_q != static_cast<std::int8_t>(-128)) {
            const double od = (static_cast<double>(old_q) / 127.0) * static_cast<double>(tau);
            nd = (1.0 - alpha) * od + alpha * wd;
          }
          const int q = static_cast<int>(std::lround((nd * 127.0) / static_cast<double>(tau)));
          copy->tsdf_i8_[idx] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
        } else if (nu != ou && np < cfg_.free_thresh) {
          // 已被扫空的旧障碍清除过期 TSDF，避免残留零距离误导后续定位
          copy->tsdf_i8_[idx] = static_cast<std::int8_t>(-128);
        }
      }
    }
  }
  // 漂移/大面积异常改写熔断：变化占比超阈值时拒绝本次融合，保留原始先验子图
  if (opt.max_changed_ratio > 0.0 &&
    overlap_known >= opt.min_overlap_cells_for_guard &&
    (static_cast<double>(sig_changed) / static_cast<double>(overlap_known)) >
    opt.max_changed_ratio)
  {
    if (guard_tripped_out != nullptr) {
      *guard_tripped_out = true;
    }
    return createCompressedCopy();
  }
  if (changed_out != nullptr) {
    *changed_out = any_changed;
  }
  return copy;
}

std::shared_ptr<MapField> SubmapGrid::freezeToMapField(
  double sigma_m, double target_res)
{
  const ScopedThreadName scoped_name("smap_mapbuild");
  compressOnFreeze();
  if (frozen_field_ && frozen_field_->valid()) {
    return frozen_field_;
  }
  auto grid_ptr = std::make_shared<OccupancyGrid>(
    (target_res > 0.0) ? toOccupancyGridForLoop(target_res) : toOccupancyGrid());
  auto field = std::make_shared<MapField>();
  // 闭环子图 MapField 仅需 5 层金字塔且无需 4B/格全局前缀和，单图常驻内存降 ~33%
  if (field->build(grid_ptr, sigma_m, 65, 25, 5, true, 0u, false)) {
    if (!tsdf_i8_.empty()) {
      field->applySubpixelTsdf(
        tsdf_i8_, width_, height_, cfg_.resolution, static_cast<double>(tsdf_trunc_));
    }
    frozen_field_ = field;
  }
  return frozen_field_;
}

}  // namespace sloc
