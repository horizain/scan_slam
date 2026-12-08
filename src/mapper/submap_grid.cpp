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

#include "scan_slam/mapper/submap_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <limits>

#include "scan_slam/common/thread_utils.hpp"

namespace sloc
{

float SubmapGrid::probToLogOdds(double p)
{
  const double clamped = std::clamp(p, 1e-4, 1.0 - 1e-4);
  return static_cast<float>(std::log(clamped / (1.0 - clamped)));
}

double SubmapGrid::logOddsToProb(float l)
{
  return 1.0 / (1.0 + std::exp(-static_cast<double>(l)));
}

SubmapGrid::SubmapGrid(int id, const Pose2 & anchor_pose, const SubmapConfig & cfg)
: id_(id), anchor_pose_(anchor_pose), cfg_(cfg)
{
  cfg_.resolution = std::max(1e-3, cfg_.resolution);
  l_hit_ = probToLogOdds(cfg_.hit_prob);
  l_miss_ = probToLogOdds(cfg_.miss_prob);
  l_min_ = probToLogOdds(cfg_.min_prob);
  l_max_ = probToLogOdds(cfg_.max_prob);
  tsdf_trunc_ = static_cast<float>(std::max(cfg_.tsdf_trunc_m, 3.0 * cfg_.resolution));
}

std::shared_ptr<SubmapGrid> SubmapGrid::fromCompressed(
  int id,
  const Pose2 & anchor_pose,
  const SubmapConfig & cfg,
  int width,
  int height,
  double origin_x,
  double origin_y,
  int num_inserts,
  std::vector<std::uint8_t> prob_u8,
  std::vector<std::int8_t> tsdf_i8,
  float tsdf_trunc_m)
{
  auto sm = std::make_shared<SubmapGrid>(id, anchor_pose, cfg);
  const std::size_t expected =
    (width > 0 && height > 0) ?
    static_cast<std::size_t>(width) * static_cast<std::size_t>(height) : 0u;
  if (expected == 0u || prob_u8.size() != expected) {
    return sm;
  }
  sm->width_ = width;
  sm->height_ = height;
  sm->origin_x_ = origin_x;
  sm->origin_y_ = origin_y;
  sm->num_inserts_ = std::max(0, num_inserts);
  sm->prob_u8_ = std::move(prob_u8);
  if (tsdf_i8.size() == expected) {
    sm->tsdf_i8_ = std::move(tsdf_i8);
  }
  if (tsdf_trunc_m > 1e-6f) {
    sm->tsdf_trunc_ = tsdf_trunc_m;
  }
  sm->finished_ = true;
  sm->compressed_ = true;
  return sm;
}

void SubmapGrid::reserveBounds(
  double min_wx, double min_wy, double max_wx, double max_wy)
{
  if (min_wx <= max_wx && min_wy <= max_wy) {
    ensureBounds(min_wx, min_wy, max_wx, max_wy);
  }
}

void SubmapGrid::ensureBounds(
  double min_wx, double min_wy, double max_wx, double max_wy)
{
  const double res = cfg_.resolution;
  const int pad = std::max(4, cfg_.padding_cells);

  if (empty()) {
    const int min_ix = static_cast<int>(std::floor(min_wx / res)) - pad;
    const int min_iy = static_cast<int>(std::floor(min_wy / res)) - pad;
    const int max_ix = static_cast<int>(std::floor(max_wx / res)) + pad;
    const int max_iy = static_cast<int>(std::floor(max_wy / res)) + pad;
    width_ = std::max(1, max_ix - min_ix + 1);
    height_ = std::max(1, max_iy - min_iy + 1);
    origin_x_ = static_cast<double>(min_ix) * res;
    origin_y_ = static_cast<double>(min_iy) * res;
    const std::size_t n = static_cast<std::size_t>(width_) * height_;
    log_odds_.assign(n, 0.0f);
    prob_u8_.assign(n, 255u);
    observed_.assign(n, 0);
    hit_count_.assign(n, 0u);
    hit_scan_stamp_.assign(n, 0u);
    miss_scan_stamp_.assign(n, 0u);
    if (cfg_.enable_dynamic_filter) {
      miss_count_.assign(n, 0u);
      hit_streak_.assign(n, 0u);
    }
    if (cfg_.use_tsdf_matching) {
      tsdf_.assign(n, tsdf_trunc_);
      tsdf_w_.assign(n, 0.0f);
    }
    return;
  }

  const int cur_min_ix = 0;
  const int cur_min_iy = 0;
  const int req_min_ix = static_cast<int>(std::floor((min_wx - origin_x_) / res));
  const int req_min_iy = static_cast<int>(std::floor((min_wy - origin_y_) / res));
  const int req_max_ix = static_cast<int>(std::floor((max_wx - origin_x_) / res));
  const int req_max_iy = static_cast<int>(std::floor((max_wy - origin_y_) / res));

  if (req_min_ix >= cur_min_ix && req_min_iy >= cur_min_iy &&
    req_max_ix < width_ && req_max_iy < height_)
  {
    return;
  }

  // 仅在越界方向按 >=64 格（约 3.2m@5cm）一次性余量扩容，大幅减少子图前几帧反复重排拷贝
  const int grow_pad = std::max(pad, 64);
  const int new_min_ix = (req_min_ix < 0) ? (req_min_ix - grow_pad) : 0;
  const int new_min_iy = (req_min_iy < 0) ? (req_min_iy - grow_pad) : 0;
  const int new_max_ix = (req_max_ix >= width_) ? (req_max_ix + grow_pad) : (width_ - 1);
  const int new_max_iy = (req_max_iy >= height_) ? (req_max_iy + grow_pad) : (height_ - 1);

  const int new_w = new_max_ix - new_min_ix + 1;
  const int new_h = new_max_iy - new_min_iy + 1;
  const int shift_x = -new_min_ix;
  const int shift_y = -new_min_iy;

  const std::size_t new_n = static_cast<std::size_t>(new_w) * new_h;
  std::vector<float> new_lo(new_n, 0.0f);
  std::vector<std::uint8_t> new_p8(new_n, 255u);
  std::vector<std::uint8_t> new_obs(new_n, 0);
  std::vector<std::uint8_t> new_hits(new_n, 0u);
  std::vector<std::uint16_t> new_hit_stamp(new_n, 0u);
  std::vector<std::uint16_t> new_miss_stamp(new_n, 0u);
  const bool has_dyn_counters = !miss_count_.empty();
  std::vector<std::uint8_t> new_misses;
  std::vector<std::uint8_t> new_streak;
  if (has_dyn_counters) {
    new_misses.assign(new_n, 0u);
    new_streak.assign(new_n, 0u);
  }
  const bool has_tsdf = (tsdf_.size() == log_odds_.size() && !tsdf_.empty());
  std::vector<float> new_tsdf;
  std::vector<float> new_tw;
  if (has_tsdf) {
    new_tsdf.assign(new_n, tsdf_trunc_);
    new_tw.assign(new_n, 0.0f);
  }

  for (int y = 0; y < height_; ++y) {
    const std::size_t old_row = static_cast<std::size_t>(y) * width_;
    const std::size_t dst_row =
      static_cast<std::size_t>(y + shift_y) * new_w + static_cast<std::size_t>(shift_x);
    std::copy_n(log_odds_.data() + old_row, width_, new_lo.data() + dst_row);
    std::copy_n(prob_u8_.data() + old_row, width_, new_p8.data() + dst_row);
    std::copy_n(observed_.data() + old_row, width_, new_obs.data() + dst_row);
    if (!hit_count_.empty()) {
      std::copy_n(hit_count_.data() + old_row, width_, new_hits.data() + dst_row);
      std::copy_n(hit_scan_stamp_.data() + old_row, width_, new_hit_stamp.data() + dst_row);
      std::copy_n(miss_scan_stamp_.data() + old_row, width_, new_miss_stamp.data() + dst_row);
    }
    if (has_dyn_counters) {
      std::copy_n(miss_count_.data() + old_row, width_, new_misses.data() + dst_row);
      std::copy_n(hit_streak_.data() + old_row, width_, new_streak.data() + dst_row);
    }
    if (has_tsdf) {
      std::copy_n(tsdf_.data() + old_row, width_, new_tsdf.data() + dst_row);
      std::copy_n(tsdf_w_.data() + old_row, width_, new_tw.data() + dst_row);
    }
  }

  origin_x_ += static_cast<double>(new_min_ix) * res;
  origin_y_ += static_cast<double>(new_min_iy) * res;
  width_ = new_w;
  height_ = new_h;
  log_odds_.swap(new_lo);
  prob_u8_.swap(new_p8);
  observed_.swap(new_obs);
  hit_count_.swap(new_hits);
  hit_scan_stamp_.swap(new_hit_stamp);
  miss_scan_stamp_.swap(new_miss_stamp);
  if (has_dyn_counters) {
    miss_count_.swap(new_misses);
    hit_streak_.swap(new_streak);
  }
  if (has_tsdf) {
    tsdf_.swap(new_tsdf);
    tsdf_w_.swap(new_tw);
  }
}

namespace
{
// 4 KiB L1 常驻查表：将 [-8, +8] log-odds 映射为 [0, 254] 量化概率，消除 updateCell 逐格 exp()
inline std::uint8_t logOddsToProbU8Fast(float lo)
{
  static const std::array<std::uint8_t, 4096> kLut = []() {
      std::array<std::uint8_t, 4096> t{};
      for (int i = 0; i < 4096; ++i) {
        const double x = -8.0 + (16.0 * static_cast<double>(i)) / 4095.0;
        const double p = 1.0 / (1.0 + std::exp(-x));
        t[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(
          std::clamp(std::lround(p * 254.0), 0L, 254L));
      }
      return t;
    }();
  const float clamped = std::clamp(lo, -8.0f, 8.0f);
  const int lut_idx = static_cast<int>((clamped + 8.0f) * (4095.0f / 16.0f) + 0.5f);
  return kLut[static_cast<std::size_t>(lut_idx)];
}
}  // namespace

void SubmapGrid::updateCell(
  int ix, int iy, float delta_l, bool count_obs, std::uint16_t scan_stamp)
{
  if (ix < 0 || iy < 0 || ix >= width_ || iy >= height_) {
    return;
  }
  const std::size_t idx = static_cast<std::size_t>(iy) * width_ + ix;
  const bool has_counters = !hit_count_.empty();
  const bool two_pass_mode = (cfg_.dedup_log_odds_per_scan || cfg_.max_free_ray_range > 0.0);
  if (two_pass_mode && delta_l < 0.0f && scan_stamp != 0u && has_counters) {
    // 同帧命中优先于穿透：禁止同帧掠射把刚命中的墙格涂白
    if (hit_scan_stamp_[idx] == scan_stamp) {
      return;
    }
    if (cfg_.dedup_log_odds_per_scan && miss_scan_stamp_[idx] == scan_stamp) {
      return;
    }
  }
  const float prev_lo = log_odds_[idx];
  const float lo = std::clamp(prev_lo + delta_l, l_min_, l_max_);
  if (lo != prev_lo || observed_[idx] == 0u) {
    log_odds_[idx] = lo;
    prob_u8_[idx] = logOddsToProbU8Fast(lo);
    observed_[idx] = 1;
  }
  if (count_obs && has_counters) {
    if (delta_l > 0.0f) {
      const bool first_hit_in_scan = (scan_stamp == 0u || hit_scan_stamp_[idx] != scan_stamp);
      if (first_hit_in_scan) {
        if (scan_stamp != 0u) {hit_scan_stamp_[idx] = scan_stamp;}
        if (hit_count_[idx] < 255u) {++hit_count_[idx];}
        if (!hit_streak_.empty() && hit_streak_[idx] < 255u) {++hit_streak_[idx];}
      }
    } else if (delta_l < 0.0f) {
      const bool first_miss_in_scan = (scan_stamp == 0u || miss_scan_stamp_[idx] != scan_stamp);
      if (first_miss_in_scan) {
        if (scan_stamp != 0u) {miss_scan_stamp_[idx] = scan_stamp;}
        if (!miss_count_.empty() && miss_count_[idx] < 255u) {++miss_count_[idx];}
        if (!hit_streak_.empty()) {hit_streak_[idx] = 0u;}
      }
    }
  }
  // 动态障碍擦除：自由空间射线穿透已有负/零 TSDF 障碍时，向 +tau 推回清除残影
  if (delta_l < 0.0f && !tsdf_.empty() && tsdf_w_[idx] > 0.0f && tsdf_[idx] < tsdf_trunc_) {
    const float w_old = tsdf_w_[idx];
    const float w_erase = 0.65f;
    const float w_new = std::min(w_old + w_erase, 30.0f);
    tsdf_[idx] = (tsdf_[idx] * w_old + tsdf_trunc_ * w_erase) / (w_old + w_erase);
    tsdf_w_[idx] = w_new;
  }
}


bool SubmapGrid::isDynamicGhostCell(std::size_t idx) const
{
  if (!cfg_.enable_dynamic_filter || hit_count_.empty() || idx >= hit_count_.size()) {
    return false;
  }
  const int hits = static_cast<int>(hit_count_[idx]);
  const int misses = static_cast<int>(miss_count_[idx]);
  if (misses < cfg_.dynamic_carve_miss_min) {
    return false;
  }
  const int total = hits + misses;
  if (total <= 0) {
    return false;
  }
  const double static_ratio = static_cast<double>(hits) / static_cast<double>(total);
  // 连续多帧稳定命中（如后发现的墙体/关门/泡沫墙）一律保护为静态障碍，禁止擦白
  if (!hit_streak_.empty() && cfg_.dynamic_recover_hit_streak > 0 &&
    static_cast<int>(hit_streak_[idx]) >= cfg_.dynamic_recover_hit_streak)
  {
    return false;
  }
  // 静态墙体有高命中且极少被穿透；反复被自由空间穿透且命中占比过低的视为动态残影
  if (hits >= 12 && static_ratio >= 0.20) {
    return false;
  }
  return static_ratio < cfg_.dynamic_min_static_ratio;
}

void SubmapGrid::updateTsdfCell(int ix, int iy, float sd_m, float weight)
{
  if (ix < 0 || iy < 0 || ix >= width_ || iy >= height_ || tsdf_.empty()) {
    return;
  }
  const std::size_t idx = static_cast<std::size_t>(iy) * width_ + ix;
  const float clamped = std::clamp(sd_m, -tsdf_trunc_, tsdf_trunc_);
  const float w_old = tsdf_w_[idx];
  if (w_old <= 0.0f) {
    tsdf_[idx] = clamped;
    tsdf_w_[idx] = weight;
  } else {
    const float denom = w_old + weight;
    tsdf_[idx] = (tsdf_[idx] * w_old + clamped * weight) / denom;
    tsdf_w_[idx] = std::min(denom, 30.0f);
  }
}

void SubmapGrid::updateRayTsdf(double ox, double oy, double hx, double hy)
{
  if (tsdf_.empty()) {
    return;
  }
  const double dx = hx - ox;
  const double dy = hy - oy;
  const double r = std::hypot(dx, dy);
  if (r < 1e-3) {
    return;
  }
  const double ux = dx / r;
  const double uy = dy / r;
  const double res = cfg_.resolution;
  const double inv_res = 1.0 / res;
  const double tau = static_cast<double>(tsdf_trunc_);
  const double t_start = std::max(0.0, r - tau);
  const double t_end = r + tau;
  const double step = 0.5 * res;

  int last_ix = std::numeric_limits<int>::min();
  int last_iy = std::numeric_limits<int>::min();
  for (double t = t_start; t <= t_end + 1e-9; t += step) {
    const double px = ox + ux * t;
    const double py = oy + uy * t;
    const int ix = static_cast<int>(std::floor((px - origin_x_) * inv_res));
    const int iy = static_cast<int>(std::floor((py - origin_y_) * inv_res));
    if (ix == last_ix && iy == last_iy) {
      continue;
    }
    last_ix = ix;
    last_iy = iy;
    const double cx = origin_x_ + (static_cast<double>(ix) + 0.5) * res;
    const double cy = origin_y_ + (static_cast<double>(iy) + 0.5) * res;
    const double proj = (cx - ox) * ux + (cy - oy) * uy;
    const float sd = static_cast<float>(r - proj);
    // 墙前与墙面保持满权 1.0，墙后薄带略降权以减轻薄隔断双面串扰
    const float w = (sd >= -0.5f * static_cast<float>(res)) ? 1.0f : 0.5f;
    updateTsdfCell(ix, iy, sd, w);
  }
}

void SubmapGrid::traceRay(int x0, int y0, int x1, int y1, std::uint16_t scan_stamp)
{
  int dx = std::abs(x1 - x0);
  int dy = std::abs(y1 - y0);
  const int sx = (x0 < x1) ? 1 : -1;
  const int sy = (y0 < y1) ? 1 : -1;
  int err = dx - dy;

  int x = x0;
  int y = y0;
  while (x != x1 || y != y1) {
    updateCell(x, y, l_miss_, true, scan_stamp);
    const int e2 = 2 * err;
    if (e2 > -dy) {
      err -= dy;
      x += sx;
    }
    if (e2 < dx) {
      err += dx;
      y += sy;
    }
  }
}

void SubmapGrid::insertScan(const Pose2 & pose_in_world, const Scan & scan)
{
  if (scan.points.empty()) {
    return;
  }
  const double c = std::cos(pose_in_world.theta);
  const double s = std::sin(pose_in_world.theta);
  const bool has_origins = (scan.origins.size() == scan.points.size());

  double min_x = pose_in_world.x;
  double max_x = pose_in_world.x;
  double min_y = pose_in_world.y;
  double max_y = pose_in_world.y;

  struct RayWorld
  {
    double ox, oy, hx, hy, range;
  };
  std::vector<RayWorld> rays;
  rays.reserve(scan.points.size());

  const double max_r2 = cfg_.max_ray_range * cfg_.max_ray_range;
  for (std::size_t i = 0; i < scan.points.size(); ++i) {
    const Vec2 & pt = scan.points[i];
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    const double ox_b = has_origins ? scan.origins[i].x() : 0.0;
    const double oy_b = has_origins ? scan.origins[i].y() : 0.0;
    const double dx_b = pt.x() - ox_b;
    const double dy_b = pt.y() - oy_b;
    const double r2 = dx_b * dx_b + dy_b * dy_b;
    if (r2 < 1e-4 || r2 > max_r2) {
      continue;
    }
    const double ox = pose_in_world.x + c * ox_b - s * oy_b;
    const double oy = pose_in_world.y + s * ox_b + c * oy_b;
    const double hx = pose_in_world.x + c * pt.x() - s * pt.y();
    const double hy = pose_in_world.y + s * pt.x() + c * pt.y();
    min_x = std::min({min_x, ox, hx});
    max_x = std::max({max_x, ox, hx});
    min_y = std::min({min_y, oy, hy});
    max_y = std::max({max_y, oy, hy});
    rays.push_back({ox, oy, hx, hy, std::sqrt(r2)});
  }

  if (rays.empty()) {
    return;
  }
  ensureBounds(min_x, min_y, max_x, max_y);

  const double inv_res = 1.0 / cfg_.resolution;
  const std::uint16_t cur_stamp = static_cast<std::uint16_t>((num_inserts_ % 65534) + 1);
  const bool two_pass_mode = (cfg_.dedup_log_odds_per_scan || cfg_.max_free_ray_range > 0.0);
  const double free_cap = (cfg_.max_free_ray_range > 0.0) ?
    std::min(cfg_.max_free_ray_range, cfg_.max_ray_range) : cfg_.max_ray_range;

  if (!two_pass_mode) {
    for (const auto & r : rays) {
      const int x0 = static_cast<int>(std::floor((r.ox - origin_x_) * inv_res));
      const int y0 = static_cast<int>(std::floor((r.oy - origin_y_) * inv_res));
      const int x1 = static_cast<int>(std::floor((r.hx - origin_x_) * inv_res));
      const int y1 = static_cast<int>(std::floor((r.hy - origin_y_) * inv_res));
      traceRay(x0, y0, x1, y1, cur_stamp);
      bool suppress_dynamic_hit = false;
      if (cfg_.enable_dynamic_filter && !hit_count_.empty() &&
        static_cast<unsigned>(x1) < static_cast<unsigned>(width_) &&
        static_cast<unsigned>(y1) < static_cast<unsigned>(height_))
      {
        const std::size_t end_idx = static_cast<std::size_t>(y1) * width_ + x1;
        const int misses = static_cast<int>(miss_count_[end_idx]);
        const int hits = static_cast<int>(hit_count_[end_idx]);
        const int next_streak = static_cast<int>(hit_streak_[end_idx]) +
          ((hit_scan_stamp_[end_idx] == cur_stamp) ? 0 : 1);
        const bool recovered_static = (cfg_.dynamic_recover_hit_streak > 0) &&
          (next_streak >= cfg_.dynamic_recover_hit_streak);
        if (!recovered_static &&
          misses >= cfg_.dynamic_free_miss_min &&
          observed_[end_idx] != 0u &&
          probabilityAtCell(x1, y1) < cfg_.free_thresh)
        {
          bool near_static_wall = false;
          for (int ny = std::max(0, y1 - 1);
            ny <= std::min(height_ - 1, y1 + 1) && !near_static_wall; ++ny)
          {
            for (int nx = std::max(0, x1 - 1); nx <= std::min(width_ - 1, x1 + 1); ++nx) {
              const std::size_t nidx = static_cast<std::size_t>(ny) * width_ + nx;
              if (observed_[nidx] != 0u && probabilityAtCell(nx, ny) >= cfg_.occ_thresh &&
                hit_count_[nidx] >= 4u)
              {
                near_static_wall = true;
                break;
              }
            }
          }
          if (!near_static_wall) {
            const double ratio = static_cast<double>(hits + 1) /
              static_cast<double>(hits + misses + 1);
            if (ratio < cfg_.dynamic_min_static_ratio) {
              suppress_dynamic_hit = true;
            }
          }
        }
      }
      if (suppress_dynamic_hit) {
        const float w = static_cast<float>(std::clamp(cfg_.dynamic_hit_weight, 0.0, 1.0));
        updateCell(x1, y1, l_hit_ * w, true, cur_stamp);
        ++dynamic_points_filtered_;
      } else {
        updateCell(x1, y1, l_hit_, true, cur_stamp);
        updateRayTsdf(r.ox, r.oy, r.hx, r.hy);
      }
    }
    if (cfg_.use_intensity_layer && scan.hasIntensities()) {
      intensity_layer_.ensureGrid(width_, height_, origin_x_, origin_y_, cfg_.resolution);
      intensity_layer_.insertScan(pose_in_world, scan);
    }
    ++num_inserts_;
    return;
  }

  // Pass 1：先写入全部障碍物命中（同帧按栅格去重）
  for (const auto & r : rays) {
    const int x1 = static_cast<int>(std::floor((r.hx - origin_x_) * inv_res));
    const int y1 = static_cast<int>(std::floor((r.hy - origin_y_) * inv_res));
    if (static_cast<unsigned>(x1) >= static_cast<unsigned>(width_) ||
      static_cast<unsigned>(y1) >= static_cast<unsigned>(height_))
    {
      continue;
    }
    const std::size_t end_idx = static_cast<std::size_t>(y1) * width_ + x1;
    if (cfg_.dedup_log_odds_per_scan &&
      !hit_scan_stamp_.empty() && hit_scan_stamp_[end_idx] == cur_stamp)
    {
      continue;
    }
    bool suppress_dynamic_hit = false;
    if (cfg_.enable_dynamic_filter && !hit_count_.empty()) {
      const int misses = static_cast<int>(miss_count_[end_idx]);
      const int hits = static_cast<int>(hit_count_[end_idx]);
      const int next_streak = static_cast<int>(hit_streak_[end_idx]) + 1;
      const bool recovered_static = (cfg_.dynamic_recover_hit_streak > 0) &&
        (next_streak >= cfg_.dynamic_recover_hit_streak);
      if (!recovered_static &&
        misses >= cfg_.dynamic_free_miss_min &&
        observed_[end_idx] != 0u &&
        probabilityAtCell(x1, y1) < cfg_.free_thresh)
      {
        // 3x3 静态墙邻域保护：若紧邻已有高置信度静态墙（如 2.5cm 轻微漂移墙面），绝不误抑制
        bool near_static_wall = false;
        for (int ny = std::max(0, y1 - 1); ny <= std::min(height_ - 1, y1 + 1) && !near_static_wall;
          ++ny)
        {
          for (int nx = std::max(0, x1 - 1); nx <= std::min(width_ - 1, x1 + 1); ++nx) {
            const std::size_t nidx = static_cast<std::size_t>(ny) * width_ + nx;
            if (observed_[nidx] != 0u && probabilityAtCell(nx, ny) >= cfg_.occ_thresh &&
              hit_count_[nidx] >= 4u)
            {
              near_static_wall = true;
              break;
            }
          }
        }
        if (!near_static_wall) {
          const double ratio = static_cast<double>(hits + 1) /
            static_cast<double>(hits + misses + 1);
          if (ratio < cfg_.dynamic_min_static_ratio) {
            suppress_dynamic_hit = true;
          }
        }
      }
    }
    if (suppress_dynamic_hit) {
      const float w = static_cast<float>(std::clamp(cfg_.dynamic_hit_weight, 0.0, 1.0));
      updateCell(x1, y1, l_hit_ * w, true, cur_stamp);
      ++dynamic_points_filtered_;
    } else {
      updateCell(x1, y1, l_hit_, true, cur_stamp);
    }
  }

  // Pass 2：自由空间涂白（截断至 max_free_ray_range 且自动跳过 Pass 1 同帧已命中栅格）
  for (const auto & r : rays) {
    const int x0 = static_cast<int>(std::floor((r.ox - origin_x_) * inv_res));
    const int y0 = static_cast<int>(std::floor((r.oy - origin_y_) * inv_res));
    double ex = r.hx;
    double ey = r.hy;
    if (r.range > free_cap && r.range > 1e-3) {
      const double scale = free_cap / r.range;
      ex = r.ox + (r.hx - r.ox) * scale;
      ey = r.oy + (r.hy - r.oy) * scale;
    }
    const int x1 = static_cast<int>(std::floor((ex - origin_x_) * inv_res));
    const int y1 = static_cast<int>(std::floor((ey - origin_y_) * inv_res));
    traceRay(x0, y0, x1, y1, cur_stamp);
  }

  // Pass 3：在自由空间涂白之后写入 2D 连续 TSDF，避免同帧自由空间射线误擦刚写入的墙前 TSDF 带宽
  if (!tsdf_.empty()) {
    for (const auto & r : rays) {
      const int x1 = static_cast<int>(std::floor((r.hx - origin_x_) * inv_res));
      const int y1 = static_cast<int>(std::floor((r.hy - origin_y_) * inv_res));
      if (static_cast<unsigned>(x1) < static_cast<unsigned>(width_) &&
        static_cast<unsigned>(y1) < static_cast<unsigned>(height_) &&
        probabilityAtCell(x1, y1) >= cfg_.free_thresh)
      {
        updateRayTsdf(r.ox, r.oy, r.hx, r.hy);
      }
    }
  }
  if (cfg_.use_intensity_layer && scan.hasIntensities()) {
    intensity_layer_.ensureGrid(width_, height_, origin_x_, origin_y_, cfg_.resolution);
    intensity_layer_.insertScan(pose_in_world, scan);
  }
  ++num_inserts_;
}

double SubmapGrid::computeKnownOverlapRatio(
  const Pose2 & pose_in_world, const Scan & scan) const
{
  if (empty() || scan.points.empty()) {
    return 0.0;
  }
  const double inv_res = 1.0 / cfg_.resolution;
  const double c = std::cos(pose_in_world.theta);
  const double s = std::sin(pose_in_world.theta);
  int known = 0;
  int valid = 0;
  for (const auto & pt : scan.points) {
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    ++valid;
    const double wx = pose_in_world.x + c * pt.x() - s * pt.y();
    const double wy = pose_in_world.y + s * pt.x() + c * pt.y();
    const int ix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
    const int iy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
    bool near_known = false;
    for (int dy = -2; dy <= 2 && !near_known; ++dy) {
      const int ny = iy + dy;
      if (static_cast<unsigned>(ny) >= static_cast<unsigned>(height_)) {
        continue;
      }
      const std::size_t row = static_cast<std::size_t>(ny) * static_cast<std::size_t>(width_);
      for (int dx = -2; dx <= 2; ++dx) {
        const int nx = ix + dx;
        if (static_cast<unsigned>(nx) < static_cast<unsigned>(width_) &&
          prob_u8_[row + static_cast<std::size_t>(nx)] != 255u)
        {
          near_known = true;
          break;
        }
      }
    }
    if (near_known) {
      ++known;
    }
  }
  return (valid > 0) ? (static_cast<double>(known) / static_cast<double>(valid)) : 0.0;
}

bool SubmapGrid::tsdfAtWorld(
  double wx, double wy, double & dist_m, Eigen::Vector2d * grad) const
{
  const bool use_f32 = !tsdf_.empty() && tsdf_.size() == tsdf_w_.size();
  const bool use_i8 = !use_f32 && !tsdf_i8_.empty();
  if ((!use_f32 && !use_i8) || width_ < 2 || height_ < 2) {
    return false;
  }
  const double inv_res = 1.0 / cfg_.resolution;
  const double gx = (wx - origin_x_) * inv_res - 0.5;
  const double gy = (wy - origin_y_) * inv_res - 0.5;
  const int ix = static_cast<int>(std::floor(gx));
  const int iy = static_cast<int>(std::floor(gy));
  if (ix < 0 || iy < 0 || ix + 1 >= width_ || iy + 1 >= height_) {
    return false;
  }
  const double fx = gx - ix;
  const double fy = gy - iy;
  const std::size_t stride = static_cast<std::size_t>(width_);
  const double i8_scale = static_cast<double>(tsdf_trunc_) / 127.0;

  if (cfg_.resolution >= 0.04 && ix >= 1 && iy >= 1 && ix + 2 < width_ && iy + 2 < height_) {
    double v[4][4];
    bool all_valid = true;
    for (int r = 0; r < 4 && all_valid; ++r) {
      const std::size_t row_off = static_cast<std::size_t>(iy - 1 + r) * stride +
        static_cast<std::size_t>(ix - 1);
      if (use_f32) {
        for (int c = 0; c < 4; ++c) {
          if (tsdf_w_[row_off + static_cast<std::size_t>(c)] <= 0.0f) {
            all_valid = false;
            break;
          }
          v[r][c] = static_cast<double>(tsdf_[row_off + static_cast<std::size_t>(c)]);
        }
      } else {
        for (int c = 0; c < 4; ++c) {
          const std::int8_t q = tsdf_i8_[row_off + static_cast<std::size_t>(c)];
          if (q == -128) {
            all_valid = false;
            break;
          }
          v[r][c] = static_cast<double>(q) * i8_scale;
        }
      }
    }
    if (all_valid) {
      auto cr_val = [](const double p[4], double t) {
          const double t2 = t * t;
          const double t3 = t2 * t;
          return 0.5 * (
            2.0 * p[1] + (-p[0] + p[2]) * t +
            (2.0 * p[0] - 5.0 * p[1] + 4.0 * p[2] - p[3]) * t2 +
            (-p[0] + 3.0 * p[1] - 3.0 * p[2] + p[3]) * t3);
        };
      auto cr_der = [](const double p[4], double t) {
          const double t2 = t * t;
          return 0.5 * (
            (-p[0] + p[2]) +
            2.0 * (2.0 * p[0] - 5.0 * p[1] + 4.0 * p[2] - p[3]) * t +
            3.0 * (-p[0] + 3.0 * p[1] - 3.0 * p[2] + p[3]) * t2);
        };
      double row_v[4];
      for (int r = 0; r < 4; ++r) {
        row_v[r] = cr_val(v[r], fx);
      }
      dist_m = cr_val(row_v, fy);
      if (grad) {
        double row_dx[4];
        for (int r = 0; r < 4; ++r) {
          row_dx[r] = cr_der(v[r], fx);
        }
        (*grad) << cr_val(row_dx, fy) * inv_res, cr_der(row_v, fy) * inv_res;
      }
      return true;
    }
  }
  const std::size_t i00 = static_cast<std::size_t>(iy) * stride + static_cast<std::size_t>(ix);
  const std::size_t i10 = i00 + 1u;
  const std::size_t i01 = i00 + stride;
  const std::size_t i11 = i01 + 1u;
  double d00 = 0.0, d10 = 0.0, d01 = 0.0, d11 = 0.0;
  if (use_f32) {
    if (tsdf_w_[i00] <= 0.0f || tsdf_w_[i10] <= 0.0f ||
      tsdf_w_[i01] <= 0.0f || tsdf_w_[i11] <= 0.0f)
    {
      return false;
    }
    d00 = static_cast<double>(tsdf_[i00]);
    d10 = static_cast<double>(tsdf_[i10]);
    d01 = static_cast<double>(tsdf_[i01]);
    d11 = static_cast<double>(tsdf_[i11]);
  } else {
    const std::int8_t q00 = tsdf_i8_[i00];
    const std::int8_t q10 = tsdf_i8_[i10];
    const std::int8_t q01 = tsdf_i8_[i01];
    const std::int8_t q11 = tsdf_i8_[i11];
    if (q00 == -128 || q10 == -128 || q01 == -128 || q11 == -128) {
      return false;
    }
    d00 = static_cast<double>(q00) * i8_scale;
    d10 = static_cast<double>(q10) * i8_scale;
    d01 = static_cast<double>(q01) * i8_scale;
    d11 = static_cast<double>(q11) * i8_scale;
  }
  dist_m = (1.0 - fx) * (1.0 - fy) * d00 + fx * (1.0 - fy) * d10 +
    (1.0 - fx) * fy * d01 + fx * fy * d11;
  if (grad) {
    (*grad) << ((1.0 - fy) * (d10 - d00) + fy * (d11 - d01)) * inv_res,
      ((1.0 - fx) * (d01 - d00) + fx * (d11 - d10)) * inv_res;
  }
  return true;
}

double SubmapGrid::probabilityAtCell(int ix, int iy) const
{
  if (ix < 0 || iy < 0 || ix >= width_ || iy >= height_) {
    return 0.5;
  }
  const std::size_t idx = static_cast<std::size_t>(iy) * width_ + ix;
  const std::uint8_t v = prob_u8_[idx];
  if (v == 255u) {
    return 0.5;
  }
  return static_cast<double>(v) * (1.0 / 254.0);
}

double SubmapGrid::probabilityAtWorld(
  double wx, double wy, Eigen::Vector2d * grad) const
{
  if (empty()) {
    if (grad) {
      grad->setZero();
    }
    return 0.5;
  }
  const double inv_res = 1.0 / cfg_.resolution;
  // 对齐栅格中心 (ix + 0.5) * res
  const double gx = (wx - origin_x_) * inv_res - 0.5;
  const double gy = (wy - origin_y_) * inv_res - 0.5;
  const int ix = static_cast<int>(std::floor(gx));
  const int iy = static_cast<int>(std::floor(gy));
  const double fx = gx - ix;
  const double fy = gy - iy;

  const double p00 = probabilityAtCell(ix, iy);
  const double p10 = probabilityAtCell(ix + 1, iy);
  const double p01 = probabilityAtCell(ix, iy + 1);
  const double p11 = probabilityAtCell(ix + 1, iy + 1);

  const double val =
    (1.0 - fx) * (1.0 - fy) * p00 +
    fx * (1.0 - fy) * p10 +
    (1.0 - fx) * fy * p01 +
    fx * fy * p11;

  if (grad) {
    const double dpx = ((1.0 - fy) * (p10 - p00) + fy * (p11 - p01)) * inv_res;
    const double dpy = ((1.0 - fx) * (p01 - p00) + fx * (p11 - p10)) * inv_res;
    (*grad) << dpx, dpy;
  }
  return val;
}

namespace
{

const std::array<std::uint8_t, 256> & submap_prob_lut()
{
  static const std::array<std::uint8_t, 256> kLut = []() {
      std::array<std::uint8_t, 256> lut{};
      for (int v = 0; v < 255; ++v) {
        lut[static_cast<std::size_t>(v)] = static_cast<std::uint8_t>(v);
      }
      lut[255] = 25u;
      return lut;
    }();
  return kLut;
}

struct SubmapCorrelativeScratch
{
  std::vector<Vec2> ordered_pts;
  std::vector<float> rot_gx_f;
  std::vector<float> rot_gy_f;
  std::vector<int> base_gx;
  std::vector<int> base_gy;
  std::vector<std::int32_t> flat_offs;
};

void prepare_bit_reversed_scan(const std::vector<Vec2> & pts, SubmapCorrelativeScratch & ws)
{
  ws.ordered_pts.clear();
  ws.ordered_pts.reserve(pts.size());
  std::size_t pow2 = 1u;
  int bits = 0;
  while (pow2 < pts.size()) {
    pow2 <<= 1u;
    ++bits;
  }
  for (std::size_t k = 0; k < pow2; ++k) {
    std::size_t rev = 0u;
    std::size_t v = k;
    for (int b = 0; b < bits; ++b) {
      rev = (rev << 1u) | (v & 1u);
      v >>= 1u;
    }
    if (rev < pts.size()) {
      ws.ordered_pts.push_back(pts[rev]);
    }
  }
  ws.rot_gx_f.resize(ws.ordered_pts.size());
  ws.rot_gy_f.resize(ws.ordered_pts.size());
  ws.base_gx.resize(ws.ordered_pts.size());
  ws.base_gy.resize(ws.ordered_pts.size());
  ws.flat_offs.resize(ws.ordered_pts.size());
}

Pose2 correlative_window_search_u8(
  const std::uint8_t * p8, int width, int height,
  double origin_x, double origin_y, double inv_res,
  const Pose2 & prior, const Pose2 & center,
  double wlin, double wang, double slin, double sang,
  double pen_w, double opt_wlin, double opt_wang,
  SubmapCorrelativeScratch & ws)
{
  const auto & lut = submap_prob_lut();
  const int n_pts = static_cast<int>(ws.ordered_pts.size());
  const double inv_n255 = 1.0 / (255.0 * static_cast<double>(n_pts));
  const double n255_d = 255.0 * static_cast<double>(n_pts);
  const double inv_wlin2 = 1.0 / std::max(0.01, opt_wlin * opt_wlin);
  const double inv_wang2 = 1.0 / std::max(0.005, opt_wang * opt_wang);

  const int nx = static_cast<int>(std::ceil(wlin / slin));
  const int na = static_cast<int>(std::ceil(wang / sang));
  const double step_g_d = slin * inv_res;
  const int step_g_i = static_cast<int>(std::lround(step_g_d));
  const bool int_step = (step_g_i >= 1) && (std::abs(step_g_d - step_g_i) < 1e-6);
  const float step_g_f = static_cast<float>(step_g_d);

  double best_score = -1.0;
  Pose2 local_best = center;

  auto eval_angle_slice = [&](int ia) {
      const double th = wrap_angle(center.theta + ia * sang);
      const double c = std::cos(th);
      const double s = std::sin(th);
      const double dth_p = wrap_angle(th - prior.theta);
      const double ang_pen = pen_w * (dth_p * dth_p) * inv_wang2;

      int min_gx = std::numeric_limits<int>::max();
      int max_gx = std::numeric_limits<int>::min();
      int min_gy = std::numeric_limits<int>::max();
      int max_gy = std::numeric_limits<int>::min();
      for (int i = 0; i < n_pts; ++i) {
        const auto & pt = ws.ordered_pts[static_cast<std::size_t>(i)];
        const double rx = c * pt.x() - s * pt.y();
        const double ry = s * pt.x() + c * pt.y();
        const double gx_d = (center.x + rx - origin_x) * inv_res;
        const double gy_d = (center.y + ry - origin_y) * inv_res;
        if (int_step) {
          const int gx0 = static_cast<int>(std::floor(gx_d));
          const int gy0 = static_cast<int>(std::floor(gy_d));
          ws.base_gx[static_cast<std::size_t>(i)] = gx0;
          ws.base_gy[static_cast<std::size_t>(i)] = gy0;
          ws.flat_offs[static_cast<std::size_t>(i)] =
            static_cast<std::int32_t>(gy0 * width + gx0);
          min_gx = std::min(min_gx, gx0);
          max_gx = std::max(max_gx, gx0);
          min_gy = std::min(min_gy, gy0);
          max_gy = std::max(max_gy, gy0);
        } else {
          ws.rot_gx_f[static_cast<std::size_t>(i)] = static_cast<float>(gx_d);
          ws.rot_gy_f[static_cast<std::size_t>(i)] = static_cast<float>(gy_d);
        }
      }

      const std::int32_t * const offs_ptr = ws.flat_offs.data();
      const int * const bgx_ptr = ws.base_gx.data();
      const int * const bgy_ptr = ws.base_gy.data();
      const float * const fgx_ptr = ws.rot_gx_f.data();
      const float * const fgy_ptr = ws.rot_gy_f.data();

      for (int iy = -nx; iy <= nx; ++iy) {
        const double wy_base = center.y + iy * slin;
        const double dy_p = wy_base - prior.y;
        const double dy_pen = pen_w * (dy_p * dy_p) * inv_wlin2 + ang_pen;
        const int dy_g = iy * step_g_i;
        const float dy_f = static_cast<float>(iy) * step_g_f;

        for (int ix = -nx; ix <= nx; ++ix) {
#if defined(__ARM_NEON) || defined(__aarch64__)
          // ARM64 NEON 16 路水平连续扫窗：step_g_i == 1 时同一光束跨 16 个连续 ix 的
          // prob_u8 字节在内存中 100% 连续，单条 vld1q_u8 + vceqq_u8/vbslq_u8 完成无分支查表累加
          if (int_step && step_g_i == 1 && ix + 15 <= nx &&
            min_gx + ix >= 0 && max_gx + ix + 15 < width &&
            min_gy + dy_g >= 0 && max_gy + dy_g < height) {
            std::array<double, 16> dist_pens{};
            double min_pen = std::numeric_limits<double>::infinity();
            for (int k = 0; k < 16; ++k) {
              const double dx_p_k = (center.x + (ix + k) * slin) - prior.x;
              const double dp_k = dy_pen + pen_w * (dx_p_k * dx_p_k) * inv_wlin2;
              dist_pens[static_cast<std::size_t>(k)] = dp_k;
              if (dp_k < min_pen) {
                min_pen = dp_k;
              }
            }
            const double min_req = best_score + min_pen;
            const std::uint32_t strip_min_sum = (min_req > 0.0) ?
              static_cast<std::uint32_t>(std::floor(min_req * n255_d)) : 0u;
            if (strip_min_sum < static_cast<std::uint32_t>(n_pts) * 254u) {
              const std::uint8_t * const base =
                p8 + static_cast<std::ptrdiff_t>(dy_g) * width + ix;
              const uint8x16_t v255 = vdupq_n_u8(255u);
              const uint8x16_t v25 = vdupq_n_u8(25u);
              uint32x4_t s0 = vdupq_n_u32(0u);
              uint32x4_t s1 = vdupq_n_u32(0u);
              uint32x4_t s2 = vdupq_n_u32(0u);
              uint32x4_t s3 = vdupq_n_u32(0u);
              bool strip_pruned = false;
              for (int blk = 0; blk < n_pts; blk += 64) {
                const int blk_end = std::min(n_pts, blk + 64);
                uint16x8_t acc_lo = vdupq_n_u16(0u);
                uint16x8_t acc_hi = vdupq_n_u16(0u);
                for (int i = blk; i < blk_end; ++i) {
                  const uint8x16_t raw = vld1q_u8(base + offs_ptr[i]);
                  const uint8x16_t mapped = vbslq_u8(vceqq_u8(raw, v255), v25, raw);
                  acc_lo = vaddw_u8(acc_lo, vget_low_u8(mapped));
                  acc_hi = vaddw_u8(acc_hi, vget_high_u8(mapped));
                }
                s0 = vaddw_u16(s0, vget_low_u16(acc_lo));
                s1 = vaddw_u16(s1, vget_high_u16(acc_lo));
                s2 = vaddw_u16(s2, vget_low_u16(acc_hi));
                s3 = vaddw_u16(s3, vget_high_u16(acc_hi));
                if (strip_min_sum > 0u && blk_end < n_pts) {
                  const uint32x4_t vmax4 = vmaxq_u32(vmaxq_u32(s0, s1), vmaxq_u32(s2, s3));
#if defined(__aarch64__)
                  const std::uint32_t max_lane = vmaxvq_u32(vmax4);
#else
                  uint32x2_t vmax2 = vmax_u32(vget_low_u32(vmax4), vget_high_u32(vmax4));
                  vmax2 = vpmax_u32(vmax2, vmax2);
                  const std::uint32_t max_lane = vget_lane_u32(vmax2, 0);
#endif
                  if (max_lane + static_cast<std::uint32_t>(n_pts - blk_end) * 254u <=
                    strip_min_sum) {
                    strip_pruned = true;
                    break;
                  }
                }
              }
              if (!strip_pruned) {
                std::array<std::uint32_t, 16> sums{};
                vst1q_u32(sums.data(), s0);
                vst1q_u32(sums.data() + 4, s1);
                vst1q_u32(sums.data() + 8, s2);
                vst1q_u32(sums.data() + 12, s3);
                for (int k = 0; k < 16; ++k) {
                  const double avg_p =
                    static_cast<double>(sums[static_cast<std::size_t>(k)]) * inv_n255 -
                    dist_pens[static_cast<std::size_t>(k)];
                  if (avg_p > best_score) {
                    best_score = avg_p;
                    local_best = Pose2(center.x + (ix + k) * slin, wy_base, th);
                  }
                }
              }
            }
            ix += 15;
            continue;
          }
#endif
          const double wx_base = center.x + ix * slin;
          const double dx_p = wx_base - prior.x;
          const double dist_pen = dy_pen + pen_w * (dx_p * dx_p) * inv_wlin2;

          const double req_score = best_score + dist_pen;
          const std::uint32_t min_sum_u8 = (req_score > 0.0) ?
            static_cast<std::uint32_t>(std::floor(req_score * n255_d)) : 0u;
          if (min_sum_u8 >= static_cast<std::uint32_t>(n_pts) * 254u) {
            continue;
          }

          std::uint32_t sum_u8 = 0u;
          bool pruned = false;
          if (int_step) {
            const int dx_g = ix * step_g_i;
            if (min_gx + dx_g >= 0 && max_gx + dx_g < width &&
              min_gy + dy_g >= 0 && max_gy + dy_g < height)
            {
              const std::uint8_t * const base =
                p8 + static_cast<std::ptrdiff_t>(dy_g) * width + dx_g;
              int i = 0;
              for (; i + 4 <= n_pts; i += 4) {
                sum_u8 += static_cast<std::uint32_t>(lut[base[offs_ptr[i]]]) +
                  static_cast<std::uint32_t>(lut[base[offs_ptr[i + 1]]]) +
                  static_cast<std::uint32_t>(lut[base[offs_ptr[i + 2]]]) +
                  static_cast<std::uint32_t>(lut[base[offs_ptr[i + 3]]]);
                if (((i + 4) & 15) == 0 && min_sum_u8 > 0u) {
                  if (sum_u8 + static_cast<std::uint32_t>(n_pts - (i + 4)) * 254u <= min_sum_u8) {
                    pruned = true;
                    break;
                  }
                }
              }
              if (!pruned) {
                for (; i < n_pts; ++i) {
                  sum_u8 += static_cast<std::uint32_t>(lut[base[offs_ptr[i]]]);
                }
              }
            } else {
              for (int i = 0; i < n_pts; ++i) {
                const int gx = bgx_ptr[i] + dx_g;
                const int gy = bgy_ptr[i] + dy_g;
                if (static_cast<unsigned>(gx) < static_cast<unsigned>(width) &&
                  static_cast<unsigned>(gy) < static_cast<unsigned>(height))
                {
                  sum_u8 += static_cast<std::uint32_t>(
                    lut[p8[static_cast<std::size_t>(gy) * width + gx]]);
                } else {
                  sum_u8 += 25u;
                }
                if (((i + 1) & 15) == 0 && min_sum_u8 > 0u) {
                  if (sum_u8 + static_cast<std::uint32_t>(n_pts - 1 - i) * 254u <= min_sum_u8) {
                    pruned = true;
                    break;
                  }
                }
              }
            }
          } else {
            const float dx_f = static_cast<float>(ix) * step_g_f;
            for (int i = 0; i < n_pts; ++i) {
              const int gx = static_cast<int>(std::floor(fgx_ptr[i] + dx_f));
              const int gy = static_cast<int>(std::floor(fgy_ptr[i] + dy_f));
              if (static_cast<unsigned>(gx) < static_cast<unsigned>(width) &&
                static_cast<unsigned>(gy) < static_cast<unsigned>(height))
              {
                sum_u8 += static_cast<std::uint32_t>(
                  lut[p8[static_cast<std::size_t>(gy) * width + gx]]);
              } else {
                sum_u8 += 25u;
              }
              if (((i + 1) & 15) == 0 && min_sum_u8 > 0u) {
                if (sum_u8 + static_cast<std::uint32_t>(n_pts - 1 - i) * 254u <= min_sum_u8) {
                  pruned = true;
                  break;
                }
              }
            }
          }
          if (pruned) {
            continue;
          }
          const double avg_p = static_cast<double>(sum_u8) * inv_n255 - dist_pen;
          if (avg_p > best_score) {
            best_score = avg_p;
            local_best = Pose2(wx_base, wy_base, th);
          }
        }
      }
    };

  // 先搜中心角 ia=0，再向外对称展开，尽快抬高 best_score 剪枝下界
  eval_angle_slice(0);
  for (int da = 1; da <= na; ++da) {
    eval_angle_slice(da);
    eval_angle_slice(-da);
  }
  return local_best;
}

}  // namespace

MatchResult SubmapGrid::matchScan(
  const Pose2 & prior, const Scan & scan, const MatchOptions & opt) const
{
  MatchResult res;
  res.pose = prior;
  if (empty() || scan.points.empty()) {
    return res;
  }

  // Stage 1: 两级由粗到精 Correlative 捕获（uint8 LUT + 位反转重排 + 整数扁平偏移 + 上界早停）
  Pose2 best_pose = prior;
  const double inv_res = 1.0 / cfg_.resolution;
  const double coarse_lin = std::max(cfg_.resolution, opt.step_lin);
  const double coarse_ang = std::max(0.005, opt.step_ang);
  const std::uint8_t * const p8 = prob_u8_.data();
  thread_local SubmapCorrelativeScratch ws;
  prepare_bit_reversed_scan(scan.points, ws);

  best_pose = correlative_window_search_u8(
    p8, width_, height_, origin_x_, origin_y_, inv_res,
    prior, prior, opt.window_lin, opt.window_ang, coarse_lin, coarse_ang,
    2.0e-3, opt.window_lin, opt.window_ang, ws);
  // 细搜轮：在粗最优 ±1 粗步长内以单格分辨率 & 1/3 角步长重扫，避免高分栅格漏掉单格薄墙
  const double fine_lin = std::max(cfg_.resolution * 0.75, coarse_lin * 0.5);
  const double fine_ang = std::max(0.004, coarse_ang / 3.0);
  best_pose = correlative_window_search_u8(
    p8, width_, height_, origin_x_, origin_y_, inv_res,
    prior, best_pose, coarse_lin, coarse_ang, fine_lin, fine_ang,
    2.0e-3, opt.window_lin, opt.window_ang, ws);

  // Stage 2: 连续概率场 Gauss-Newton 精修（残差 r_i = 1 - P(T * p_i)，Huber 鲁棒核）
  auto match_prob_cell = [&](int ix, int iy) -> double {
      if (static_cast<unsigned>(ix) >= static_cast<unsigned>(width_) ||
        static_cast<unsigned>(iy) >= static_cast<unsigned>(height_))
      {
        return 0.10;
      }
      const std::uint8_t v = p8[static_cast<std::size_t>(iy) * width_ + ix];
      return (v == 255u) ? 0.10 : (static_cast<double>(v) * (1.0 / 254.0));
    };
  auto match_prob_world = [&](double wx, double wy, Eigen::Vector2d * grad) -> double {
      const double gx = (wx - origin_x_) * inv_res - 0.5;
      const double gy = (wy - origin_y_) * inv_res - 0.5;
      const int ix = static_cast<int>(std::floor(gx));
      const int iy = static_cast<int>(std::floor(gy));
      const double fx = gx - ix;
      const double fy = gy - iy;
      const double p00 = match_prob_cell(ix, iy);
      const double p10 = match_prob_cell(ix + 1, iy);
      const double p01 = match_prob_cell(ix, iy + 1);
      const double p11 = match_prob_cell(ix + 1, iy + 1);
      if (grad) {
        (*grad) <<
          ((1.0 - fy) * (p10 - p00) + fy * (p11 - p01)) * inv_res,
          ((1.0 - fx) * (p01 - p00) + fx * (p11 - p10)) * inv_res;
      }
      return (1.0 - fx) * (1.0 - fy) * p00 + fx * (1.0 - fy) * p10 +
             (1.0 - fx) * fy * p01 + fx * fy * p11;
    };
  Pose2 cur = best_pose;
  double lambda = 1e-3;
  Eigen::Matrix3d last_H_undamped = Eigen::Matrix3d::Zero();

  const int max_iters = std::max(1, opt.max_iterations);
  const double huber_d = std::max(0.05, opt.huber_delta);
  // 检测扫描自身 2D 几何可观性：纯平行墙 1D 退化走廊下射线投影 TSDF 存在掠射伪纵向梯度，
  // 自动回退至 prob_u8_ 概率场配准以严格保持纵向零伪刚度
  bool scan_1d_degenerate = false;
  if (cfg_.use_tsdf_matching && !tsdf_.empty() && scan.points.size() >= 16u) {
    const std::size_t stride = std::max<std::size_t>(1u, scan.points.size() / 90u);
    Eigen::Matrix2d M_scan = Eigen::Matrix2d::Zero();
    int chord_used = 0;
    for (std::size_t i = 0; i + stride < scan.points.size(); ++i) {
      const Vec2 d = scan.points[i + stride] - scan.points[i];
      const double len = d.norm();
      if (len < 0.08 || len > 1.20) {
        continue;
      }
      const Eigen::Vector2d n(-d.y() / len, d.x() / len);
      M_scan.noalias() += n * n.transpose();
      ++chord_used;
    }
    if (chord_used >= 12) {
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_sc(M_scan);
      if (eig_sc.info() == Eigen::Success) {
        const double lmin = std::max(0.0, eig_sc.eigenvalues()(0));
        const double lmax = std::max(1e-6, eig_sc.eigenvalues()(1));
        if (lmin / lmax < 0.095) {
          scan_1d_degenerate = true;
        }
      }
    }
  }
  const bool try_tsdf =
    cfg_.use_tsdf_matching && !tsdf_.empty() && num_inserts_ >= 1 && !scan_1d_degenerate;
  bool used_tsdf_gn = false;

  if (try_tsdf) {
    const double tau = static_cast<double>(tsdf_trunc_);
    const double tsdf_huber = std::min(0.05, 0.4 * tau);
    int valid_tsdf_iters = 0;
    for (int iter = 0; iter < max_iters; ++iter) {
      const double c = std::cos(cur.theta);
      const double s = std::sin(cur.theta);
      Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
      Eigen::Vector3d b = Eigen::Vector3d::Zero();
      double cost = 0.0;
      int used_pts = 0;

      for (const auto & pt : scan.points) {
        const double rx = c * pt.x() - s * pt.y();
        const double ry = s * pt.x() + c * pt.y();
        const double wx = cur.x + rx;
        const double wy = cur.y + ry;

        double d = 0.0;
        Eigen::Vector2d grad;
        if (!tsdfAtWorld(wx, wy, d, &grad)) {
          continue;
        }
        if (std::abs(d) >= 0.98 * tau) {
          continue;
        }
        const double ad = std::abs(d);
        double w = (ad <= tsdf_huber) ? 1.0 : (tsdf_huber / ad);
        // 帧级动态点预剔除：初对齐后（iter >= 3）仅对落入极高置信自由区（prob <= 0.12）的大偏离外点降权
        if (iter >= 3 && num_inserts_ >= 8 && ad > 0.10) {
          const int cix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
          const int ciy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
          if (static_cast<unsigned>(cix) < static_cast<unsigned>(width_) &&
            static_cast<unsigned>(ciy) < static_cast<unsigned>(height_))
          {
            const std::uint8_t pv = p8[static_cast<std::size_t>(ciy) * width_ + cix];
            if (pv != 255u && pv <= 31u) {
              w *= 0.25;
            }
          }
        }

        // J = ∂d/∂(x, y, θ) = ∇TSDF · ∂(wx, wy)/∂(x, y, θ)
        Eigen::RowVector3d J;
        J(0) = grad.x();
        J(1) = grad.y();
        J(2) = -grad.x() * ry + grad.y() * rx;

        H.noalias() += w * (J.transpose() * J);
        b.noalias() += w * J.transpose() * d;
        cost += w * d * d;
        ++used_pts;
      }

      if (used_pts < 12) {
        break;
      }
      used_tsdf_gn = true;
      ++valid_tsdf_iters;
      last_H_undamped = H;

      Eigen::Matrix3d H_damped = H;
      H_damped(0, 0) += lambda * std::max(1.0, H(0, 0));
      H_damped(1, 1) += lambda * std::max(1.0, H(1, 1));
      H_damped(2, 2) += lambda * std::max(1.0, H(2, 2));

      const Eigen::Vector3d dx = H_damped.ldlt().solve(-b);
      if (!dx.allFinite()) {
        break;
      }
      if (std::hypot(dx(0), dx(1)) > 0.25 || std::abs(dx(2)) > 0.25) {
        lambda = std::min(1e4, lambda * 5.0);
        continue;
      }

      const Pose2 cand(cur.x + dx(0), cur.y + dx(1), wrap_angle(cur.theta + dx(2)));
      double cand_cost = 0.0;
      int cand_used = 0;
      const double cc = std::cos(cand.theta);
      const double cs = std::sin(cand.theta);
      for (const auto & pt : scan.points) {
        const double wx = cand.x + cc * pt.x() - cs * pt.y();
        const double wy = cand.y + cs * pt.x() + cc * pt.y();
        double d = 0.0;
        if (!tsdfAtWorld(wx, wy, d, nullptr) || std::abs(d) >= 0.98 * tau) {
          continue;
        }
        const double ad = std::abs(d);
        const double w = (ad <= tsdf_huber) ? 1.0 : (tsdf_huber / ad);
        cand_cost += w * d * d;
        ++cand_used;
      }

      const int min_support = std::max(12, static_cast<int>(0.85 * used_pts));
      if (cand_used >= min_support &&
        (cand_cost / static_cast<double>(cand_used)) <=
        (cost / static_cast<double>(used_pts)) + 1e-9)
      {
        cur = cand;
        lambda = std::max(1e-6, lambda * 0.5);
        if (std::hypot(dx(0), dx(1)) < opt.converg_t && std::abs(dx(2)) < opt.converg_r) {
          break;
        }
      } else {
        lambda = std::min(1e4, lambda * 5.0);
      }
    }
    if (valid_tsdf_iters == 0) {
      used_tsdf_gn = false;
      cur = best_pose;
      lambda = 1e-3;
    }
  }

  if (!used_tsdf_gn) {
    for (int iter = 0; iter < max_iters; ++iter) {
      const double c = std::cos(cur.theta);
      const double s = std::sin(cur.theta);
      Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
      Eigen::Vector3d b = Eigen::Vector3d::Zero();
      double cost = 0.0;

      for (const auto & pt : scan.points) {
        const double rx = c * pt.x() - s * pt.y();
        const double ry = s * pt.x() + c * pt.y();
        const double wx = cur.x + rx;
        const double wy = cur.y + ry;

        Eigen::Vector2d grad;
        const double p = match_prob_world(wx, wy, &grad);
        const double r = 1.0 - p;
        const double ar = std::abs(r);
        const double w = (ar <= huber_d) ? 1.0 : (huber_d / ar);

        // J = ∂r/∂(x, y, θ) = -∇P · ∂(wx, wy)/∂(x, y, θ)
        Eigen::RowVector3d J;
        J(0) = -grad.x();
        J(1) = -grad.y();
        J(2) = -(-grad.x() * ry + grad.y() * rx);

        H.noalias() += w * (J.transpose() * J);
        b.noalias() += w * J.transpose() * r;
        cost += w * r * r;
      }

      last_H_undamped = H;
      Eigen::Matrix3d H_damped = H;
      H_damped(0, 0) += lambda * std::max(1.0, H(0, 0));
      H_damped(1, 1) += lambda * std::max(1.0, H(1, 1));
      H_damped(2, 2) += lambda * std::max(1.0, H(2, 2));

      const Eigen::Vector3d dx = H_damped.ldlt().solve(-b);
      if (!dx.allFinite()) {
        break;
      }

      const Pose2 cand(cur.x + dx(0), cur.y + dx(1), wrap_angle(cur.theta + dx(2)));
      // 检验步长是否降低目标代价
      double cand_cost = 0.0;
      const double cc = std::cos(cand.theta);
      const double cs = std::sin(cand.theta);
      for (const auto & pt : scan.points) {
        const double wx = cand.x + cc * pt.x() - cs * pt.y();
        const double wy = cand.y + cs * pt.x() + cc * pt.y();
        const double r = 1.0 - match_prob_world(wx, wy, nullptr);
        const double ar = std::abs(r);
        const double w = (ar <= huber_d) ? 1.0 : (huber_d / ar);
        cand_cost += w * r * r;
      }

      if (cand_cost <= cost + 1e-9) {
        cur = cand;
        lambda = std::max(1e-6, lambda * 0.5);
        if (std::hypot(dx(0), dx(1)) < opt.converg_t && std::abs(dx(2)) < opt.converg_r) {
          break;
        }
      } else {
        lambda = std::min(1e4, lambda * 5.0);
      }
    }
  }

  // 评估最终得分、内点率与未阻尼 Hessian 诚实协方差
  double final_score = 0.0;
  int inliers = 0;
  const double c = std::cos(cur.theta);
  const double s = std::sin(cur.theta);
  for (const auto & pt : scan.points) {
    const double wx = cur.x + c * pt.x() - s * pt.y();
    const double wy = cur.y + s * pt.x() + c * pt.y();
    const double p = probabilityAtWorld(wx, wy, nullptr);
    final_score += p;
    bool hit_inlier = (p >= 0.53);
    if (!hit_inlier) {
      const int nix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
      const int niy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
      for (int dy = -1; dy <= 1 && !hit_inlier; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (probabilityAtCell(nix + dx, niy + dy) >= cfg_.occ_thresh) {
            hit_inlier = true;
            break;
          }
        }
      }
    }
    if (hit_inlier) {
      ++inliers;
    }
  }

  res.pose = cur;
  res.score = final_score / static_cast<double>(scan.points.size());
  res.inlier_ratio = static_cast<double>(inliers) / static_cast<double>(scan.points.size());

  // 将概率场梯度按栅格分辨率归一化至米制尺度（与 FieldGnMatcher SDF 量纲对齐）
  // 并基于未阻尼 Hessian 求诚实各向异性协方差：退化方向方差如实膨胀至 ~12 m^2
  // TSDF 梯度天然满足 ||∇TSDF||≈1（量纲无关分辨率），按 0.25 映射到与概率场一致的米制信息尺度
  const double res_sq = cfg_.resolution * cfg_.resolution;
  const Eigen::Matrix3d H_metric = last_H_undamped * (used_tsdf_gn ? 0.25 : res_sq);

  // 检测 2D 平移几何退化（如无特征长走廊沿轴方向特征值显著弱于法向）
  Eigen::Matrix2d H_xy = H_metric.topLeftCorner(2, 2);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_xy(H_xy);
  bool corridor_degenerate = false;
  Eigen::Vector2d deg_dir(1.0, 0.0);
  if (eig_xy.info() == Eigen::Success) {
    const double lmin = std::max(0.0, eig_xy.eigenvalues()(0));
    const double lmax = std::max(1e-6, eig_xy.eigenvalues()(1));
    if (lmin / lmax < 0.08) {
        corridor_degenerate = true;
        deg_dir = eig_xy.eigenvectors().col(0);
    }
  }

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(H_metric);
  if (eig.info() == Eigen::Success) {
    const Eigen::Vector3d & vals = eig.eigenvalues();
    const Eigen::Matrix3d & vecs = eig.eigenvectors();
    Eigen::Vector3d inv_vals;
    constexpr double kNoiseScale = 0.02;  // 约 1.5cm 量级物理观测缩放
    for (int k = 0; k < 3; ++k) {
      const double v = std::max(vals(k), 1e-4);
      inv_vals(k) = std::clamp(kNoiseScale / v, 1e-4, 12.0);
    }
    res.covariance = vecs * inv_vals.asDiagonal() * vecs.transpose();
    if (corridor_degenerate) {
      // 沿几何退化主轴显式注入高方差，保证上游各向异性先验融合沿退化轴信任里程计
      Eigen::Vector3d u3(deg_dir.x(), deg_dir.y(), 0.0);
      res.covariance.noalias() += 12.0 * (u3 * u3.transpose());
    }
  } else {
    res.covariance = Eigen::Matrix3d::Identity() * 0.25;
  }
  res.valid = std::isfinite(res.pose.x) && std::isfinite(res.pose.y) &&
    std::isfinite(res.pose.theta) && res.score > 0.25;
  return res;
}


SubmapGrid::IeskfMatchResult SubmapGrid::matchScanIeskf(
  const Pose2 & prior_in_sm,
  const Eigen::Matrix4d & P4_prior_sm,
  const Scan & scan,
  const MatchOptions & opt,
  double tsdf_obs_var) const
{
  IeskfMatchResult out;
  out.posterior_P4 = P4_prior_sm;
  if (empty() || scan.points.empty() || (tsdf_.empty() && tsdf_i8_.empty()) ||
    width_ < 2 || height_ < 2) {
    return out;
  }
  // 1D 走廊退化拦截：与 matchScan 保持一致，避免无特征直廊中 TSDF 切向梯度把位姿向后回吸
  if (scan.points.size() >= 16u) {
    Eigen::Matrix2d M_scan = Eigen::Matrix2d::Zero();
    int chord_used = 0;
    for (std::size_t i = 0; i + 1u < scan.points.size(); ++i) {
      const Eigen::Vector2d d = scan.points[i + 1u] - scan.points[i];
      const double len = d.norm();
      if (len < 0.02 || len > 0.35) {
        continue;
      }
      const Eigen::Vector2d n(-d.y() / len, d.x() / len);
      M_scan.noalias() += n * n.transpose();
      ++chord_used;
    }
    if (chord_used >= 12) {
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_sc(M_scan);
      if (eig_sc.info() == Eigen::Success) {
        const double lmin = std::max(0.0, eig_sc.eigenvalues()(0));
        const double lmax = std::max(1e-6, eig_sc.eigenvalues()(1));
        if (lmin / lmax < 0.095) {
          return out;
        }
      }
    }
  }

  Eigen::Matrix4d P_sym = 0.5 * (P4_prior_sm + P4_prior_sm.transpose());
  P_sym.diagonal().array() += 1e-9;
  Eigen::LDLT<Eigen::Matrix4d> p_ldlt(P_sym);
  if (p_ldlt.info() != Eigen::Success) {
    return out;
  }
  const Eigen::Matrix4d P_inv = p_ldlt.solve(Eigen::Matrix4d::Identity());
  if (!P_inv.allFinite()) {
    return out;
  }

  const double inv_res = 1.0 / cfg_.resolution;
  const double tau = static_cast<double>(tsdf_trunc_);
  const double tsdf_huber = std::max(0.03, std::min(opt.huber_delta, 0.5 * tau));
  const double inv_obs_var = 1.0 / std::max(1e-4, tsdf_obs_var);
  const int max_iters = std::clamp(opt.max_iterations, 4, 10);
  const std::uint8_t * p8 = prob_u8_.data();
  const bool has_p8 = !prob_u8_.empty();

  Pose2 cur = prior_in_sm;
  double db = 0.0;
  Eigen::Matrix3d last_H_lidar = Eigen::Matrix3d::Zero();
  double last_ravg = 0.0;
  int valid_iters = 0;

#if defined(__aarch64__)
  thread_local std::vector<double> px_buf;
  thread_local std::vector<double> py_buf;
  const std::size_t n_scan = scan.points.size();
  px_buf.resize(n_scan);
  py_buf.resize(n_scan);
  for (std::size_t i = 0; i < n_scan; ++i) {
    px_buf[i] = scan.points[i].x();
    py_buf[i] = scan.points[i].y();
  }
#endif

  for (int iter = 0; iter < max_iters; ++iter) {
    const double c = std::cos(cur.theta);
    const double s = std::sin(cur.theta);
    double h00 = 0.0, h01 = 0.0, h02 = 0.0;
    double h11 = 0.0, h12 = 0.0, h22 = 0.0;
    double b0 = 0.0, b1 = 0.0, b2 = 0.0;
    double r2_sum = 0.0;
    int used_pts = 0;

    auto accum_beam = [&](double rx, double ry, double wx, double wy) {
        double d = 0.0;
        Eigen::Vector2d grad;
        if (!tsdfAtWorld(wx, wy, d, &grad)) {
          return;
        }
        const double ad = std::abs(d);
        if (ad >= 0.98 * tau) {
          return;
        }
        double w = (ad <= tsdf_huber) ? 1.0 : (tsdf_huber / ad);
        if (has_p8) {
          const int cix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
          const int ciy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
          if (static_cast<unsigned>(cix) < static_cast<unsigned>(width_) &&
            static_cast<unsigned>(ciy) < static_cast<unsigned>(height_))
          {
            const std::uint8_t pv = p8[static_cast<std::size_t>(ciy) * width_ + cix];
            if (pv != 255u && pv <= 31u) {
              w *= 0.25;
            }
          }
        }
        const double j0 = grad.x();
        const double j1 = grad.y();
        const double j2 = -j0 * ry + j1 * rx;
        const double wj0 = w * j0;
        const double wj1 = w * j1;
        const double wj2 = w * j2;
        h00 += wj0 * j0;
        h01 += wj0 * j1;
        h02 += wj0 * j2;
        h11 += wj1 * j1;
        h12 += wj1 * j2;
        h22 += wj2 * j2;
        b0 += wj0 * d;
        b1 += wj1 * d;
        b2 += wj2 * d;
        r2_sum += d * d;
        ++used_pts;
      };

#if defined(__aarch64__)
    const float64x2_t vc = vdupq_n_f64(c);
    const float64x2_t vs = vdupq_n_f64(s);
    const float64x2_t vcx = vdupq_n_f64(cur.x);
    const float64x2_t vcy = vdupq_n_f64(cur.y);
    std::size_t i = 0;
    for (; i + 2u <= n_scan; i += 2u) {
      const float64x2_t vpx = vld1q_f64(px_buf.data() + i);
      const float64x2_t vpy = vld1q_f64(py_buf.data() + i);
      const float64x2_t vrx = vsubq_f64(vmulq_f64(vc, vpx), vmulq_f64(vs, vpy));
      const float64x2_t vry = vaddq_f64(vmulq_f64(vs, vpx), vmulq_f64(vc, vpy));
      const float64x2_t vwx = vaddq_f64(vcx, vrx);
      const float64x2_t vwy = vaddq_f64(vcy, vry);
      std::array<double, 2> rx2{}, ry2{}, wx2{}, wy2{};
      vst1q_f64(rx2.data(), vrx);
      vst1q_f64(ry2.data(), vry);
      vst1q_f64(wx2.data(), vwx);
      vst1q_f64(wy2.data(), vwy);
      accum_beam(rx2[0], ry2[0], wx2[0], wy2[0]);
      accum_beam(rx2[1], ry2[1], wx2[1], wy2[1]);
    }
    for (; i < n_scan; ++i) {
      const auto & pt = scan.points[i];
      const double rx = c * pt.x() - s * pt.y();
      const double ry = s * pt.x() + c * pt.y();
      accum_beam(rx, ry, cur.x + rx, cur.y + ry);
    }
#else
    for (const auto & pt : scan.points) {
      const double rx = c * pt.x() - s * pt.y();
      const double ry = s * pt.x() + c * pt.y();
      accum_beam(rx, ry, cur.x + rx, cur.y + ry);
    }
#endif
    Eigen::Matrix3d H_lidar;
    H_lidar << h00, h01, h02,
      h01, h11, h12,
      h02, h12, h22;
    Eigen::Vector3d b_lidar(b0, b1, b2);

    if (used_pts < 12) {
      return out;
    }
    // 观测 Hessian 走廊退化检查：若 2D 平移信息矩阵条件数过大，放弃纯 TSDF-IESKF 直通，
    // 交由外层 matchScan 走概率/退化保护路径，防止弱约束方向被局部 TSDF 梯度回吸
    if (iter == 0) {
      const Eigen::Matrix2d H_xy = H_lidar.topLeftCorner<2, 2>();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_h(H_xy);
      if (eig_h.info() == Eigen::Success) {
        const double lmin = std::max(1e-6, eig_h.eigenvalues()(0));
        const double lmax = eig_h.eigenvalues()(1);
        if (lmax / lmin > 15.0) {
          return out;
        }
      }
    }
    ++valid_iters;
    out.iterations = valid_iters;
    last_H_lidar = H_lidar;
    last_ravg = r2_sum / static_cast<double>(used_pts);

    Eigen::Vector4d dx_prior;
    dx_prior << cur.x - prior_in_sm.x,
      cur.y - prior_in_sm.y,
      wrap_angle(cur.theta - prior_in_sm.theta),
      db;

    Eigen::Matrix4d A = P_inv;
    A.topLeftCorner<3, 3>().noalias() += inv_obs_var * H_lidar;
    Eigen::Vector4d rhs = P_inv * dx_prior;
    rhs.head<3>().noalias() += inv_obs_var * b_lidar;

    const Eigen::Vector4d step = A.ldlt().solve(-rhs);
    if (!step.allFinite()) {
      return out;
    }
    // 单步信任域保护：若先验偏离过大导致步长越界，立即交由外层 Correlative 粗搜兜底
    if (std::hypot(step(0), step(1)) > 0.35 || std::abs(step(2)) > 0.30) {
      return out;
    }

    cur.x += step(0);
    cur.y += step(1);
    cur.theta = wrap_angle(cur.theta + step(2));
    db += step(3);

    if (std::hypot(step(0), step(1)) < opt.converg_t && std::abs(step(2)) < opt.converg_r) {
      out.converged = true;
      break;
    }
  }

  if (valid_iters == 0) {
    return out;
  }

  // 评估得分与内点率：在 TSDF 有效截断带内采用与 MapField (sigma=0.20m) 等价的高斯似然，
  // 对齐 FieldGnMatcher 评分尺度，避免贴墙收敛帧被概率均值门槛误拒
  double final_score = 0.0;
  int inliers = 0;
  const double c = std::cos(cur.theta);
  const double s = std::sin(cur.theta);
  constexpr double kInvTwoSigma2 = 1.0 / (2.0 * 0.20 * 0.20);
  for (const auto & pt : scan.points) {
    const double wx = cur.x + c * pt.x() - s * pt.y();
    const double wy = cur.y + s * pt.x() + c * pt.y();
    const double p = probabilityAtWorld(wx, wy, nullptr);
    double d_tsdf = 0.0;
    double pt_score = p;
    if (tsdfAtWorld(wx, wy, d_tsdf, nullptr) && std::abs(d_tsdf) < 0.98 * tau) {
      const double g = std::exp(-(d_tsdf * d_tsdf) * kInvTwoSigma2);
      pt_score = std::max(p, g);
    }
    final_score += pt_score;
    bool hit_inlier = (p >= 0.53);
    if (!hit_inlier) {
      const int nix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
      const int niy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
      for (int dy = -1; dy <= 1 && !hit_inlier; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (probabilityAtCell(nix + dx, niy + dy) >= cfg_.occ_thresh) {
            hit_inlier = true;
            break;
          }
        }
      }
    }
    if (hit_inlier) {
      ++inliers;
    }
  }

  out.match.pose = cur;
  out.match.score = final_score / static_cast<double>(scan.points.size());
  out.match.inlier_ratio = static_cast<double>(inliers) / static_cast<double>(scan.points.size());
  out.gyro_bias_delta = db;

  const Eigen::Matrix3d H_metric = last_H_lidar * 0.25;
  Eigen::Matrix2d H_xy = H_metric.topLeftCorner(2, 2);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_xy(H_xy);
  bool corridor_degenerate = false;
  Eigen::Vector2d deg_dir(1.0, 0.0);
  if (eig_xy.info() == Eigen::Success) {
    const double lmin = std::max(0.0, eig_xy.eigenvalues()(0));
    const double lmax = std::max(1e-6, eig_xy.eigenvalues()(1));
    if (lmin / lmax < 0.08) {
      corridor_degenerate = true;
      deg_dir = eig_xy.eigenvectors().col(0);
    }
  }

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(H_metric);
  if (eig.info() == Eigen::Success) {
    const Eigen::Vector3d & vals = eig.eigenvalues();
    const Eigen::Matrix3d & vecs = eig.eigenvectors();
    Eigen::Vector3d inv_vals;
    constexpr double kNoiseScale = 0.02;
    for (int k = 0; k < 3; ++k) {
      const double v = std::max(vals(k), 1e-4);
      inv_vals(k) = std::clamp(kNoiseScale / v, 1e-4, 12.0);
    }
    out.match.covariance = vecs * inv_vals.asDiagonal() * vecs.transpose();
    if (corridor_degenerate) {
      Eigen::Vector3d u3(deg_dir.x(), deg_dir.y(), 0.0);
      out.match.covariance.noalias() += 12.0 * (u3 * u3.transpose());
    }
  } else {
    out.match.covariance = Eigen::Matrix3d::Identity() * 0.25;
  }

  // 与 FieldGnMatcher::matchIeskf 同口径：结合 TSDF 量化步长与实际残差方差构造
  // 诚实后验协方差并施加下限，防止单帧过自信导致跨子图边界连续马氏拒帧锁死
  const double quant_step = tsdf_.empty() ? (tau / 127.0) : (0.25 * cfg_.resolution);
  const double quant_var = quant_step * quant_step;
  const double eff_obs_var = std::max(
    std::max(1e-4, tsdf_obs_var), 2.0 * std::max(last_ravg, quant_var));
  Eigen::Matrix4d A_cov = P_inv;
  A_cov.topLeftCorner<3, 3>().noalias() += (1.0 / eff_obs_var) * last_H_lidar;
  Eigen::LDLT<Eigen::Matrix4d> a_ldlt(0.5 * (A_cov + A_cov.transpose()));
  if (a_ldlt.info() == Eigen::Success) {
    Eigen::Matrix4d P_post = a_ldlt.solve(Eigen::Matrix4d::Identity());
    if (P_post.allFinite()) {
      P_post = 0.5 * (P_post + P_post.transpose());
      P_post(0, 0) = std::max(P_post(0, 0), 1.0e-3);
      P_post(1, 1) = std::max(P_post(1, 1), 1.0e-3);
      P_post(2, 2) = std::max(P_post(2, 2), 2.0e-4);
      out.posterior_P4 = P_post;
    }
  }

  out.match.valid = std::isfinite(out.match.pose.x) && std::isfinite(out.match.pose.y) &&
    std::isfinite(out.match.pose.theta) && out.match.score > 0.25;
  return out;
}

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
