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

#include <limits>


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

}  // namespace sloc
