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

#include "scan_slam/mapper/sparse_tsdf_2d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sloc
{

SparseTsdf2D::SparseTsdf2D(const SparseTsdfConfig & cfg)
: cfg_(cfg),
  inv_res_(1.0 / std::max(0.005, cfg.resolution_m))
{
  cfg_.resolution_m = std::max(0.005, cfg_.resolution_m);
  cfg_.trunc_m = std::max(cfg_.resolution_m, cfg_.trunc_m);
}

std::uint64_t SparseTsdf2D::packChunkKey(std::int32_t cx, std::int32_t cy)
{
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx)) << 32) |
         static_cast<std::uint64_t>(static_cast<std::uint32_t>(cy));
}

int SparseTsdf2D::floorDivChunk(int g)
{
  return (g >= 0) ? (g >> kChunkShift) : -(((-g - 1) >> kChunkShift) + 1);
}

void SparseTsdf2D::clear()
{
  chunks_.clear();
  min_gx_ = 0;
  max_gx_ = -1;
  min_gy_ = 0;
  max_gy_ = -1;
}

void SparseTsdf2D::updateCell(int gx, int gy, float sdf_m, bool is_surface_hit)
{
  const int cx = floorDivChunk(gx);
  const int cy = floorDivChunk(gy);
  const int lx = gx - cx * kChunkSize;
  const int ly = gy - cy * kChunkSize;
  auto & chunk = chunks_[packChunkKey(cx, cy)];
  Cell & c = chunk.cells[static_cast<std::size_t>(ly * kChunkSize + lx)];

  if (max_gx_ < min_gx_) {
    min_gx_ = max_gx_ = gx;
    min_gy_ = max_gy_ = gy;
  } else {
    min_gx_ = std::min(min_gx_, gx);
    max_gx_ = std::max(max_gx_, gx);
    min_gy_ = std::min(min_gy_, gy);
    max_gy_ = std::max(max_gy_, gy);
  }

  const float tau = static_cast<float>(cfg_.trunc_m);
  const float clamped = std::clamp(sdf_m, -tau, tau);

  // 1) 更新半静态/动态层（快速跟踪环境变化）
  const float tw_new = std::min(cfg_.max_weight, c.trans_w + 1.0f);
  c.trans_tsdf = (c.trans_tsdf * c.trans_w + clamped) / tw_new;
  c.trans_w = tw_new;

  // 2) 更新永久结构层：仅当表面稳定命中达标后晋升，穿透擦除受阻尼保护
  if (c.perm_w > 0.0f) {
    const float w_inc = (is_surface_hit || clamped <= 0.0f) ? 1.0f : cfg_.permanent_erase_scale;
    const float pw_new = std::min(cfg_.max_weight, c.perm_w + w_inc);
    c.perm_tsdf = (c.perm_tsdf * c.perm_w + clamped * w_inc) / pw_new;
    c.perm_w = pw_new;
  } else if (is_surface_hit && c.trans_w >= cfg_.promote_min_weight &&
    std::abs(c.trans_tsdf) <= static_cast<float>(cfg_.resolution_m) * 1.5f)
  {
    c.perm_tsdf = c.trans_tsdf;
    c.perm_w = c.trans_w;
  }
}

void SparseTsdf2D::insertScan(const Pose2 & pose_in_map, const Scan & scan)
{
  const double cs = std::cos(pose_in_map.theta);
  const double sn = std::sin(pose_in_map.theta);
  const double tau = cfg_.trunc_m;
  const double step = 0.75 * cfg_.resolution_m;

  for (const auto & pt : scan.points) {
    const double r = pt.norm();
    if (!std::isfinite(r) || r < 0.05 || r > cfg_.max_range_m) {
      continue;
    }
    const double wx = pose_in_map.x + cs * pt.x() - sn * pt.y();
    const double wy = pose_in_map.y + sn * pt.x() + cs * pt.y();
    const double dx = wx - pose_in_map.x;
    const double dy = wy - pose_in_map.y;
    const double inv_r = 1.0 / r;
    const double ux = dx * inv_r;
    const double uy = dy * inv_r;

    // 仅在 [r - tau, r + tau] 窄带内采样并分配稀疏块，零空闲区内存浪费
    const double s_start = std::max(0.0, r - tau);
    const double s_end = r + tau;
    for (double s = s_start; s <= s_end + 1e-9; s += step) {
      const double px = pose_in_map.x + ux * s;
      const double py = pose_in_map.y + uy * s;
      const int gx = static_cast<int>(std::floor(px * inv_res_));
      const int gy = static_cast<int>(std::floor(py * inv_res_));
      const double cx = (static_cast<double>(gx) + 0.5) * cfg_.resolution_m;
      const double cy = (static_cast<double>(gy) + 0.5) * cfg_.resolution_m;
      const double proj = (cx - pose_in_map.x) * ux + (cy - pose_in_map.y) * uy;
      const float sdf = static_cast<float>(r - proj);
      const bool surface_hit = std::abs(sdf) <= static_cast<float>(cfg_.resolution_m) * 1.5f;
      updateCell(gx, gy, sdf, surface_hit);
    }
  }
}

void SparseTsdf2D::decayTransient(float decay_factor)
{
  const float f = std::clamp(decay_factor, 0.0f, 1.0f);
  for (auto & kv : chunks_) {
    for (auto & c : kv.second.cells) {
      c.trans_w *= f;
      if (c.trans_w < 0.25f) {
        c.trans_w = 0.0f;
        c.trans_tsdf = 0.0f;
      }
    }
  }
}

bool SparseTsdf2D::sampleCellTsdf(int gx, int gy, bool permanent_only, double & val_out) const
{
  const int cx = floorDivChunk(gx);
  const int cy = floorDivChunk(gy);
  const auto it = chunks_.find(packChunkKey(cx, cy));
  if (it == chunks_.end()) {
    return false;
  }
  const int lx = gx - cx * kChunkSize;
  const int ly = gy - cy * kChunkSize;
  const Cell & c = it->second.cells[static_cast<std::size_t>(ly * kChunkSize + lx)];
  if (permanent_only) {
    if (c.perm_w <= 0.0f) {return false;}
    val_out = static_cast<double>(c.perm_tsdf);
    return true;
  }
  if (c.perm_w > 0.0f && c.trans_w > 0.0f) {
    const double wp = static_cast<double>(c.perm_w);
    const double wt = static_cast<double>(c.trans_w);
    val_out = (wp * static_cast<double>(c.perm_tsdf) + wt * static_cast<double>(c.trans_tsdf)) /
      (wp + wt);
    return true;
  }
  if (c.perm_w > 0.0f) {
    val_out = static_cast<double>(c.perm_tsdf);
    return true;
  }
  if (c.trans_w > 0.0f) {
    val_out = static_cast<double>(c.trans_tsdf);
    return true;
  }
  return false;
}

bool SparseTsdf2D::queryTsdf(
  double wx, double wy,
  double & tsdf_out,
  Eigen::Vector2d * grad_out,
  bool permanent_only) const
{
  const double fx = wx * inv_res_ - 0.5;
  const double fy = wy * inv_res_ - 0.5;
  const int x0 = static_cast<int>(std::floor(fx));
  const int y0 = static_cast<int>(std::floor(fy));
  const double u = fx - static_cast<double>(x0);
  const double v = fy - static_cast<double>(y0);

  double d00 = 0.0, d10 = 0.0, d01 = 0.0, d11 = 0.0;
  if (!sampleCellTsdf(x0, y0, permanent_only, d00) ||
    !sampleCellTsdf(x0 + 1, y0, permanent_only, d10) ||
    !sampleCellTsdf(x0, y0 + 1, permanent_only, d01) ||
    !sampleCellTsdf(x0 + 1, y0 + 1, permanent_only, d11))
  {
    return false;
  }
  const double d0 = d00 + u * (d10 - d00);
  const double d1 = d01 + u * (d11 - d01);
  tsdf_out = d0 + v * (d1 - d0);
  if (grad_out != nullptr) {
    const double gx = ((1.0 - v) * (d10 - d00) + v * (d11 - d01)) * inv_res_;
    const double gy = ((1.0 - u) * (d01 - d00) + u * (d11 - d10)) * inv_res_;
    *grad_out = Eigen::Vector2d(gx, gy);
  }
  return true;
}

OccupancyGrid SparseTsdf2D::exportToOccupancyGrid(bool permanent_only) const
{
  OccupancyGrid og;
  og.resolution = cfg_.resolution_m;
  if (chunks_.empty() || max_gx_ < min_gx_) {
    return og;
  }
  og.width = max_gx_ - min_gx_ + 1;
  og.height = max_gy_ - min_gy_ + 1;
  og.origin_x = static_cast<double>(min_gx_) * cfg_.resolution_m;
  og.origin_y = static_cast<double>(min_gy_) * cfg_.resolution_m;
  og.cells.assign(static_cast<std::size_t>(og.width) * og.height, -1);

  const double surf_band = 0.75 * cfg_.resolution_m;
  for (const auto & kv : chunks_) {
    const std::int32_t cx = static_cast<std::int32_t>(kv.first >> 32);
    const std::int32_t cy = static_cast<std::int32_t>(kv.first & 0xFFFFFFFFu);
    for (int ly = 0; ly < kChunkSize; ++ly) {
      const int gy = cy * kChunkSize + ly;
      if (gy < min_gy_ || gy > max_gy_) {continue;}
      for (int lx = 0; lx < kChunkSize; ++lx) {
        const int gx = cx * kChunkSize + lx;
        if (gx < min_gx_ || gx > max_gx_) {continue;}
        double val = 0.0;
        if (!sampleCellTsdf(gx, gy, permanent_only, val)) {continue;}
        const std::size_t idx =
          static_cast<std::size_t>(gy - min_gy_) * static_cast<std::size_t>(og.width) +
          static_cast<std::size_t>(gx - min_gx_);
        if (std::abs(val) <= surf_band) {
          og.cells[idx] = 100;
        } else if (val > surf_band) {
          og.cells[idx] = 0;
        }
      }
    }
  }
  return og;
}

std::size_t SparseTsdf2D::memoryBytes() const
{
  return chunks_.size() * (sizeof(std::uint64_t) + sizeof(Chunk8x8) + 16u);
}

std::size_t SparseTsdf2D::denseEquivalentBytes() const
{
  if (max_gx_ < min_gx_ || max_gy_ < min_gy_) {
    return 0u;
  }
  const std::size_t w = static_cast<std::size_t>(max_gx_ - min_gx_ + 1);
  const std::size_t h = static_cast<std::size_t>(max_gy_ - min_gy_ + 1);
  return w * h * sizeof(Cell);
}

}  // namespace sloc
