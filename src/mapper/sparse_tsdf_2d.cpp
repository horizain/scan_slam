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

#include "scan_slam/map/sparse_tsdf_2d.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sloc {

SparseTsdf2D::SparseTsdf2D(const SparseTsdfConfig& cfg)
    : cfg_(cfg), inv_res_(1.0 / std::max(0.005, cfg.resolution_m)) {
  cfg_.resolution_m = std::max(0.005, cfg_.resolution_m);
  cfg_.trunc_m = std::max(cfg_.resolution_m, cfg_.trunc_m);
  cfg_.max_weight = std::max(1.0f, cfg_.max_weight);
  cfg_.permanent_erase_scale = std::clamp(cfg_.permanent_erase_scale, 0.0f, 1.0f);
}

std::uint64_t SparseTsdf2D::packChunkKey(std::int32_t cx, std::int32_t cy) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx)) << 32) |
         static_cast<std::uint64_t>(static_cast<std::uint32_t>(cy));
}

int SparseTsdf2D::floorDivChunk(int g) {
  return (g >= 0) ? (g >> kChunkShift)
                  : -(static_cast<int>(static_cast<unsigned>(-(g + 1)) >> kChunkShift) + 1);
}

bool SparseTsdf2D::evalCellValue(const Cell& c, bool permanent_only, double& val_out) {
  if (permanent_only) {
    if (c.perm_w <= 0.0f) {
      return false;
    }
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

void SparseTsdf2D::clear() {
  decltype(chunks_)().swap(chunks_);
  min_gx_ = 0;
  max_gx_ = -1;
  min_gy_ = 0;
  max_gy_ = -1;
}

void SparseTsdf2D::updateCellWeighted(int gx, int gy, float sdf_m, float weight,
                                      bool is_surface_hit) {
  if (!std::isfinite(sdf_m) || !std::isfinite(weight) || weight <= 0.0f) {
    return;
  }
  weight = std::min(weight, cfg_.max_weight);
  const int cx = floorDivChunk(gx);
  const int cy = floorDivChunk(gy);
  const int lx = gx - cx * kChunkSize;
  const int ly = gy - cy * kChunkSize;
  auto& chunk = chunks_[packChunkKey(cx, cy)];
  Cell& c = chunk.cells[static_cast<std::size_t>(ly * kChunkSize + lx)];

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

  // 1) 更新半静态/动态层（快速跟踪环境变化，使用真实分母避免满权过缩放）
  const float t_denom = c.trans_w + weight;
  c.trans_tsdf = (c.trans_tsdf * c.trans_w + clamped * weight) / t_denom;
  c.trans_w = std::min(cfg_.max_weight, t_denom);

  // 2) 更新永久结构层：仅当表面稳定命中达标后晋升，穿透擦除受阻尼保护
  if (c.perm_w > 0.0f) {
    const float w_inc =
        (is_surface_hit || clamped <= 0.0f) ? weight : (weight * cfg_.permanent_erase_scale);
    if (w_inc > 0.0f) {
      const float p_denom = c.perm_w + w_inc;
      c.perm_tsdf = (c.perm_tsdf * c.perm_w + clamped * w_inc) / p_denom;
      c.perm_w = std::min(cfg_.max_weight, p_denom);
    }
  } else if (is_surface_hit && c.trans_w >= cfg_.promote_min_weight &&
             std::abs(c.trans_tsdf) <= static_cast<float>(cfg_.resolution_m) * 1.5f) {
    c.perm_tsdf = c.trans_tsdf;
    c.perm_w = c.trans_w;
  }
}

void SparseTsdf2D::updateCell(int gx, int gy, float sdf_m, bool is_surface_hit) {
  updateCellWeighted(gx, gy, sdf_m, 1.0f, is_surface_hit);
}

void SparseTsdf2D::eraseDynamicCell(int gx, int gy, float erase_weight) {
  if (!std::isfinite(erase_weight) || erase_weight <= 0.0f || chunks_.empty()) {
    return;
  }
  erase_weight = std::min(erase_weight, cfg_.max_weight);
  const int cx = floorDivChunk(gx);
  const int cy = floorDivChunk(gy);
  const auto it = chunks_.find(packChunkKey(cx, cy));
  if (it == chunks_.end()) {
    return;
  }
  const int lx = gx - cx * kChunkSize;
  const int ly = gy - cy * kChunkSize;
  Cell& c = it->second.cells[static_cast<std::size_t>(ly * kChunkSize + lx)];
  const float tau = static_cast<float>(cfg_.trunc_m);

  if (c.trans_w > 0.0f && c.trans_tsdf < tau) {
    const float denom = c.trans_w + erase_weight;
    c.trans_tsdf = (c.trans_tsdf * c.trans_w + tau * erase_weight) / denom;
    c.trans_w = std::min(cfg_.max_weight, denom);
  }
  if (c.perm_w > 0.0f && c.perm_tsdf < tau) {
    const float w_p = erase_weight * cfg_.permanent_erase_scale;
    if (w_p > 0.0f) {
      const float denom = c.perm_w + w_p;
      c.perm_tsdf = (c.perm_tsdf * c.perm_w + tau * w_p) / denom;
      c.perm_w = std::min(cfg_.max_weight, denom);
    }
  }
}

void SparseTsdf2D::insertScan(const Pose2& pose_in_map, const Scan& scan) {
  const double cs = std::cos(pose_in_map.theta);
  const double sn = std::sin(pose_in_map.theta);
  const double tau = cfg_.trunc_m;
  const double step = 0.75 * cfg_.resolution_m;
  const bool has_origins = (scan.origins.size() == scan.points.size());

  for (std::size_t i = 0; i < scan.points.size(); ++i) {
    const auto& pt = scan.points[i];
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    const Vec2 orig_b = has_origins ? scan.origins[i] : Vec2::Zero();
    if (!std::isfinite(orig_b.x()) || !std::isfinite(orig_b.y())) {
      continue;
    }
    const double ox = pose_in_map.x + cs * orig_b.x() - sn * orig_b.y();
    const double oy = pose_in_map.y + sn * orig_b.x() + cs * orig_b.y();
    const double wx = pose_in_map.x + cs * pt.x() - sn * pt.y();
    const double wy = pose_in_map.y + sn * pt.x() + cs * pt.y();
    const double dx = wx - ox;
    const double dy = wy - oy;
    const double r = std::hypot(dx, dy);
    if (!std::isfinite(r) || r < 0.05 || r > cfg_.max_range_m) {
      continue;
    }
    const double inv_r = 1.0 / r;
    const double ux = dx * inv_r;
    const double uy = dy * inv_r;

    // 仅在 [r - tau, r + tau] 窄带内采样并分配稀疏块，零空闲区内存浪费
    const double s_start = std::max(0.0, r - tau);
    const double s_end = r + tau;
    for (double s = s_start; s <= s_end + 1e-9; s += step) {
      const double px = ox + ux * s;
      const double py = oy + uy * s;
      const int gx = static_cast<int>(std::floor(px * inv_res_));
      const int gy = static_cast<int>(std::floor(py * inv_res_));
      const double cx = (static_cast<double>(gx) + 0.5) * cfg_.resolution_m;
      const double cy = (static_cast<double>(gy) + 0.5) * cfg_.resolution_m;
      const double proj = (cx - ox) * ux + (cy - oy) * uy;
      const float sdf = static_cast<float>(r - proj);
      const bool surface_hit = std::abs(sdf) <= static_cast<float>(cfg_.resolution_m) * 1.5f;
      updateCell(gx, gy, sdf, surface_hit);
    }
  }
}

void SparseTsdf2D::decayTransient(float decay_factor) {
  const float f = std::clamp(decay_factor, 0.0f, 1.0f);
  for (auto& kv : chunks_) {
    for (auto& c : kv.second.cells) {
      c.trans_w *= f;
      if (c.trans_w < 0.25f) {
        c.trans_w = 0.0f;
        c.trans_tsdf = 0.0f;
      }
    }
  }
}

bool SparseTsdf2D::sampleCellTsdf(int gx, int gy, bool permanent_only, double& val_out) const {
  const int cx = floorDivChunk(gx);
  const int cy = floorDivChunk(gy);
  const auto it = chunks_.find(packChunkKey(cx, cy));
  if (it == chunks_.end()) {
    return false;
  }
  const int lx = gx - cx * kChunkSize;
  const int ly = gy - cy * kChunkSize;
  const Cell& c = it->second.cells[static_cast<std::size_t>(ly * kChunkSize + lx)];
  return evalCellValue(c, permanent_only, val_out);
}

bool SparseTsdf2D::sampleCell(int gx, int gy, double& val_out, bool permanent_only) const {
  return sampleCellTsdf(gx, gy, permanent_only, val_out);
}

bool SparseTsdf2D::samplePatch4x4(int gx0, int gy0, double out[4][4], bool permanent_only) const {
  if (chunks_.empty()) {
    return false;
  }
  const int cx0 = floorDivChunk(gx0);
  const int cy0 = floorDivChunk(gy0);
  const int cx1 = floorDivChunk(gx0 + 3);
  const int cy1 = floorDivChunk(gy0 + 3);

  // 快路径：整个 4x4 模板位于同一个 8x8 稀疏块内，仅需 1 次哈希查找
  if (cx0 == cx1 && cy0 == cy1) {
    const auto it = chunks_.find(packChunkKey(cx0, cy0));
    if (it == chunks_.end()) {
      return false;
    }
    const auto& cells = it->second.cells;
    const int lx0 = gx0 - cx0 * kChunkSize;
    const int ly0 = gy0 - cy0 * kChunkSize;
    for (int r = 0; r < 4; ++r) {
      const int row_base = (ly0 + r) * kChunkSize + lx0;
      for (int c = 0; c < 4; ++c) {
        if (!evalCellValue(cells[static_cast<std::size_t>(row_base + c)], permanent_only,
                           out[r][c])) {
          return false;
        }
      }
    }
    return true;
  }

  // 跨块边界：最多查找 2x2 个相邻块并缓存指针
  const Chunk8x8* ch[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  const int nx = (cx1 != cx0) ? 2 : 1;
  const int ny = (cy1 != cy0) ? 2 : 1;
  for (int by = 0; by < ny; ++by) {
    for (int bx = 0; bx < nx; ++bx) {
      const auto it = chunks_.find(packChunkKey(cx0 + bx, cy0 + by));
      if (it == chunks_.end()) {
        return false;
      }
      ch[by][bx] = &it->second;
    }
  }
  const int base_x = cx0 * kChunkSize;
  const int base_y = cy0 * kChunkSize;
  for (int r = 0; r < 4; ++r) {
    const int dy = (gy0 + r) - base_y;
    const int by = (dy >= kChunkSize) ? 1 : 0;
    const int ly = dy - by * kChunkSize;
    for (int c = 0; c < 4; ++c) {
      const int dx = (gx0 + c) - base_x;
      const int bx = (dx >= kChunkSize) ? 1 : 0;
      const int lx = dx - bx * kChunkSize;
      const Cell& cell = ch[by][bx]->cells[static_cast<std::size_t>(ly * kChunkSize + lx)];
      if (!evalCellValue(cell, permanent_only, out[r][c])) {
        return false;
      }
    }
  }
  return true;
}

bool SparseTsdf2D::samplePatch2x2(int gx0, int gy0, double& d00, double& d10, double& d01,
                                  double& d11, bool permanent_only) const {
  if (chunks_.empty()) {
    return false;
  }
  const int cx0 = floorDivChunk(gx0);
  const int cy0 = floorDivChunk(gy0);
  const int cx1 = floorDivChunk(gx0 + 1);
  const int cy1 = floorDivChunk(gy0 + 1);

  if (cx0 == cx1 && cy0 == cy1) {
    const auto it = chunks_.find(packChunkKey(cx0, cy0));
    if (it == chunks_.end()) {
      return false;
    }
    const auto& cells = it->second.cells;
    const int lx = gx0 - cx0 * kChunkSize;
    const int ly = gy0 - cy0 * kChunkSize;
    const std::size_t i00 = static_cast<std::size_t>(ly * kChunkSize + lx);
    const std::size_t i10 = i00 + 1u;
    const std::size_t i01 = i00 + static_cast<std::size_t>(kChunkSize);
    const std::size_t i11 = i01 + 1u;
    return evalCellValue(cells[i00], permanent_only, d00) &&
           evalCellValue(cells[i10], permanent_only, d10) &&
           evalCellValue(cells[i01], permanent_only, d01) &&
           evalCellValue(cells[i11], permanent_only, d11);
  }

  return sampleCellTsdf(gx0, gy0, permanent_only, d00) &&
         sampleCellTsdf(gx0 + 1, gy0, permanent_only, d10) &&
         sampleCellTsdf(gx0, gy0 + 1, permanent_only, d01) &&
         sampleCellTsdf(gx0 + 1, gy0 + 1, permanent_only, d11);
}

bool SparseTsdf2D::queryTsdf(double wx, double wy, double& tsdf_out, Eigen::Vector2d* grad_out,
                             bool permanent_only) const {
  const double fx = wx * inv_res_ - 0.5;
  const double fy = wy * inv_res_ - 0.5;
  const int x0 = static_cast<int>(std::floor(fx));
  const int y0 = static_cast<int>(std::floor(fy));
  const double u = fx - static_cast<double>(x0);
  const double v = fy - static_cast<double>(y0);

  double d00 = 0.0, d10 = 0.0, d01 = 0.0, d11 = 0.0;
  if (!samplePatch2x2(x0, y0, d00, d10, d01, d11, permanent_only)) {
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

void SparseTsdf2D::quantizeToDenseI8(int origin_gx, int origin_gy, int width, int height,
                                     std::vector<std::int8_t>& out_i8, bool permanent_only) const {
  if (width <= 0 || height <= 0 || chunks_.empty() || cfg_.trunc_m <= 1e-6) {
    out_i8.clear();
    return;
  }
  const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  out_i8.assign(n, static_cast<std::int8_t>(-128));
  const double inv_tau = 127.0 / cfg_.trunc_m;
  const int max_gx = origin_gx + width - 1;
  const int max_gy = origin_gy + height - 1;

  for (const auto& kv : chunks_) {
    const std::int32_t cx = static_cast<std::int32_t>(kv.first >> 32);
    const std::int32_t cy = static_cast<std::int32_t>(kv.first & 0xFFFFFFFFu);
    const int base_gx = cx * kChunkSize;
    const int base_gy = cy * kChunkSize;
    if (base_gx + kChunkSize - 1 < origin_gx || base_gx > max_gx ||
        base_gy + kChunkSize - 1 < origin_gy || base_gy > max_gy) {
      continue;
    }
    const auto& cells = kv.second.cells;
    for (int ly = 0; ly < kChunkSize; ++ly) {
      const int gy = base_gy + ly;
      if (gy < origin_gy || gy > max_gy) {
        continue;
      }
      const std::size_t row_off =
          static_cast<std::size_t>(gy - origin_gy) * static_cast<std::size_t>(width);
      for (int lx = 0; lx < kChunkSize; ++lx) {
        const int gx = base_gx + lx;
        if (gx < origin_gx || gx > max_gx) {
          continue;
        }
        double val = 0.0;
        if (!evalCellValue(cells[static_cast<std::size_t>(ly * kChunkSize + lx)], permanent_only,
                           val)) {
          continue;
        }
        const int q = static_cast<int>(std::lround(val * inv_tau));
        out_i8[row_off + static_cast<std::size_t>(gx - origin_gx)] =
            static_cast<std::int8_t>(std::clamp(q, -127, 127));
      }
    }
  }
}

OccupancyGrid SparseTsdf2D::exportToOccupancyGrid(bool permanent_only) const {
  OccupancyGrid og;
  og.resolution = cfg_.resolution_m;
  if (chunks_.empty() || max_gx_ < min_gx_) {
    return og;
  }
  og.width = max_gx_ - min_gx_ + 1;
  og.height = max_gy_ - min_gy_ + 1;
  og.origin_x = static_cast<double>(min_gx_) * cfg_.resolution_m;
  og.origin_y = static_cast<double>(min_gy_) * cfg_.resolution_m;
  og.cells.assign(static_cast<std::size_t>(og.width) * static_cast<std::size_t>(og.height), -1);

  const double surf_band = 0.75 * cfg_.resolution_m;
  for (const auto& kv : chunks_) {
    const std::int32_t cx = static_cast<std::int32_t>(kv.first >> 32);
    const std::int32_t cy = static_cast<std::int32_t>(kv.first & 0xFFFFFFFFu);
    const auto& cells = kv.second.cells;
    for (int ly = 0; ly < kChunkSize; ++ly) {
      const int gy = cy * kChunkSize + ly;
      if (gy < min_gy_ || gy > max_gy_) {
        continue;
      }
      for (int lx = 0; lx < kChunkSize; ++lx) {
        const int gx = cx * kChunkSize + lx;
        if (gx < min_gx_ || gx > max_gx_) {
          continue;
        }
        double val = 0.0;
        if (!evalCellValue(cells[static_cast<std::size_t>(ly * kChunkSize + lx)], permanent_only,
                           val)) {
          continue;
        }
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

std::size_t SparseTsdf2D::memoryBytes() const {
  if (chunks_.empty()) {
    return 0u;
  }
  return chunks_.size() * (sizeof(std::uint64_t) + sizeof(Chunk8x8) + 24u) +
         chunks_.bucket_count() * sizeof(void*);
}

std::size_t SparseTsdf2D::denseEquivalentBytes() const {
  if (max_gx_ < min_gx_ || max_gy_ < min_gy_) {
    return 0u;
  }
  const std::size_t w = static_cast<std::size_t>(max_gx_ - min_gx_ + 1);
  const std::size_t h = static_cast<std::size_t>(max_gy_ - min_gy_ + 1);
  return w * h * sizeof(Cell);
}

}  // namespace sloc
