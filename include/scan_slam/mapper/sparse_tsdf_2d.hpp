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

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include <Eigen/Core>

#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/se2.hpp"

namespace sloc
{

struct SparseTsdfConfig
{
  double resolution_m{0.025};          // 默认 2.5 cm 亚厘米级连续墙面精度
  double trunc_m{0.15};                // 窄带 TSDF 截断距离 (±m)
  double max_range_m{30.0};
  float promote_min_weight{6.0f};      // 表面累计命中权重达标后晋升至永久结构层
  float max_weight{40.0f};
  float permanent_erase_scale{0.10f};  // 动态遮挡穿透对永久结构层的阻尼系数
};

// 稀疏 8x8 哈希块 2D TSDF + 双层持久性子图（结构硬墙层 vs 半静态/动态层）
// 仅在激光击中的窄带分配 8x8 块，大场地高分辨率下内存较密集栅格缩减 3-10x。
class SparseTsdf2D
{
public:
  static constexpr int kChunkSize = 8;
  static constexpr int kChunkShift = 3;
  static constexpr int kChunkMask = kChunkSize - 1;
  static constexpr int kChunkCells = kChunkSize * kChunkSize;

  struct Cell
  {
    float perm_tsdf{0.0f};
    float perm_w{0.0f};
    float trans_tsdf{0.0f};
    float trans_w{0.0f};
  };

  struct Chunk8x8
  {
    std::array<Cell, kChunkCells> cells{};
  };

  explicit SparseTsdf2D(const SparseTsdfConfig & cfg = SparseTsdfConfig{});

  // 将一帧激光扫描融入稀疏双层 TSDF（仅分配窄带命中的 8x8 块）
  void insertScan(const Pose2 & pose_in_map, const Scan & scan);

  // 对半静态/动态层施加时间衰减（不影响永久结构硬墙层）
  void decayTransient(float decay_factor = 0.85f);

  // 双线性插值查询世界坐标 (wx, wy) 处的连续 TSDF 值及解析梯度
  bool queryTsdf(
    double wx, double wy,
    double & tsdf_out,
    Eigen::Vector2d * grad_out = nullptr,
    bool permanent_only = false) const;

  // 导出 ROS 兼容占据栅格（支持仅导出永久结构层或全量双层）
  OccupancyGrid exportToOccupancyGrid(bool permanent_only = false) const;

  std::size_t numAllocatedChunks() const {return chunks_.size();}
  std::size_t memoryBytes() const;
  std::size_t denseEquivalentBytes() const;
  double resolution() const {return cfg_.resolution_m;}
  bool empty() const {return chunks_.empty();}
  void clear();

private:
  static std::uint64_t packChunkKey(std::int32_t cx, std::int32_t cy);
  static int floorDivChunk(int g);
  bool sampleCellTsdf(int gx, int gy, bool permanent_only, double & val_out) const;
  void updateCell(int gx, int gy, float sdf_m, bool is_surface_hit);

  SparseTsdfConfig cfg_{};
  double inv_res_{40.0};
  std::unordered_map<std::uint64_t, Chunk8x8> chunks_;
  int min_gx_{0};
  int max_gx_{-1};
  int min_gy_{0};
  int max_gy_{-1};
};

}  // namespace sloc
