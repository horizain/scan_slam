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
// IntensityLoopIndex —— 冻结子图反射纹理转折点索引与 2-Point SE(2) RANSAC 回环初值生成器
//
// 设计原则（零第三方依赖，纯 C++20）：
//   · 冻结子图时从 IntensityLayer2D 提取稳定强度转折点（坐标 + 切向 + 16 维局部 Z-score
//     短纹理描述子），可在后台 AsyncLoopWorker 线程提取，避免占用前端主锁；
//   · 查询时同时支持正序与反序描述子匹配（兼容双向回访），对空间分离对应点对执行
//     2-Point SE(2) RANSAC 求解 T_target_query，并保留主峰与最佳竞争峰（competing hint）；
//   · 对全图反复出现的常见纹理自动降低检索权重（IDF 抑制），防止重复墙面误匹配。
// ============================================================================
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "scan_slam/common/se2.hpp"
#include "scan_slam/mapper/submap_grid.hpp"

namespace sloc
{

struct IntensityLoopConfig
{
  int max_features_per_submap{48};    // 每张子图最多保留的强度转折点数（Lite 可下调至 24）
  double min_gradient{10.0};          // 强度转折点最小梯度阈值
  double min_pair_sep_m{0.80};        // 2-Point RANSAC 对应点对最小空间间距 (m)
  double inlier_dist_m{0.25};         // RANSAC 内点几何残差门限 (m)
  int min_inliers{3};                 // 输出 SE(2) 初值所需最少内点数
  double min_desc_ncc{0.65};          // 局部短纹理描述子匹配最低 NCC
  double competing_sep_m{0.60};       // 竞争峰与主峰最小平移间距 (m)
  int max_candidates{3};              // 每次查询最多返回的带初值历史子图数
};

struct IntensityKeypoint
{
  double x{0.0};
  double y{0.0};
  double tangent_rad{0.0};
  double strength{0.0};
  std::array<float, 16> desc{};       // 沿切向 [-0.8m, +0.8m] 采样的局部 Z-score 短纹理
};

struct IntensitySubmapFeatures
{
  int submap_id{-1};
  std::vector<IntensityKeypoint> keypoints;
  std::uint64_t grid_generation{1};
};

struct IntensityLoopMatch
{
  int submap_id{-1};
  int inlier_count{0};
  double score{0.0};
  Pose2 T_target_query{};             // 查询子图系 → 目标历史子图系 SE(2) 初值
  bool has_competing_hint{false};
  Pose2 competing_T_target_query{};   // 竞争峰初值（供 fine_matcher 复核排除重复走廊）
  int competing_inlier_count{0};
};

class IntensityLoopIndex
{
public:
  explicit IntensityLoopIndex(IntensityLoopConfig cfg = {});

  // 从子图 2D 强度层提取稳定强度转折点（纯只读操作，可在后台线程调用）
  static IntensitySubmapFeatures extract(
    int submap_id, const SubmapGrid & grid, const IntensityLoopConfig & cfg = {});

  // 将提取好的特征注册进全图索引（支持 Lifelong removeSubmap）
  void addFeatures(IntensitySubmapFeatures feats);
  void addSubmap(int submap_id, const SubmapGrid & grid);
  void removeSubmap(int submap_id);
  void clear();

  std::size_t numIndexedSubmaps() const {return submaps_.size();}
  const IntensityLoopConfig & config() const {return cfg_;}

  // 查询与当前活跃子图特征匹配的历史子图，输出带方向 SE(2) 初值与竞争峰
  std::vector<IntensityLoopMatch> query(
    const IntensitySubmapFeatures & query_feats,
    int max_submap_id,
    int max_results = 3) const;

private:
  IntensityLoopConfig cfg_{};
  std::unordered_map<int, IntensitySubmapFeatures> submaps_;
};

}  // namespace sloc
