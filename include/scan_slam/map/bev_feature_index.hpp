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
// ============================================================================
// BevFeatureIndex —— 纯 C++20 局部地图 BEV 二值特征检索树（MapClosures 思路）
//
// 面向超大规模场景（万平大仓/重复货架/大外环）实现 O(log N) 毫秒级闭环召回：
//   1. 从子图占据栅格提取结构张量角点关键点 + 质心主方向；
//   2. 计算 64-bit 旋转不变局部二值描述子（rBRIEF-64，单指令 popcount 汉明距）；
//   3. 自相似剪枝（Self-Similarity Pruning）：剔除同子图内重复货架/走廊特征，
//      抑制感知歧义（perceptual aliasing）；
//   4. HBST（Hamming Binary Search Tree）二值特征检索树 + 2 点几何一致性 RANSAC，
//      直接解出 SE(2) 相对位姿初值，绕开耗时 360° B&B 穷搜。
// ============================================================================
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "scan_slam/common/se2.hpp"
#include "scan_slam/map/submap_grid.hpp"

namespace sloc
{

struct BevKeypoint
{
  int submap_id{-1};
  double wx{0.0};
  double wy{0.0};
  double orientation{0.0};
  std::uint64_t desc{0u};
};

struct BevMatchResult
{
  int submap_id{-1};
  int inliers{0};
  int raw_matches{0};
  // 将查询子图坐标系中的点映射到命中候选子图坐标系的刚体变换 T_{cand <- query}
  Pose2 T_cand_from_query{};
};

struct BevIndexConfig
{
  int max_keypoints_per_submap{48};
  double nms_radius_m{0.50};
  int self_sim_max_hamming{5};      // 同子图内汉明距 <= 该值视为自相似重复特征
  int self_sim_max_neighbors{4};     // 同子图内自相似近邻 >= 该值则剪除
  int match_max_hamming{16};         // 跨子图匹配最大汉明距（64-bit 中 <=16 即 >=75% 一致）
  int min_ransac_inliers{5};         // SE(2) 几何一致内点数下限
  double ransac_inlier_dist_m{0.25};
  int hbst_leaf_capacity{16};
  int hbst_max_depth{12};
};

class BevFeatureIndex
{
public:
  explicit BevFeatureIndex(BevIndexConfig cfg = {});

  // 从 SubmapGrid 提取经自相似剪枝后的旋转不变 64-bit BEV 局部关键点
  std::vector<BevKeypoint> extract(const SubmapGrid & grid, int submap_id) const;

  // 注册一个已冻结子图（内部按需延迟重建平衡 HBST 检索树）
  void addSubmap(int submap_id, const SubmapGrid & grid);
  void addSubmapFeatures(int submap_id, std::vector<BevKeypoint> features);

  // 移除已淘汰子图（配合 Lifelong 终身建图淘汰机制）
  void removeSubmap(int submap_id);

  void clear();
  std::size_t numIndexedSubmaps() const {return submap_count_;}
  std::size_t numIndexedFeatures() const {return features_.size();}

  // 查询局部地图 BEV 特征并返回按 RANSAC 几何内点数降序排列的 Top-K 闭环候选与 SE(2) 初值
  std::vector<BevMatchResult> query(
    const std::vector<BevKeypoint> & query_kps,
    int max_candidate_submap_id,
    int max_results = 3) const;

private:
  struct HbstNode
  {
    int split_bit{-1};  // -1 表示叶节点
    std::unique_ptr<HbstNode> left;
    std::unique_ptr<HbstNode> right;
    std::vector<std::size_t> leaf_indices;
  };

  void rebuildTreeIfNeeded() const;
  std::unique_ptr<HbstNode> buildNode(
    std::vector<std::size_t> indices, int depth, std::uint64_t used_bits_mask) const;
  void searchTree(
    const HbstNode * node, std::uint64_t desc, int max_hamming,
    int max_submap_id, std::vector<std::pair<std::size_t, int>> & out) const;

  BevIndexConfig cfg_{};
  std::vector<BevKeypoint> features_;
  std::size_t submap_count_{0};
  mutable bool tree_dirty_{true};
  mutable std::unique_ptr<HbstNode> root_;
};

}  // namespace sloc
