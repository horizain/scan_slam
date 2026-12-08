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
// SubmapAtlas —— 只读子图图集（直接消费 .ssmap 会话文件，供定位前端零拷贝复用）
//
// 面向超现代建图/定位一体化架构：
//   · 直接加载 .ssmap（兼容 v1 与含 1B/格量化 TSDF 的 v2），校验 FNV-1a CRC；
//   · 维护 2D 空间哈希（O(1) 路由当前位姿命中的最优局部先验子图，常驻 L2 Cache）；
//   · 预构建子图级 BevFeatureIndex（HBST 二值特征树 + RANSAC），支撑 O(log M) 冷启动召回；
//   · 按需一键拼接全局 OccupancyGrid / MapField，无缝兼容射线物理校验、语义区与 B&B 兜底。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/mapper/bev_feature_index.hpp"
#include "scan_slam/mapper/submap_grid.hpp"

namespace sloc
{

struct AtlasSubmap
{
  int id{0};
  int anchor_kf_id{0};
  Pose2 anchor_pose_at_creation{};
  Pose2 sm_to_world{};
  Pose2 world_to_sm{};
  Vec2 center_world{Vec2::Zero()};
  double radius_m{0.0};
  std::shared_ptr<const SubmapGrid> grid;
};

class SubmapAtlas
{
public:
  SubmapAtlas() = default;

  // 从 .ssmap 二进制会话文件加载只读子图图集（兼容 v1/v2，自动构建空间哈希与 BEV 索引）
  static std::shared_ptr<SubmapAtlas> loadFromSsmap(
    const std::string & ssmap_path,
    std::string & err,
    bool build_bev_index = true);

  bool empty() const {return submaps_.empty();}
  std::size_t numSubmaps() const {return submaps_.size();}
  double resolution() const {return resolution_;}
  const std::vector<AtlasSubmap> & submaps() const {return submaps_;}
  const BevFeatureIndex & bevIndex() const {return bev_index_;}

  // O(1) 空间哈希路由：返回覆盖 world_pose 且距离中心最近的先验子图（优先含 TSDF 的子图）
  const AtlasSubmap * findBestSubmap(
    const Pose2 & world_pose, double max_search_radius_m = 20.0) const;

  // 返回覆盖 world_pose 的前 max_candidates 个去重候选先验子图（按含 TSDF 优先、距离升序）
  std::vector<const AtlasSubmap *> findCandidateSubmaps(
    const Pose2 & world_pose,
    std::size_t max_candidates = 2,
    double max_search_radius_m = 20.0) const;

  // 按 ID 查找先验子图
  const AtlasSubmap * findById(int submap_id) const;

  // 利用子图级 BevFeatureIndex（HBST + RANSAC）从单帧激光直接召回世界系全局候选位姿
  std::vector<Pose2> queryGlobalCandidates(
    const Scan & scan, int max_results = 5) const;

  // 在线 Lifelong 热更新：基于写时复制将净化后的会话子图融合进重叠先验子图并刷新 BEV 索引
  std::shared_ptr<SubmapAtlas> withSessionSubmapPatch(
    const SubmapGrid & world_session_grid,
    double blend_alpha = 0.55,
    const SubmapGrid::LifelongMergeOptions & opt = SubmapGrid::LifelongMergeOptions{},
    int * updated_count_out = nullptr,
    bool * guard_tripped_out = nullptr) const;
  bool hasDirtySubmaps() const {return !dirty_submap_ids_.empty();}
  const std::vector<int> & dirtySubmapIds() const {return dirty_submap_ids_;}
  std::uint64_t lifelongPatchCount() const {return lifelong_patch_count_;}

  // 合成全局 OccupancyGrid 与 MapField（用于射线物理校验、语义区与 B&B 全局重定位兜底）
  OccupancyGrid buildGlobalOccupancyGrid() const;
  std::shared_ptr<MapField> buildGlobalMapField(
    double sigma_m = 0.20, int max_pool_levels = 1, std::size_t max_memory_mb = 0) const;

private:
  static std::int64_t bucketKey(int bx, int by);
  void buildSpatialHash();

  double resolution_{0.05};
  double spatial_cell_size_m_{8.0};
  std::vector<AtlasSubmap> submaps_;
  std::unordered_map<int, std::size_t> id_to_idx_;
  std::unordered_map<std::int64_t, std::vector<std::size_t>> spatial_hash_;
  BevFeatureIndex bev_index_{};
  std::vector<int> dirty_submap_ids_;
  std::uint64_t lifelong_patch_count_{0};
};

}  // namespace sloc
