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

#include <cstdint>
#include <memory>
#include <vector>

#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/map/submap_grid.hpp"

namespace sloc
{

struct GlobalMapSubmapSlice
{
  std::shared_ptr<const SubmapGrid> immutable_grid;
  std::vector<std::uint8_t> copied_prob_u8;
  int width{0};
  int height{0};
  double origin_x{0.0};
  double origin_y{0.0};
  double resolution{0.05};
  Pose2 sm_to_world{};
  std::uint64_t grid_generation{1};
};

struct GlobalMapSnapshot
{
  std::uint64_t version{0};
  double resolution{0.05};
  double occ_thresh{0.65};
  double free_thresh{0.25};
  std::vector<GlobalMapSubmapSlice> slices;
};

struct FrozenGlobalMapCache
{
  std::uint64_t signature{0};
  double resolution{0.05};
  double occ_thresh{0.65};
  double free_thresh{0.25};
  int min_ix{0};
  int min_iy{0};
  int width{0};
  int height{0};
  std::vector<float> sum_lo;
  std::vector<float> sum_w;
  std::vector<std::int8_t> cells;

  void clear()
  {
    signature = 0u;
    min_ix = 0;
    min_iy = 0;
    width = 0;
    height = 0;
    sum_lo.clear();
    sum_w.clear();
    cells.clear();
  }
};

// 将子图切片快照拼接为全局占据栅格地图（供建图与定位 Atlas 共同复用）
OccupancyGrid build_global_map_from_snapshot(const GlobalMapSnapshot & snap);
OccupancyGrid build_global_map_from_snapshot(
  const GlobalMapSnapshot & snap,
  FrozenGlobalMapCache * frozen_cache,
  bool * cache_hit_out);

}  // namespace sloc
