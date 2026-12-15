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

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "scan_slam/map/submap_grid.hpp"

namespace sloc
{

// 将定位 lifelong 阶段累积的脏子图替换项与会话子图补丁持久化回 .ssmap 会话文件
bool commit_ssmap_lifelong_patches(
  const std::string & in_ssmap_path,
  const std::string & out_ssmap_path,
  const std::vector<std::pair<int, std::shared_ptr<const SubmapGrid>>> & dirty_submaps,
  const SubmapGrid * session_submap,
  double blend_alpha,
  const SubmapGrid::LifelongMergeOptions & opt,
  std::string & err);

}  // namespace sloc
