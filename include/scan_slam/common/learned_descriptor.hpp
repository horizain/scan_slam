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
#include <vector>

#include "scan_slam/common/se2.hpp"

namespace sloc
{

constexpr std::size_t kLearnedDescDim = 64u;
using LearnedDesc64 = std::array<float, kLearnedDescDim>;

// 面向边缘 NPU（如 RK3588 RKNN / ONNX Runtime）的 64 维全局描述子提取抽象接口：
// 默认提供纯 C++20 零依赖的极坐标傅里叶幅值旋转不变后端，部署端可无缝替换为 NPU 模型。
class LearnedDescriptorBackend
{
public:
  virtual ~LearnedDescriptorBackend() = default;
  virtual bool extract(const Scan & scan, LearnedDesc64 & out_desc) const = 0;
};

// 内置纯 C++20 旋转不变 64D BEV 描述子后端（8 径向环 x 8 阶角向傅里叶幅值 |F_k|，L2 归一化）
class PolarFourierDescriptorBackend : public LearnedDescriptorBackend
{
public:
  explicit PolarFourierDescriptorBackend(double max_range_m = 20.0);
  bool extract(const Scan & scan, LearnedDesc64 & out_desc) const override;

private:
  double max_range_m_{20.0};
};

struct PlaceMatch
{
  int place_id{-1};
  Pose2 pose{};
  double similarity{0.0};
};

// 64 维归一化描述子 Top-K 召回索引（用于大场景回环与冷启动毫秒级全局检索）
class LearnedDescriptorIndex
{
public:
  void addPlace(int place_id, const Pose2 & pose, const LearnedDesc64 & desc);
  std::vector<PlaceMatch> queryTopK(const LearnedDesc64 & query_desc, std::size_t k = 5u) const;
  std::size_t size() const {return entries_.size();}
  void clear() {entries_.clear();}

private:
  struct Entry
  {
    int place_id{-1};
    Pose2 pose{};
    LearnedDesc64 desc{};
  };
  std::vector<Entry> entries_;
};

// 轻量语义地标类别（可由 RK3588 NPU 检测器或几何规则提取）
enum class LandmarkKind : std::uint8_t
{
  kUnknown = 0,
  kDoorway = 1,
  kPillar = 2,
  kDock = 3,
  kRackEnd = 4,
  kElevator = 5
};

struct SemanticLandmark
{
  LandmarkKind kind{LandmarkKind::kUnknown};
  double x{0.0};
  double y{0.0};
  double confidence{1.0};
};

// 语义地标星座一致性打分器：用于在对称走廊中确定性区分几何近似的多个候选位姿
class SemanticLandmarkMatcher
{
public:
  static double scoreCandidatePose(
    const Pose2 & cand_pose,
    const std::vector<SemanticLandmark> & scan_landmarks,
    const std::vector<SemanticLandmark> & map_landmarks,
    double gate_m = 0.60);
};

}  // namespace sloc
