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

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "scan_slam/common/learned_descriptor.hpp"

namespace sloc
{
namespace
{

Scan rotate_scan(const Scan & in, double angle_rad)
{
  Scan out;
  out.points.reserve(in.points.size());
  const double c = std::cos(angle_rad);
  const double s = std::sin(angle_rad);
  for (const auto & p : in.points) {
    out.points.emplace_back(c * p.x() - s * p.y(), s * p.x() + c * p.y());
  }
  return out;
}

TEST(LearnedDescriptorTest, PolarFourierDescriptorIsRotationInvariantAndRetrievesTop1)
{
  PolarFourierDescriptorBackend backend(20.0);

  // 构造两个几何结构不同的地点扫描：地点 A（L 型房间）、地点 B（窄走廊）
  Scan place_a;
  for (int i = -20; i <= 20; ++i) {
    place_a.points.emplace_back(4.0, static_cast<double>(i) * 0.15);
    place_a.points.emplace_back(static_cast<double>(i) * 0.15, 6.0);
  }
  Scan place_b;
  for (int i = -25; i <= 25; ++i) {
    place_b.points.emplace_back(static_cast<double>(i) * 0.20, 1.5);
    place_b.points.emplace_back(static_cast<double>(i) * 0.20, -1.5);
  }

  LearnedDesc64 da{}, db{}, dq{};
  ASSERT_TRUE(backend.extract(place_a, da));
  ASSERT_TRUE(backend.extract(place_b, db));
  // 将地点 A 旋转 135°（任意非正交角）后提取描述子，应与地点 A 高度一致并排名第一
  ASSERT_TRUE(backend.extract(rotate_scan(place_a, 2.3561945), dq));

  LearnedDescriptorIndex idx;
  idx.addPlace(10, Pose2(1.0, 2.0, 0.0), da);
  idx.addPlace(20, Pose2(15.0, 8.0, 0.0), db);

  const auto hits = idx.queryTopK(dq, 2u);
  ASSERT_EQ(hits.size(), 2u);
  EXPECT_EQ(hits[0].place_id, 10);
  EXPECT_GT(hits[0].similarity, 0.95);
  EXPECT_GT(hits[0].similarity, hits[1].similarity + 0.10);
}

TEST(LearnedDescriptorTest, SemanticLandmarksBreakSymmetricCorridorAmbiguity)
{
  // 地图中仅在真走廊 (x=10) 附近存在充电桩与电梯门地标，镜像假走廊 (x=3) 无此地标
  const std::vector<SemanticLandmark> map_lms = {
    {LandmarkKind::kDock, 12.0, 5.0, 1.0},
    {LandmarkKind::kElevator, 10.0, 7.0, 0.9},
  };
  const std::vector<SemanticLandmark> scan_lms = {
    {LandmarkKind::kDock, 2.0, 0.0, 1.0},
    {LandmarkKind::kElevator, 0.0, 2.0, 0.9},
  };

  const double s_true = SemanticLandmarkMatcher::scoreCandidatePose(
    Pose2(10.0, 5.0, 0.0), scan_lms, map_lms, 0.60);
  const double s_false = SemanticLandmarkMatcher::scoreCandidatePose(
    Pose2(3.0, 5.0, 0.0), scan_lms, map_lms, 0.60);

  EXPECT_GT(s_true, 0.85);
  EXPECT_DOUBLE_EQ(s_false, 0.0);
}

}  // namespace
}  // namespace sloc
