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

#include "scan_slam/mapper/sparse_tsdf_2d.hpp"

namespace sloc
{
namespace
{

TEST(SparseTsdf2DTest, HighResSparseMemorySavingsAndAnalyticalGradient)
{
  SparseTsdfConfig cfg;
  cfg.resolution_m = 0.025;
  cfg.trunc_m = 0.15;
  SparseTsdf2D tsdf(cfg);

  // 在 20m x 20m 大房间边界插入墙面扫描（中心全部空置）
  Scan wall_scan;
  for (int i = -400; i <= 400; ++i) {
    const double t = static_cast<double>(i) * 0.025;
    wall_scan.points.emplace_back(10.0, t);
    wall_scan.points.emplace_back(-10.0, t);
    wall_scan.points.emplace_back(t, 10.0);
    wall_scan.points.emplace_back(t, -10.0);
  }
  for (int k = 0; k < 8; ++k) {
    tsdf.insertScan(Pose2(0.0, 0.0, 0.0), wall_scan);
  }

  // 1) 稀疏块内存应远小于等价 2.5cm 密集网格（至少节省 5x 以上）
  EXPECT_GT(tsdf.numAllocatedChunks(), 0u);
  EXPECT_LT(tsdf.memoryBytes() * 5u, tsdf.denseEquivalentBytes());

  // 2) 墙面附近连续 TSDF 值与解析梯度方向准确（在 x=9.95 处 sdf>0 且梯度指向 -x）
  double d = 0.0;
  Eigen::Vector2d grad = Eigen::Vector2d::Zero();
  ASSERT_TRUE(tsdf.queryTsdf(9.95, 0.0, d, &grad, false));
  EXPECT_NEAR(d, 0.05, 0.03);
  EXPECT_LT(grad.x(), -0.5);
  EXPECT_NEAR(grad.y(), 0.0, 0.25);

  const auto og = tsdf.exportToOccupancyGrid(true);
  EXPECT_GT(og.width, 100);
  EXPECT_GT(og.height, 100);
}

TEST(SparseTsdf2DTest, DualLayerPreservesPermanentWallWhileDecayingDynamicObstacle)
{
  SparseTsdfConfig cfg;
  cfg.resolution_m = 0.05;
  cfg.trunc_m = 0.20;
  cfg.promote_min_weight = 5.0f;
  SparseTsdf2D tsdf(cfg);

  // 1) 8 帧稳定观测建立永久硬墙 (x = 5.0)
  Scan wall;
  for (int i = -20; i <= 20; ++i) {
    wall.points.emplace_back(5.0, static_cast<double>(i) * 0.025);
  }
  for (int k = 0; k < 8; ++k) {
    tsdf.insertScan(Pose2(0.0, 0.0, 0.0), wall);
  }

  // 2) 1 帧瞬态动态障碍物出现在 x = 2.5
  Scan dyn;
  for (int i = -5; i <= 5; ++i) {
    dyn.points.emplace_back(2.5, static_cast<double>(i) * 0.05);
  }
  tsdf.insertScan(Pose2(0.0, 0.0, 0.0), dyn);

  double d_perm = 0.0;
  EXPECT_TRUE(tsdf.queryTsdf(4.98, 0.0, d_perm, nullptr, true));
  EXPECT_FALSE(tsdf.queryTsdf(2.48, 0.0, d_perm, nullptr, true));

  // 3) 多轮瞬态衰减后，动态障碍自动清除而永久结构墙体完好保留
  for (int k = 0; k < 15; ++k) {
    tsdf.decayTransient(0.70f);
  }
  double d_dyn = 0.0;
  EXPECT_FALSE(tsdf.queryTsdf(2.48, 0.0, d_dyn, nullptr, false));
  EXPECT_TRUE(tsdf.queryTsdf(4.98, 0.0, d_perm, nullptr, true));
  EXPECT_NEAR(d_perm, 0.02, 0.04);
}

}  // namespace
}  // namespace sloc
