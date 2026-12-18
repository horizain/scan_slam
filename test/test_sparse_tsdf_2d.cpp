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

#include "scan_slam/map/submap_grid.hpp"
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

TEST(SparseTsdf2DTest, PromotionAtSurfaceBoundaryUsesSeparateProductRounding)
{
  SparseTsdfConfig cfg;
  cfg.resolution_m = 0.05;
  cfg.promote_min_weight = 6.0f;
  SparseTsdf2D tsdf(cfg);

  // 两次舍入后，第一个格子比 1.5 格的晋升阈值高一个 ULP，第二个恰好等于阈值。
  // 若将旧值乘权重与加新观测融合，ARM64 上两个格子的晋升结果都会反转。
  tsdf.updateCellWeighted(0, 0, 0.0759f, 5.0f, false);
  tsdf.updateCellWeighted(0, 0, 0.0705f, 1.0f, true);
  tsdf.updateCellWeighted(1, 0, 0.0944f, 6.0f, false);
  tsdf.updateCellWeighted(1, 0, -0.0414f, 1.0f, true);

  double value = 0.0;
  ASSERT_TRUE(tsdf.sampleCell(0, 0, value, false));
  EXPECT_GT(value, 0.075f);
  EXPECT_FALSE(tsdf.sampleCell(0, 0, value, true));
  ASSERT_TRUE(tsdf.sampleCell(1, 0, value, true));
  EXPECT_EQ(value, 0.075f);
}

TEST(SparseTsdf2DTest, PatchSamplingMatchesCellAcrossChunkBoundariesAndCapsWeightCleanly)
{
  SparseTsdfConfig cfg;
  cfg.resolution_m = 0.05;
  cfg.trunc_m = 0.15;
  cfg.max_weight = 10.0f;
  cfg.promote_min_weight = 1.0e6f;
  SparseTsdf2D tsdf(cfg);

  // 覆盖正负跨块边界（[-11, -5]、[-3, 3]、[5, 11]）并多次重复更新超过 max_weight
  auto fill_region = [&](int lo, int hi) {
      for (int iter = 0; iter < 25; ++iter) {
        for (int gy = lo; gy <= hi; ++gy) {
          for (int gx = lo; gx <= hi; ++gx) {
            const float val = 0.005f * static_cast<float>(gx) + 0.003f * static_cast<float>(gy);
            tsdf.updateCellWeighted(gx, gy, val, 1.0f, true);
          }
        }
      }
    };
  fill_region(-11, -5);
  fill_region(-3, 3);
  fill_region(5, 11);

  for (int base : {-10, -2, 6}) {
    double patch4[4][4];
    ASSERT_TRUE(tsdf.samplePatch4x4(base, base, patch4, false));
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        double cell_v = 0.0;
        ASSERT_TRUE(tsdf.sampleCell(base + c, base + r, cell_v, false));
        const double expected = std::clamp(
          0.005 * static_cast<double>(base + c) + 0.003 * static_cast<double>(base + r),
          -0.15, 0.15);
        EXPECT_NEAR(patch4[r][c], cell_v, 1e-9);
        EXPECT_NEAR(cell_v, expected, 1e-5);
      }
    }
    double d00 = 0.0, d10 = 0.0, d01 = 0.0, d11 = 0.0;
    ASSERT_TRUE(tsdf.samplePatch2x2(base + 1, base + 1, d00, d10, d01, d11, false));
    EXPECT_NEAR(d00, patch4[1][1], 1e-9);
    EXPECT_NEAR(d10, patch4[1][2], 1e-9);
    EXPECT_NEAR(d01, patch4[2][1], 1e-9);
    EXPECT_NEAR(d11, patch4[2][2], 1e-9);
  }

  // 验证负坐标稀疏块量化导出与 OccupancyGrid 解包正确
  std::vector<std::int8_t> q_i8;
  tsdf.quantizeToDenseI8(-11, -11, 23, 23, q_i8, false);
  ASSERT_EQ(q_i8.size(), 23u * 23u);
  const std::int8_t q_neg = q_i8[static_cast<std::size_t>(1 * 23 + 1)];  // gx=-10, gy=-10
  EXPECT_NE(q_neg, static_cast<std::int8_t>(-128));
  EXPECT_NEAR(static_cast<double>(q_neg) * (0.15 / 127.0), -0.08, 0.005);
}

TEST(SparseTsdf2DTest, SubmapGridActiveSparseTsdfSavesMemorySurvivesGrowthAndFreesOnFreeze)
{
  SubmapConfig cfg;
  cfg.resolution = 0.025;
  cfg.tsdf_trunc_m = 0.15;
  cfg.use_tsdf_matching = true;
  SubmapGrid sm(0, Pose2{0.0, 0.0, 0.0}, cfg);

  // 构建 20m x 20m 房间扫描并触发 SubmapGrid 负向动态扩容
  Scan room_scan;
  for (int i = -400; i <= 400; ++i) {
    const double t = static_cast<double>(i) * 0.025;
    room_scan.points.emplace_back(10.0, t);
    room_scan.points.emplace_back(-10.0, t);
    room_scan.points.emplace_back(t, 10.0);
    room_scan.points.emplace_back(t, -10.0);
  }
  sm.insertScan(Pose2{0.0, 0.0, 0.0}, room_scan);
  sm.insertScan(Pose2{-4.0, -3.0, 0.0}, room_scan);

  ASSERT_TRUE(sm.hasActiveTsdf());
  EXPECT_GT(sm.activeTsdfChunks(), 0u);
  const std::size_t dense_tsdf_bytes =
    static_cast<std::size_t>(sm.width()) * static_cast<std::size_t>(sm.height()) * 8u;
  EXPECT_LT(sm.activeTsdfMemoryBytes() * 3u, dense_tsdf_bytes);

  // 同时验证正坐标与负坐标墙面 TSDF 在负向扩容后均完好无损
  double d_pos = 0.0;
  Eigen::Vector2d grad_pos = Eigen::Vector2d::Zero();
  ASSERT_TRUE(sm.tsdfAtWorld(9.95, 0.0, d_pos, &grad_pos));
  EXPECT_NEAR(d_pos, 0.05, 0.03);
  EXPECT_LT(grad_pos.x(), -0.5);

  double d_neg = 0.0;
  ASSERT_TRUE(sm.tsdfAtWorld(-13.95, -3.0, d_neg, nullptr));
  EXPECT_NEAR(d_neg, 0.05, 0.03);

  // 验证 createCompressedCopy 不修改源活跃子图且生成等价冻结副本
  const auto copy = sm.createCompressedCopy();
  ASSERT_NE(copy, nullptr);
  EXPECT_TRUE(sm.hasActiveTsdf());
  EXPECT_FALSE(copy->hasActiveTsdf());
  double d_copy = 0.0;
  ASSERT_TRUE(copy->tsdfAtWorld(9.95, 0.0, d_copy, nullptr));
  EXPECT_NEAR(d_copy, d_pos, 0.01);

  // 验证 fromCompressed 完整恢复量化 TSDF
  const auto restored = SubmapGrid::fromCompressed(
    copy->id(), copy->anchorPose(), cfg,
    copy->width(), copy->height(), copy->originX(), copy->originY(),
    copy->numInserts(), copy->quantizedProbData(), copy->quantizedTsdfData(),
    static_cast<float>(copy->tsdfTruncM()));
  double d_restored = 0.0;
  ASSERT_TRUE(restored->tsdfAtWorld(9.95, 0.0, d_restored, nullptr));
  EXPECT_NEAR(d_restored, d_copy, 1e-6);

  // 冻结压缩后：稀疏块完全释放，量化 tsdf_i8_ 保留等价距离场
  sm.compressOnFreeze();
  EXPECT_FALSE(sm.hasActiveTsdf());
  EXPECT_EQ(sm.activeTsdfChunks(), 0u);
  EXPECT_EQ(sm.activeTsdfMemoryBytes(), 0u);
  EXPECT_EQ(sm.quantizedTsdfData().size(),
    static_cast<std::size_t>(sm.width()) * static_cast<std::size_t>(sm.height()));

  double d_frozen = 0.0;
  ASSERT_TRUE(sm.tsdfAtWorld(9.95, 0.0, d_frozen, nullptr));
  EXPECT_NEAR(d_frozen, d_pos, 0.01);
}

TEST(SparseTsdf2DTest, SubmapGridBicubic5cmAndDynamicBehindSurfaceErasure)
{
  SubmapConfig cfg;
  cfg.resolution = 0.05;  // 触发 >= 0.04m 的 4x4 Catmull-Rom 双三次插值路径
  cfg.tsdf_trunc_m = 0.20;
  cfg.use_tsdf_matching = true;
  SubmapGrid sm(1, Pose2{0.0, 0.0, 0.0}, cfg);

  // 1) 在 x=3.0 放置瞬态障碍物（将在 x=3.05..3.15 墙后写入负 TSDF，observed=0）
  Scan obstacle;
  for (int i = -10; i <= 10; ++i) {
    obstacle.points.emplace_back(3.0, static_cast<double>(i) * 0.04);
  }
  sm.insertScan(Pose2{0.0, 0.0, 0.0}, obstacle);

  double d_behind_before = 0.0;
  ASSERT_TRUE(sm.tsdfAtWorld(3.08, 0.0, d_behind_before, nullptr));
  EXPECT_LT(d_behind_before, 0.0);

  // 2) 障碍物移开后，单帧远墙射线穿透 x=3.08：首帧穿透即应推高墙后负 TSDF
  Scan far_wall;
  for (int i = -10; i <= 10; ++i) {
    far_wall.points.emplace_back(8.0, static_cast<double>(i) * 0.04);
  }
  sm.insertScan(Pose2{0.0, 0.0, 0.0}, far_wall);

  double d_behind_after = 0.0;
  ASSERT_TRUE(sm.tsdfAtWorld(3.08, 0.0, d_behind_after, nullptr));
  EXPECT_GT(d_behind_after, d_behind_before + 0.05);
}

}  // namespace
}  // namespace sloc
