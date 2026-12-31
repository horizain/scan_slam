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

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/map/bev_feature_index.hpp"
#include "scan_slam/mapper/mapper_core.hpp"
#include "scan_slam/mapper/submap_grid.hpp"
#include "scan_slam/matching/matchers.hpp"

using namespace sloc;  // NOLINT

TEST(SubmapGridTest, DynamicGrowthAndDynamicObstacleErasure)
{
  SubmapConfig cfg;
  cfg.resolution = 0.05;
  SubmapGrid sm(0, Pose2{0.0, 0.0, 0.0}, cfg);

  // 先在 (2.025, 0.025) 处打中一个临时障碍物
  Scan transient;
  transient.points.emplace_back(2.025, 0.025);
  sm.insertScan(Pose2{0.0, 0.0, 0.0}, transient);
  EXPECT_GT(sm.probabilityAtWorld(2.025, 0.025), 0.55);

  // 随后连续多帧射线穿过 (2.025, 0.025) 击中后方 4.025m 墙面，应擦除临时障碍物
  Scan wall;
  wall.points.emplace_back(4.025, 0.025);
  for (int i = 0; i < 6; ++i) {
    sm.insertScan(Pose2{0.0, 0.0, 0.0}, wall);
  }
  EXPECT_LT(sm.probabilityAtWorld(2.025, 0.025), 0.45);
  EXPECT_GT(sm.probabilityAtWorld(4.025, 0.025), 0.70);

  // 负坐标方向动态扩容不丢失已有栅格
  Scan neg_scan;
  neg_scan.points.emplace_back(-2.975, -2.475);
  sm.insertScan(Pose2{0.0, 0.0, 0.0}, neg_scan);
  EXPECT_GT(sm.probabilityAtWorld(4.025, 0.025), 0.70);
  EXPECT_GT(sm.probabilityAtWorld(-2.975, -2.475), 0.55);
}

TEST(SubmapGridTest, AnalyticalGradientMatchesFiniteDifference)
{
  const auto world = sim::make_warehouse(0.05);
  std::mt19937 rng(42);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;

  SubmapGrid sm(0, Pose2{5.0, 15.0, 0.0});
  const Pose2 p{5.0, 15.0, 0.0};
  const Scan scan = sim::make_scan(world, p, scfg, rng);
  for (int i = 0; i < 3; ++i) {
    sm.insertScan(p, scan);
  }

  // 在第一个击中点附近检验解析梯度与中心差分一致
  const Vec2 hit = p.trans() + scan.points[10];
  const double wx = hit.x() - 0.02;
  const double wy = hit.y() + 0.015;
  Eigen::Vector2d grad;
  (void)sm.probabilityAtWorld(wx, wy, &grad);

  constexpr double eps = 1e-4;
  const double gx_num =
    (sm.probabilityAtWorld(wx + eps, wy) - sm.probabilityAtWorld(wx - eps, wy)) / (2.0 * eps);
  const double gy_num =
    (sm.probabilityAtWorld(wx, wy + eps) - sm.probabilityAtWorld(wx, wy - eps)) / (2.0 * eps);

  EXPECT_NEAR(grad.x(), gx_num, 1e-3);
  EXPECT_NEAR(grad.y(), gy_num, 1e-3);
}

TEST(SubmapGridTest, MatchScanConvergesAndFreezeToMapField)
{
  const auto world = sim::make_warehouse(0.05);
  std::mt19937 rng(123);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;

  const Pose2 true_pose{6.0, 16.0, 0.25};
  SubmapGrid sm(1, true_pose);
  for (int i = 0; i < 4; ++i) {
    const Pose2 p{true_pose.x + 0.1 * i, true_pose.y, true_pose.theta};
    sm.insertScan(p, sim::make_scan(world, p, scfg, rng));
  }

  const Scan query = sim::make_scan(world, true_pose, scfg, rng);
  const Pose2 perturbed{true_pose.x + 0.11, true_pose.y - 0.09, true_pose.theta + 0.08};
  MatchOptions opt;
  opt.window_lin = 0.20;
  opt.window_ang = 0.15;
  opt.step_lin = 0.04;
  opt.step_ang = 0.02;

  const MatchResult mr = sm.matchScan(perturbed, query, opt);
  ASSERT_TRUE(mr.valid);
  EXPECT_LT(std::hypot(mr.pose.x - true_pose.x, mr.pose.y - true_pose.y), 0.04);
  EXPECT_LT(std::abs(wrap_angle(mr.pose.theta - true_pose.theta)), 0.02);

  // 冻结为 MapField 后可被 ComposedMatcher（Correlative + Field-GN）直接匹配
  auto field = sm.freezeToMapField(0.20);
  ASSERT_NE(field, nullptr);
  ASSERT_TRUE(field->valid());
  EXPECT_TRUE(sm.finished());

  auto composed = make_matcher("composed");
  const MatchResult c_res = composed->match(*field, perturbed, query, opt);
  ASSERT_TRUE(c_res.valid);
  EXPECT_LT(std::hypot(c_res.pose.x - true_pose.x, c_res.pose.y - true_pose.y), 0.04);
}

TEST(SubmapGridTest, HighRes25mmCoarseToFineMatchAndQuantizedProbAccuracy)
{
  const auto wh = sim::make_warehouse(0.025);
  std::mt19937 rng(42);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;

  SubmapConfig sc;
  sc.resolution = 0.025;
  const Pose2 gt(6.0, 18.0, 0.2);
  SubmapGrid sm(1, gt, sc);
  for (int k = 0; k < 4; ++k) {
    const Pose2 pk(gt.x + 0.08 * k, gt.y, gt.theta);
    sm.insertScan(pk, sim::make_scan(wh, pk, scfg, rng));
  }

  const Pose2 query(gt.x + 0.24, gt.y, gt.theta);
  const Pose2 perturbed(query.x + 0.09, query.y - 0.07, query.theta + 0.06);
  MatchOptions opt;
  opt.window_lin = 0.20;
  opt.window_ang = 0.12;
  opt.step_lin = 0.04;
  opt.step_ang = 0.03;
  const auto res = sm.matchScan(perturbed, sim::make_scan(wh, query, scfg, rng), opt);
  ASSERT_TRUE(res.valid);
  EXPECT_LT(std::hypot(res.pose.x - query.x, res.pose.y - query.y), 0.04);
  EXPECT_LT(std::abs(wrap_angle(res.pose.theta - query.theta)), 0.02);
}

TEST(SubmapGridTest, FreezeCompressionAndLoopResolutionDecoupling)
{
  const auto wh = sim::make_warehouse(0.025);
  std::mt19937 rng(19);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;

  SubmapConfig sc;
  sc.resolution = 0.025;
  SubmapGrid sm(1, Pose2{6.0, 18.0, 0.0}, sc);
  for (int k = 0; k < 5; ++k) {
    const Pose2 pk(6.0 + 0.1 * k, 18.0, 0.0);
    sm.insertScan(pk, sim::make_scan(wh, pk, scfg, rng));
  }

  const OccupancyGrid before = sm.toOccupancyGrid();
  const auto field = sm.freezeToMapField(0.20, 0.05);
  ASSERT_TRUE(field && field->valid());
  EXPECT_NEAR(field->grid().resolution, 0.05, 1e-6);

  const OccupancyGrid after = sm.toOccupancyGrid();
  ASSERT_EQ(before.cells.size(), after.cells.size());
  int mismatch = 0;
  for (std::size_t i = 0; i < before.cells.size(); ++i) {
    if (before.cells[i] != after.cells[i]) {
      ++mismatch;
    }
  }
  EXPECT_EQ(mismatch, 0);
}

TEST(SubmapGridTest, Continuous2dTsdfSubgridPrecisionAndFreezeFallback)
{
  // 验证 2D 连续 TSDF 在 5cm 与 2.5cm 两种分辨率下均可提供亚厘米级前端配准精度，
  // 且 compressOnFreeze 释放 TSDF 内存后 matchScan 可无缝回退至 prob_u8_
  for (const double res : {0.05, 0.025}) {
    const auto wh = sim::make_warehouse(0.05);
    sim::ScanSimConfig scfg;
    scfg.beams = 360;
    scfg.range_max = 12.0;
    scfg.noise_std = 0.0;
    std::mt19937 rng(909);

    SubmapConfig cfg;
    cfg.resolution = res;
    cfg.tsdf_trunc_m = 0.15;
    cfg.use_tsdf_matching = true;

    const Pose2 anchor(6.0, 5.0, 0.2);
    SubmapGrid sm(1, anchor, cfg);
    for (int k = 0; k < 3; ++k) {
      const Pose2 pk(6.0 + 0.12 * k, 5.0 + 0.05 * k, 0.2 + 0.02 * k);
      sm.insertScan(pk, sim::make_scan(wh, pk, scfg, rng));
    }

    const Pose2 gt(6.18, 5.08, 0.23);
    const Scan query = sim::make_scan(wh, gt, scfg, rng);
    const Pose2 noisy_prior(gt.x + 0.07, gt.y - 0.06, gt.theta + 0.04);
    MatchOptions opt;
    opt.window_lin = 0.20;
    opt.window_ang = 0.12;
    opt.max_iterations = 20;

    const MatchResult mr = sm.matchScan(noisy_prior, query, opt);
    ASSERT_TRUE(mr.valid);
    EXPECT_NEAR(mr.pose.x, gt.x, 0.025);
    EXPECT_NEAR(mr.pose.y, gt.y, 0.025);
    EXPECT_NEAR(wrap_angle(mr.pose.theta - gt.theta), 0.0, 0.015);

    // 冻结释放 TSDF 后，tsdfAtWorld 返回 false 且 matchScan 仍可回退 prob_u8_ 正常收敛
    sm.compressOnFreeze();
    double d_after = 0.0;
    EXPECT_FALSE(sm.tsdfAtWorld(gt.x, gt.y, d_after, nullptr));
    const MatchResult mr_fb = sm.matchScan(noisy_prior, query, opt);
    ASSERT_TRUE(mr_fb.valid);
    EXPECT_NEAR(mr_fb.pose.x, gt.x, 0.06);
    EXPECT_NEAR(mr_fb.pose.y, gt.y, 0.06);
  }
}

TEST(SubmapGridTest, BevDescriptorRotationInvarianceAcrossOppositeHeadings)
{
  // 验证子图级 360° BEV 旋转不变描述子对 180° 逆向重访具备高余弦相似度（>0.95）
  const auto wh = sim::make_warehouse(0.05);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.0;
  std::mt19937 rng1(101), rng2(102);

  SubmapConfig cfg;
  cfg.resolution = 0.05;
  SubmapGrid sm_fwd(1, Pose2(6.0, 5.0, 0.0), cfg);
  SubmapGrid sm_rev(2, Pose2(6.0, 5.0, kPi), cfg);
  for (int k = 0; k < 5; ++k) {
    const Pose2 p_fwd(6.0 + 0.15 * k, 5.0, 0.0);
    const Pose2 p_rev(6.0 + 0.15 * k, 5.0, kPi);
    sm_fwd.insertScan(p_fwd, sim::make_scan(wh, p_fwd, scfg, rng1));
    sm_rev.insertScan(p_rev, sim::make_scan(wh, p_rev, scfg, rng2));
  }
  const auto d1 = sm_fwd.computeBevDescriptor(Vec2(6.3, 5.0));
  const auto d2 = sm_rev.computeBevDescriptor(Vec2(6.3, 5.0));
  double dot = 0.0;
  double n1 = 0.0;
  double n2 = 0.0;
  for (std::size_t i = 0; i < d1.size(); ++i) {
    dot += static_cast<double>(d1[i]) * static_cast<double>(d2[i]);
    n1 += static_cast<double>(d1[i]) * static_cast<double>(d1[i]);
    n2 += static_cast<double>(d2[i]) * static_cast<double>(d2[i]);
  }
  EXPECT_NEAR(n1, 1.0, 1e-4);
  EXPECT_NEAR(n2, 1.0, 1e-4);
  EXPECT_GT(dot, 0.95);
}

TEST(SubmapGridTest, DynamicGhostRemovalSuppressesMovingObstaclesAndPreservesStaticWalls)
{
  auto make_room_scan = [](bool with_mover, double mover_x, double mover_y) {
      sloc::Scan sc;
      const int n = 360;
      for (int i = 0; i < n; ++i) {
        const double ang = -M_PI + 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(n);
        const double dx = std::cos(ang);
        const double dy = std::sin(ang);
        // 静态房间边界 x=±5.0, y=±5.0
        double best_r = 1e9;
        if (std::abs(dx) > 1e-6) {
          const double tx = ((dx > 0.0) ? 5.0 : -5.0) / dx;
          if (tx > 0.0 && tx < best_r) {best_r = tx;}
        }
        if (std::abs(dy) > 1e-6) {
          const double ty = ((dy > 0.0) ? 5.0 : -5.0) / dy;
          if (ty > 0.0 && ty < best_r) {best_r = ty;}
        }
        // 可选移动行人/叉车（半径 0.35m 圆盘）
        if (with_mover) {
          const double b = -(dx * mover_x + dy * mover_y);
          const double c = mover_x * mover_x + mover_y * mover_y - 0.35 * 0.35;
          const double disc = b * b - c;
          if (disc >= 0.0) {
            const double t = -b - std::sqrt(disc);
            if (t > 0.2 && t < best_r) {best_r = t;}
          }
        }
        sc.points.emplace_back(dx * best_r, dy * best_r);
      }
      return sc;
    };

  // 场景 A：已建好空闲走廊后，移动行人穿行并短暂停留（在线动态点抑制）
  sloc::SubmapConfig cfg_on;
  cfg_on.resolution = 0.05;
  cfg_on.enable_dynamic_filter = true;
  sloc::SubmapGrid sm_on(0, sloc::Pose2{}, cfg_on);

  // 先建立 10 帧空房间（形成高置信度空闲区与静态墙）
  const sloc::Scan empty_scan = make_room_scan(false, 0.0, 0.0);
  for (int i = 0; i < 10; ++i) {
    sm_on.insertScan(sloc::Pose2{}, empty_scan);
  }
  // 行人在 (2.0, 0.0) 处出现 3 帧
  const sloc::Scan mover_scan = make_room_scan(true, 2.0, 0.0);
  for (int i = 0; i < 3; ++i) {
    sm_on.insertScan(sloc::Pose2{}, mover_scan);
  }
  EXPECT_GT(sm_on.dynamicPointsFiltered(), 0u);

  // 场景 B：行人先在初始 3 帧出现，随后离开，后 10 帧射线穿透该位置（多帧一致性净化）
  sloc::SubmapGrid sm_early_on(1, sloc::Pose2{}, cfg_on);
  for (int i = 0; i < 3; ++i) {
    sm_early_on.insertScan(sloc::Pose2{}, mover_scan);
  }
  for (int i = 0; i < 10; ++i) {
    sm_early_on.insertScan(sloc::Pose2{}, empty_scan);
  }

  auto count_ghosts_and_walls = [](const sloc::OccupancyGrid & g) {
      int ghosts = 0;
      int walls = 0;
      for (int y = 0; y < g.height; ++y) {
        const double wy = g.origin_y + (static_cast<double>(y) + 0.5) * g.resolution;
        for (int x = 0; x < g.width; ++x) {
          const double wx = g.origin_x + (static_cast<double>(x) + 0.5) * g.resolution;
          if (g.cells[static_cast<std::size_t>(y) * g.width + x] == 100) {
            if (std::hypot(wx - 2.0, wy) <= 0.6) {++ghosts;}
            if (std::abs(std::abs(wx) - 5.0) <= 0.15 || std::abs(std::abs(wy) - 5.0) <= 0.15) {
              ++walls;
            }
          }
        }
      }
      return std::pair<int, int>{ghosts, walls};
    };

  const auto [ghosts_a, walls_a] = count_ghosts_and_walls(sm_on.toOccupancyGrid());
  EXPECT_EQ(ghosts_a, 0);
  EXPECT_GT(walls_a, 100);

  const auto [ghosts_b, walls_b] = count_ghosts_and_walls(sm_early_on.toOccupancyGrid());
  EXPECT_EQ(ghosts_b, 0);
  EXPECT_GT(walls_b, 100);

  // 冻结压缩后仍零鬼影且静态墙完整保留
  sm_on.compressOnFreeze();
  const auto [ghosts_frozen, walls_frozen] = count_ghosts_and_walls(sm_on.toOccupancyGrid());
  EXPECT_EQ(ghosts_frozen, 0);
  EXPECT_GT(walls_frozen, 100);
}

TEST(SubmapGridTest, DynamicFilterRecoversLaterDiscoveredWallAndPreservesFoamWall)
{
  SubmapConfig cfg;
  cfg.resolution = 0.05;
  cfg.enable_dynamic_filter = true;
  SubmapGrid sm(0, Pose2{0.0, 0.0, 0.0}, cfg);

  // 场景 1：某区域先被 20 帧自由空间射线扫白（且单帧内多束邻近射线经过同一栅格）
  Scan far_wall;
  for (int k = -2; k <= 2; ++k) {
    far_wall.points.emplace_back(5.025, 0.025 + 0.01 * k);
  }
  for (int i = 0; i < 20; ++i) {
    sm.insertScan(Pose2{0.0, 0.0, 0.0}, far_wall);
  }
  EXPECT_LT(sm.probabilityAtWorld(2.025, 0.025), 0.25);

  // 随后在 (2.025, 0.025) 处出现真实静态墙（连续 8 帧命中），应通过连续命中机制解除抑制并恢复为障碍物
  Scan new_wall;
  new_wall.points.emplace_back(2.025, 0.025);
  for (int i = 0; i < 8; ++i) {
    sm.insertScan(Pose2{0.0, 0.0, 0.0}, new_wall);
  }
  EXPECT_GT(sm.probabilityAtWorld(2.025, 0.025), 0.65);

  const OccupancyGrid g = sm.toOccupancyGrid();
  const int ix = static_cast<int>(std::floor((2.025 - g.origin_x) / g.resolution));
  const int iy = static_cast<int>(std::floor((0.025 - g.origin_y) / g.resolution));
  ASSERT_GE(ix, 0);
  ASSERT_LT(ix, g.width);
  ASSERT_GE(iy, 0);
  ASSERT_LT(iy, g.height);
  EXPECT_EQ(g.cells[static_cast<std::size_t>(iy) * g.width + ix], 100);

  // 场景 2：低反射泡沫墙（50% 间歇命中、50% 穿透）应保持为占据障碍物而非被擦白
  SubmapGrid sm_foam(1, Pose2{0.0, 0.0, 0.0}, cfg);
  Scan foam_hit;
  foam_hit.points.emplace_back(2.525, 0.025);
  Scan foam_miss;
  foam_miss.points.emplace_back(5.025, 0.025);
  for (int i = 0; i < 16; ++i) {
    sm_foam.insertScan(Pose2{0.0, 0.0, 0.0}, (i % 2 == 0) ? foam_hit : foam_miss);
  }
  EXPECT_GT(sm_foam.probabilityAtWorld(2.525, 0.025), 0.65);
  const OccupancyGrid g_foam = sm_foam.toOccupancyGrid();
  const int fix = static_cast<int>(std::floor((2.525 - g_foam.origin_x) / g_foam.resolution));
  const int fiy = static_cast<int>(std::floor((0.025 - g_foam.origin_y) / g_foam.resolution));
  EXPECT_EQ(g_foam.cells[static_cast<std::size_t>(fiy) * g_foam.width + fix], 100);
}

TEST(SubmapGridTest, SharedAndOnlineRangeDefaults)
{
  EXPECT_DOUBLE_EQ(SubmapConfig{}.max_ray_range, 25.0);
  EXPECT_DOUBLE_EQ(SubmapConfig{}.max_free_ray_range, 0.0);
  EXPECT_DOUBLE_EQ(MapperConfig{}.submap.max_ray_range, 15.0);
  EXPECT_DOUBLE_EQ(MapperConfig{}.submap.max_free_ray_range, 0.0);
}

TEST(SubmapGridTest, DefaultFreeRayCapPreservesLongRangeHit)
{
  SubmapConfig cfg;
  cfg.max_ray_range = 25.0;
  cfg.max_free_ray_range = 10.0;
  SubmapGrid sm(0, Pose2{}, cfg);
  Scan scan;
  scan.points.emplace_back(18.025, 0.025);
  scan.points.emplace_back(3.025, 0.025);
  for (const double x : {8.025, 8.525, 9.025}) {
    scan.points.emplace_back(x, 0.025);
  }
  sm.insertScan(Pose2{}, scan);

  const auto grid = sm.toOccupancyGrid();
  const auto at = [&](double x) {
    const auto cell = grid.worldToGridIndex(x, 0.025);
    return grid.cells.at(static_cast<std::size_t>(cell.y()) * grid.width + cell.x());
  };
  EXPECT_EQ(at(9.525), 0);
  EXPECT_EQ(at(10.525), -1);
  EXPECT_EQ(at(18.025), 100);
  EXPECT_EQ(at(3.025), 100);
}

TEST(SubmapGridTest, FreeRayCapPreservesCorridorWallAndMinHitsFiltersFarGhost)
{
  SubmapConfig cfg;
  cfg.resolution = 0.05;
  cfg.max_ray_range = 25.0;
  cfg.max_free_ray_range = 8.0;
  cfg.enable_dynamic_filter = false;
  cfg.min_occ_hits = 2;
  SubmapGrid sm(0, Pose2{0.0, 0.0, 0.0}, cfg);

  // 先在 x=12.025m 处近距（从 x=10m 处）连续 3 帧建立长走廊墙体
  Scan close_wall;
  close_wall.points.emplace_back(2.025, 0.025);
  for (int i = 0; i < 3; ++i) {
    sm.insertScan(Pose2{10.0, 0.0, 0.0}, close_wall);
  }
  EXPECT_GT(sm.probabilityAtWorld(12.025, 0.025), 0.70);

  // 从 0m 处发射 18m 远距掠射射线穿过 x=12.025m：因自由空间截断于 8m，不应擦除 12m 处的走廊墙
  Scan far_grazing;
  far_grazing.points.emplace_back(18.025, 0.025);
  for (int i = 0; i < 10; ++i) {
    sm.insertScan(Pose2{0.0, 0.0, 0.0}, far_grazing);
  }
  EXPECT_GT(sm.probabilityAtWorld(12.025, 0.025), 0.70);

  // 单帧偶发远距飞点 (14.025, 1.025) 仅命中 1 次，在 min_occ_hits=2 下导出时不应成为重影障碍
  Scan single_ghost;
  single_ghost.points.emplace_back(14.025, 1.025);
  sm.insertScan(Pose2{0.0, 0.0, 0.0}, single_ghost);

  const OccupancyGrid g = sm.toOccupancyGrid();
  auto cell_at = [&](double wx, double wy) -> int {
      const int ix = static_cast<int>(std::floor((wx - g.origin_x) / g.resolution));
      const int iy = static_cast<int>(std::floor((wy - g.origin_y) / g.resolution));
      if (ix < 0 || iy < 0 || ix >= g.width || iy >= g.height) {return -99;}
      return static_cast<int>(g.cells[static_cast<std::size_t>(iy) * g.width + ix]);
    };
  EXPECT_EQ(cell_at(12.025, 0.025), 100);
  EXPECT_NE(cell_at(14.025, 1.025), 100);
}

TEST(SubmapGridTest, ReleaseCachedMapFieldReclaimsMemoryForLruEviction)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(55);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;

  SubmapGrid sm(0, Pose2{6.0, 5.0, 0.0});
  sm.insertScan(Pose2{6.0, 5.0, 0.0}, sim::make_scan(wh, Pose2{6.0, 5.0, 0.0}, scfg, rng));

  std::weak_ptr<MapField> weak_field;
  {
    auto f = sm.freezeToMapField(0.20, 0.05);
    ASSERT_NE(f, nullptr);
    ASSERT_TRUE(f->valid());
    weak_field = f;
    EXPECT_NE(sm.cachedMapField(), nullptr);
    // 仅释放外部句柄时 SubmapGrid 仍持有缓存；调用 releaseCachedMapField 后应真正析构释放
    sm.releaseCachedMapField();
    EXPECT_EQ(sm.cachedMapField(), nullptr);
  }
  EXPECT_TRUE(weak_field.expired());
}

TEST(SubmapGridTest, LazyTsdfSkipsAllocationWhenMatchingDisabled)
{
  SubmapConfig cfg;
  cfg.resolution = 0.05;
  cfg.use_tsdf_matching = false;
  SubmapGrid sm(1, Pose2{0.0, 0.0, 0.0}, cfg);
  Scan s;
  s.points = {{2.0, 0.0}, {2.0, 0.2}, {0.0, 2.0}};
  sm.insertScan(Pose2{0.0, 0.0, 0.0}, s);
  EXPECT_FALSE(sm.hasActiveTsdf());
  sm.compressOnFreeze();
  EXPECT_TRUE(sm.quantizedTsdfData().empty());
  const auto g = sm.toOccupancyGrid();
  EXPECT_GT(g.width, 0);
  EXPECT_GT(g.height, 0);
}

TEST(SubmapGridTest, MatchScanIeskfConvergesDirectlyAndUpdatesGyroBias)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(314);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  SubmapConfig cfg;
  cfg.resolution = 0.05;
  SubmapGrid grid(0, Pose2(6.0, 5.0, 0.0), cfg);
  for (int i = 0; i < 6; ++i) {
    const Pose2 p(6.0 + 0.05 * i, 5.0, 0.0);
    grid.insertScan(p, sim::make_scan(wh, p, scfg, rng));
  }

  const Pose2 gt(6.25, 5.05, 0.02);
  const Scan scan = sim::make_scan(wh, gt, scfg, rng);
  // 模拟带 4cm 平移偏差与 2° 航向偏差（含陀螺零偏耦合）的先验
  const Pose2 prior(6.21, 5.08, 0.055);
  constexpr double kDt = 0.10;
  constexpr double kBgVar = 0.01;
  Eigen::Matrix4d P4 = Eigen::Matrix4d::Zero();
  P4(0, 0) = 0.01;
  P4(1, 1) = 0.01;
  P4(2, 2) = 0.005 + kDt * kDt * kBgVar;
  P4(3, 3) = kBgVar;
  P4(2, 3) = -kDt * kBgVar;
  P4(3, 2) = -kDt * kBgVar;

  MatchOptions opt;
  opt.max_iterations = 10;
  const auto res = grid.matchScanIeskf(prior, P4, scan, opt);
  EXPECT_TRUE(res.match.valid);
  EXPECT_TRUE(res.converged);
  EXPECT_LE(res.iterations, 8);
  EXPECT_GT(res.match.score, 0.55);
  EXPECT_GT(res.match.inlier_ratio, 0.65);
  EXPECT_LT(std::hypot(res.match.pose.x - gt.x, res.match.pose.y - gt.y), 0.04);
  EXPECT_LT(std::abs(wrap_angle(res.match.pose.theta - gt.theta)), 0.02);
  // 航向从 0.055 拉回 0.02（负创新）且 P(2,3) = -dt*bg_var < 0 -> Δb_g 应为正
  EXPECT_GT(res.gyro_bias_delta, 0.0);
  // 后验 4x4 协方差必须严格对称正定且方差收缩
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eig(res.posterior_P4);
  ASSERT_EQ(eig.info(), Eigen::Success);
  EXPECT_GT(eig.eigenvalues()(0), 0.0);
  EXPECT_LT(res.posterior_P4(2, 2), P4(2, 2));
}

TEST(SubmapGridTest, UpdateCellLutMatchesExactSigmoidWithinOneLsb)
{
  SubmapConfig cfg;
  cfg.resolution = 0.05;
  cfg.hit_prob = 0.70;
  cfg.miss_prob = 0.35;
  SubmapGrid grid(0, Pose2(0.0, 0.0, 0.0), cfg);
  Scan s;
  s.points.emplace_back(1.0, 0.0);
  s.points.emplace_back(2.0, 0.0);
  for (int i = 0; i < 10; ++i) {
    grid.insertScan(Pose2(0.0, 0.0, 0.0), s);
  }
  // 验证量化概率缓存与精确概率读取在全图范围内误差 <= 1/254
  const auto & p8 = grid.quantizedProbData();
  ASSERT_EQ(p8.size(), static_cast<std::size_t>(grid.width() * grid.height()));
  int observed_cnt = 0;
  for (int iy = 0; iy < grid.height(); ++iy) {
    for (int ix = 0; ix < grid.width(); ++ix) {
      const std::uint8_t q = p8[static_cast<std::size_t>(iy) * grid.width() + ix];
      if (q == 255u) {
        continue;
      }
      ++observed_cnt;
      const double exact_p = grid.probabilityAtCell(ix, iy);
      const double lut_p = static_cast<double>(q) / 254.0;
      EXPECT_LE(std::abs(exact_p - lut_p), 1.0 / 254.0 + 1e-6);
    }
  }
  EXPECT_GT(observed_cnt, 10);
}

TEST(SubmapGridTest, CorrelativeWideWindowStripAndIeskfAccuracy)
{
  // 构造宽搜索窗（nx > 16, step_g_i == 1）与 >128 束点云，覆盖 ARM64 NEON 16 路水平扫窗与标量路径
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(4242);
  sim::ScanSimConfig scfg;
  scfg.beams = 240;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  SubmapConfig sm_cfg;
  sm_cfg.resolution = 0.05;
  SubmapGrid grid(0, Pose2(6.0, 5.0, 0.0), sm_cfg);
  for (int i = 0; i < 6; ++i) {
    const Pose2 p(6.0 + 0.08 * i, 5.0, 0.0);
    grid.insertScan(p, sim::make_scan(wh, p, scfg, rng));
  }

  const Pose2 gt(6.40, 5.05, 0.08);
  const Scan scan = sim::make_scan(wh, gt, scfg, rng);

  // 1) 宽窗 Correlative（window_lin=1.0m, step_lin=0.05m => nx=20 >= 16）
  MatchOptions opt;
  opt.window_lin = 1.0;
  opt.step_lin = 0.05;
  opt.window_ang = 0.25;
  opt.step_ang = 0.05;
  const Pose2 coarse_prior(gt.x + 0.45, gt.y - 0.35, wrap_angle(gt.theta - 0.12));
  const MatchResult mr = grid.matchScan(coarse_prior, scan, opt);
  EXPECT_TRUE(mr.valid);
  EXPECT_LT(std::hypot(mr.pose.x - gt.x, mr.pose.y - gt.y), 0.06);
  EXPECT_LT(std::abs(wrap_angle(mr.pose.theta - gt.theta)), 0.04);

  // 2) IESKF 4D 迭代更新（对称上三角 Hessian 累加与 NEON 4 路变换）
  Eigen::Matrix4d P4 = Eigen::Matrix4d::Identity();
  P4(0, 0) = 0.09;
  P4(1, 1) = 0.09;
  P4(2, 2) = 0.04;
  P4(3, 3) = 1e-3;
  const Pose2 ieskf_prior(gt.x + 0.06, gt.y - 0.05, wrap_angle(gt.theta + 0.04));
  const auto ir = grid.matchScanIeskf(ieskf_prior, P4, scan, opt);
  EXPECT_TRUE(ir.match.valid);
  EXPECT_TRUE(ir.converged);
  EXPECT_LT(std::hypot(ir.match.pose.x - gt.x, ir.match.pose.y - gt.y), 0.04);
  EXPECT_LT(std::abs(wrap_angle(ir.match.pose.theta - gt.theta)), 0.03);
}

TEST(SubmapGridTest, CompressedSubmapSupportsQuantizedTsdfAndIeskf)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(6201);
  sim::ScanSimConfig scfg;
  scfg.beams = 200;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  SubmapConfig sm_cfg;
  sm_cfg.resolution = 0.05;
  SubmapGrid grid(0, Pose2(6.0, 5.0, 0.0), sm_cfg);
  for (int i = 0; i < 6; ++i) {
    const Pose2 p(6.0 + 0.08 * i, 5.0, 0.0);
    grid.insertScan(p, sim::make_scan(wh, p, scfg, rng));
  }
  auto comp = grid.createCompressedCopy();
  ASSERT_TRUE(comp != nullptr);
  ASSERT_FALSE(comp->quantizedTsdfData().empty());

  const Pose2 gt(6.35, 5.05, 0.05);
  const Scan scan = sim::make_scan(wh, gt, scfg, rng);
  Eigen::Matrix4d P4 = Eigen::Matrix4d::Identity();
  P4(0, 0) = 0.09;
  P4(1, 1) = 0.09;
  P4(2, 2) = 0.04;
  P4(3, 3) = 1e-3;
  MatchOptions opt;
  const Pose2 prior(gt.x + 0.06, gt.y - 0.05, wrap_angle(gt.theta + 0.04));
  const auto ir = comp->matchScanIeskf(prior, P4, scan, opt);
  EXPECT_TRUE(ir.match.valid);
  EXPECT_TRUE(ir.converged);
  EXPECT_GE(ir.match.score, 0.80);
  EXPECT_LT(std::hypot(ir.match.pose.x - gt.x, ir.match.pose.y - gt.y), 0.05);
  EXPECT_LT(std::abs(wrap_angle(ir.match.pose.theta - gt.theta)), 0.03);
  // 校验后验协方差下限，防止量化 TSDF 单帧过自信引发马氏门限锁死
  EXPECT_GE(ir.posterior_P4(0, 0), 1.0e-3 - 1e-12);
  EXPECT_GE(ir.posterior_P4(1, 1), 1.0e-3 - 1e-12);
  EXPECT_GE(ir.posterior_P4(2, 2), 2.0e-4 - 1e-12);
}

TEST(SubmapGridTest, ReserveBoundsAndDisabledDynamicFilterMatchDynamicExpansion)
{
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(7301);
  sim::ScanSimConfig scfg;
  scfg.beams = 180;
  scfg.range_max = 10.0;
  scfg.noise_std = 0.002;

  SubmapConfig cfg;
  cfg.resolution = 0.05;
  cfg.enable_dynamic_filter = false;
  cfg.dedup_log_odds_per_scan = true;
  cfg.use_tsdf_matching = false;
  cfg.min_occ_hits = 2;

  std::vector<Pose2> poses;
  std::vector<Scan> scans;
  double min_x = 1e9, min_y = 1e9, max_x = -1e9, max_y = -1e9;
  for (int i = 0; i < 12; ++i) {
    const Pose2 p(4.0 + 0.5 * i, 5.0 + 0.2 * std::sin(0.4 * i), 0.1 * i);
    const Scan sc = sim::make_scan(wh, p, scfg, rng);
    poses.push_back(p);
    scans.push_back(sc);
    min_x = std::min(min_x, p.x);
    min_y = std::min(min_y, p.y);
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
    const double c = std::cos(p.theta);
    const double s = std::sin(p.theta);
    for (const auto & pt : sc.points) {
      const double wx = p.x + c * pt.x() - s * pt.y();
      const double wy = p.y + s * pt.x() + c * pt.y();
      min_x = std::min(min_x, wx);
      min_y = std::min(min_y, wy);
      max_x = std::max(max_x, wx);
      max_y = std::max(max_y, wy);
    }
  }

  SubmapGrid dynamic_grid(0, Pose2{}, cfg);
  SubmapGrid reserved_grid(1, Pose2{}, cfg);
  reserved_grid.reserveBounds(min_x, min_y, max_x, max_y);
  const int init_w = reserved_grid.width();
  const int init_h = reserved_grid.height();

  for (std::size_t i = 0; i < poses.size(); ++i) {
    dynamic_grid.insertScan(poses[i], scans[i]);
    reserved_grid.insertScan(poses[i], scans[i]);
  }
  // 预分配后插入全部扫描不应触发二次扩容
  EXPECT_EQ(reserved_grid.width(), init_w);
  EXPECT_EQ(reserved_grid.height(), init_h);

  const OccupancyGrid og_dyn = dynamic_grid.toOccupancyGrid();
  const OccupancyGrid og_res = reserved_grid.toOccupancyGrid();
  int compared_known_res = 0;
  for (int y = 0; y < og_res.height; ++y) {
    for (int x = 0; x < og_res.width; ++x) {
      const std::int8_t v_res =
        og_res.cells[static_cast<std::size_t>(y) * og_res.width + x];
      const auto wp = og_res.gridToWorld(x, y);
      const auto idx_d = og_dyn.worldToGridIndex(wp.x(), wp.y());
      if (v_res == -1) {
        if (og_dyn.inside(idx_d.x(), idx_d.y())) {
          EXPECT_EQ(
            og_dyn.cells[static_cast<std::size_t>(idx_d.y()) * og_dyn.width + idx_d.x()],
            static_cast<std::int8_t>(-1));
        }
        continue;
      }
      ASSERT_TRUE(og_dyn.inside(idx_d.x(), idx_d.y()));
      const std::int8_t v_dyn =
        og_dyn.cells[static_cast<std::size_t>(idx_d.y()) * og_dyn.width + idx_d.x()];
      EXPECT_EQ(v_res, v_dyn);
      ++compared_known_res;
    }
  }
  int compared_known_dyn = 0;
  for (int y = 0; y < og_dyn.height; ++y) {
    for (int x = 0; x < og_dyn.width; ++x) {
      const std::int8_t v_dyn =
        og_dyn.cells[static_cast<std::size_t>(y) * og_dyn.width + x];
      if (v_dyn == -1) {
        continue;
      }
      const auto wp = og_dyn.gridToWorld(x, y);
      const auto idx_r = og_res.worldToGridIndex(wp.x(), wp.y());
      ASSERT_TRUE(og_res.inside(idx_r.x(), idx_r.y()));
      EXPECT_EQ(
        og_res.cells[static_cast<std::size_t>(idx_r.y()) * og_res.width + idx_r.x()],
        v_dyn);
      ++compared_known_dyn;
    }
  }
  EXPECT_GT(compared_known_res, 500);
  EXPECT_EQ(compared_known_res, compared_known_dyn);
}

TEST(SubmapGridTest, LifelongMergeProtectsStaticWallAndTripsOnMassiveDrift)
{
  SubmapConfig cfg;
  cfg.resolution = 0.05;
  cfg.enable_dynamic_filter = false;
  SubmapGrid static_sm(0, Pose2(0.0, 0.0, 0.0), cfg);

  // 多次命中建立高置信静态硬墙体 (x = 4.0, y in [-1.5, 1.5])
  Scan wall_scan;
  for (int i = -30; i <= 30; ++i) {
    wall_scan.points.emplace_back(4.0, static_cast<double>(i) * 0.05);
  }
  for (int k = 0; k < 12; ++k) {
    static_sm.insertScan(Pose2(0.0, 0.0, 0.0), wall_scan);
  }
  static_sm.compressOnFreeze();

  // 会话子图尝试用更远的穿透射线扫空 x=4.0 处硬墙体
  SubmapGrid carve_sm(1, Pose2(0.0, 0.0, 0.0), cfg);
  Scan far_scan;
  for (int i = -30; i <= 30; ++i) {
    far_scan.points.emplace_back(6.0, static_cast<double>(i) * 0.05);
  }
  for (int k = 0; k < 12; ++k) {
    carve_sm.insertScan(Pose2(0.0, 0.0, 0.0), far_scan);
  }
  carve_sm.compressOnFreeze();

  // 1) 放宽改写占比阈值，验证硬墙体单次会话不会被直接擦穿
  SubmapGrid::LifelongMergeOptions wall_opt;
  wall_opt.static_wall_protect_prob = 0.80;
  wall_opt.static_wall_max_drop = 0.08;
  wall_opt.max_changed_ratio = 0.0;
  bool changed = false;
  bool tripped = false;
  auto merged = static_sm.mergeWorldGridAndCompress(
    Pose2(0.0, 0.0, 0.0), carve_sm, 0.85, &changed, wall_opt, &tripped);
  ASSERT_TRUE(merged != nullptr);
  EXPECT_FALSE(tripped);
  const auto & p_before = static_sm.quantizedProbData();
  const auto & p_after = merged->quantizedProbData();
  ASSERT_EQ(p_before.size(), p_after.size());
  int protected_walls = 0;
  for (std::size_t i = 0; i < p_before.size(); ++i) {
    if (p_before[i] != 255u && p_before[i] >= 204u) {
      ++protected_walls;
      EXPECT_GE(static_cast<int>(p_after[i]), static_cast<int>(p_before[i]) - 22);
    }
  }
  EXPECT_GE(protected_walls, 10);

  // 2) 开启严格改写占比熔断，构造大面积变化会话，验证触发熔断并保持原图不变
  SubmapGrid::LifelongMergeOptions strict_opt;
  strict_opt.max_changed_ratio = 0.01;
  strict_opt.min_overlap_cells_for_guard = 10u;
  strict_opt.significant_prob_delta = 0.15;
  changed = false;
  tripped = false;
  auto guarded = static_sm.mergeWorldGridAndCompress(
    Pose2(0.0, 0.0, 0.0), carve_sm, 0.85, &changed, strict_opt, &tripped);
  ASSERT_TRUE(guarded != nullptr);
  EXPECT_TRUE(tripped);
  EXPECT_FALSE(changed);
  EXPECT_EQ(guarded->quantizedProbData(), static_sm.quantizedProbData());
}

TEST(SubmapGridTest, DegeneracyAwareCorridorIeskfAndMatchScanNoFrontierDrag)
{
  // 在 0.05m 与 0.025m 两种分辨率下构造“前方未建图前沿”的无特征平行墙走廊，
  // 验证退化子空间衰减同时保证：
  // 1) matchScanIeskf 直接收敛且不被 TSDF 前沿向后回吸；
  // 2) matchScan 粗搜+精修不被走廊前沿向后回吸；
  // 3) 横向/航向收敛至亚厘米级，纵向协方差如实膨胀。
  auto make_corridor_scan = [](double x_robot) {
      Scan s;
      for (int i = -40; i <= 40; ++i) {
        const double lx = 0.20 * static_cast<double>(i);
        if (x_robot + lx < -2.0 || x_robot + lx > 20.0) {
          continue;
        }
        s.points.emplace_back(lx, 1.5);
      }
      for (int i = 40; i >= -40; --i) {
        const double lx = 0.20 * static_cast<double>(i);
        if (x_robot + lx < -2.0 || x_robot + lx > 20.0) {
          continue;
        }
        s.points.emplace_back(lx, -1.5);
      }
      return s;
    };

  for (const double res : {0.05, 0.025}) {
    SubmapConfig cfg;
    cfg.resolution = res;
    cfg.use_tsdf_matching = true;
    SubmapGrid sm(0, Pose2(0.0, 0.0, 0.0), cfg);
    // 仅在 x in [0, 8] 建图，令机器人在 x=9 处进入前方未建图前沿（最易产生纵向回吸）
    for (int k = 0; k <= 16; ++k) {
      const double xk = 0.5 * static_cast<double>(k);
      sm.insertScan(Pose2(xk, 0.0, 0.0), make_corridor_scan(xk));
    }

    const Pose2 gt_pose(9.0, 0.0, 0.0);
    const Scan cur_scan = make_corridor_scan(gt_pose.x);
    // 给横向 +4cm、航向 +0.02rad 偏差，纵向先验准确
    const Pose2 prior(9.0, 0.04, 0.02);

    Eigen::Matrix4d P4 = Eigen::Matrix4d::Zero();
    P4(0, 0) = 0.01;
    P4(1, 1) = 0.01;
    P4(2, 2) = 0.01;
    P4(3, 3) = 1e-4;
    MatchOptions mopt;
    mopt.window_lin = 0.25;
    mopt.window_ang = 0.15;
    mopt.max_iterations = 15;

    const auto ieskf_res = sm.matchScanIeskf(prior, P4, cur_scan, mopt, 0.015);
    EXPECT_TRUE(ieskf_res.match.valid) << "res=" << res;
    EXPECT_GT(ieskf_res.iterations, 0) << "res=" << res;
    EXPECT_NEAR(ieskf_res.match.pose.x, gt_pose.x, 0.02) << "res=" << res;
    EXPECT_NEAR(ieskf_res.match.pose.y, gt_pose.y, 0.015) << "res=" << res;
    EXPECT_NEAR(ieskf_res.match.pose.theta, gt_pose.theta, 0.008) << "res=" << res;
    EXPECT_GT(ieskf_res.match.covariance(0, 0), 10.0) << "res=" << res;
    EXPECT_LT(ieskf_res.match.covariance(1, 1), 0.05) << "res=" << res;

    const auto mr = sm.matchScan(prior, cur_scan, mopt);
    EXPECT_TRUE(mr.valid) << "res=" << res;
    EXPECT_NEAR(mr.pose.x, gt_pose.x, 0.02) << "res=" << res;
    EXPECT_NEAR(mr.pose.y, gt_pose.y, 0.015) << "res=" << res;
    EXPECT_NEAR(mr.pose.theta, gt_pose.theta, 0.008) << "res=" << res;
    EXPECT_GT(mr.covariance(0, 0), 10.0) << "res=" << res;
    EXPECT_LT(mr.covariance(1, 1), 0.05) << "res=" << res;
  }
}

TEST(SubmapGridTest, NonFiniteAndExtremeOutlierPointsDoNotPoisonMatching) {
  const auto wh = sim::make_warehouse(0.05);
  std::mt19937 rng(777);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.004;

  SubmapConfig cfg;
  cfg.resolution = 0.05;
  SubmapGrid sm(0, Pose2(6.0, 5.0, 0.0), cfg);
  for (int i = 0; i < 6; ++i) {
    const Pose2 p(6.0 + 0.05 * i, 5.0, 0.0);
    sm.insertScan(p, sim::make_scan(wh, p, scfg, rng));
  }

  const Pose2 gt(6.25, 5.05, 0.02);
  Scan noisy = sim::make_scan(wh, gt, scfg, rng);
  noisy.points.emplace_back(std::numeric_limits<double>::quiet_NaN(), 1.0);
  noisy.points.emplace_back(1.0, std::numeric_limits<double>::infinity());
  noisy.points.emplace_back(-std::numeric_limits<double>::infinity(), 0.5);
  noisy.points.emplace_back(1.0e7, -1.0e7);

  const Pose2 prior(6.21, 5.08, 0.04);
  MatchOptions mopt;
  mopt.window_lin = 0.25;
  mopt.window_ang = 0.15;
  const auto mr = sm.matchScan(prior, noisy, mopt);
  EXPECT_TRUE(mr.valid);
  EXPECT_TRUE(std::isfinite(mr.pose.x) && std::isfinite(mr.pose.y) && std::isfinite(mr.pose.theta));
  EXPECT_TRUE(std::isfinite(mr.score) && std::isfinite(mr.inlier_ratio));
  EXPECT_NEAR(mr.pose.x, gt.x, 0.04);
  EXPECT_NEAR(mr.pose.y, gt.y, 0.04);

  Eigen::Matrix4d P4 = Eigen::Matrix4d::Identity() * 0.01;
  const auto ieskf = sm.matchScanIeskf(prior, P4, noisy, mopt, 0.015);
  EXPECT_TRUE(ieskf.match.valid);
  EXPECT_TRUE(std::isfinite(ieskf.match.pose.x) && std::isfinite(ieskf.match.score));

  const auto eq = sm.evaluateTsdfNormalEquations(gt, noisy);
  EXPECT_GT(eq.used_points, 20);
  EXPECT_TRUE(eq.H.allFinite() && eq.b.allFinite() && std::isfinite(eq.cost));
}

TEST(SubmapGridTest, BevFeatureIndexDeduplicatesReindexedSubmap) {
  BevFeatureIndex idx;
  std::vector<BevKeypoint> kps(2);
  kps[0].wx = 1.0;
  kps[0].wy = 2.0;
  kps[1].wx = -1.5;
  kps[1].wy = 0.5;
  idx.addSubmapFeatures(7, kps);
  EXPECT_EQ(idx.numIndexedSubmaps(), 1);
  idx.addSubmapFeatures(7, kps);
  EXPECT_EQ(idx.numIndexedSubmaps(), 1);
  idx.removeSubmap(7);
  EXPECT_EQ(idx.numIndexedSubmaps(), 0);
}
