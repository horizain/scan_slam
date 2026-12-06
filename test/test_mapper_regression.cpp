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

// ============================================================================
// 建图模块 M1–M6 确定性 CI 回归断言（对齐 test_benchmark_regression.cpp）
//
// 固化关键精度、长走廊退化上界、动态障碍擦除、重打滑 IMU 零偏收敛、
// 稀疏扫描鲁棒性与自建图→scan_localizer 交付闭环指标，防止后续重构引入退化。
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/localizer/localizer_core.hpp"
#include "scan_slam/mapper/mapper_core.hpp"
#include "scan_slam/mapper/mapper_pipeline.hpp"
#include "scan_slam/matching/matchers.hpp"

using namespace sloc;  // NOLINT

namespace
{

MapperConfig make_default_regression_cfg()
{
  MapperConfig cfg;
  cfg.submap_num_scans = 35;
  cfg.keyframe_dist_m = 0.25;
  cfg.keyframe_ang_rad = 0.15;
  cfg.match_window_lin = 0.20;
  cfg.match_window_ang = 0.12;
  cfg.use_anisotropic_prior_fusion = true;
  cfg.enable_loop_closure = true;
  cfg.loop_min_submap_gap = 2;
  cfg.loop_search_radius_m = 8.0;
  cfg.loop_check_every_n_keyframes = 3;
  cfg.loop_max_cov_eig = 0.50;
  return cfg;
}

struct TrajData
{
  OccupancyGrid gt_map;
  std::vector<Pose2> traj;
  std::vector<Pose2> gt_in_map0;
  std::vector<Pose2> odom;
  std::vector<Scan> scans;
};

TrajData make_warehouse_dataset(
  int beams, double step_m, double rot_slip, unsigned int seed)
{
  TrajData d;
  d.gt_map = sim::make_warehouse(0.05);
  d.traj = sim::make_warehouse_trajectory(/*laps=*/2, step_m);
  const Pose2 w2m = d.traj.front().inverse();

  std::mt19937 rng(seed);
  sim::ScanSimConfig scfg;
  scfg.beams = beams;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  Pose2 odom_acc{0.0, 0.0, 0.0};
  d.gt_in_map0.reserve(d.traj.size());
  d.odom.reserve(d.traj.size());
  d.scans.reserve(d.traj.size());
  for (std::size_t i = 0; i < d.traj.size(); ++i) {
    if (i > 0) {
      Pose2 delta = d.traj[i - 1].inverse() * d.traj[i];
      delta.x *= 1.02;
      delta.y *= 1.02;
      delta.theta = wrap_angle(delta.theta * (1.0 + rot_slip));
      odom_acc = odom_acc * delta;
    }
    d.gt_in_map0.push_back(w2m * d.traj[i]);
    d.odom.push_back(odom_acc);
    d.scans.push_back(sim::make_scan(d.gt_map, d.traj[i], scfg, rng));
  }
  return d;
}

}  // namespace

TEST(MapperRegressionTest, M1AndM6WarehouseLoopAndLocalizerHandoffBounds)
{
  const auto data = make_warehouse_dataset(360, 0.30, 0.015, 2026);
  const auto cfg = make_default_regression_cfg();

  // M1: 同步闭环回归上限
  MapperCore mapper(cfg);
  std::vector<std::size_t> kf_idx;
  for (std::size_t i = 0; i < data.scans.size(); ++i) {
    const auto upd = mapper.processScan(
      static_cast<double>(i) * 0.1, data.scans[i], data.odom[i]);
    if (upd.keyframe_inserted) {
      kf_idx.push_back(i);
    }
  }
  (void)mapper.optimizeGraph();

  double sum_ate = 0.0;
  double max_ate = 0.0;
  const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
  ASSERT_GT(n_kf, 60u);
  for (std::size_t k = 0; k < n_kf; ++k) {
    const Pose2 est = mapper.keyframePose(static_cast<int>(k));
    const Pose2 gt = data.gt_in_map0[kf_idx[k]];
    const double e = std::hypot(est.x - gt.x, est.y - gt.y);
    sum_ate += e;
    max_ate = std::max(max_ate, e);
  }
  const double mean_ate = sum_ate / static_cast<double>(n_kf);
  EXPECT_GE(mapper.numLoopClosures(), 5u);
  EXPECT_LT(mean_ate, 0.20);
  EXPECT_LT(max_ate, 0.35);

  // M6: 自建图交给 LocalizerCore 定位回归上限
  const OccupancyGrid built_map = mapper.buildGlobalMap();
  auto field = std::make_shared<MapField>();
  ASSERT_TRUE(field->build(built_map, 0.20));

  CoreConfig lcfg;
  lcfg.match_opt.window_lin = 0.20;
  lcfg.match_opt.window_ang = 0.12;
  LocalizerCore localizer(lcfg);
  localizer.set_map(field);
  localizer.set_matcher(make_matcher("composed"));
  localizer.set_initial_pose(Pose2{0.0, 0.0, 0.0});
  localizer.on_odom(Pose2{0.0, 0.0, 0.0});

  int accepted = 0;
  double loc_sum = 0.0;
  double loc_max = 0.0;
  for (std::size_t i = 1; i < data.scans.size(); ++i) {
    localizer.on_odom(data.odom[i]);
    const auto st = localizer.on_scan(data.scans[i]);
    if (st.accepted) {++accepted;}
    const double e = std::hypot(
      st.pose.x - data.gt_in_map0[i].x, st.pose.y - data.gt_in_map0[i].y);
    loc_sum += e;
    loc_max = std::max(loc_max, e);
  }
  const double accept_rate =
    static_cast<double>(accepted) / static_cast<double>(data.scans.size() - 1);
  const double loc_mean = loc_sum / static_cast<double>(data.scans.size() - 1);
  EXPECT_GE(accept_rate, 0.95);
  EXPECT_LT(loc_mean, 0.20);
  EXPECT_LT(loc_max, 0.35);
}

TEST(MapperRegressionTest, M2CorridorRoundtripDegeneracyBounds)
{
  const auto corr_map = sim::make_corridor(0.05);
  std::vector<Pose2> traj;
  for (double x = 2.0; x <= 27.0; x += 0.35) {
    traj.emplace_back(x, 1.5, 0.0);
  }
  for (int k = 1; k <= 6; ++k) {
    traj.emplace_back(27.0, 1.5, wrap_angle(k * (kPi / 6.0)));
  }
  for (double x = 26.65; x >= 2.0; x -= 0.35) {
    traj.emplace_back(x, 1.5, kPi);
  }

  std::mt19937 rng(2026);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  const Pose2 w2m = traj.front().inverse();
  std::vector<Pose2> gt;
  std::vector<Pose2> odom;
  std::vector<Scan> scans;
  Pose2 odom_acc{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < traj.size(); ++i) {
    if (i > 0) {
      Pose2 d = traj[i - 1].inverse() * traj[i];
      d.x *= 1.02;
      odom_acc = odom_acc * d;
    }
    gt.push_back(w2m * traj[i]);
    odom.push_back(odom_acc);
    scans.push_back(sim::make_scan(corr_map, traj[i], scfg, rng));
  }

  auto check_corridor = [&](bool enable_loop, double max_along_limit, double max_ate_limit) {
      MapperConfig cfg = make_default_regression_cfg();
      cfg.submap_num_scans = 30;
      cfg.enable_loop_closure = enable_loop;
      MapperCore mapper(cfg);
      std::vector<std::size_t> kf_idx;
      for (std::size_t i = 0; i < scans.size(); ++i) {
        const auto upd = mapper.processScan(static_cast<double>(i) * 0.1, scans[i], odom[i]);
        if (upd.keyframe_inserted) {kf_idx.push_back(i);}
      }
      (void)mapper.optimizeGraph();
      double max_along = 0.0;
      double max_across = 0.0;
      double sum_ate = 0.0;
      const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
      ASSERT_GT(n_kf, 40u);
      for (std::size_t k = 0; k < n_kf; ++k) {
        const Pose2 est = mapper.keyframePose(static_cast<int>(k));
        const Pose2 g = gt[kf_idx[k]];
        const double ex = std::abs(est.x - g.x);
        const double ey = std::abs(est.y - g.y);
        max_along = std::max(max_along, ex);
        max_across = std::max(max_across, ey);
        sum_ate += std::hypot(ex, ey);
      }
      EXPECT_LT(max_along, max_along_limit);
      EXPECT_LT(max_across, 0.08);
      EXPECT_LT(sum_ate / static_cast<double>(n_kf), max_ate_limit);
    };

  auto eval_corridor_metrics = [&](bool enable_loop) {
      MapperConfig cfg = make_default_regression_cfg();
      cfg.submap_num_scans = 30;
      cfg.enable_loop_closure = enable_loop;
      MapperCore mapper(cfg);
      std::vector<std::size_t> kf_idx;
      for (std::size_t i = 0; i < scans.size(); ++i) {
        const auto upd = mapper.processScan(static_cast<double>(i) * 0.1, scans[i], odom[i]);
        if (upd.keyframe_inserted) {kf_idx.push_back(i);}
      }
      (void)mapper.optimizeGraph();
      double max_along = 0.0;
      double max_across = 0.0;
      double sum_ate = 0.0;
      const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
      for (std::size_t k = 0; k < n_kf; ++k) {
        const Pose2 est = mapper.keyframePose(static_cast<int>(k));
        const Pose2 g = gt[kf_idx[k]];
        const double ex = std::abs(est.x - g.x);
        const double ey = std::abs(est.y - g.y);
        max_along = std::max(max_along, ex);
        max_across = std::max(max_across, ey);
        sum_ate += std::hypot(ex, ey);
      }
      return std::tuple<double, double, double>{
        max_along, max_across, sum_ate / static_cast<double>(std::max<std::size_t>(1u, n_kf))};
    };

  check_corridor(false, 0.45, 0.25);
  check_corridor(true, 0.45, 0.20);
  const auto [no_loop_along, no_loop_across, no_loop_ate] = eval_corridor_metrics(false);
  const auto [loop_along, loop_across, loop_ate] = eval_corridor_metrics(true);
  (void)no_loop_across;
  (void)loop_across;
  EXPECT_LE(loop_along, no_loop_along + 0.05);
  EXPECT_LE(loop_ate, no_loop_ate + 0.02);
}

TEST(MapperRegressionTest, M3DynamicCrowdErasureBounds)
{
  const auto gt_map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(/*laps=*/2, 0.30);
  const Pose2 w2m = traj.front().inverse();

  std::mt19937 rng(2026);
  sim::ScanSimConfig scfg;
  scfg.beams = 360;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  MapperCore mapper(make_default_regression_cfg());
  Pose2 odom_acc{0.0, 0.0, 0.0};
  std::vector<Pose2> gt_in_map0;
  std::vector<std::size_t> kf_idx;
  std::vector<sim::DynBox> boxes;

  for (std::size_t i = 0; i < traj.size(); ++i) {
    if (i > 0) {
      Pose2 d = traj[i - 1].inverse() * traj[i];
      d.x *= 1.02;
      d.y *= 1.02;
      d.theta = wrap_angle(d.theta * 1.015);
      odom_acc = odom_acc * d;
    }
    gt_in_map0.push_back(w2m * traj[i]);
    std::vector<sim::DynBox> frame_dyn;
    if (i > 5 && i % 5 == 0) {
      const double c = std::cos(traj[i].theta);
      const double s = std::sin(traj[i].theta);
      frame_dyn.push_back({
        traj[i].x + 2.0 * c - 0.6 * s,
        traj[i].y + 2.0 * s + 0.6 * c,
        0.35, 0.35});
      if (i < traj.size() / 2) {
        boxes.push_back(frame_dyn.front());
      }
    }
    const auto upd = mapper.processScan(
      static_cast<double>(i) * 0.1,
      sim::make_scan(gt_map, traj[i], scfg, rng, frame_dyn),
      odom_acc);
    if (upd.keyframe_inserted) {kf_idx.push_back(i);}
  }
  (void)mapper.optimizeGraph();

  double sum_ate = 0.0;
  const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
  ASSERT_GT(n_kf, 60u);
  for (std::size_t k = 0; k < n_kf; ++k) {
    const Pose2 est = mapper.keyframePose(static_cast<int>(k));
    const Pose2 g = gt_in_map0[kf_idx[k]];
    sum_ate += std::hypot(est.x - g.x, est.y - g.y);
  }
  EXPECT_LT(sum_ate / static_cast<double>(n_kf), 0.15);

  const OccupancyGrid built = mapper.buildGlobalMap();
  int ghosts = 0;
  int checked = 0;
  for (const auto & b : boxes) {
    const Pose2 p = w2m * Pose2(b.cx, b.cy, 0.0);
    const Eigen::Vector2i idx = built.worldToGridIndex(p.x, p.y);
    if (built.inside(idx.x(), idx.y())) {
      ++checked;
      if (built.occupied(idx.x(), idx.y())) {++ghosts;}
    }
  }
  ASSERT_GT(checked, 10);
  EXPECT_LE(100.0 * ghosts / static_cast<double>(checked), 10.0);
}

TEST(MapperRegressionTest, M4HeavyRotationSlipImuBiasAndM5Sparse180Beams)
{
  // M4: 15% 重度轮式旋转打滑 + 0.06 rad/s 陀螺零偏异步建图回归
  {
    const auto data = make_warehouse_dataset(360, 0.35, 0.15, 777);
    MapperPipelineConfig pcfg;
    pcfg.core = make_default_regression_cfg();
    pcfg.core.use_imu = true;
    pcfg.core.imu_bias_alpha = 0.08;
    pcfg.core.async_loop_closure = true;

    MapperPipeline pipeline(pcfg);
    constexpr double kDt = 0.10;
    constexpr double kTrueBias = 0.06;
    double sum_ate = 0.0;
    for (std::size_t i = 0; i < data.scans.size(); ++i) {
      const double t = static_cast<double>(i) * kDt;
      if (i > 0) {
        const Pose2 gt_d = data.traj[i - 1].inverse() * data.traj[i];
        const double true_wz = gt_d.theta / kDt;
        for (int s = 1; s <= 5; ++s) {
          pipeline.push_imu_gyro(t - kDt + s * (kDt / 5.0), true_wz + kTrueBias);
        }
      } else {
        pipeline.push_imu_gyro(t, kTrueBias);
      }
      pipeline.push_odom(t, data.odom[i]);
      const auto upd = pipeline.process_scan(t, data.scans[i]);
      if (upd.loop_check_due) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      sum_ate += std::hypot(
        upd.pose.x - data.gt_in_map0[i].x, upd.pose.y - data.gt_in_map0[i].y);
    }
    ASSERT_TRUE(pipeline.wait_async_idle(10000));
    const auto diag = pipeline.diagnostics();
    EXPECT_NEAR(diag.gyro_bias, kTrueBias, 0.015);
    EXPECT_LT(sum_ate / static_cast<double>(data.scans.size()), 0.25);
    EXPECT_GE(diag.num_loop_closures, 3u);
  }

  // M5: 180 束稀疏扫描 104m 仓库建图回归
  {
    const auto data = make_warehouse_dataset(180, 0.30, 0.015, 2026);
    MapperCore mapper(make_default_regression_cfg());
    std::vector<std::size_t> kf_idx;
    for (std::size_t i = 0; i < data.scans.size(); ++i) {
      const auto upd = mapper.processScan(
        static_cast<double>(i) * 0.1, data.scans[i], data.odom[i]);
      if (upd.keyframe_inserted) {kf_idx.push_back(i);}
    }
    (void)mapper.optimizeGraph();

    double sum_ate = 0.0;
    double max_ate = 0.0;
    const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
    ASSERT_GT(n_kf, 60u);
    for (std::size_t k = 0; k < n_kf; ++k) {
      const Pose2 est = mapper.keyframePose(static_cast<int>(k));
      const Pose2 g = data.gt_in_map0[kf_idx[k]];
      const double e = std::hypot(est.x - g.x, est.y - g.y);
      sum_ate += e;
      max_ate = std::max(max_ate, e);
    }
    EXPECT_LT(sum_ate / static_cast<double>(n_kf), 0.15);
    EXPECT_LT(max_ate, 0.35);
  }
}

TEST(MapperRegressionTest, M7LargeScale5cmAndHighRes25mmSanity)
{
  // 1) 万平米 100x100m 5cm 轻量抽样闭环回归（确保 CI/ASan 快速稳定）
  {
    const auto lg_map = sim::make_large_warehouse(0.05);
    const auto lg_traj = sim::make_large_warehouse_trajectory(1, 1.0);
    const Pose2 w2m = lg_traj.front().inverse();
    std::mt19937 rng(2026);
    sim::ScanSimConfig scfg;
    scfg.beams = 180;
    scfg.range_max = 18.0;
    scfg.noise_std = 0.01;

    MapperConfig cfg = make_default_regression_cfg();
    cfg.submap.resolution = 0.05;
    cfg.submap.max_ray_range = 20.0;
    cfg.submap_num_scans = 45;
    cfg.keyframe_dist_m = 0.80;
    cfg.loop_search_radius_m = 10.0;
    cfg.loop_check_every_n_keyframes = 4;

    MapperCore mapper(cfg);
    Pose2 odom_acc{0.0, 0.0, 0.0};
    std::vector<std::size_t> kf_idx;
    std::vector<Pose2> gt;
    gt.reserve(lg_traj.size());
    for (std::size_t i = 0; i < lg_traj.size(); ++i) {
      if (i > 0) {
        Pose2 d = lg_traj[i - 1].inverse() * lg_traj[i];
        d.x *= 1.015;
        d.y *= 1.015;
        d.theta = wrap_angle(d.theta * 1.01);
        odom_acc = odom_acc * d;
      }
      gt.push_back(w2m * lg_traj[i]);
      const auto upd = mapper.processScan(
        static_cast<double>(i) * 0.2,
        sim::make_scan(lg_map, lg_traj[i], scfg, rng),
        odom_acc);
      if (upd.keyframe_inserted) {kf_idx.push_back(i);}
    }
    (void)mapper.optimizeGraph();

    const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
    ASSERT_GT(n_kf, 200u);
    double sum_ate = 0.0;
    for (std::size_t k = 0; k < n_kf; ++k) {
      const Pose2 est = mapper.keyframePose(static_cast<int>(k));
      const Pose2 g = gt[kf_idx[k]];
      sum_ate += std::hypot(est.x - g.x, est.y - g.y);
    }
    EXPECT_GE(mapper.numLoopClosures(), 3u);
    EXPECT_LT(sum_ate / static_cast<double>(n_kf), 1.50);
  }

  // 2) 2.5cm 高分辨率建图回归（40x30m 仓库 1 圈）
  {
    const auto hi_map = sim::make_warehouse(0.025);
    const auto hi_traj = sim::make_warehouse_trajectory(1, 0.35);
    const Pose2 w2m = hi_traj.front().inverse();
    std::mt19937 rng(2026);
    sim::ScanSimConfig scfg;
    scfg.beams = 240;
    scfg.range_max = 12.0;
    scfg.noise_std = 0.01;

    MapperConfig cfg = make_default_regression_cfg();
    cfg.submap.resolution = 0.025;
    cfg.match_step_lin = 0.05;
    MapperCore mapper(cfg);
    Pose2 odom_acc{0.0, 0.0, 0.0};
    std::vector<std::size_t> kf_idx;
    std::vector<Pose2> gt;
    gt.reserve(hi_traj.size());
    for (std::size_t i = 0; i < hi_traj.size(); ++i) {
      if (i > 0) {
        Pose2 d = hi_traj[i - 1].inverse() * hi_traj[i];
        d.x *= 1.02;
        d.y *= 1.02;
        d.theta = wrap_angle(d.theta * 1.015);
        odom_acc = odom_acc * d;
      }
      gt.push_back(w2m * hi_traj[i]);
      const auto upd = mapper.processScan(
        static_cast<double>(i) * 0.1,
        sim::make_scan(hi_map, hi_traj[i], scfg, rng),
        odom_acc);
      if (upd.keyframe_inserted) {kf_idx.push_back(i);}
    }
    (void)mapper.optimizeGraph();
    const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_idx.size());
    ASSERT_GT(n_kf, 40u);
    double sum_ate = 0.0;
    for (std::size_t k = 0; k < n_kf; ++k) {
      const Pose2 est = mapper.keyframePose(static_cast<int>(k));
      const Pose2 g = gt[kf_idx[k]];
      sum_ate += std::hypot(est.x - g.x, est.y - g.y);
    }
    const OccupancyGrid built = mapper.buildGlobalMap();
    EXPECT_NEAR(built.resolution, 0.025, 1e-6);
    EXPECT_LT(sum_ate / static_cast<double>(n_kf), 0.20);
  }
}

TEST(MapperRegression, LongTrajectoryLruEvictionReclaimsCachedFieldsAndBoundsRss)
{
  auto read_current_rss_mb = []() -> double {
      std::ifstream ifs("/proc/self/status");
      std::string line;
      while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
          double kb = 0.0;
          if (std::sscanf(line.c_str(), "VmRSS: %lf kB", &kb) == 1) {
            return kb / 1024.0;
          }
        }
      }
      return -1.0;
    };

  const auto map = sim::make_warehouse(0.05);
  const auto traj = sim::make_warehouse_trajectory(3, 0.35);
  std::mt19937 rng(777);
  sim::ScanSimConfig scfg;
  scfg.beams = 240;
  scfg.range_max = 12.0;
  scfg.noise_std = 0.01;

  MapperConfig cfg = make_default_regression_cfg();
  cfg.submap_num_scans = 18;
  cfg.max_cached_loop_fields = 4;
  cfg.loop_check_every_n_keyframes = 5;
  MapperCore mapper(cfg);

  Pose2 odom_acc{0.0, 0.0, 0.0};
  double rss_mid_mb = -1.0;
  std::size_t submaps_mid = 0u;
  for (std::size_t i = 0; i < traj.size(); ++i) {
    if (i > 0) {
      Pose2 d = traj[i - 1].inverse() * traj[i];
      d.x *= 1.015;
      d.y *= 1.015;
      d.theta = wrap_angle(d.theta * 1.01);
      odom_acc = odom_acc * d;
    }
    (void)mapper.processScan(
      static_cast<double>(i) * 0.1,
      sim::make_scan(map, traj[i], scfg, rng),
      odom_acc);
    if (rss_mid_mb < 0.0 && mapper.numFinishedSubmaps() >= 10u) {
      rss_mid_mb = read_current_rss_mb();
      submaps_mid = mapper.numFinishedSubmaps();
    }
    EXPECT_LE(mapper.numCachedLoopFields(), 4u) << "step " << i;
  }

  ASSERT_GE(mapper.numFinishedSubmaps(), 20u);
  EXPECT_LE(mapper.numCachedLoopFields(), 4u);
  EXPECT_GE(mapper.numLoopClosures(), 2u);

  // ASan quarantine 会延迟归还已释放堆页导致 VmRSS 虚高，仅在非 ASan 构建下校验物理 RSS 斜率；
  // 缓存强引用计数门禁 (numCachedLoopFields <= 4) 在所有构建（含 ASan）中始终强制生效。
#if defined(__SANITIZE_ADDRESS__)
  constexpr bool kAsanActive = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
  constexpr bool kAsanActive = true;
#else
  constexpr bool kAsanActive = false;
#endif
#else
  constexpr bool kAsanActive = false;
#endif
  const double rss_end_mb = read_current_rss_mb();
  if (!kAsanActive && rss_mid_mb > 0.0 && rss_end_mb > 0.0 &&
    mapper.numFinishedSubmaps() > submaps_mid)
  {
    const double delta_mb = rss_end_mb - rss_mid_mb;
    const double extra_submaps =
      static_cast<double>(mapper.numFinishedSubmaps() - submaps_mid);
    // 确认驱逐生效后 RSS 不会按每子图多 MB 线性泄漏（每新增子图均摊增长 < 2.5 MB）
    EXPECT_LT(delta_mb / extra_submaps, 2.5)
      << "rss_mid=" << rss_mid_mb << "MB rss_end=" << rss_end_mb
      << "MB extra_submaps=" << extra_submaps;
  }
}
