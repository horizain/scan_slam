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
// scan_mapper 建图量化基准测试（M1–M6），对齐 scan_localizer E1–E10 风格
//
// M1 仓库 104m 环路建图（raw odom / 无闭环 / 同步闭环 / 异步闭环对比）
// M2 长走廊往返退化建图（30×3m 走廊沿轴/横向误差与回程闭环）
// M3 动态人群遮挡鲁棒性（近距 DynBox 注入 + Log-Odds 残影擦除率）
// M4 重度轮式打滑 + IMU 在线陀螺零偏融合（15% 旋转打滑 + 0.06 rad/s 零偏）
// M5 扫描密度与前端单帧 CPU 耗时（720 / 360 / 180 / 90 束）
// M6 端到端闭环交付（自建图导出 → scan_localizer 已知地图定位精度与采纳率）
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/localizer/localizer_core.hpp"
#include "scan_slam/mapper/mapper_core.hpp"
#include "scan_slam/mapper/mapper_pipeline.hpp"
#include "scan_slam/matching/matchers.hpp"

using sloc::CoreConfig;
using sloc::kPi;
using sloc::LocalizerCore;
using sloc::make_matcher;
using sloc::MapField;
using sloc::MapperConfig;
using sloc::MapperCore;
using sloc::MapperPipeline;
using sloc::MapperPipelineConfig;
using sloc::OccupancyGrid;
using sloc::Pose2;
using sloc::Scan;
using sloc::wrap_angle;
namespace sim = sloc::sim;
using Clock = std::chrono::steady_clock;

namespace
{

struct Stat
{
  double median{0.0};
  double p90{0.0};
  double p99{0.0};
  double mean{0.0};
  double max{0.0};
};

Stat calc_stats(std::vector<double> v)
{
  Stat s;
  if (v.empty()) {return s;}
  std::sort(v.begin(), v.end());
  s.median = v[v.size() / 2];
  const std::size_t idx90 = std::min(
    v.size() - 1, static_cast<std::size_t>(0.9 * static_cast<double>(v.size())));
  s.p90 = v[idx90];
  const std::size_t idx99 = std::min(
    v.size() - 1, static_cast<std::size_t>(0.99 * static_cast<double>(v.size())));
  s.p99 = v[idx99];
  s.max = v.back();
  double sum = 0.0;
  for (double x : v) {
    sum += x;
  }
  s.mean = sum / static_cast<double>(v.size());
  return s;
}

double ms_since(Clock::time_point t0)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct MappingMetrics
{
  double ate_mean{0.0};
  double ate_max{0.0};
  double yaw_med_deg{0.0};
  int submaps{0};
  int loops{0};
  Stat frame_ms{};
  double total_ms{0.0};
  double gyro_bias{0.0};
};

struct MapperAcceptanceMetrics
{
  double m1_async_ate_mean_mm{std::numeric_limits<double>::quiet_NaN()};
  double m1_async_ate_max_mm{std::numeric_limits<double>::quiet_NaN()};
  double m1_async_ms_med{std::numeric_limits<double>::quiet_NaN()};
  double m2_noloop_along_max_mm{std::numeric_limits<double>::quiet_NaN()};
  double m2_loop_along_max_mm{std::numeric_limits<double>::quiet_NaN()};
  double m2_loop_ate_mean_mm{std::numeric_limits<double>::quiet_NaN()};
  double m3_dyn_ghost_pct{std::numeric_limits<double>::quiet_NaN()};
  double m6_handoff_accept_pct{std::numeric_limits<double>::quiet_NaN()};
  double m6_handoff_pos_mean_mm{std::numeric_limits<double>::quiet_NaN()};
  double m7_5cm_ms_p99{std::numeric_limits<double>::quiet_NaN()};
  double m7_5cm_mapbuild_ms{std::numeric_limits<double>::quiet_NaN()};
};

std::vector<Pose2> make_corridor_roundtrip_traj(double step_m = 0.30)
{
  std::vector<Pose2> traj;
  // 30×3m 走廊 y=1.5 居中，从 x=2.0 行至 x=27.0 再折返回 x=2.0（共 ~50m）
  for (double x = 2.0; x <= 27.0; x += step_m) {
    traj.emplace_back(x, 1.5, 0.0);
  }
  // 原地平滑掉头（6 步 × 30°）
  for (int k = 1; k <= 6; ++k) {
    traj.emplace_back(27.0, 1.5, wrap_angle(k * (kPi / 6.0)));
  }
  for (double x = 27.0 - step_m; x >= 2.0; x -= step_m) {
    traj.emplace_back(x, 1.5, kPi);
  }
  return traj;
}

MappingMetrics eval_raw_odom(
  const std::vector<Pose2> & gt_in_map0,
  const std::vector<Pose2> & odom_poses)
{
  MappingMetrics m;
  std::vector<double> pos_errs;
  std::vector<double> yaw_errs;
  pos_errs.reserve(gt_in_map0.size());
  yaw_errs.reserve(gt_in_map0.size());
  for (std::size_t i = 0; i < gt_in_map0.size(); ++i) {
    pos_errs.push_back(std::hypot(
      odom_poses[i].x - gt_in_map0[i].x, odom_poses[i].y - gt_in_map0[i].y));
    yaw_errs.push_back(
      std::abs(wrap_angle(odom_poses[i].theta - gt_in_map0[i].theta)) * 180.0 / kPi);
  }
  const Stat ps = calc_stats(pos_errs);
  m.ate_mean = ps.mean;
  m.ate_max = ps.max;
  m.yaw_med_deg = calc_stats(yaw_errs).median;
  return m;
}

MappingMetrics run_mapper_core_case(
  const std::vector<Pose2> & gt_in_map0,
  const std::vector<Pose2> & odom_poses,
  const std::vector<Scan> & scans,
  const MapperConfig & cfg,
  OccupancyGrid * map_out = nullptr)
{
  MapperCore mapper(cfg);
  std::vector<double> step_ms;
  std::vector<std::size_t> kf_frame_idx;
  step_ms.reserve(scans.size());
  kf_frame_idx.reserve(scans.size());

  const auto t_all = Clock::now();
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const auto t0 = Clock::now();
    const auto upd = mapper.processScan(static_cast<double>(i) * 0.1, scans[i], odom_poses[i]);
    step_ms.push_back(ms_since(t0));
    if (upd.keyframe_inserted) {
      kf_frame_idx.push_back(i);
    }
  }
  (void)mapper.optimizeGraph();
  const double total_ms = ms_since(t_all);

  // 用优化后的关键帧位姿按真实帧索引统计全局 ATE（反映闭环后的真实建图轨迹误差）
  std::vector<double> pos_errs;
  std::vector<double> yaw_errs;
  const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_frame_idx.size());
  pos_errs.reserve(n_kf);
  yaw_errs.reserve(n_kf);
  for (std::size_t k = 0; k < n_kf; ++k) {
    const std::size_t idx = kf_frame_idx[k];
    const Pose2 p = mapper.keyframePose(static_cast<int>(k));
    pos_errs.push_back(std::hypot(p.x - gt_in_map0[idx].x, p.y - gt_in_map0[idx].y));
    yaw_errs.push_back(
      std::abs(wrap_angle(p.theta - gt_in_map0[idx].theta)) * 180.0 / kPi);
  }

  MappingMetrics m;
  const Stat ps = calc_stats(pos_errs);
  m.ate_mean = ps.mean;
  m.ate_max = ps.max;
  m.yaw_med_deg = calc_stats(yaw_errs).median;
  m.submaps = static_cast<int>(mapper.numFinishedSubmaps());
  m.loops = static_cast<int>(mapper.numLoopClosures());
  m.frame_ms = calc_stats(step_ms);
  m.total_ms = total_ms;
  m.gyro_bias = mapper.gyroBias();
  if (map_out != nullptr) {
    *map_out = mapper.buildGlobalMap();
  }
  return m;
}

MappingMetrics run_mapper_pipeline_case(
  const std::vector<Pose2> & traj_world,
  const std::vector<Pose2> & gt_in_map0,
  const std::vector<Pose2> & odom_poses,
  const std::vector<Scan> & scans,
  const MapperPipelineConfig & pcfg,
  bool feed_imu,
  double true_gyro_bias,
  OccupancyGrid * map_out = nullptr)
{
  MapperPipeline pipeline(pcfg);
  std::vector<double> step_ms;
  std::vector<Pose2> est_poses;
  step_ms.reserve(scans.size());
  est_poses.reserve(scans.size());

  constexpr double kDt = 0.10;
  const auto t_all = Clock::now();
  for (std::size_t i = 0; i < scans.size(); ++i) {
    const double t = static_cast<double>(i) * kDt;
    if (feed_imu) {
      if (i > 0) {
        const Pose2 gt_d = traj_world[i - 1].inverse() * traj_world[i];
        const double true_wz = gt_d.theta / kDt;
        for (int s = 1; s <= 5; ++s) {
          pipeline.push_imu_gyro(t - kDt + s * (kDt / 5.0), true_wz + true_gyro_bias);
        }
      } else {
        pipeline.push_imu_gyro(t, true_gyro_bias);
      }
    }
    pipeline.push_odom(t, odom_poses[i]);

    const auto t0 = Clock::now();
    const auto upd = pipeline.process_scan(t, scans[i]);
    step_ms.push_back(ms_since(t0));
    est_poses.push_back(upd.pose);
  }
  (void)pipeline.wait_async_idle(10000);
  const double total_ms = ms_since(t_all);
  const auto diag = pipeline.diagnostics();

  // 使用在线跟踪位姿 + 终态优化位姿评估
  std::vector<double> pos_errs;
  std::vector<double> yaw_errs;
  pos_errs.reserve(est_poses.size());
  yaw_errs.reserve(est_poses.size());
  for (std::size_t i = 0; i < est_poses.size(); ++i) {
    pos_errs.push_back(std::hypot(
      est_poses[i].x - gt_in_map0[i].x, est_poses[i].y - gt_in_map0[i].y));
    yaw_errs.push_back(
      std::abs(wrap_angle(est_poses[i].theta - gt_in_map0[i].theta)) * 180.0 / kPi);
  }

  MappingMetrics m;
  const Stat ps = calc_stats(pos_errs);
  m.ate_mean = ps.mean;
  m.ate_max = ps.max;
  m.yaw_med_deg = calc_stats(yaw_errs).median;
  m.submaps = static_cast<int>(diag.num_finished_submaps);
  m.loops = static_cast<int>(diag.num_loop_closures);
  m.frame_ms = calc_stats(step_ms);
  m.total_ms = total_ms;
  m.gyro_bias = diag.gyro_bias;
  if (map_out != nullptr) {
    *map_out = pipeline.build_global_map();
  }
  return m;
}

double read_peak_rss_mb()
{
  std::ifstream ifs("/proc/self/status");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      double kb = 0.0;
      if (std::sscanf(line.c_str() + 6, "%lf", &kb) == 1) {
        return kb / 1024.0;
      }
    }
  }
  return 0.0;
}

void print_row(const std::string & name, const MappingMetrics & m)
{
  std::cout << std::left << std::setw(26) << name
            << std::right << std::fixed
            << std::setw(9) << std::setprecision(4) << m.ate_mean
            << std::setw(9) << std::setprecision(4) << m.ate_max
            << std::setw(10) << std::setprecision(3) << m.yaw_med_deg
            << std::setw(6) << m.submaps
            << std::setw(6) << m.loops
            << std::setw(9) << std::setprecision(2) << m.frame_ms.median
            << std::setw(9) << std::setprecision(2) << m.frame_ms.p90
            << std::setw(10) << std::setprecision(1) << m.total_ms << "\n";
}

}  // namespace

int main(int argc, char ** argv)
{
  bool quick = false;
  bool only_m7 = false;
  bool enable_local_smoother = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--version" || arg == "-v") {
      std::cout << sloc::version_banner() << "\n";
      return 0;
    }
    if (arg == "--quick") {quick = true;}
    if (arg == "--only-m7") {only_m7 = true;}
    if (arg == "--local-smoother") {enable_local_smoother = true;}
  }

  std::cout << "scan_mapper " << sloc::version_string()
            << " benchmark" << (quick ? " (quick)" : "") << "\n";

  MapperAcceptanceMetrics acceptance;

  const auto wh_map = sim::make_warehouse(0.05);
  const auto wh_traj = sim::make_warehouse_trajectory(
    /*laps=*/2, /*step_m=*/quick ? 0.35 : 0.25);
  const Pose2 wh_w2m = wh_traj.front().inverse();

  std::vector<Pose2> wh_gt;
  std::vector<Pose2> wh_odom;
  wh_gt.reserve(wh_traj.size());
  wh_odom.reserve(wh_traj.size());
  Pose2 odom_acc{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < wh_traj.size(); ++i) {
    if (i > 0) {
      Pose2 d = wh_traj[i - 1].inverse() * wh_traj[i];
      d.x *= 1.02;
      d.y *= 1.02;
      d.theta = wrap_angle(d.theta * 1.015);
      odom_acc = odom_acc * d;
    }
    wh_gt.push_back(wh_w2m * wh_traj[i]);
    wh_odom.push_back(odom_acc);
  }

  std::mt19937 rng(2026);
  sim::ScanSimConfig scfg360;
  scfg360.beams = 360;
  scfg360.range_max = 12.0;
  scfg360.noise_std = 0.01;

  std::vector<Scan> wh_scans;
  wh_scans.reserve(wh_traj.size());
  for (const auto & p : wh_traj) {
    wh_scans.push_back(sim::make_scan(wh_map, p, scfg360, rng));
  }

  std::cout << "warehouse 104m loop: " << wh_traj.size()
            << " frames, 360 beams, 1cm noise, 2% trans + 1.5% rot odom slip\n\n";

  if (!only_m7) {
    // ================= M1 仓库 104m 环路建图 =================
    std::cout << "== M1 warehouse 104m loop mapping (no-loop vs sync vs async) ==\n"
              << std::left << std::setw(26) << "mode"
              << std::right << std::setw(9) << "ate_mean"
              << std::setw(9) << "ate_max"
              << std::setw(10) << "yaw_med"
              << std::setw(6) << "smaps"
              << std::setw(6) << "loops"
              << std::setw(9) << "ms_med"
              << std::setw(9) << "ms_p90"
              << std::setw(10) << "total_ms" << "\n";

    print_row("raw_odom (drifted)", eval_raw_odom(wh_gt, wh_odom));

    MapperConfig base_cfg;
    base_cfg.submap_num_scans = 35;
    base_cfg.keyframe_dist_m = 0.25;
    base_cfg.keyframe_ang_rad = 0.15;
    base_cfg.match_window_lin = 0.20;
    base_cfg.match_window_ang = 0.12;
    base_cfg.loop_min_submap_gap = 2;
    base_cfg.loop_search_radius_m = 8.0;
    base_cfg.loop_check_every_n_keyframes = 3;
    base_cfg.local_smoother.enabled = enable_local_smoother;

    {
      MapperConfig no_loop = base_cfg;
      no_loop.enable_loop_closure = false;
      print_row("frontend_only (no loop)",
        run_mapper_core_case(wh_gt, wh_odom, wh_scans, no_loop));
    }

    OccupancyGrid built_wh_map;
    {
      MapperConfig sync_cfg = base_cfg;
      sync_cfg.enable_loop_closure = true;
      sync_cfg.async_loop_closure = false;
      print_row("sync_loop (MapperCore)",
        run_mapper_core_case(wh_gt, wh_odom, wh_scans, sync_cfg, &built_wh_map));
    }

    {
      MapperPipelineConfig async_pcfg;
      async_pcfg.core = base_cfg;
      async_pcfg.core.enable_loop_closure = true;
      async_pcfg.core.async_loop_closure = true;
      const auto m1_async = run_mapper_pipeline_case(
        wh_traj, wh_gt, wh_odom, wh_scans, async_pcfg, false, 0.0);
      print_row("async_loop (Pipeline)", m1_async);
      acceptance.m1_async_ate_mean_mm = m1_async.ate_mean * 1000.0;
      acceptance.m1_async_ate_max_mm = m1_async.ate_max * 1000.0;
      acceptance.m1_async_ms_med = m1_async.frame_ms.median;
    }

    // ================= M2 长走廊往返退化建图 =================
    std::cout << "\n== M2 corridor 50m roundtrip degeneracy (30x3m, 2% trans slip) ==\n";
    const auto corr_map = sim::make_corridor(0.05);
    const auto corr_traj = make_corridor_roundtrip_traj(quick ? 0.40 : 0.30);
    const Pose2 corr_w2m = corr_traj.front().inverse();
    std::vector<Pose2> corr_gt;
    std::vector<Pose2> corr_odom;
    std::vector<Scan> corr_scans;
    Pose2 corr_o{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < corr_traj.size(); ++i) {
      if (i > 0) {
        Pose2 d = corr_traj[i - 1].inverse() * corr_traj[i];
        d.x *= 1.02;
        corr_o = corr_o * d;
      }
      corr_gt.push_back(corr_w2m * corr_traj[i]);
      corr_odom.push_back(corr_o);
      corr_scans.push_back(sim::make_scan(corr_map, corr_traj[i], scfg360, rng));
    }

    auto eval_corridor = [&](const std::string & label, bool use_loop) {
        MapperConfig ccfg = base_cfg;
        ccfg.submap_num_scans = 30;
        ccfg.enable_loop_closure = use_loop;
        MapperCore mapper(ccfg);
        std::vector<double> step_ms;
        std::vector<std::size_t> kf_frame_idx;
        for (std::size_t i = 0; i < corr_scans.size(); ++i) {
          const auto t0 = Clock::now();
          const auto upd = mapper.processScan(
            static_cast<double>(i) * 0.1, corr_scans[i], corr_odom[i]);
          step_ms.push_back(ms_since(t0));
          if (upd.keyframe_inserted) {
            kf_frame_idx.push_back(i);
          }
        }
        (void)mapper.optimizeGraph();
        double max_along = 0.0;
        double max_across = 0.0;
        double sum_ate = 0.0;
        const std::size_t n_kf = std::min(mapper.numKeyframes(), kf_frame_idx.size());
        for (std::size_t k = 0; k < n_kf; ++k) {
          const std::size_t idx = kf_frame_idx[k];
          const Pose2 p = mapper.keyframePose(static_cast<int>(k));
          const double ex = std::abs(p.x - corr_gt[idx].x);
          const double ey = std::abs(p.y - corr_gt[idx].y);
          max_along = std::max(max_along, ex);
          max_across = std::max(max_across, ey);
          sum_ate += std::hypot(ex, ey);
        }
        const double ate_mean = (n_kf > 0 ? sum_ate / static_cast<double>(n_kf) : 0.0);
        if (use_loop) {
          acceptance.m2_loop_along_max_mm = max_along * 1000.0;
          acceptance.m2_loop_ate_mean_mm = ate_mean * 1000.0;
        } else {
          acceptance.m2_noloop_along_max_mm = max_along * 1000.0;
        }
        std::cout << std::left << std::setw(26) << label
                  << std::right << std::fixed
                  << " along_max " << std::setprecision(4) << max_along << " m"
                  << "  across_max " << max_across << " m"
                  << "  ate_mean " << ate_mean << " m"
                  << "  loops " << mapper.numLoopClosures()
                  << "  ms_med " << std::setprecision(2) << calc_stats(step_ms).median << "\n";
      };
    {
      double raw_along = 0.0;
      double raw_across = 0.0;
      for (std::size_t i = 0; i < corr_gt.size(); ++i) {
        raw_along = std::max(raw_along, std::abs(corr_odom[i].x - corr_gt[i].x));
        raw_across = std::max(raw_across, std::abs(corr_odom[i].y - corr_gt[i].y));
      }
      std::cout << std::left << std::setw(26) << "raw_odom (2% slip)"
                << std::right << std::fixed
                << " along_max " << std::setprecision(4) << raw_along << " m"
                << "  across_max " << raw_across << " m\n";
    }
    eval_corridor("frontend_only", false);
    eval_corridor("slam_with_loop", true);

    // ================= M3 动态人群遮挡鲁棒性 =================
    std::cout << "\n== M3 dynamic crowd obstacles (2x 0.7m boxes injected periodically) ==\n";
    std::vector<Scan> dyn_scans;
    dyn_scans.reserve(wh_traj.size());
    std::vector<sim::DynBox> injected_boxes;
    for (std::size_t i = 0; i < wh_traj.size(); ++i) {
      std::vector<sim::DynBox> frame_dyn;
      if (i > 5 && i % 5 == 0) {
        const Pose2 & p = wh_traj[i];
        const double c = std::cos(p.theta);
        const double s = std::sin(p.theta);
        frame_dyn.push_back({p.x + 2.0 * c - 0.6 * s, p.y + 2.0 * s + 0.6 * c, 0.35, 0.35});
        frame_dyn.push_back({p.x + 2.5 * c + 0.8 * s, p.y + 2.5 * s - 0.8 * c, 0.35, 0.35});
        if (i < wh_traj.size() / 2) {
          injected_boxes.push_back(frame_dyn.front());
        }
      }
      dyn_scans.push_back(sim::make_scan(wh_map, wh_traj[i], scfg360, rng, frame_dyn));
    }

    OccupancyGrid dyn_built_map;
    const MappingMetrics m3 = run_mapper_core_case(
      wh_gt, wh_odom, dyn_scans, base_cfg, &dyn_built_map);

    // 统计第一圈动态箱中心在最终全局地图中被擦除（非占据）的比例
    int ghost_cells = 0;
    int checked_boxes = 0;
    for (const auto & box : injected_boxes) {
      const Pose2 bp = wh_w2m * Pose2(box.cx, box.cy, 0.0);
      const Eigen::Vector2i idx = dyn_built_map.worldToGridIndex(bp.x, bp.y);
      if (dyn_built_map.inside(idx.x(), idx.y())) {
        ++checked_boxes;
        if (dyn_built_map.occupied(idx.x(), idx.y())) {
          ++ghost_cells;
        }
      }
    }
    const double ghost_pct =
      (checked_boxes > 0) ? (100.0 * ghost_cells / checked_boxes) : 0.0;
    acceptance.m3_dyn_ghost_pct = ghost_pct;
    std::cout << std::fixed
              << "dynamic_warehouse         : ate_mean " << std::setprecision(4) << m3.ate_mean
              << " m  ate_max " << m3.ate_max
              << " m  loops " << m3.loops
              << "  dyn_ghost " << std::setprecision(1) << ghost_pct << "% ("
              << ghost_cells << "/" << checked_boxes << ")"
              << "  ms_med " << std::setprecision(2) << m3.frame_ms.median << "\n";

    // ================= M4 重度轮式旋转打滑 + IMU 陀螺零偏融合 =================
    std::cout << "\n== M4 heavy wheel rotation slip (15%) + IMU gyro bias (+0.06 rad/s) ==\n";
    std::vector<Pose2> slip_odom;
    slip_odom.reserve(wh_traj.size());
    Pose2 slip_acc{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < wh_traj.size(); ++i) {
      if (i > 0) {
        Pose2 d = wh_traj[i - 1].inverse() * wh_traj[i];
        d.x *= 1.02;
        d.theta = wrap_angle(d.theta * 1.15);
        slip_acc = slip_acc * d;
      }
      slip_odom.push_back(slip_acc);
    }

    {
      MapperPipelineConfig wheel_only_cfg;
      wheel_only_cfg.core = base_cfg;
      wheel_only_cfg.core.use_imu = false;
      wheel_only_cfg.core.async_loop_closure = true;
      const auto mw = run_mapper_pipeline_case(
        wh_traj, wh_gt, slip_odom, wh_scans, wheel_only_cfg, false, 0.0);

      MapperPipelineConfig imu_cfg;
      imu_cfg.core = base_cfg;
      imu_cfg.core.use_imu = true;
      imu_cfg.core.imu_bias_alpha = 0.08;
      imu_cfg.core.async_loop_closure = true;
      const auto mi = run_mapper_pipeline_case(
        wh_traj, wh_gt, slip_odom, wh_scans, imu_cfg, true, 0.06);

      std::cout << std::fixed
                << "wheel_only (15% rot slip) : ate_mean " << std::setprecision(4) << mw.ate_mean
                << " m  ate_max " << mw.ate_max
                << " m  loops " << mw.loops
                << "  ms_med " << std::setprecision(2) << mw.frame_ms.median << "\n"
                << "imu_fused  (+0.06 rad/s)  : ate_mean " << std::setprecision(4) << mi.ate_mean
                << " m  ate_max " << mi.ate_max
                << " m  loops " << mi.loops
                << "  est_bg " << std::setprecision(4) << mi.gyro_bias
                << " (true 0.0600)  ms_med " << std::setprecision(2) << mi.frame_ms.median << "\n";
    }

    // ================= M5 扫描密度与前端单帧 CPU 耗时 =================
    std::cout << "\n== M5 scan density vs frontend CPU latency (104m warehouse) ==\n"
              << std::left << std::setw(12) << "beams"
              << std::right << std::setw(10) << "ate_mean"
              << std::setw(10) << "ate_max"
              << std::setw(7) << "loops"
              << std::setw(9) << "ms_med"
              << std::setw(9) << "ms_p90"
              << std::setw(9) << "ms_mean" << "\n";

    std::vector<int> beam_counts = {720, 360, 180, 90};
    if (quick) {
      beam_counts = {360, 180};
    }
    for (int beams : beam_counts) {
      sim::ScanSimConfig sc;
      sc.beams = beams;
      sc.range_max = 12.0;
      sc.noise_std = 0.01;
      std::vector<Scan> bscans;
      bscans.reserve(wh_traj.size());
      for (const auto & p : wh_traj) {
        bscans.push_back(sim::make_scan(wh_map, p, sc, rng));
      }
      const auto mb = run_mapper_core_case(wh_gt, wh_odom, bscans, base_cfg);
      std::cout << std::left << std::setw(12) << beams
                << std::right << std::fixed
                << std::setw(10) << std::setprecision(4) << mb.ate_mean
                << std::setw(10) << std::setprecision(4) << mb.ate_max
                << std::setw(7) << mb.loops
                << std::setw(9) << std::setprecision(2) << mb.frame_ms.median
                << std::setw(9) << std::setprecision(2) << mb.frame_ms.p90
                << std::setw(9) << std::setprecision(2) << mb.frame_ms.mean << "\n";
    }

    // ================= M6 端到端闭环交付（自建图 → scan_localizer 定位） =================
    std::cout << "\n== M6 end-to-end SLAM handoff (built map -> LocalizerCore composed) ==\n";
    auto built_field = std::make_shared<MapField>();
    if (built_field->build(built_wh_map, 0.20)) {
      CoreConfig lcfg;
      lcfg.match_opt.window_lin = 0.20;
      lcfg.match_opt.window_ang = 0.12;
      LocalizerCore localizer(lcfg);
      localizer.set_map(built_field);
      localizer.set_matcher(make_matcher("composed"));
      localizer.set_initial_pose(Pose2{0.0, 0.0, 0.0});
      localizer.on_odom(Pose2{0.0, 0.0, 0.0});

      int accepted = 0;
      std::vector<double> loc_errs;
      loc_errs.reserve(wh_traj.size());
      for (std::size_t i = 1; i < wh_traj.size(); ++i) {
        localizer.on_odom(wh_odom[i]);
        const auto st = localizer.on_scan(wh_scans[i]);
        if (st.accepted) {++accepted;}
        loc_errs.push_back(std::hypot(st.pose.x - wh_gt[i].x, st.pose.y - wh_gt[i].y));
      }
      const Stat ls = calc_stats(loc_errs);
      const double acc_pct = 100.0 * accepted / static_cast<double>(wh_traj.size() - 1);
      acceptance.m6_handoff_accept_pct = acc_pct;
      acceptance.m6_handoff_pos_mean_mm = ls.mean * 1000.0;
      std::cout << std::fixed
                << "self_built_map (" << built_wh_map.width << "x" << built_wh_map.height
                << ") : accept " << std::setprecision(1) << acc_pct << "%"
                << "  pos_mean " << std::setprecision(4) << ls.mean << " m"
                << "  pos_p90 " << ls.p90 << " m"
                << "  pos_max " << ls.max << " m\n";
    }
  }  // if (!only_m7)

  // ================= M7 万平米大型多区仓库（5cm vs 2.5cm 高分基线） =================
  std::cout << "\n== M7 10,000m^2 large warehouse (100x100m, 5cm vs 2.5cm high-res) ==\n"
            << std::left << std::setw(24) << "profile"
            << std::right << std::setw(9) << "ate_mean"
            << std::setw(9) << "ate_max"
            << std::setw(6) << "smaps"
            << std::setw(6) << "loops"
            << std::setw(8) << "ms_med"
            << std::setw(8) << "ms_p99"
            << std::setw(11) << "mapbld_ms"
            << std::setw(9) << "rss_mb" << "\n";

  const double m7_step = quick ? 0.75 : 0.50;
  const auto lg_traj = sim::make_large_warehouse_trajectory(1, m7_step);
  const Pose2 lg_w2m = lg_traj.front().inverse();
  std::vector<Pose2> lg_gt;
  std::vector<Pose2> lg_odom;
  lg_gt.reserve(lg_traj.size());
  lg_odom.reserve(lg_traj.size());
  Pose2 lg_o{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < lg_traj.size(); ++i) {
    if (i > 0) {
      Pose2 d = lg_traj[i - 1].inverse() * lg_traj[i];
      d.x *= 1.015;
      d.y *= 1.015;
      d.theta = wrap_angle(d.theta * 1.01);
      lg_o = lg_o * d;
    }
    lg_gt.push_back(lg_w2m * lg_traj[i]);
    lg_odom.push_back(lg_o);
  }

  auto run_m7_profile = [&](const std::string & label, double res) {
      const auto lg_map = sim::make_large_warehouse(res);
      std::mt19937 m7_rng(2026);
      sim::ScanSimConfig sc;
      sc.beams = 360;
      sc.range_max = 18.0;
      sc.noise_std = 0.01;
      std::vector<Scan> lg_scans;
      lg_scans.reserve(lg_traj.size());
      for (const auto & p : lg_traj) {
        lg_scans.push_back(sim::make_scan(lg_map, p, sc, m7_rng));
      }

      MapperPipelineConfig pcfg;
      pcfg.core.submap.resolution = res;
      pcfg.core.submap.max_ray_range = 20.0;
      pcfg.core.submap_num_scans = 45;
      pcfg.core.keyframe_dist_m = 0.50;
      pcfg.core.keyframe_ang_rad = 0.15;
      pcfg.core.match_window_lin = 0.20;
      pcfg.core.match_window_ang = 0.12;
      pcfg.core.match_step_lin = std::max(res, 0.04);
      pcfg.core.enable_loop_closure = true;
      pcfg.core.async_loop_closure = true;
      pcfg.core.loop_min_submap_gap = 2;
      pcfg.core.loop_search_radius_m = 10.0;
      pcfg.core.loop_check_every_n_keyframes = 4;

      MapperPipeline pipeline(pcfg);
      std::vector<double> step_ms;
      std::vector<Pose2> est_poses;
      step_ms.reserve(lg_scans.size());
      est_poses.reserve(lg_scans.size());
      for (std::size_t i = 0; i < lg_scans.size(); ++i) {
        const double t = static_cast<double>(i) * 0.2;
        pipeline.push_odom(t, lg_odom[i]);
        const auto t0 = Clock::now();
        const auto upd = pipeline.process_scan(t, lg_scans[i]);
        step_ms.push_back(ms_since(t0));
        est_poses.push_back(upd.pose);
      }
      (void)pipeline.wait_async_idle(15000);

      const auto t_mb = Clock::now();
      const OccupancyGrid gmap = pipeline.build_global_map();
      const double mapbuild_ms = ms_since(t_mb);
      (void)gmap;

      std::vector<double> errs;
      errs.reserve(est_poses.size());
      for (std::size_t i = 0; i < est_poses.size(); ++i) {
        errs.push_back(std::hypot(
          est_poses[i].x - lg_gt[i].x, est_poses[i].y - lg_gt[i].y));
      }
      const Stat es = calc_stats(errs);
      const Stat ts = calc_stats(step_ms);
      const auto diag = pipeline.diagnostics();
      if (std::abs(res - 0.05) < 1e-6) {
        acceptance.m7_5cm_ms_p99 = ts.p99;
        acceptance.m7_5cm_mapbuild_ms = mapbuild_ms;
      }
      std::cout << std::left << std::setw(24) << label
                << std::right << std::fixed
                << std::setw(9) << std::setprecision(4) << es.mean
                << std::setw(9) << std::setprecision(4) << es.max
                << std::setw(6) << diag.num_finished_submaps
                << std::setw(6) << diag.num_loop_closures
                << std::setw(8) << std::setprecision(2) << ts.median
                << std::setw(8) << std::setprecision(2) << ts.p99
                << std::setw(11) << std::setprecision(1) << mapbuild_ms
                << std::setw(9) << std::setprecision(1) << read_peak_rss_mb() << "\n";
    };

  run_m7_profile("large_100x100_5cm", 0.05);
  if (!quick || only_m7) {
    run_m7_profile("large_100x100_2.5cm", 0.025);
  }

  auto fmt_json_num = [](double v) -> std::string {
      if (!std::isfinite(v)) {
        return "null";
      }
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.4f", v);
      return std::string(buf);
    };
  std::cout << "\nMAPPER_ACCEPTANCE_JSON: {"
            << "\"schema_version\":1,"
            << "\"units\":{"
            << "\"m1_async_ate_mean_mm\":\"mm\","
            << "\"m1_async_ate_max_mm\":\"mm\","
            << "\"m1_async_ms_med\":\"ms\","
            << "\"m2_noloop_along_max_mm\":\"mm\","
            << "\"m2_loop_along_max_mm\":\"mm\","
            << "\"m2_loop_ate_mean_mm\":\"mm\","
            << "\"m3_dyn_ghost_pct\":\"pct\","
            << "\"m6_handoff_accept_pct\":\"pct\","
            << "\"m6_handoff_pos_mean_mm\":\"mm\","
            << "\"m7_5cm_ms_p99\":\"ms\","
            << "\"m7_5cm_mapbuild_ms\":\"ms\"},"
            << "\"metrics\":{"
            << "\"m1_async_ate_mean_mm\":" << fmt_json_num(acceptance.m1_async_ate_mean_mm) << ","
            << "\"m1_async_ate_max_mm\":" << fmt_json_num(acceptance.m1_async_ate_max_mm) << ","
            << "\"m1_async_ms_med\":" << fmt_json_num(acceptance.m1_async_ms_med) << ","
            << "\"m2_noloop_along_max_mm\":" << fmt_json_num(acceptance.m2_noloop_along_max_mm)
            << ","
            << "\"m2_loop_along_max_mm\":" << fmt_json_num(acceptance.m2_loop_along_max_mm) << ","
            << "\"m2_loop_ate_mean_mm\":" << fmt_json_num(acceptance.m2_loop_ate_mean_mm) << ","
            << "\"m3_dyn_ghost_pct\":" << fmt_json_num(acceptance.m3_dyn_ghost_pct) << ","
            << "\"m6_handoff_accept_pct\":" << fmt_json_num(acceptance.m6_handoff_accept_pct)
            << ","
            << "\"m6_handoff_pos_mean_mm\":" << fmt_json_num(acceptance.m6_handoff_pos_mean_mm)
            << ","
            << "\"m7_5cm_ms_p99\":" << fmt_json_num(acceptance.m7_5cm_ms_p99) << ","
            << "\"m7_5cm_mapbuild_ms\":" << fmt_json_num(acceptance.m7_5cm_mapbuild_ms)
            << "}}\n";

  std::cout << "\nmapper benchmark done.\n";
  return 0;
}
