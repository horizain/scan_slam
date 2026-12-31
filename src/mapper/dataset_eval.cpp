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
// 统一离线公开数据集 2D 建图评测工具（零 ROS 依赖，可直接用于横比与 CI 门控）
//
// 支持输入格式：
//   - Carmen .clf / .gfs（FLASER / ROBOTLASER1，适配 Intel/MIT/Freiburg/ACES 等经典公开集）
//   - 统一文本流 .slocds（SCAN / IMU 记录，便于 rosbag 转换后接入 MiR100/德博/GP-SLAM-2D）
//
// 支持评测口径：
//   - Kümmerle/Burgard .relations 相对位姿关系误差（平移 Mean±Std/RMSE、旋转 Mean±Std/RMSE）
//   - TUM / 2D 轨迹真值 Umeyama SE(2) 对齐 ATE（RMSE/Mean/Median/Max）
//   - 单帧耗时 p50/p90/p99、实时倍率 RTF、建图与出图耗时、峰值 RSS (VmHWM)
// ============================================================================
#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "scan_slam/common/replay_pacer.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/common/slocds_recorder.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/mapper/mapper_core.hpp"
#include "scan_slam/mapper/mapper_pipeline.hpp"

namespace
{

using sloc::MapperConfig;
using sloc::MapperCore;
using sloc::MapperPipeline;
using sloc::MapperPipelineConfig;
using sloc::OccupancyGrid;
using sloc::Pose2;
using sloc::Scan;
using sloc::Vec2;
using sloc::kPi;
using sloc::wrap_angle;

struct ImuSample
{
  double stamp_s{0.0};
  double wz{0.0};
  bool has_tilt{false};
  double roll{0.0};
  double pitch{0.0};
};

struct DatasetFrame
{
  double stamp_s{0.0};
  bool has_odom{false};
  Pose2 odom{};
  Scan scan;
  std::vector<double> rel_times_s;
};

struct RelationGT
{
  double t1{0.0};
  double t2{0.0};
  Pose2 rel{};
};

struct GtPose
{
  double stamp_s{0.0};
  Pose2 pose{};
};

struct EvalArgs
{
  std::string input_path;
  std::string relations_path;
  std::string gt_tum_path;
  std::string json_out_path;
  std::string map_out_base;
  std::string save_ssmap_path;
  std::string traj_out_path;
  std::string algo_csv_path;
  std::string profile{"pro"};
  bool sync_mode{false};
  bool no_odom{false};
  bool coarse_loop_field{false};
  int gnc_tls_override{-1};  // -1 按默认，0 强制关闭，1 强制开启
  bool adaptive_trim{false};
  double resolution{-1.0};
  double max_range{-1.0};
  double max_free_range{-1.0};
  int submap_scans{-1};
  double loop_radius{-1.0};
  int max_frames{0};
  double playback_rate{0.0};
  double max_gap_s{2.0};
  bool drop_late_scans{false};
  bool enable_governor{false};
  std::string control_sock_path;
  double map_publish_period_s{0.0};
  bool sync_map_publish{false};
  int joint_calib_override{-1};  // -1 按 profile 默认，0 强制关闭，1 强制开启
  int ieskf_override{-1};        // -1 按 profile 默认，0 强制关闭，1 强制开启
  int local_smoother_override{-1};  // -1 按 profile 默认，0 强制关闭，1 强制开启
  bool final_reproject{false};
  double reproj_occ_thresh{-1.0};
  int reproj_min_occ_hits{-1};
  double reproj_grazing_angle_deg{-1.0};
  bool reproj_dynamic_filter{false};
  double reproj_dynamic_min_static_ratio{-1.0};
  bool reproj_thin_walls{false};
};

double read_peak_rss_mb()
{
  std::ifstream ifs("/proc/self/status");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      double kb = 0.0;
      if (iss >> kb) {
        return kb / 1024.0;
      }
    }
  }
  return 0.0;
}

double percentile_sorted(const std::vector<double> & sorted, double p)
{
  if (sorted.empty()) {
    return 0.0;
  }
  const double idx_f = std::clamp(p, 0.0, 1.0) * static_cast<double>(sorted.size() - 1u);
  const std::size_t idx = static_cast<std::size_t>(std::lround(idx_f));
  return sorted[std::min(idx, sorted.size() - 1u)];
}

void build_scan_points(
  const std::vector<double> & ranges,
  double angle_min,
  double angle_inc,
  double max_valid_range,
  const Pose2 & base_to_laser,
  Scan & out)
{
  out.points.clear();
  out.origins.clear();
  out.points.reserve(ranges.size());
  const bool has_offset =
    std::hypot(base_to_laser.x, base_to_laser.y) > 1e-4 ||
    std::abs(base_to_laser.theta) > 1e-4;
  if (has_offset) {
    out.origins.reserve(ranges.size());
  }
  const double cl = std::cos(base_to_laser.theta);
  const double sl = std::sin(base_to_laser.theta);
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    const double r = ranges[i];
    if (!std::isfinite(r) || r < 0.05 || r >= max_valid_range) {
      continue;
    }
    const double a = angle_min + static_cast<double>(i) * angle_inc;
    const double lx = r * std::cos(a);
    const double ly = r * std::sin(a);
    if (has_offset) {
      const double bx = base_to_laser.x + cl * lx - sl * ly;
      const double by = base_to_laser.y + sl * lx + cl * ly;
      out.points.emplace_back(bx, by);
      out.origins.emplace_back(base_to_laser.x, base_to_laser.y);
    } else {
      out.points.emplace_back(lx, ly);
    }
  }
}

bool load_dataset(
  const std::string & path,
  double max_range_filter,
  int max_frames,
  std::vector<DatasetFrame> & frames,
  std::vector<ImuSample> & imus,
  std::string & err)
{
  frames.clear();
  imus.clear();
  if (sloc::is_slocraw_file(path)) {
    sloc::SlocRawDataset raw;
    if (!sloc::read_slocraw_file(path, raw, err)) {
      return false;
    }
    imus.reserve(raw.imus.size());
    for (const auto & im : raw.imus) {
      ImuSample s{};
      s.stamp_s = im.stamp_s;
      s.wz = im.wz;
      imus.push_back(s);
    }
    frames.reserve(raw.scans.size());
    for (auto & sc : raw.scans) {
      if (max_frames > 0 && static_cast<int>(frames.size()) >= max_frames) {
        break;
      }
      DatasetFrame fr;
      fr.stamp_s = sc.stamp_s;
      fr.has_odom = sc.have_odom;
      fr.odom = sc.odom_pose;
      fr.scan = std::move(sc.scan);
      fr.rel_times_s = std::move(sc.rel_times_s);
      if (fr.scan.points.size() >= 10u) {
        frames.push_back(std::move(fr));
      }
    }
    return !frames.empty();
  }
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    err = "cannot open dataset: " + path;
    return false;
  }
  frames.clear();
  imus.clear();
  std::string line;
  std::vector<std::size_t> last_valid_beam_indices;
  std::size_t last_raw_beam_count = 0u;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream iss(line);
    std::string tag;
    if (!(iss >> tag)) {
      continue;
    }
    if (tag == "FLASER") {
      int n = 0;
      if (!(iss >> n) || n <= 0) {
        continue;
      }
      std::vector<double> ranges(static_cast<std::size_t>(n));
      bool ok = true;
      for (int i = 0; i < n; ++i) {
        if (!(iss >> ranges[static_cast<std::size_t>(i)])) {
          ok = false;
          break;
        }
      }
      double lx = 0.0, ly = 0.0, lth = 0.0;
      double ox = 0.0, oy = 0.0, oth = 0.0;
      double stamp = 0.0;
      if (!ok || !(iss >> lx >> ly >> lth >> ox >> oy >> oth >> stamp)) {
        continue;
      }
      const Pose2 odom_p(ox, oy, wrap_angle(oth));
      const Pose2 laser_p(lx, ly, wrap_angle(lth));
      const Pose2 base_to_laser = odom_p.inverse() * laser_p;
      DatasetFrame fr;
      fr.stamp_s = stamp;
      fr.has_odom = true;
      fr.odom = odom_p;
      const double angle_inc = (n == 361) ? (kPi / 360.0) : (kPi / static_cast<double>(n));
      const double angle_min = -0.5 * kPi;
      const double range_cap = std::min(max_range_filter, 79.0);
      build_scan_points(ranges, angle_min, angle_inc, range_cap, base_to_laser, fr.scan);
      if (fr.scan.points.size() >= 10u) {
        frames.push_back(std::move(fr));
      }
    } else if (tag == "ROBOTLASER1") {
      int laser_type = 0, remission_mode = 0, n = 0;
      double start_ang = 0.0, fov = 0.0, ang_res = 0.0, max_r = 0.0, acc = 0.0;
      if (!(iss >> laser_type >> start_ang >> fov >> ang_res >> max_r >> acc >>
        remission_mode >> n) || n <= 0)
      {
        continue;
      }
      std::vector<double> ranges(static_cast<std::size_t>(n));
      bool ok = true;
      for (int i = 0; i < n; ++i) {
        if (!(iss >> ranges[static_cast<std::size_t>(i)])) {
          ok = false;
          break;
        }
      }
      int n_rem = 0;
      if (!ok || !(iss >> n_rem) || n_rem < 0) {
        continue;
      }
      for (int i = 0; i < n_rem; ++i) {
        double dummy = 0.0;
        if (!(iss >> dummy)) {
          ok = false;
          break;
        }
      }
      double lx = 0.0, ly = 0.0, lth = 0.0;
      double ox = 0.0, oy = 0.0, oth = 0.0;
      double tv = 0.0, rv = 0.0, fsd = 0.0, ssd = 0.0, ta = 0.0, stamp = 0.0;
      if (!ok || !(iss >> lx >> ly >> lth >> ox >> oy >> oth >>
        tv >> rv >> fsd >> ssd >> ta >> stamp))
      {
        continue;
      }
      const Pose2 odom_p(ox, oy, wrap_angle(oth));
      const Pose2 laser_p(lx, ly, wrap_angle(lth));
      const Pose2 base_to_laser = odom_p.inverse() * laser_p;
      DatasetFrame fr;
      fr.stamp_s = stamp;
      fr.has_odom = true;
      fr.odom = odom_p;
      const double range_cap = std::min(max_range_filter, std::max(1.0, max_r - 0.1));
      build_scan_points(ranges, start_ang, ang_res, range_cap, base_to_laser, fr.scan);
      if (fr.scan.points.size() >= 10u) {
        frames.push_back(std::move(fr));
      }
    } else if (tag == "SCAN") {
      double stamp = 0.0, ox = 0.0, oy = 0.0, oth = 0.0;
      double ang_min = 0.0, ang_inc = 0.0, max_r = 0.0;
      int n = 0;
      if (!(iss >> stamp >> ox >> oy >> oth >> ang_min >> ang_inc >> max_r >> n) || n <= 0) {
        continue;
      }
      std::vector<double> ranges(static_cast<std::size_t>(n));
      bool ok = true;
      for (int i = 0; i < n; ++i) {
        if (!(iss >> ranges[static_cast<std::size_t>(i)])) {
          ok = false;
          break;
        }
      }
      if (!ok) {
        continue;
      }
      DatasetFrame fr;
      fr.stamp_s = stamp;
      fr.has_odom = true;
      fr.odom = Pose2(ox, oy, wrap_angle(oth));
      const double range_cap = std::min(max_range_filter, std::max(1.0, max_r - 0.05));
      build_scan_points(ranges, ang_min, ang_inc, range_cap, Pose2{}, fr.scan);
      last_valid_beam_indices.clear();
      last_raw_beam_count = ranges.size();
      last_valid_beam_indices.reserve(fr.scan.points.size());
      for (std::size_t i = 0; i < ranges.size(); ++i) {
        const double r = ranges[i];
        if (std::isfinite(r) && r >= 0.05 && r < range_cap) {
          last_valid_beam_indices.push_back(i);
        }
      }
      if (fr.scan.points.size() >= 10u) {
        frames.push_back(std::move(fr));
      }
    } else if (tag == "INTENSITY" && !frames.empty()) {
      double istamp = 0.0;
      int n = 0;
      if ((iss >> istamp >> n) && n > 0 &&
        std::abs(frames.back().stamp_s - istamp) <= 1e-4)
      {
        std::vector<float> raw_i(static_cast<std::size_t>(n), 0.0f);
        bool ok = true;
        for (int i = 0; i < n; ++i) {
          if (!(iss >> raw_i[static_cast<std::size_t>(i)])) {
            ok = false;
            break;
          }
        }
        if (ok) {
          if (raw_i.size() == frames.back().scan.points.size()) {
            frames.back().scan.intensities = std::move(raw_i);
          } else if (
            raw_i.size() == last_raw_beam_count &&
            last_valid_beam_indices.size() == frames.back().scan.points.size()) {
            frames.back().scan.intensities.resize(last_valid_beam_indices.size());
            for (std::size_t k = 0; k < last_valid_beam_indices.size(); ++k) {
              frames.back().scan.intensities[k] = raw_i[last_valid_beam_indices[k]];
            }
          }
        }
      }
    } else if (tag == "IMU") {
      ImuSample im;
      if (iss >> im.stamp_s >> im.wz) {
        if (iss >> im.roll >> im.pitch) {
          im.has_tilt = true;
        }
        imus.push_back(im);
      }
    }
    if (max_frames > 0 && static_cast<int>(frames.size()) >= max_frames) {
      break;
    }
  }
  if (frames.empty()) {
    err = "no valid laser frames parsed from: " + path;
    return false;
  }
  return true;
}

bool load_relations(const std::string & path, std::vector<RelationGT> & rels)
{
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return false;
  }
  rels.clear();
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream iss(line);
    double t1 = 0.0, t2 = 0.0, dx = 0.0, dy = 0.0, dz = 0.0;
    double dr = 0.0, dp = 0.0, dyaw = 0.0;
    if (iss >> t1 >> t2 >> dx >> dy >> dz >> dr >> dp >> dyaw) {
      rels.push_back({t1, t2, Pose2(dx, dy, wrap_angle(dyaw))});
    }
  }
  return !rels.empty();
}

bool load_gt_tum(const std::string & path, std::vector<GtPose> & gts)
{
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return false;
  }
  gts.clear();
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream iss(line);
    std::vector<double> vals;
    double v = 0.0;
    while (iss >> v) {
      vals.push_back(v);
    }
    if (vals.size() >= 8u) {
      const double qx = vals[4], qy = vals[5], qz = vals[6], qw = vals[7];
      const double yaw = std::atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz));
      gts.push_back({vals[0], Pose2(vals[1], vals[2], wrap_angle(yaw))});
    } else if (vals.size() >= 4u) {
      gts.push_back({vals[0], Pose2(vals[1], vals[2], wrap_angle(vals[3]))});
    }
  }
  return !gts.empty();
}

int find_nearest_index(const std::vector<double> & stamps, double target, double max_dt)
{
  if (stamps.empty()) {
    return -1;
  }
  auto it = std::lower_bound(stamps.begin(), stamps.end(), target);
  int best = -1;
  double best_dt = max_dt + 1.0;
  auto check = [&](std::vector<double>::const_iterator cand) {
      if (cand == stamps.end()) {
        return;
      }
      const double dt = std::abs(*cand - target);
      if (dt <= max_dt && dt < best_dt) {
        best_dt = dt;
        best = static_cast<int>(cand - stamps.begin());
      }
    };
  check(it);
  if (it != stamps.begin()) {
    check(it - 1);
  }
  return best;
}

struct RelationStats
{
  std::size_t total{0};
  std::size_t evaluated{0};
  double trans_mean_m{0.0};
  double trans_std_m{0.0};
  double trans_rmse_m{0.0};
  double trans_max_m{0.0};
  double rot_mean_deg{0.0};
  double rot_std_deg{0.0};
  double rot_rmse_deg{0.0};
  double rot_max_deg{0.0};
};

RelationStats eval_relations(
  const std::vector<double> & stamps,
  const std::vector<Pose2> & poses,
  const std::vector<RelationGT> & rels)
{
  RelationStats st;
  st.total = rels.size();
  std::vector<double> te;
  std::vector<double> re;
  te.reserve(rels.size());
  re.reserve(rels.size());

  std::vector<std::pair<double, int>> sorted_stamps;
  sorted_stamps.reserve(stamps.size());
  for (std::size_t i = 0; i < stamps.size(); ++i) {
    sorted_stamps.emplace_back(stamps[i], static_cast<int>(i));
  }
  std::sort(sorted_stamps.begin(), sorted_stamps.end());
  auto lookup_nearest = [&](double t, double max_dt) -> int {
      auto it = std::lower_bound(
        sorted_stamps.begin(), sorted_stamps.end(), t,
        [](const std::pair<double, int> & a, double val) {return a.first < val;});
      int best = -1;
      double best_dt = max_dt;
      auto chk = [&](decltype(it) cand) {
          if (cand == sorted_stamps.end()) {return;}
          const double dt = std::abs(cand->first - t);
          if (dt <= best_dt) {
            best_dt = dt;
            best = cand->second;
          }
        };
      chk(it);
      if (it != sorted_stamps.begin()) {chk(it - 1);}
      return best;
    };

  for (const auto & r : rels) {
    const int i1 = lookup_nearest(r.t1, 0.05);
    const int i2 = lookup_nearest(r.t2, 0.05);
    if (i1 < 0 || i2 < 0) {
      continue;
    }
    const Pose2 est_rel = poses[static_cast<std::size_t>(i1)].inverse() *
      poses[static_cast<std::size_t>(i2)];
    const Pose2 err = r.rel.inverse() * est_rel;
    const double d_trans = std::hypot(err.x, err.y);
    const double d_rot_deg = std::abs(wrap_angle(err.theta)) * 180.0 / kPi;
    te.push_back(d_trans);
    re.push_back(d_rot_deg);
    st.trans_max_m = std::max(st.trans_max_m, d_trans);
    st.rot_max_deg = std::max(st.rot_max_deg, d_rot_deg);
  }
  st.evaluated = te.size();
  if (te.empty()) {
    return st;
  }
  auto calc_m_s_r = [](const std::vector<double> & v, double & mean, double & sd, double & rmse) {
      double sum = 0.0;
      double sq = 0.0;
      for (double x : v) {
        sum += x;
        sq += x * x;
      }
      mean = sum / static_cast<double>(v.size());
      rmse = std::sqrt(sq / static_cast<double>(v.size()));
      double var = 0.0;
      for (double x : v) {
        const double d = x - mean;
        var += d * d;
      }
      sd = std::sqrt(var / static_cast<double>(v.size()));
    };
  calc_m_s_r(te, st.trans_mean_m, st.trans_std_m, st.trans_rmse_m);
  calc_m_s_r(re, st.rot_mean_deg, st.rot_std_deg, st.rot_rmse_deg);
  return st;
}

struct AteStats
{
  std::size_t total{0};
  std::size_t matched{0};
  double rmse_m{0.0};
  double mean_m{0.0};
  double median_m{0.0};
  double max_m{0.0};
};

AteStats eval_ate_se2(
  const std::vector<double> & stamps,
  const std::vector<Pose2> & poses,
  const std::vector<GtPose> & gts)
{
  AteStats st;
  std::vector<Vec2> P_est;
  std::vector<Vec2> P_gt;
  for (const auto & g : gts) {
    const int idx = find_nearest_index(stamps, g.stamp_s, 0.05);
    if (idx >= 0) {
      const auto & p = poses[static_cast<std::size_t>(idx)];
      P_est.emplace_back(p.x, p.y);
      P_gt.emplace_back(g.pose.x, g.pose.y);
    }
  }
  st.total = gts.size();
  st.matched = P_est.size();
  if (P_est.size() < 2u) {
    return st;
  }
  Vec2 mean_e = Vec2::Zero();
  Vec2 mean_g = Vec2::Zero();
  for (std::size_t i = 0; i < P_est.size(); ++i) {
    mean_e += P_est[i];
    mean_g += P_gt[i];
  }
  mean_e /= static_cast<double>(P_est.size());
  mean_g /= static_cast<double>(P_gt.size());

  Eigen::Matrix2d H = Eigen::Matrix2d::Zero();
  for (std::size_t i = 0; i < P_est.size(); ++i) {
    H += (P_est[i] - mean_e) * (P_gt[i] - mean_g).transpose();
  }
  Eigen::JacobiSVD<Eigen::Matrix2d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix2d R = svd.matrixV() * svd.matrixU().transpose();
  if (R.determinant() < 0.0) {
    Eigen::Matrix2d V = svd.matrixV();
    V.col(1) *= -1.0;
    R = V * svd.matrixU().transpose();
  }
  const Vec2 t = mean_g - R * mean_e;

  std::vector<double> errs;
  errs.reserve(P_est.size());
  double sum = 0.0;
  double sq = 0.0;
  for (std::size_t i = 0; i < P_est.size(); ++i) {
    const double e = (R * P_est[i] + t - P_gt[i]).norm();
    errs.push_back(e);
    sum += e;
    sq += e * e;
    st.max_m = std::max(st.max_m, e);
  }
  std::sort(errs.begin(), errs.end());
  st.mean_m = sum / static_cast<double>(errs.size());
  st.rmse_m = std::sqrt(sq / static_cast<double>(errs.size()));
  st.median_m = percentile_sorted(errs, 0.50);
  return st;
}

void apply_profile(const std::string & profile, MapperPipelineConfig & pcfg)
{
  pcfg.core.enable_loop_closure = true;
  pcfg.core.final_map_reproject = false;
  pcfg.core.loop_map_resolution_m = 0.05;
  if (profile == "lite") {
    pcfg.core.submap.resolution = 0.05;
    pcfg.core.scan_subsample = 2;
    pcfg.core.submap_num_scans = 40;
    pcfg.core.loop_check_every_n_keyframes = 4;
    pcfg.core.loop_max_local_candidates = 4;
    pcfg.core.loop_max_edges_per_check = 1;
    pcfg.core.max_cached_loop_fields = 16;
    pcfg.core.graph_opt.enable_joint_calib_opt = false;
    pcfg.core.enable_frontend_ieskf = false;
  } else if (profile == "max") {
    pcfg.core.submap.resolution = 0.025;
    pcfg.core.scan_subsample = 1;
    pcfg.core.submap_num_scans = 50;
    pcfg.core.loop_check_every_n_keyframes = 3;
    pcfg.core.loop_max_local_candidates = 8;
    pcfg.core.loop_max_edges_per_check = 2;
    pcfg.core.max_cached_loop_fields = 64;
    pcfg.core.graph_opt.enable_joint_calib_opt = true;
    pcfg.core.enable_frontend_ieskf = true;
  } else {
    // 默认 pro 档位
    pcfg.core.submap.resolution = 0.05;
    pcfg.core.scan_subsample = 1;
    pcfg.core.submap_num_scans = 45;
    pcfg.core.loop_check_every_n_keyframes = 3;
    pcfg.core.loop_max_local_candidates = 6;
    pcfg.core.loop_max_edges_per_check = 2;
    pcfg.core.max_cached_loop_fields = 16;
    pcfg.core.graph_opt.enable_joint_calib_opt = true;
    pcfg.core.enable_frontend_ieskf = true;
  }
}

bool parse_args(int argc, char ** argv, EvalArgs & a)
{
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const std::string & opt) -> std::string {
        if (i + 1 >= argc) {
          std::cerr << "Missing value for " << opt << "\n";
          return "";
        }
        return argv[++i];
      };
    if (arg == "--input") {
      a.input_path = need_val(arg);
    } else if (arg == "--relations") {
      a.relations_path = need_val(arg);
    } else if (arg == "--gt-tum") {
      a.gt_tum_path = need_val(arg);
    } else if (arg == "--json-out") {
      a.json_out_path = need_val(arg);
    } else if (arg == "--map-out") {
      a.map_out_base = need_val(arg);
    } else if (arg == "--save-ssmap") {
      a.save_ssmap_path = need_val(arg);
    } else if (arg == "--traj-out") {
      a.traj_out_path = need_val(arg);
    } else if (arg == "--algo-csv") {
      a.algo_csv_path = need_val(arg);
    } else if (arg == "--profile") {
      a.profile = need_val(arg);
    } else if (arg == "--sync") {
      a.sync_mode = true;
    } else if (arg == "--no-odom") {
      a.no_odom = true;
    } else if (arg == "--coarse-loop-field") {
      a.coarse_loop_field = true;
    } else if (arg == "--gnc-tls") {
      a.gnc_tls_override = 1;
    } else if (arg == "--no-gnc-tls") {
      a.gnc_tls_override = 0;
    } else if (arg == "--adaptive-trim") {
      a.adaptive_trim = true;
    } else if (arg == "--resolution") {
      a.resolution = std::stod(need_val(arg));
    } else if (arg == "--max-range") {
      a.max_range = std::stod(need_val(arg));
    } else if (arg == "--max-free-range") {
      a.max_free_range = std::stod(need_val(arg));
    } else if (arg == "--submap-scans") {
      a.submap_scans = std::stoi(need_val(arg));
    } else if (arg == "--loop-radius") {
      a.loop_radius = std::stod(need_val(arg));
    } else if (arg == "--max-frames") {
      a.max_frames = std::stoi(need_val(arg));
    } else if (arg == "--realtime") {
      a.playback_rate = 1.0;
    } else if (arg == "--rate") {
      a.playback_rate = std::stod(need_val(arg));
    } else if (arg == "--max-gap-s") {
      a.max_gap_s = std::stod(need_val(arg));
    } else if (arg == "--drop-late") {
      a.drop_late_scans = true;
    } else if (arg == "--enable-governor") {
      a.enable_governor = true;
    } else if (arg == "--control-sock") {
      a.control_sock_path = need_val(arg);
    } else if (arg == "--map-publish-period-s") {
      a.map_publish_period_s = std::stod(need_val(arg));
    } else if (arg == "--sync-map-publish") {
      a.sync_map_publish = true;
    } else if (arg == "--joint-calib") {
      a.joint_calib_override = 1;
    } else if (arg == "--no-joint-calib") {
      a.joint_calib_override = 0;
    } else if (arg == "--ieskf") {
      a.ieskf_override = 1;
    } else if (arg == "--no-ieskf") {
      a.ieskf_override = 0;
    } else if (arg == "--local-smoother") {
      a.local_smoother_override = 1;
    } else if (arg == "--no-local-smoother") {
      a.local_smoother_override = 0;
    } else if (arg == "--final-reproject") {
      a.final_reproject = true;
    } else if (arg == "--reproj-occ-thresh") {
      a.reproj_occ_thresh = std::stod(need_val(arg));
    } else if (arg == "--reproj-min-hits") {
      a.reproj_min_occ_hits = std::stoi(need_val(arg));
    } else if (arg == "--reproj-grazing-deg") {
      a.reproj_grazing_angle_deg = std::stod(need_val(arg));
    } else if (arg == "--reproj-dynamic-filter") {
      a.reproj_dynamic_filter = true;
    } else if (arg == "--reproj-dynamic-min-static-ratio") {
      a.reproj_dynamic_min_static_ratio = std::stod(need_val(arg));
    } else if (arg == "--reproj-thin-walls") {
      a.reproj_thin_walls = true;
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: scan_mapper_dataset_eval --input <file.clf|.slocds|.slocraw> "
                << "[--relations <file.relations>] [--gt-tum <gt.txt>] "
                << "[--profile lite|pro|max] [--sync] [--no-odom] "
                << "[--max-range <m>] [--max-free-range <m>] "
                << "[--joint-calib | --no-joint-calib] [--ieskf | --no-ieskf] "
                << "[--local-smoother | --no-local-smoother] "
                << "[--final-reproject] [--reproj-occ-thresh <p>] [--reproj-min-hits <n>] "
                << "[--reproj-grazing-deg <deg>] [--reproj-dynamic-filter] "
                << "[--reproj-dynamic-min-static-ratio <r>] [--reproj-thin-walls] "
                << "[--gnc-tls | --no-gnc-tls] "
                << "[--realtime | --rate <mult>] [--max-gap-s <sec>] [--drop-late] "
                << "[--control-sock <path>] [--enable-governor] "
                << "[--algo-csv <out.csv>] [--json-out <out.json>] "
                << "[--map-out <base>] [--traj-out <tum.txt>]\n";
      return false;
    }
  }
  return !a.input_path.empty();
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc > 1 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v")) {
    std::cout << sloc::version_banner() << "\n";
    return 0;
  }
  EvalArgs args;
  if (!parse_args(argc, argv, args)) {
    return 1;
  }

  std::vector<DatasetFrame> frames;
  std::vector<ImuSample> imus;
  std::string err;
  const double raw_range_cap = args.max_range > 0.0 ? args.max_range : 30.0;
  if (!load_dataset(args.input_path, raw_range_cap, args.max_frames, frames, imus, err)) {
    std::cerr << "Error: " << err << "\n";
    return 2;
  }

  MapperPipelineConfig pcfg;
  apply_profile(args.profile, pcfg);
  if (args.coarse_loop_field) {
    pcfg.core.enable_coarse_loop_field = true;
    pcfg.core.loop_map_resolution_m = std::max(pcfg.core.loop_map_resolution_m, 0.10);
  }
  if (args.gnc_tls_override >= 0) {
    pcfg.core.graph_opt.use_gnc_tls = (args.gnc_tls_override == 1);
  }
  if (args.adaptive_trim) {
    pcfg.core.enable_adaptive_trim_dist = true;
  }
  if (args.max_range > 0.0) {
    pcfg.core.submap.max_ray_range = args.max_range;
  }
  if (args.max_free_range >= 0.0) {
    pcfg.core.submap.max_free_ray_range = args.max_free_range;
  }
  pcfg.core.async_loop_closure = !args.sync_mode;
  if (args.resolution > 0.0) {
    pcfg.core.submap.resolution = args.resolution;
  }
  if (args.submap_scans > 0) {
    pcfg.core.submap_num_scans = args.submap_scans;
  }
  if (args.loop_radius > 0.0) {
    pcfg.core.loop_search_radius_m = args.loop_radius;
  }
  if (!imus.empty()) {
    pcfg.core.use_imu = true;
  }
  if (args.joint_calib_override >= 0) {
    pcfg.core.graph_opt.enable_joint_calib_opt = (args.joint_calib_override == 1);
  }
  if (args.ieskf_override >= 0) {
    pcfg.core.enable_frontend_ieskf = (args.ieskf_override == 1);
  }
  if (args.local_smoother_override >= 0) {
    pcfg.core.local_smoother.enabled = (args.local_smoother_override == 1);
  }
  if (args.final_reproject) {
    pcfg.core.final_map_reproject = true;
  }
  if (args.reproj_occ_thresh > 0.0) {
    pcfg.core.reproj_occ_thresh = args.reproj_occ_thresh;
  }
  if (args.reproj_min_occ_hits > 0) {
    pcfg.core.reproj_min_occ_hits = args.reproj_min_occ_hits;
  }
  if (args.reproj_grazing_angle_deg >= 0.0) {
    pcfg.core.reproj_grazing_angle_deg = args.reproj_grazing_angle_deg;
  }
  if (args.reproj_dynamic_filter) {
    pcfg.core.reproj_enable_dynamic_filter = true;
  }
  if (args.reproj_dynamic_min_static_ratio >= 0.0) {
    pcfg.core.reproj_dynamic_min_static_ratio = args.reproj_dynamic_min_static_ratio;
  }
  if (args.reproj_thin_walls) {
    pcfg.core.reproj_thin_walls = true;
  }
  pcfg.enable_resource_governor = args.enable_governor;
  pcfg.control_socket_path = args.control_sock_path;

  sloc::ReplayPacerConfig pacer_cfg;
  pacer_cfg.rate = args.playback_rate;
  pacer_cfg.max_gap_s = args.max_gap_s;
  pacer_cfg.drop_late_scans = args.drop_late_scans;
  sloc::ReplayPacer pacer(pacer_cfg);

  std::vector<double> stamps;
  std::vector<Pose2> final_poses;
  std::vector<int> frame_kf_id;
  std::vector<Pose2> frame_offsets;
  std::vector<double> frame_ms;
  std::vector<double> post_frame_ms;
  stamps.reserve(frames.size());
  final_poses.reserve(frames.size());
  frame_offsets.reserve(frames.size());
  frame_kf_id.reserve(frames.size());
  frame_ms.reserve(frames.size());
  post_frame_ms.reserve(frames.size());

  const auto t_total_0 = std::chrono::steady_clock::now();
  std::size_t imu_idx = 0;

  std::size_t num_keyframes = 0;
  std::size_t num_submaps = 0;
  std::size_t num_loops = 0;
  std::size_t num_global_loops = 0;
  std::uint64_t worker_dropped = 0;
  std::uint64_t async_map_builds = 0;
  std::uint64_t async_map_coalesced = 0;
  std::uint64_t frozen_map_cache_hits = 0;
  std::uint64_t frozen_map_cache_misses = 0;
  std::uint64_t ieskf_direct_frames = 0;
  std::uint64_t ieskf_fallback_frames = 0;
  std::uint64_t local_smoother_solves = 0;
  std::uint64_t local_smoother_accepted = 0;
  double mapbuild_ms = 0.0;
  // The keyframe itself can move between scans when a loop is applied.
  // The insertion-time pose would count that correction twice at export.
  int last_kf = -1;
  const auto record_pose = [&](const sloc::MapperUpdate & upd) {
      if (upd.keyframe_inserted && upd.keyframe_id >= 0) {
        last_kf = upd.keyframe_id;
      }
      final_poses.push_back(upd.pose);
      frame_kf_id.push_back(last_kf);
      frame_offsets.push_back(upd.pose_in_keyframe);
    };

  const auto reconstruct_final_poses = [&](const std::vector<Pose2> & kf_opt_poses) {
      for (std::size_t i = 0; i < final_poses.size(); ++i) {
        const int kid = frame_kf_id[i];
        if (kid >= 0 && static_cast<std::size_t>(kid) < kf_opt_poses.size()) {
          final_poses[i] = kf_opt_poses[static_cast<std::size_t>(kid)] * frame_offsets[i];
        }
      }
    };

  std::ofstream algo_csv;
  if (!args.algo_csv_path.empty()) {
    algo_csv.open(args.algo_csv_path);
    if (algo_csv.is_open()) {
      algo_csv << "stamp_s,pose_x,pose_y,pose_theta,m2o_x,m2o_y,m2o_theta,"
               << "match_score,match_inlier_ratio,known_overlap_ratio,match_cpu_ms,"
               << "gyro_bias,keyframe_id,num_keyframes,num_finished_submaps,"
               << "num_loop_closures,new_loop_closures,consecutive_match_failures,"
               << "fault_flags,keyframe_inserted,match_accepted,map_write_allowed\n";
    }
  }
  if (args.sync_mode) {
    MapperCore core(pcfg.core);
    for (std::size_t i = 0; i < frames.size(); ++i) {
      const auto & fr = frames[i];
      while (imu_idx < imus.size() && imus[imu_idx].stamp_s <= fr.stamp_s) {
        (void)pacer.wait_for(imus[imu_idx].stamp_s, false);
        if (imu_idx > 0) {
          const double dt = imus[imu_idx].stamp_s - imus[imu_idx - 1].stamp_s;
          if (dt > 0.0 && dt <= 0.5) {
            core.onImuGyro(imus[imu_idx].wz, dt);
          }
        }
        if (imus[imu_idx].has_tilt) {
          core.onImuTilt(imus[imu_idx].roll, imus[imu_idx].pitch);
        }
        ++imu_idx;
      }
      if (i + 1u < frames.size() && pacer.should_drop_scan(frames[i + 1u].stamp_s)) {
        continue;
      }
      (void)pacer.wait_for(fr.stamp_s, true);
      const auto t0 = std::chrono::steady_clock::now();
      const auto upd = (fr.has_odom && !args.no_odom) ?
        core.processScan(fr.stamp_s, fr.scan, fr.odom) :
        core.processScanWithDelta(fr.stamp_s, fr.scan, Pose2{}, false);
      const auto t1 = std::chrono::steady_clock::now();
      const double fms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      frame_ms.push_back(fms);
      if (algo_csv.is_open()) {
        const Pose2 m2o = fr.has_odom ? (upd.pose * fr.odom.inverse()) : Pose2{};
        algo_csv << std::fixed << std::setprecision(6)
                 << fr.stamp_s << "," << upd.pose.x << "," << upd.pose.y << ","
                 << upd.pose.theta << "," << m2o.x << "," << m2o.y << "," << m2o.theta << ","
                 << upd.match_score << "," << upd.match_inlier_ratio << ","
                 << upd.known_overlap_ratio << "," << fms << "," << upd.gyro_bias << ","
                 << upd.keyframe_id << "," << core.numKeyframes() << ","
                 << upd.num_finished_submaps << "," << upd.total_loop_closures << ","
                 << upd.new_loop_closures << "," << upd.consecutive_match_failures << ","
                 << upd.fault_flags << ","
                 << (upd.keyframe_inserted ? "True" : "False") << ","
                 << (upd.match_accepted ? "True" : "False") << ","
                 << (upd.map_write_allowed ? "True" : "False") << "\n";
      }
      const auto t2 = std::chrono::steady_clock::now();
      post_frame_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
      stamps.push_back(fr.stamp_s);
      record_pose(upd);
    }
    (void)core.optimizeGraph();
    num_keyframes = core.numKeyframes();
    num_submaps = core.numFinishedSubmaps();
    num_loops = core.numLoopClosures();
    num_global_loops = core.numGlobalLoopClosures();
    ieskf_direct_frames = core.ieskfDirectFrames();
    ieskf_fallback_frames = core.ieskfFallbackFrames();
    const auto sm_diag = core.localSmootherDiagnostics();
    local_smoother_solves = sm_diag.total_solves;
    local_smoother_accepted = sm_diag.accepted_solves;

    std::vector<Pose2> kf_opt(num_keyframes);
    for (std::size_t k = 0; k < num_keyframes; ++k) {
      kf_opt[k] = core.keyframePose(core.keyframeIdAt(k));
    }
    reconstruct_final_poses(kf_opt);

    const auto mb0 = std::chrono::steady_clock::now();
    if (!args.map_out_base.empty()) {
      std::string map_err;
      if (!core.saveMapYaml(args.map_out_base, map_err)) {
        std::cerr << "Warning: saveMapYaml failed: " << map_err << "\n";
      }
    } else {
      (void)core.buildGlobalMap();
    }
    if (!args.save_ssmap_path.empty()) {
      std::string ss_err;
      if (!core.saveSession(args.save_ssmap_path, ss_err)) {
        std::cerr << "Warning: saveSession failed: " << ss_err << "\n";
      }
    }
    mapbuild_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - mb0).count();
  } else {
    MapperPipeline pipeline(pcfg);
    double last_map_pub_stamp = -1e18;
    for (std::size_t i = 0; i < frames.size(); ++i) {
      const auto & fr = frames[i];
      while (imu_idx < imus.size() && imus[imu_idx].stamp_s <= fr.stamp_s) {
        (void)pacer.wait_for(imus[imu_idx].stamp_s, false);
        (void)pipeline.push_imu_gyro(imus[imu_idx].stamp_s, imus[imu_idx].wz);
        ++imu_idx;
      }
      if (i + 1u < frames.size() && pacer.should_drop_scan(frames[i + 1u].stamp_s)) {
        continue;
      }
      (void)pacer.wait_for(fr.stamp_s, true);
      const auto t0 = std::chrono::steady_clock::now();
      const auto upd = pipeline.process_scan_with_odom(
        fr.stamp_s, fr.scan, fr.has_odom && !args.no_odom, fr.odom, fr.rel_times_s);
      if (args.map_publish_period_s > 0.0 &&
        (fr.stamp_s - last_map_pub_stamp) >= args.map_publish_period_s)
      {
        last_map_pub_stamp = fr.stamp_s;
        if (args.sync_map_publish) {
          (void)pipeline.build_global_map();
        } else {
          (void)pipeline.poll_async_global_map();
        }
      }
      const auto t1 = std::chrono::steady_clock::now();
      const double fms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      frame_ms.push_back(fms);
      if (algo_csv.is_open()) {
        const auto m2o = pipeline.map_to_odom();
        algo_csv << std::fixed << std::setprecision(6)
                 << fr.stamp_s << "," << upd.pose.x << "," << upd.pose.y << ","
                 << upd.pose.theta << "," << m2o.x << "," << m2o.y << "," << m2o.theta << ","
                 << upd.match_score << "," << upd.match_inlier_ratio << ","
                 << upd.known_overlap_ratio << "," << fms << "," << upd.gyro_bias << ","
                 << upd.keyframe_id << "," << pipeline.diagnostics().num_keyframes << ","
                 << upd.num_finished_submaps << "," << upd.total_loop_closures << ","
                 << upd.new_loop_closures << "," << upd.consecutive_match_failures << ","
                 << upd.fault_flags << ","
                 << (upd.keyframe_inserted ? "True" : "False") << ","
                 << (upd.match_accepted ? "True" : "False") << ","
                 << (upd.map_write_allowed ? "True" : "False") << "\n";
      }
      const auto t2 = std::chrono::steady_clock::now();
      post_frame_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
      stamps.push_back(fr.stamp_s);
      record_pose(upd);
    }
    std::vector<Pose2> kf_opt;
    (void)pipeline.finalize_and_keyframe_poses(kf_opt, 30000);
    const auto diag = pipeline.diagnostics();
    num_keyframes = diag.num_keyframes;
    num_submaps = diag.num_finished_submaps;
    num_loops = diag.num_loop_closures;
    num_global_loops = diag.num_global_loop_closures;
    worker_dropped = diag.worker_dropped;
    async_map_builds = diag.async_map_builds;
    async_map_coalesced = diag.async_map_coalesced;
    frozen_map_cache_hits = diag.frozen_map_cache_hits;
    frozen_map_cache_misses = diag.frozen_map_cache_misses;
    ieskf_direct_frames = diag.ieskf_direct_frames;
    ieskf_fallback_frames = diag.ieskf_fallback_frames;
    local_smoother_solves = diag.local_smoother_solves;
    local_smoother_accepted = diag.local_smoother_accepted;
    reconstruct_final_poses(kf_opt);

    const auto mb0 = std::chrono::steady_clock::now();
    if (!args.map_out_base.empty()) {
      std::string map_err;
      if (!pipeline.finalize_and_save_map(args.map_out_base, map_err, 10000)) {
        std::cerr << "Warning: finalize_and_save_map failed: " << map_err << "\n";
      }
    } else {
      (void)pipeline.build_global_map();
    }
    if (!args.save_ssmap_path.empty()) {
      std::string ss_err;
      if (!pipeline.save_session(args.save_ssmap_path, ss_err, 10000)) {
        std::cerr << "Warning: save_session failed: " << ss_err << "\n";
      }
    }
    mapbuild_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - mb0).count();
  }

  const double total_ms = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - t_total_0).count();
  const double duration_s = stamps.size() >= 2u ?
    std::max(0.0, stamps.back() - stamps.front()) : 0.0;
  const double rtf = (total_ms > 1e-3 && duration_s > 0.0) ?
    (duration_s / (total_ms * 1e-3)) : 0.0;

  std::sort(frame_ms.begin(), frame_ms.end());
  const double ms_med = percentile_sorted(frame_ms, 0.50);
  const double ms_p90 = percentile_sorted(frame_ms, 0.90);
  const double ms_p99 = percentile_sorted(frame_ms, 0.99);
  std::sort(post_frame_ms.begin(), post_frame_ms.end());
  const double post_ms_p99 = percentile_sorted(post_frame_ms, 0.99);
  const double post_ms_max = post_frame_ms.empty() ? 0.0 : post_frame_ms.back();
  const double rss_mb = read_peak_rss_mb();

  if (!args.traj_out_path.empty()) {
    std::ofstream ofs(args.traj_out_path);
    ofs << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < final_poses.size(); ++i) {
      const double half = 0.5 * final_poses[i].theta;
      ofs << stamps[i] << " " << final_poses[i].x << " " << final_poses[i].y
          << " 0.000000 0.000000 0.000000 " << std::sin(half) << " " << std::cos(half) << "\n";
    }
  }

  bool has_rels = false;
  RelationStats rel_st;
  if (!args.relations_path.empty()) {
    std::vector<RelationGT> rels;
    if (load_relations(args.relations_path, rels)) {
      rel_st = eval_relations(stamps, final_poses, rels);
      has_rels = true;
    }
  }

  bool has_ate = false;
  AteStats ate_st;
  if (!args.gt_tum_path.empty()) {
    std::vector<GtPose> gts;
    if (load_gt_tum(args.gt_tum_path, gts)) {
      ate_st = eval_ate_se2(stamps, final_poses, gts);
      has_ate = true;
    }
  }

  std::ostringstream json;
  json << std::fixed << std::setprecision(6)
       << "{\n"
       << "  \"schema_version\": 1,\n"
       << "  \"input\": \"" << args.input_path << "\",\n"
       << "  \"profile\": \"" << args.profile << "\",\n"
       << "  \"mode\": \"" << (args.sync_mode ? "sync" : "async") << "\",\n"
       << "  \"resolution_m\": " << pcfg.core.submap.resolution << ",\n"
       << "  \"max_ray_range\": " << pcfg.core.submap.max_ray_range << ",\n"
       << "  \"max_free_ray_range\": " << pcfg.core.submap.max_free_ray_range << ",\n"
       << "  \"frames\": " << frames.size() << ",\n"
       << "  \"keyframes\": " << num_keyframes << ",\n"
       << "  \"submaps\": " << num_submaps << ",\n"
       << "  \"loops\": " << num_loops << ",\n"
       << "  \"global_loops\": " << num_global_loops << ",\n"
       << "  \"ms_med\": " << ms_med << ",\n"
       << "  \"ms_p90\": " << ms_p90 << ",\n"
       << "  \"ms_p99\": " << ms_p99 << ",\n"
       << "  \"total_ms\": " << total_ms << ",\n"
       << "  \"dataset_duration_s\": " << duration_s << ",\n"
       << "  \"realtime_factor\": " << rtf << ",\n"
       << "  \"mapbuild_ms\": " << mapbuild_ms << ",\n"
       << "  \"rss_mb\": " << rss_mb << ",\n"
       << "  \"worker_dropped\": " << worker_dropped << ",\n"
       << "  \"playback_rate\": " << pacer.rate() << ",\n"
       << "  \"realtime_sim\": " << (pacer.enabled() ? "true" : "false") << ",\n"
       << "  \"pacing_overruns\": " << pacer.stats().overruns << ",\n"
       << "  \"pacing_max_lag_ms\": " << pacer.stats().max_lag_ms << ",\n"
       << "  \"pacing_mean_lag_ms\": " << pacer.stats().mean_lag_ms() << ",\n"
      << "  \"post_frame_p99_ms\": " << post_ms_p99 << ",\n"
      << "  \"post_frame_max_ms\": " << post_ms_max << ",\n"
       << "  \"dropped_late_scans\": " << pacer.stats().dropped_late_scans << ",\n"
       << "  \"async_map_builds\": " << async_map_builds << ",\n"
       << "  \"async_map_coalesced\": " << async_map_coalesced << ",\n"
       << "  \"frozen_map_cache_hits\": " << frozen_map_cache_hits << ",\n"
       << "  \"frozen_map_cache_misses\": " << frozen_map_cache_misses << ",\n"
       << "  \"ieskf_direct_frames\": " << ieskf_direct_frames << ",\n"
       << "  \"ieskf_fallback_frames\": " << ieskf_fallback_frames << ",\n"
       << "  \"local_smoother_solves\": " << local_smoother_solves << ",\n"
       << "  \"local_smoother_accepted\": " << local_smoother_accepted;
  if (has_rels) {
    json << ",\n"
         << "  \"relations\": {\n"
         << "    \"total\": " << rel_st.total << ",\n"
         << "    \"evaluated\": " << rel_st.evaluated << ",\n"
         << "    \"trans_mean_m\": " << rel_st.trans_mean_m << ",\n"
         << "    \"trans_std_m\": " << rel_st.trans_std_m << ",\n"
         << "    \"trans_rmse_m\": " << rel_st.trans_rmse_m << ",\n"
         << "    \"trans_max_m\": " << rel_st.trans_max_m << ",\n"
         << "    \"rot_mean_deg\": " << rel_st.rot_mean_deg << ",\n"
         << "    \"rot_std_deg\": " << rel_st.rot_std_deg << ",\n"
         << "    \"rot_rmse_deg\": " << rel_st.rot_rmse_deg << ",\n"
         << "    \"rot_max_deg\": " << rel_st.rot_max_deg << "\n"
         << "  }";
  }
  if (has_ate) {
    json << ",\n"
         << "  \"ate\": {\n"
         << "    \"total\": " << ate_st.total << ",\n"
         << "    \"matched\": " << ate_st.matched << ",\n"
         << "    \"rmse_m\": " << ate_st.rmse_m << ",\n"
         << "    \"mean_m\": " << ate_st.mean_m << ",\n"
         << "    \"median_m\": " << ate_st.median_m << ",\n"
         << "    \"max_m\": " << ate_st.max_m << "\n"
         << "  }";
  }
  json << "\n}\n";

  std::cout << json.str();
  if (!args.json_out_path.empty()) {
    std::ofstream ofs(args.json_out_path);
    ofs << json.str();
  }
  return 0;
}
