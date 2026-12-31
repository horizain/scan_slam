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
// ============================================================================
// MapperCore —— 零 ROS 依赖的 2D 激光子图建图与闭环优化核心引擎
//
// 架构（与 scan_localizer 共用同一套 SE(2)/MapField/Matchers/MapIO 底座）：
//   1. 前端：双活跃交叠 SubmapGrid + 关键帧门控 + 两级 Scan-to-Submap 配准
//            + 可选 IMU 陀螺航向融合与在线零偏估计 b_g；
//   2. 闭环：冻结子图转 sloc::MapField（SDF + 似然场 + 滑窗栈），支持局部宽窗
//            与大漂移 global_correlative B&B 全局无先验兜底，同步/异步统一内核；
//   3. 后端：纯 Eigen Sparse LM 2D SE(2) PoseGraph2D（闭环边挂 Cauchy 鲁棒核）；
//   4. 交付：按优化后关键帧位姿重投影合成标准 OccupancyGrid，直接导出给
//            scan_localizer 加载定位。
// ============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "scan_slam/common/adaptive_threshold.hpp"
#include "scan_slam/common/imu_scale_guard.hpp"
#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/online_calib_monitor.hpp"
#include "scan_slam/common/scan_filter.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/map/bev_feature_index.hpp"
#include "scan_slam/map/global_map_stitcher.hpp"
#include "scan_slam/map/submap_grid.hpp"
#include "scan_slam/mapper/async_loop_worker.hpp"
#include "scan_slam/mapper/continuous_time_spline.hpp"
#include "scan_slam/mapper/intensity_loop_index.hpp"
#include "scan_slam/mapper/local_fixed_lag_smoother.hpp"
#include "scan_slam/mapper/pose_graph_2d.hpp"
#include "scan_slam/matching/matchers.hpp"

namespace sloc {

struct MapperConfig {
  SubmapConfig submap = [] {
    SubmapConfig cfg;
    cfg.max_ray_range = 15.0;
    return cfg;
  }();
  ScanFilterConfig scan_filter{};

  // 前端子图与关键帧采样
  int submap_num_scans{45};       // 每个子图冻结前的关键帧数
  double keyframe_dist_m{0.25};   // 关键帧平移门限 (m)
  double keyframe_ang_rad{0.15};  // 关键帧旋转门限 (rad)
  double in_place_keyframe_ang_rad{0.30};
  double in_place_dist_thresh_m{0.08};
  int scan_subsample{1};          // 激光降采样步长（>=1）
  double scan_voxel_size_m{0.02};  // 高密激光自适应 2D 网格均匀降采样分辨率 (m)，<=0 关闭
  int scan_voxel_min_points{400};  // 仅当扫描点数超过该阈值时启用 2D 网格均匀降采样

  // IMU 陀螺航向融合与 4D 各向异性 EKF 在线零偏估计
  bool use_imu{false};
  double imu_bias_alpha{0.08};  // 兼容旧配置保留（主路径使用 4D EKF 协方差自适应增益）
  double max_gyro_bias{0.5};           // 陀螺零偏安全限幅 (rad/s)
  double imu_rot_var_per_rad{2.0e-5};  // 陀螺角增量过程方差
  double imu_rot_var_floor{1.5e-3};  // 增量 4D EKF 航向过程方差下界（防激光航向观测饥饿）
  bool enable_tilt_projection{false};  // 默认关闭：开启后按 IMU 横滚/俯仰角做水平投影
  double max_tilt_write_guard_rad{
      0.1745};  // 超倾角写图门控（约 10°，<=0 关闭；过坡/颠簸跳过写栅格）
  double gyro_bias_init_var{1.0};         // 初始陀螺零偏方差 (rad/s)^2（σ=0.20 rad/s）
  double gyro_bias_rw_var_per_s{1.0e-5};  // 陀螺零偏随机游走过程方差 (rad/s)^2/s
  bool enable_imu_scale_guard{true};  // 自动检测 IMU 陀螺尺度严重失配（如 1/4x 或反号）并熔断回退

  // 前端 Scan-to-Submap 配准参数
  double match_window_lin{0.20};  // ±m
  double match_window_ang{0.15};  // ±rad
  double match_step_lin{0.05};    // 粗搜平移步长 (m)
  double match_step_ang{0.03};
  bool enable_adaptive_trim_dist{
      false};  // 开启 KISS-ICP 风格自适应匹配截断阈值       // 粗搜角步长 (rad)
  double match_huber_delta{0.15};
  int match_max_iterations{15};
  double min_match_score{0.35};         // 低于此得分回退先验预测
  double min_match_inlier_ratio{0.05};  // 前端匹配内点率门限（拦截零重叠/图外假高分）
  double min_write_overlap_ratio{0.15};  // 写图所需已知区域最小重叠率（保留可信扩图能力）
  double rapid_rot_write_guard_rad{0.45};  // 单帧无IMU急转写图保护转角阈值 (rad, <=0 关闭)
  double rapid_rot_min_inlier{0.58};  // 急转帧允许写图所需的最低内点率
  bool use_anisotropic_prior_fusion{true};  // 启用各向异性先验融合（长走廊沿轴信任里程计）
  double prior_trans_var{2.5e-3};  // 单步预测平移基准方差 (m^2，σ≈5cm)
  double prior_rot_var{1.5e-3};    // 单步预测航向基准方差 (rad^2，σ≈2.2°)
  bool enable_frontend_ieskf{false};  // 2D Wheel-IMU-LiDAR 紧耦合 IESKF 前端（大残差自动回退粗搜）
  double ieskf_fallback_min_score{0.58};  // IESKF 直通最低得分，低于此值回退 Correlative 粗搜
  double ieskf_fallback_min_inlier{0.55};  // IESKF 直通最低内点率，低于此值回退 Correlative 粗搜
  double ieskf_tsdf_obs_var{0.08};  // IESKF 激光 TSDF 观测方差 (m^2)

  // 闭环检测参数
  bool enable_loop_closure{true};
  bool async_loop_closure{false};    // true 时由外层 AsyncLoopWorker 异步执行
  bool rebuild_active_submaps_on_loop{true};
  double active_submap_rebuild_dist_m{0.10};
  double active_submap_rebuild_ang_rad{0.035};
  int loop_min_submap_gap{2};        // 跳过最近若干个子图避免局部重复闭环
  double loop_search_radius_m{6.0};  // 候选历史子图空间检索半径 (m)
  double loop_window_lin{1.5};       // 闭环粗搜平移窗 (±m)
  double loop_window_ang{0.45};      // 闭环粗搜角窗 (±rad)
  double loop_step_lin{0.10};        // 闭环粗搜平移步长 (m)
  double loop_step_ang{0.04};        // 闭环粗搜角步长 (rad)
  double loop_min_score{0.58};       // 闭环得分门限
  double loop_min_inlier_ratio{0.55};
  double loop_min_visibility{0.65};  // beam_physics 穿墙一致性门限
  double loop_max_cov_eig{0.50};  // 闭环平移最大协方差特征值门限（拦截长走廊退化假闭环）
  int loop_check_every_n_keyframes{3};
  int loop_max_local_candidates{6};  // 每次闭环最多评估的局部候选子图数（取最优非共线约束）
  int loop_max_edges_per_check{2};  // 单次闭环最多添加的成对一致约束边数
  int async_opt_batch_edges{4};
  double async_opt_immediate_trans_m{0.10};
  double async_opt_immediate_rot_rad{0.026};
  double map_field_sigma{0.20};  // 冻结子图 MapField 似然场尺度 (m)
  double loop_map_resolution_m{0.05};  // 闭环 MapField 分辨率（与 2.5cm 建图解耦，降内存提速 4×）
  // 低内存可选配置（默认关闭，推荐 lite 档位开启）：开启后闭环 MapField 降采样至 >= 0.10 m（省 4×
  // 内存）
  bool enable_coarse_loop_field{false};
  int max_cached_loop_fields{16};  // 冻结子图 MapField LRU 常驻上限（<=0 不限制）

  // 大漂移无先验 B&B 全局闭环兜底参数（仅在局部宽窗未命中时按周期触发）
  bool enable_global_loop_fallback{true};
  double global_loop_search_radius_m{20.0};  // <=0 表示检查全部符合间隔的历史子图
  int global_loop_every_n_checks{4};  // 兼容旧配置：未设关键帧间隔时每 N 次检查触发
  int global_loop_every_n_keyframes{0};  // >0 时按关键帧固定间隔触发全局 B&B（与局部解耦）
  bool require_local_loop_consistency{true};  // 局部回环成对几何一致性门控 (PCM)
  double local_loop_pcm_trans_m{0.35};        // 局部回环成对平移一致性阈值 (m)
  double local_loop_pcm_rot_rad{0.12};        // 局部回环成对航向一致性阈值 (rad)
  int local_loop_pcm_kf_window{30};           // 局部回环一致性比对的关键帧邻域窗口
  int global_loop_beams_subsample{3};
  double global_loop_max_time_ms{60.0};  // 单子图 B&B 墙钟预算 (ms)
  double global_loop_min_score{0.70};
  double global_loop_min_inlier_ratio{0.68};
  double global_loop_min_visibility{0.80};
  double global_loop_min_peak_margin{0.04};
  int global_loop_max_candidates{3};
  int global_loop_min_submap_sep{4};            // 全局 B&B 候选拓扑分散最小子图间隔
  double global_loop_min_descriptor_sim{0.92};  // 描述子召回保底名额最小余弦相似度

  // 位姿图权重与优化器参数（odom_info_* 兼容旧命名，实际作用于激光配准顺序边 scan_match_edge）
  double odom_info_xy{100.0};     // 激光配准顺序边平移信息底座
  double odom_info_theta{200.0};  // 激光配准顺序边航向信息底座
  bool anisotropic_odom_info{true};  // 基于匹配协方差特征分解构造各向异性配准边信息矩阵
  double odom_info_floor_xy{25.0};     // 激光配准顺序边沿退化方向正则下限
  double odom_info_floor_theta{25.0};  // 激光配准顺序边航向正则下限
  double straight_yaw_bias_alarm_deg_per_100m{1.5};  // 联合因子图后验直行偏航告警阈值 (deg/100m)
  double straight_yaw_bias_alarm_min_sigma{3.0};  // 直行偏航告警最小后验显著性倍数 (k*sigma)
  double loop_info_scale{0.5};                    // 闭环 Hessian 信息缩放因子
  bool final_map_reproject{true};         // saveMapYaml 默认启用全关键帧终态重投影
  double reproj_max_free_ray_range{8.0};  // 终态重投影自由空间截断距离 (m)
  double reproj_max_hit_range{9.5};       // 终态重投影障碍命中截断距离 (m)
  double reproj_grazing_angle_deg{70.0};  // 终态重投影掠射角剔除阈值 (deg, <=0 关闭；实机 A/B 优选)
  int reproj_min_occ_hits{3};             // 终态重投影占据格最少命中帧数（实机 A/B 优选）
  double reproj_occ_thresh{0.70};         // 终态重投影占据概率阈值（实机 A/B 优选）
  bool reproj_enable_dynamic_filter{true};        // 终态重投影动态鬼影过滤（实机 A/B 优选）
  double reproj_dynamic_min_static_ratio{0.35};   // 终态动态过滤最低静态命中占比（实机 A/B 优选）
  bool reproj_thin_walls{false};          // 可选：导出前 Zhang-Suen 单像素细化（仅展示/存档用，默认关）
  bool enable_map_auto_align{false};      // 导出前自动按主墙轴拉平地图与位姿图
  PoseGraphOptions graph_opt{};

  // Lifelong 终身建图内存上限（<=0 不淘汰；>0 时按空间高重叠优先淘汰陈旧子图）
  int max_finished_submaps{0};
  double lifelong_overlap_radius_m{2.0};

  // 实机运行期在线外参/轮径比例自标定闭环（OnlineCalibMonitor）
  OnlineCalibConfig online_calib{};
  bool apply_online_odom_scale_calib{false};

  // 可选 2D SE(2) 连续时间 B-Spline 局部滑窗前端（默认关闭：高频 40Hz 雷达零开销跳过，
  // 低频 10-15Hz 机械雷达急转或双雷达异步场景按需开启）
  bool use_continuous_time_frontend{false};
  ContinuousTimeConfig ct_frontend{};
  // 可选 2D 反射纹理前端切向修正（默认关闭：零开销；仅在走廊几何退化时触发三道硬锁修正）
  bool use_intensity_frontend{false};
  IntensityFrontendConfig intensity_frontend{};
  // 可选反射纹理转折点回环 SE(2) 初值索引（默认关闭零开销；后台异步建索引）
  bool use_intensity_loop{false};
  IntensityLoopConfig intensity_loop{};
  // 可选前端短滑窗固定滞后平滑器（Schur 补边缘化 + 局部多帧直接 TSDF/运动联合平滑）
  LocalFixedLagConfig local_smoother{};
};

// 紧凑关键帧点云存储：常规 <=32.5m 室内点云按 1mm int16_t 量化（4B/点，较 double 降 75% 内存），
// 超过 32.5m 的超远程扫描自动回退 float32 存储，精度误差 <= 0.5mm。
struct CompactScan {
  std::vector<std::int16_t> xy_mm;
  std::vector<float> xy_f32;
  std::vector<std::uint8_t> intensity_u8;
  std::vector<std::uint8_t> sensor_ids;
  // 静态外参只保存一个原点；多雷达及逐束去畸变后保留各自射线原点。
  std::vector<Eigen::Vector2f> origins;
  float intensity_scale{1.0f};
  bool use_float_fallback{false};

  static CompactScan fromScan(const Scan& s) {
    CompactScan cs;
    const std::size_t raw_n = s.points.size();
    const bool has_org = (s.origins.size() == raw_n);
    const bool has_sid = (s.sensor_ids.size() == raw_n);
    std::vector<std::size_t> valid_idx;
    valid_idx.reserve(raw_n);
    bool need_f32 = false;
    for (std::size_t i = 0; i < raw_n; ++i) {
      const auto& pt = s.points[i];
      if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
        continue;
      }
      if (has_org && (!std::isfinite(s.origins[i].x()) || !std::isfinite(s.origins[i].y()))) {
        continue;
      }
      valid_idx.push_back(i);
      if (std::abs(pt.x()) > 32.5 || std::abs(pt.y()) > 32.5) {
        need_f32 = true;
      }
    }
    const std::size_t n = valid_idx.size();
    cs.use_float_fallback = need_f32;
    if (need_f32) {
      cs.xy_f32.resize(n * 2u);
      for (std::size_t j = 0; j < n; ++j) {
        const auto& pt = s.points[valid_idx[j]];
        cs.xy_f32[2u * j] = static_cast<float>(pt.x());
        cs.xy_f32[2u * j + 1u] = static_cast<float>(pt.y());
      }
    } else {
      cs.xy_mm.resize(n * 2u);
      for (std::size_t j = 0; j < n; ++j) {
        const auto& pt = s.points[valid_idx[j]];
        cs.xy_mm[2u * j] = static_cast<std::int16_t>(std::lround(pt.x() * 1000.0));
        cs.xy_mm[2u * j + 1u] = static_cast<std::int16_t>(std::lround(pt.y() * 1000.0));
      }
    }
    if (has_sid) {
      cs.sensor_ids.reserve(n);
      for (std::size_t idx : valid_idx) {
        cs.sensor_ids.push_back(s.sensor_ids[idx]);
      }
    }
    if (n > 0u && has_org) {
      const Vec2 first_o = s.origins[valid_idx.front()];
      bool shared = true;
      for (std::size_t idx : valid_idx) {
        if (s.origins[idx] != first_o) {
          shared = false;
          break;
        }
      }
      if (shared) {
        cs.origins.push_back(first_o.cast<float>());
      } else {
        cs.origins.reserve(n);
        for (std::size_t idx : valid_idx) {
          cs.origins.push_back(s.origins[idx].cast<float>());
        }
      }
    }
    if (s.intensities.size() == raw_n && n > 0u) {
      double max_i = 0.0;
      for (std::size_t idx : valid_idx) {
        const double v = static_cast<double>(s.intensities[idx]);
        if (std::isfinite(v) && v > max_i) {
          max_i = v;
        }
      }
      cs.intensity_scale = static_cast<float>(max_i > 1e-6 ? max_i : 1.0);
      cs.intensity_u8.resize(n);
      const double inv = 255.0 / static_cast<double>(cs.intensity_scale);
      for (std::size_t j = 0; j < n; ++j) {
        const double iv = static_cast<double>(s.intensities[valid_idx[j]]);
        const double v = std::isfinite(iv) ? std::max(0.0, iv) : 0.0;
        const int q = static_cast<int>(std::lround(v * inv));
        cs.intensity_u8[j] = static_cast<std::uint8_t>(std::clamp(q, 0, 255));
      }
    }
    return cs;
  }

  Scan toScan() const {
    Scan s;
    const std::size_t n = pointCount();
    s.points.resize(n);
    if (use_float_fallback) {
      for (std::size_t i = 0; i < n; ++i) {
        s.points[i] =
            Vec2(static_cast<double>(xy_f32[2u * i]), static_cast<double>(xy_f32[2u * i + 1u]));
      }
    } else {
      for (std::size_t i = 0; i < n; ++i) {
        s.points[i] = Vec2(static_cast<double>(xy_mm[2u * i]) * 1e-3,
                           static_cast<double>(xy_mm[2u * i + 1u]) * 1e-3);
      }
    }
    if (sensor_ids.size() == n) {
      s.sensor_ids = sensor_ids;
    }
    if (origins.size() == 1u) {
      s.origins.assign(n, origins.front().cast<double>());
    } else if (origins.size() == n) {
      s.origins.reserve(n);
      for (const auto& o : origins) {
        s.origins.push_back(o.cast<double>());
      }
    }
    if (intensity_u8.size() == n && n > 0u) {
      s.intensities.resize(n);
      const double sc = static_cast<double>(intensity_scale) / 255.0;
      for (std::size_t i = 0; i < n; ++i) {
        s.intensities[i] = static_cast<float>(static_cast<double>(intensity_u8[i]) * sc);
      }
    }
    return s;
  }

  std::size_t pointCount() const {
    return use_float_fallback ? (xy_f32.size() / 2u) : (xy_mm.size() / 2u);
  }

  std::size_t memoryBytes() const {
    return xy_mm.capacity() * sizeof(std::int16_t) + xy_f32.capacity() * sizeof(float) +
           (intensity_u8.capacity() + sensor_ids.capacity()) * sizeof(std::uint8_t) +
           origins.capacity() * sizeof(Eigen::Vector2f);
  }
};

struct Keyframe {
  int id{0};
  double stamp_s{0.0};
  int submap_id{0};
  CompactScan scan;
};

struct IntensityDiagnostics {
  std::uint64_t frontend_eval_frames{0};         // 退化走廊触发纹理切向评估帧数
  std::uint64_t frontend_accepted_frames{0};     // 三道硬锁通过并更新切向帧数
  std::uint64_t frontend_multipeak_abstains{0};  // 多峰或双侧墙矛盾弃权次数
  double frontend_total_ms{0.0};                 // 前端纹理切向匹配累计耗时 (ms)
  std::uint64_t loop_hints_evaluated{0};         // 退化门控前纹理回环初值候选总数
  std::uint64_t loop_hints_blocked_by_obs{0};    // 有纹理初值但被几何退化门控拦截数
  std::uint64_t loop_hints_accepted{0};          // Pass 1.5a 纹理初值直接入图成功数
  double loop_retrieval_total_ms{0.0};           // 后台纹理回环检索累计耗时 (ms)
};

namespace MapFaultFlag {
constexpr std::uint32_t kNone = 0u;
constexpr std::uint32_t kEmptyScan = 1u << 0;
constexpr std::uint32_t kMatchFailed = 1u << 1;
constexpr std::uint32_t kLowScore = 1u << 2;
constexpr std::uint32_t kLowInlier = 1u << 3;
constexpr std::uint32_t kLowOverlap = 1u << 4;
constexpr std::uint32_t kAnomalousRotJump = 1u << 5;
constexpr std::uint32_t kRapidTurnWriteGuard = 1u << 6;
constexpr std::uint32_t kWriteBlocked = 1u << 7;
constexpr std::uint32_t kPriorFusionSolveFailed = 1u << 8;
constexpr std::uint32_t kGyroBiasSaturated = 1u << 9;
constexpr std::uint32_t kIntensityMultipeakAbstain = 1u << 10;
constexpr std::uint32_t kIntensityLoopBlockedByObs = 1u << 11;
constexpr std::uint32_t kLocalLoopPcmRejected = 1u << 12;
constexpr std::uint32_t kGlobalLoopConsistencyRejected = 1u << 13;
constexpr std::uint32_t kPoseGraphNotConverged = 1u << 14;
constexpr std::uint32_t kContinuousTimeFailed = 1u << 15;
constexpr std::uint32_t kImuScaleAnomaly = 1u << 16;
}  // namespace MapFaultFlag

struct MapperUpdate {
  Pose2 pose{};
  bool keyframe_inserted{false};
  int keyframe_id{-1};
  bool loop_check_due{false};         // async_loop_closure=true 时提示外层提交 LoopJob
  bool global_loop_check_due{false};  // 本次闭环任务是否允许触发大漂移 B&B 全局兜底
  int new_loop_closures{0};
  int total_loop_closures{0};
  int num_finished_submaps{0};
  double match_score{0.0};
  double match_inlier_ratio{0.0};
  double known_overlap_ratio{0.0};
  bool match_accepted{true};
  bool map_write_allowed{true};
  int consecutive_match_failures{0};
  double gyro_bias{0.0};
  std::uint32_t fault_flags{MapFaultFlag::kNone};
  // Transform from the most recent keyframe to this scan in the same graph
  // revision. Identity on a keyframe. Only meaningful after initialization.
  Pose2 pose_in_keyframe{};
};

class MapperCore {
 public:
  static constexpr std::size_t kDescriptorDim = 25u;
  using ScanDescriptor = std::array<float, kDescriptorDim>;

  explicit MapperCore(const MapperConfig& cfg = {});
  ~MapperCore();
  MapperCore(const MapperCore&) = delete;
  MapperCore& operator=(const MapperCore&) = delete;
  MapperCore(MapperCore&&) noexcept;
  MapperCore& operator=(MapperCore&&) noexcept;

  void reset();
  void invalidateLoopGraphSync();

  // 喂入 IMU 陀螺角速度 wz (rad/s) 与步长 dt_s (s)，供下一帧扫描预测与零偏估计
  void onImuGyro(double wz, double dt_s);

  // 可选：喂入 IMU 横滚/俯仰角（仅 enable_tilt_projection=true 时用于水平投影）
  void onImuTilt(double roll_rad, double pitch_rad);

  // 以里程计增量 odom_delta 驱动一帧建图（has_odom=false 时用零平移先验）
  MapperUpdate processScanWithDelta(double stamp_s, const Scan& raw_scan, const Pose2& odom_delta,
                                    bool has_odom = true);

  // 直接喂入连续里程计世界位姿 odom_pose（内部自动差分计算 odom_delta）
  MapperUpdate processScan(double stamp_s, const Scan& raw_scan, const Pose2& odom_pose);

  // 为指定关键帧生成不可变闭环搜索快照（供 AsyncLoopWorker 无锁后台消费）
  bool buildLoopJob(int kf_id, LoopJob& out, bool allow_global_fallback = false,
                    bool incremental_graph_sync = false) const;

  // 应用后台异步闭环线程返回的闭环约束并触发位姿图优化
  int applyLoopClosureEdges(const std::vector<PoseEdge2D>& edges);
  bool verifyLocalLoopConsistency(const PoseEdge2D& edge, int submap_id,
                                  std::vector<PoseEdge2D>& out_confirmed_edges);

  // 应用后台异步闭环线程返回的预构建 MapField 与后台已求解位姿（前端 O(N) 零求解阻塞）
  int applyAsyncLoopResults(const std::vector<LoopWorkerResult>& results);

  // 取出尚未派发后台构建 MapField 的冻结子图任务（每个子图仅派发一次）
  std::vector<PendingSubmapBuild> takePendingSubmapBuilds();

  // 触发一次全局位姿图优化并同步当前位姿
  PoseGraphStats optimizeGraph();
  void finalizePendingFrozenSubmaps();
  int detectAndAddLoopClosures(int kf_id, bool allow_global_fallback);

  // 按曼哈顿主墙轴刚性旋转位姿图与当前位姿使地图横平竖直（返回旋转角 rad）
  double alignToDominantWallAxis();

  // 合成全局 OccupancyGrid（默认子图级逆向 Log-Odds 拼图；force_reproject=true 时全关键帧重投影）
  OccupancyGrid buildGlobalMap(bool force_reproject = false) const;

  // 锁内轻量抓取全局地图不可变快照（冻结子图零拷贝共享，活跃子图按值拷贝），供锁外无阻塞出图
  GlobalMapSnapshot captureGlobalMapSnapshot() const;

  // 纯只读、锁外从快照合成全局 OccupancyGrid
  static OccupancyGrid buildGlobalMapFromSnapshot(const GlobalMapSnapshot& snap);
  static OccupancyGrid buildGlobalMapFromSnapshot(const GlobalMapSnapshot& snap,
                                                  FrozenGlobalMapCache* frozen_cache,
                                                  bool* cache_hit_out = nullptr);

  std::uint64_t mapVersion() const {
    return map_version_;
  }

  // 执行最终优化并将全局地图保存为 nav2/scan_slam 兼容的 YAML + PGM
  bool saveMapYaml(const std::string& base_path, std::string& err, bool force_auto_align = false);

  // 基于优化后关键帧在指定 ROI 框内重投影导出局部高精度补丁图（如 1.5-2 cm，与全局 map 同坐标系）
  OccupancyGrid buildRoiPatchMap(double min_x, double max_x, double min_y, double max_y,
                                 double resolution_m = 0.02, double margin_m = 1.0) const;
  bool saveRoiPatchMapYaml(const std::string& base_path, double min_x, double max_x, double min_y,
                           double max_y, double resolution_m, std::string& err,
                           double margin_m = 1.0);

  // 将位姿图与全部 1B/格压缩子图保存为二进制 .ssmap（支持断电续建与多会话增量更新）
  bool saveSession(const std::string& ssmap_path, std::string& err);

  // 加载 .ssmap 二进制会话文件，恢复位姿图与历史子图并准备新会话续建
  bool loadSession(const std::string& ssmap_path, std::string& err,
                   const Pose2& resume_pose_hint = Pose2{}, bool has_resume_hint = false);

  // Lifelong 闭环更新：将定位端导出的世界系会话子图增量融合进重叠的历史先验子图
  int mergeSessionSubmap(
      const SubmapGrid& world_session_grid, double blend_alpha = 0.65,
      const SubmapGrid::LifelongMergeOptions& opt = SubmapGrid::LifelongMergeOptions{},
      bool* guard_tripped_out = nullptr);
  // 用定位端在线更新后的历史子图栅格直接替换指定 ID 子图（供整班次 Lifelong 落盘）
  bool replaceFinishedSubmapGrid(int submap_id, std::shared_ptr<const SubmapGrid> new_grid);
  bool lastLoadUsedBackup() const {
    return last_load_used_backup_;
  }
  bool removeLoopEdgeAndReoptimize(std::size_t edge_index);

  const Pose2& currentPose() const {
    return current_pose_;
  }
  double gyroBias() const {
    return gyro_bias_;
  }
  bool imuScaleAnomalyDetected() const {
    return imu_scale_guard_.tripped();
  }
  double lastImuScaleRatio() const {
    return imu_scale_guard_.last_scale_ratio();
  }
  // .ssmap 只恢复历史图节点。当前会话的原始扫描从历史节点之后开始编号。
  std::size_t numKeyframes() const {
    return keyframes_.size();
  }
  int keyframeIdAt(std::size_t index) const {
    return index < keyframes_.size() ? keyframes_[index].id : -1;
  }
  std::size_t numFinishedSubmaps() const {
    return finished_submaps_.size();
  }
  std::uint64_t numActiveSubmapRebuilds() const {
    return active_submap_rebuilds_;
  }
  std::size_t numCachedLoopFields() const;
  std::size_t numPrunedSubmaps() const {
    return pruned_submaps_;
  }
  std::size_t numLoopClosures() const {
    return graph_.numLoopEdges();
  }
  std::size_t numGlobalLoopClosures() const {
    return global_loop_closures_;
  }
  OnlineCalibStatus onlineCalibStatus() const {
    return online_calib_.status();
  }
  double continuousTimeOffsetS() const {
    return ct_time_offset_s_;
  }
  IntensityDiagnostics intensityDiagnostics() const {
    return intensity_diag_;
  }
  std::uint32_t lastAsyncLoopFaultFlags() const {
    return last_async_loop_fault_flags_;
  }

  // 在活跃子图连续 2D TSDF 上执行闭环 B-Spline 去畸变（供 MapperPipeline 在开启时调用）
  bool refineContinuousTimeScan(double stamp_s, const Scan& raw_scan,
                                const std::vector<double>& rel_times_s, const Pose2& odom_delta,
                                bool has_odom, double vx, double vy, double wz,
                                const std::vector<ImuGyroSample>& imu_samples,
                                Scan& out_deskewed_scan);
  Pose2 keyframePose(int kf_id) const {
    return graph_.nodePose(kf_id);
  }
  const PoseGraph2D& poseGraph() const {
    return graph_;
  }
  JointCalibState jointCalibState() const {
    return graph_.jointCalibState();
  }
  std::uint64_t ieskfDirectFrames() const {
    return ieskf_direct_frames_;
  }
  std::uint64_t ieskfFallbackFrames() const {
    return ieskf_fallback_frames_;
  }
  LocalSmootherDiagnostics localSmootherDiagnostics() const {
    return local_smoother_.diagnostics();
  }
  bool hasStraightYawBiasAlarm(double* deg_per_100m_out = nullptr,
                               double* sigma_out = nullptr) const;

 private:
  struct SubmapRecord {
    int id{0};
    int anchor_kf_id{0};
    Pose2 anchor_pose_at_creation{};
    std::shared_ptr<SubmapGrid> grid;
    std::uint64_t grid_generation{1};
    int scheduled_inserts{0};  // 主线程维护的已派发插入帧数（含副活跃子图后台队列）
    std::shared_ptr<MapField> field;  // 冻结后填充
    bool build_dispatched{false};
    bool freeze_pending{false};
    std::vector<ScanDescriptor> descriptors;  // 子图起/中/末代表关键帧的旋转不变几何描述子
    ScanDescriptor bev_descriptor{};  // 冻结子图 360° 局部地图 BEV 几何描述子（抗 180° 逆向重访）
    bool has_bev_descriptor{false};
    std::shared_ptr<std::vector<SubmapMemberKf>> member_kfs;  // 子图内各关键帧入图时的局部精确位姿
  };

  Scan preprocessScan(const Scan& raw_scan, bool& rejected_all_submap_rays) const;
  void buildFrozenSubmapDerivatives(SubmapRecord& sm);
  bool shouldInsertKeyframe(const Pose2& pose) const;
  void updateLoopFieldCache(const LoopWorkerResult& result);
  void enforceLoopFieldLru(int keep_submap_id = -1);
  void pruneStaleSubmapsIfNeeded();
  void rebuildSubmapSpatialHash();
  void indexFinishedSubmap(std::size_t sm_idx);
  Vec2 submapWorldCenter(std::size_t sm_idx) const;
  static std::int64_t spatialBucketKey(int bx, int by);
  static ScanDescriptor computeScanDescriptor(const Scan& scan);
  static Eigen::Matrix3d covarianceToInfo(const Cov3& cov, double scale);
  static Eigen::Matrix3d buildScanMatchEdgeInformation(const Pose2& prev_kf_pose,
                                                       const Cov3& match_cov,
                                                       const MapperConfig& cfg);

  MapperConfig cfg_{};
  Pose2 current_pose_{};
  Pose2 last_kf_pose_{};
  Pose2 last_odom_pose_{};
  bool initialized_{false};
  bool resuming_session_{false};
  bool has_last_odom_{false};

  void resetPoseCovarianceKeepBias();
  void checkImuScaleAnomaly(double scan_dyaw, double step_imu_dyaw, double step_imu_dt,
                            const Pose2& eff_odom_delta, bool has_odom, double inlier_ratio,
                            std::uint32_t& fault_flags);
  void maybeAddImuPoseEdge(int prev_kf_id, int kf_id, double odom_meas_theta);
  struct FrontendPriorStep {
    bool has_raw_imu_step{false};
    bool use_imu_step{false};
    bool imu_bias_ready{true};
    bool anomalous_rot_jump{false};
    double step_imu_dyaw{0.0};
    double step_imu_dt{0.0};
    double ds{0.0};
    double dth{0.0};
    double bg_var_pred{0.0};
    Pose2 eff_odom_delta{};
    Pose2 pred_delta{};
    Pose2 prev_pose{};
    Pose2 prior_world{};
    Pose2 world_to_sm{};
    Pose2 sm_to_world{};
    Pose2 prior_in_sm{};
    MatchOptions mopt{};
    Eigen::Matrix4d P4_pred{Eigen::Matrix4d::Zero()};
  };

  // Hold only the unwritten tail after a loop request. Cache sensor increments,
  // not world poses, so each prediction uses the corrected preceding estimate.
  struct PendingScan {
    Scan scan;
    Pose2 odom_delta;
    bool has_odom;
    bool has_imu;
    double imu_dyaw;
    double imu_dt;
  };
  struct PendingLoop {
    int kf_id;
    int submap_id;
    Pose2 pose;
    double bias;
    double bias_variance;
    ImuScaleGuard scale_guard;
    std::vector<PendingScan> scans;
  };
  std::optional<PendingLoop> pending_loop_;
  void predictFrontendPrior(FrontendPriorStep& prior, const Pose2& prev_pose, bool has_odom,
                            std::uint32_t& fault_flags) const;
  void reconcileFrontendTail(const Pose2& tail_corr, int optimized_kf);

  struct FrontendMatchStep {
    MatchResult mr{};
    double known_overlap{0.0};
    bool match_ok{false};
    bool used_ieskf{false};
    bool used_recovery{false};
    SubmapGrid::IeskfMatchResult ieskf_res{};
  };

  MapperUpdate handleFirstOrResumedScan(double stamp_s, const Scan& scan, bool is_resume);
  FrontendPriorStep buildFrontendPrior(const Pose2& odom_delta, bool has_odom,
                                       std::uint32_t& fault_flags);
  FrontendMatchStep runFrontendScanMatch(const Scan& scan, FrontendPriorStep& prior, bool has_odom,
                                         std::uint32_t& fault_flags, bool record_stats = true);
  double updateWarmupGyroBias(double scan_dyaw, double step_imu_dyaw, double step_imu_dt,
                              double bg_var_pred, double r_theta, std::uint32_t& fault_flags);
  void fuseFrontendPosterior(const FrontendPriorStep& prior, const FrontendMatchStep& match,
                             bool has_odom, Pose2& est_world, Cov3& match_cov,
                             std::uint32_t& fault_flags);
  void commitKeyframeAndSubmaps(double stamp_s, const Scan& scan, const Pose2& obs_world,
                                const Cov3& match_cov, MapperUpdate& out);

  // IMU 航向增量累积与 4D 各向异性 EKF [x, y, theta, b_g]
  double imu_dyaw_{0.0};
  double imu_dt_accum_{0.0};
  bool has_imu_delta_{false};
  double kf_imu_dyaw_{0.0};
  double kf_imu_dt_{0.0};
  Pose2 kf_raw_odom_delta_{};
  double kf_raw_odom_fwd_m_{0.0};
  bool kf_has_raw_odom_{false};
  Pose2 kf_eff_odom_delta_{};
  bool kf_has_eff_odom_{false};
  double kf_smoother_imu_dyaw_{0.0};
  double kf_smoother_imu_dt_{0.0};
  bool kf_smoother_used_imu_{false};
  LocalFixedLagSmoother local_smoother_{};
  AdaptiveThreshold adaptive_trim_{0.40, 0.15, 0.80, 0.05};
  bool has_imu_tilt_{false};
  double imu_roll_{0.0};
  double imu_pitch_{0.0};
  bool last_load_used_backup_{false};
  bool loadSessionSingleFile(const std::string& ssmap_path, std::string& err,
                             const Pose2& resume_pose_hint, bool has_resume_hint);
  double gyro_bias_{0.0};
  ImuScaleGuard imu_scale_guard_{};
  Eigen::Matrix4d P4_{Eigen::Matrix4d::Identity()};

  struct PendingGlobalLoop {
    int submap_id{-1};
    int from_id{-1};
    int to_id{-1};
    Pose2 measurement{};
  };

  bool verifyGlobalLoopConsistency(const PoseEdge2D& edge, int submap_id = -1);
  bool verifySubmapOverlapConsistency(const PoseEdge2D& edge, int matched_submap_id,
                                      bool is_global) const;

  int next_submap_id_{0};
  int loop_check_counter_{0};
  int last_global_trigger_kf_{-1};
  bool next_global_confirm_only_{false};
  int consecutive_match_failures_{0};
  std::size_t global_loop_closures_{0};
  int pending_unoptimized_loop_edges_{0};
  std::size_t pruned_submaps_{0};
  std::uint64_t ieskf_direct_frames_{0};
  std::uint64_t ieskf_fallback_frames_{0};
  std::uint64_t map_version_{0};
  OnlineCalibMonitor online_calib_{};
  BevFeatureIndex bev_index_{};
  IntensityLoopIndex intensity_loop_index_{};
  double ct_time_offset_s_{0.0};
  std::deque<ContinuousTimeWindowScan> ct_window_;
  std::deque<ContinuousTimeOdomSample> ct_odom_window_;
  IntensityDiagnostics intensity_diag_{};
  std::uint32_t last_loop_fault_flags_{MapFaultFlag::kNone};
  std::uint32_t last_async_loop_fault_flags_{MapFaultFlag::kNone};
  Pose2 calib_odom_accum_{};
  std::deque<PendingGlobalLoop> pending_global_loops_;
  struct PendingLocalLoop {
    int submap_id{-1};
    PoseEdge2D edge{};
  };
  std::deque<PendingLocalLoop> pending_local_loops_;
  std::deque<SubmapRecord> active_submaps_;
  std::vector<SubmapRecord> finished_submaps_;
  std::deque<int> field_lru_order_;
  double spatial_cell_size_m_{8.0};
  std::unordered_map<std::int64_t, std::vector<std::size_t>> submap_spatial_hash_;
  struct SecondarySubmapWriter;
  void enqueueSecondarySubmapInsert(const std::shared_ptr<SubmapGrid>& grid,
                                    const Pose2& pose_in_sm, const Scan& scan);
  void flushSecondarySubmapWriter() const;
  const Keyframe* findKeyframeById(int kf_id) const;
  void rebuildDeformedActiveSubmaps();
  PoseGraphStats optimizeGraphImpl();

  std::vector<Keyframe> keyframes_;
  std::uint64_t active_submap_rebuilds_{0};
  PoseGraph2D graph_;
  std::uint64_t graph_epoch_{1};
  mutable bool has_synced_graph_{false};
  mutable std::uint64_t synced_graph_epoch_{0};
  mutable std::size_t synced_node_count_{0};
  mutable std::size_t synced_edge_count_{0};
  mutable GraphRevisions pending_graph_revisions_;
  mutable std::unique_ptr<SecondarySubmapWriter> secondary_writer_;

  std::shared_ptr<Matcher> loop_fine_matcher_;
  std::shared_ptr<Matcher> loop_matcher_;
};

}  // namespace sloc
