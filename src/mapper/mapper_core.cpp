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

#include "scan_slam/mapper/mapper_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>

#include "scan_slam/common/thread_utils.hpp"

namespace sloc {

namespace {

void filterSubmapRays(Scan& scan, double max_ray_range) {
  const bool has_origins = scan.origins.size() == scan.points.size();
  const bool has_intensities = scan.hasIntensities();
  const bool has_sensor_ids = scan.sensor_ids.size() == scan.points.size();
  const double max_r2 = max_ray_range * max_ray_range;
  std::size_t kept = 0;
  for (std::size_t i = 0; i < scan.points.size(); ++i) {
    const auto& point = scan.points[i];
    const double dx = point.x() - (has_origins ? scan.origins[i].x() : 0.0);
    const double dy = point.y() - (has_origins ? scan.origins[i].y() : 0.0);
    const double r2 = dx * dx + dy * dy;
    if (!std::isfinite(r2) || !(r2 > 1e-6 && r2 <= max_r2)) {
      continue;
    }
    if (kept != i) {
      scan.points[kept] = point;
      if (has_origins) {
        scan.origins[kept] = scan.origins[i];
      }
      if (has_intensities) {
        scan.intensities[kept] = scan.intensities[i];
      }
      if (has_sensor_ids) {
        scan.sensor_ids[kept] = scan.sensor_ids[i];
      }
    }
    ++kept;
  }
  scan.points.resize(kept);
  if (has_origins) {
    scan.origins.resize(kept);
  }
  if (has_intensities) {
    scan.intensities.resize(kept);
  }
  if (has_sensor_ids) {
    scan.sensor_ids.resize(kept);
  }
}

std::uint32_t compute_match_fault_flags(const MatchResult& mr, double known_overlap, bool match_ok,
                                        bool rapid_turn_guard_trip, bool allow_map_write,
                                        const MapperConfig& cfg) {
  std::uint32_t f = MapFaultFlag::kNone;
  if (!match_ok) {
    f |= MapFaultFlag::kMatchFailed;
    if (!mr.valid || mr.score < cfg.min_match_score) {
      f |= MapFaultFlag::kLowScore;
    }
    if (!mr.valid || mr.inlier_ratio < cfg.min_match_inlier_ratio) {
      f |= MapFaultFlag::kLowInlier;
    }
    if (known_overlap < cfg.min_write_overlap_ratio) {
      f |= MapFaultFlag::kLowOverlap;
    }
  }
  if (rapid_turn_guard_trip) {
    f |= MapFaultFlag::kRapidTurnWriteGuard;
  }
  if (!allow_map_write) {
    f |= MapFaultFlag::kWriteBlocked;
  }
  return f;
}
}  // namespace

// 旋转不变 2D 激光几何描述子（25 维，L2 归一化）：
//   [0..15]: 16 环径向距离直方图（0~16 m，每环 1 m，完全旋转不变）
//   [16..24]: 36 扇区均值测距的 DFT 幅值谱 |D_0|..|D_8|（由圆移位定理严格旋转不变）
MapperCore::ScanDescriptor MapperCore::computeScanDescriptor(const Scan& scan) {
  MapperCore::ScanDescriptor desc{};
  desc.fill(0.0f);
  if (scan.points.empty()) {
    return desc;
  }
  constexpr double kMaxR = 16.0;
  constexpr int kRings = 16;
  constexpr int kSectors = 36;
  std::array<float, kRings> ring_hist{};
  ring_hist.fill(0.0f);
  std::array<float, kSectors> sector_sum{};
  std::array<int, kSectors> sector_cnt{};
  sector_sum.fill(0.0f);
  sector_cnt.fill(0);

  const double inv_n = 1.0 / static_cast<double>(scan.points.size());
  for (const auto& pt : scan.points) {
    const double r = std::hypot(pt.x(), pt.y());
    if (r < 0.05) {
      continue;
    }
    const double rc = std::min(r, kMaxR - 1e-4);
    const int rb = std::clamp(static_cast<int>(rc), 0, kRings - 1);
    ring_hist[static_cast<std::size_t>(rb)] += static_cast<float>(inv_n);

    double ang = std::atan2(pt.y(), pt.x());
    if (ang < 0.0) {
      ang += 2.0 * kPi;
    }
    const int sb = std::clamp(static_cast<int>(ang * (static_cast<double>(kSectors) / (2.0 * kPi))),
                              0, kSectors - 1);
    sector_sum[static_cast<std::size_t>(sb)] += static_cast<float>(rc / kMaxR);
    sector_cnt[static_cast<std::size_t>(sb)] += 1;
  }

  std::array<double, kSectors> sector_r{};
  for (int m = 0; m < kSectors; ++m) {
    sector_r[static_cast<std::size_t>(m)] =
        (sector_cnt[static_cast<std::size_t>(m)] > 0)
            ? (static_cast<double>(sector_sum[static_cast<std::size_t>(m)]) /
               static_cast<double>(sector_cnt[static_cast<std::size_t>(m)]))
            : 0.0;
  }

  for (int i = 0; i < kRings; ++i) {
    desc[static_cast<std::size_t>(i)] = ring_hist[static_cast<std::size_t>(i)];
  }
  constexpr double kTwoPiOverM = 2.0 * kPi / static_cast<double>(kSectors);
  for (int k = 0; k < 9; ++k) {
    double re = 0.0;
    double im = 0.0;
    for (int m = 0; m < kSectors; ++m) {
      const double phi = kTwoPiOverM * static_cast<double>(k * m);
      re += sector_r[static_cast<std::size_t>(m)] * std::cos(phi);
      im -= sector_r[static_cast<std::size_t>(m)] * std::sin(phi);
    }
    desc[static_cast<std::size_t>(kRings + k)] =
        static_cast<float>(std::hypot(re, im) / static_cast<double>(kSectors));
  }

  double norm2 = 0.0;
  for (float v : desc) {
    norm2 += static_cast<double>(v) * static_cast<double>(v);
  }
  if (norm2 > 1e-12) {
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
    for (float& v : desc) {
      v *= inv_norm;
    }
  }
  return desc;
}

struct MapperCore::SecondarySubmapWriter {
  struct Task {
    std::shared_ptr<SubmapGrid> grid;
    Pose2 pose_in_sm{};
    Scan scan;
  };

  std::mutex mtx;
  std::condition_variable cv;
  std::condition_variable idle_cv;
  std::deque<Task> queue;
  bool stop{false};
  bool running{false};
  std::thread worker;

  SecondarySubmapWriter() {
    worker = std::thread(&SecondarySubmapWriter::loop, this);
  }

  ~SecondarySubmapWriter() {
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    cv.notify_all();
    if (worker.joinable()) {
      worker.join();
    }
  }

  void enqueue(std::shared_ptr<SubmapGrid> grid, const Pose2& pose_in_sm, const Scan& scan) {
    {
      std::lock_guard<std::mutex> lk(mtx);
      queue.push_back(Task{std::move(grid), pose_in_sm, scan});
    }
    cv.notify_one();
  }

  void flush() {
    std::unique_lock<std::mutex> lk(mtx);
    idle_cv.wait(lk, [&]() { return queue.empty() && !running; });
  }

  void loop() {
    (void)set_current_thread_name("smap_submap");
    while (true) {
      Task task;
      {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&]() { return stop || !queue.empty(); });
        if (stop && queue.empty()) {
          break;
        }
        task = std::move(queue.front());
        queue.pop_front();
        running = true;
      }
      if (task.grid) {
        task.grid->insertScan(task.pose_in_sm, task.scan);
      }
      {
        std::lock_guard<std::mutex> lk(mtx);
        running = false;
        if (queue.empty()) {
          idle_cv.notify_all();
        }
      }
    }
  }
};

void MapperCore::enqueueSecondarySubmapInsert(const std::shared_ptr<SubmapGrid>& grid,
                                              const Pose2& pose_in_sm, const Scan& scan) {
  if (!grid) {
    return;
  }
  if (!secondary_writer_) {
    secondary_writer_ = std::make_unique<SecondarySubmapWriter>();
  }
  secondary_writer_->enqueue(grid, pose_in_sm, scan);
}

void MapperCore::flushSecondarySubmapWriter() const {
  if (secondary_writer_) {
    secondary_writer_->flush();
  }
}

void MapperCore::invalidateLoopGraphSync() {
  pending_loop_.reset();
  ++graph_epoch_;
  has_synced_graph_ = false;
  synced_graph_epoch_ = 0u;
  synced_node_count_ = 0u;
  synced_edge_count_ = 0u;
  pending_graph_revisions_ = {};
}

MapperCore::MapperCore(MapperCore&&) noexcept = default;
MapperCore& MapperCore::operator=(MapperCore&&) noexcept = default;

MapperCore::~MapperCore() {
  flushSecondarySubmapWriter();
  secondary_writer_.reset();
}

MapperCore::MapperCore(const MapperConfig& cfg)
    : cfg_(cfg), local_smoother_(cfg.local_smoother), online_calib_(cfg.online_calib) {
  cfg_.submap_num_scans = std::max(6, cfg_.submap_num_scans);
  if (cfg_.enable_coarse_loop_field) {
    cfg_.loop_map_resolution_m = std::max(cfg_.loop_map_resolution_m, 0.10);
  }
  if (cfg_.use_intensity_frontend || cfg_.use_intensity_loop) {
    cfg_.submap.use_intensity_layer = true;
  }
  intensity_loop_index_ = IntensityLoopIndex(cfg_.intensity_loop);
  cfg_.scan_subsample = std::max(1, cfg_.scan_subsample);
  cfg_.imu_bias_alpha = std::clamp(cfg_.imu_bias_alpha, 0.001, 0.5);
  cfg_.max_gyro_bias = std::max(0.05, cfg_.max_gyro_bias);
  loop_fine_matcher_ = std::make_shared<FieldGnMatcher>();
  loop_matcher_ =
      std::make_shared<ComposedMatcher>(std::make_shared<CorrelativeMatcher>(), loop_fine_matcher_);
  spatial_cell_size_m_ = std::max(4.0, cfg_.loop_search_radius_m);
  P4_ = Eigen::Matrix4d::Zero();
  P4_(0, 0) = 1e-4;
  P4_(1, 1) = 1e-4;
  P4_(2, 2) = 1e-4;
  P4_(3, 3) = std::max(1e-6, cfg_.gyro_bias_init_var);
}

void MapperCore::resetPoseCovarianceKeepBias() {
  const double bg_var = std::max(1e-9, P4_(3, 3));
  P4_ = Eigen::Matrix4d::Zero();
  P4_(0, 0) = 1e-4;
  P4_(1, 1) = 1e-4;
  P4_(2, 2) = 1e-4;
  P4_(3, 3) = bg_var;
}

void MapperCore::reset() {
  current_pose_ = Pose2{};
  last_kf_pose_ = Pose2{};
  last_odom_pose_ = Pose2{};
  initialized_ = false;
  resuming_session_ = false;
  has_last_odom_ = false;
  imu_dyaw_ = 0.0;
  imu_dt_accum_ = 0.0;
  has_imu_delta_ = false;
  kf_imu_dyaw_ = 0.0;
  kf_imu_dt_ = 0.0;
  kf_raw_odom_delta_ = Pose2{};
  kf_raw_odom_fwd_m_ = 0.0;
  kf_has_raw_odom_ = false;
  kf_eff_odom_delta_ = Pose2{};
  kf_has_eff_odom_ = false;
  kf_smoother_imu_dyaw_ = 0.0;
  kf_smoother_imu_dt_ = 0.0;
  kf_smoother_used_imu_ = false;
  local_smoother_.reset();
  has_imu_tilt_ = false;
  adaptive_trim_.reset();
  imu_roll_ = 0.0;
  imu_pitch_ = 0.0;
  gyro_bias_ = 0.0;
  imu_scale_guard_.reset();
  P4_ = Eigen::Matrix4d::Zero();
  P4_(0, 0) = 1e-4;
  P4_(1, 1) = 1e-4;
  P4_(2, 2) = 1e-4;
  P4_(3, 3) = std::max(1e-6, cfg_.gyro_bias_init_var);
  next_submap_id_ = 0;
  loop_check_counter_ = 0;
  last_global_trigger_kf_ = -1;
  next_global_confirm_only_ = false;
  consecutive_match_failures_ = 0;
  global_loop_closures_ = 0;
  pending_unoptimized_loop_edges_ = 0;
  pruned_submaps_ = 0;
  ieskf_direct_frames_ = 0;
  ieskf_fallback_frames_ = 0;
  online_calib_.reset();
  bev_index_.clear();
  intensity_loop_index_.clear();
  intensity_diag_ = IntensityDiagnostics{};
  ct_time_offset_s_ = 0.0;
  ct_window_.clear();
  ct_odom_window_.clear();
  calib_odom_accum_ = Pose2{};
  flushSecondarySubmapWriter();
  pending_global_loops_.clear();
  pending_local_loops_.clear();
  active_submaps_.clear();
  active_submap_rebuilds_ = 0;
  finished_submaps_.clear();
  field_lru_order_.clear();
  submap_spatial_hash_.clear();
  keyframes_.clear();
  graph_.clear();
  invalidateLoopGraphSync();
  ++map_version_;
}

void MapperCore::checkImuScaleAnomaly(double scan_dyaw, double step_imu_dyaw, double step_imu_dt,
                                      const Pose2& eff_odom_delta, bool has_odom,
                                      double inlier_ratio, std::uint32_t& fault_flags) {
  if (!cfg_.use_imu || !cfg_.enable_imu_scale_guard || imu_scale_guard_.tripped()) {
    return;
  }
  if (imu_scale_guard_.evaluate(scan_dyaw, step_imu_dyaw, step_imu_dt, gyro_bias_, has_odom,
                                eff_odom_delta.theta, inlier_ratio)) {
    gyro_bias_ = 0.0;
    P4_(3, 3) = cfg_.gyro_bias_init_var;
    kf_imu_dyaw_ = 0.0;
    kf_imu_dt_ = 0.0;
    kf_smoother_imu_dyaw_ = 0.0;
    kf_smoother_imu_dt_ = 0.0;
    kf_smoother_used_imu_ = false;
    fault_flags |= MapFaultFlag::kImuScaleAnomaly;
  }
}

void MapperCore::maybeAddImuPoseEdge(int prev_kf_id, int kf_id, double odom_meas_theta) {
  const double kf_imu_odom_diff = std::abs(wrap_angle(kf_imu_dyaw_ - odom_meas_theta));
  const bool imu_edge_consistent =
      kf_imu_odom_diff <= std::max(0.08, 0.35 * std::abs(odom_meas_theta));
  if (cfg_.use_imu && !imu_scale_guard_.tripped() && imu_edge_consistent && kf_imu_dt_ > 1e-4 &&
      kf_imu_dt_ <= 10.0 && P4_(3, 3) <= 0.02) {
    PoseEdge2D imu_edge;
    imu_edge.from_id = prev_kf_id;
    imu_edge.to_id = kf_id;
    imu_edge.measurement = Pose2(0.0, 0.0, wrap_angle(kf_imu_dyaw_));
    imu_edge.is_loop_closure = false;
    imu_edge.kind = PoseEdgeKind::kImuYaw;
    imu_edge.imu_dt_s = kf_imu_dt_;
    imu_edge.information = Eigen::Matrix3d::Zero();
    const double imu_var =
        std::max(1e-4, cfg_.imu_rot_var_per_rad * std::abs(kf_imu_dyaw_) + 5.0e-4 * kf_imu_dt_);
    imu_edge.information(2, 2) = std::clamp(1.0 / imu_var, 20.0, 120.0);
    graph_.addEdge(imu_edge);
  }
  kf_imu_dyaw_ = 0.0;
  kf_imu_dt_ = 0.0;
}

void MapperCore::onImuGyro(double wz, double dt_s) {
  if (!std::isfinite(wz) || !std::isfinite(dt_s) || dt_s <= 0.0 || dt_s > 1.0) {
    return;
  }
  imu_dyaw_ += wz * dt_s;
  imu_dt_accum_ += dt_s;
  has_imu_delta_ = true;
}

void MapperCore::onImuTilt(double roll_rad, double pitch_rad) {
  if (!std::isfinite(roll_rad) || !std::isfinite(pitch_rad)) {
    return;
  }
  imu_roll_ = roll_rad;
  imu_pitch_ = pitch_rad;
  has_imu_tilt_ = true;
}

Scan MapperCore::preprocessScan(const Scan& raw_scan, bool& rejected_all_submap_rays) const {
  Scan sanitized;
  const bool has_raw_org = (raw_scan.origins.size() == raw_scan.points.size());
  const bool has_raw_int = raw_scan.hasIntensities();
  const bool has_raw_sid = (raw_scan.sensor_ids.size() == raw_scan.points.size());
  sanitized.points.reserve(raw_scan.points.size());
  if (has_raw_org) {
    sanitized.origins.reserve(raw_scan.points.size());
  }
  if (has_raw_int) {
    sanitized.intensities.reserve(raw_scan.points.size());
  }
  if (has_raw_sid) {
    sanitized.sensor_ids.reserve(raw_scan.points.size());
  }
  for (std::size_t i = 0; i < raw_scan.points.size(); ++i) {
    const auto& pt = raw_scan.points[i];
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    if (has_raw_org &&
        (!std::isfinite(raw_scan.origins[i].x()) || !std::isfinite(raw_scan.origins[i].y()))) {
      continue;
    }
    sanitized.points.push_back(pt);
    if (has_raw_org) {
      sanitized.origins.push_back(raw_scan.origins[i]);
    }
    if (has_raw_int) {
      sanitized.intensities.push_back(
          std::isfinite(raw_scan.intensities[i]) ? raw_scan.intensities[i] : 0.0f);
    }
    if (has_raw_sid) {
      sanitized.sensor_ids.push_back(raw_scan.sensor_ids[i]);
    }
  }
  Scan filtered =
      cfg_.scan_filter.active() ? filter_scan(sanitized, cfg_.scan_filter) : std::move(sanitized);
  if (cfg_.enable_tilt_projection && has_imu_tilt_) {
    filtered = project_scan_horizontal(filtered, imu_roll_, imu_pitch_);
  }
  const bool had_points = !filtered.points.empty();
  filterSubmapRays(filtered, cfg_.submap.max_ray_range);
  rejected_all_submap_rays = had_points && filtered.points.empty();

  // 自适应 2D 空间网格均匀降采样：针对 40Hz 高密雷达（如 1080 束）消除近密远疏权重偏斜并提速
  if (cfg_.scan_voxel_size_m > 1e-3 &&
      static_cast<int>(filtered.points.size()) > std::max(64, cfg_.scan_voxel_min_points)) {
    const double inv_v = 1.0 / cfg_.scan_voxel_size_m;
    const bool has_org = (filtered.origins.size() == filtered.points.size());
    const bool has_int = filtered.hasIntensities();
    const bool has_sid = (filtered.sensor_ids.size() == filtered.points.size());
    // 复用 thread_local 开放寻址扁平哈希表 + 代际戳，彻底消除每帧 unordered_map 数百次堆分配
    struct VoxelScratch {
      std::vector<std::int64_t> keys;
      std::vector<std::uint32_t> stamps;
      std::uint32_t gen{0};
    };
    thread_local VoxelScratch scratch;
    std::size_t cap = 1024u;
    const std::size_t min_cap = filtered.points.size() * 2u + 16u;
    while (cap < min_cap) {
      cap <<= 1u;
    }
    if (scratch.keys.size() < cap) {
      scratch.keys.assign(cap, 0);
      scratch.stamps.assign(cap, 0u);
      scratch.gen = 0u;
    }
    if (++scratch.gen == 0u) {
      std::fill(scratch.stamps.begin(), scratch.stamps.end(), 0u);
      scratch.gen = 1u;
    }
    const std::size_t mask = scratch.keys.size() - 1u;
    const std::uint32_t cur_gen = scratch.gen;
    Scan vox;
    vox.points.reserve(filtered.points.size() / 2u);
    if (has_org) {
      vox.origins.reserve(filtered.points.size() / 2u);
    }
    if (has_int) {
      vox.intensities.reserve(filtered.points.size() / 2u);
    }
    if (has_sid) {
      vox.sensor_ids.reserve(filtered.points.size() / 2u);
    }
    for (std::size_t i = 0; i < filtered.points.size(); ++i) {
      const Vec2& pt = filtered.points[i];
      if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
        continue;
      }
      const int vx_i = static_cast<int>(std::floor(pt.x() * inv_v));
      const int vy_i = static_cast<int>(std::floor(pt.y() * inv_v));
      const std::int64_t key = spatialBucketKey(vx_i, vy_i);
      std::uint64_t h = static_cast<std::uint64_t>(key) * 11400714819323198485ull;
      std::size_t slot = static_cast<std::size_t>(h ^ (h >> 32)) & mask;
      bool inserted = false;
      while (true) {
        if (scratch.stamps[slot] != cur_gen) {
          scratch.stamps[slot] = cur_gen;
          scratch.keys[slot] = key;
          inserted = true;
          break;
        }
        if (scratch.keys[slot] == key) {
          break;
        }
        slot = (slot + 1u) & mask;
      }
      if (inserted) {
        vox.points.push_back(pt);
        if (has_org) {
          vox.origins.push_back(filtered.origins[i]);
        }
        if (has_int) {
          vox.intensities.push_back(filtered.intensities[i]);
        }
        if (has_sid) {
          vox.sensor_ids.push_back(filtered.sensor_ids[i]);
        }
      }
    }
    if (vox.points.size() >= 32u) {
      filtered = std::move(vox);
    }
  }

  if (cfg_.scan_subsample <= 1 || filtered.points.size() <= 32) {
    return filtered;
  }

  Scan sub;
  const bool has_origins = (filtered.origins.size() == filtered.points.size());
  sub.points.reserve(filtered.points.size() / static_cast<std::size_t>(cfg_.scan_subsample) + 1);
  if (has_origins) {
    sub.origins.reserve(sub.points.capacity());
  }
  for (std::size_t i = 0; i < filtered.points.size();
       i += static_cast<std::size_t>(cfg_.scan_subsample)) {
    sub.points.push_back(filtered.points[i]);
    if (has_origins) {
      sub.origins.push_back(filtered.origins[i]);
    }
    if (filtered.hasIntensities()) {
      sub.intensities.push_back(filtered.intensities[i]);
    }
    if (filtered.sensor_ids.size() == filtered.points.size()) {
      sub.sensor_ids.push_back(filtered.sensor_ids[i]);
    }
  }
  return sub;
}

bool MapperCore::shouldInsertKeyframe(const Pose2& pose) const {
  if (!initialized_) {
    return true;
  }
  const double dist = std::hypot(pose.x - last_kf_pose_.x, pose.y - last_kf_pose_.y);
  if (dist >= cfg_.keyframe_dist_m) {
    return true;
  }
  const double dang = std::abs(wrap_angle(pose.theta - last_kf_pose_.theta));
  const bool in_place = cfg_.in_place_keyframe_ang_rad > 0.0 &&
                        cfg_.in_place_keyframe_ang_rad > cfg_.keyframe_ang_rad &&
                        dist < cfg_.in_place_dist_thresh_m;
  return dang >= (in_place ? cfg_.in_place_keyframe_ang_rad : cfg_.keyframe_ang_rad);
}

const Keyframe* MapperCore::findKeyframeById(int kf_id) const {
  if (keyframes_.empty() || kf_id < keyframes_.front().id) {
    return nullptr;
  }
  // Live keyframe IDs are contiguous, starting after the restored historical nodes.
  const auto index = static_cast<std::size_t>(kf_id - keyframes_.front().id);
  if (index >= keyframes_.size() || keyframes_[index].id != kf_id) {
    return nullptr;
  }
  return &keyframes_[index];
}

bool MapperCore::hasStraightYawBiasAlarm(double* deg_per_100m_out, double* sigma_out) const {
  const JointCalibState st = graph_.jointCalibState();
  if (!st.valid || !std::isfinite(st.wheel_straight_yaw_rad_per_m) ||
      !std::isfinite(st.wheel_straight_yaw_std) || st.wheel_straight_yaw_std <= 1e-9) {
    return false;
  }
  constexpr double kRadPerMToDegPer100M = 100.0 * (180.0 / kPi);
  const double deg_100m = st.wheel_straight_yaw_rad_per_m * kRadPerMToDegPer100M;
  const double std_deg_100m = st.wheel_straight_yaw_std * kRadPerMToDegPer100M;
  const double z_score = std::abs(deg_100m) / std_deg_100m;
  if (deg_per_100m_out != nullptr) {
    *deg_per_100m_out = deg_100m;
  }
  if (sigma_out != nullptr) {
    *sigma_out = z_score;
  }
  return std::abs(deg_100m) >= cfg_.straight_yaw_bias_alarm_deg_per_100m &&
         z_score >= cfg_.straight_yaw_bias_alarm_min_sigma;
}

Eigen::Matrix3d MapperCore::buildScanMatchEdgeInformation(const Pose2& prev_kf_pose,
                                                          const Cov3& match_cov,
                                                          const MapperConfig& cfg) {
  Eigen::Matrix3d base_info = Eigen::Matrix3d::Zero();
  base_info(0, 0) = cfg.odom_info_xy;
  base_info(1, 1) = cfg.odom_info_xy;
  base_info(2, 2) = cfg.odom_info_theta;
  if (!cfg.anisotropic_odom_info) {
    return base_info + covarianceToInfo(match_cov, 0.25);
  }
  const double pc = std::cos(prev_kf_pose.theta);
  const double ps = std::sin(prev_kf_pose.theta);
  Eigen::Matrix3d R_w2p = Eigen::Matrix3d::Identity();
  R_w2p(0, 0) = pc;
  R_w2p(0, 1) = ps;
  R_w2p(1, 0) = -ps;
  R_w2p(1, 1) = pc;
  const Eigen::Matrix3d cov_local = 0.5 * (R_w2p * match_cov * R_w2p.transpose() +
                                           (R_w2p * match_cov * R_w2p.transpose()).transpose());
  const Eigen::Matrix2d C2 = cov_local.topLeftCorner<2, 2>();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig2(C2);
  if (eig2.info() == Eigen::Success) {
    const double v_min = std::max(1e-6, eig2.eigenvalues()(0));
    const double v_max = eig2.eigenvalues()(1);
    if (v_max / v_min > 12.0 && v_max >= 0.35) {
      const double floor_xy = std::max(1.0, cfg.odom_info_floor_xy);
      const double ceil_xy = std::max(floor_xy, cfg.odom_info_xy);
      const double ratio = v_max / v_min;
      const double alpha = std::clamp((ratio - 12.0) / 16.0, 0.0, 1.0);
      const double w_tang = ceil_xy - alpha * (ceil_xy - floor_xy);
      Eigen::Vector2d w_xy(ceil_xy, w_tang);
      base_info.topLeftCorner<2, 2>() =
          eig2.eigenvectors() * w_xy.asDiagonal() * eig2.eigenvectors().transpose();
    }
  }
  return base_info + covarianceToInfo(cov_local, 0.25);
}

Eigen::Matrix3d MapperCore::covarianceToInfo(const Cov3& cov, double scale) {
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(0.5 * (cov + cov.transpose()));
  if (eig.info() != Eigen::Success) {
    return Eigen::Matrix3d::Identity() * 50.0 * scale;
  }
  Eigen::Vector3d inv_vals;
  for (int k = 0; k < 3; ++k) {
    const double v = std::clamp(eig.eigenvalues()(k), 1e-4, 25.0);
    inv_vals(k) = scale / v;
  }
  return eig.eigenvectors() * inv_vals.asDiagonal() * eig.eigenvectors().transpose();
}

bool MapperCore::refineContinuousTimeScan(double stamp_s, const Scan& raw_scan,
                                          const std::vector<double>& rel_times_s,
                                          const Pose2& odom_delta, bool has_odom, double vx,
                                          double vy, double wz,
                                          const std::vector<ImuGyroSample>& imu_samples,
                                          Scan& out_deskewed_scan) {
  if (!cfg_.use_continuous_time_frontend || !initialized_ || active_submaps_.empty() ||
      !active_submaps_.front().grid || active_submaps_.front().grid->numInserts() < 2 ||
      rel_times_s.size() != raw_scan.points.size()) {
    return false;
  }
  const auto& primary_sm = active_submaps_.front();
  const Pose2 anchor_now = graph_.nodePose(primary_sm.anchor_kf_id);
  const Pose2 world_to_sm = primary_sm.anchor_pose_at_creation * anchor_now.inverse();
  const Pose2 prior_world = has_odom ? (current_pose_ * odom_delta) : current_pose_;
  const Pose2 prior_in_sm = world_to_sm * prior_world;

  ContinuousTimeSe2Spline spline(cfg_.ct_frontend);
  ContinuousTimeResult ct;
  const int win_cap = std::clamp(cfg_.ct_frontend.window_size, 1, 5);
  if (win_cap > 1) {
    if (!ct_window_.empty() && ct_window_.front().submap_id != primary_sm.id) {
      ct_window_.clear();
      ct_odom_window_.clear();
    }
    ContinuousTimeWindowScan cur_ws;
    cur_ws.stamp_s = stamp_s;
    cur_ws.raw_scan = raw_scan;
    cur_ws.rel_times_s = rel_times_s;
    cur_ws.prior_pose_in_sm = prior_in_sm;
    cur_ws.submap_id = primary_sm.id;
    ct_window_.push_back(std::move(cur_ws));
    while (static_cast<int>(ct_window_.size()) > win_cap) {
      ct_window_.pop_front();
    }
    if (has_odom && std::isfinite(vx) && std::isfinite(vy)) {
      ct_odom_window_.push_back({stamp_s, vx, vy, wz});
      while (ct_odom_window_.size() > 32u) {
        ct_odom_window_.pop_front();
      }
    }
    if (ct_window_.size() >= 2u) {
      std::vector<ContinuousTimeWindowScan> win_vec(ct_window_.begin(), ct_window_.end());
      std::vector<ContinuousTimeOdomSample> odom_vec(ct_odom_window_.begin(),
                                                     ct_odom_window_.end());
      ct = spline.optimizeWindow(*primary_sm.grid, win_vec, gyro_bias_, imu_samples, odom_vec,
                                 ct_time_offset_s_);
    }
  }
  if (!ct.valid) {
    ct = spline.optimizeScan(*primary_sm.grid, stamp_s, raw_scan, rel_times_s, prior_in_sm, vx, vy,
                             wz, gyro_bias_, imu_samples, ct_time_offset_s_);
  }
  if (!ct.valid) {
    return false;
  }
  if (cfg_.ct_frontend.estimate_time_offset) {
    ct_time_offset_s_ = 0.85 * ct_time_offset_s_ + 0.15 * ct.estimated_time_offset_s;
  }
  out_deskewed_scan = ct.deskewed_scan;
  return true;
}

MapperUpdate MapperCore::processScan(double stamp_s, const Scan& raw_scan, const Pose2& odom_pose) {
  Pose2 odom_delta{};
  bool has_odom = false;
  if (has_last_odom_) {
    odom_delta = last_odom_pose_.inverse() * odom_pose;
    has_odom = true;
  }
  last_odom_pose_ = odom_pose;
  has_last_odom_ = true;
  return processScanWithDelta(stamp_s, raw_scan, odom_delta, has_odom);
}

MapperUpdate MapperCore::handleFirstOrResumedScan(double stamp_s, const Scan& scan,
                                                  bool is_resume) {
  MapperUpdate out;
  imu_dyaw_ = 0.0;
  imu_dt_accum_ = 0.0;
  has_imu_delta_ = false;
  if (is_resume) {
    resuming_session_ = false;
  } else {
    current_pose_ = Pose2{0.0, 0.0, 0.0};
  }
  initialized_ = true;

  const int kf_id = graph_.addNode(current_pose_, /*fixed=*/!is_resume);
  SubmapRecord sm;
  sm.id = next_submap_id_++;
  sm.anchor_kf_id = kf_id;
  sm.anchor_pose_at_creation = current_pose_;
  sm.grid = std::make_shared<SubmapGrid>(sm.id, current_pose_, cfg_.submap);
  sm.grid->insertScan(current_pose_, scan);
  sm.scheduled_inserts = sm.grid->numInserts();
  sm.descriptors.push_back(computeScanDescriptor(scan));
  sm.member_kfs = std::make_shared<std::vector<SubmapMemberKf>>();
  sm.member_kfs->push_back({kf_id, current_pose_});
  active_submaps_.push_back(std::move(sm));

  keyframes_.push_back({kf_id, stamp_s, active_submaps_.front().id, CompactScan::fromScan(scan)});
  last_kf_pose_ = current_pose_;
  local_smoother_.reset();
  if (cfg_.local_smoother.enabled) {
    LocalSmootherNode init_node;
    init_node.kf_id = kf_id;
    init_node.fixed = graph_.isNodeFixed(kf_id);
    init_node.submap_id = active_submaps_.front().id;
    init_node.pose = current_pose_;
    init_node.match_obs_world = current_pose_;
    init_node.match_info_world = Eigen::Matrix3d::Identity() * 200.0;
    init_node.has_odom_edge = false;
    init_node.scan = scan;
    local_smoother_.pushKeyframe(std::move(init_node));
  }

  out.pose = current_pose_;
  out.keyframe_inserted = true;
  out.keyframe_id = kf_id;
  out.match_score = 1.0;
  out.gyro_bias = gyro_bias_;
  ++map_version_;
  if (is_resume) {
    resetPoseCovarianceKeepBias();
    out.total_loop_closures = static_cast<int>(graph_.numLoopEdges());
    out.num_finished_submaps = static_cast<int>(finished_submaps_.size());
  } else {
    out.match_inlier_ratio = 1.0;
    out.known_overlap_ratio = 1.0;
    out.match_accepted = true;
    out.map_write_allowed = true;
    out.consecutive_match_failures = 0;
  }
  return out;
}

MapperCore::FrontendPriorStep MapperCore::buildFrontendPrior(const Pose2& odom_delta, bool has_odom,
                                                             std::uint32_t& fault_flags) {
  FrontendPriorStep p;
  p.has_raw_imu_step = cfg_.use_imu && has_imu_delta_ && imu_dt_accum_ > 1e-4;
  p.use_imu_step = p.has_raw_imu_step && !imu_scale_guard_.tripped();
  p.step_imu_dyaw = imu_dyaw_;
  p.step_imu_dt = imu_dt_accum_;
  imu_dyaw_ = 0.0;
  imu_dt_accum_ = 0.0;
  has_imu_delta_ = false;

  if (has_odom) {
    kf_raw_odom_delta_ = kf_raw_odom_delta_ * odom_delta;
    kf_raw_odom_fwd_m_ += odom_delta.x;
    kf_has_raw_odom_ = true;
  }
  p.eff_odom_delta = odom_delta;
  if (has_odom && cfg_.apply_online_odom_scale_calib && online_calib_.config().enabled) {
    const OnlineCalibStatus cst = online_calib_.status();
    const auto min_n = static_cast<std::uint64_t>(std::max(1, cfg_.online_calib.min_samples));
    if (cst.linear_samples >= min_n && cst.odom_linear_scale >= 0.80 &&
        cst.odom_linear_scale <= 1.25) {
      p.eff_odom_delta.x *= cst.odom_linear_scale;
      p.eff_odom_delta.y *= cst.odom_linear_scale;
    }
    if (cst.angular_samples >= min_n && cst.odom_angular_scale >= 0.80 &&
        cst.odom_angular_scale <= 1.25) {
      p.eff_odom_delta.theta = wrap_angle(p.eff_odom_delta.theta * cst.odom_angular_scale);
    }
  }
  predictFrontendPrior(p, current_pose_, has_odom, fault_flags);
  if (p.use_imu_step && p.imu_bias_ready) {
    kf_imu_dyaw_ = wrap_angle(kf_imu_dyaw_ + p.pred_delta.theta);
    kf_imu_dt_ += p.step_imu_dt;
    kf_smoother_imu_dyaw_ = wrap_angle(kf_smoother_imu_dyaw_ + p.pred_delta.theta);
    kf_smoother_imu_dt_ += p.step_imu_dt;
    kf_smoother_used_imu_ = true;
  }
  if (has_odom) {
    kf_eff_odom_delta_ = kf_eff_odom_delta_ * p.eff_odom_delta;
    kf_has_eff_odom_ = true;
  }
  return p;
}

void MapperCore::predictFrontendPrior(FrontendPriorStep& p, const Pose2& prev_pose, bool has_odom,
                                       std::uint32_t& fault_flags) const {
  // 陀螺零偏尚未收敛（P_bg > 0.02）且存在里程计时，先验航向暂用里程计避免未标定零偏污染首子图
  p.imu_bias_ready = (!has_odom) || (P4_(3, 3) <= 0.02);
  Pose2 pred_delta = has_odom ? p.eff_odom_delta : Pose2{};
  if (p.use_imu_step && p.imu_bias_ready) {
    const double debiased_dyaw = wrap_angle(p.step_imu_dyaw - gyro_bias_ * p.step_imu_dt);
    pred_delta.theta = debiased_dyaw;
  }
  p.pred_delta = pred_delta;
  p.prev_pose = prev_pose;
  p.prior_world = prev_pose * p.pred_delta;
  const auto& primary_sm = active_submaps_.front();
  const Pose2 anchor_now = graph_.nodePose(primary_sm.anchor_kf_id);
  p.world_to_sm = primary_sm.anchor_pose_at_creation * anchor_now.inverse();
  p.sm_to_world = p.world_to_sm.inverse();
  p.prior_in_sm = p.world_to_sm * p.prior_world;

  p.ds = std::hypot(pred_delta.x, pred_delta.y);
  p.dth = std::abs(pred_delta.theta);
  p.mopt.window_lin = cfg_.match_window_lin;
  p.mopt.window_ang = (p.dth > 0.15)
                          ? std::max(cfg_.match_window_ang, std::min(0.35, 0.35 * p.dth + 0.12))
                          : cfg_.match_window_ang;
  p.mopt.step_lin = cfg_.match_step_lin;
  p.mopt.step_ang = cfg_.match_step_ang;
  p.mopt.huber_delta = cfg_.match_huber_delta;
  p.mopt.max_iterations = cfg_.match_max_iterations;
  if (cfg_.enable_adaptive_trim_dist) {
    p.mopt.trim_dist = adaptive_trim_.computeThreshold();
  }

  // 增量位姿 + 陀螺零偏 4D 各向异性 EKF 预测 [x, y, theta, b_g]
  const double q_trans = has_odom ? (cfg_.prior_trans_var + 0.01 * p.ds * p.ds) : 0.04;
  const double q_rot =
      (p.use_imu_step && p.imu_bias_ready)
          ? std::max(cfg_.imu_rot_var_floor, cfg_.imu_rot_var_per_rad * (p.dth + p.step_imu_dt))
          : (has_odom ? (cfg_.prior_rot_var + 0.02 * p.dth * p.dth) : 0.04);
  p.bg_var_pred = std::clamp(
      P4_(3, 3) +
          (p.use_imu_step ? std::max(0.0, cfg_.gyro_bias_rw_var_per_s) * p.step_imu_dt : 0.0),
      1e-7, 4.0);

  p.P4_pred = Eigen::Matrix4d::Zero();
  p.P4_pred(0, 0) = q_trans;
  p.P4_pred(1, 1) = q_trans;
  p.P4_pred(2, 2) = q_rot;
  p.P4_pred(3, 3) = p.bg_var_pred;
  if (p.use_imu_step && p.imu_bias_ready) {
    p.P4_pred(2, 2) += p.step_imu_dt * p.step_imu_dt * p.bg_var_pred;
    p.P4_pred(2, 3) = -p.step_imu_dt * p.bg_var_pred;
    p.P4_pred(3, 2) = -p.step_imu_dt * p.bg_var_pred;
  }

  p.anomalous_rot_jump = has_odom && (p.dth > 0.60);
  if (p.anomalous_rot_jump) {
    fault_flags |= MapFaultFlag::kAnomalousRotJump;
  }
}

void MapperCore::reconcileFrontendTail(const Pose2& tail_corr, int optimized_kf) {
  if (!pending_loop_ || pending_loop_->scans.empty() || pending_loop_->kf_id != optimized_kf ||
      active_submaps_.empty() || pending_loop_->submap_id != active_submaps_.front().id) {
    return;
  }

  // The graph tail and the active submap anchor can move differently. Replay
  // only the measurements since this keyframe, in the corrected frame. Never
  // consume pending sensor samples, reinsert a scan or publish a second update.
  const auto& tail = *pending_loop_;
  Pose2 corrected = tail_corr * tail.pose;
  auto guard = tail.scale_guard;
  const double old_bias = gyro_bias_;
  const auto old_cov = P4_;
  const int old_failures = consecutive_match_failures_;
  gyro_bias_ = tail.bias;
  P4_(3, 3) = tail.bias_variance;
  double imu_yaw = 0.;
  double imu_dt = 0.;
  for (const auto& step : tail.scans) {
    FrontendPriorStep prior;
    prior.has_raw_imu_step = step.has_imu;
    prior.use_imu_step = step.has_imu && !guard.tripped();
    prior.step_imu_dyaw = step.imu_dyaw;
    prior.step_imu_dt = step.imu_dt;
    prior.eff_odom_delta = step.odom_delta;
    std::uint32_t flags = MapFaultFlag::kNone;
    predictFrontendPrior(prior, corrected, step.has_odom, flags);
    if (prior.use_imu_step && prior.imu_bias_ready) {
      imu_yaw = wrap_angle(imu_yaw + prior.pred_delta.theta);
      imu_dt += step.imu_dt;
    }
    const auto match = runFrontendScanMatch(step.scan, prior, step.has_odom, flags, false);
    const bool usable = match.match_ok && !match.used_recovery && !prior.anomalous_rot_jump;
    if (usable) {
      Cov3 match_cov{};
      fuseFrontendPosterior(prior, match, step.has_odom, corrected, match_cov, flags);
    }
    const bool tripped = usable && step.has_imu && cfg_.enable_imu_scale_guard &&
        guard.evaluate(wrap_angle((prior.sm_to_world * match.mr.pose).theta - prior.prev_pose.theta),
                       step.imu_dyaw, step.imu_dt, gyro_bias_, step.has_odom, step.odom_delta.theta,
                       match.mr.inlier_ratio);
    if (!usable || tripped ||
        (flags & (MapFaultFlag::kPriorFusionSolveFailed | MapFaultFlag::kGyroBiasSaturated)) != 0u ||
        !std::isfinite(corrected.x) || !std::isfinite(corrected.y) ||
        !std::isfinite(corrected.theta) || !std::isfinite(gyro_bias_) || !P4_.allFinite()) {
      // Keep the original rigid correction and the entire previous filter state.
      gyro_bias_ = old_bias;
      P4_ = old_cov;
      consecutive_match_failures_ = old_failures;
      return;
    }
  }
  current_pose_ = corrected;
  imu_scale_guard_ = guard;
  // Both accumulators were reset at the requesting keyframe. Replace them
  // together, including the effect of the corrected bias on later samples.
  kf_imu_dyaw_ = imu_yaw;
  kf_imu_dt_ = imu_dt;
  kf_smoother_imu_dyaw_ = imu_yaw;
  kf_smoother_imu_dt_ = imu_dt;
  kf_smoother_used_imu_ = imu_dt > 0.;
}

MapperCore::FrontendMatchStep MapperCore::runFrontendScanMatch(const Scan& scan,
                                                               FrontendPriorStep& prior,
                                                               bool has_odom,
                                                               std::uint32_t& fault_flags,
                                                               bool record_stats) {
  FrontendMatchStep res;
  const auto& primary_sm = active_submaps_.front();
  const bool try_ieskf = cfg_.enable_frontend_ieskf && cfg_.use_anisotropic_prior_fusion &&
                         (has_odom || prior.use_imu_step) && !prior.anomalous_rot_jump &&
                         prior.dth <= 0.15 && primary_sm.grid->hasActiveTsdf();
  if (try_ieskf) {
    const double wc = std::cos(prior.world_to_sm.theta);
    const double ws = std::sin(prior.world_to_sm.theta);
    Eigen::Matrix4d R4_w2sm = Eigen::Matrix4d::Identity();
    R4_w2sm(0, 0) = wc;
    R4_w2sm(0, 1) = -ws;
    R4_w2sm(1, 0) = ws;
    R4_w2sm(1, 1) = wc;
    const Eigen::Matrix4d P4_pred_sm =
        0.5 * (R4_w2sm * prior.P4_pred * R4_w2sm.transpose() +
               (R4_w2sm * prior.P4_pred * R4_w2sm.transpose()).transpose());
    res.ieskf_res = primary_sm.grid->matchScanIeskf(prior.prior_in_sm, P4_pred_sm, scan, prior.mopt,
                                                    cfg_.ieskf_tsdf_obs_var);
    if (res.ieskf_res.match.valid && res.ieskf_res.converged) {
      const double ieskf_ov =
          primary_sm.grid->computeKnownOverlapRatio(res.ieskf_res.match.pose, scan);
      if (res.ieskf_res.match.score >=
              std::max(cfg_.min_match_score, cfg_.ieskf_fallback_min_score) &&
          res.ieskf_res.match.inlier_ratio >=
              std::max(cfg_.min_match_inlier_ratio, cfg_.ieskf_fallback_min_inlier) &&
          ieskf_ov >= cfg_.min_write_overlap_ratio) {
        res.mr = res.ieskf_res.match;
        res.known_overlap = ieskf_ov;
        res.match_ok = true;
        res.used_ieskf = true;
        if (record_stats) {
          ++ieskf_direct_frames_;
        }
      }
    }
    if (record_stats && !res.used_ieskf) {
      ++ieskf_fallback_frames_;
    }
  }

  if (!res.used_ieskf) {
    res.mr = primary_sm.grid->matchScan(prior.prior_in_sm, scan, prior.mopt);
    res.known_overlap = primary_sm.grid->computeKnownOverlapRatio(
        res.mr.valid ? res.mr.pose : prior.prior_in_sm, scan);
    res.match_ok = res.mr.valid && res.mr.score >= cfg_.min_match_score &&
                   res.mr.inlier_ratio >= cfg_.min_match_inlier_ratio &&
                   res.known_overlap >= cfg_.min_write_overlap_ratio;
  }

  // 里程计航向异常跳变或常规窗口配准失败时，启用宽窗自恢复
  if (prior.anomalous_rot_jump || !res.match_ok) {
    MatchOptions rec_opt = prior.mopt;
    rec_opt.window_lin = std::max(cfg_.match_window_lin, 0.55);
    rec_opt.window_ang = std::max(cfg_.match_window_ang, 0.60);
    rec_opt.step_lin = std::max(cfg_.match_step_lin, 0.08);
    rec_opt.step_ang = std::max(cfg_.match_step_ang, 0.05);
    const double min_rec_score = cfg_.min_match_score;

    auto try_seed = [&](const Pose2& seed_sm) {
      const MatchResult cand = primary_sm.grid->matchScan(seed_sm, scan, rec_opt);
      if (!cand.valid) {
        return;
      }
      const double cand_ov = primary_sm.grid->computeKnownOverlapRatio(cand.pose, scan);
      const double min_rec_inlier = prior.anomalous_rot_jump
                                        ? cfg_.min_match_inlier_ratio
                                        : std::max(cfg_.min_match_inlier_ratio, 0.40);
      const bool cand_ok = cand.score >= min_rec_score && cand.inlier_ratio >= min_rec_inlier &&
                           cand_ov >= cfg_.min_write_overlap_ratio;
      if (cand_ok && (!res.match_ok || cand.score > res.mr.score + 0.03)) {
        res.mr = cand;
        res.known_overlap = cand_ov;
        res.match_ok = true;
        res.used_recovery = true;
      }
    };

    if (!res.match_ok) {
      try_seed(prior.prior_in_sm);
    }
    if (prior.anomalous_rot_jump) {
      try_seed(prior.world_to_sm * prior.prev_pose);
    }
    if (res.used_recovery) {
      prior.P4_pred(0, 0) = std::max(prior.P4_pred(0, 0), 0.25 * prior.ds * prior.ds + 0.04);
      prior.P4_pred(1, 1) = std::max(prior.P4_pred(1, 1), 0.25 * prior.ds * prior.ds + 0.04);
      prior.P4_pred(2, 2) = std::max(prior.P4_pred(2, 2), 0.25 * prior.dth * prior.dth + 0.04);
    }
  }

  // 可选反射纹理前端切向修正（仅在几何协方差明确出现走廊弱平移方向时触发三道硬锁修正）
  if (res.match_ok && cfg_.use_intensity_frontend && scan.hasIntensities()) {
    const Eigen::Matrix2d C_xy = res.mr.covariance.topLeftCorner<2, 2>();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_c(C_xy);
    if (eig_c.info() == Eigen::Success) {
      const double v_min = std::max(1e-6, eig_c.eigenvalues()(0));
      const double v_max = eig_c.eigenvalues()(1);
      if (v_max / v_min > 12.5 && v_max >= 0.5) {
        const Eigen::Vector2d tdir = eig_c.eigenvectors().col(1);
        const auto ti_fe0 = std::chrono::steady_clock::now();
        const IntensityRefineResult ir = primary_sm.grid->refineTangentialWithIntensity(
            res.mr.pose, scan, tdir, cfg_.intensity_frontend);
        const auto ti_fe1 = std::chrono::steady_clock::now();
        if (record_stats) {
          ++intensity_diag_.frontend_eval_frames;
          intensity_diag_.frontend_total_ms +=
              std::chrono::duration<double, std::milli>(ti_fe1 - ti_fe0).count();
        }
        if (ir.reason == IntensityRefineReason::kMultipeakAmbiguous ||
            ir.reason == IntensityRefineReason::kWallDisagree) {
          if (record_stats) {
            ++intensity_diag_.frontend_multipeak_abstains;
          }
          fault_flags |= MapFaultFlag::kIntensityMultipeakAbstain;
        }
        if (ir.accepted) {
          if (record_stats) {
            ++intensity_diag_.frontend_accepted_frames;
          }
          const Pose2 shifted(res.mr.pose.x + ir.delta_s_m * tdir.x(),
                              res.mr.pose.y + ir.delta_s_m * tdir.y(), res.mr.pose.theta);
          if (primary_sm.grid->computeKnownOverlapRatio(shifted, scan) >=
              cfg_.min_write_overlap_ratio) {
            res.mr.pose = shifted;
            const double new_var = std::min(v_max, ir.sigma_s_m * ir.sigma_s_m);
            const Eigen::Vector3d u3(tdir.x(), tdir.y(), 0.0);
            res.mr.covariance.noalias() -= (v_max - new_var) * (u3 * u3.transpose());
          }
        }
      }
    }
  }

  return res;
}

double MapperCore::updateWarmupGyroBias(double scan_dyaw, double step_imu_dyaw, double step_imu_dt,
                                        double bg_var_pred, double r_theta,
                                        std::uint32_t& fault_flags) {
  const double imu_innov = wrap_angle(scan_dyaw - (step_imu_dyaw - gyro_bias_ * step_imu_dt));
  const double h_b = -step_imu_dt;
  const double s_b = h_b * h_b * bg_var_pred + r_theta + cfg_.imu_rot_var_floor;
  const double k_b = (bg_var_pred * h_b) / std::max(1e-9, s_b);
  const double raw_b = gyro_bias_ + k_b * imu_innov;
  if (std::abs(raw_b) > cfg_.max_gyro_bias + 1e-9) {
    fault_flags |= MapFaultFlag::kGyroBiasSaturated;
  }
  gyro_bias_ = std::clamp(raw_b, -cfg_.max_gyro_bias, cfg_.max_gyro_bias);
  return std::clamp((1.0 - k_b * h_b) * bg_var_pred, 1e-7, 4.0);
}

void MapperCore::fuseFrontendPosterior(const FrontendPriorStep& prior,
                                       const FrontendMatchStep& match, bool has_odom,
                                       Pose2& est_world, Cov3& match_cov,
                                       std::uint32_t& fault_flags) {
  est_world = prior.prior_world;
  match_cov = Cov3::Identity() * 0.04;
  consecutive_match_failures_ = match.match_ok ? 0 : (consecutive_match_failures_ + 1);
  if (!match.match_ok) {
    P4_ = prior.P4_pred;
    return;
  }

  const Pose2 obs_world = prior.sm_to_world * match.mr.pose;
  const double rc = std::cos(prior.sm_to_world.theta);
  const double rs = std::sin(prior.sm_to_world.theta);
  Eigen::Matrix3d R_sm2w = Eigen::Matrix3d::Identity();
  R_sm2w(0, 0) = rc;
  R_sm2w(0, 1) = -rs;
  R_sm2w(1, 0) = rs;
  R_sm2w(1, 1) = rc;
  const Cov3 R_world = 0.5 * (R_sm2w * match.mr.covariance * R_sm2w.transpose() +
                              (R_sm2w * match.mr.covariance * R_sm2w.transpose()).transpose());
  match_cov = R_world;

  if (match.used_ieskf) {
    est_world = obs_world;
    Eigen::Matrix4d R4_sm2w = Eigen::Matrix4d::Identity();
    R4_sm2w(0, 0) = rc;
    R4_sm2w(0, 1) = -rs;
    R4_sm2w(1, 0) = rs;
    R4_sm2w(1, 1) = rc;
    P4_ = 0.5 * (R4_sm2w * match.ieskf_res.posterior_P4 * R4_sm2w.transpose() +
                 (R4_sm2w * match.ieskf_res.posterior_P4 * R4_sm2w.transpose()).transpose());
    if (prior.use_imu_step && prior.imu_bias_ready) {
      const double raw_b = gyro_bias_ + match.ieskf_res.gyro_bias_delta;
      if (std::abs(raw_b) > cfg_.max_gyro_bias + 1e-9) {
        fault_flags |= MapFaultFlag::kGyroBiasSaturated;
      }
      gyro_bias_ = std::clamp(raw_b, -cfg_.max_gyro_bias, cfg_.max_gyro_bias);
    } else if (prior.use_imu_step && !prior.imu_bias_ready) {
      const double scan_dyaw = wrap_angle(est_world.theta - prior.prev_pose.theta);
      P4_(3, 3) = updateWarmupGyroBias(scan_dyaw, prior.step_imu_dyaw, prior.step_imu_dt,
                                       prior.bg_var_pred, R_world(2, 2), fault_flags);
    }
    P4_(3, 3) = std::clamp(P4_(3, 3), 1e-7, 4.0);
    return;
  }

  if (cfg_.use_anisotropic_prior_fusion && (has_odom || prior.use_imu_step)) {
    const Eigen::Vector3d innov(obs_world.x - prior.prior_world.x,
                                obs_world.y - prior.prior_world.y,
                                wrap_angle(obs_world.theta - prior.prior_world.theta));
    Cov3 S = prior.P4_pred.topLeftCorner<3, 3>() + R_world;
    S = 0.5 * (S + S.transpose()) + Cov3::Identity() * 1e-9;
    Eigen::LDLT<Cov3> ldlt(S);
    const Eigen::Matrix<double, 3, 4> S_inv_HP = ldlt.solve(prior.P4_pred.topRows<3>());
    if (ldlt.info() == Eigen::Success && S_inv_HP.allFinite()) {
      const Eigen::Matrix<double, 4, 3> K4 = S_inv_HP.transpose();
      const Eigen::Vector4d dx = K4 * innov;
      if (dx.allFinite()) {
        est_world = Pose2(prior.prior_world.x + dx(0), prior.prior_world.y + dx(1),
                          wrap_angle(prior.prior_world.theta + dx(2)));
        double scale_b = 1.0;
        double warmup_bg_var = prior.bg_var_pred;
        if (prior.use_imu_step && prior.imu_bias_ready) {
          const double raw_b = gyro_bias_ + dx(3);
          const double next_b = std::clamp(raw_b, -cfg_.max_gyro_bias, cfg_.max_gyro_bias);
          if (std::abs(raw_b) > cfg_.max_gyro_bias + 1e-9) {
            fault_flags |= MapFaultFlag::kGyroBiasSaturated;
          }
          if (std::abs(dx(3)) > 1e-12) {
            scale_b = std::clamp((next_b - gyro_bias_) / dx(3), 0.0, 1.0);
          }
          gyro_bias_ = next_b;
        } else if (prior.use_imu_step && !prior.imu_bias_ready) {
          scale_b = 0.0;
          const double scan_dyaw = wrap_angle(est_world.theta - prior.prev_pose.theta);
          warmup_bg_var = updateWarmupGyroBias(scan_dyaw, prior.step_imu_dyaw, prior.step_imu_dt,
                                               prior.bg_var_pred, R_world(2, 2), fault_flags);
        } else {
          scale_b = 0.0;
        }
        Eigen::Matrix<double, 4, 3> K_eff = K4;
        K_eff.row(3) *= scale_b;
        Eigen::Matrix<double, 3, 4> H = Eigen::Matrix<double, 3, 4>::Zero();
        H.leftCols<3>() = Eigen::Matrix3d::Identity();
        const Eigen::Matrix4d I_KH = Eigen::Matrix4d::Identity() - K_eff * H;
        P4_ = I_KH * prior.P4_pred * I_KH.transpose() + K_eff * R_world * K_eff.transpose();
        P4_ = 0.5 * (P4_ + P4_.transpose());
        if (prior.use_imu_step && !prior.imu_bias_ready) {
          P4_(3, 3) = warmup_bg_var;
        }
        return;
      }
    }
    fault_flags |= MapFaultFlag::kPriorFusionSolveFailed;
    est_world = obs_world;
    P4_ = prior.P4_pred;
    return;
  }

  est_world = obs_world;
  resetPoseCovarianceKeepBias();
}

MapperUpdate MapperCore::processScanWithDelta(double stamp_s, const Scan& raw_scan,
                                              const Pose2& odom_delta, bool has_odom) {
  MapperUpdate out;
  bool rejected_all_submap_rays = false;
  Scan scan = preprocessScan(raw_scan, rejected_all_submap_rays);
  // In an established submap, an out-of-range scan still advances the motion prior.
  if (scan.points.empty() && (!rejected_all_submap_rays || !initialized_ || resuming_session_)) {
    pending_loop_.reset();
    out.pose = current_pose_;
    out.pose_in_keyframe = last_kf_pose_.inverse() * current_pose_;
    out.gyro_bias = gyro_bias_;
    out.fault_flags |= MapFaultFlag::kEmptyScan;
    out.total_loop_closures = static_cast<int>(graph_.numLoopEdges());
    out.num_finished_submaps = static_cast<int>(finished_submaps_.size());
    return out;
  }

  if (resuming_session_) {
    return handleFirstOrResumedScan(stamp_s, scan, /*is_resume=*/true);
  }
  if (!initialized_) {
    return handleFirstOrResumedScan(stamp_s, scan, /*is_resume=*/false);
  }

  // 1. 构建前端运动先验、执行扫描配准并融合 4D EKF / IESKF 后验
  FrontendPriorStep prior = buildFrontendPrior(odom_delta, has_odom, out.fault_flags);
  const FrontendMatchStep match = runFrontendScanMatch(scan, prior, has_odom, out.fault_flags);

  Pose2 est_world{};
  Cov3 match_cov{};
  fuseFrontendPosterior(prior, match, has_odom, est_world, match_cov, out.fault_flags);

  out.match_score = match.mr.score;
  out.match_inlier_ratio = match.mr.inlier_ratio;
  out.known_overlap_ratio = match.known_overlap;
  out.match_accepted = match.match_ok;
  out.consecutive_match_failures = consecutive_match_failures_;

  if (prior.has_raw_imu_step && match.match_ok) {
    const double scan_dyaw =
        wrap_angle((prior.sm_to_world * match.mr.pose).theta - prior.prev_pose.theta);
    checkImuScaleAnomaly(scan_dyaw, prior.step_imu_dyaw, prior.step_imu_dt, prior.eff_odom_delta,
                         has_odom, match.mr.inlier_ratio, out.fault_flags);
  }

  current_pose_ = est_world;
  if (has_odom && online_calib_.config().enabled) {
    calib_odom_accum_ = calib_odom_accum_ * odom_delta;
    online_calib_.update(est_world, calib_odom_accum_, match.match_ok && !match.used_recovery,
                         match.mr.score, match.mr.inlier_ratio);
  }
  if (cfg_.enable_adaptive_trim_dist && match.match_ok) {
    const Pose2 dev = prior.prior_world.inverse() * current_pose_;
    adaptive_trim_.updateModelDeviation(std::hypot(dev.x, dev.y));
  }
  out.pose = current_pose_;
  out.gyro_bias = gyro_bias_;

  // 2.
  // 独立写图门控与关键帧门控：匹配失败、已知重叠不足或无IMU急转畸变风险帧仅输出位姿，禁止写图污染
  const bool rapid_turn_guard_trip =
      !prior.use_imu_step && (cfg_.rapid_rot_write_guard_rad > 0.0) &&
      (prior.dth > cfg_.rapid_rot_write_guard_rad) &&
      (match.used_recovery || match.mr.inlier_ratio < cfg_.rapid_rot_min_inlier);
  const bool tilt_guard_trip = has_imu_tilt_ && (cfg_.max_tilt_write_guard_rad > 0.0) &&
                               (std::hypot(imu_roll_, imu_pitch_) > cfg_.max_tilt_write_guard_rad);
  const bool allow_map_write = match.match_ok &&
                               (match.known_overlap >= cfg_.min_write_overlap_ratio) &&
                               !rapid_turn_guard_trip && !tilt_guard_trip;
  out.fault_flags |= compute_match_fault_flags(match.mr, match.known_overlap, match.match_ok,
                                               rapid_turn_guard_trip, allow_map_write, cfg_);
  out.map_write_allowed = allow_map_write;
  if (!allow_map_write || !shouldInsertKeyframe(current_pose_)) {
    out.pose_in_keyframe = last_kf_pose_.inverse() * current_pose_;
    if (pending_loop_) {
      constexpr std::size_t kMaxPendingScans = 4;
      constexpr std::size_t kMaxPendingPointsPerScan = 4096;
      constexpr auto kUnsafe = MapFaultFlag::kPriorFusionSolveFailed |
                               MapFaultFlag::kGyroBiasSaturated | MapFaultFlag::kImuScaleAnomaly;
      if (!allow_map_write || match.used_recovery || prior.anomalous_rot_jump ||
          (out.fault_flags & kUnsafe) != 0u || pending_loop_->scans.size() >= kMaxPendingScans ||
          scan.points.size() > kMaxPendingPointsPerScan) {
        pending_loop_.reset();
      } else {
        pending_loop_->scans.push_back({std::move(scan), prior.eff_odom_delta, has_odom,
                                        prior.has_raw_imu_step, prior.step_imu_dyaw, prior.step_imu_dt});
      }
    }
    out.total_loop_closures = static_cast<int>(graph_.numLoopEdges());
    out.num_finished_submaps = static_cast<int>(finished_submaps_.size());
    return out;
  }

  pending_loop_.reset();
  const Pose2 obs_world = match.match_ok ? (prior.sm_to_world * match.mr.pose) : est_world;
  commitKeyframeAndSubmaps(stamp_s, scan, obs_world, match_cov, out);
  return out;
}

std::size_t MapperCore::numCachedLoopFields() const {
  std::size_t count = 0u;
  for (const auto& sm : finished_submaps_) {
    if (sm.field != nullptr || (sm.grid && sm.grid->cachedMapField() != nullptr)) {
      ++count;
    }
  }
  return count;
}

void MapperCore::commitKeyframeAndSubmaps(double stamp_s, const Scan& scan, const Pose2& obs_world,
                                          const Cov3& match_cov, MapperUpdate& out) {
  // 3. 插入新关键帧与相邻位姿图边
  const int prev_kf_id = keyframes_.back().id;
  const Pose2 prev_kf_pose = graph_.nodePose(prev_kf_id);
  const int kf_id = graph_.addNode(current_pose_, /*fixed=*/false);

  // 激光配准顺序边（完整保留 3x3 各向异性信息矩阵，不削弱激光墙面航向刚度）
  PoseEdge2D scan_match_edge;
  scan_match_edge.from_id = prev_kf_id;
  scan_match_edge.to_id = kf_id;
  scan_match_edge.measurement = prev_kf_pose.inverse() * current_pose_;
  scan_match_edge.is_loop_closure = false;
  scan_match_edge.kind = PoseEdgeKind::kGeneric;
  scan_match_edge.information = buildScanMatchEdgeInformation(prev_kf_pose, match_cov, cfg_);
  graph_.addEdge(scan_match_edge);
  maybeAddImuPoseEdge(prev_kf_id, kf_id, scan_match_edge.measurement.theta);
  // 仅在启用 2D 联合因子图时附加独立的原始轮速因子（与激光配准边解耦）
  if (cfg_.graph_opt.enable_joint_calib_opt && kf_has_raw_odom_) {
    PoseEdge2D raw_odom_edge;
    raw_odom_edge.from_id = prev_kf_id;
    raw_odom_edge.to_id = kf_id;
    raw_odom_edge.measurement = kf_raw_odom_delta_;
    raw_odom_edge.is_loop_closure = false;
    raw_odom_edge.kind = PoseEdgeKind::kRawOdom;
    raw_odom_edge.odom_forward_m = kf_raw_odom_fwd_m_;
    raw_odom_edge.information = Eigen::Vector3d(25.0, 25.0, 200.0).asDiagonal();
    graph_.addEdge(raw_odom_edge);
  }
  kf_raw_odom_delta_ = Pose2{};
  kf_raw_odom_fwd_m_ = 0.0;
  kf_has_raw_odom_ = false;

  // 3.5 可选前端短滑窗固定滞后平滑：在当前关键帧写入活跃子图前完成多帧联合平滑与回写
  if (cfg_.local_smoother.enabled && !active_submaps_.empty() && active_submaps_.front().grid) {
    const auto& primary_sm = active_submaps_.front();
    const Pose2 anchor_now = graph_.nodePose(primary_sm.anchor_kf_id);
    const Pose2 world_to_sm = primary_sm.anchor_pose_at_creation * anchor_now.inverse();

    LocalSmootherNode snode;
    snode.kf_id = kf_id;
    snode.submap_id = primary_sm.id;
    snode.pose = current_pose_;
    snode.match_obs_world = obs_world;
    snode.match_info_world = covarianceToInfo(match_cov, 1.0);
    Pose2 rel_motion = kf_has_eff_odom_ ? kf_eff_odom_delta_ : scan_match_edge.measurement;
    if (kf_smoother_used_imu_) {
      rel_motion.theta = wrap_angle(kf_smoother_imu_dyaw_);
    }
    snode.odom_rel_from_prev = rel_motion;
    snode.odom_info_local = LocalFixedLagSmoother::buildMotionInformation(
        rel_motion, kf_has_eff_odom_, kf_smoother_used_imu_, kf_smoother_imu_dt_,
        cfg_.prior_trans_var, cfg_.prior_rot_var);
    snode.has_odom_edge = true;
    snode.scan = scan;

    local_smoother_.pushKeyframe(std::move(snode), primary_sm.grid.get(), world_to_sm,
                                 primary_sm.id);
    const LocalSmootherResult sm_res =
        local_smoother_.optimize(primary_sm.grid.get(), world_to_sm, primary_sm.id);
    if (sm_res.applied && !local_smoother_.window().empty()) {
      const auto& win = local_smoother_.window();
      for (const auto& node : win) {
        if (static_cast<std::size_t>(node.kf_id) < synced_node_count_) {
          pending_graph_revisions_.nodes[node.kf_id] = node.pose;
        }
        graph_.setNodePose(node.kf_id, node.pose);
      }
      for (std::size_t wi = 1; wi < win.size(); ++wi) {
        const auto& prev = win[wi - 1u];
        const auto& curr = win[wi];
        const Pose2 rel = prev.pose.inverse() * curr.pose;
        if (graph_.updateSequentialEdgeMeasurement(prev.kf_id, curr.kf_id, rel) &&
            static_cast<std::size_t>(curr.kf_id) < synced_node_count_) {
          pending_graph_revisions_.sequential[{prev.kf_id, curr.kf_id}] = rel;
        }
      }
      current_pose_ = win.back().pose;
    }
  }
  kf_eff_odom_delta_ = Pose2{};
  kf_has_eff_odom_ = false;
  kf_smoother_imu_dyaw_ = 0.0;
  kf_smoother_imu_dt_ = 0.0;
  kf_smoother_used_imu_ = false;

  // 4. 更新全部活跃子图（主活跃子图同步写入供下帧配准，副活跃子图异步卸载至后台线程）
  const ScanDescriptor kf_desc = computeScanDescriptor(scan);
  for (std::size_t sm_i = 0; sm_i < active_submaps_.size(); ++sm_i) {
    auto& sm = active_submaps_[sm_i];
    const Pose2 sm_anchor_now = graph_.nodePose(sm.anchor_kf_id);
    const Pose2 pose_in_sm = sm.anchor_pose_at_creation * (sm_anchor_now.inverse() * current_pose_);
    if (sm_i == 0u || !cfg_.async_loop_closure) {
      sm.grid->insertScan(pose_in_sm, scan);
    } else {
      enqueueSecondarySubmapInsert(sm.grid, pose_in_sm, scan);
    }
    ++sm.scheduled_inserts;
    if (!sm.member_kfs) {
      sm.member_kfs = std::make_shared<std::vector<SubmapMemberKf>>();
    }
    sm.member_kfs->push_back({kf_id, pose_in_sm});
    const int n_ins = sm.scheduled_inserts;
    if (sm.descriptors.size() < 2u && n_ins >= cfg_.submap_num_scans / 2) {
      sm.descriptors.push_back(kf_desc);
    } else if (sm.descriptors.size() < 3u && n_ins >= cfg_.submap_num_scans) {
      sm.descriptors.push_back(kf_desc);
    }
  }

  keyframes_.push_back({kf_id, stamp_s, active_submaps_.front().id, CompactScan::fromScan(scan)});
  last_kf_pose_ = current_pose_;
  ++map_version_;

  // 当最新活跃子图过半时，派生下一个交叠活跃子图
  if (active_submaps_.size() < 2 &&
      active_submaps_.back().scheduled_inserts >= cfg_.submap_num_scans / 2) {
    SubmapRecord next_sm;
    next_sm.id = next_submap_id_++;
    next_sm.anchor_kf_id = kf_id;
    next_sm.anchor_pose_at_creation = current_pose_;
    next_sm.grid = std::make_shared<SubmapGrid>(next_sm.id, current_pose_, cfg_.submap);
    if (cfg_.async_loop_closure) {
      enqueueSecondarySubmapInsert(next_sm.grid, current_pose_, scan);
    } else {
      next_sm.grid->insertScan(current_pose_, scan);
    }
    next_sm.scheduled_inserts = 1;
    next_sm.descriptors.push_back(kf_desc);
    next_sm.member_kfs = std::make_shared<std::vector<SubmapMemberKf>>();
    next_sm.member_kfs->push_back({kf_id, current_pose_});
    active_submaps_.push_back(std::move(next_sm));
  }

  // 当最老活跃子图满帧时冻结；升格副活跃子图前先 flush 后台写队列，确保零数据竞争
  bool submap_just_frozen = false;
  const bool can_try_promotion = active_submaps_.size() > 1 && active_submaps_[1].grid &&
                                 active_submaps_.front().scheduled_inserts >= cfg_.submap_num_scans;
  if (can_try_promotion) {
    flushSecondarySubmapWriter();
  }
  if (can_try_promotion && !active_submaps_[1].grid->empty()) {
    SubmapRecord done = std::move(active_submaps_.front());
    active_submaps_.pop_front();
    // 异步闭环模式下将耗时的冻结压缩、BEV 特征提取与 MapField 构建全部卸载至后台线程，
    // 主线程保持原 SubmapGrid 只读不可变，待后台返回压缩副本后再原子替换以回收内存
    if (cfg_.async_loop_closure && cfg_.enable_loop_closure) {
      done.freeze_pending = true;
    } else {
      done.grid->compressOnFreeze();
      done.bev_descriptor = done.grid->computeBevDescriptor(done.grid->centerWorld());
      done.has_bev_descriptor = true;
      bev_index_.addSubmap(done.id, *done.grid);
      if (cfg_.use_intensity_loop && !cfg_.async_loop_closure) {
        intensity_loop_index_.addSubmap(done.id, *done.grid);
      }
      if (!cfg_.async_loop_closure) {
        done.field = done.grid->freezeToMapField(cfg_.map_field_sigma, cfg_.loop_map_resolution_m);
        if (done.field && done.field->valid()) {
          field_lru_order_.push_back(done.id);
        }
      }
    }
    const int frozen_id = done.id;
    finished_submaps_.push_back(std::move(done));
    enforceLoopFieldLru(frozen_id);
    indexFinishedSubmap(finished_submaps_.size() - 1u);
    pruneStaleSubmapsIfNeeded();
    submap_just_frozen = true;
  }

  // 5. 闭环检测：同步执行或标记由外层 AsyncLoopWorker 异步执行
  int new_loops = 0;
  const bool loop_due = (cfg_.enable_loop_closure && !finished_submaps_.empty() &&
                         (kf_id % std::max(1, cfg_.loop_check_every_n_keyframes) == 0)) ||
                        (cfg_.async_loop_closure && submap_just_frozen);

  if (loop_due) {
    ++loop_check_counter_;
    bool global_due = false;
    if (cfg_.enable_global_loop_fallback) {
      if (cfg_.global_loop_every_n_keyframes > 0) {
        if (last_global_trigger_kf_ < 0 ||
            (kf_id - last_global_trigger_kf_) >= cfg_.global_loop_every_n_keyframes) {
          global_due = true;
          last_global_trigger_kf_ = kf_id;
        }
      } else {
        global_due = (loop_check_counter_ % std::max(1, cfg_.global_loop_every_n_checks) == 0);
      }
      next_global_confirm_only_ = false;
      if (!global_due && !pending_global_loops_.empty()) {
        for (const auto& pg : pending_global_loops_) {
          if (kf_id > pg.to_id && (kf_id - pg.to_id) <= 6) {
            global_due = true;
            next_global_confirm_only_ = true;
            break;
          }
        }
      }
    }
    if (cfg_.async_loop_closure) {
      if (!cfg_.enable_adaptive_trim_dist && !online_calib_.config().enabled &&
          !cfg_.use_continuous_time_frontend && !active_submaps_.empty()) {
        pending_loop_ = PendingLoop{kf_id, active_submaps_.front().id, current_pose_, gyro_bias_,
                                    P4_(3, 3), imu_scale_guard_, {}};
      }
      out.loop_check_due = true;
      out.global_loop_check_due = global_due;
    } else {
      last_loop_fault_flags_ = MapFaultFlag::kNone;
      new_loops = detectAndAddLoopClosures(kf_id, global_due);
      out.fault_flags |= last_loop_fault_flags_;
      if (new_loops > 0) {
        const PoseGraphStats pgo_stats = graph_.optimize(cfg_.graph_opt);
        invalidateLoopGraphSync();
        if (!pgo_stats.converged) {
          out.fault_flags |= MapFaultFlag::kPoseGraphNotConverged;
        }
        current_pose_ = graph_.nodePose(kf_id);
        last_kf_pose_ = current_pose_;
        local_smoother_.rebaseFromGraph(graph_);
        if (pgo_stats.iterations > 0) {
          rebuildDeformedActiveSubmaps();
        }
        resetPoseCovarianceKeepBias();
        rebuildSubmapSpatialHash();
      }
    }
  }

  out.pose = current_pose_;
  out.keyframe_inserted = true;
  out.keyframe_id = kf_id;
  out.new_loop_closures = new_loops;
  out.total_loop_closures = static_cast<int>(graph_.numLoopEdges());
  out.num_finished_submaps = static_cast<int>(finished_submaps_.size());
}

}  // namespace sloc
