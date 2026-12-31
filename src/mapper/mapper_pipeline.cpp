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

#include "scan_slam/mapper/mapper_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <utility>

#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/thread_utils.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/governor/pipeline_ops_helper.hpp"

namespace sloc {

namespace {

std::atomic<std::uint64_t> g_auto_rec_seq{0};

bool is_mapper_recording_file(const std::string& fname) {
  return fname.compare(0, 7, "mapper_") == 0 && fname.find(".slocraw") != std::string::npos;
}

void enforce_auto_record_quota(const std::string& dir_path, std::size_t max_files_after_new,
                               std::size_t max_total_mb) {
  if (max_files_after_new == 0u && max_total_mb == 0u) {
    return;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::exists(dir_path, ec) || !fs::is_directory(dir_path, ec)) {
    return;
  }
  struct Entry {
    fs::path path;
    std::uint64_t bytes{0u};
  };
  std::vector<Entry> files;
  std::uint64_t total_bytes = 0u;
  for (const auto& ent : fs::directory_iterator(dir_path, ec)) {
    if (ec) {
      return;
    }
    if (!ent.is_regular_file(ec)) {
      continue;
    }
    const std::string fname = ent.path().filename().string();
    if (!is_mapper_recording_file(fname)) {
      continue;
    }
    std::uint64_t sz = fs::file_size(ent.path(), ec);
    if (ec) {
      sz = 0u;
    }
    files.push_back({ent.path(), sz});
    total_bytes += sz;
  }
  // 文件名含零填充时间戳与单调序号，字典序即严格创建先后顺序
  std::sort(files.begin(), files.end(),
            [](const Entry& a, const Entry& b) { return a.path < b.path; });

  const std::size_t max_existing = (max_files_after_new > 0u) ? (max_files_after_new - 1u) : 0u;
  const std::uint64_t max_total_bytes = static_cast<std::uint64_t>(max_total_mb) * 1024u * 1024u;
  std::size_t idx = 0u;
  while (idx < files.size()) {
    const std::size_t remain = files.size() - idx;
    const bool over_files = (max_files_after_new > 0u && remain > max_existing);
    const bool over_bytes = (max_total_bytes > 0u && total_bytes > max_total_bytes);
    if (!over_files && !over_bytes) {
      break;
    }
    fs::remove(files[idx].path, ec);
    total_bytes = (total_bytes >= files[idx].bytes) ? (total_bytes - files[idx].bytes) : 0u;
    ++idx;
  }
}

std::string make_auto_record_filepath(const std::string& dir_path) {
  const auto now = std::chrono::system_clock::now();
  const auto ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
#ifdef __unix__
  ::localtime_r(&tt, &tm_buf);
#else
  tm_buf = *std::localtime(&tt);
#endif
  const std::uint64_t seq = g_auto_rec_seq.fetch_add(1u, std::memory_order_relaxed) % 10000u;
  std::ostringstream oss;
  oss << "mapper_" << std::setw(4) << std::setfill('0') << (tm_buf.tm_year + 1900) << std::setw(2)
      << std::setfill('0') << (tm_buf.tm_mon + 1) << std::setw(2) << std::setfill('0')
      << tm_buf.tm_mday << "_" << std::setw(2) << std::setfill('0') << tm_buf.tm_hour
      << std::setw(2) << std::setfill('0') << tm_buf.tm_min << std::setw(2) << std::setfill('0')
      << tm_buf.tm_sec << "_" << std::setw(3) << std::setfill('0') << std::max<std::int64_t>(0, ms)
      << "_" << std::setw(4) << std::setfill('0') << seq << ".slocraw";
  return (std::filesystem::path(dir_path) / oss.str()).string();
}

}  // namespace

MapperPipeline::MapperPipeline(MapperPipelineConfig cfg)
    : cfg_(std::move(cfg)), core_(cfg_.core), loop_worker_(cfg_.loop_worker) {
  if (cfg_.blackbox.enabled) {
    BlackboxConfig bb_cfg = cfg_.blackbox;
    if (bb_cfg.role.empty() || bb_cfg.role == "localizer") {
      bb_cfg.role = "mapper";
    }
    blackbox_ = std::make_shared<BlackboxRecorder>(bb_cfg);
    std::ostringstream coss;
    coss << "{\"resolution\":" << cfg_.core.submap.resolution
         << ",\"submap_num_scans\":" << cfg_.core.submap_num_scans
         << ",\"use_imu\":" << (cfg_.core.use_imu ? "true" : "false")
         << ",\"enable_loop\":" << (cfg_.core.enable_loop_closure ? "true" : "false")
         << ",\"rapid_rot_guard\":" << cfg_.core.rapid_rot_write_guard_rad << "}";
    blackbox_->set_config_json(coss.str());
  }
  if (cfg_.auto_record.enabled && !cfg_.auto_record.output_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(cfg_.auto_record.output_dir, ec);
    if (!ec) {
      enforce_auto_record_quota(cfg_.auto_record.output_dir, cfg_.auto_record.max_files,
                                cfg_.auto_record.max_total_mb);
      const std::string rec_path = make_auto_record_filepath(cfg_.auto_record.output_dir);
      std::string rec_err;
      const std::size_t max_bytes = cfg_.auto_record.max_file_mb * 1024u * 1024u;
      const std::size_t max_rot =
          (cfg_.auto_record.max_files > 0u) ? cfg_.auto_record.max_files : 5u;
      (void)start_recording(rec_path, rec_err, max_bytes, max_rot,
                            cfg_.auto_record.compress_rotated);
    }
  }
  if (cfg_.enable_resource_governor) {
    const std::string& watch_dir = (cfg_.blackbox.enabled && !cfg_.blackbox.output_dir.empty())
                                       ? cfg_.blackbox.output_dir
                                       : cfg_.auto_record.output_dir;
    cfg_.governor.disk_watch_path =
        resolve_disk_watch_path(cfg_.governor.disk_watch_path, watch_dir);
    governor_ = std::make_unique<gov::ResourceGovernor>(cfg_.governor);
    wire_pipeline_governor(
        *governor_, FaultSource::kMapper, governor_shed_level_, latest_scan_stamp_s_, blackbox_,
        recorder_, [this](const FaultEvent& ev, bool trigger_bb) { emit_fault(ev, trigger_bb); });
    governor_->start();
  }
  if (!cfg_.control_socket_path.empty()) {
    std::string ipc_err;
    static_cast<void>(start_control_ipc(cfg_.control_socket_path, ipc_err));
  }
}

MapperPipeline::~MapperPipeline() {
  if (governor_) {
    governor_->stop();
  }
  stop_control_ipc();
  stop_async_map_worker();
  stop_recording();
  loop_worker_.invalidate();
  blackbox_.reset();
}

void MapperPipeline::push_odom(double stamp_s, const Pose2& odom_pose, double vx, double vy,
                               double wz) {
  if (recorder_.is_recording()) {
    recorder_.record_odom(stamp_s, odom_pose, vx, vy, wz);
  }
  bool has_imu = false;
  double imu_dy = 0.0;
  {
    std::lock_guard<std::mutex> lk(sensor_mtx_);
    odom_sync_.push(stamp_s, odom_pose, vx, vy, wz);
    odom_ever_received_ = true;
    if (blackbox_) {
      const auto gyro = gyro_history_.integrate(
          latest_scan_stamp_s_.load(std::memory_order_acquire), stamp_s, false);
      has_imu = gyro.dt > 0.0;
      imu_dy = gyro.yaw;
    }
  }
  if (blackbox_) {
    blackbox_->record_odom(stamp_s, odom_pose, imu_dy, has_imu, vx, vy, wz);
  }
}

bool MapperPipeline::push_imu_gyro(double stamp_s, double wz) {
  recorder_.record_imu(stamp_s, wz);
  if (!std::isfinite(stamp_s) || !std::isfinite(wz)) {
    emit_fault(make_fault(0.0, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kImuNonFinite, 0.0, 0.0, "non-finite IMU stamp or wz"));
    return false;
  }
  if (blackbox_) {
    blackbox_->record_imu(stamp_s, wz);
  }
  double dt = 0.0;
  bool dt_rejected = false;
  {
    std::lock_guard<std::mutex> lk(sensor_mtx_);
    dt_rejected = !gyro_history_.push(stamp_s, wz, cfg_.max_imu_dt_s, dt);
  }
  if (dt_rejected) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kImuDtRejected, dt, cfg_.max_imu_dt_s,
                          "IMU dt out of valid range"));
    return false;
  }
  return true;
}

int MapperPipeline::drain_and_apply_async_loops_locked() {
  const auto results = loop_worker_.drain_results();
  if (results.empty()) {
    return 0;
  }
  const int applied = core_.applyAsyncLoopResults(results);
  const std::uint32_t async_flags = core_.lastAsyncLoopFaultFlags();
  if (async_flags != MapFaultFlag::kNone) {
    const double stamp = (last_scan_stamp_s_ > -1e17) ? last_scan_stamp_s_ : 0.0;
    emit_map_fault_flags(stamp, async_flags, nullptr);
  }
  if (applied > 0 && has_last_scan_odom_) {
    map_to_odom_ = core_.currentPose() * last_scan_odom_.inverse();
  }
  return applied;
}

MapperUpdate MapperPipeline::process_scan(double stamp_s, const Scan& scan,
                                          const std::vector<double>& rel_times_s) {
  bool have_odom = false;
  bool found = false;
  bool stale = false;
  double age_s = 0.0;
  bool ever_odom = false;
  Pose2 odom_at_scan{};
  {
    std::lock_guard<std::mutex> lk(sensor_mtx_);
    ever_odom = odom_ever_received_;
    found = odom_sync_.lookup(stamp_s, odom_at_scan, cfg_.odom_timeout_s, stale, age_s);
    if (found) {
      have_odom = !stale;
    }
  }
  if (stale) {
    emit_fault(
        make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn, FaultCode::kOdomStale,
                   age_s, cfg_.odom_timeout_s, "mapper odom lookup stale"),
        true);
  } else if (!found && ever_odom) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kOdomUnavailable, 0.0, 0.0,
                          "mapper odom unavailable at scan stamp"));
  }
  return process_scan_with_odom(stamp_s, scan, have_odom, odom_at_scan, rel_times_s);
}

MapperUpdate MapperPipeline::process_scan_with_odom(double stamp_s, const Scan& scan,
                                                    bool have_odom, const Pose2& odom_at_scan,
                                                    const std::vector<double>& rel_times_s) {
  if (recorder_.is_recording()) {
    recorder_.record_scan(stamp_s, have_odom ? odom_at_scan : Pose2{}, scan, have_odom,
                          rel_times_s);
  }
  const ScopedThreadName scoped_name("smap_match");
  std::lock_guard<std::mutex> state_lk(state_mtx_);
  if (last_scan_stamp_s_ > -1e17) {
    if (stamp_s < last_scan_stamp_s_) {
      emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                            FaultCode::kTimestampRollback, stamp_s, last_scan_stamp_s_,
                            "mapper scan timestamp rolled back"));
    } else if (governor_) {
      governor_->report_scan_dt_ms((stamp_s - last_scan_stamp_s_) * 1000.0);
    }
  }
  const double previous_scan = last_scan_stamp_s_;
  last_scan_stamp_s_ = stamp_s;
  latest_scan_stamp_s_.store(stamp_s, std::memory_order_release);

  // 1. 消费上一批后台异步闭环结果
  const int async_applied = drain_and_apply_async_loops_locked();

  // 2. 在严格锁序 state_mtx_ -> sensor_mtx_ 下提取 IMU 增量及去畸变速度估计
  double imu_dyaw = 0.0;
  double imu_dt = 0.0;
  double vx = 0.0;
  double vy = 0.0;
  double wz = 0.0;
  bool have_twist = false;
  std::vector<ImuGyroSample> imu_window;
  {
    std::lock_guard<std::mutex> sensor_lk(sensor_mtx_);
    const auto delta = previous_scan > -1e17
                           ? gyro_history_.integrate(previous_scan, stamp_s, false)
                           : GyroHistory::Integral{};
    imu_dyaw = delta.yaw;
    imu_dt = delta.dt;
    if (!rel_times_s.empty() && rel_times_s.size() == scan.points.size()) {
      have_twist = odom_sync_.estimate_twist(stamp_s, vx, vy, wz);
      if (cfg_.core.use_imu && !core_.imuScaleAnomalyDetected()) {
        imu_window = gyro_history_.window(stamp_s);
        if (gyro_history_.rateAt(stamp_s, cfg_.max_imu_dt_s, wz)) {
          wz -= core_.gyroBias();
        }
      }
    }
  }
  if (imu_dt > 1e-6) {
    core_.onImuGyro(imu_dyaw / imu_dt, imu_dt);
  }

  // 3. 计算扫描间里程计增量；若 odom_sync_ 为空（纯 TF 路径），以相邻 TF 位姿差分补齐速度
  Pose2 odom_delta{};
  bool have_delta = false;
  if (have_odom) {
    if (has_last_scan_odom_) {
      odom_delta = last_scan_odom_.inverse() * odom_at_scan;
      have_delta = true;
      const double dt = stamp_s - last_scan_odom_stamp_s_;
      if (!have_twist && dt > 1e-4 && dt <= 1.0) {
        vx = odom_delta.x / dt;
        vy = odom_delta.y / dt;
        if (std::abs(wz) < 1e-9) {
          wz = odom_delta.theta / dt;
        }
      }
    }
    last_scan_odom_ = odom_at_scan;
    last_scan_odom_stamp_s_ = stamp_s;
    has_last_scan_odom_ = true;
  }

  Scan ct_deskewed;
  const bool used_ct =
      cfg_.core.use_continuous_time_frontend && !rel_times_s.empty() &&
      rel_times_s.size() == scan.points.size() &&
      core_.refineContinuousTimeScan(stamp_s, scan, rel_times_s, odom_delta, have_delta, vx, vy, wz,
                                     imu_window, ct_deskewed);
  const Scan active_scan =
      used_ct
          ? ct_deskewed
          : ((!rel_times_s.empty() && rel_times_s.size() == scan.points.size())
                 ? (!imu_window.empty() ? deskew_scan_with_imu(scan, rel_times_s, stamp_s, vx, vy,
                                                               wz, core_.gyroBias(), imu_window)
                                        : deskew_scan(scan, rel_times_s, vx, vy, wz))
                 : scan);

  const bool ct_attempted = cfg_.core.use_continuous_time_frontend && !rel_times_s.empty() &&
                            rel_times_s.size() == scan.points.size() && core_.numKeyframes() >= 2u;
  const ThreadCpuTimer match_cpu;
  MapperUpdate upd = core_.processScanWithDelta(stamp_s, active_scan, odom_delta, have_delta);
  last_match_cpu_ms_ = match_cpu.elapsed_ms();
  upd.new_loop_closures += async_applied;
  upd.total_loop_closures = static_cast<int>(core_.numLoopClosures());
  if (ct_attempted && !used_ct) {
    upd.fault_flags |= MapFaultFlag::kContinuousTimeFailed;
  }
  if (upd.fault_flags != MapFaultFlag::kNone) {
    emit_map_fault_flags(stamp_s, upd.fault_flags, &upd);
  }
  if (cfg_.match_failure_streak_trigger > 0 &&
      upd.consecutive_match_failures >= cfg_.match_failure_streak_trigger) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapMatchFailureStreak,
                          static_cast<double>(upd.consecutive_match_failures),
                          static_cast<double>(cfg_.match_failure_streak_trigger),
                          "mapper consecutive match failure streak"),
               true);
  }
  {
    const auto cstat = core_.onlineCalibStatus();
    if (cstat.alarm != last_calib_alarm_) {
      if (cstat.alarm == CalibAlarm::kOdomScaleDrift || cstat.alarm == CalibAlarm::kBoth) {
        emit_fault(
            make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError,
                       FaultCode::kCalibOdomScaleDrift, cstat.odom_linear_scale,
                       cstat.odom_angular_scale, "mapper online calib alarm: odom scale drift"),
            true);
      }
      if (cstat.alarm == CalibAlarm::kExtrinsicLoosened || cstat.alarm == CalibAlarm::kBoth) {
        emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError,
                              FaultCode::kCalibExtrinsicLoosened,
                              std::hypot(cstat.extrinsic_dx_m, cstat.extrinsic_dy_m),
                              cstat.extrinsic_dyaw_rad,
                              "mapper online calib alarm: lidar extrinsic loosened"),
                   true);
      }
      last_calib_alarm_ = cstat.alarm;
    }
    double yaw_deg_100m = 0.0;
    double yaw_sigma = 0.0;
    const bool yaw_alarm = core_.hasStraightYawBiasAlarm(&yaw_deg_100m, &yaw_sigma);
    if (yaw_alarm && !last_straight_yaw_alarm_) {
      emit_fault(
          make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                     FaultCode::kCalibOdomStraightYawBias, yaw_deg_100m,
                     cfg_.core.straight_yaw_bias_alarm_deg_per_100m,
                     "joint factor graph posterior alarm: wheel odom straight yaw bias (deg/100m)"),
          true);
    }
    last_straight_yaw_alarm_ = yaw_alarm;
  }
  {
    const std::uint64_t wd = loop_worker_.dropped_count();
    if (wd > last_worker_dropped_) {
      emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                            FaultCode::kMapLoopWorkerDropped,
                            static_cast<double>(wd - last_worker_dropped_), static_cast<double>(wd),
                            "async loop worker dropped job"));
      last_worker_dropped_ = wd;
    }
    const std::uint64_t rd = recorder_.dropped_records();
    if (rd > last_recorder_dropped_) {
      emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                            FaultCode::kRecorderDropped,
                            static_cast<double>(rd - last_recorder_dropped_),
                            static_cast<double>(rd), "slocds recorder queue full dropped records"));
      last_recorder_dropped_ = rd;
    }
    const std::uint64_t rw = recorder_.write_errors();
    if (rw > last_recorder_write_errors_) {
      emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError,
                            FaultCode::kRecorderWriteFailed,
                            static_cast<double>(rw - last_recorder_write_errors_),
                            static_cast<double>(rw), "slocds recorder write error"));
      last_recorder_write_errors_ = rw;
    }
  }
  if (blackbox_) {
    blackbox_->record_mapper_scan(stamp_s, active_scan, upd.pose, upd.match_accepted,
                                  upd.match_score, upd.match_inlier_ratio, upd.known_overlap_ratio,
                                  upd.consecutive_match_failures, upd.fault_flags,
                                  upd.map_write_allowed);
  }

  if (has_last_scan_odom_) {
    map_to_odom_ = core_.currentPose() * last_scan_odom_.inverse();
  }
  if (recorder_.is_recording()) {
    RecordedMapperResult mres{};
    mres.stamp_s = stamp_s;
    mres.pose = upd.pose;
    mres.map_to_odom = map_to_odom_;
    mres.match_score = static_cast<float>(upd.match_score);
    mres.match_inlier_ratio = static_cast<float>(upd.match_inlier_ratio);
    mres.known_overlap_ratio = static_cast<float>(upd.known_overlap_ratio);
    mres.match_cpu_ms = static_cast<float>(last_match_cpu_ms_);
    mres.gyro_bias = static_cast<float>(upd.gyro_bias);
    mres.keyframe_id = upd.keyframe_id;
    mres.num_keyframes = static_cast<std::uint32_t>(core_.numKeyframes());
    mres.num_finished_submaps = static_cast<std::uint32_t>(upd.num_finished_submaps);
    mres.num_loop_closures = static_cast<std::uint32_t>(upd.total_loop_closures);
    mres.new_loop_closures = static_cast<std::uint32_t>(upd.new_loop_closures);
    mres.consecutive_match_failures =
        static_cast<std::uint32_t>(std::max(0, upd.consecutive_match_failures));
    mres.fault_flags = upd.fault_flags;
    mres.keyframe_inserted = upd.keyframe_inserted;
    mres.match_accepted = upd.match_accepted;
    mres.map_write_allowed = upd.map_write_allowed;
    recorder_.record_mapper_result(mres);
    if (last_sys_stat_stamp_s_ < -1e17 || (stamp_s - last_sys_stat_stamp_s_) >= 1.0) {
      last_sys_stat_stamp_s_ = stamp_s;
      RecordedSysStat st{};
      st.stamp_s = stamp_s;
      st.rss_mb = read_process_rss_mb();
      st.match_cpu_ms = static_cast<float>(last_match_cpu_ms_);
      st.worker_cpu_ms = static_cast<float>(loop_worker_.last_cpu_ms());
      st.queue_depth = static_cast<std::uint32_t>(recorder_.queue_depth());
      st.recorder_dropped = recorder_.dropped_records();
      st.worker_dropped = loop_worker_.dropped_count();
      st.total_faults = total_faults();
      if (governor_) {
        populate_sys_stat_from_governor(governor_->last_status(), st);
      }
      recorder_.record_sys_stat(st);
    }
  }

  // 4. Submit a same-scan loop and its independent FIFO freezes together.
  // Otherwise a slow freeze can move the graph correction to a different scan.
  std::vector<PendingSubmapBuild> freezes;
  if (cfg_.core.async_loop_closure) {
    freezes = core_.takePendingSubmapBuilds();
  }
  if (upd.loop_check_due && upd.keyframe_id >= 0) {
    LoopJob job;
    const bool allow_global =
        upd.global_loop_check_due &&
        !(cfg_.enable_active_shedding && governor_shed_level_.load(std::memory_order_acquire) >= 2);
    if (core_.buildLoopJob(upd.keyframe_id, job, allow_global, true)) {
      loop_worker_.submit(std::move(job), std::move(freezes));
      return upd;
    }
  }
  for (auto& freeze : freezes) {
    loop_worker_.enqueue_submap_build(std::move(freeze));
  }

  return upd;
}

bool MapperPipeline::wait_async_idle(int timeout_ms) {
  const bool idle = loop_worker_.wait_idle(timeout_ms);
  std::lock_guard<std::mutex> lk(state_mtx_);
  const double stamp = (last_scan_stamp_s_ > -1e17) ? last_scan_stamp_s_ : 0.0;
  if (!idle) {
    emit_fault(make_fault(stamp, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapAsyncFinalizeTimeout, static_cast<double>(timeout_ms), 0.0,
                          "wait_async_idle timed out"),
               true);
  }
  (void)drain_and_apply_async_loops_locked();
  // 若在线阶段存在异步闭环任务被丢弃，在收尾阶段对末帧执行一次同步闭环补检
  if (cfg_.core.enable_loop_closure && loop_worker_.dropped_count() > 0u &&
      core_.numKeyframes() > 0u) {
    const int last_kf_id = core_.keyframeIdAt(core_.numKeyframes() - 1u);
    (void)core_.detectAndAddLoopClosures(last_kf_id, true);
  }
  if (core_.numLoopClosures() > 0u) {
    const PoseGraphStats stats = core_.optimizeGraph();
    if (!stats.converged) {
      emit_fault(make_fault(stamp, FaultSource::kMapper, FaultSeverity::kError,
                            FaultCode::kMapPoseGraphNotConverged, stats.initial_cost,
                            stats.final_cost, "pose graph did not converge during wait_async_idle"),
                 true);
    }
    if (has_last_scan_odom_) {
      map_to_odom_ = core_.currentPose() * last_scan_odom_.inverse();
    }
  } else {
    core_.finalizePendingFrozenSubmaps();
  }
  return idle;
}

bool MapperPipeline::finalize_and_keyframe_poses(std::vector<Pose2>& out_poses,
                                                 int wait_timeout_ms) {
  const bool idle = wait_async_idle(wait_timeout_ms);
  std::lock_guard<std::mutex> lk(state_mtx_);
  const std::size_t n = core_.numKeyframes();
  out_poses.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    out_poses[i] = core_.keyframePose(core_.keyframeIdAt(i));
  }
  return idle;
}

OccupancyGrid MapperPipeline::build_global_map() const {
  const std::uint64_t start_epoch = map_epoch_.load(std::memory_order_acquire);
  std::uint64_t cur_ver = 0;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    cur_ver = core_.mapVersion();
  }
  {
    std::lock_guard<std::mutex> clk(map_cache_mtx_);
    if (cur_ver != 0u && cached_map_version_ == cur_ver && !cached_global_map_.cells.empty()) {
      return cached_global_map_;
    }
  }

  GlobalMapSnapshot snap;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    snap = core_.captureGlobalMapSnapshot();
  }
  if (snap.slices.empty()) {
    return OccupancyGrid{};
  }

  const ThreadCpuTimer mapbuild_cpu;
  OccupancyGrid grid;
  {
    std::lock_guard<std::mutex> flk(frozen_map_cache_mtx_);
    bool cache_hit = false;
    grid = MapperCore::buildGlobalMapFromSnapshot(snap, &frozen_map_cache_, &cache_hit);
    if (cache_hit) {
      frozen_map_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
    } else {
      frozen_map_cache_misses_.fetch_add(1u, std::memory_order_relaxed);
    }
  }
  last_mapbuild_cpu_us_.store(
      static_cast<std::uint64_t>(std::max(0.0, mapbuild_cpu.elapsed_ms() * 1e3)),
      std::memory_order_release);
  if (map_epoch_.load(std::memory_order_acquire) == start_epoch) {
    std::lock_guard<std::mutex> clk(map_cache_mtx_);
    if (map_epoch_.load(std::memory_order_acquire) == start_epoch &&
        snap.version >= cached_map_version_) {
      cached_map_version_ = snap.version;
      cached_global_map_ = grid;
    }
  }
  return grid;
}

void MapperPipeline::stop_async_map_worker() {
  {
    std::lock_guard<std::mutex> lk(map_worker_mtx_);
    map_worker_stop_ = true;
  }
  map_worker_cv_.notify_all();
  if (map_worker_thread_.joinable()) {
    map_worker_thread_.join();
  }
  std::lock_guard<std::mutex> lk(map_worker_mtx_);
  map_worker_started_ = false;
  map_build_requested_ = false;
  map_build_in_flight_ = false;
}

void MapperPipeline::async_map_worker_loop() const {
  set_current_thread_name("smap_mapbuild");
  while (true) {
    {
      std::unique_lock<std::mutex> lk(map_worker_mtx_);
      map_worker_cv_.wait(lk, [this]() { return map_worker_stop_ || map_build_requested_; });
      if (map_worker_stop_) {
        break;
      }
      map_build_requested_ = false;
      map_build_in_flight_ = true;
    }

    (void)build_global_map();

    {
      std::lock_guard<std::mutex> lk(map_worker_mtx_);
      ++async_map_builds_;
      map_build_in_flight_ = false;
      if (!map_build_requested_) {
        map_worker_idle_cv_.notify_all();
      }
    }
  }
}

void MapperPipeline::request_async_global_map_build() const {
  std::uint64_t cur_ver = 0u;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    cur_ver = core_.mapVersion();
  }
  {
    std::lock_guard<std::mutex> clk(map_cache_mtx_);
    if (cur_ver != 0u && cached_map_version_ == cur_ver && !cached_global_map_.cells.empty()) {
      return;
    }
  }

  bool notify = false;
  {
    std::lock_guard<std::mutex> lk(map_worker_mtx_);
    if (map_worker_stop_) {
      return;
    }
    if (!map_worker_started_) {
      map_worker_started_ = true;
      map_worker_thread_ = std::thread(&MapperPipeline::async_map_worker_loop, this);
    }
    if (map_build_requested_) {
      ++async_map_coalesced_;
    } else {
      map_build_requested_ = true;
      notify = true;
    }
  }
  if (notify) {
    map_worker_cv_.notify_one();
  }
}

OccupancyGrid MapperPipeline::latest_global_map(std::uint64_t* version_out) const {
  std::lock_guard<std::mutex> clk(map_cache_mtx_);
  if (version_out != nullptr) {
    *version_out = cached_map_version_;
  }
  return cached_global_map_;
}

OccupancyGrid MapperPipeline::poll_async_global_map(std::uint64_t* version_out) const {
  request_async_global_map_build();
  return latest_global_map(version_out);
}

bool MapperPipeline::wait_async_map_build_idle(int timeout_ms) const {
  std::unique_lock<std::mutex> lk(map_worker_mtx_);
  if (!map_worker_started_) {
    return true;
  }
  return map_worker_idle_cv_.wait_for(
      lk, std::chrono::milliseconds(std::max(1, timeout_ms)),
      [this]() { return !map_build_requested_ && !map_build_in_flight_; });
}

OccupancyGrid MapperPipeline::build_roi_patch_map(double min_x, double max_x, double min_y,
                                                  double max_y, double resolution_m,
                                                  double margin_m) const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_.buildRoiPatchMap(min_x, max_x, min_y, max_y, resolution_m, margin_m);
}

bool MapperPipeline::save_roi_patch_map(const std::string& base_path, double min_x, double max_x,
                                        double min_y, double max_y, double resolution_m,
                                        std::string& err, double margin_m) {
  std::lock_guard<std::mutex> lk(state_mtx_);
  const bool ok =
      core_.saveRoiPatchMapYaml(base_path, min_x, max_x, min_y, max_y, resolution_m, err, margin_m);
  if (!ok) {
    const double stamp = (last_scan_stamp_s_ > -1e17) ? last_scan_stamp_s_ : 0.0;
    emit_fault(make_fault(stamp, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapSaveRoiPatchFailed, resolution_m, 0.0, err));
  }
  return ok;
}

bool MapperPipeline::finalize_and_save_map(const std::string& base_path, std::string& err,
                                           int wait_timeout_ms, bool* async_idle_out,
                                           bool force_auto_align) {
  const bool idle = loop_worker_.wait_idle(wait_timeout_ms);
  if (async_idle_out != nullptr) {
    *async_idle_out = idle;
  }
  std::lock_guard<std::mutex> lk(state_mtx_);
  (void)drain_and_apply_async_loops_locked();
  const double stamp = (last_scan_stamp_s_ > -1e17) ? last_scan_stamp_s_ : 0.0;
  if (!idle) {
    err = "MapperPipeline::finalize_and_save_map: timed out waiting for pending async loop work";
    emit_fault(
        make_fault(stamp, FaultSource::kMapper, FaultSeverity::kError, FaultCode::kMapSaveMapFailed,
                   static_cast<double>(wait_timeout_ms), 0.0, err),
        true);
    return false;
  }
  const bool ok = core_.saveMapYaml(base_path, err, force_auto_align);
  if (!ok) {
    emit_fault(make_fault(stamp, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapSaveMapFailed, 0.0, 0.0, err),
               true);
  }
  if (ok && has_last_scan_odom_) {
    map_to_odom_ = core_.currentPose() * last_scan_odom_.inverse();
  }
  return ok;
}

bool MapperPipeline::save_bundle(const std::string& base_path, OccupancyGrid& grid,
                                 Pose2& pose, bool finalizing, std::string& err) {
  if (!loop_worker_.wait_idle(10000)) {
    err = "timed out waiting for loop closures";
    return false;
  }
  std::lock_guard<std::mutex> lk(state_mtx_);
  (void)drain_and_apply_async_loops_locked();
  // Avoid changing the live map frame during a manual checkpoint.
  if (finalizing && cfg_.core.enable_map_auto_align) {
    core_.optimizeGraph();
    (void)core_.alignToDominantWallAxis();
  }
  // saveSession performs the last graph optimization. Render that exact state.
  const bool saved = core_.saveSession(base_path + ".ssmap", err);
  pose = core_.currentPose();
  if (has_last_scan_odom_) {
    map_to_odom_ = pose * last_scan_odom_.inverse();
  }
  if (!saved) {
    return false;
  }
  grid = core_.buildGlobalMap(cfg_.core.final_map_reproject);
  // With very few keyframes the replay hit probability can be below the
  // occupancy threshold. Never freeze a wall-free grid into the localizer.
  const auto has_walls = [&grid] {
    return std::any_of(grid.cells.begin(), grid.cells.end(), [](int8_t v) { return v > 65; });
  };
  if (cfg_.core.final_map_reproject && !has_walls()) {
    grid = core_.buildGlobalMap(false);
  }
  if (!has_walls()) {
    err = "no occupied cells in map, collect more scans before saving";
    return false;
  }
  return save_map_yaml(grid, base_path, err);
}

bool MapperPipeline::save_session(const std::string& ssmap_path, std::string& err,
                                  int wait_timeout_ms, bool* async_idle_out) {
  const bool idle = loop_worker_.wait_idle(wait_timeout_ms);
  if (async_idle_out != nullptr) {
    *async_idle_out = idle;
  }
  std::lock_guard<std::mutex> lk(state_mtx_);
  (void)drain_and_apply_async_loops_locked();
  const double stamp = (last_scan_stamp_s_ > -1e17) ? last_scan_stamp_s_ : 0.0;
  if (!idle) {
    err = "MapperPipeline::save_session: timed out waiting for pending async loop work";
    emit_fault(make_fault(stamp, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapSaveSessionFailed, static_cast<double>(wait_timeout_ms),
                          0.0, err),
               true);
    return false;
  }
  if (core_.numLoopClosures() > 0u) {
    const PoseGraphStats stats = core_.optimizeGraph();
    if (!stats.converged) {
      emit_fault(make_fault(stamp, FaultSource::kMapper, FaultSeverity::kError,
                            FaultCode::kMapPoseGraphNotConverged, stats.initial_cost,
                            stats.final_cost, "pose graph did not converge during save_session"),
                 true);
    }
    if (has_last_scan_odom_) {
      map_to_odom_ = core_.currentPose() * last_scan_odom_.inverse();
    }
  }
  const bool ok = core_.saveSession(ssmap_path, err);
  if (!ok) {
    emit_fault(make_fault(stamp, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapSaveSessionFailed, 0.0, 0.0, err),
               true);
  }
  return ok;
}

bool MapperPipeline::load_session(const std::string& ssmap_path, std::string& err,
                                  const Pose2& resume_pose_hint, bool has_resume_hint) {
  std::lock_guard<std::mutex> state_lk(state_mtx_);
  // loadSession 只在完整读取并校验成功后替换核心。失败时保留当前会话与在途任务。
  if (!core_.loadSession(ssmap_path, err, resume_pose_hint, has_resume_hint)) {
    emit_fault(make_fault(0.0, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapLoadSessionFailed, 0.0, 0.0, err),
               true);
    return false;
  }
  reset_session_state_locked();
  return true;
}

void MapperPipeline::reset() {
  std::lock_guard<std::mutex> state_lk(state_mtx_);
  core_.reset();
  reset_session_state_locked();
}

void MapperPipeline::reset_session_state_locked() {
  loop_worker_.invalidate();
  {
    std::lock_guard<std::mutex> sensor_lk(sensor_mtx_);
    odom_sync_.clear();
    odom_ever_received_ = false;
    gyro_history_ = GyroHistory{};
  }
  last_scan_stamp_s_ = -1e18;
  last_sys_stat_stamp_s_ = -1e18;
  latest_scan_stamp_s_.store(0.0, std::memory_order_release);
  last_calib_alarm_ = CalibAlarm::kNone;
  last_straight_yaw_alarm_ = false;
  has_last_scan_odom_ = false;
  last_scan_odom_stamp_s_ = 0.0;
  last_scan_odom_ = Pose2{};
  map_to_odom_ = core_.currentPose();
  last_match_cpu_ms_ = 0.0;
  last_mapbuild_cpu_us_.store(0u, std::memory_order_release);
  map_epoch_.fetch_add(1u, std::memory_order_acq_rel);
  {
    std::lock_guard<std::mutex> clk(map_cache_mtx_);
    cached_map_version_ = 0u;
    cached_global_map_ = OccupancyGrid{};
  }
  {
    std::lock_guard<std::mutex> flk(frozen_map_cache_mtx_);
    frozen_map_cache_.clear();
  }
}

Pose2 MapperPipeline::pose() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_.currentPose();
}

Pose2 MapperPipeline::map_to_odom() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return map_to_odom_;
}

double MapperPipeline::gyro_bias() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_.gyroBias();
}

MapperPipelineDiagnostics MapperPipeline::diagnostics() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  MapperPipelineDiagnostics d;
  d.pose = core_.currentPose();
  d.map_to_odom = map_to_odom_;
  d.gyro_bias = core_.gyroBias();
  d.num_keyframes = core_.numKeyframes();
  d.num_finished_submaps = core_.numFinishedSubmaps();
  d.num_loop_closures = core_.numLoopClosures();
  d.num_global_loop_closures = core_.numGlobalLoopClosures();
  d.worker_busy = loop_worker_.is_busy();
  d.worker_completed = loop_worker_.completed_count();
  d.worker_dropped = loop_worker_.dropped_count();
  d.worker_found = loop_worker_.found_count();
  d.worker_global_found = loop_worker_.global_found_count();
  d.match_cpu_ms = last_match_cpu_ms_;
  d.loop_cpu_ms = loop_worker_.last_cpu_ms();
  d.mapbuild_cpu_ms =
      static_cast<double>(last_mapbuild_cpu_us_.load(std::memory_order_acquire)) * 1e-3;
  {
    std::lock_guard<std::mutex> mlk(map_worker_mtx_);
    d.async_map_builds = async_map_builds_;
    d.async_map_coalesced = async_map_coalesced_;
  }
  // 无锁读取缓存命中计数，避免 diagnostics() 在后台拼图持有 frozen_map_cache_mtx_ 时阻塞主线程
  d.frozen_map_cache_hits = frozen_map_cache_hits_.load(std::memory_order_acquire);
  d.frozen_map_cache_misses = frozen_map_cache_misses_.load(std::memory_order_acquire);
  d.ieskf_direct_frames = core_.ieskfDirectFrames();
  d.ieskf_fallback_frames = core_.ieskfFallbackFrames();
  const auto sm_diag = core_.localSmootherDiagnostics();
  d.local_smoother_solves = sm_diag.total_solves;
  d.local_smoother_accepted = sm_diag.accepted_solves;
  d.num_pruned_submaps = core_.numPrunedSubmaps();
  d.online_calib = core_.onlineCalibStatus();
  d.ct_time_offset_s = core_.continuousTimeOffsetS();
  d.intensity_diag = core_.intensityDiagnostics();
  d.blackbox_dumps = blackbox_ ? blackbox_->dump_count() : 0u;
  d.total_faults = total_faults();
  d.governor_enabled = (governor_ != nullptr);
  if (governor_) {
    d.governor_status = governor_->last_status();
  }
  return d;
}

bool MapperPipeline::start_control_ipc(const std::string& socket_path, std::string& err) {
  return control_ipc_.start(
      socket_path, [this](const std::string& req) { return handle_control_json(req); }, err);
}

void MapperPipeline::stop_control_ipc() {
  control_ipc_.stop();
}

bool MapperPipeline::start_recording(const std::string& out_path, std::string& err,
                                     std::size_t max_file_bytes, std::size_t max_rotated_files,
                                     bool compress_rotated) {
  if (!recorder_.start(out_path, err, max_file_bytes, max_rotated_files, compress_rotated)) {
    return false;
  }
  recorder_.record_meta("role", "mapper");
  recorder_.record_meta("format", "SLOCRAW1");
  recorder_.record_meta("resolution_m", std::to_string(cfg_.core.submap.resolution));
  recorder_.record_meta("scan_voxel_size_m", std::to_string(cfg_.core.scan_voxel_size_m));
  recorder_.record_meta("final_map_reproject", cfg_.core.final_map_reproject ? "true" : "false");
  recorder_.record_meta("enable_loop_closure", cfg_.core.enable_loop_closure ? "true" : "false");
  recorder_.record_meta("async_loop_closure", cfg_.core.async_loop_closure ? "true" : "false");
  return true;
}

void MapperPipeline::stop_recording() {
  recorder_.stop();
}

void MapperPipeline::record_meta(const std::string& key, const std::string& value) {
  recorder_.record_meta(key, value);
}

void MapperPipeline::report_external_fault(const FaultEvent& ev, bool trigger_blackbox_bundle) {
  emit_fault(ev, trigger_blackbox_bundle);
}

std::string MapperPipeline::handle_control_json(const std::string& req_json) {
  std::string cmd;
  if (!json_get_string(req_json, "cmd", cmd)) {
    return "{\"ok\":false,\"error\":\"missing cmd\"}";
  }
  if (cmd == "status") {
    const auto d = diagnostics();
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5) << "{\"ok\":true"
        << ",\"version\":\"" << json_escape(version_string()) << "\""
        << ",\"branch\":\"" << json_escape(git_branch_string()) << "\""
        << ",\"commit\":\"" << json_escape(git_commit_string()) << "\""
        << ",\"pose\":[" << d.pose.x << "," << d.pose.y << "," << d.pose.theta << "]"
        << ",\"num_keyframes\":" << d.num_keyframes
        << ",\"num_finished_submaps\":" << d.num_finished_submaps
        << ",\"num_loop_closures\":" << d.num_loop_closures
        << ",\"num_global_loop_closures\":" << d.num_global_loop_closures
        << ",\"worker_dropped\":" << d.worker_dropped << ",\"match_cpu_ms\":" << d.match_cpu_ms
        << ",\"loop_cpu_ms\":" << d.loop_cpu_ms << ",\"ct_time_offset_s\":" << d.ct_time_offset_s
        << ",\"intensity_diag\":{"
        << "\"frontend_eval_frames\":" << d.intensity_diag.frontend_eval_frames
        << ",\"frontend_accepted_frames\":" << d.intensity_diag.frontend_accepted_frames
        << ",\"frontend_multipeak_abstains\":" << d.intensity_diag.frontend_multipeak_abstains
        << ",\"frontend_total_ms\":" << d.intensity_diag.frontend_total_ms
        << ",\"loop_hints_evaluated\":" << d.intensity_diag.loop_hints_evaluated
        << ",\"loop_hints_blocked_by_obs\":" << d.intensity_diag.loop_hints_blocked_by_obs
        << ",\"loop_hints_accepted\":" << d.intensity_diag.loop_hints_accepted
        << ",\"loop_retrieval_total_ms\":" << d.intensity_diag.loop_retrieval_total_ms << "}"
        << ",\"blackbox_dumps\":" << d.blackbox_dumps << ",\"total_faults\":" << d.total_faults;
    append_governor_status_json(oss, d.governor_enabled, d.governor_status,
                                cfg_.enable_active_shedding);
    oss << ",\"recording\":" << (recorder_.is_recording() ? "true" : "false")
        << ",\"recorded_scans\":" << recorder_.recorded_scans()
        << ",\"recorded_results\":" << recorder_.recorded_results()
        << ",\"recorded_faults\":" << recorder_.recorded_faults()
        << ",\"recorder_dropped\":" << recorder_.dropped_records() << "}";
    return oss.str();
  }
  if (cmd == "export_patch") {
    double min_x = 0.0, max_x = 0.0, min_y = 0.0, max_y = 0.0;
    double res = 0.02, margin = 1.0;
    std::string out_base;
    json_get_double(req_json, "res", res);
    json_get_double(req_json, "margin", margin);
    if (!json_get_double(req_json, "min_x", min_x) || !json_get_double(req_json, "max_x", max_x) ||
        !json_get_double(req_json, "min_y", min_y) || !json_get_double(req_json, "max_y", max_y) ||
        !json_get_string(req_json, "out", out_base)) {
      return "{\"ok\":false,\"error\":\"missing roi bounds or out\"}";
    }
    std::string err;
    if (!save_roi_patch_map(out_base, min_x, max_x, min_y, max_y, res, err, margin)) {
      return "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
    }
    return "{\"ok\":true}";
  }
  if (cmd == "save_map") {
    std::string out_base;
    if (!json_get_string(req_json, "out", out_base)) {
      return "{\"ok\":false,\"error\":\"missing out\"}";
    }
    bool auto_align = false;
    (void)json_get_bool(req_json, "auto_align", auto_align);
    std::string err;
    if (!finalize_and_save_map(out_base, err, 5000, nullptr, auto_align)) {
      return "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
    }
    return std::string("{\"ok\":true,\"auto_align\":") + (auto_align ? "true}" : "false}");
  }
  if (cmd == "save_session") {
    std::string out_path;
    if (!json_get_string(req_json, "out", out_path)) {
      return "{\"ok\":false,\"error\":\"missing out\"}";
    }
    std::string err;
    if (!save_session(out_path, err)) {
      return "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
    }
    return "{\"ok\":true}";
  }
  if (cmd == "record_start") {
    std::string out_path;
    if (!json_get_string(req_json, "out", out_path)) {
      return "{\"ok\":false,\"error\":\"missing out\"}";
    }
    double max_mb = 0.0;
    int max_files = 5;
    json_get_double(req_json, "max_mb", max_mb);
    json_get_int(req_json, "max_files", max_files);
    const std::size_t max_bytes =
        (max_mb > 0.0) ? static_cast<std::size_t>(max_mb * 1024.0 * 1024.0) : 0u;
    std::string err;
    if (!start_recording(out_path, err, max_bytes,
                         static_cast<std::size_t>(std::max(1, max_files)))) {
      return "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
    }
    return "{\"ok\":true}";
  }
  if (cmd == "record_stop") {
    stop_recording();
    return "{\"ok\":true}";
  }
  if (cmd == "faults") {
    return format_faults_json();
  }
  if (cmd == "sys_procs") {
    return format_sys_procs_json(governor_.get(), req_json);
  }
  if (cmd == "blackbox_trigger") {
    std::string detail;
    json_get_string(req_json, "detail", detail);
    trigger_blackbox(BlackboxTrigger::kExternalRequest, detail);
    return "{\"ok\":true}";
  }
  return "{\"ok\":false,\"error\":\"unknown cmd: " + json_escape(cmd) + "\"}";
}

void MapperPipeline::trigger_blackbox(BlackboxTrigger reason, const std::string& detail) {
  double stamp_s = 0.0;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    stamp_s = (last_scan_stamp_s_ > -1e17) ? last_scan_stamp_s_ : 0.0;
  }
  if (!detail.empty()) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kInfo,
                          FaultCode::kManualBlackboxTrigger, 0.0, 0.0, detail),
               false);
  }
  if (blackbox_) {
    blackbox_->trigger(stamp_s, reason);
  }
}

void MapperPipeline::flush_blackbox(bool force_finalize) {
  if (blackbox_) {
    blackbox_->flush_and_wait(force_finalize);
  }
}

std::vector<FaultEvent> MapperPipeline::recent_faults(std::size_t max_count) const {
  std::lock_guard<std::mutex> flk(fault_mtx_);
  std::vector<FaultEvent> out;
  if (recent_faults_.empty() || max_count == 0u) {
    return out;
  }
  const std::size_t n = std::min(max_count, recent_faults_.size());
  out.assign(recent_faults_.end() - static_cast<std::ptrdiff_t>(n), recent_faults_.end());
  return out;
}

std::uint64_t MapperPipeline::total_faults() const {
  std::lock_guard<std::mutex> flk(fault_mtx_);
  return total_faults_;
}

void MapperPipeline::emit_fault(const FaultEvent& ev, bool trigger_blackbox_bundle,
                                BlackboxTrigger trig) {
  if (ev.code == FaultCode::kNone) {
    return;
  }
  {
    std::lock_guard<std::mutex> flk(fault_mtx_);
    ++total_faults_;
    recent_faults_.push_back(ev);
    while (recent_faults_.size() > 256u) {
      recent_faults_.pop_front();
    }
  }
  if (recorder_.is_recording()) {
    recorder_.record_fault(ev);
  }
  if (blackbox_) {
    blackbox_->record_fault(ev, trigger_blackbox_bundle, trig);
  }
}

void MapperPipeline::emit_map_fault_flags(double stamp_s, std::uint32_t flags,
                                          const MapperUpdate* upd) {
  const double score = (upd != nullptr) ? upd->match_score : 0.0;
  const double inlier = (upd != nullptr) ? upd->match_inlier_ratio : 0.0;
  const double overlap = (upd != nullptr) ? upd->known_overlap_ratio : 0.0;
  if ((flags & MapFaultFlag::kEmptyScan) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kEmptyOrInvalidScan, 0.0, 0.0, "empty preprocessed scan"),
               true);
  }
  if ((flags & MapFaultFlag::kMatchFailed) != 0u) {
    emit_fault(
        make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError, FaultCode::kMapMatchFailed,
                   score, inlier, "frontend scan-to-submap match failed"),
        false);
  }
  if ((flags & MapFaultFlag::kLowScore) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kMapMatchLowScore, score, cfg_.core.min_match_score,
                          "frontend match score below min_match_score"),
               false);
  }
  if ((flags & MapFaultFlag::kLowInlier) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kMapMatchLowInlier, inlier, cfg_.core.min_match_inlier_ratio,
                          "frontend match inlier ratio below gate"),
               false);
  }
  if ((flags & MapFaultFlag::kLowOverlap) != 0u) {
    emit_fault(
        make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                   FaultCode::kMapMatchLowOverlap, overlap, cfg_.core.min_write_overlap_ratio,
                   "known overlap ratio below min_write_overlap_ratio"),
        false);
  }
  if ((flags & MapFaultFlag::kAnomalousRotJump) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kMapAnomalousRotJump, score, inlier,
                          "anomalous odom rotation jump (>0.60 rad)"),
               true);
  }
  if ((flags & MapFaultFlag::kRapidTurnWriteGuard) != 0u) {
    emit_fault(
        make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                   FaultCode::kMapRapidTurnWriteGuard, inlier, cfg_.core.rapid_rot_min_inlier,
                   "no-IMU rapid turn write guard blocked submap write"),
        true);
  }
  if ((flags & MapFaultFlag::kWriteBlocked) != 0u) {
    emit_fault(
        make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn, FaultCode::kMapWriteBlocked,
                   score, overlap, "submap write blocked by gate"),
        false);
  }
  if ((flags & MapFaultFlag::kPriorFusionSolveFailed) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapPriorFusionSolveFailed, score, inlier,
                          "anisotropic prior fusion LDLT solve failed"),
               true);
  }
  if ((flags & MapFaultFlag::kGyroBiasSaturated) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kGyroBiasSaturated, core_.gyroBias(), cfg_.core.max_gyro_bias,
                          "mapper gyro bias hit clamp limit"),
               false);
  }
  if ((flags & MapFaultFlag::kIntensityMultipeakAbstain) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kInfo,
                          FaultCode::kMapIntensityMultipeakAbstain, score, inlier,
                          "intensity frontend multipeak/wall-disagree abstain"),
               false);
  }
  if ((flags & MapFaultFlag::kIntensityLoopBlockedByObs) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kMapIntensityLoopBlockedByObs, 0.0, 0.0,
                          "intensity loop hint blocked by geometry observability gate"),
               false);
  }
  if ((flags & MapFaultFlag::kLocalLoopPcmRejected) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kMapLocalLoopPcmRejected, 0.0, 0.0,
                          "local loop edge rejected/pending by PCM consistency check"),
               true);
  }
  if ((flags & MapFaultFlag::kGlobalLoopConsistencyRejected) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kMapGlobalLoopConsistencyRejected, 0.0, 0.0,
                          "global loop edge rejected/pending by multi-frame consistency check"),
               true);
  }
  if ((flags & MapFaultFlag::kPoseGraphNotConverged) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapPoseGraphNotConverged, 0.0, 0.0,
                          "pose graph LM optimization did not converge"),
               true);
  }
  if ((flags & MapFaultFlag::kContinuousTimeFailed) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                          FaultCode::kMapContinuousTimeFailed, score, inlier,
                          "continuous-time B-Spline deskew failed, fell back"),
               false);
  }
  if ((flags & MapFaultFlag::kImuScaleAnomaly) != 0u) {
    emit_fault(make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kError,
                          FaultCode::kMapImuScaleAnomaly, core_.lastImuScaleRatio(), 1.0,
                          "IMU gyro scale anomaly detected; disabled IMU yaw fusion for session"),
               true);
  }
}

std::string MapperPipeline::format_faults_json() const {
  std::lock_guard<std::mutex> lk(fault_mtx_);
  return format_faults_json_str(recent_faults_, total_faults_);
}

}  // namespace sloc
