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
// MapperPipeline —— 零 ROS 依赖的线程安全端到端 2D SLAM 建图编排外观类
//
// 与 LocalizerPipeline 对称设计：
//   · 严格双锁序（state_mtx_ -> sensor_mtx_），支持 odom/imu/scan/诊断多线程并发；
//   · 复用 OdomSyncBuffer 实现时间戳对齐插值与常速度扫描去畸变；
//   · 集成 AsyncLoopWorker 后台异步闭环线程，建图前端零阻塞；
//   · 透传 IMU 陀螺航向融合与在线零偏估计 b_g，抗重度轮式旋转打滑；
//   · 一键收尾等待后台闭环完成、全局 PGO 并导出标准 YAML + PGM。
// ============================================================================
#include <atomic>
#include <deque>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

#include <memory>

#include "scan_slam/common/control_ipc.hpp"
#include "scan_slam/common/fault_event.hpp"
#include "scan_slam/common/gyro_history.hpp"
#include "scan_slam/common/odom_sync_buffer.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/common/slocds_recorder.hpp"
#include "scan_slam/governor/governor.hpp"
#include "scan_slam/common/blackbox_recorder.hpp"
#include "scan_slam/mapper/async_loop_worker.hpp"
#include "scan_slam/mapper/mapper_core.hpp"

namespace sloc
{

struct MapperAutoRecordConfig
{
  bool enabled{true};  // 建图默认开启 SLOCRAW1 无损自动录制（可置 false 关闭）
  std::string output_dir{"/tmp/scan_mapper_recordings"};
  std::size_t max_files{5u};      // 目录内最多保留最近 N 个数据包（0=不限制）
  std::size_t max_file_mb{0u};    // 单文件轮转上限 (MB, 0=建图期不按大小切分)
  std::size_t max_total_mb{512u};  // 目录总容量上限 (MB, 0=不限制)
  bool compress_rotated{true};    // 轮转旧分片自动后台 gzip 压缩（需 ZLIB）
};

struct MapperPipelineConfig
{
  MapperConfig core{};
  LoopWorkerConfig loop_worker{};
  double odom_timeout_s{1.0};
  double max_imu_dt_s{0.5};
  // 可选本机 UDS 旁路控制面路径（默认空关闭零开销；如 /tmp/scan_slam_mapper.sock）
  std::string control_socket_path{};
  // 建图黑匣子配置（默认关闭，开启后记录建图全链路错误事件与前后激光/里程计事故包）
  BlackboxConfig blackbox{[]() {
      BlackboxConfig bb;
      bb.enabled = false;
      bb.role = "mapper";
      bb.output_dir = "/tmp/scan_mapper_blackbox";
      return bb;
    }()};
  int match_failure_streak_trigger{3};
  // 基础资源治理组件（默认开启，可置 false 关闭）
  bool enable_resource_governor{true};
  bool enable_active_shedding{true};
  gov::GovernorConfig governor{};
  // 建图数据自动录制配置（默认开启，保留最近 5 个数据包）
  MapperAutoRecordConfig auto_record{};
};

struct MapperPipelineDiagnostics
{
  Pose2 pose{};
  Pose2 map_to_odom{};
  double gyro_bias{0.0};
  std::size_t num_keyframes{0};
  std::size_t num_finished_submaps{0};
  std::size_t num_loop_closures{0};
  std::size_t num_global_loop_closures{0};
  bool worker_busy{false};
  std::uint64_t worker_completed{0};
  std::uint64_t worker_dropped{0};
  std::uint64_t worker_found{0};
  std::uint64_t worker_global_found{0};
  double match_cpu_ms{0.0};
  double loop_cpu_ms{0.0};
  double mapbuild_cpu_ms{0.0};
  std::uint64_t async_map_builds{0};
  std::uint64_t async_map_coalesced{0};
  std::uint64_t frozen_map_cache_hits{0};
  std::uint64_t frozen_map_cache_misses{0};
  std::uint64_t ieskf_direct_frames{0};
  std::uint64_t ieskf_fallback_frames{0};
  std::uint64_t local_smoother_solves{0};
  std::uint64_t local_smoother_accepted{0};
  std::size_t num_pruned_submaps{0};
  OnlineCalibStatus online_calib{};
  double ct_time_offset_s{0.0};
  IntensityDiagnostics intensity_diag{};
  std::size_t blackbox_dumps{0};
  std::uint64_t total_faults{0};
  bool governor_enabled{false};
  gov::GovernorStatus governor_status{};
};

class MapperPipeline
{
public:
  explicit MapperPipeline(MapperPipelineConfig cfg = {});
  ~MapperPipeline();

  MapperPipeline(const MapperPipeline &) = delete;
  MapperPipeline & operator=(const MapperPipeline &) = delete;

  // 多线程安全传感器输入
  void push_odom(
    double stamp_s, const Pose2 & odom_pose,
    double vx = 0.0, double vy = 0.0, double wz = 0.0);

  bool push_imu_gyro(double stamp_s, double wz);

  // 处理一帧激光扫描（自动拉取异步闭环结果、插值 odom、去畸变并提交新闭环任务）
  MapperUpdate process_scan(
    double stamp_s,
    const Scan & scan,
    const std::vector<double> & rel_times_s = {});

  // 显式传入扫描时刻的 odom 位姿（供已有 TF2 精确查询的 ROS 2 节点调用，支持统一去畸变）
  MapperUpdate process_scan_with_odom(
    double stamp_s,
    const Scan & scan,
    bool have_odom,
    const Pose2 & odom_at_scan,
    const std::vector<double> & rel_times_s = {});

  // 等待后台闭环线程空闲并消费全部已发现的闭环边
  bool wait_async_idle(int timeout_ms = 5000);
  bool finalize_and_keyframe_poses(
    std::vector<Pose2> & out_poses,
    int wait_timeout_ms = 10000);

  // 线程安全导出当前全局地图（不阻塞或丢弃状态）
  OccupancyGrid build_global_map() const;

  // 非阻塞触发后台 Latest-Only 全图拼接（合并过时发布请求，绝不阻塞扫描线程）
  void request_async_global_map_build() const;
  // 非阻塞读取最近一次已完成的全局地图缓存（O(1) 返回）
  OccupancyGrid latest_global_map(std::uint64_t * version_out = nullptr) const;
  // 触发后台按需更新并立即返回最新可用缓存地图
  OccupancyGrid poll_async_global_map(std::uint64_t * version_out = nullptr) const;
  // 等待后台异步拼图空闲（用于测试与优雅退出）
  bool wait_async_map_build_idle(int timeout_ms = 5000) const;

  // 等待异步闭环完成、执行全局位姿图优化并保存 YAML + PGM
  // 在指定 ROI 框内导出局部高精度补丁图（如 2cm，供对接区定位复用）
  OccupancyGrid build_roi_patch_map(
    double min_x, double max_x, double min_y, double max_y,
    double resolution_m = 0.02, double margin_m = 1.0) const;
  bool save_roi_patch_map(
    const std::string & base_path,
    double min_x, double max_x, double min_y, double max_y,
    double resolution_m, std::string & err, double margin_m = 1.0);

  bool finalize_and_save_map(
    const std::string & base_path, std::string & err,
    int wait_timeout_ms = 5000, bool * async_idle_out = nullptr,
    bool force_auto_align = false);

  // 从同一次图优化导出 .ssmap、地图和位姿。调用者应使用独立临时目录，成功后再发布。
  bool save_bundle(const std::string & base_path, OccupancyGrid & grid, Pose2 & pose,
                   bool finalizing, std::string & err);

  // 线程安全保存/加载二进制 .ssmap 会话（支持多会话续建与局部更新）
  bool save_session(
    const std::string & ssmap_path, std::string & err,
    int wait_timeout_ms = 5000, bool * async_idle_out = nullptr);

  bool load_session(
    const std::string & ssmap_path,
    std::string & err,
    const Pose2 & resume_pose_hint = Pose2{},
    bool has_resume_hint = false);

  // 重置建图会话并使在途异步闭环任务失效
  void reset();

  Pose2 pose() const;
  Pose2 map_to_odom() const;
  double gyro_bias() const;
  OnlineCalibStatus online_calib_status() const;
  MapperPipelineDiagnostics diagnostics() const;
  bool start_control_ipc(const std::string & socket_path, std::string & err);
  void stop_control_ipc();
  bool start_recording(
    const std::string & out_path, std::string & err,
    std::size_t max_file_bytes = 0u, std::size_t max_rotated_files = 5u,
    bool compress_rotated = false);
  void stop_recording();
  bool is_recording() const {return recorder_.is_recording();}
  std::string recording_path() const {return recorder_.output_path();}
  void record_meta(const std::string & key, const std::string & value);
  void report_external_fault(
    const FaultEvent & ev, bool trigger_blackbox_bundle = false);
  void trigger_blackbox(
    BlackboxTrigger reason = BlackboxTrigger::kExternalRequest,
    const std::string & detail = "");
  void flush_blackbox(bool force_finalize = false);
  std::vector<FaultEvent> recent_faults(std::size_t max_count = 64u) const;
  std::uint64_t total_faults() const;
  int active_shed_level() const {return governor_shed_level_.load(std::memory_order_acquire);}
  void set_active_shed_level_for_test(int level) {
    governor_shed_level_.store(level, std::memory_order_release);
  }

private:
  friend struct MapperPipelineTestAccess;

  int drain_and_apply_async_loops_locked();
  void reset_session_state_locked();
  std::string handle_control_json(const std::string & req_json);

  MapperPipelineConfig cfg_{};
  // 严格锁序：state_mtx_ -> sensor_mtx_
  mutable std::mutex state_mtx_;
  mutable std::mutex sensor_mtx_;

  OdomSyncBuffer odom_sync_{200};
  GyroHistory gyro_history_;

  bool has_last_scan_odom_{false};
  double last_scan_odom_stamp_s_{0.0};
  Pose2 last_scan_odom_{};
  Pose2 map_to_odom_{};

  double last_match_cpu_ms_{0.0};
  mutable std::atomic<std::uint64_t> last_mapbuild_cpu_us_{0};
  mutable std::mutex map_cache_mtx_;
  std::atomic<std::uint64_t> map_epoch_{0};
  mutable std::uint64_t cached_map_version_{0};
  mutable OccupancyGrid cached_global_map_{};
  void stop_async_map_worker();
  void async_map_worker_loop() const;
  mutable std::mutex map_worker_mtx_;
  mutable std::condition_variable map_worker_cv_;
  mutable std::condition_variable map_worker_idle_cv_;
  mutable bool map_worker_started_{false};
  mutable bool map_worker_stop_{false};
  mutable bool map_build_requested_{false};
  mutable bool map_build_in_flight_{false};
  mutable std::uint64_t async_map_builds_{0};
  mutable std::uint64_t async_map_coalesced_{0};
  mutable std::thread map_worker_thread_;
  mutable std::mutex frozen_map_cache_mtx_;
  mutable FrozenGlobalMapCache frozen_map_cache_{};
  mutable std::atomic<std::uint64_t> frozen_map_cache_hits_{0};
  mutable std::atomic<std::uint64_t> frozen_map_cache_misses_{0};
  void emit_fault(
    const FaultEvent & ev,
    bool trigger_blackbox_bundle = false,
    BlackboxTrigger trig = BlackboxTrigger::kNone);
  void emit_map_fault_flags(
    double stamp_s, std::uint32_t flags, const MapperUpdate * upd = nullptr);
  std::string format_faults_json() const;

  mutable std::mutex fault_mtx_;
  std::deque<FaultEvent> recent_faults_;
  std::uint64_t total_faults_{0};
  double last_scan_stamp_s_{-1e18};
  double last_sys_stat_stamp_s_{-1e18};
  bool odom_ever_received_{false};
  CalibAlarm last_calib_alarm_{CalibAlarm::kNone};
  bool last_straight_yaw_alarm_{false};
  std::uint64_t last_worker_dropped_{0};
  std::uint64_t last_recorder_dropped_{0};
  std::uint64_t last_recorder_write_errors_{0};

  MapperCore core_;
  AsyncLoopWorker loop_worker_;
  std::shared_ptr<BlackboxRecorder> blackbox_;
  SlocdsRecorder recorder_{};
  ControlIpcServer control_ipc_{};
  std::atomic<int> governor_shed_level_{0};
  std::unique_ptr<gov::ResourceGovernor> governor_;
  std::atomic<double> latest_scan_stamp_s_{0.0};
};

}  // namespace sloc
