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
// LocalizerPipeline —— 零 ROS 依赖的线程安全端到端定位编排外观类
//
// 同时作为 LocalizerNode (ROS 2) 与无 ROS 宿主（如 SDP 桥接或嵌入式进程）的
// 统一核心编排引擎：双锁并发安全、运动去畸变、Odom/IMU 同步、语义区域策略、
// 精修模式、外部假设验证、异步全局重定位、黑匣子录制与断电锚点持久化。
// ============================================================================
#include <atomic>
#include <cstddef>
#include <deque>
#include <cstdint>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <string>
#include <unordered_map>
#include <vector>

#include "scan_slam/common/control_ipc.hpp"
#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/slocds_recorder.hpp"
#include "scan_slam/governor/governor.hpp"
#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/gyro_history.hpp"
#include "scan_slam/common/odom_sync_buffer.hpp"
#include "scan_slam/common/scan_filter.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/localizer/async_global_worker.hpp"
#include "scan_slam/localizer/blackbox_recorder.hpp"
#include "scan_slam/localizer/localizer_core.hpp"
#include "scan_slam/localizer/online_calib_monitor.hpp"
#include "scan_slam/localizer/pose_persistence.hpp"
#include "scan_slam/localizer/semantic_zone.hpp"
#include "scan_slam/localizer/submap_atlas.hpp"
#include "scan_slam/matching/matchers.hpp"

namespace sloc
{
namespace detail
{
class ColdStartRecovery;
}  // namespace detail

struct PipelineConfig
{
  CoreConfig core{};
  ScanFilterConfig filter{};
  std::string matcher_name{"composed"};
  double likelihood_sigma{0.20};
  double ndt_voxel{0.5};
  int map_max_pool_levels{8};
  std::size_t map_max_memory_mb{0};
  bool map_release_before_load{false};
  bool use_global_search{true};
  bool global_async{true};
  GlobalWorkerConfig global_worker{};
  double global_retry_cooldown_s{1.5};
  double global_retry_move_m{0.15};
  double odom_timeout_s{1.0};
  BlackboxConfig blackbox{};
  // 基础资源治理组件（默认开启，可置 false 关闭）
  bool enable_resource_governor{true};
  bool enable_active_shedding{true};
  gov::GovernorConfig governor{};
  std::string pose_persist_path{};
  double pose_persist_interval_s{15.0};
  std::string semantic_zones_path{};
  bool semantic_zones_strict_hash{false};
  OnlineCalibConfig online_calib{};
  // 可选低速多帧极坐标融合叠加滤波（默认 1 帧关闭零开销；对接区可通过 SemanticZone 开启）
  int scan_stack_frames{1};
  double scan_stack_max_speed_mps{0.15};
  double scan_stack_max_yaw_rate_rps{0.15};
  // 可选本机 UDS 旁路控制面路径（默认空关闭零开销；如 /tmp/scan_slam_localizer.sock）
  std::string control_socket_path{};
  // 可选实时加固：锁定进程内存 (mlockall) 与主跟踪线程 SCHED_FIFO 优先级 (0=禁用)
  bool lock_memory{false};
  int rt_sched_fifo_priority{0};
};

struct PipelineDiagnostics
{
  LocState state{LocState::UNINIT};
  Pose2 map_to_odom{};
  bool fine_on{false};
  double gyro_bias{0.0};
  bool worker_busy{false};
  std::uint64_t worker_completed{0};
  std::uint64_t worker_dropped{0};
  std::size_t blackbox_dumps{0};
  std::uint64_t total_faults{0};
  bool governor_enabled{false};
  gov::GovernorStatus governor_status{};
  std::string map_hash;
  std::string active_zones;
  std::string active_patch_zone;
  bool last_map_load_ok{true};
  std::string last_map_load_error;
  std::vector<Pose2> hypotheses;
  OnlineCalibStatus calib{};
  double match_cpu_ms{0.0};
  double global_cpu_ms{0.0};
  double mapbuild_cpu_ms{0.0};
  std::uint64_t ieskf_direct_frames{0};
  std::uint64_t ieskf_fallback_frames{0};
  std::uint64_t submap_ieskf_frames{0};
  std::uint64_t lifelong_session_frames{0};
  std::uint64_t lifelong_atlas_patches{0};
  std::uint64_t lifelong_submitted{0};
  std::uint64_t lifelong_processed{0};
  std::uint64_t lifelong_queue_waits{0};
  std::size_t atlas_submap_count{0};
};

class LocalizerPipeline {
public:
  explicit LocalizerPipeline(PipelineConfig cfg = {});
  ~LocalizerPipeline();

  LocalizerPipeline(const LocalizerPipeline &) = delete;
  LocalizerPipeline & operator=(const LocalizerPipeline &) = delete;

  static CoreConfig build_fine_config(const CoreConfig & base);

  bool load_map(
    const OccupancyGrid & grid, bool keep_pose = true,
    const std::string & zones_json_path = "");
  bool load_map(
    std::shared_ptr<OccupancyGrid> grid, bool keep_pose = true,
    const std::string & zones_json_path = "",
    const std::string & map_yaml_hint = "");
  // 为指定语义对接区挂载可选局部高精度 MapField 补丁（如 1.5-2 cm，与全局 map 同坐标系）
  bool register_zone_patch(
    const std::string & zone_id,
    const OccupancyGrid & patch_grid,
    double likelihood_sigma = 0.08);
  bool register_zone_patch_yaml(
    const std::string & zone_id,
    const std::string & yaml_path,
    double likelihood_sigma = 0.08);
  void clear_zone_patches();
  bool start_control_ipc(const std::string & socket_path, std::string & err);
  void stop_control_ipc();
  bool start_recording(
    const std::string & out_path, std::string & err,
    std::size_t max_file_bytes = 0u, std::size_t max_rotated_files = 5u,
    bool compress_rotated = false);
  void stop_recording();
  void record_meta(const std::string & key, const std::string & value);
  void report_external_fault(
    const FaultEvent & ev, bool trigger_blackbox_bundle = false);
  void trigger_blackbox(
    BlackboxTrigger reason = BlackboxTrigger::kExternalRequest,
    const std::string & detail = "");
  std::vector<FaultEvent> recent_faults(std::size_t max_count = 64u) const;
  std::uint64_t total_faults() const;
  int active_shed_level() const {return governor_shed_level_.load(std::memory_order_acquire);}
  void set_active_shed_level_for_test(int level) {
    governor_shed_level_.store(level, std::memory_order_release);
  }

  bool load_map_yaml(
    const std::string & yaml_path, bool keep_pose = true,
    const std::string & zones_json_path = "");
  // 直接加载建图器导出的 .ssmap 会话文件（子图原生 TSDF IESKF + 统一全局场）
  bool load_ssmap(
    const std::string & ssmap_path, bool keep_pose = true,
    const std::string & zones_json_path = "");
  // 多楼层/多图运行时热切换（支持 .ssmap 或 .yaml + 可选先验初始位姿）
  bool switch_map(
    const std::string & map_path,
    bool has_init_pose = false,
    const Pose2 & init_pose = Pose2{},
    const std::string & zones_json_path = "");
  // Lifelong 定位-建图闭环：导出会话子图快照、等待后台热更新空闲并将半静态变化增量合并回 .ssmap
  std::shared_ptr<const SubmapGrid> export_lifelong_session_submap() const;
  bool wait_lifelong_idle(int timeout_ms = 5000);
  bool commit_lifelong_updates_to_ssmap(
    const std::string & in_ssmap_path,
    const std::string & out_ssmap_path,
    std::string & err,
    double blend_alpha = 0.65,
    const SubmapGrid::LifelongMergeOptions & opt = SubmapGrid::LifelongMergeOptions{}) const;
  void push_imu_tilt(double roll_rad, double pitch_rad);
  void set_external_anchor(
    const Pose2 & pose, double radius_m = 2.0, double score_bonus = 0.10);
  void clear_external_anchor();

  void set_initial_pose(const Pose2 & pose, const Cov3 & cov = Cov3::Zero());
  void add_hypotheses(const std::vector<Pose2> & poses);
  bool request_global(bool manual = true, double trigger_stamp_s = 0.0);
  void set_fine_mode(bool on);
  bool set_matcher(const std::string & name);
  void update_runtime_config(
    const CoreConfig & core_cfg,
    const ScanFilterConfig & filter_cfg,
    bool use_global_search,
    double global_retry_cooldown_s,
    double global_retry_move_m,
    double odom_timeout_s,
    double pose_persist_interval_s,
    bool semantic_zones_strict_hash);
  void update_global_worker(const GlobalWorkerConfig & wcfg);
  void set_online_calib_config(const OnlineCalibConfig & cfg);
  void reset_online_calib();

  void push_odom(
    double stamp_s, const Pose2 & odom_pose,
    double vx = 0.0, double vy = 0.0, double wz = 0.0);
  bool push_imu_gyro(
    double stamp_s, double wz, double max_dt_s = 0.5,
    double * rejected_dt_out = nullptr);

  bool lookup_odom(
    double stamp_s, Pose2 & out, double timeout_s,
    bool & stale, double & stale_age_s) const;
  void estimate_twist(
    double stamp_s, double max_imu_dt_s,
    double & vx, double & vy, double & wz) const;

  CoreOutput process_scan(
    double stamp_s, const Scan & scan,
    const std::vector<double> & rel_times_s = {});
  CoreOutput process_scan_with_odom(
    double stamp_s, const Scan & scan,
    bool have_odom, const Pose2 & odom_at_scan,
    bool prefiltered_base_scan = false,
    double * scan_ms_out = nullptr);
  bool nomotion_update(
    double stamp_s, CoreOutput & out, double * scan_ms_out = nullptr,
    double max_scan_age_s = 0.0);

  bool has_map() const;
  bool has_submap_atlas() const;
  std::uint64_t map_epoch() const;
  bool fine_mode() const;
  LocState state() const;
  Pose2 pose() const;
  Pose2 map_to_odom() const;
  std::string map_hash() const;
  std::string active_zones() const;
  PipelineDiagnostics diagnostics_snapshot(
    const CoreOutput * out = nullptr) const;

private:
  struct MapRequest
  {
    std::uint64_t seq;
    bool switching;
    const Pose2 * initial_pose;
  };
  MapRequest begin_map_request(bool switching = false, const Pose2 * initial_pose = nullptr);
  bool load_yaml_internal(
    const std::string & path, bool keep_pose,
    const std::string & zones_json_path, MapRequest request);
  bool load_ssmap_internal(
    const std::string & path, bool keep_pose,
    const std::string & zones_json_path, MapRequest request);
  bool load_map_internal(
    std::shared_ptr<OccupancyGrid> grid,
    std::shared_ptr<SubmapAtlas> atlas,
    bool keep_pose,
    const std::string & zones_json_path,
    const std::string & map_yaml_hint, MapRequest request);
  GlobalResult run_global_locked(const Scan & scan, double cur_stamp_s);
  double effective_global_budget_ms_locked() const;
  void sync_effective_config_locked();
  void invalidate_lifelong_worker_locked();
  struct LifelongBuildJob;
  bool prepare_lifelong_patch_locked(
    std::shared_ptr<const SubmapGrid> patch, LifelongBuildJob & job_out);
  void enqueue_lifelong_job(LifelongBuildJob && job);
  void apply_ready_lifelong_patch_locked();
  void lifelong_worker_loop();
  void stop_lifelong_worker();
  void finalize_scan_telemetry_locked(
    double stamp_s, bool have_odom, const Pose2 & odom_at_scan,
    const Scan & active_scan, const CoreOutput & out,
    bool & should_persist, std::string & persist_path,
    std::string & persist_hash, Pose2 & persist_pose);

  PipelineConfig cfg_;
  // 严格锁序：state_mtx_ -> sensor_mtx_
  mutable std::mutex state_mtx_;
  mutable std::mutex sensor_mtx_;

  OdomSyncBuffer odom_sync_{200};
  double imu_yaw_{0.0};
  double last_imu_wz_{0.0};
  GyroHistory gyro_history_;
  bool imu_started_{false};

  std::shared_ptr<MapField> field_;
  std::shared_ptr<SubmapAtlas> atlas_;
  std::shared_ptr<Matcher> matcher_;
  std::unique_ptr<LocalizerCore> core_;
  std::unique_ptr<AsyncGlobalWorker> global_worker_;
  std::unique_ptr<detail::ColdStartRecovery> cold_start_;
  std::shared_ptr<BlackboxRecorder> blackbox_;
  std::shared_ptr<SemanticZoneMap> zone_map_;
  GlobalRetryGate retry_gate_{};
  OnlineCalibMonitor calib_monitor_{};

  bool fine_on_{false};
  bool had_map_ever_{false};
  std::uint64_t map_load_seq_{0};
  std::uint64_t map_epoch_{0};
  bool last_map_load_ok_{true};
  std::string last_map_load_error_;
  int stable_tracking_count_{0};
  std::vector<Pose2> pending_hypotheses_;
  std::vector<Pose2> global_alternates_;
  Scan last_scan_{};
  bool has_last_scan_{false};

  ZoneMask active_zone_mask_{};
  std::string active_zones_str_;
  struct StackedScanEntry
  {
    double stamp_s{0.0};
    Pose2 odom{};
    Scan scan{};
  };
  std::deque<StackedScanEntry> scan_stack_buf_;
  int active_stack_frames_{1};
  std::unordered_map<std::string, std::shared_ptr<const MapField>> zone_patches_;
  std::string active_patch_zone_;
  std::string handle_control_json(const std::string & req_json);
  SlocdsRecorder recorder_{};
  ControlIpcServer control_ipc_{};
  std::atomic<int> governor_shed_level_{0};
  std::atomic<bool> rt_fifo_logged_{false};
  std::unique_ptr<gov::ResourceGovernor> governor_;
  std::atomic<double> latest_scan_stamp_s_{0.0};
  ScanFilterConfig effective_filter_cfg_{};
  LocState last_zone_eval_state_{LocState::UNINIT};
  bool last_zone_manual_global_{false};
  double last_pose_persist_s_{-1e18};
  double active_scan_stamp_s_{0.0};
  int global_timeout_streak_{0};
  std::uint64_t stationary_request_id_{0};
  bool global_capture_active_{false};
  double last_global_checkpoint_s_{0.0};
  double last_global_fail_log_s_{-1e18};
  double last_sys_stat_stamp_s_{-1e18};
  void emit_fault(
    const FaultEvent & ev,
    bool trigger_blackbox = false,
    BlackboxTrigger trig = BlackboxTrigger::kNone,
    bool also_blackbox = true);
  void record_core_output_faults(
    double stamp_s, const CoreOutput & out, LocState prev_state);
  std::string format_faults_json() const;

  mutable std::mutex fault_mtx_;
  std::deque<FaultEvent> recent_faults_;
  std::uint64_t total_faults_{0};
  double last_scan_stamp_s_{-1e18};
  LocState last_reported_state_{LocState::UNINIT};
  CalibAlarm last_calib_alarm_{CalibAlarm::kNone};
  std::uint64_t last_worker_dropped_{0};
  std::uint64_t last_recorder_dropped_{0};
  std::uint64_t last_recorder_write_errors_{0};
  bool odom_ever_received_{false};
  double last_match_cpu_ms_{0.0};
  double last_sync_global_cpu_ms_{0.0};
  double last_mapbuild_cpu_ms_{0.0};

  // 后台异步 Lifelong Atlas + MapField 热更新线程（严格锁序：state_mtx_ -> lifelong_mtx_）
  struct LifelongBuildJob
  {
    std::uint64_t epoch{0};
    std::shared_ptr<const SubmapAtlas> base_atlas;
    std::shared_ptr<const SubmapGrid> patch;
    double likelihood_sigma{0.20};
    int pool_levels{1};
    std::size_t max_memory_mb{0};
    bool rebuild_ndt{false};
    double ndt_voxel{0.5};
  };
  mutable std::mutex lifelong_mtx_;
  mutable std::condition_variable lifelong_cv_;
  std::thread lifelong_worker_;
  bool lifelong_stop_{false};
  bool lifelong_busy_{false};
  std::uint64_t lifelong_epoch_{0};
  std::uint64_t lifelong_submitted_{0};
  std::uint64_t lifelong_processed_{0};
  std::uint64_t lifelong_queue_waits_{0};
  std::deque<LifelongBuildJob> lifelong_queue_;
  std::uint64_t lifelong_latest_epoch_{0};
  std::shared_ptr<const SubmapAtlas> lifelong_latest_atlas_;
  std::uint64_t lifelong_ready_epoch_{0};
  std::shared_ptr<SubmapAtlas> lifelong_ready_atlas_;
  std::shared_ptr<MapField> lifelong_ready_field_;
  std::shared_ptr<Matcher> lifelong_ready_matcher_;
};

}  // namespace sloc
