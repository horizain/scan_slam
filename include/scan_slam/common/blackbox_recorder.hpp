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
// BlackboxRecorder —— 工业量产级低内存环形缓冲黑匣子（ROS 无关，服务定位与建图）
//
// 核心特性：
// - 启动时一次性预分配固定环形缓冲（2048 点无损激光+强度、高频里程计+速度、
//   原始 IMU 陀螺流、结构化错误事件），热路径零堆分配；
// - 最优自描述二进制格式 SLOCBB03：内置软件版本、角色、地图指纹、激活语义区、
//   运行参数快照、全量传感器原始流、诊断快照、错误事件及尾部 IEEE CRC32 校验；
// - 多槽异步写盘队列 + 严重度穿透冷却 + 单调序号防覆盖 + POSIX fsync 掉电安全
//   原子落盘 + 文件数/总字节双配额磁盘保护；
// - 全量错误事件异步持久化流水日志 (fault_events.jsonl)，任何可识别错误零遗漏。
// ============================================================================
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "scan_slam/common/fault_event.hpp"
#include "scan_slam/common/loc_state.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/common/sys_proc_snapshot.hpp"

namespace sloc
{

enum class BlackboxTrigger : std::uint8_t
{
  kNone = 0,
  kEnterGlobal = 1,
  kEnterLost = 2,
  kWallPhysReject = 3,
  kRejectStreak = 4,
  kExternalRequest = 5,
  kGlobalCheckpoint = 6,
  kEnterDegraded = 7,
  kSensorAnomaly = 8,
  kCalibAlarm = 9,
  kGlobalFailure = 10,
  kMapMatchFailure = 11,
  kMapWriteGuard = 12,
  kMapLoopAnomaly = 13,
  kIoOrSystemError = 14,
};

enum class BlackboxRole : std::uint8_t
{
  kUnknown = 0,
  kLocalizer = 1,
  kMapper = 2,
};

const char * blackbox_trigger_name(BlackboxTrigger reason);
const char * blackbox_role_name(BlackboxRole role);
BlackboxRole parse_blackbox_role(const std::string & role_str);
BlackboxTrigger default_trigger_for_fault(FaultCode code);
FaultSeverity default_trigger_severity(BlackboxTrigger reason);

struct BlackboxConfig
{
  std::string output_dir{"/var/log/slamware/blackbox"};
  std::string role{"localizer"};    // "localizer" 或 "mapper"
  double pre_seconds{30.0};
  double post_seconds{30.0};
  double scan_hz{10.0};
  double odom_hz{50.0};
  double imu_hz{100.0};
  double cooldown_s{60.0};
  double critical_cooldown_s{5.0};  // 严重度升级/CRITICAL 穿透常规冷却的最短间隔
  int reject_streak_trigger{5};
  std::size_t max_files{20};        // 目录内最多保留的事故包数量
  std::size_t max_total_bytes{256u * 1024u * 1024u};  // 事故包总字节上限（0=不限制）
  std::size_t max_pending_jobs{4};  // 异步写盘队列槽位数，防突发故障丢包
  std::size_t fault_ring_capacity{512};
  std::size_t sys_snapshot_ring_capacity{32};
  bool enable_fault_journal{true};  // 始终异步落盘 fault_events.jsonl，冷却期也不丢错误
  std::size_t max_fault_journal_bytes{4u * 1024u * 1024u};
  bool fsync_on_write{true};        // 落盘后执行 fsync + 目录 fsync，防断电丢包/零字节
  bool trigger_on_degraded{true};
  bool enabled{true};
};

// 固定尺寸无损扫描与诊断快照（支持至 2048 束 + 可选反射强度，零运行期堆分配）
struct PackedScanRecord
{
  static constexpr std::size_t kMaxPoints = 2048;
  double stamp_s{0.0};
  Pose2 out_pose{};
  LocState state{LocState::UNINIT};
  bool accepted{false};
  double score{0.0};
  double inlier_ratio{0.0};
  int reject_streak{0};
  FrameDiagnostics diag{};
  std::uint16_t num_points{0};
  bool has_intensities{false};
  std::array<float, kMaxPoints * 2> xy{};          // 交错存 [x0, y0, x1, y1, ...]
  std::array<float, kMaxPoints> intensities{};     // 与 xy 一一对应的反射强度
};

struct PackedOdomRecord
{
  double stamp_s{0.0};
  Pose2 odom_pose{};
  float vx{0.0f};
  float vy{0.0f};
  float wz{0.0f};
  double imu_yaw{0.0};
  bool has_imu{false};
};

struct PackedImuRecord
{
  double stamp_s{0.0};
  double wz{0.0};
};

// 自描述、带 CRC32 校验与全量传感器/错误流的完整事故包 (SLOCBB03)
struct BlackboxBundle
{
  double trigger_stamp_s{0.0};
  BlackboxTrigger reason{BlackboxTrigger::kNone};
  BlackboxRole role{BlackboxRole::kLocalizer};
  std::uint32_t seq_id{0};
  std::string sw_version;
  std::string map_hash;
  std::string active_zones;
  std::string config_json;
  std::vector<PackedOdomRecord> odoms;
  std::vector<PackedImuRecord> imus;
  std::vector<PackedScanRecord> scans;
  std::vector<FaultEvent> faults;
  std::vector<gov::SystemProcessSnapshot> sys_snapshots;
};

// 将 PackedScanRecord 完整还原为含点云与可选反射强度的 Scan
Scan unpack_scan(const PackedScanRecord & rec);

// 工业级二进制事故包 (SLOCBB03, 含尾部 IEEE CRC32 完整性校验) 读写接口
bool save_blackbox_bundle(const std::string & path, const BlackboxBundle & bundle);
bool load_blackbox_bundle(const std::string & path, BlackboxBundle & out_bundle);

class BlackboxRecorder {
public:
  explicit BlackboxRecorder(BlackboxConfig cfg = {});
  ~BlackboxRecorder();

  BlackboxRecorder(const BlackboxRecorder &) = delete;
  BlackboxRecorder & operator=(const BlackboxRecorder &) = delete;

  // 实时线程调用：O(1) 写入高频里程计（含速度）与 IMU 航向，零堆分配
  void record_odom(
    double stamp_s, const Pose2 & odom_pose,
    double imu_yaw = 0.0, bool has_imu = false,
    double vx = 0.0, double vy = 0.0, double wz = 0.0);

  // 实时线程调用：O(1) 写入原始 IMU 陀螺角速度流，零堆分配
  void record_imu(double stamp_s, double wz);

  // 实时线程调用（定位）：写入激光与诊断快照，自动记录全部可识别错误并监测触发条件
  void record_scan(double stamp_s, const Scan & scan, const CoreOutput & out);

  // 实时线程调用（建图）：写入激光与建图诊断快照，推动后窗捕获与落盘
  void record_mapper_scan(
    double stamp_s, const Scan & scan, const Pose2 & pose,
    bool match_accepted, double match_score, double match_inlier_ratio,
    double known_overlap_ratio, int consecutive_failures,
    std::uint32_t mapper_fault_flags, bool map_write_allowed);

  using CaptureCallback = std::function<void(BlackboxTrigger reason)>;
  void set_capture_callback(CaptureCallback cb);

  // 写入按需抓拍的整机健康与外部进程 Top-N 快照（进入独立环形缓冲，随事故包落盘）
  void record_sys_snapshot(const gov::SystemProcessSnapshot & snap);

  // 记录结构化错误事件（始终进入环形缓冲与 fault_events.jsonl；可选触发 .slocbb 事故包）
  void record_fault(
    const FaultEvent & ev,
    bool trigger_bundle = false,
    BlackboxTrigger override_reason = BlackboxTrigger::kNone);

  // 供外部桥接层（如收到外部 TRIGGER_GLOBAL 或 CLI 指令）主动触发
  void trigger(double stamp_s, BlackboxTrigger reason);

  // Close the current window and optionally start a new global-recovery window.
  // This bypasses anomaly cooldown and never waits for disk I/O.
  void checkpoint_global(double stamp_s, bool continue_capture);

  // 设置自描述上下文元数据（同时嵌入 .slocbb 二进制头与 .json 摘要）
  void set_map_hash(std::string hash);
  void set_active_zones(std::string zones);
  void set_role(std::string role);
  void set_config_json(std::string config_json);

  // 等待后台落盘队列清空；force_finalize=true 时强制提交当前未满后窗的录制
  void flush_and_wait(bool force_finalize = false);

  std::size_t dump_count() const {return dump_count_.load(std::memory_order_acquire);}
  std::size_t fault_count() const {return fault_count_.load(std::memory_order_acquire);}
  std::size_t dropped_snapshots() const
  {
    return dropped_snapshots_.load(std::memory_order_acquire);
  }
  std::size_t write_errors() const {return write_errors_.load(std::memory_order_acquire);}
  bool is_capturing_post() const;
  std::vector<FaultEvent> recent_faults(std::size_t max_count = 64u) const;

private:
  void push_fault_locked(const FaultEvent & ev);
  void record_scan_faults_locked(
    double stamp_s, const CoreOutput & out, bool initialized, bool streak_hit);
  CaptureCallback start_capture(double stamp_s, BlackboxTrigger reason, FaultSeverity severity);
  void dispatch_snapshot();
  void writer_loop();
  bool write_bundle_to_disk(const BlackboxBundle & job);
  void append_fault_journal_batch(const std::vector<FaultEvent> & batch);
  void enforce_disk_quota();

  BlackboxConfig cfg_;
  mutable std::mutex ring_mtx_;
  std::vector<PackedScanRecord> scan_ring_;
  std::vector<PackedOdomRecord> odom_ring_;
  std::vector<PackedImuRecord> imu_ring_;
  std::vector<FaultEvent> fault_ring_;
  std::vector<gov::SystemProcessSnapshot> sys_snapshot_ring_;
  std::size_t scan_head_{0};
  std::size_t scan_count_{0};
  std::size_t odom_head_{0};
  std::size_t odom_count_{0};
  std::size_t imu_head_{0};
  std::size_t imu_count_{0};
  std::size_t fault_head_{0};
  std::size_t fault_count_in_ring_{0};
  std::size_t sys_snap_head_{0};
  std::size_t sys_snap_count_{0};
  CaptureCallback capture_cb_;

  // 触发与后窗状态机（在 ring_mtx_ 保护下访问）
  bool capturing_post_{false};
  BlackboxTrigger active_reason_{BlackboxTrigger::kNone};
  FaultSeverity active_severity_{FaultSeverity::kInfo};
  FaultSeverity last_dump_severity_{FaultSeverity::kInfo};
  double trigger_stamp_s_{0.0};
  double last_dump_stamp_s_{-1e18};
  double last_scan_stamp_s_{-1e18};
  std::uint32_t next_seq_id_{1};
  LocState prev_state_{LocState::UNINIT};

  // 自描述元数据（在 job_mtx_ 保护下访问）
  std::string map_hash_;
  std::string active_zones_;
  std::string role_;
  std::string config_json_;

  // 后台异步写盘线程（多槽队列）
  std::mutex job_mtx_;
  std::condition_variable job_cv_;
  std::condition_variable idle_cv_;
  bool stop_writer_{false};
  bool writer_busy_{false};
  std::deque<BlackboxBundle> pending_jobs_;
  std::vector<FaultEvent> pending_fault_journal_;
  std::atomic<std::size_t> dump_count_{0};
  std::atomic<std::size_t> fault_count_{0};
  std::atomic<std::size_t> dropped_snapshots_{0};
  std::atomic<std::size_t> write_errors_{0};
  std::thread writer_thread_;
};

}  // namespace sloc
