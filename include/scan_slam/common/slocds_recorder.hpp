// Copyright 2026 horizain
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
// SlocdsRecorder & SlocRawReader —— 零 ROS 依赖工业级无损原始+算法关键数据录制器
//
// 默认且唯一协议：SLOCRAW1（定界二进制帧流 + 逐帧 IEEE CRC32 + fsync + 滚动轮转）
//   · 原始传感器无损落盘：
//       - RAW_SCAN：零极坐标重分箱、无损浮点笛卡尔点云 (x, y) + 可选反射强度
//         intensities + 逐光束时间偏移 rel_times_s + 多雷达原点 origins + sensor_ids
//         + 同步里程计位姿；
//       - ODOM：高频里程计位姿 + 线速度/角速度 (vx, vy, wz)；
//       - IMU：高频陀螺角速度 wz；
//       - META：软件版本、角色、地图指纹、算法关键配置快照；
//   · 算法关键数据同步落盘（用于 1:1 复现线上现象并辅助定位问题）：
//       - MAPPER_RESULT：建图逐帧位姿、map_to_odom、匹配得分/内点率/重叠率、
//         耗时、关键帧/子图/闭环计数、写盘许可与故障位掩码；
//       - LOCALIZER_RESULT：定位逐帧位姿、map_to_odom、状态机、得分/内点/可视率/
//         马氏距离、连续拒收、门控标志与诊断位；
//       - FAULT：全链路结构化错误事件；
//   · 断电安全：逐记录独立 CRC32，异常掉电时末尾半截帧可被读取器安全跳过，
//     已落盘记录零损坏；队列满时丢弃新包绝不阻塞定位/建图热路径。
// ============================================================================
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "scan_slam/common/fault_event.hpp"
#include "scan_slam/common/sys_proc_snapshot.hpp"
#include "scan_slam/common/se2.hpp"

namespace sloc
{

static constexpr char kSlocRawMagic[8] = {'S', 'L', 'O', 'C', 'R', 'A', 'W', '1'};
static constexpr std::uint16_t kSlocRawFormatVersion = 1u;

enum class SlocRawRecordType : std::uint8_t
{
  kMeta = 1u,
  kOdom = 2u,
  kImu = 3u,
  kRawScan = 4u,
  kMapperResult = 5u,
  kLocalizerResult = 6u,
  kFault = 7u,
  kSysStat = 8u,
  kSysProcSnapshot = 9u,
};

struct RawScanFlag
{
  static constexpr std::uint8_t kNone = 0u;
  static constexpr std::uint8_t kHaveOdom = 1u << 0;
  static constexpr std::uint8_t kHasIntensities = 1u << 1;
  static constexpr std::uint8_t kHasRelTimes = 1u << 2;
  static constexpr std::uint8_t kHasOrigins = 1u << 3;
  static constexpr std::uint8_t kHasSensorIds = 1u << 4;
};

struct RecordedMapperResult
{
  double stamp_s{0.0};
  Pose2 pose{};
  Pose2 map_to_odom{};
  float match_score{0.0f};
  float match_inlier_ratio{0.0f};
  float known_overlap_ratio{0.0f};
  float match_cpu_ms{0.0f};
  float gyro_bias{0.0f};
  std::int32_t keyframe_id{-1};
  std::uint32_t num_keyframes{0u};
  std::uint32_t num_finished_submaps{0u};
  std::uint32_t num_loop_closures{0u};
  std::uint32_t new_loop_closures{0u};
  std::uint32_t consecutive_match_failures{0u};
  std::uint32_t fault_flags{0u};
  bool keyframe_inserted{false};
  bool match_accepted{true};
  bool map_write_allowed{true};
};

struct RecordedLocalizerResult
{
  double stamp_s{0.0};
  Pose2 pose{};
  Pose2 map_to_odom{};
  float score{0.0f};
  float inlier_ratio{0.0f};
  float raw_score{0.0f};
  float raw_inlier{0.0f};
  float wall_visibility{1.0f};
  float frontier_visibility{1.0f};
  float short_ratio{0.0f};
  float frontier_ratio{0.0f};
  float mahal_dist{0.0f};
  float match_cpu_ms{0.0f};
  float gyro_bias{0.0f};
  std::int32_t reject_streak{0};
  std::uint32_t reject_flags{0u};
  std::uint8_t state{0u};
  bool accepted{false};
  bool fine_on{false};
  bool odom_jump{false};
  bool kidnap_triggered{false};
  bool ekf_solve_failed{false};
  bool ekf_update_clamped{false};
  bool gyro_bias_saturated{false};
  bool global_timeout_lost{false};
};

struct SlocRawOdomRecord
{
  double stamp_s{0.0};
  Pose2 pose{};
  float vx{0.0f};
  float vy{0.0f};
  float wz{0.0f};
};

struct SlocRawImuRecord
{
  double stamp_s{0.0};
  double wz{0.0};
};

struct SlocRawScanRecord
{
  double stamp_s{0.0};
  bool have_odom{false};
  Pose2 odom_pose{};
  Scan scan{};
  std::vector<double> rel_times_s{};
};

struct RecordedSysStat
{
  double stamp_s{0.0};
  float rss_mb{0.0f};
  float match_cpu_ms{0.0f};
  float worker_cpu_ms{0.0f};
  std::uint32_t queue_depth{0u};
  std::uint64_t recorder_dropped{0u};
  std::uint64_t worker_dropped{0u};
  std::uint64_t total_faults{0u};
  // 扩展整机健康与资源治理遥测（向后兼容 v1 48 字节负载）
  float system_cpu_pct{0.0f};
  float max_temp_c{0.0f};
  std::uint8_t governor_state{0u};
  std::uint8_t shed_level{0u};
  bool temp_valid{false};
  float iowait_pct{0.0f};
  float cpu_freq_ratio{1.0f};
  bool cpu_freq_valid{false};
  float psi_cpu_some10{0.0f};
  float psi_mem_some10{0.0f};
  float psi_io_some10{0.0f};
  float mem_available_mb{0.0f};
  float swap_used_mb{0.0f};
  float disk_free_mb{0.0f};
  bool disk_valid{false};
  float loadavg_1m{0.0f};
  float wakeup_jitter_ms{0.0f};
  float clock_jump_ms{0.0f};
  std::uint32_t d_state_count{0u};
  std::uint32_t pgmajfault_delta{0u};
};

float read_process_rss_mb();

struct SlocRawDataset
{
  std::uint16_t format_version{0u};
  std::vector<std::pair<std::string, std::string>> metas{};
  std::vector<SlocRawOdomRecord> odoms{};
  std::vector<SlocRawImuRecord> imus{};
  std::vector<SlocRawScanRecord> scans{};
  std::vector<RecordedMapperResult> mapper_results{};
  std::vector<RecordedLocalizerResult> localizer_results{};
  std::vector<FaultEvent> faults{};
  std::vector<RecordedSysStat> sys_stats{};
  std::vector<gov::SystemProcessSnapshot> sys_proc_snapshots{};
  std::uint64_t total_records{0u};
  std::uint64_t crc_errors{0u};
  bool truncated_tail{false};
};

// 检测文件是否以 SLOCRAW1 魔数开头
bool is_slocraw_file(const std::string & path);

// 读取并校验 SLOCRAW1 录制文件（遇断电末尾残帧安全跳过并置 truncated_tail=true）
bool read_slocraw_file(
  const std::string & path,
  SlocRawDataset & out,
  std::string & err);

class SlocdsRecorder
{
public:
  explicit SlocdsRecorder(std::size_t max_queued_records = 4096u);
  ~SlocdsRecorder();

  SlocdsRecorder(const SlocdsRecorder &) = delete;
  SlocdsRecorder & operator=(const SlocdsRecorder &) = delete;

  bool start(
    const std::string & path,
    std::string & err,
    std::size_t max_file_bytes = 0u,
    std::size_t max_rotated_files = 5u,
    bool compress_rotated = false);
  void stop();

  bool is_recording() const {return recording_.load(std::memory_order_acquire);}
  std::uint64_t recorded_scans() const {return recorded_scans_.load(std::memory_order_relaxed);}
  std::uint64_t recorded_imus() const {return recorded_imus_.load(std::memory_order_relaxed);}
  std::uint64_t recorded_odoms() const {return recorded_odoms_.load(std::memory_order_relaxed);}
  std::uint64_t recorded_results() const {return recorded_results_.load(std::memory_order_relaxed);}
  std::uint64_t recorded_faults() const {return recorded_faults_.load(std::memory_order_relaxed);}
  std::uint64_t dropped_records() const {return dropped_records_.load(std::memory_order_relaxed);}
  std::uint64_t write_errors() const {return write_errors_.load(std::memory_order_relaxed);}
  std::uint64_t bytes_written() const {return bytes_written_.load(std::memory_order_relaxed);}
  std::uint64_t rotations() const {return rotations_.load(std::memory_order_relaxed);}
  std::size_t queue_depth() const;
  std::string output_path() const;

  void record_meta(const std::string & key, const std::string & value);
  void record_odom(
    double stamp_s, const Pose2 & odom_pose,
    double vx = 0.0, double vy = 0.0, double wz = 0.0);
  void record_scan(
    double stamp_s, const Pose2 & odom_pose, const Scan & scan,
    bool have_odom = true, const std::vector<double> & rel_times_s = {});
  void record_imu(double stamp_s, double wz);
  void record_mapper_result(const RecordedMapperResult & res);
  void record_localizer_result(const RecordedLocalizerResult & res);
  void record_fault(const FaultEvent & ev);
  void record_sys_stat(const RecordedSysStat & st);
  void record_sys_proc_snapshot(const gov::SystemProcessSnapshot & snap);

private:
  void stop_locked();
  void enqueue_frame(std::vector<std::uint8_t> frame);
  void writer_loop(
    std::string path, std::size_t max_file_bytes,
    std::size_t max_rotated_files, bool compress_rotated);
  bool rotate_files(
    const std::string & path,
    std::size_t max_rotated_files,
    bool compress_rotated,
    std::vector<std::pair<std::string, std::string>> & metas);

  std::size_t max_queued_records_{4096u};
  std::atomic<bool> recording_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<std::uint64_t> recorded_scans_{0};
  std::atomic<std::uint64_t> recorded_imus_{0};
  std::atomic<std::uint64_t> recorded_odoms_{0};
  std::atomic<std::uint64_t> recorded_results_{0};
  std::atomic<std::uint64_t> recorded_faults_{0};
  std::atomic<std::uint64_t> dropped_records_{0};
  std::atomic<std::uint64_t> write_errors_{0};
  std::atomic<std::uint64_t> bytes_written_{0};
  std::atomic<std::uint64_t> rotations_{0};

  mutable std::mutex mtx_;
  std::condition_variable cv_;
  std::deque<std::vector<std::uint8_t>> queue_;
  std::vector<std::pair<std::string, std::string>> cached_metas_;
  std::string output_path_;
  // The worker only uses mtx_. Never hold the queue mutex during join.
  std::mutex lifecycle_mtx_;
  std::thread writer_thread_;
};

}  // namespace sloc
