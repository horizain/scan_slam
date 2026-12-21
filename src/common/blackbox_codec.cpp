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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

#include "scan_slam/common/blackbox_recorder.hpp"
#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/version.hpp"

namespace sloc {
namespace {

constexpr char kMagic[8] = {'S', 'L', 'O', 'C', 'B', 'B', '0', '3'};
constexpr std::uint32_t kFormatVersion = 3u;
constexpr std::uint32_t kMaxBundleOdoms = 200000u;
constexpr std::uint32_t kMaxBundleImus = 400000u;
constexpr std::uint32_t kMaxBundleScans = 50000u;
constexpr std::uint32_t kMaxBundleFaults = 10000u;
constexpr std::uint32_t kMaxBundleSysSnapshots = 512u;
constexpr std::uint16_t kMaxTopProcs = 32u;
constexpr std::uint16_t kMaxMetaStrLen = 8192u;

constexpr std::uint32_t kFlagHasIntensities = 1u << 0;
constexpr std::uint32_t kFlagHasImus = 1u << 1;
constexpr std::uint32_t kFlagHasConfigJson = 1u << 2;
constexpr std::uint32_t kFlagHasSysSnapshots = 1u << 3;

constexpr std::uint16_t kDiagExtraOdomJump = 1u << 0;
constexpr std::uint16_t kDiagExtraOdomJumpFallback = 1u << 1;
constexpr std::uint16_t kDiagExtraKidnap = 1u << 2;
constexpr std::uint16_t kDiagExtraEkfSolveFail = 1u << 3;
constexpr std::uint16_t kDiagExtraEkfClamp = 1u << 4;
constexpr std::uint16_t kDiagExtraGyroBiasSat = 1u << 5;
constexpr std::uint16_t kDiagExtraGlobalTimeoutLost = 1u << 6;

// 标准 IEEE 802.3 CRC32（逐字节无查表依赖，零静态初始化竞争）
std::uint32_t compute_crc32(const void* data, std::size_t len) {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < len; ++i) {
    crc ^= bytes[i];
    for (int b = 0; b < 8; ++b) {
      const std::uint32_t mask = -(crc & 1u);
      crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

class BinaryWriter {
 public:
  std::vector<std::uint8_t> buf;

  template <typename T>
  void pod(const T& val) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
  }

  void bytes(const void* data, std::size_t len) {
    if (len == 0u) {
      return;
    }
    const auto* p = static_cast<const std::uint8_t*>(data);
    buf.insert(buf.end(), p, p + len);
  }

  void str16(const std::string& s, std::uint16_t max_len = kMaxMetaStrLen) {
    const std::uint16_t n = static_cast<std::uint16_t>(std::min<std::size_t>(s.size(), max_len));
    pod(n);
    bytes(s.data(), n);
  }
};

class BinaryReader {
 public:
  const std::uint8_t* data{nullptr};
  std::size_t size{0};
  std::size_t pos{0};

  template <typename T>
  bool pod(T& val) {
    if (pos + sizeof(T) > size) {
      return false;
    }
    std::memcpy(&val, data + pos, sizeof(T));
    pos += sizeof(T);
    return true;
  }

  bool bytes(void* out, std::size_t len) {
    if (pos + len > size) {
      return false;
    }
    if (len > 0u) {
      std::memcpy(out, data + pos, len);
    }
    pos += len;
    return true;
  }

  bool str16(std::string& out, std::uint16_t max_len = kMaxMetaStrLen) {
    std::uint16_t n = 0;
    if (!pod(n) || n > max_len || pos + n > size) {
      return false;
    }
    out.assign(reinterpret_cast<const char*>(data + pos), n);
    pos += n;
    return true;
  }
};

double json_safe(double v) {
  return std::isfinite(v) ? v : 0.0;
}

std::uint16_t pack_diag_extra(const FrameDiagnostics& d) {
  std::uint16_t bits = 0u;
  if (d.odom_jump) {
    bits |= kDiagExtraOdomJump;
  }
  if (d.odom_jump_fallback) {
    bits |= kDiagExtraOdomJumpFallback;
  }
  if (d.kidnap_triggered) {
    bits |= kDiagExtraKidnap;
  }
  if (d.ekf_solve_failed) {
    bits |= kDiagExtraEkfSolveFail;
  }
  if (d.ekf_update_clamped) {
    bits |= kDiagExtraEkfClamp;
  }
  if (d.gyro_bias_saturated) {
    bits |= kDiagExtraGyroBiasSat;
  }
  if (d.global_timeout_lost) {
    bits |= kDiagExtraGlobalTimeoutLost;
  }
  return bits;
}

void unpack_diag_extra(std::uint16_t bits, FrameDiagnostics& d) {
  d.odom_jump = (bits & kDiagExtraOdomJump) != 0u;
  d.odom_jump_fallback = (bits & kDiagExtraOdomJumpFallback) != 0u;
  d.kidnap_triggered = (bits & kDiagExtraKidnap) != 0u;
  d.ekf_solve_failed = (bits & kDiagExtraEkfSolveFail) != 0u;
  d.ekf_update_clamped = (bits & kDiagExtraEkfClamp) != 0u;
  d.gyro_bias_saturated = (bits & kDiagExtraGyroBiasSat) != 0u;
  d.global_timeout_lost = (bits & kDiagExtraGlobalTimeoutLost) != 0u;
}

float safe_f32(double v) {
  return std::isfinite(v) ? static_cast<float>(v) : 0.0f;
}

void write_proc_entry(BinaryWriter& w, const gov::ExternalProcEntry& e) {
  const std::int32_t pid = static_cast<std::int32_t>(e.pid);
  const std::int32_t tid = static_cast<std::int32_t>(e.tid);
  const float cpu = safe_f32(e.cpu_pct);
  const float rss = safe_f32(e.rss_mb);
  const std::uint8_t st = static_cast<std::uint8_t>(e.state);
  w.pod(pid);
  w.pod(tid);
  w.pod(cpu);
  w.pod(rss);
  w.pod(st);
  w.str16(e.comm, 64u);
  w.str16(e.cmdline, 128u);
}

bool read_proc_entry(BinaryReader& r, gov::ExternalProcEntry& e) {
  std::int32_t pid = 0;
  std::int32_t tid = 0;
  float cpu = 0.0f;
  float rss = 0.0f;
  std::uint8_t st = '?';
  if (!r.pod(pid) || !r.pod(tid) || !r.pod(cpu) || !r.pod(rss) || !r.pod(st) ||
      !r.str16(e.comm, 64u) || !r.str16(e.cmdline, 128u)) {
    return false;
  }
  e.pid = static_cast<int>(pid);
  e.tid = static_cast<int>(tid);
  e.cpu_pct = std::isfinite(cpu) ? static_cast<double>(cpu) : 0.0;
  e.rss_mb = std::isfinite(rss) ? static_cast<double>(rss) : 0.0;
  e.state = static_cast<char>(st);
  return true;
}

void write_sys_snapshot(BinaryWriter& w, const gov::SystemProcessSnapshot& snap) {
  w.pod(json_safe(snap.stamp_s));
  w.str16(snap.trigger_reason, 64u);
  const auto& h = snap.health;
  w.pod(safe_f32(h.system_cpu_pct));
  w.pod(safe_f32(h.iowait_pct));
  w.pod(safe_f32(h.max_temp_c));
  w.pod(safe_f32(h.cpu_freq_ratio));
  w.pod(safe_f32(h.psi_cpu_some10));
  w.pod(safe_f32(h.psi_mem_some10));
  w.pod(safe_f32(h.psi_io_some10));
  w.pod(safe_f32(h.mem_total_mb));
  w.pod(safe_f32(h.mem_available_mb));
  w.pod(safe_f32(h.swap_used_mb));
  w.pod(safe_f32(h.loadavg_1m));
  w.pod(safe_f32(h.disk_free_mb));
  w.pod(safe_f32(h.wakeup_jitter_ms));
  w.pod(safe_f32(h.clock_jump_ms));
  w.pod(safe_f32(h.scan_dt_max_ms));
  w.pod(h.d_state_count);
  const std::uint32_t pgmaj =
      static_cast<std::uint32_t>(std::min<std::uint64_t>(h.pgmajfault_delta, 0xFFFFFFFFu));
  w.pod(pgmaj);
  std::uint8_t vflags = 0u;
  if (h.temp_valid) {
    vflags |= 1u << 0;
  }
  if (h.cpu_freq_valid) {
    vflags |= 1u << 1;
  }
  if (h.disk_valid) {
    vflags |= 1u << 2;
  }
  w.pod(vflags);

  const std::uint16_t n_cpu =
      static_cast<std::uint16_t>(std::min<std::size_t>(snap.top_cpu.size(), kMaxTopProcs));
  w.pod(n_cpu);
  for (std::uint16_t i = 0; i < n_cpu; ++i) {
    write_proc_entry(w, snap.top_cpu[i]);
  }
  const std::uint16_t n_mem =
      static_cast<std::uint16_t>(std::min<std::size_t>(snap.top_mem.size(), kMaxTopProcs));
  w.pod(n_mem);
  for (std::uint16_t i = 0; i < n_mem; ++i) {
    write_proc_entry(w, snap.top_mem[i]);
  }
}

bool read_sys_snapshot(BinaryReader& r, gov::SystemProcessSnapshot& snap) {
  if (!r.pod(snap.stamp_s) || !std::isfinite(snap.stamp_s) || !r.str16(snap.trigger_reason, 64u)) {
    return false;
  }
  float f[15] = {0.0f};
  std::uint32_t d_state = 0u;
  std::uint32_t pgmaj = 0u;
  std::uint8_t vflags = 0u;
  for (int i = 0; i < 15; ++i) {
    if (!r.pod(f[i])) {
      return false;
    }
  }
  if (!r.pod(d_state) || !r.pod(pgmaj) || !r.pod(vflags)) {
    return false;
  }
  auto& h = snap.health;
  h.stamp_s = snap.stamp_s;
  h.system_cpu_pct = f[0];
  h.iowait_pct = f[1];
  h.max_temp_c = f[2];
  h.cpu_freq_ratio = f[3];
  h.psi_cpu_some10 = f[4];
  h.psi_mem_some10 = f[5];
  h.psi_io_some10 = f[6];
  h.mem_total_mb = f[7];
  h.mem_available_mb = f[8];
  h.swap_used_mb = f[9];
  h.loadavg_1m = f[10];
  h.disk_free_mb = f[11];
  h.wakeup_jitter_ms = f[12];
  h.clock_jump_ms = f[13];
  h.scan_dt_max_ms = f[14];
  h.d_state_count = d_state;
  h.pgmajfault_delta = pgmaj;
  h.temp_valid = (vflags & (1u << 0)) != 0u;
  h.cpu_freq_valid = (vflags & (1u << 1)) != 0u;
  h.disk_valid = (vflags & (1u << 2)) != 0u;

  std::uint16_t n_cpu = 0u;
  if (!r.pod(n_cpu) || n_cpu > kMaxTopProcs) {
    return false;
  }
  snap.top_cpu.resize(n_cpu);
  for (std::uint16_t i = 0; i < n_cpu; ++i) {
    if (!read_proc_entry(r, snap.top_cpu[i])) {
      return false;
    }
  }
  std::uint16_t n_mem = 0u;
  if (!r.pod(n_mem) || n_mem > kMaxTopProcs) {
    return false;
  }
  snap.top_mem.resize(n_mem);
  for (std::uint16_t i = 0; i < n_mem; ++i) {
    if (!read_proc_entry(r, snap.top_mem[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace

const char* blackbox_trigger_name(BlackboxTrigger reason) {
  switch (reason) {
    case BlackboxTrigger::kNone:
      return "NONE";
    case BlackboxTrigger::kEnterGlobal:
      return "ENTER_GLOBAL";
    case BlackboxTrigger::kEnterLost:
      return "ENTER_LOST";
    case BlackboxTrigger::kWallPhysReject:
      return "WALL_PHYS_REJECT";
    case BlackboxTrigger::kRejectStreak:
      return "REJECT_STREAK";
    case BlackboxTrigger::kExternalRequest:
      return "EXTERNAL_REQUEST";
    case BlackboxTrigger::kGlobalCheckpoint:
      return "GLOBAL_CHECKPOINT";
    case BlackboxTrigger::kEnterDegraded:
      return "ENTER_DEGRADED";
    case BlackboxTrigger::kSensorAnomaly:
      return "SENSOR_ANOMALY";
    case BlackboxTrigger::kCalibAlarm:
      return "CALIB_ALARM";
    case BlackboxTrigger::kGlobalFailure:
      return "GLOBAL_FAILURE";
    case BlackboxTrigger::kMapMatchFailure:
      return "MAP_MATCH_FAILURE";
    case BlackboxTrigger::kMapWriteGuard:
      return "MAP_WRITE_GUARD";
    case BlackboxTrigger::kMapLoopAnomaly:
      return "MAP_LOOP_ANOMALY";
    case BlackboxTrigger::kIoOrSystemError:
      return "IO_OR_SYSTEM_ERROR";
  }
  return "UNKNOWN";
}

const char* blackbox_role_name(BlackboxRole role) {
  switch (role) {
    case BlackboxRole::kUnknown:
      return "unknown";
    case BlackboxRole::kLocalizer:
      return "localizer";
    case BlackboxRole::kMapper:
      return "mapper";
  }
  return "unknown";
}

BlackboxRole parse_blackbox_role(const std::string& role_str) {
  if (role_str == "mapper") {
    return BlackboxRole::kMapper;
  }
  if (role_str == "localizer") {
    return BlackboxRole::kLocalizer;
  }
  return BlackboxRole::kUnknown;
}

BlackboxTrigger default_trigger_for_fault(FaultCode code) {
  switch (code) {
    case FaultCode::kEmptyOrInvalidScan:
    case FaultCode::kTimestampRollback:
    case FaultCode::kOdomUnavailable:
    case FaultCode::kOdomStale:
    case FaultCode::kOdomJump:
    case FaultCode::kImuNonFinite:
    case FaultCode::kImuDtRejected:
    case FaultCode::kGyroBiasSaturated:
    case FaultCode::kLocOdomJumpFallback:
      return BlackboxTrigger::kSensorAnomaly;
    case FaultCode::kCalibOdomScaleDrift:
    case FaultCode::kCalibExtrinsicLoosened:
    case FaultCode::kCalibOdomStraightYawBias:
      return BlackboxTrigger::kCalibAlarm;
    case FaultCode::kLocGateWallPhys:
      return BlackboxTrigger::kWallPhysReject;
    case FaultCode::kLocRejectStreak:
      return BlackboxTrigger::kRejectStreak;
    case FaultCode::kLocEnterDegraded:
      return BlackboxTrigger::kEnterDegraded;
    case FaultCode::kLocEnterLost:
    case FaultCode::kLocGlobalTimeoutEscalatedLost:
      return BlackboxTrigger::kEnterLost;
    case FaultCode::kLocEnterGlobal:
    case FaultCode::kLocKidnapAnomalyTrigger:
      return BlackboxTrigger::kEnterGlobal;
    case FaultCode::kLocGlobalSearchFailed:
    case FaultCode::kLocGlobalSearchTimeout:
    case FaultCode::kLocGlobalWorkerDropped:
      return BlackboxTrigger::kGlobalFailure;
    case FaultCode::kMapMatchFailed:
    case FaultCode::kMapMatchLowScore:
    case FaultCode::kMapMatchLowInlier:
    case FaultCode::kMapMatchLowOverlap:
    case FaultCode::kMapMatchFailureStreak:
    case FaultCode::kMapAnomalousRotJump:
    case FaultCode::kMapPriorFusionSolveFailed:
    case FaultCode::kMapContinuousTimeFailed:
      return BlackboxTrigger::kMapMatchFailure;
    case FaultCode::kMapRapidTurnWriteGuard:
    case FaultCode::kMapWriteBlocked:
      return BlackboxTrigger::kMapWriteGuard;
    case FaultCode::kMapIntensityMultipeakAbstain:
    case FaultCode::kMapIntensityLoopBlockedByObs:
    case FaultCode::kMapLocalLoopPcmRejected:
    case FaultCode::kMapGlobalLoopConsistencyRejected:
    case FaultCode::kMapLoopWorkerDropped:
    case FaultCode::kMapPoseGraphNotConverged:
      return BlackboxTrigger::kMapLoopAnomaly;
    case FaultCode::kManualBlackboxTrigger:
      return BlackboxTrigger::kExternalRequest;
    default:
      return BlackboxTrigger::kIoOrSystemError;
  }
}

FaultSeverity default_trigger_severity(BlackboxTrigger reason) {
  switch (reason) {
    case BlackboxTrigger::kEnterLost:
    case BlackboxTrigger::kEnterGlobal:
    case BlackboxTrigger::kIoOrSystemError:
      return FaultSeverity::kCritical;
    case BlackboxTrigger::kWallPhysReject:
    case BlackboxTrigger::kRejectStreak:
    case BlackboxTrigger::kCalibAlarm:
    case BlackboxTrigger::kGlobalFailure:
    case BlackboxTrigger::kMapMatchFailure:
    case BlackboxTrigger::kExternalRequest:
      return FaultSeverity::kError;
    default:
      return FaultSeverity::kWarn;
  }
}

Scan unpack_scan(const PackedScanRecord& rec) {
  Scan scan;
  const std::size_t n = std::min<std::size_t>(rec.num_points, PackedScanRecord::kMaxPoints);
  scan.points.reserve(n);
  if (rec.has_intensities) {
    scan.intensities.reserve(n);
  }
  for (std::size_t i = 0; i < n; ++i) {
    scan.points.emplace_back(static_cast<double>(rec.xy[i * 2u]),
                             static_cast<double>(rec.xy[i * 2u + 1u]));
    if (rec.has_intensities) {
      scan.intensities.push_back(rec.intensities[i]);
    }
  }
  return scan;
}

bool save_blackbox_bundle(const std::string& path, const BlackboxBundle& bundle) {
  BinaryWriter w;
  w.buf.reserve(4096u + bundle.scans.size() * 4096u + bundle.odoms.size() * 64u);

  bool any_int = false;
  for (const auto& sc : bundle.scans) {
    if (sc.has_intensities && sc.num_points > 0u) {
      any_int = true;
      break;
    }
  }
  std::uint32_t flags = 0u;
  if (any_int) {
    flags |= kFlagHasIntensities;
  }
  if (!bundle.imus.empty()) {
    flags |= kFlagHasImus;
  }
  if (!bundle.config_json.empty()) {
    flags |= kFlagHasConfigJson;
  }
  if (!bundle.sys_snapshots.empty()) {
    flags |= kFlagHasSysSnapshots;
  }

  const std::uint32_t n_odoms =
      static_cast<std::uint32_t>(std::min<std::size_t>(bundle.odoms.size(), kMaxBundleOdoms));
  const std::uint32_t n_imus =
      static_cast<std::uint32_t>(std::min<std::size_t>(bundle.imus.size(), kMaxBundleImus));
  const std::uint32_t n_scans =
      static_cast<std::uint32_t>(std::min<std::size_t>(bundle.scans.size(), kMaxBundleScans));
  const std::uint32_t n_faults =
      static_cast<std::uint32_t>(std::min<std::size_t>(bundle.faults.size(), kMaxBundleFaults));

  w.bytes(kMagic, sizeof(kMagic));
  w.pod(kFormatVersion);
  w.pod(flags);
  w.pod(bundle.trigger_stamp_s);
  const std::uint8_t reason_u8 = static_cast<std::uint8_t>(bundle.reason);
  const std::uint8_t role_u8 = static_cast<std::uint8_t>(bundle.role);
  w.pod(reason_u8);
  w.pod(role_u8);
  w.pod(bundle.seq_id);
  w.pod(n_odoms);
  w.pod(n_imus);
  w.pod(n_scans);
  w.pod(n_faults);

  w.str16(bundle.sw_version.empty() ? version_string() : bundle.sw_version);
  w.str16(bundle.map_hash);
  w.str16(bundle.active_zones);
  w.str16(bundle.config_json);

  for (std::uint32_t i = 0; i < n_odoms; ++i) {
    const auto& od = bundle.odoms[i];
    w.pod(od.stamp_s);
    w.pod(od.odom_pose.x);
    w.pod(od.odom_pose.y);
    w.pod(od.odom_pose.theta);
    w.pod(od.vx);
    w.pod(od.vy);
    w.pod(od.wz);
    w.pod(od.imu_yaw);
    const std::uint8_t has_imu_u8 = od.has_imu ? 1u : 0u;
    w.pod(has_imu_u8);
  }

  for (std::uint32_t i = 0; i < n_imus; ++i) {
    w.pod(bundle.imus[i].stamp_s);
    w.pod(bundle.imus[i].wz);
  }

  for (std::uint32_t i = 0; i < n_scans; ++i) {
    const auto& sc = bundle.scans[i];
    w.pod(sc.stamp_s);
    w.pod(sc.out_pose.x);
    w.pod(sc.out_pose.y);
    w.pod(sc.out_pose.theta);
    const std::uint8_t st_u8 = static_cast<std::uint8_t>(sc.state);
    const std::uint8_t acc_u8 = sc.accepted ? 1u : 0u;
    w.pod(st_u8);
    w.pod(acc_u8);
    w.pod(sc.score);
    w.pod(sc.inlier_ratio);
    const std::int32_t streak_i32 = static_cast<std::int32_t>(sc.reject_streak);
    w.pod(streak_i32);
    w.pod(sc.diag.reject_flags);
    w.pod(sc.diag.raw_score);
    w.pod(sc.diag.raw_inlier);
    w.pod(sc.diag.wall_visibility);
    w.pod(sc.diag.frontier_visibility);
    w.pod(sc.diag.short_ratio);
    w.pod(sc.diag.frontier_ratio);
    w.pod(sc.diag.mahal_dist);
    const std::uint16_t extra_u16 = pack_diag_extra(sc.diag);
    w.pod(extra_u16);
    const std::uint16_t npts = static_cast<std::uint16_t>(
        std::min<std::size_t>(sc.num_points, PackedScanRecord::kMaxPoints));
    const std::uint8_t hint_u8 = (sc.has_intensities && npts > 0u) ? 1u : 0u;
    w.pod(npts);
    w.pod(hint_u8);
    if (npts > 0u) {
      w.bytes(sc.xy.data(), static_cast<std::size_t>(npts) * 2u * sizeof(float));
      if (hint_u8 != 0u) {
        w.bytes(sc.intensities.data(), static_cast<std::size_t>(npts) * sizeof(float));
      }
    }
  }

  for (std::uint32_t i = 0; i < n_faults; ++i) {
    const auto& f = bundle.faults[i];
    w.pod(f.stamp_s);
    const std::uint8_t src_u8 = static_cast<std::uint8_t>(f.source);
    const std::uint8_t sev_u8 = static_cast<std::uint8_t>(f.severity);
    const std::uint16_t code_u16 = static_cast<std::uint16_t>(f.code);
    w.pod(src_u8);
    w.pod(sev_u8);
    w.pod(code_u16);
    w.pod(f.value1);
    w.pod(f.value2);
    w.str16(f.detail_str(), static_cast<std::uint16_t>(FaultEvent::kDetailLen - 1u));
  }

  if ((flags & kFlagHasSysSnapshots) != 0u) {
    const std::uint32_t n_sys = static_cast<std::uint32_t>(
        std::min<std::size_t>(bundle.sys_snapshots.size(), kMaxBundleSysSnapshots));
    w.pod(n_sys);
    for (std::uint32_t i = 0; i < n_sys; ++i) {
      write_sys_snapshot(w, bundle.sys_snapshots[i]);
    }
  }

  const std::uint32_t crc = compute_crc32(w.buf.data(), w.buf.size());
  w.pod(crc);

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    return false;
  }
  ofs.write(reinterpret_cast<const char*>(w.buf.data()),
            static_cast<std::streamsize>(w.buf.size()));
  ofs.flush();
  return ofs.good();
}

bool load_blackbox_bundle(const std::string& path, BlackboxBundle& out_bundle) {
  out_bundle = BlackboxBundle{};
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return false;
  }
  const std::streamoff fsize = ifs.tellg();
  if (fsize < static_cast<std::streamoff>(sizeof(kMagic) + 4u + 4u) ||
      fsize > static_cast<std::streamoff>(512u * 1024u * 1024u)) {
    return false;
  }
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(fsize));
  ifs.seekg(0, std::ios::beg);
  ifs.read(reinterpret_cast<char*>(raw.data()), fsize);
  if (!ifs.good()) {
    return false;
  }

  // 先验证尾部 IEEE CRC32，第一时间拦截任何掉电截断或位翻转损坏
  const std::size_t payload_size = raw.size() - sizeof(std::uint32_t);
  std::uint32_t stored_crc = 0u;
  std::memcpy(&stored_crc, raw.data() + payload_size, sizeof(std::uint32_t));
  const std::uint32_t actual_crc = compute_crc32(raw.data(), payload_size);
  if (stored_crc != actual_crc) {
    log_message(LogLevel::kWarn, "BlackboxRecorder",
                "load_blackbox_bundle CRC32 mismatch in: " + path);
    return false;
  }

  BinaryReader r{raw.data(), payload_size, 0u};
  char magic[8] = {};
  std::uint32_t version = 0u;
  std::uint32_t flags = 0u;
  std::uint8_t reason_u8 = 0u;
  std::uint8_t role_u8 = 0u;
  std::uint32_t n_odoms = 0u;
  std::uint32_t n_imus = 0u;
  std::uint32_t n_scans = 0u;
  std::uint32_t n_faults = 0u;
  if (!r.bytes(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0 ||
      !r.pod(version) || version != kFormatVersion || !r.pod(flags) ||
      !r.pod(out_bundle.trigger_stamp_s) || !r.pod(reason_u8) || !r.pod(role_u8) ||
      !r.pod(out_bundle.seq_id) || !r.pod(n_odoms) || !r.pod(n_imus) || !r.pod(n_scans) ||
      !r.pod(n_faults)) {
    return false;
  }
  if (!std::isfinite(out_bundle.trigger_stamp_s) ||
      reason_u8 > static_cast<std::uint8_t>(BlackboxTrigger::kIoOrSystemError) ||
      role_u8 > static_cast<std::uint8_t>(BlackboxRole::kMapper) || n_odoms > kMaxBundleOdoms ||
      n_imus > kMaxBundleImus || n_scans > kMaxBundleScans || n_faults > kMaxBundleFaults) {
    log_message(LogLevel::kWarn, "BlackboxRecorder",
                "load_blackbox_bundle rejected invalid header in: " + path);
    return false;
  }
  out_bundle.reason = static_cast<BlackboxTrigger>(reason_u8);
  out_bundle.role = static_cast<BlackboxRole>(role_u8);

  if (!r.str16(out_bundle.sw_version) || !r.str16(out_bundle.map_hash) ||
      !r.str16(out_bundle.active_zones) || !r.str16(out_bundle.config_json)) {
    return false;
  }

  // 预分配前按最小序列化字节数校验剩余载荷长度，防止伪造大计数引发 OOM
  constexpr std::size_t kMinOdomBytes =
      5u * sizeof(double) + 3u * sizeof(float) + sizeof(std::uint8_t);
  constexpr std::size_t kMinImuBytes = 2u * sizeof(double);
  constexpr std::size_t kMinScanBytes = 13u * sizeof(double) + sizeof(std::int32_t) +
                                        sizeof(std::uint32_t) + 2u * sizeof(std::uint16_t) +
                                        3u * sizeof(std::uint8_t);
  constexpr std::size_t kMinFaultBytes =
      3u * sizeof(double) + 2u * sizeof(std::uint16_t) + 2u * sizeof(std::uint8_t);
  const std::size_t rem_bytes = (r.pos <= r.size) ? (r.size - r.pos) : 0u;
  const std::size_t min_needed = static_cast<std::size_t>(n_odoms) * kMinOdomBytes +
                                 static_cast<std::size_t>(n_imus) * kMinImuBytes +
                                 static_cast<std::size_t>(n_scans) * kMinScanBytes +
                                 static_cast<std::size_t>(n_faults) * kMinFaultBytes;
  if (min_needed > rem_bytes) {
    return false;
  }
  // 限制单次解码总内存预算（PackedScanRecord 含定长点云数组），防低体积文件触发 OOM
  constexpr std::size_t kMaxBundleRamBytes = 128u * 1024u * 1024u;
  const std::size_t est_ram_bytes =
      static_cast<std::size_t>(n_odoms) * sizeof(PackedOdomRecord) +
      static_cast<std::size_t>(n_imus) * sizeof(PackedImuRecord) +
      static_cast<std::size_t>(n_scans) * sizeof(PackedScanRecord) +
      static_cast<std::size_t>(n_faults) * sizeof(FaultEvent);
  if (est_ram_bytes > kMaxBundleRamBytes) {
    return false;
  }

  out_bundle.odoms.resize(n_odoms);
  for (std::uint32_t i = 0; i < n_odoms; ++i) {
    auto& od = out_bundle.odoms[i];
    std::uint8_t has_imu_u8 = 0u;
    if (!r.pod(od.stamp_s) || !r.pod(od.odom_pose.x) || !r.pod(od.odom_pose.y) ||
        !r.pod(od.odom_pose.theta) || !r.pod(od.vx) || !r.pod(od.vy) || !r.pod(od.wz) ||
        !r.pod(od.imu_yaw) || !r.pod(has_imu_u8)) {
      return false;
    }
    if (!std::isfinite(od.stamp_s) || !std::isfinite(od.odom_pose.x) ||
        !std::isfinite(od.odom_pose.y) || !std::isfinite(od.odom_pose.theta)) {
      return false;
    }
    od.has_imu = (has_imu_u8 != 0u);
  }

  out_bundle.imus.resize(n_imus);
  for (std::uint32_t i = 0; i < n_imus; ++i) {
    auto& im = out_bundle.imus[i];
    if (!r.pod(im.stamp_s) || !r.pod(im.wz) || !std::isfinite(im.stamp_s) ||
        !std::isfinite(im.wz)) {
      return false;
    }
  }

  out_bundle.scans.resize(n_scans);
  for (std::uint32_t i = 0; i < n_scans; ++i) {
    auto& sc = out_bundle.scans[i];
    std::uint8_t st_u8 = 0u;
    std::uint8_t acc_u8 = 0u;
    std::int32_t streak_i32 = 0;
    std::uint16_t extra_u16 = 0u;
    std::uint16_t npts = 0u;
    std::uint8_t hint_u8 = 0u;
    if (!r.pod(sc.stamp_s) || !r.pod(sc.out_pose.x) || !r.pod(sc.out_pose.y) ||
        !r.pod(sc.out_pose.theta) || !r.pod(st_u8) || !r.pod(acc_u8) || !r.pod(sc.score) ||
        !r.pod(sc.inlier_ratio) || !r.pod(streak_i32) || !r.pod(sc.diag.reject_flags) ||
        !r.pod(sc.diag.raw_score) || !r.pod(sc.diag.raw_inlier) ||
        !r.pod(sc.diag.wall_visibility) || !r.pod(sc.diag.frontier_visibility) ||
        !r.pod(sc.diag.short_ratio) || !r.pod(sc.diag.frontier_ratio) ||
        !r.pod(sc.diag.mahal_dist) || !r.pod(extra_u16) || !r.pod(npts) || !r.pod(hint_u8)) {
      return false;
    }
    if (npts > PackedScanRecord::kMaxPoints ||
        st_u8 > static_cast<std::uint8_t>(LocState::GLOBAL) || !std::isfinite(sc.stamp_s) ||
        !std::isfinite(sc.out_pose.x) || !std::isfinite(sc.out_pose.y) ||
        !std::isfinite(sc.out_pose.theta)) {
      return false;
    }
    sc.state = static_cast<LocState>(st_u8);
    sc.accepted = (acc_u8 != 0u);
    sc.reject_streak = static_cast<int>(streak_i32);
    unpack_diag_extra(extra_u16, sc.diag);
    sc.num_points = npts;
    sc.has_intensities = (hint_u8 != 0u);
    if (npts > 0u) {
      if (!r.bytes(sc.xy.data(), static_cast<std::size_t>(npts) * 2u * sizeof(float))) {
        return false;
      }
      if (sc.has_intensities) {
        if (!r.bytes(sc.intensities.data(), static_cast<std::size_t>(npts) * sizeof(float))) {
          return false;
        }
      }
    }
  }

  out_bundle.faults.resize(n_faults);
  for (std::uint32_t i = 0; i < n_faults; ++i) {
    auto& f = out_bundle.faults[i];
    std::uint8_t src_u8 = 0u;
    std::uint8_t sev_u8 = 0u;
    std::uint16_t code_u16 = 0u;
    std::string det;
    if (!r.pod(f.stamp_s) || !r.pod(src_u8) || !r.pod(sev_u8) || !r.pod(code_u16) ||
        !r.pod(f.value1) || !r.pod(f.value2) ||
        !r.str16(det, static_cast<std::uint16_t>(FaultEvent::kDetailLen - 1u))) {
      return false;
    }
    if (!std::isfinite(f.stamp_s) || src_u8 > static_cast<std::uint8_t>(FaultSource::kMapper) ||
        sev_u8 > static_cast<std::uint8_t>(FaultSeverity::kCritical)) {
      return false;
    }
    f.source = static_cast<FaultSource>(src_u8);
    f.severity = static_cast<FaultSeverity>(sev_u8);
    f.code = static_cast<FaultCode>(code_u16);
    f.set_detail(det);
  }

  if ((flags & kFlagHasSysSnapshots) != 0u) {
    std::uint32_t n_sys = 0u;
    if (!r.pod(n_sys) || n_sys > kMaxBundleSysSnapshots) {
      return false;
    }
    out_bundle.sys_snapshots.resize(n_sys);
    for (std::uint32_t i = 0; i < n_sys; ++i) {
      if (!read_sys_snapshot(r, out_bundle.sys_snapshots[i])) {
        return false;
      }
    }
  }
  return r.pos == payload_size;
}

}  // namespace sloc
