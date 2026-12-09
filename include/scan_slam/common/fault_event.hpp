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
// FaultEvent —— 定位与建图全链路统一错误事件模型（零堆分配，固定尺寸）
//
// 被 LocalizerPipeline、MapperPipeline、BlackboxRecorder 与 SlocdsRecorder
// 共同消费，确保凡是定位与建图可识别的错误、门控拒绝、传感器异常、保护触发
// 与 IO/求解失败均可结构化落盘与实时查询。
// ============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace sloc
{

enum class FaultSource : std::uint8_t
{
  kSystem = 0,
  kLocalizer = 1,
  kMapper = 2,
};

enum class FaultSeverity : std::uint8_t
{
  kInfo = 0,
  kWarn = 1,
  kError = 2,
  kCritical = 3,
};

enum class FaultCode : std::uint16_t
{
  kNone = 0,

  // ---- 通用 / 传感器 / 标定 / 录制与黑盒系统 (1..99) ----
  kEmptyOrInvalidScan = 1,
  kTimestampRollback = 2,
  kOdomUnavailable = 3,
  kOdomStale = 4,
  kOdomJump = 5,
  kImuNonFinite = 6,
  kImuDtRejected = 7,
  kGyroBiasSaturated = 8,
  kCalibOdomScaleDrift = 9,
  kCalibExtrinsicLoosened = 10,
  kRecorderDropped = 11,
  kRecorderWriteFailed = 12,
  kBlackboxSnapshotDropped = 13,
  kBlackboxWriteFailed = 14,
  kManualBlackboxTrigger = 15,
  kRosTfExtrinsicFailed = 16,
  kGovThermalThrottle = 17,
  kGovOverloadShedding = 18,
  kGovRunawayThread = 19,
  kGovRssLimitExceeded = 20,
  kSysCpuFreqThrottled = 21,
  kSysIoStall = 22,
  kSysMemoryPressure = 23,
  kSysClockJump = 24,
  kSysDiskLow = 25,
  kCalibOdomStraightYawBias = 26,
  kSysCoreContention = 27,

  // ---- 定位全链路 (100..199) ----
  kLocNoMap = 100,
  kLocMapLoadFailed = 101,
  kLocSemanticZoneLoadFailed = 102,
  kLocZonePatchFailed = 103,
  kLocPosePersistSaveFailed = 104,
  kLocPosePersistLoadFailed = 105,
  kLocGateInvalid = 106,
  kLocGateInlier = 107,
  kLocGateScore = 108,
  kLocGateWallPhys = 109,
  kLocGateCov = 110,
  kLocGateMahal = 111,
  kLocRejectStreak = 112,
  kLocEnterDegraded = 113,
  kLocEnterLost = 114,
  kLocEnterGlobal = 115,
  kLocKidnapAnomalyTrigger = 116,
  kLocGlobalSearchFailed = 117,
  kLocGlobalSearchTimeout = 118,
  kLocGlobalWorkerDropped = 119,
  kLocGlobalTimeoutEscalatedLost = 120,
  kLocEkfUpdateClamped = 121,
  kLocEkfSolveFailed = 122,
  kLocOdomJumpFallback = 123,
  kLocImuScaleAnomaly = 124,

  // ---- 建图全链路 (200..299) ----
  kMapMatchFailed = 200,
  kMapMatchLowScore = 201,
  kMapMatchLowInlier = 202,
  kMapMatchLowOverlap = 203,
  kMapMatchFailureStreak = 204,
  kMapAnomalousRotJump = 205,
  kMapRapidTurnWriteGuard = 206,
  kMapWriteBlocked = 207,
  kMapPriorFusionSolveFailed = 208,
  kMapIntensityMultipeakAbstain = 209,
  kMapIntensityLoopBlockedByObs = 210,
  kMapLocalLoopPcmRejected = 211,
  kMapGlobalLoopConsistencyRejected = 212,
  kMapLoopWorkerDropped = 213,
  kMapPoseGraphNotConverged = 214,
  kMapSaveMapFailed = 215,
  kMapSaveRoiPatchFailed = 216,
  kMapSaveSessionFailed = 217,
  kMapLoadSessionFailed = 218,
  kMapAsyncFinalizeTimeout = 219,
  kMapContinuousTimeFailed = 220,
  kMapImuScaleAnomaly = 221,
};

inline const char * fault_source_name(FaultSource s)
{
  switch (s) {
    case FaultSource::kSystem: return "SYSTEM";
    case FaultSource::kLocalizer: return "LOCALIZER";
    case FaultSource::kMapper: return "MAPPER";
  }
  return "UNKNOWN";
}

inline const char * fault_severity_name(FaultSeverity sev)
{
  switch (sev) {
    case FaultSeverity::kInfo: return "INFO";
    case FaultSeverity::kWarn: return "WARN";
    case FaultSeverity::kError: return "ERROR";
    case FaultSeverity::kCritical: return "CRITICAL";
  }
  return "UNKNOWN";
}

inline const char * fault_code_name(FaultCode code)
{
  switch (code) {
    case FaultCode::kNone: return "NONE";
    case FaultCode::kEmptyOrInvalidScan: return "EMPTY_OR_INVALID_SCAN";
    case FaultCode::kTimestampRollback: return "TIMESTAMP_ROLLBACK";
    case FaultCode::kOdomUnavailable: return "ODOM_UNAVAILABLE";
    case FaultCode::kOdomStale: return "ODOM_STALE";
    case FaultCode::kOdomJump: return "ODOM_JUMP";
    case FaultCode::kImuNonFinite: return "IMU_NON_FINITE";
    case FaultCode::kImuDtRejected: return "IMU_DT_REJECTED";
    case FaultCode::kGyroBiasSaturated: return "GYRO_BIAS_SATURATED";
    case FaultCode::kCalibOdomScaleDrift: return "CALIB_ODOM_SCALE_DRIFT";
    case FaultCode::kCalibExtrinsicLoosened: return "CALIB_EXTRINSIC_LOOSENED";
    case FaultCode::kRecorderDropped: return "RECORDER_DROPPED";
    case FaultCode::kRecorderWriteFailed: return "RECORDER_WRITE_FAILED";
    case FaultCode::kBlackboxSnapshotDropped: return "BLACKBOX_SNAPSHOT_DROPPED";
    case FaultCode::kBlackboxWriteFailed: return "BLACKBOX_WRITE_FAILED";
    case FaultCode::kManualBlackboxTrigger: return "MANUAL_BLACKBOX_TRIGGER";
    case FaultCode::kRosTfExtrinsicFailed: return "ROS_TF_EXTRINSIC_FAILED";
    case FaultCode::kGovThermalThrottle: return "GOV_THERMAL_THROTTLE";
    case FaultCode::kGovOverloadShedding: return "GOV_OVERLOAD_SHEDDING";
    case FaultCode::kGovRunawayThread: return "GOV_RUNAWAY_THREAD";
    case FaultCode::kGovRssLimitExceeded: return "GOV_RSS_LIMIT_EXCEEDED";
    case FaultCode::kSysCpuFreqThrottled: return "SYS_CPU_FREQ_THROTTLED";
    case FaultCode::kSysIoStall: return "SYS_IO_STALL";
    case FaultCode::kSysMemoryPressure: return "SYS_MEMORY_PRESSURE";
    case FaultCode::kSysClockJump: return "SYS_CLOCK_JUMP";
    case FaultCode::kSysDiskLow: return "SYS_DISK_LOW";
    case FaultCode::kCalibOdomStraightYawBias: return "CALIB_ODOM_STRAIGHT_YAW_BIAS";
    case FaultCode::kSysCoreContention: return "SYS_CORE_CONTENTION";
    case FaultCode::kLocNoMap: return "LOC_NO_MAP";
    case FaultCode::kLocMapLoadFailed: return "LOC_MAP_LOAD_FAILED";
    case FaultCode::kLocSemanticZoneLoadFailed: return "LOC_SEMANTIC_ZONE_LOAD_FAILED";
    case FaultCode::kLocZonePatchFailed: return "LOC_ZONE_PATCH_FAILED";
    case FaultCode::kLocPosePersistSaveFailed: return "LOC_POSE_PERSIST_SAVE_FAILED";
    case FaultCode::kLocPosePersistLoadFailed: return "LOC_POSE_PERSIST_LOAD_FAILED";
    case FaultCode::kLocGateInvalid: return "LOC_GATE_INVALID";
    case FaultCode::kLocGateInlier: return "LOC_GATE_INLIER";
    case FaultCode::kLocGateScore: return "LOC_GATE_SCORE";
    case FaultCode::kLocGateWallPhys: return "LOC_GATE_WALL_PHYS";
    case FaultCode::kLocGateCov: return "LOC_GATE_COV";
    case FaultCode::kLocGateMahal: return "LOC_GATE_MAHAL";
    case FaultCode::kLocRejectStreak: return "LOC_REJECT_STREAK";
    case FaultCode::kLocEnterDegraded: return "LOC_ENTER_DEGRADED";
    case FaultCode::kLocEnterLost: return "LOC_ENTER_LOST";
    case FaultCode::kLocEnterGlobal: return "LOC_ENTER_GLOBAL";
    case FaultCode::kLocKidnapAnomalyTrigger: return "LOC_KIDNAP_ANOMALY_TRIGGER";
    case FaultCode::kLocGlobalSearchFailed: return "LOC_GLOBAL_SEARCH_FAILED";
    case FaultCode::kLocGlobalSearchTimeout: return "LOC_GLOBAL_SEARCH_TIMEOUT";
    case FaultCode::kLocGlobalWorkerDropped: return "LOC_GLOBAL_WORKER_DROPPED";
    case FaultCode::kLocGlobalTimeoutEscalatedLost: return "LOC_GLOBAL_TIMEOUT_ESCALATED_LOST";
    case FaultCode::kLocEkfUpdateClamped: return "LOC_EKF_UPDATE_CLAMPED";
    case FaultCode::kLocEkfSolveFailed: return "LOC_EKF_SOLVE_FAILED";
    case FaultCode::kLocOdomJumpFallback: return "LOC_ODOM_JUMP_FALLBACK";
    case FaultCode::kLocImuScaleAnomaly: return "LOC_IMU_SCALE_ANOMALY";
    case FaultCode::kMapMatchFailed: return "MAP_MATCH_FAILED";
    case FaultCode::kMapMatchLowScore: return "MAP_MATCH_LOW_SCORE";
    case FaultCode::kMapMatchLowInlier: return "MAP_MATCH_LOW_INLIER";
    case FaultCode::kMapMatchLowOverlap: return "MAP_MATCH_LOW_OVERLAP";
    case FaultCode::kMapMatchFailureStreak: return "MAP_MATCH_FAILURE_STREAK";
    case FaultCode::kMapAnomalousRotJump: return "MAP_ANOMALOUS_ROT_JUMP";
    case FaultCode::kMapRapidTurnWriteGuard: return "MAP_RAPID_TURN_WRITE_GUARD";
    case FaultCode::kMapWriteBlocked: return "MAP_WRITE_BLOCKED";
    case FaultCode::kMapPriorFusionSolveFailed: return "MAP_PRIOR_FUSION_SOLVE_FAILED";
    case FaultCode::kMapIntensityMultipeakAbstain: return "MAP_INTENSITY_MULTIPEAK_ABSTAIN";
    case FaultCode::kMapIntensityLoopBlockedByObs: return "MAP_INTENSITY_LOOP_BLOCKED_BY_OBS";
    case FaultCode::kMapLocalLoopPcmRejected: return "MAP_LOCAL_LOOP_PCM_REJECTED";
    case FaultCode::kMapGlobalLoopConsistencyRejected:
      return "MAP_GLOBAL_LOOP_CONSISTENCY_REJECTED";
    case FaultCode::kMapLoopWorkerDropped: return "MAP_LOOP_WORKER_DROPPED";
    case FaultCode::kMapPoseGraphNotConverged: return "MAP_POSE_GRAPH_NOT_CONVERGED";
    case FaultCode::kMapSaveMapFailed: return "MAP_SAVE_MAP_FAILED";
    case FaultCode::kMapSaveRoiPatchFailed: return "MAP_SAVE_ROI_PATCH_FAILED";
    case FaultCode::kMapSaveSessionFailed: return "MAP_SAVE_SESSION_FAILED";
    case FaultCode::kMapLoadSessionFailed: return "MAP_LOAD_SESSION_FAILED";
    case FaultCode::kMapAsyncFinalizeTimeout: return "MAP_ASYNC_FINALIZE_TIMEOUT";
    case FaultCode::kMapContinuousTimeFailed: return "MAP_CONTINUOUS_TIME_FAILED";
    case FaultCode::kMapImuScaleAnomaly: return "MAP_IMU_SCALE_ANOMALY";
  }
  return "UNKNOWN";
}

struct FaultEvent
{
  static constexpr std::size_t kDetailLen = 96u;

  double stamp_s{0.0};
  FaultSource source{FaultSource::kSystem};
  FaultSeverity severity{FaultSeverity::kWarn};
  FaultCode code{FaultCode::kNone};
  double value1{0.0};
  double value2{0.0};
  std::array<char, kDetailLen> detail{};

  void set_detail(const char * text)
  {
    detail.fill('\0');
    if (text == nullptr) {
      return;
    }
    std::size_t out = 0u;
    for (std::size_t i = 0u; text[i] != '\0' && out + 1u < kDetailLen; ++i) {
      const unsigned char c = static_cast<unsigned char>(text[i]);
      if (c == '\r' || c == '\n' || c == '\t') {
        detail[out++] = ' ';
      } else if (c >= 0x20u) {
        detail[out++] = static_cast<char>(c);
      }
    }
    detail[out] = '\0';
  }

  void set_detail(const std::string & text)
  {
    set_detail(text.c_str());
  }

  std::string detail_str() const
  {
    const char * p = detail.data();
    const void * nul = std::memchr(p, '\0', kDetailLen);
    const std::size_t len = (nul == nullptr) ? kDetailLen :
      static_cast<std::size_t>(static_cast<const char *>(nul) - p);
    return std::string(p, len);
  }
};

inline FaultEvent make_fault(
  double stamp_s,
  FaultSource source,
  FaultSeverity severity,
  FaultCode code,
  double value1 = 0.0,
  double value2 = 0.0,
  const std::string & detail = "")
{
  FaultEvent ev;
  ev.stamp_s = std::isfinite(stamp_s) ? stamp_s : 0.0;
  ev.source = source;
  ev.severity = severity;
  ev.code = code;
  ev.value1 = std::isfinite(value1) ? value1 : 0.0;
  ev.value2 = std::isfinite(value2) ? value2 : 0.0;
  if (!detail.empty()) {
    ev.set_detail(detail);
  }
  return ev;
}

}  // namespace sloc
