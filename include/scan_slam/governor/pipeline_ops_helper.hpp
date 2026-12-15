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
// pipeline_ops_helper —— 定位与建图双流水线共用的资源治理、遥测与控制面辅助函数
//
// 消除 LocalizerPipeline 与 MapperPipeline 之间重复的治理器回调绑定、6 维健康
// 故障映射、SYS_DISK_LOW 自动停录、kSysStat 填充以及 UDS JSON 格式化逻辑。
// ============================================================================
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <sstream>
#include <string>

#include "scan_slam/common/blackbox_recorder.hpp"
#include "scan_slam/common/fault_event.hpp"
#include "scan_slam/common/slocds_recorder.hpp"
#include "scan_slam/governor/governor.hpp"

namespace sloc
{

using EmitFaultFn = std::function<void(const FaultEvent & ev, bool trigger_blackbox)>;

// 若 disk_watch_path 为默认 "/tmp" 且配置了黑匣子目录，自动解析其最近存在的真实挂载目录
std::string resolve_disk_watch_path(
  const std::string & current_watch_path,
  const std::string & blackbox_output_dir);

// 为定位/建图流水线统一绑定 ResourceGovernor 回调（主动降载、故障映射、磁盘停录与快照落盘）
void wire_pipeline_governor(
  gov::ResourceGovernor & governor,
  FaultSource fault_source,
  std::atomic<int> & shed_level_out,
  const std::atomic<double> & latest_scan_stamp_s,
  const std::shared_ptr<BlackboxRecorder> & blackbox,
  SlocdsRecorder & recorder,
  EmitFaultFn emit_fault_fn);

// 将 ResourceGovernor 最新状态与 6 维整机健康指标写入 SLOCRAW1 RecordedSysStat
void populate_sys_stat_from_governor(
  const gov::GovernorStatus & gst,
  RecordedSysStat & st);

// 向 UDS status JSON 追加资源治理与 6 维整机健康字段
void append_governor_status_json(
  std::ostringstream & oss,
  bool governor_enabled,
  const gov::GovernorStatus & gst,
  bool enable_active_shedding);

// 格式化 UDS cmd=="sys_procs" 响应 JSON（支持 refresh 同步抓拍）
std::string format_sys_procs_json(
  gov::ResourceGovernor * governor,
  const std::string & req_json);

// 格式化 UDS cmd=="faults" 响应 JSON
std::string format_faults_json_str(
  const std::deque<FaultEvent> & recent_faults,
  std::uint64_t total_faults);

}  // namespace sloc
