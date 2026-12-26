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

// ============================================================================
// scan_localizer_dataset_eval —— 零 ROS 依赖定位离线 1:1 回放与实机时序模拟工具
//
// 消费 SLOCRAW1 无损录制包（含由 SLOCBB03 黑匣子导出的包）与标准 YAML/PGM 地图，
// 支持极速确定性回放与实机时序模拟回放（--realtime / --rate / --drop-late），
// 按真实时间戳交错推进里程计、IMU 与激光帧，并支持 --control-sock 接入 TUI 实时观测。
// ============================================================================
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/replay_pacer.hpp"
#include "scan_slam/common/slocds_recorder.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/localizer/localizer_pipeline.hpp"

namespace
{

const char * loc_state_str(sloc::LocState st)
{
  switch (st) {
    case sloc::LocState::UNINIT: return "UNINIT";
    case sloc::LocState::TRACKING: return "TRACKING";
    case sloc::LocState::DEGRADED: return "DEGRADED";
    case sloc::LocState::LOST: return "LOST";
    case sloc::LocState::GLOBAL: return "GLOBAL";
  }
  return "UNKNOWN";
}

void print_usage(const char * prog)
{
  std::cerr
    << "Usage: " << prog
    << " --input <rec.slocraw> (--map <map.yaml> | --ssmap <session.ssmap>) [options]\n"
    << "Options:\n"
    << "  --ssmap <session.ssmap>   Unified .ssmap v2 submap atlas (auto-enables IESKF)\n"
    << "  --zones <zones.json>      Optional semantic zones JSON\n"
    << "  --matcher <name>          Matcher name (composed|likelihood|ndt|icp)\n"
    << "  --init-x <m>              Initial pose X (overrides recorded first pose)\n"
    << "  --init-y <m>              Initial pose Y\n"
    << "  --init-theta <rad>        Initial pose theta\n"
    << "  --global-init             Start with global relocalization instead of initial pose\n"
    << "  --start-frame <idx>       Start replay at scan index <idx> (default 0)\n"
    << "  --max-frames <count>      Limit the input window to this many scans\n"
    << "  --global-budget-ms <ms>   Global search budget in ms (0 for unbounded replay)\n"
    << "  --global-timeout-scans <n>   Scans before GLOBAL transitions to LOST (0 disables)\n"
    << "  --recover-confirm-frames <n> Successful frames required for tracking recovery\n"
    << "  --ieskf                   Enable 2D IESKF fast-path tracking\n"
    << "  --no-ieskf                Disable 2D IESKF fast-path tracking (default)\n"
    << "  --lifelong                Enable sliding temporary session submap for changes\n"
    << "  --log-stderr              Forward core log_message (incl. GLOBAL_RESULT) to stderr\n"
    << "  --realtime                Simulate 1x real-machine sensor timing (--rate 1.0)\n"
    << "  --rate <mult>             Playback speed multiplier (<=0 AFAP, 1.0 realtime, 2.0 2x)\n"
    << "  --max-gap-s <sec>         Clamp abnormal inter-event gaps in realtime mode (default 2.0)\n"
    << "  --drop-late               Drop late scans like SensorDataQoS KeepLast(1) under load\n"
    << "  --async                   Enable async global worker (default on in realtime mode)\n"
    << "  --sync                    Force synchronous deterministic global worker\n"
    << "  --control-sock <path>     Expose UDS control socket for live scan_slam_ctl TUI\n"
    << "  --enable-governor         Enable ResourceGovernor during simulated realtime run\n"
    << "  --algo-csv <out.csv>      Export per-frame replay CSV for inspect_recording.py diff\n"
    << "  --summary-json <out.json> Write JSON replay summary\n";
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc > 1 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v")) {
    std::cout << sloc::version_banner() << "\n";
    return 0;
  }
  std::string input_path;
  std::string map_yaml;
  std::string ssmap_path;
  std::string zones_path;
  std::string matcher_name;
  std::string algo_csv_path;
  std::string summary_json_path;
  std::string control_sock_path;
  bool has_init_pose = false;
  bool global_init = false;
  int ieskf_override = -1;  // -1: auto (on for --ssmap, off for --map), 0: off, 1: on
  bool enable_lifelong = false;
  bool enable_log_stderr = false;
  std::size_t start_frame = 0u;
  std::size_t max_frames = 0u;
  sloc::PipelineConfig pcfg;
  bool enable_governor = false;
  int async_override = -1;  // -1: auto (true if paced else false), 0: sync, 1: async
  sloc::ReplayPacerConfig pacer_cfg;
  sloc::Pose2 init_pose{};

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](std::string & out) -> bool {
        if (i + 1 >= argc) {return false;}
        out = argv[++i];
        return true;
      };
    if (arg == "--input") {
      if (!need_val(input_path)) {print_usage(argv[0]); return 2;}
    } else if (arg == "--map") {
      if (!need_val(map_yaml)) {print_usage(argv[0]); return 2;}
    } else if (arg == "--ssmap") {
      if (!need_val(ssmap_path)) {print_usage(argv[0]); return 2;}
    } else if (arg == "--zones") {
      if (!need_val(zones_path)) {print_usage(argv[0]); return 2;}
    } else if (arg == "--matcher") {
      if (!need_val(matcher_name)) {print_usage(argv[0]); return 2;}
    } else if (arg == "--init-x") {
      std::string v;
      if (!need_val(v)) {print_usage(argv[0]); return 2;}
      init_pose.x = std::stod(v);
      has_init_pose = true;
    } else if (arg == "--init-y") {
      std::string v;
      if (!need_val(v)) {print_usage(argv[0]); return 2;}
      init_pose.y = std::stod(v);
      has_init_pose = true;
    } else if (arg == "--init-theta") {
      std::string v;
      if (!need_val(v)) {print_usage(argv[0]); return 2;}
      init_pose.theta = std::stod(v);
      has_init_pose = true;
    } else if (arg == "--global-init") {
      global_init = true;
    } else if (arg == "--ieskf") {
      ieskf_override = 1;
    } else if (arg == "--no-ieskf") {
      ieskf_override = 0;
    } else if (arg == "--lifelong") {
      enable_lifelong = true;
    } else if (arg == "--log-stderr") {
      enable_log_stderr = true;
    } else if (arg == "--start-frame" || arg == "--max-frames" ||
      arg == "--global-budget-ms" || arg == "--global-timeout-scans" ||
      arg == "--recover-confirm-frames")
    {
      std::string v;
      if (!need_val(v)) {print_usage(argv[0]); return 2;}
      std::size_t value = 0;
      const auto parsed = std::from_chars(v.data(), v.data() + v.size(), value);
      if (parsed.ec != std::errc{} || parsed.ptr != v.data() + v.size() ||
        ((arg == "--max-frames" || arg == "--recover-confirm-frames") && value == 0u) ||
        ((arg == "--global-timeout-scans" || arg == "--recover-confirm-frames") &&
        value > static_cast<std::size_t>(std::numeric_limits<int>::max())))
      {
        std::cerr << "Invalid " << arg << " value: " << v << "\n";
        return 2;
      }
      if (arg == "--start-frame") {
        start_frame = value;
      } else if (arg == "--max-frames") {
        max_frames = value;
      } else if (arg == "--global-timeout-scans") {
        pcfg.core.global_timeout_scans = static_cast<int>(value);
      } else if (arg == "--recover-confirm-frames") {
        pcfg.core.recover_confirm_frames = static_cast<int>(value);
      } else {
        pcfg.global_worker.max_time_ms = static_cast<double>(value);
      }
    } else if (arg == "--realtime") {
      pacer_cfg.rate = 1.0;
    } else if (arg == "--rate") {
      std::string v;
      if (!need_val(v)) {print_usage(argv[0]); return 2;}
      pacer_cfg.rate = std::stod(v);
    } else if (arg == "--max-gap-s") {
      std::string v;
      if (!need_val(v)) {print_usage(argv[0]); return 2;}
      pacer_cfg.max_gap_s = std::stod(v);
    } else if (arg == "--drop-late") {
      pacer_cfg.drop_late_scans = true;
    } else if (arg == "--async") {
      async_override = 1;
    } else if (arg == "--sync") {
      async_override = 0;
    } else if (arg == "--control-sock") {
      if (!need_val(control_sock_path)) {print_usage(argv[0]); return 2;}
    } else if (arg == "--enable-governor") {
      enable_governor = true;
    } else if (arg == "--algo-csv") {
      if (!need_val(algo_csv_path)) {print_usage(argv[0]); return 2;}
    } else if (arg == "--summary-json") {
      if (!need_val(summary_json_path)) {print_usage(argv[0]); return 2;}
    } else if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  if (input_path.empty() || (map_yaml.empty() && ssmap_path.empty())) {
    print_usage(argv[0]);
    return 2;
  }
  const bool enable_ieskf = (ieskf_override >= 0) ? (ieskf_override == 1) : !ssmap_path.empty();

  sloc::SlocRawDataset ds;
  std::string err;
  if (!sloc::read_slocraw_file(input_path, ds, err)) {
    std::cerr << "Failed to read SLOCRAW1 input: " << err << "\n";
    return 1;
  }

  sloc::ReplayPacer pacer(pacer_cfg);
  const bool use_async = (async_override >= 0) ? (async_override == 1) : pacer.enabled();

  pcfg.blackbox.enabled = false;
  pcfg.enable_resource_governor = enable_governor;
  pcfg.core.enable_ieskf_tracking = enable_ieskf;
  pcfg.core.enable_lifelong_session_submap = enable_lifelong;
  pcfg.global_async = use_async;
  pcfg.control_socket_path = control_sock_path;
  if (!matcher_name.empty()) {
    pcfg.matcher_name = matcher_name;
  }

  std::mutex log_mtx;
  if (enable_log_stderr) {
    sloc::set_log_callback(
      [&log_mtx](sloc::LogLevel level, const char * tag, const std::string & msg) {
        const char * lv = "INFO";
        if (level == sloc::LogLevel::kDebug) {
          lv = "DEBUG";
        } else if (level == sloc::LogLevel::kWarn) {
          lv = "WARN";
        } else if (level == sloc::LogLevel::kError) {
          lv = "ERROR";
        }
        std::lock_guard<std::mutex> lk(log_mtx);
        std::cerr << "[" << lv << "][" << (tag != nullptr ? tag : "core") << "] "
                  << msg << "\n";
      });
  }
  struct LogResetGuard
  {
    ~LogResetGuard() {sloc::set_log_callback(nullptr);}
  } log_guard;

  sloc::LocalizerPipeline pipe(pcfg);
  if (!ssmap_path.empty()) {
    if (!pipe.load_ssmap(ssmap_path, false, zones_path)) {
      std::cerr << "Failed to load .ssmap: " << ssmap_path << "\n";
      return 1;
    }
  } else if (!pipe.load_map_yaml(map_yaml, false, zones_path)) {
    std::cerr << "Failed to load map YAML: " << map_yaml << "\n";
    return 1;
  }

  if (start_frame >= ds.scans.size()) {
    std::cerr << "--start-frame " << start_frame << " out of range (scans="
              << ds.scans.size() << ")\n";
    return 2;
  }
  const auto end_frame = max_frames == 0u ? ds.scans.size() :
    start_frame + std::min(max_frames, ds.scans.size() - start_frame);
  const double start_stamp_s = ds.scans[start_frame].stamp_s;
  if (global_init) {
    (void)pipe.request_global(true, start_stamp_s);
  } else if (has_init_pose) {
    pipe.set_initial_pose(init_pose);
  } else if (start_frame < ds.localizer_results.size()) {
    pipe.set_initial_pose(ds.localizer_results[start_frame].pose);
  } else if (!ds.localizer_results.empty()) {
    pipe.set_initial_pose(ds.localizer_results.front().pose);
  } else {
    pipe.set_initial_pose(sloc::Pose2{0.0, 0.0, 0.0});
  }

  std::ofstream csv_ofs;
  if (!algo_csv_path.empty()) {
    csv_ofs.open(algo_csv_path, std::ios::trunc);
    if (!csv_ofs.is_open()) {
      std::cerr << "Failed to open --algo-csv output: " << algo_csv_path << "\n";
      return 1;
    }
    csv_ofs
      << "stamp_s,pose_x,pose_y,pose_theta,m2o_x,m2o_y,m2o_theta,"
      << "score,inlier_ratio,raw_score,raw_inlier,wall_visibility,frontier_visibility,"
      << "short_ratio,frontier_ratio,mahal_dist,match_cpu_ms,gyro_bias,"
      << "reject_streak,reject_flags,state,accepted,fine_on,odom_jump,kidnap_triggered,"
      << "ekf_solve_failed,ekf_update_clamped,gyro_bias_saturated,global_timeout_lost,"
      << "record_lag_ms,scan_wall_ms,ieskf_fallback_frames\n";
    csv_ofs << std::fixed << std::setprecision(6);
  }

  const auto t_wall_0 = std::chrono::steady_clock::now();
  std::size_t odom_idx = 0u;
  std::size_t imu_idx = 0u;
  if (start_frame > 0u) {
    while (odom_idx < ds.odoms.size() && ds.odoms[odom_idx].stamp_s < start_stamp_s) {
      ++odom_idx;
    }
    while (imu_idx < ds.imus.size() && ds.imus[imu_idx].stamp_s < start_stamp_s) {
      ++imu_idx;
    }
  }
  std::size_t n_frames = 0u;
  std::size_t n_accepted = 0u;
  std::size_t n_tracking = 0u;
  std::size_t n_degraded = 0u;
  std::size_t n_lost = 0u;
  std::size_t n_global = 0u;
  int first_tracking_frame = -1;
  double first_tracking_wall_ms = -1.0;
  double score_sum = 0.0;
  double inlier_sum = 0.0;
  std::vector<double> cpu_ms_list;
  cpu_ms_list.reserve(end_frame - start_frame);

  for (std::size_t si = start_frame; si < end_frame; ++si) {
    const auto & sc = ds.scans[si];
    // Chronologically interleave Odom and IMU samples arriving up to sc.stamp_s.
    while (true) {
      const bool has_od = odom_idx < ds.odoms.size() && ds.odoms[odom_idx].stamp_s <= sc.stamp_s;
      const bool has_im = imu_idx < ds.imus.size() && ds.imus[imu_idx].stamp_s <= sc.stamp_s;
      if (!has_od && !has_im) {
        break;
      }
      if (has_od && (!has_im || ds.odoms[odom_idx].stamp_s <= ds.imus[imu_idx].stamp_s)) {
        const auto & od = ds.odoms[odom_idx++];
        (void)pacer.wait_for(od.stamp_s, false);
        pipe.push_odom(od.stamp_s, od.pose, od.vx, od.vy, od.wz);
      } else {
        const auto & im = ds.imus[imu_idx++];
        (void)pacer.wait_for(im.stamp_s, false);
        (void)pipe.push_imu_gyro(im.stamp_s, im.wz);
      }
    }

    if (si + 1u < end_frame && pacer.should_drop_scan(ds.scans[si + 1u].stamp_s)) {
      continue;
    }
    const double lag_ms = pacer.wait_for(sc.stamp_s, true);
    const auto scan_start = std::chrono::steady_clock::now();

    double scan_ms = 0.0;
    const sloc::CoreOutput out = sc.have_odom ?
      pipe.process_scan_with_odom(sc.stamp_s, sc.scan, true, sc.odom_pose, false, &scan_ms) :
      pipe.process_scan(sc.stamp_s, sc.scan, sc.rel_times_s);
    const auto diag = pipe.diagnostics_snapshot(&out);
    const auto scan_wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - scan_start).count();

    ++n_frames;
    if (out.accepted) {++n_accepted;}
    if (out.state == sloc::LocState::TRACKING) {
      ++n_tracking;
      if (first_tracking_frame < 0) {
        first_tracking_frame = static_cast<int>(n_frames - 1u);
        first_tracking_wall_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_wall_0).count();
      }
    } else if (out.state == sloc::LocState::DEGRADED) {
      ++n_degraded;
    } else if (out.state == sloc::LocState::LOST) {++n_lost;} else if (out.state == sloc::LocState::GLOBAL) {
      ++n_global;
    }
    score_sum += out.score;
    inlier_sum += out.inlier_ratio;
    cpu_ms_list.push_back(diag.match_cpu_ms > 0.0 ? diag.match_cpu_ms : scan_ms);

    if (csv_ofs.is_open()) {
      csv_ofs
        << sc.stamp_s << ','
        << out.pose.x << ',' << out.pose.y << ',' << out.pose.theta << ','
        << diag.map_to_odom.x << ',' << diag.map_to_odom.y << ',' << diag.map_to_odom.theta << ','
        << out.score << ',' << out.inlier_ratio << ','
        << out.diag.raw_score << ',' << out.diag.raw_inlier << ','
        << out.diag.wall_visibility << ',' << out.diag.frontier_visibility << ','
        << out.diag.short_ratio << ',' << out.diag.frontier_ratio << ','
        << out.diag.mahal_dist << ',' << diag.match_cpu_ms << ',' << diag.gyro_bias << ','
        << out.reject_streak << ',' << out.diag.reject_flags << ','
        << loc_state_str(out.state) << ','
        << (out.accepted ? 1 : 0) << ','
        << (diag.fine_on ? 1 : 0) << ','
        << (out.diag.odom_jump ? 1 : 0) << ','
        << (out.diag.kidnap_triggered ? 1 : 0) << ','
        << (out.diag.ekf_solve_failed ? 1 : 0) << ','
        << (out.diag.ekf_update_clamped ? 1 : 0) << ','
        << (out.diag.gyro_bias_saturated ? 1 : 0) << ','
        << (out.diag.global_timeout_lost ? 1 : 0) << ','
        << lag_ms << ',' << scan_wall_ms << ',' << diag.ieskf_fallback_frames << '\n';
    }
  }

  const double wall_elapsed_s = std::chrono::duration<double>(
    std::chrono::steady_clock::now() - t_wall_0).count();
  const auto final_diag = pipe.diagnostics_snapshot(nullptr);
  const auto & pstats = pacer.stats();
  const double acc_pct = n_frames > 0u ? (100.0 * static_cast<double>(n_accepted) / n_frames) : 0.0;
  const double mean_score = n_frames > 0u ? (score_sum / static_cast<double>(n_frames)) : 0.0;
  const double mean_inlier = n_frames > 0u ? (inlier_sum / static_cast<double>(n_frames)) : 0.0;
  double mean_cpu_ms = 0.0;
  double p50_cpu_ms = 0.0;
  double p90_cpu_ms = 0.0;
  double p95_cpu_ms = 0.0;
  double p99_cpu_ms = 0.0;
  if (!cpu_ms_list.empty()) {
    for (double v : cpu_ms_list) {mean_cpu_ms += v;}
    mean_cpu_ms /= static_cast<double>(cpu_ms_list.size());
    std::sort(cpu_ms_list.begin(), cpu_ms_list.end());
    auto pct = [&](double q) {
        const std::size_t idx = std::min(
          cpu_ms_list.size() - 1u,
          static_cast<std::size_t>(std::floor(q * static_cast<double>(cpu_ms_list.size()))));
        return cpu_ms_list[idx];
      };
    p50_cpu_ms = pct(0.50);
    p90_cpu_ms = pct(0.90);
    p95_cpu_ms = pct(0.95);
    p99_cpu_ms = pct(0.99);
  }

  std::cout << std::fixed << std::setprecision(4)
            << "Localizer replay complete: frames=" << n_frames
            << " accepted=" << n_accepted << " (" << std::setprecision(1) << acc_pct << "%)"
            << " tracking=" << n_tracking << " degraded=" << n_degraded
            << " lost=" << n_lost << " global=" << n_global
            << std::setprecision(4) << " mean_score=" << mean_score
            << " mean_inlier=" << mean_inlier
            << std::setprecision(2) << " mean_cpu_ms=" << mean_cpu_ms
            << " p50_cpu_ms=" << p50_cpu_ms
            << " p90_cpu_ms=" << p90_cpu_ms
            << " p95_cpu_ms=" << p95_cpu_ms
            << " p99_cpu_ms=" << p99_cpu_ms
            << " ieskf=" << (enable_ieskf ? "on" : "off")
            << " ieskf_direct=" << final_diag.ieskf_direct_frames
            << " ieskf_fallback=" << final_diag.ieskf_fallback_frames
            << " submap_ieskf=" << final_diag.submap_ieskf_frames
            << " lifelong_sess=" << final_diag.lifelong_session_frames
            << " first_trk_f=" << first_tracking_frame
            << " first_trk_ms=" << first_tracking_wall_ms
            << " rate=" << pacer.rate()
            << " wall_s=" << wall_elapsed_s
            << " overruns=" << pstats.overruns
            << " max_lag_ms=" << pstats.max_lag_ms
            << " dropped_late=" << pstats.dropped_late_scans
            << " worker_dropped=" << final_diag.worker_dropped << "\n";

  if (!summary_json_path.empty()) {
    std::ofstream jfs(summary_json_path, std::ios::trunc);
    if (!jfs.is_open()) {
      std::cerr << "Failed to open --summary-json output: " << summary_json_path << "\n";
      return 1;
    }
    jfs << std::fixed << std::setprecision(4)
        << "{\n"
        << "  \"frames\": " << n_frames << ",\n"
        << "  \"accepted\": " << n_accepted << ",\n"
        << "  \"acceptance_pct\": " << acc_pct << ",\n"
        << "  \"tracking\": " << n_tracking << ",\n"
        << "  \"degraded\": " << n_degraded << ",\n"
        << "  \"lost\": " << n_lost << ",\n"
        << "  \"global\": " << n_global << ",\n"
        << "  \"mean_score\": " << mean_score << ",\n"
        << "  \"mean_inlier\": " << mean_inlier << ",\n"
        << "  \"mean_cpu_ms\": " << mean_cpu_ms << ",\n"
        << "  \"p50_cpu_ms\": " << p50_cpu_ms << ",\n"
        << "  \"p90_cpu_ms\": " << p90_cpu_ms << ",\n"
        << "  \"p95_cpu_ms\": " << p95_cpu_ms << ",\n"
        << "  \"p99_cpu_ms\": " << p99_cpu_ms << ",\n"
        << "  \"enable_ieskf_tracking\": " << (enable_ieskf ? "true" : "false") << ",\n"
        << "  \"ieskf_direct_frames\": " << final_diag.ieskf_direct_frames << ",\n"
        << "  \"ieskf_fallback_frames\": " << final_diag.ieskf_fallback_frames << ",\n"
        << "  \"submap_ieskf_frames\": " << final_diag.submap_ieskf_frames << ",\n"
        << "  \"lifelong_session_frames\": " << final_diag.lifelong_session_frames << ",\n"
        << "  \"atlas_submap_count\": " << final_diag.atlas_submap_count << ",\n"
        << "  \"start_frame\": " << start_frame << ",\n"
        << "  \"global_async\": " << (use_async ? "true" : "false") << ",\n"
        << "  \"global_budget_ms\": " << pcfg.global_worker.max_time_ms << ",\n"
        << "  \"global_timeout_scans\": " << pcfg.core.global_timeout_scans << ",\n"
        << "  \"recover_confirm_frames\": " << pcfg.core.recover_confirm_frames << ",\n"
        << "  \"first_tracking_frame\": " << first_tracking_frame << ",\n"
        << "  \"first_tracking_wall_ms\": " << first_tracking_wall_ms << ",\n"
        << "  \"playback_rate\": " << pacer.rate() << ",\n"
        << "  \"realtime_sim\": " << (pacer.enabled() ? "true" : "false") << ",\n"
        << "  \"wall_elapsed_s\": " << wall_elapsed_s << ",\n"
        << "  \"pacing_overruns\": " << pstats.overruns << ",\n"
        << "  \"pacing_max_lag_ms\": " << pstats.max_lag_ms << ",\n"
        << "  \"pacing_mean_lag_ms\": " << pstats.mean_lag_ms() << ",\n"
        << "  \"dropped_late_scans\": " << pstats.dropped_late_scans << ",\n"
        << "  \"worker_dropped\": " << final_diag.worker_dropped << "\n"
        << "}\n";
  }

  return 0;
}
