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

// Opt-in 1x replay. Mapper poses are a comparison trace, never a localization input.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "scan_slam/common/slocds_recorder.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/localizer/localizer_pipeline.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
constexpr std::size_t kStride = 133;

// Spread independent starts over the route, sample the repetitive section
// more densely and split into four bounded, individually replayable batches.
std::vector<std::size_t> sweep_batch(std::size_t batch) {
  std::set<std::size_t> starts;
  for (std::size_t i = 0; i + kStride <= 6671; i += kStride)
    starts.insert(i);
  for (std::size_t i = 13; i + kStride <= 6671; i += 59)
    starts.insert(i);
  for (std::size_t i = 3331; i < 4801; i += 41)
    starts.insert(i);
  for (std::size_t i = 3705; i < 4655; i += 12)
    starts.insert(i);
  std::vector<std::size_t> ids(starts.begin(), starts.end());
  std::rotate(ids.begin(), std::lower_bound(ids.begin(), ids.end(), 4123), ids.end());
  const auto size = (ids.size() + 3) / 4;
  const auto begin = std::min(batch * size, ids.size());
  return {ids.begin() + begin, ids.begin() + std::min(begin + size, ids.size())};
}

double ms(Time from, Time to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

char state(sloc::LocState s) {
  switch (s) {
    case sloc::LocState::TRACKING:
      return 'T';
    case sloc::LocState::GLOBAL:
      return 'G';
    case sloc::LocState::LOST:
      return 'L';
    case sloc::LocState::DEGRADED:
      return 'D';
    default:
      return 'U';
  }
}

sloc::PipelineConfig config() {
  sloc::PipelineConfig cfg;
  cfg.enable_resource_governor = false;
  cfg.enable_active_shedding = false;
  cfg.blackbox.enabled = false;
  cfg.global_async = true;
  cfg.core.use_imu_yaw = false;  // Keep gyro independent for the reversal check.
  cfg.core.enable_ieskf_tracking = true;
  cfg.core.recover_confirm_frames = 2;
  cfg.core.global_timeout_scans = 50;
  cfg.global_worker.enable_bev_recall = true;
  cfg.global_worker.max_time_ms = 250;
  cfg.map_max_memory_mb = 512;
  return cfg;
}

bool replay(const sloc::SlocRawDataset& data, const std::string& map, std::size_t first,
            std::size_t end, bool keep_latest = false, bool rebase = false) {
  sloc::LocalizerPipeline pipe(config());
  if (!pipe.load_map_yaml(map, false))
    return false;
  const double t0 = data.scans[first].stamp_s;
  const auto start_from_odom = data.scans[first].odom_pose.inverse();
  std::size_t im = 0;
  while (first != 0 && im < data.imus.size() && data.imus[im].stamp_s < t0)
    ++im;
  const Time base = Clock::now();
  const auto due_at = [&](double t) {
    return base +
           std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(t - t0));
  };
  double yaw = 0;
  for (std::size_t i = first; i < end; ++i) {
    const auto& s = data.scans[i];
    const double t = s.stamp_s;
    const Time due = due_at(t);
    while (im < data.imus.size() && data.imus[im].stamp_s <= t) {
      const auto& v = data.imus[im];
      if (v.stamp_s >= t0) {
        std::this_thread::sleep_until(due_at(v.stamp_s));
      }
      pipe.push_imu_gyro(v.stamp_s, v.wz);
      if (im > 0) {
        const auto& prev = data.imus[im - 1];
        yaw += 0.5 * (v.stamp_s - prev.stamp_s) * (v.wz + prev.wz);
      }
      ++im;
    }
    double gyro = yaw;
    if (im > 0 && im < data.imus.size()) {
      const auto& prev = data.imus[im - 1];
      const auto& next = data.imus[im];
      const double dt = t - prev.stamp_s;
      gyro += dt * prev.wz + 0.5 * dt * dt * (next.wz - prev.wz) / (next.stamp_s - prev.stamp_s);
    }
    std::this_thread::sleep_until(due);
    const auto begin = Clock::now();
    if (keep_latest && i + 1 < end && begin >= due_at(data.scans[i + 1].stamp_s)) {
      std::cerr << "Missed input frame " << i << '\n';
      return false;
    }
    int req = 0;
    if ((i - first) % kStride == 0 && i + kStride / 2 < end) {
      req = pipe.request_global(true, t) ? 1 : -1;
    }
    // Only relative motion is observable after an independent cold start.
    // The original wheel coordinates stay in the CSV for the physical checks.
    const auto odom = rebase ? start_from_odom * s.odom_pose : s.odom_pose;
    pipe.push_odom(t, odom);
    const auto out = pipe.process_scan_with_odom(t, s.scan, true, odom);
    const auto finish = Clock::now();
    const auto d = pipe.diagnostics_snapshot(&out);
    const auto& ref = data.mapper_results[i].pose;
    const double period = i + 1 < end ? (data.scans[i + 1].stamp_s - t) * 1000 : 0;
    std::cout << i << ',' << t << ',' << req << ',' << state(out.state) << ',' << out.accepted
              << ',' << out.pose.x << ',' << out.pose.y << ',' << out.pose.theta << ',' << ref.x
              << ',' << ref.y << ',' << ref.theta << ','
              << std::hypot(out.pose.x - ref.x, out.pose.y - ref.y) << ','
              << std::abs(sloc::wrap_angle(out.pose.theta - ref.theta)) << ',' << out.score << ','
              << out.inlier_ratio << ',' << ms(due, begin) << ',' << ms(begin, finish) << ','
              << ms(due, finish) << ',' << period << ',' << d.global_cpu_ms << ',' << d.worker_busy
              << ',' << d.worker_completed << ',' << d.worker_dropped << ','
              << out.diag.global_timeout_lost << ',' << s.scan.points.size() << ',' << s.odom_pose.x
              << ',' << s.odom_pose.y << ',' << s.odom_pose.theta << ',' << gyro << '\n';
    if (i % 32 == 0)
      std::cout.flush();
  }
  return std::cout.good();
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc == 4 ? argv[3] : "";
  const bool sweep =
      mode.size() == 6 && mode.compare(0, 5, "sweep") == 0 && mode[5] >= '0' && mode[5] <= '3';
  if (mode != "full" && mode != "cold" && mode != "hard" && mode != "shifted" && !sweep) {
    std::cerr << "Usage: rk_relocalization_replay merged.slocraw map.yaml "
                 "full|cold|hard|shifted|sweep[0-3]\n";
    return 1;
  }
  std::cerr << sloc::version_banner() << "\n";
  sloc::SlocRawDataset data;
  std::string error;
  if (!sloc::read_slocraw_file(argv[1], data, error)) {
    std::cerr << error << '\n';
    return 2;
  }
  const auto n = data.scans.size();
  if (n != 6671 || data.imus.size() != 31240 || data.mapper_results.size() != n ||
      data.crc_errors || data.truncated_tail)
    return 3;
  double last = -1.0;
  for (const auto& imu : data.imus) {
    if (!(imu.stamp_s > last) || !std::isfinite(imu.wz))
      return 3;
    last = imu.stamp_s;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto& s = data.scans[i];
    if (!s.have_odom || (i && !(s.stamp_s > data.scans[i - 1].stamp_s)) ||
        !(std::abs(s.stamp_s - data.mapper_results[i].stamp_s) < 0.0001))
      return 3;
  }
  std::cout
      << "idx,t,req,state,ok,x,y,yaw,rx,ry,ryaw,d,a,score,inlier,start_lag_ms,scan_ms,"
         "end_lag_ms,next_ms,global_cpu_ms,busy,completed,drops,lost_timeout,npts,ox,oy,oyaw,gyro\n"
      << std::fixed << std::setprecision(6);
  if (sweep) {
    for (const auto first : sweep_batch(mode[5] - '0')) {
      if (!replay(data, argv[2], first, first + kStride)) {
        return 4;
      }
    }
    return 0;
  }
  if (mode == "hard")
    return replay(data, argv[2], 3325, 4921, true) ? 0 : 4;
  if (mode == "full")
    return replay(data, argv[2], 0, n) ? 0 : 4;
  if (mode == "shifted") {
    for (std::size_t first : {1330, 3857, 3927, 3990, 4005, 4069, 4123, 4192, 4233, 4256, 4274,
                              4315, 4333, 4356, 4389, 4438, 4479}) {
      if (!replay(data, argv[2], first, first + kStride, false, true)) {
        return 4;
      }
    }
    return 0;
  }
  for (std::size_t first : {1330, 3458, 3591, 3857, 3990, 4123, 4389, 4655, 4788}) {
    if (!replay(data, argv[2], first, first + kStride))
      return 4;
  }
  return 0;
}
