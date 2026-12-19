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

// Opt-in 1x replay. Recorded mapper poses never provide a localization hint.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/sim_world.hpp"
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

// Recreate a timing-sensitive fix independently of the worker clock. Use the
// recorded path only to generate ideal scans and relative wheel increments.
// Neither the search nor the verifier gets an absolute pose hint.
bool check_delayed_fix(const sloc::SlocRawDataset& data,
                       const std::shared_ptr<sloc::MapField>& field) {
  constexpr std::size_t start = 4389;
  constexpr std::size_t query = 4417;
  sloc::sim::ScanSimConfig sensor;
  sensor.beams = 1680;
  sensor.noise_std = .01;
  const auto truth = [&](std::size_t i) { return data.mapper_results.at(i).pose; };
  std::vector<sloc::Scan> scans;
  for (std::size_t i = start; i <= query + 11; ++i) {
    std::mt19937 noise(666 + i);
    scans.push_back(sloc::sim::make_scan(field->grid(), truth(i), sensor, noise));
  }
  const auto& scan = scans.at(query - start);
  const int stride = std::max(3, static_cast<int>((scan.points.size() + 255) / 256));
  auto seed = sloc::global_correlative(*field, scan, stride,
                                       sloc::compute_adaptive_ang_step(*field, scan), 8, 0.);
  if (!seed.valid || seed.timed_out)
    return false;
  seed.source = "bnb";
  for (const std::size_t delivery : {4424, 4425, 4426}) {
    auto reply = seed;
    const auto delta = truth(query).inverse() * truth(delivery);
    reply.pose = reply.pose * delta;
    for (auto& other : reply.alternates)
      other = other * delta;
    sloc::LocalizerCore core(config().core);
    core.set_map(field);
    core.set_matcher(sloc::make_matcher("composed"));
    if (!core.request_global(true))
      return false;
    std::size_t i = start;
    core.set_global_multi_fn(
        [&](const sloc::Scan&) { return i == delivery ? reply : sloc::GlobalResult{}; });
    const auto origin = truth(start).inverse();
    for (; i <= delivery + 2; ++i) {
      core.on_odom(origin * truth(i));
      const auto out = core.on_scan(scans.at(i - start));
      if (i < delivery) {
        if (out.accepted || out.state == sloc::LocState::TRACKING)
          return false;
        continue;
      }
      const auto error = truth(i).inverse() * out.pose;
      if (!out.accepted || out.state != sloc::LocState::TRACKING ||
          !(error.trans().norm() < .30 && std::abs(sloc::wrap_angle(error.theta)) < .20)) {
        std::cerr << "Delayed cold fix failed at " << i << " for delivery " << delivery << '\n';
        return false;
      }
    }
  }
  return true;
}

// Start from already localized poses on either side of the weak turn.
// These are tracking-only probes. None of these poses is supplied to a
// cold-start or latency trial. Repeat with different prior fit residuals.
bool check_tracking_turn(const sloc::SlocRawDataset& data,
                         const std::shared_ptr<sloc::MapField>& field) {
  struct Start {
    std::size_t frame;
    sloc::Pose2 pose;
  };
  const Start starts[] = {
      {4321, {-38.639360, -10.925883, -.260883}}, {4326, {-38.506728, -11.000976, -.431556}},
      {4321, {-38.659574, -10.923416, -.259412}}, {4326, {-38.507969, -11.006197, -.432445}},
      {4321, {-38.643456, -10.925651, -.260854}}, {4326, {-38.505995, -11.000704, -.431825}},
      {4321, {-38.674953, -10.940355, -.257566}}, {4326, {-38.510068, -10.986747, -.433583}}};
  for (const auto& start : starts) {
    sloc::LocalizerCore core(config().core);
    core.set_map(field);
    core.set_matcher(sloc::make_matcher("composed"));
    const auto odom = data.scans.at(start.frame).odom_pose;
    core.on_odom(odom);
    core.set_initial_pose(start.pose);
    int tracked = 0;
    for (std::size_t i = start.frame; i < 4389; ++i) {
      const auto& frame = data.scans.at(i);
      core.on_odom(frame.odom_pose);
      const auto out = core.on_scan(frame.scan);
      if (out.accepted) {
        const auto predicted = start.pose * odom.inverse() * frame.odom_pose;
        const auto error = predicted.inverse() * out.pose;
        if (!(error.trans().norm() < .30 && std::abs(sloc::wrap_angle(error.theta)) < .20)) {
          std::cerr << "Tracking diverged after " << start.frame << " at " << i << '\n';
          return false;
        }
        if (out.state == sloc::LocState::TRACKING)
          ++tracked;
      }
    }
    if (tracked < 40) {
      std::cerr << "Only " << tracked << " tracked frames after " << start.frame << '\n';
      return false;
    }
  }
  return true;
}

// Decouple alias rejection from the scheduler. Replay the original peak sets
// after odometry compensation, including both singletons and complete searches
// where local refinement favors a reversed runner-up. Use the production matcher.
bool check_aliases(const sloc::SlocRawDataset& data, const std::string& map) {
  sloc::OccupancyGrid grid;
  std::string error;
  auto field = std::make_shared<sloc::MapField>();
  if (!sloc::load_map_yaml(map, grid, error) || !field->build(grid, .2)) {
    std::cerr << "Cannot prepare alias check " << error << '\n';
    return false;
  }
  const auto check = [&](std::size_t first, std::size_t target, sloc::Pose2 peak, bool positive,
                         bool truncated = false, const std::vector<sloc::Pose2>& alternates = {}) {
    sloc::LocalizerCore core(config().core);
    core.set_map(field);
    core.set_matcher(sloc::make_matcher("composed"));
    if (!core.request_global(true))
      return false;
    std::size_t i = first;
    bool supplied = false;
    core.set_global_multi_fn([&](const sloc::Scan&) {
      sloc::GlobalResult result;
      if (i == target) {
        supplied = true;
        result.valid = true;
        result.pose = peak;
        result.alternates = alternates;
        result.timed_out = truncated;
        result.score = .9;
        result.source = "bnb";
      }
      return result;
    });
    const auto origin = data.scans.at(first).odom_pose.inverse();
    for (; i <= target + 3; ++i) {
      const auto& frame = data.scans.at(i);
      core.on_odom(origin * frame.odom_pose);
      const auto out = core.on_scan(frame.scan);
      const bool tracking = out.state == sloc::LocState::TRACKING;
      if (!positive && (out.accepted || tracking)) {
        std::cerr << "Accepted incompatible peak from " << target << " at " << i << '\n';
        return false;
      }
      if (positive && i == target &&
          (!out.accepted || !tracking || (out.pose.trans() - peak.trans()).norm() > .2 ||
           std::abs(sloc::wrap_angle(out.pose.theta - peak.theta)) > .1)) {
        std::cerr << "Rejected positive control at " << target << '\n';
        return false;
      }
    }
    return supplied;
  };
  return check(1330, 1335, {-9.05444, 10.9614, 1.95745}, true) &&
         check(3353, 3355, {-10.25171093, -4.85570737, .43529474}, false, false,
               {{-9.06031999, -4.13995466, .46691618},
                {-8.48788554, -3.59098530, -2.72304278},
                {-26.42348273, -11.28087725, 1.97569854},
                {-27.34469739, -10.02429703, -1.15064693}}) &&
         check(3364, 3366, {-9.98907034, -4.71546252, .66711000}, false, false,
               {{-9.11896119, -4.15794475, .66275031},
                {-26.42811185, -11.24125283, 2.20446075},
                {-6.98618904, -2.57250935, -2.48168715},
                {-27.56285162, -9.67368767, -.93442903}}) &&
         check(3364, 3368, {-9.92071703, -4.66182069, .66371534}, false, false,
               {{-9.05037467, -4.10460143, .65935564},
                {-26.47943799, -11.17114400, 2.20106609},
                {-7.05492703, -2.62565734, -2.48508182},
                {-27.51133618, -9.74365752, -.93782370}}) &&
         check(3897, 3900, {-16.4612, 1.90011, .511078}, false, true) &&
         check(3897, 3900, {-16.4612, 1.90011, .511078}, false) &&
         check(4479, 4559, {-16.2236, 1.22929, 2.43516}, false) &&
         check(4479, 4560, {-16.194, 1.29402, 2.52038}, false) &&
         check(4479, 4561, {-14.9092, 2.16595, 2.62014}, false) &&
         check_delayed_fix(data, field) && check_tracking_turn(data, field);
}

bool replay(const sloc::SlocRawDataset& data, const std::string& map, std::size_t first,
            std::size_t end, bool keep_latest = false, bool rebase = false,
            bool single_request = false) {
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
    if (i == first || (!single_request && (i - first) % kStride == 0 && i + kStride / 2 < end)) {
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
  if (mode != "full" && mode != "cold" && mode != "hard" && mode != "shifted" &&
      mode != "follow" && mode != "losses" && mode != "aliases" && !sweep) {
    std::cerr << "Usage: rk_relocalization_replay merged.slocraw map.yaml "
                 "full|cold|hard|shifted|follow|losses|aliases|sweep[0-3]\n";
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
  if (mode == "aliases")
    return check_aliases(data, argv[2]) ? 0 : 5;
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
  if (mode == "follow") {
    // Watch the next full window without forcing a second request.
    for (std::size_t first : {3857, 3990, 4123, 4389}) {
      if (!replay(data, argv[2], first, first + 2 * kStride, false, false, true))
        return 4;
    }
    return 0;
  }
  if (mode == "losses") {
    for (std::size_t first : {4509, 4520, 4521, 4522, 4533, 4545}) {
      if (!replay(data, argv[2], first, first + kStride))
        return 4;
    }
    return 0;
  }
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
