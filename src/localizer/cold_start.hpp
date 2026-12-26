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

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "scan_slam/localizer/async_global_worker.hpp"
#include "scan_slam/localizer/localizer_core.hpp"

namespace sloc::detail {

// Bound memory retained across foreground scans and the worker snapshot.
// Use the same spatial limits in scheduling, matching and final confirmation.
inline constexpr std::size_t kMinColdViews = 4;
inline constexpr std::size_t kMaxColdViews = 20;
inline constexpr double kColdBaselineM = 1.25;
inline constexpr double kColdGridStepM = .25;

inline bool supports_cold_scan(const Scan& scan) {
  return scan.points.size() >= 512 && scan.points.size() <= 4096;
}

// Returns zero when the coarse search would exceed the map budget.
int cold_search_stride(const OccupancyGrid& grid);

struct ColdView {
  Pose2 odom;
  std::shared_ptr<const Scan> scan;
};
using ColdViews = std::vector<ColdView>;

// Positions in the query are arbitrary odometry coordinates. The matcher
// returns a pose in the map at the time of the last view.
struct ColdQuery {
  ColdViews views;
  double margin{.08};
};

// A candidate can remain in competition without being safe to lock.
// Pass the covariance at lock time to also check translation observability.
bool cold_pose_visible(const MapField& field, const Pose2& pose, const Scan& scan,
                       const Cov3* lock_cov = nullptr);

GlobalResult match_cold_views(const MapField& field, const ColdQuery& query, double budget_ms,
                              bool* lacks_structure = nullptr);

struct ColdStartStep {
  // Disabled preserves the ordinary search (e.g. sparse scans, huge maps).
  // Collecting still permits a strong single-frame fix. Searching owns the
  // worker. Confirming supplies a prior, never a direct tracking lock.
  enum Phase { kDisabled, kCollecting, kSearching, kConfirming };
  Phase phase{kDisabled};
  Pose2 prior{};
  std::optional<double> stationary_stamp{};
};

// Accessed only under the pipeline state lock. Worker snapshots share immutable
// scans. A result is usable only while its last view belongs to this window.
class ColdStartRecovery {
 public:
  ColdStartStep update(const Scan& scan, const Pose2& odom, const CoreConfig& cfg, double stamp,
                       const std::shared_ptr<const MapField>& field, AsyncGlobalWorker& worker,
                       double base_budget_ms, int& timeout_streak);
  void reset();
  bool stationary(double stamp) const {
    if (views_.size() != 1 || stamp != previous_stamp_ || stamp <= last_view_stamp_) return false;
    return still_ || (settling_ && stamp - settling_->stamp >= .6);
  }
  bool stationary_since(double start, double stamp) const {
    return stationary(stamp) && start < stamp &&
           start >= (still_ ? last_view_stamp_ : settling_->stamp);
  }
  bool settling(double stamp) const {
    return settling_ && stamp == previous_stamp_ && !stationary(stamp);
  }
  void mark_stationary_request() { request_odom_ = previous_; }
  std::optional<Pose2> request_delta(double stamp) const {
    if (!request_odom_ || stamp != previous_stamp_) return {};
    return request_odom_->inverse() * previous_;
  }
  void note_timeout(const GlobalWorkerResult& reply, double base_budget_ms);
  // No budget means that a fresh multi-view query is waiting for this slot.
  std::optional<double> single_frame_budget(double stamp, double budget_ms) const;

 private:
  bool recent_motion(double stamp) const;
  void record_view(const Scan& scan, const Pose2& odom, double stamp);
  void consume(const GlobalWorkerResult& reply, double base_budget_ms, int& timeout_streak);

  ColdViews views_;
  std::weak_ptr<const Scan> submitted_;
  Pose2 previous_;
  double previous_stamp_{-1e18};
  double last_view_stamp_{-1e18};
  std::optional<Pose2> request_odom_;
  struct Settling {
    Pose2 anchor;
    double stamp;
  };
  std::optional<Settling> settling_;
  bool still_{true};
  double still_budget_ms_{0.};
  bool ready_{false};
  bool waiting_{false};
  bool active_{false};
  bool lacks_structure_{false};
  bool missed_confirmation_{false};
  double last_motion_stamp_{-1e18};
  double defer_single_until_{-1e18};
  std::weak_ptr<const MapField> field_;
  struct Seed {
    Pose2 pose;
    Pose2 odom;
    std::weak_ptr<const Scan> view;
    bool verified;
  };
  std::optional<Seed> seed_;
};
}  // namespace sloc::detail
