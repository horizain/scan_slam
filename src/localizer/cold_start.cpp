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

#include "cold_start.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

#include "global_retry_budget.hpp"
#include "localizer_core_internal.hpp"

namespace sloc::detail {

namespace {
// Separate the two global estimates by two translation intervals, even
// when intermediate frames were taken during a turn in place.
constexpr double kViewDistance = .45;
constexpr double kConfirmationDistance = 2. * kViewDistance;
constexpr double kViewIdleSeconds = 1.;
}  // namespace

void ColdStartRecovery::record_view(const Scan& scan, const Pose2& odom, double stamp) {
  const auto motion = views_.empty() ? Pose2{} : views_.back().odom.inverse() * odom;
  if (views_.empty() || motion.trans().norm() >= kViewDistance || std::abs(motion.theta) >= .30) {
    if (views_.size() >= kMaxColdViews) {
      views_.erase(views_.begin());
    }
    auto saved = std::make_shared<Scan>();
    saved->points = scan.points;
    if (scan.origins.size() == scan.points.size()) {
      saved->origins = scan.origins;
    }
    views_.push_back({odom, std::move(saved)});
    last_view_stamp_ = stamp;
  }
}

void ColdStartRecovery::consume(const GlobalWorkerResult& reply, double base_budget_ms,
                                int& timeout_streak) {
  auto view = std::find_if(views_.begin(), views_.end(),
                           [&](const ColdView& v) { return v.scan == reply.cold_view; });
  if (view == views_.end()) {
    return;
  }
  lacks_structure_ = reply.cold_lacks_structure;
  // If even a two-second slot cannot deliver the base CPU budget,
  // starting a single-frame retry just before the next view wastes
  // that view. Re-evaluate on each worker reply, never on queue age.
  const double slot_ms = 2000. * kViewIdleSeconds;
  const bool starved = base_budget_ms > 0. && reply.cpu_ms > 0. &&
                       reply.elapsed_ms * base_budget_ms > reply.cpu_ms * slot_ms;
  defer_single_until_ = starved ? reply.stamp_s + .001 * slot_ms : -1e18;
  // Past the two additional translation intervals needed to verify a
  // seed, repeated failed views can starve a complete single-frame solve.
  // A valid seed still waiting for parallax retains priority.
  missed_confirmation_ =
      !reply.result.valid && !reply.result.timed_out && views_.size() >= kMinColdViews + 2 &&
      (!seed_ || (seed_->odom.inverse() * view->odom).trans().norm() >= kConfirmationDistance);
  if (reply.result.valid && !reply.result.timed_out && is_finite_pose(reply.result.pose)) {
    // Two separate searches must agree under wheel motion. Do not average
    // a sliding solution or count repeated polls as new observations.
    bool verified = false;
    bool keep_seed = false;
    if (seed_) {
      auto delta = seed_->odom.inverse() * view->odom;
      Pose2 predicted = seed_->pose * delta;
      const double travel = delta.trans().norm();
      const bool consistent =
          travel <= 2.5 && (predicted.trans() - reply.result.pose.trans()).norm() <= .20 &&
          std::abs(wrap_angle(predicted.theta - reply.result.pose.theta)) <= .06;
      verified = consistent && travel >= kConfirmationDistance;
      keep_seed = consistent && !verified;
    }
    if (!keep_seed) {
      seed_ = Seed{reply.result.pose, view->odom, view->scan, verified};
    }
  } else if (reply.result.timed_out) {
    const int next = timeout_streak_after_result(timeout_streak, reply.result);
    if (retry_budget_ms(base_budget_ms, next, true) >
        retry_budget_ms(base_budget_ms, timeout_streak, true)) {
      submitted_.reset();
    }
    timeout_streak = next;
  }
}

void ColdStartRecovery::reset() {
  views_.clear();
  seed_.reset();
  submitted_.reset();
  previous_stamp_ = -1e18;
  last_view_stamp_ = -1e18;
  ready_ = false;
  waiting_ = false;
  active_ = false;
  lacks_structure_ = false;
  missed_confirmation_ = false;
  last_motion_stamp_ = -1e18;
  defer_single_until_ = -1e18;
  request_odom_.reset();
  settling_.reset();
  still_ = true;
  still_budget_ms_ = 0.;
  field_.reset();
}

bool ColdStartRecovery::recent_motion(double stamp) const {
  // Sub-threshold jitter cannot indefinitely postpone ordinary retries.
  return stamp - last_motion_stamp_ <= kViewIdleSeconds &&
         stamp - last_view_stamp_ <= 2. * kViewIdleSeconds;
}

void ColdStartRecovery::note_timeout(const GlobalWorkerResult& reply, double base_budget_ms) {
  // A low-priority worker may receive only a small fraction of its wall
  // budget. Scale the next stationary retry by measured contention once,
  // without compounding multipliers or allowing an unbounded wall deadline.
  if (reply.result.timed_out && reply.cpu_ms > 0. && reply.elapsed_ms > 2. * reply.cpu_ms &&
      base_budget_ms > 0. && std::isfinite(base_budget_ms)) {
    still_budget_ms_ = std::min(8000., 2. * base_budget_ms * reply.elapsed_ms / reply.cpu_ms);
  }
}

std::optional<double> ColdStartRecovery::single_frame_budget(double stamp, double budget_ms) const {
  if (stationary(stamp) && budget_ms > 0.) {
    return std::max(budget_ms, still_budget_ms_);
  }
  if (!ready_ || stamp != previous_stamp_) {
    return budget_ms;
  }
  // Consume any finished single-frame result first, but do not let an
  // immediate retry take the worker away from a waiting viewpoint.
  if (waiting_) {
    return std::nullopt;
  }
  // At a moving cold start one backed-off search can otherwise span an
  // entire turn. Bound only interleaved retries. A stationary robot retains
  // the full search budget, as do ordinary tracking and explicit hypotheses.
  if (recent_motion(stamp) && budget_ms > 0.) {
    if (stamp < defer_single_until_) return std::nullopt;
    // Allow up to two view intervals when the moving window is failing.
    // This is a cap, never an increase of the caller's retry budget.
    if (missed_confirmation_) {
      return std::min(2000. * kViewIdleSeconds, budget_ms);
    }
    // The multi-view matcher skips the search in a narrow passage. Give a
    // backed-off single-frame search up to one view interval to finish there.
    // A new viewpoint still gets first use of the worker on completion.
    const double cap_ms = lacks_structure_ ? 1000. * kViewIdleSeconds : kColdRetryMs;
    return std::min(cap_ms, budget_ms);
  }
  return budget_ms;
}

ColdStartStep ColdStartRecovery::update(const Scan& scan, const Pose2& odom, const CoreConfig& cfg,
                                        double stamp, const std::shared_ptr<const MapField>& field,
                                        AsyncGlobalWorker& worker, double base_budget_ms,
                                        int& timeout_streak) {
  if (!field || !field->valid() || !supports_cold_scan(scan) ||
      !cold_search_stride(field->grid()) || !std::isfinite(stamp) || !is_finite_pose(odom)) {
    reset();
    return {};
  }
  const Pose2 step = previous_.inverse() * odom;
  if (field_.lock() != field || stamp < previous_stamp_ || stamp - previous_stamp_ > 1. ||
      (cfg.odom_jump_max_trans > 0 && step.trans().norm() > cfg.odom_jump_max_trans) ||
      (cfg.odom_jump_max_rot > 0 && std::abs(step.theta) > cfg.odom_jump_max_rot)) {
    reset();
  }
  const double dt = stamp - previous_stamp_;
  field_ = field;
  previous_ = odom;
  previous_stamp_ = stamp;
  waiting_ = false;
  record_view(scan, odom, stamp);
  // Preserve the submission pose beyond the odom ring buffer. A single
  // completed solve can be propagated through a sub-cell settling motion,
  // but a larger excursion (even if reversed) invalidates that request.
  if (request_odom_) {
    const auto delta = request_odom_->inverse() * odom;
    if (delta.trans().norm() > std::min(.05, field->grid().resolution) ||
        std::abs(delta.theta) > .02) {
      request_odom_.reset();
    }
  }
  // A robot braking in its first cell can cross the 2 cm stillness
  // threshold once. Start a NEW quiet interval there. Do not restore an
  // earlier candidate or re-arm after leaving the cell and coming back.
  if (still_ || settling_) {
    const auto delta = views_.front().odom.inverse() * odom;
    const double travel = delta.trans().norm();
    if (views_.size() != 1 || travel > std::min(.05, field->grid().resolution) ||
        std::abs(delta.theta) > .02) {
      still_ = false;
      settling_.reset();
    } else if (!still_ || travel > .02) {
      still_ = false;
      if (!settling_ || dt <= 0. || dt > .25 ||
          (settling_->anchor.trans() - odom.trans()).norm() > .005 ||
          std::abs(wrap_angle(settling_->anchor.theta - odom.theta)) > .005) {
        settling_ = Settling{odom, stamp};
      }
    }
  }
  // The robot can still be moving between sampled views. In particular,
  // slow travel should not give a long retry the slot just before the
  // second observation. A keyframe must still arrive within two seconds.
  if (last_view_stamp_ == stamp || step.trans().norm() > .01 || std::abs(step.theta) > .01) {
    last_motion_stamp_ = stamp;
  }
  // Let single-frame search handle easy or stationary starts. A moving,
  // unresolved cold start needs a baseline and independent new views.
  const auto baseline = views_.front().odom.inverse() * views_.back().odom;
  ready_ = views_.size() >= kMinColdViews &&
           baseline.trans().norm() >= std::max(kColdBaselineM, cfg.cold_ambig_min_disp_m);
  if (!active_ && (!ready_ || submitted_.lock() == views_.back().scan)) {
    ColdStartStep result{ColdStartStep::kCollecting};
    if (stationary(stamp)) {
      result.stationary_stamp = stamp;
    }
    return result;
  }
  if (seed_ && seed_->view.expired()) {
    seed_.reset();
  }
  // Only one producer runs under the state lock. Read busy before polling
  // so a completion in between cannot be skipped by the next submission.
  if (active_ && worker.is_busy()) {
    return {ColdStartStep::kSearching};
  }
  GlobalWorkerResult reply;
  if (active_ && worker.poll_cold_result(reply)) {
    consume(reply, base_budget_ms, timeout_streak);
  }
  if (seed_) {
    const Pose2 delta = seed_->odom.inverse() * odom;
    if (seed_->verified) {
      // At 0.25 m/s the next 45 cm keyframe takes 1.8 s. A late worker
      // reply can arrive between keyframes while the wheels are moving.
      // Keep the same distance and yaw caps and expire on idle odometry.
      if (recent_motion(stamp) && delta.trans().norm() <= 1.5 &&
          std::abs(delta.theta) <= 1.) {
        return {ColdStartStep::kConfirming, seed_->pose * delta};
      }
      seed_.reset();
    } else if (delta.trans().norm() > 2.5) {
      seed_.reset();
    } else if (recent_motion(stamp) &&
               (seed_->odom.inverse() * views_.back().odom).trans().norm() <
                   kConfirmationDistance) {
      // A solve at this view cannot confirm the seed. Keep the worker
      // available for the first viewpoint with sufficient parallax.
      return {ColdStartStep::kSearching};
    }
  }
  if (ready_ && submitted_.lock() != views_.back().scan) {
    auto query = std::make_shared<const ColdQuery>(ColdQuery{views_, cfg.hyp_ambiguity_margin});
    const auto id =
        worker.submit(stamp, field, {}, retry_budget_ms(base_budget_ms, timeout_streak, true), {},
                      std::move(query));
    if (!id) {
      waiting_ = true;
      return {ColdStartStep::kCollecting};
    }
    active_ = true;
    submitted_ = views_.back().scan;
  } else if (!seed_ || !recent_motion(stamp) ||
             (seed_->odom.inverse() * views_.back().odom).trans().norm() >= kConfirmationDistance) {
    // Waiting for parallax is useful only until the second viewpoint. If
    // it cannot verify the seed, allow ordinary searches between views,
    // including when the robot stops moving after rounding a corner.
    active_ = false;
    return {ColdStartStep::kCollecting};
  }
  return {ColdStartStep::kSearching};
}
}  // namespace sloc::detail
