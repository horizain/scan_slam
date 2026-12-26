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

#include "scan_slam/localizer/async_global_worker.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include "cold_start.hpp"
#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/thread_utils.hpp"
#include "scan_slam/localizer/submap_atlas.hpp"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace sloc {

GlobalResult try_atlas_bev_relocalize(const SubmapAtlas& atlas, const MapField& field,
                                      const Scan& scan, double max_time_ms, int top_k) {
  GlobalResult out;
  if (atlas.empty() || !field.valid() || scan.points.size() < 16u || top_k <= 0) {
    return out;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto cands_pose = atlas.queryGlobalCandidates(scan, top_k);
  if (cands_pose.empty()) {
    return out;
  }

  ComposedMatcher matcher(std::make_shared<CorrelativeMatcher>(),
                          std::make_shared<FieldGnMatcher>());
  MatchOptions wopt;
  wopt.window_lin = 0.80;
  wopt.window_ang = 0.45;
  wopt.step_lin = 0.05;
  wopt.step_ang = 0.05;
  wopt.max_iterations = 15;
  wopt.smooth_wall_back_unknown = true;

  struct VerifiedCand {
    Pose2 pose{};
    double score{0.0};
    double inlier{0.0};
    double wall_vis{0.0};
  };
  std::vector<VerifiedCand> verified;
  std::vector<VerifiedCand> soft_verified;
  verified.reserve(cands_pose.size());
  soft_verified.reserve(cands_pose.size());
  for (const Pose2& p0 : cands_pose) {
    const double elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (max_time_ms > 0.0 && elapsed >= max_time_ms) {
      break;
    }
    const MatchResult r = matcher.match(field, p0, scan, wopt);
    ++out.expanded_nodes;
    if (!r.valid || !std::isfinite(r.score)) {
      continue;
    }
    const double wvis = beam_visibility_consistency(field, r.pose, scan, true);
    if (r.score >= 0.78 && r.inlier_ratio >= 0.62 && wvis >= 0.72) {
      verified.push_back(VerifiedCand{r.pose, r.score, r.inlier_ratio, wvis});
    } else if (r.score >= 0.58 && r.inlier_ratio >= 0.48 && wvis >= 0.56) {
      soft_verified.push_back(VerifiedCand{r.pose, r.score, r.inlier_ratio, wvis});
    }
  }
  auto by_eff = [](const VerifiedCand& a, const VerifiedCand& b) {
    return (a.score * a.wall_vis) > (b.score * b.wall_vis);
  };
  std::sort(verified.begin(), verified.end(), by_eff);
  std::sort(soft_verified.begin(), soft_verified.end(), by_eff);

  if (!verified.empty()) {
    const auto& top = verified[0];
    // 180° 对称孪生探针与次优峰裕度校验（0.06 裕度防止对称走廊/变动场景单帧误锁）
    const Pose2 flip_prior(top.pose.x, top.pose.y, wrap_angle(top.pose.theta + kPi));
    const MatchResult flip_r = matcher.match(field, flip_prior, scan, wopt);
    const double top_eff = top.score * top.wall_vis;
    bool ambiguous = false;
    if (flip_r.valid && std::isfinite(flip_r.score)) {
      const double flip_vis = beam_visibility_consistency(field, flip_r.pose, scan, true);
      if (flip_r.score * flip_vis >= top_eff - 0.06) {
        ambiguous = true;
      }
    }
    for (std::size_t i = 1u; i < verified.size() && !ambiguous; ++i) {
      const auto& cand = verified[i];
      const double dxy = std::hypot(top.pose.x - cand.pose.x, top.pose.y - cand.pose.y);
      const double dth = std::abs(wrap_angle(top.pose.theta - cand.pose.theta));
      if ((dxy > 0.50 || dth > 0.35) && (cand.score * cand.wall_vis >= top_eff - 0.06)) {
        ambiguous = true;
      }
    }
    if (!ambiguous) {
      out.valid = true;
      out.pose = top.pose;
      out.score = top.score;
      out.source = "atlas_bev";
      for (std::size_t i = 1; i < verified.size(); ++i) {
        out.alternates.push_back(verified[i].pose);
      }
      return out;
    }
  }

  // 环境变动 20%–30% 时单帧得分常落在 [0.58, 0.78)，保留为多帧假设交由 HypothesisTracker 运动确认
  if (!soft_verified.empty()) {
    const auto& top = soft_verified[0];
    out.valid = true;
    out.pose = top.pose;
    out.score = top.score;
    out.source = "atlas_bev_hyp";
    for (std::size_t i = 1u; i < soft_verified.size(); ++i) {
      out.alternates.push_back(soft_verified[i].pose);
    }
    return out;
  }
  return out;
}
AsyncGlobalWorker::AsyncGlobalWorker(GlobalWorkerConfig cfg) : cfg_(std::move(cfg)) {
  worker_ = std::thread(&AsyncGlobalWorker::worker_loop, this);
}

AsyncGlobalWorker::~AsyncGlobalWorker() {
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stop_ = true;
    has_pending_ = false;
    pending_job_ = Job{};
  }
  job_cv_.notify_all();
  res_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

void AsyncGlobalWorker::update_config(const GlobalWorkerConfig& cfg) {
  bool need_reapply = false;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    need_reapply = (cfg.cpu_affinity != cfg_.cpu_affinity) || (cfg.nice_value != cfg_.nice_value);
    cfg_ = cfg;
    if (need_reapply) {
      isolation_dirty_ = true;
    }
  }
  if (need_reapply) {
    job_cv_.notify_one();
  }
}

void AsyncGlobalWorker::invalidate() {
  std::lock_guard<std::mutex> lk(mtx_);
  ++epoch_;
  has_pending_ = false;
  pending_job_ = Job{};
  has_normal_result_ = false;
  latest_normal_result_ = GlobalWorkerResult{};
  has_cold_result_ = false;
  latest_cold_result_ = GlobalWorkerResult{};
  last_result_was_cold_ = false;
  bev_cache_dirty_ = true;
  last_cpu_us_.store(0u, std::memory_order_release);
  busy_.store(running_, std::memory_order_release);
  job_cv_.notify_one();
}

std::uint64_t AsyncGlobalWorker::submit(double stamp_s, std::shared_ptr<const MapField> field,
                                        Scan scan, double max_time_ms_override,
                                        std::shared_ptr<const SubmapAtlas> atlas,
                                        std::shared_ptr<const detail::ColdQuery> cold,
                                        bool stationary_retry) {
  std::uint64_t id = 0;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    // Multi-view work shares the worker with ordinary search. Let the
    // latter finish and be consumed before taking ownership of the slot.
    if (cold && (running_ || has_pending_ || has_normal_result_ || has_cold_result_)) {
      return 0;
    }
    if (has_pending_) {
      dropped_.fetch_add(1u, std::memory_order_relaxed);
    }
    id = next_id_++;
    pending_job_.request_id = id;
    pending_job_.epoch = epoch_;
    pending_job_.stamp_s = stamp_s;
    pending_job_.max_time_ms_override = max_time_ms_override;
    pending_job_.field = std::move(field);
    pending_job_.atlas = std::move(atlas);
    pending_job_.scan = std::move(scan);
    pending_job_.cold = std::move(cold);
    pending_job_.stationary_retry = stationary_retry;
    has_pending_ = true;
    busy_.store(true, std::memory_order_release);
  }
  job_cv_.notify_one();
  return id;
}

bool AsyncGlobalWorker::poll_normal_result(GlobalWorkerResult& out) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (!has_normal_result_) {
    return false;
  }
  out = std::move(latest_normal_result_);
  has_normal_result_ = false;
  return true;
}

bool AsyncGlobalWorker::poll_cold_result(GlobalWorkerResult& out) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (!has_cold_result_) {
    return false;
  }
  out = std::move(latest_cold_result_);
  has_cold_result_ = false;
  return true;
}

bool AsyncGlobalWorker::poll_result(GlobalWorkerResult& out) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (last_result_was_cold_ && has_cold_result_) {
    out = std::move(latest_cold_result_);
    has_cold_result_ = false;
    return true;
  }
  if (has_normal_result_) {
    out = std::move(latest_normal_result_);
    has_normal_result_ = false;
    return true;
  }
  if (has_cold_result_) {
    out = std::move(latest_cold_result_);
    has_cold_result_ = false;
    return true;
  }
  return false;
}

bool AsyncGlobalWorker::wait_result(GlobalWorkerResult& out, int timeout_ms) {
  std::unique_lock<std::mutex> lk(mtx_);
  const auto ok = res_cv_.wait_for(
      lk, std::chrono::milliseconds(std::max(1, timeout_ms)),
      [&]() { return has_normal_result_ || has_cold_result_ || stop_; });
  if (!ok || (!has_normal_result_ && !has_cold_result_)) {
    return false;
  }
  if (last_result_was_cold_ && has_cold_result_) {
    out = std::move(latest_cold_result_);
    has_cold_result_ = false;
    return true;
  }
  if (has_normal_result_) {
    out = std::move(latest_normal_result_);
    has_normal_result_ = false;
    return true;
  }
  out = std::move(latest_cold_result_);
  has_cold_result_ = false;
  return true;
}

void AsyncGlobalWorker::apply_thread_isolation() {
  std::string thread_name;
  std::vector<int> cpus;
  int nice_val = 0;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    thread_name = cfg_.thread_name;
    cpus = cfg_.cpu_affinity;
    nice_val = cfg_.nice_value;
  }
  if (!thread_name.empty()) {
    (void)set_current_thread_name(thread_name);
  }
#if defined(__linux__)
  if (!cpus.empty()) {
    cpu_set_t set;
    CPU_ZERO(&set);
    const int max_cpus = static_cast<int>(CPU_SETSIZE);
    bool any_valid = false;
    for (int cpu : cpus) {
      if (cpu >= 0 && cpu < max_cpus) {
        CPU_SET(cpu, &set);
        any_valid = true;
      }
    }
    if (any_valid) {
      // 绑核失败（如容器限制或核号超限）时记录告警并继续运行，不影响定位功能
      const int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
      if (rc != 0) {
        log_message(LogLevel::kWarn, "AsyncGlobalWorker",
                    "pthread_setaffinity_np failed (rc=" + std::to_string(rc) + ")");
      }
    }
  }
  if (nice_val != 0) {
    const pid_t tid = static_cast<pid_t>(syscall(SYS_gettid));
    const int clamped = std::clamp(nice_val, -20, 19);
    if (setpriority(PRIO_PROCESS, static_cast<id_t>(tid), clamped) != 0) {
      log_message(LogLevel::kWarn, "AsyncGlobalWorker",
                  "setpriority(nice=" + std::to_string(clamped) +
                      ") failed (errno=" + std::to_string(errno) + ")");
    }
  }
#endif
}

void AsyncGlobalWorker::worker_loop() {
  apply_thread_isolation();
  while (true) {
    Job job;
    GlobalWorkerConfig local_cfg;
    bool reapply_iso = false;
    bool reset_bev_cache = false;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      job_cv_.wait(lk,
                   [&]() { return stop_ || has_pending_ || isolation_dirty_ || bev_cache_dirty_; });
      if (stop_) {
        break;
      }
      if (isolation_dirty_) {
        isolation_dirty_ = false;
        reapply_iso = true;
      }
      if (bev_cache_dirty_) {
        bev_cache_dirty_ = false;
        reset_bev_cache = true;
      }
      if (!has_pending_) {
        lk.unlock();
        if (reset_bev_cache) {
          cached_bev_field_.reset();
          cached_bev_index_ = MapBevIndex{};
        }
        if (reapply_iso) {
          apply_thread_isolation();
        }
        continue;
      }
      job = std::move(pending_job_);
      has_pending_ = false;
      running_ = true;
      local_cfg = cfg_;
      busy_.store(true, std::memory_order_release);
    }
    if (reapply_iso) {
      apply_thread_isolation();
    }

    const auto t0 = std::chrono::steady_clock::now();
    const ThreadCpuTimer cpu_timer;
    GlobalResult gres;
    bool cold_lacks_structure = false;
    if (job.field && job.cold) {
      const double budget = job.max_time_ms_override >= 0.0 ? job.max_time_ms_override :
                            local_cfg.max_time_ms;
      gres = detail::match_cold_views(*job.field, *job.cold, budget, &cold_lacks_structure);
    } else if (job.field && job.field->valid() && !job.scan.points.empty()) {
      const double ang_step = (std::isfinite(local_cfg.ang_step) && local_cfg.ang_step > 0.0)
                                  ? local_cfg.ang_step
                                  : compute_adaptive_ang_step(*job.field, job.scan);
      const double eff_max_time_ms =
          (std::isfinite(job.max_time_ms_override) && job.max_time_ms_override >= 0.0)
              ? job.max_time_ms_override
              : local_cfg.max_time_ms;
      const bool limited = std::isfinite(eff_max_time_ms) && eff_max_time_ms > 0.0;
      const auto remaining_ms = [&]() {
        const double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        return limited ? eff_max_time_ms - elapsed : 0.0;
      };
      GlobalResult atlas_soft_fallback;
      if (local_cfg.enable_bev_recall && local_cfg.enable_atlas_bev_single_scan && job.atlas &&
          !job.atlas->empty() && (!limited || remaining_ms() >= 60.0)) {
        const double atlas_budget = limited ? std::min(80.0, 0.35 * remaining_ms()) : 80.0;
        GlobalResult atlas_res = try_atlas_bev_relocalize(*job.atlas, *job.field, job.scan,
                                                          atlas_budget, local_cfg.bev_top_k);
        if (atlas_res.valid && atlas_res.source == "atlas_bev_hyp") {
          atlas_soft_fallback = std::move(atlas_res);
        } else if (atlas_res.valid) {
          gres = std::move(atlas_res);
        }
      }
      if (reset_bev_cache) {
        cached_bev_field_.reset();
        cached_bev_index_ = MapBevIndex{};
      }
      if (!gres.valid) {
        // Bound proposal cost on dense scans under a wall-clock budget. Keep
        // the original scan for angular resolution and full candidate scoring.
        int stride = std::max(1, local_cfg.beams_subsample);
        if (limited) {
          // Only a stationary retry after a timed-out solve uses a
          // sparser proposal. Keep full angular resolution, all modes,
          // full-scan polishing and the live visibility check.
          const std::size_t proposal_beams = job.stationary_retry ? 128 : 256;
          const auto n = job.scan.points.size();
          const auto required = n / proposal_beams + (n % proposal_beams != 0);
          stride = std::max(stride, static_cast<int>(std::min<std::size_t>(
                                        required, std::numeric_limits<int>::max())));
        }
        const double before_build = remaining_ms();
        // Map BEV must run a full-map check anyway. Spend the backed-off
        // retry on the full B&B search without the extra anchor searches.
        bool use_bev = !job.stationary_retry && local_cfg.enable_bev_recall &&
                       (!limited || before_build > 0.0) &&
                       MapBevIndex::eligible(job.scan, stride, local_cfg.bev_top_k, before_build);
        if (use_bev && cached_bev_field_.lock() != job.field) {
          cached_bev_field_.reset();
          use_bev = cached_bev_index_.buildWithin(*job.field, 2.0,
                                                  before_build * MapBevIndex::kBudgetFraction);
          if (use_bev) {
            cached_bev_field_ = job.field;
          }
        }
        // 所有阶段共用同一墙钟预算。零代表不限时，不能把已耗尽的预算传成零。
        const double remaining = remaining_ms();
        if (limited && remaining <= 0.0) {
          gres.timed_out = true;
        } else if (use_bev) {
          gres =
              global_relocalize_bev_first(*job.field, cached_bev_index_, job.scan, stride, ang_step,
                                          local_cfg.n_hypotheses, remaining, local_cfg.bev_top_k);
        } else {
          gres = global_correlative(*job.field, job.scan, stride, ang_step, local_cfg.n_hypotheses,
                                    remaining);
        }
      }
      if (atlas_soft_fallback.valid) {
        if (!gres.valid || (gres.timed_out && gres.score < atlas_soft_fallback.score)) {
          atlas_soft_fallback.expanded_nodes += gres.expanded_nodes;
          gres = std::move(atlas_soft_fallback);
        } else {
          gres.expanded_nodes += atlas_soft_fallback.expanded_nodes;
        }
      }
      if (limited && remaining_ms() <= 0.0) {
        gres.timed_out = true;
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double cpu_ms = cpu_timer.elapsed_ms();
    last_cpu_us_.store(static_cast<std::uint64_t>(std::max(0.0, cpu_ms * 1e3)),
                       std::memory_order_release);

    const bool result_valid = gres.valid;
    const bool result_timed_out = gres.timed_out;
    const double result_score = gres.score;
    bool accepted_epoch = false;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      running_ = false;
      if (job.epoch == epoch_) {
        GlobalWorkerResult published;
        published.request_id = job.request_id;
        published.stamp_s = job.stamp_s;
        published.elapsed_ms = elapsed_ms;
        published.cpu_ms = cpu_ms;
        published.result = std::move(gres);
        published.cold_lacks_structure = cold_lacks_structure;
        published.cold_view =
            job.cold && !job.cold->views.empty() ? job.cold->views.back().scan : nullptr;
        const bool is_cold = static_cast<bool>(published.cold_view);
        if (is_cold) {
          latest_cold_result_ = std::move(published);
          has_cold_result_ = true;
        } else {
          latest_normal_result_ = std::move(published);
          has_normal_result_ = true;
        }
        last_result_was_cold_ = is_cold;
        accepted_epoch = true;
      }
      busy_.store(has_pending_, std::memory_order_release);
    }
    {
      std::ostringstream msg;
      msg << "request_id=" << job.request_id << " accepted_epoch=" << accepted_epoch
          << " valid=" << result_valid << " timed_out=" << result_timed_out
          << " score=" << result_score << " wall_ms=" << elapsed_ms << " cpu_ms=" << cpu_ms;
      log_message(LogLevel::kInfo, "CPU_GLOBAL", msg.str());
    }
    if (accepted_epoch) {
      completed_.fetch_add(1u, std::memory_order_release);
      res_cv_.notify_all();
    }
  }
}

}  // namespace sloc
