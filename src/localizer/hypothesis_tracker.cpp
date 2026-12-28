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

// ============================================================================
// LocalizerCore 多假设序贯贝叶斯队列、异常监测与全局重定位恢复
// （从 localizer_core.cpp 拆分）
// ============================================================================
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

#include "cold_start.hpp"
#include "tracking_support.hpp"
#include "localizer_core_internal.hpp"
#include "scan_slam/common/logging.hpp"
#include "scan_slam/localizer/localizer_core.hpp"

namespace sloc
{

namespace
{

using detail::compute_inlier_ratio;
using detail::evaluate_observation;
using detail::is_finite_pose;
using detail::is_valid_spd_cov3;
using detail::ScanObservation;

// BnB and odometry already place each mode in a local basin. Bound the coarse
// grid for dense scans, retaining all beams for GN and physical verification.
MatchOptions recovery_options(const Matcher & matcher, const Scan & scan, MatchOptions opt)
{
  if (scan.points.size() >= 512 && dynamic_cast<const ComposedMatcher *>(&matcher)) {
    opt.correlative_two_stage = false;
    opt.step_lin = std::max(opt.step_lin, 0.05);
    opt.step_ang = std::max(opt.step_ang, 0.05);
    opt.max_iterations = std::min(opt.max_iterations, 10);
  }
  return opt;
}

// Nearby parallel walls can account for almost all returns at either heading.
// Require independent support from the longest rays before acquiring a new basin.
Scan long_returns(const Scan & scan)
{
  constexpr std::size_t kMinRays = 16;
  const std::size_t count = std::min<std::size_t>(256, scan.points.size() / 10);
  if (count < kMinRays) {return {};}
  const bool origins = scan.origins.size() == scan.points.size();
  std::vector<std::pair<double, std::size_t>> ranges;
  ranges.reserve(scan.points.size());
  for (std::size_t i = 0; i < scan.points.size(); ++i) {
    const auto & p = scan.points[i];
    const double r2 = origins ? (p - scan.origins[i]).squaredNorm() : p.squaredNorm();
    if (std::isfinite(r2)) {
      ranges.emplace_back(r2, i);
    }
  }
  if (ranges.size() < count) {return {};}
  auto start = ranges.end() - count;
  std::nth_element(ranges.begin(), start, ranges.end());
  Scan tail;
  tail.points.reserve(count);
  for (auto it = start; it != ranges.end(); ++it) {
    tail.points.push_back(scan.points[it->second]);
  }
  return tail;
}

double compute_reflector_and_anchor_bonus(
  const IntensityLayer2D * intensity_layer,
  const Pose2 & pose,
  const Scan & scan,
  double reflector_thresh,
  double reflector_bonus,
  bool has_anchor,
  const Pose2 & anchor_pose,
  double anchor_radius_m,
  double anchor_bonus)
{
  double bonus = 0.0;
  if (has_anchor && anchor_radius_m > 0.0 && anchor_bonus > 0.0) {
    const double d = std::hypot(pose.x - anchor_pose.x, pose.y - anchor_pose.y);
    if (d <= anchor_radius_m) {
      bonus += anchor_bonus * (1.0 - 0.5 * (d / anchor_radius_m));
    }
  }
  if (intensity_layer != nullptr && !intensity_layer->empty() &&
    scan.hasIntensities() && reflector_bonus > 0.0)
  {
    const double cs = std::cos(pose.theta);
    const double sn = std::sin(pose.theta);
    int high_pts = 0;
    int matched_pts = 0;
    for (std::size_t i = 0; i < scan.points.size(); ++i) {
      if (static_cast<double>(scan.intensities[i]) < reflector_thresh) {
        continue;
      }
      ++high_pts;
      const double wx = pose.x + cs * scan.points[i].x() - sn * scan.points[i].y();
      const double wy = pose.y + sn * scan.points[i].x() + cs * scan.points[i].y();
      double map_mean = 0.0;
      double map_w = 0.0;
      if (intensity_layer->sampleWorld(wx, wy, map_mean, map_w) &&
        map_w > 0.0 && map_mean >= reflector_thresh * 0.75)
      {
        ++matched_pts;
      }
    }
    if (high_pts >= 2 && matched_pts > 0) {
      const double ratio =
        static_cast<double>(matched_pts) / static_cast<double>(high_pts);
      bonus += reflector_bonus * ratio;
    }
  }
  return bonus;
}

}  // namespace

// Retain a bounded set of spatially separated views. Re-observing one
// symmetric hallway at rest must not accumulate independent votes.
void LocalizerCore::remember_recovery_view(const Scan & scan)
{
  if (!has_odom_ || !cfg_.use_visibility_check) {
    recovery_views_.clear();
    return;
  }
  if (!recovery_views_.empty()) {
    const auto delta = recovery_views_.back().odom.inverse() * last_odom_;
    if (std::hypot(delta.x, delta.y) < 0.5 && std::abs(delta.theta) < 0.35) {return;}
  }
  auto rays = long_returns(scan);
  if (rays.points.empty()) {return;}
  if (recovery_views_.size() >= 4) {recovery_views_.pop_front();}
  recovery_views_.push_back({last_odom_, std::move(rays)});
}

bool LocalizerCore::supports_new_basin(
  const Pose2 & pose, const Scan & scan, const Cov3 * lock_cov) const
{
  if (!cfg_.use_visibility_check || has_external_anchor_) {return true;}
  if (!first_fix_ && has_odom_ && detail::supports_cold_scan(scan) &&
    !detail::cold_pose_visible(*field_, pose, scan, lock_cov))
  {
    return false;
  }
  const auto rays = long_returns(scan);
  if (rays.points.empty()) {return true;}
  const double gate = 2.0 * cfg_.match_opt.inlier_gate;
  if (compute_inlier_ratio(*field_, pose, rays, gate) < cfg_.min_inlier_ratio) {
    return false;
  }
  // Reproject older returns without scan matching. A mode that slides down
  // a parallel wall can otherwise obtain a high score at every frame.
  const auto map_from_odom = pose * last_odom_.inverse();
  for (const auto & view : recovery_views_) {
    const Pose2 past_pose = map_from_odom * view.odom;
    if (compute_inlier_ratio(*field_, past_pose, view.rays, gate * 1.5) <
      cfg_.min_inlier_ratio)
    {
      return false;
    }
  }
  return true;
}

void LocalizerCore::add_hypotheses(const std::vector<Pose2> & hyps)
{
  const bool was_empty = hypotheses_.empty();
  for (const auto & p : hyps) {
    if (!is_finite_pose(p)) {
      continue;
    }
    const Pose2 clean_p(p.x, p.y, wrap_angle(p.theta));
    bool duplicate = false;
    for (const auto & existing : hypotheses_) {
      if (std::hypot(existing.pose.x - clean_p.x, existing.pose.y - clean_p.y) < 0.35 &&
        std::abs(wrap_angle(existing.pose.theta - clean_p.theta)) < 0.25)
      {
        duplicate = true;
        break;
      }
    }
    if (duplicate) {
      continue;
    }
    Hypothesis h;
    h.pose = clean_p;
    h.seed_pose = clean_p;
    if (hypotheses_.size() < cfg_.max_hypotheses) {
      hypotheses_.push_back(h);
    } else {
      // 僵尸淘汰替换：优先覆盖未确认且历史 EMA 最低的槽位，防止死假设永久占满队列
      int evict_idx = -1;
      double worst_ema = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
        if (hypotheses_[i].confirm_count == 0 && hypotheses_[i].ema_score < worst_ema) {
          worst_ema = hypotheses_[i].ema_score;
          evict_idx = static_cast<int>(i);
        }
      }
      if (evict_idx >= 0) {
        hypotheses_[static_cast<std::size_t>(evict_idx)] = h;
      }
    }
  }
  if (hypotheses_.size() > 1) {
    bool has_distinct_pair = false;
    for (std::size_t i = 0; i < hypotheses_.size() && !has_distinct_pair; ++i) {
      for (std::size_t j = i + 1; j < hypotheses_.size(); ++j) {
        if (std::hypot(
            hypotheses_[i].pose.x - hypotheses_[j].pose.x,
            hypotheses_[i].pose.y - hypotheses_[j].pose.y) >= 0.8 ||
          std::abs(wrap_angle(hypotheses_[i].pose.theta - hypotheses_[j].pose.theta)) >= 0.35)
        {
          has_distinct_pair = true;
          break;
        }
      }
    }
    if (has_distinct_pair) {
      for (auto & h : hypotheses_) {
        h.seeded_ambiguous = true;
      }
    }
  }
  if (!hypotheses_.empty()) {
    stable_tracking_streak_ = 0;
    if (was_empty && !first_fix_ && has_odom_) {
      odom_at_last_scan_ = last_odom_;
    }
  }
}

void LocalizerCore::clear_hypotheses()
{
  hypotheses_.clear();
}

std::vector<Pose2> LocalizerCore::hypothesis_poses() const
{
  std::vector<Pose2> out;
  out.reserve(hypotheses_.size());
  for (const auto & h : hypotheses_) {
    out.push_back(h.pose);
  }
  return out;
}

void LocalizerCore::propagate_hypotheses(const Pose2 & delta)
{
  for (auto & h : hypotheses_) {
    h.pose = h.pose * delta;
  }
}

bool LocalizerCore::try_promote_hypotheses(
  const Scan & scan, const Pose2 & motion_delta, CoreOutput & out)
{
  if (hypotheses_.empty() || !field_ || !matcher_) {
    return false;
  }
  // Preserve explicit user-supplied hypotheses. A manual global search with
  // odometry still has a useful reference for detecting corridor reversals.
  const bool protect_continuity = first_fix_ && !has_external_anchor_ &&
    (!manual_global_ || (has_odom_ && hypotheses_.front().from_global_search));
  const auto opt = recovery_options(*matcher_, scan, cfg_.match_opt);
  const int req_frames = std::max(1, cfg_.hyp_confirm_frames);
  const int ambig_frames = std::max(req_frames, cfg_.hyp_ambiguous_confirm_frames);
  const bool real_scan = scan.points.size() >= 16;
  const double p_bg = std::clamp(
    std::max(cfg_.min_score, 0.5 * (cfg_.min_score + cfg_.hyp_min_score)), 0.15, 0.65);

  // 运动新息门控因子 γ_motion：真实几何扫描在原地静止且多峰平手时 γ=0，
  // 杜绝静态相关性假收敛（陷阱 1）
  const double d0 = std::max(0.15, field_->sigma_m_);
  const double raw_motion =
    std::hypot(motion_delta.x, motion_delta.y) / d0 +
    std::abs(motion_delta.theta) / 0.15;

  struct EvalEntry
  {
    bool valid{false};
    bool ok{false};
    double ll{0.0};
    double eff_q{0.0};
    MatchResult mr{};
  };
  std::vector<EvalEntry> evals(hypotheses_.size());

  int best_idx = -1;
  double best_score = -1.0;
  double frame_best_score = -1.0;
  int top_valid_idx = -1;
  double top_valid_eff_q = -1.0;
  double max_score_innov = 0.0;
  int live_ok_count = 0;

  const auto is_far_from_anchor = [&](const Pose2 & p) {
      return std::hypot(p.x - last_pose_.x, p.y - last_pose_.y) > cfg_.global_jump_min_dist ||
             std::abs(wrap_angle(p.theta - last_pose_.theta)) > 0.8;
    };
  const auto is_distinct = [](const Pose2 & a, const Pose2 & b) {
      return std::hypot(a.x - b.x, a.y - b.y) >= 0.8 ||
             std::abs(wrap_angle(a.theta - b.theta)) >= 0.35;
    };

  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    auto & h = hypotheses_[i];
    MatchResult mr = matcher_->match(*field_, h.pose, scan, opt);
    bool visible = true;
    const bool valid_match = mr.valid &&
      is_finite_pose(mr.pose) &&
      std::isfinite(mr.score) &&
      std::isfinite(mr.inlier_ratio);
    if (valid_match) {
      const ScanObservation obs = evaluate_observation(
        *field_, mr.pose, scan, mr.score, mr.inlier_ratio,
        cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
      mr.score = obs.global_rank_score();
      mr.inlier_ratio = obs.geom_inlier;
      visible = !cfg_.use_visibility_check || obs.wall_visibility >= cfg_.min_wall_visibility;
      if (h.eval_count > 0) {
        max_score_innov = std::max(max_score_innov, std::abs(mr.score - h.last_score));
      }
      // 正交物理对数似然：几何贴合 + 内点支撑 + 硬物理惩罚独立叠加，避免混合标量耦合
      const double eff_q = std::sqrt(
        std::max(mr.score, 0.05) * std::max(mr.inlier_ratio, 0.05));
      evals[i].eff_q = eff_q;
      const double phys_ll = (obs.wall_visibility < cfg_.min_wall_visibility) ?
        2.0 * std::log(std::max(obs.wall_visibility, 0.05)) : 0.0;
      evals[i].ll = 6.0 * std::log(eff_q / p_bg) + phys_ll;
      if (eff_q > top_valid_eff_q) {
        top_valid_eff_q = eff_q;
        top_valid_idx = static_cast<int>(i);
      }
    } else {
      // 软化单帧失效惩罚，避免瞬时行人遮挡一帧清空十余帧累积的正确假设优势
      evals[i].ll = -1.8;
    }
    evals[i].valid = valid_match;
    evals[i].mr = mr;
    if (valid_match) {
      h.ema_score = (h.eval_count == 0) ? mr.score : (0.7 * h.ema_score + 0.3 * mr.score);
      ++h.eval_count;
      if (mr.inlier_ratio >= cfg_.min_inlier_ratio) {
        frame_best_score = std::max(frame_best_score, mr.score);
      }
    } else {
      h.ema_score = (h.eval_count == 0) ? 0.0 : (0.7 * h.ema_score);
      ++h.eval_count;
    }
    const bool ok = valid_match && visible &&
      mr.score >= cfg_.hyp_min_score &&
      mr.inlier_ratio >= cfg_.hyp_min_inlier;
    evals[i].ok = ok;
    if (ok) {
      ++live_ok_count;
      h.pose = Pose2(mr.pose.x, mr.pose.y, wrap_angle(mr.pose.theta));
      h.last_score = mr.score;
      ++h.confirm_count;
      const int eff_req_frames = (real_scan && h.needs_confirmation) ?
        std::max(req_frames, 3) : req_frames;
      if (h.confirm_count >= eff_req_frames && mr.score > best_score) {
        best_score = mr.score;
        best_idx = static_cast<int>(i);
      }
    } else {
      if (valid_match && mr.score >= cfg_.min_score &&
        mr.inlier_ratio >= cfg_.min_inlier_ratio)
      {
        h.pose = Pose2(mr.pose.x, mr.pose.y, wrap_angle(mr.pose.theta));
      }
      if (valid_match) {
        h.last_score = mr.score;
      }
      // 滞回退火：单帧偶发遮挡不直接清零，防低分次优对称峰趁虚抢先晋升
      h.confirm_count = std::max(0, h.confirm_count - 1);
    }
  }

  // 区分“真正对称平手多峰”与“主峰显著领先弱干扰峰”：
  // 仅当存在与当前最优质量空间分离且综合质量差 < sym_freeze_margin 的近乎等价竞争峰时，
  // 静止期才冻结 γ=0；若主峰已明确领先全部异地候选，允许静止期累积后验，避免永不晋升死锁。
  double distinct_runner_eff_q = -1.0;
  if (top_valid_idx >= 0) {
    const Pose2 & top_pose = evals[static_cast<std::size_t>(top_valid_idx)].mr.pose;
    for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
      if (static_cast<int>(i) == top_valid_idx || !evals[i].valid) {continue;}
      if (evals[i].mr.score < cfg_.min_score || evals[i].mr.inlier_ratio < cfg_.min_inlier_ratio) {
        continue;
      }
      if (is_distinct(evals[i].mr.pose, top_pose)) {
        distinct_runner_eff_q = std::max(distinct_runner_eff_q, evals[i].eff_q);
      }
    }
  }
  const double sym_freeze_margin = std::min(0.04, 0.5 * cfg_.hyp_ambiguity_margin);
  const double sym_clear_margin = std::max(sym_freeze_margin + 0.04, cfg_.hyp_ambiguity_margin);
  double stationary_gamma = 0.8;
  if (distinct_runner_eff_q >= 0.0) {
    const double eff_gap = top_valid_eff_q - distinct_runner_eff_q;
    const double ramp = std::clamp(
      (eff_gap - sym_freeze_margin) / std::max(1e-6, sym_clear_margin - sym_freeze_margin),
      0.0, 1.0);
    stationary_gamma = 0.8 * ramp;
  }

  // 更新序贯贝叶斯对数权重：对称平手且静止时 γ=0；在 [freeze, clear] 区间平滑过渡避免阶跃假锁
  const double env_innov_gate = std::clamp((max_score_innov - 0.08) / 0.15, 0.0, 0.6);
  const double motion_gamma = std::clamp(raw_motion + env_innov_gate, 0.0, 1.0);
  double gamma = 1.0;
  if (real_scan && live_ok_count > 1) {
    gamma = std::max(motion_gamma, stationary_gamma);
  }

  double max_lw = 0.0;  // 含虚拟离群零假设 log_w_null = 0.0
  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    auto & h = hypotheses_[i];
    if (h.eval_count == 1 && protect_continuity &&
      evals[i].valid && !is_far_from_anchor(evals[i].mr.pose))
    {
      h.log_weight += 2.2;
    }
    const double step_g = (evals[i].ll < 0.0) ? 1.0 : gamma;
    h.log_weight = std::clamp(h.log_weight + step_g * evals[i].ll, -12.0, 30.0);
    max_lw = std::max(max_lw, h.log_weight);
  }
  if (max_lw > 20.0) {
    const double shift = max_lw - 20.0;
    for (auto & h : hypotheses_) {
      h.log_weight -= shift;
    }
  }

  auto prune_dead_hypotheses = [&]() {
      hypotheses_.erase(
        std::remove_if(
          hypotheses_.begin(), hypotheses_.end(),
          [&](const Hypothesis & h) {
            return h.eval_count >= 4 && h.confirm_count == 0 &&
                   (h.ema_score < cfg_.min_score || h.log_weight < -6.0);
          }),
        hypotheses_.end());
    };

  if (best_idx < 0 ||
    (hypotheses_.size() > 1 && frame_best_score >= best_score + 0.08))
  {
    prune_dead_hypotheses();
    return false;
  }

  bool local_reanchored = false;
  MatchResult best_mr = evals[best_idx].mr;

  // 远距离候选的连续性保护：
  // 拟晋升为远距离/反朝向假设时，优先核验锚点附近是否存在健康局部匹配；若存在且远端分差
  // 未超过跳变裕度，则抑制跨区瞬移，改由局部连续假设/重锚定接管。
  if (protect_continuity && is_far_from_anchor(best_mr.pose)) {
    int local_idx = -1;
    double local_best_score = -1.0;
    for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
      if (!evals[i].valid || is_far_from_anchor(evals[i].mr.pose)) {
        continue;
      }
      const auto & m = evals[i].mr;
      if (m.score >= cfg_.min_score && m.inlier_ratio >= cfg_.min_inlier_ratio &&
        m.score > local_best_score)
      {
        local_best_score = m.score;
        local_idx = static_cast<int>(i);
      }
    }
    if (local_idx >= 0 && best_score < local_best_score + cfg_.global_jump_score_margin) {
      if (evals[local_idx].ok && hypotheses_[local_idx].confirm_count >= req_frames) {
        best_idx = local_idx;
        best_score = local_best_score;
        best_mr = evals[local_idx].mr;
        local_reanchored = true;
      } else {
        prune_dead_hypotheses();
        return false;
      }
    } else {
      MatchResult local_mr = matcher_->match(
        *field_, last_pose_, scan, opt);
      const bool local_valid = local_mr.valid &&
        is_finite_pose(local_mr.pose) &&
        std::isfinite(local_mr.score) &&
        std::isfinite(local_mr.inlier_ratio);
      ScanObservation local_obs;
      if (local_valid) {
        local_obs = evaluate_observation(
          *field_, local_mr.pose, scan, local_mr.score, local_mr.inlier_ratio,
          cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
        local_mr.score = local_obs.global_rank_score();
      }
      const bool local_healthy = local_valid && !is_far_from_anchor(local_mr.pose) &&
        local_obs.wall_visibility >= cfg_.min_wall_visibility &&
        local_mr.score >= cfg_.min_score &&
        local_mr.inlier_ratio >= cfg_.min_inlier_ratio;
      if (local_healthy && best_score < local_mr.score + cfg_.global_jump_score_margin) {
        best_mr = local_mr;
        local_reanchored = true;
      }
    }
  }

  // 序贯贝叶斯后验晋升检验（SPRT）：
  // 真实激光扫描下计算 P(H_best | Z_{1:t}) >= hyp_promote_posterior (0.95)；
  // 极简桩点云测试 (<16 束) 保留兼容帧数计数契约。
  if (!local_reanchored) {
    if (real_scan) {
      const auto & best_h = hypotheses_[static_cast<std::size_t>(best_idx)];
      const double lw_best = best_h.log_weight;
      const double m_lw = std::max(0.0, lw_best);
      double sum_exp = std::exp(lw_best - m_lw) + std::exp(0.0 - m_lw);
      for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
        if (static_cast<int>(i) == best_idx) {continue;}
        if (evals[i].valid && is_distinct(evals[i].mr.pose, best_mr.pose)) {
          sum_exp += std::exp(hypotheses_[i].log_weight - m_lw);
        }
      }
      const double posterior = std::exp(lw_best - m_lw) / std::max(1e-12, sum_exp);
      const double req_post = std::clamp(cfg_.hyp_promote_posterior, 0.55, 0.999);
      if (posterior < req_post) {
        // An opposite heading needs a fresh global observation even if
        // it eventually wins. During a turn in place, re-query once it
        // has majority support and passes the physical checks.
        if (best_h.opposed_to_global_peak && best_h.needs_confirmation && posterior > 0.5 &&
          !first_fix_ && cold_start_fn_ &&
          has_odom_ && !has_external_anchor_ && detail::supports_cold_scan(scan) &&
          std::abs(motion_delta.theta) > 0.01 && recovery_views_.size() >= detail::kMinColdViews &&
          cfg_.cold_ambig_min_rot_rad > 0.0 &&
          std::abs(wrap_angle(last_odom_.theta - recovery_views_.front().odom.theta)) >=
          cfg_.cold_ambig_min_rot_rad &&
          std::all_of(recovery_views_.begin(), recovery_views_.end(), [&](const RecoveryView & v) {
            return (v.odom.trans() - last_odom_.trans()).norm() < 0.05;
          }) && supports_new_basin(best_mr.pose, scan))
        {
          clear_hypotheses();
          return false;
        }
        prune_dead_hypotheses();
        return false;
      }
      // 多峰对称环境下的远距离自动跳变保护：若候选源自多峰歧义池且远离上一锚点，
      // 必须具备极高几何置信度（score>=0.85 且 inlier>=0.75）或经历足够累积运动消歧
      // （位移>=0.50m 或旋转>=0.35rad），防止对称圆弧走廊中短距离内误锁镜像假峰。
      // The opposite mode may eliminate its rival using very similar views.
      // Keep it in the posterior, but require a new global observation to
      // acquire that heading. A genuine turn preserves the seed's provenance.
      if (best_h.opposed_to_global_peak) {
        clear_hypotheses();
        return false;
      }
      const double net_disp = std::hypot(
        best_mr.pose.x - best_h.seed_pose.x,
        best_mr.pose.y - best_h.seed_pose.y);
      const double net_rot = std::abs(
        wrap_angle(best_mr.pose.theta - best_h.seed_pose.theta));
      // A high-scoring sliding mode never satisfies prune_dead_hypotheses()
      // and would prevent another search indefinitely. Drop only that mode.
      // Other candidates still have to pass verification on a fresh scan.
      double recheck_distance = net_disp;
      if (has_odom_ && best_h.has_seed_odom && best_h.eval_count >= 2 &&
        best_h.from_global_search)
      {
        const auto wheel_delta = best_h.seed_odom.inverse() * last_odom_;
        const double odom_disp = wheel_delta.trans().norm();
        double slip = std::abs(net_disp - odom_disp);
        if (!first_fix_ && !has_external_anchor_) {
          // A mode can slide backwards along a parallel wall and still
          // match the distance travelled. Compare in the seed's map frame.
          const Pose2 predicted = best_h.seed_pose * wheel_delta;
          slip = (best_mr.pose.trans() - predicted.trans()).norm();
          // A lagging local fit must not postpone global disambiguation.
          recheck_distance = std::max(net_disp, odom_disp);
        }
        if (slip > std::max(0.30, 0.50 * odom_disp)) {
          std::ostringstream msg;
          msg << "req_id=" << best_h.source_request_id
              << " reason=odom_slip travel_m=" << net_disp << " odom_m=" << odom_disp
              << " residual_m=" << slip;
          log_message(LogLevel::kInfo, "HYP_REJECT", msg.str());
          hypotheses_.erase(hypotheses_.begin() + best_idx);
          prune_dead_hypotheses();
          return false;
        }
      }
      if (!first_fix_ && best_h.seeded_ambiguous &&
        (cfg_.cold_ambig_min_disp_m > 0.0 || cfg_.cold_ambig_min_rot_rad > 0.0))
      {
        // Revalidate translated, ambiguous modes with a fresh global search.
        // Pure rotation keeps the sensor at the same location. After translation
        // local refinement alone can silently discard the opposite corridor.
        if (has_odom_ && !has_external_anchor_ && best_h.from_global_search &&
          !best_h.needs_confirmation && recovery_views_.size() > 1 &&
          cfg_.cold_ambig_min_disp_m > 0.0 && recheck_distance >= cfg_.cold_ambig_min_disp_m)
        {
          clear_hypotheses();
          return false;
        }
        bool still_competing = false;
        for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
          if (static_cast<int>(i) == best_idx || !evals[i].ok) {continue;}
          if (is_distinct(evals[i].mr.pose, best_mr.pose) &&
            (best_score - evals[i].mr.score) < cfg_.hyp_ambiguity_margin)
          {
            still_competing = true;
            break;
          }
        }
        const bool enough_cold_motion =
          (cfg_.cold_ambig_min_disp_m > 0.0 && net_disp >= cfg_.cold_ambig_min_disp_m) ||
          (cfg_.cold_ambig_min_rot_rad > 0.0 && net_rot >= cfg_.cold_ambig_min_rot_rad);
        if (still_competing && (!enough_cold_motion ||
          (has_odom_ && !has_external_anchor_ && recovery_views_.size() > 1 &&
          net_rot < cfg_.cold_ambig_min_rot_rad))) {
          prune_dead_hypotheses();
          return false;
        }
      }
      if (protect_continuity && is_far_from_anchor(best_mr.pose) &&
        best_h.seeded_ambiguous)
      {
        const bool high_geom_lock =
          best_mr.score >= 0.85 && best_mr.inlier_ratio >= 0.75;
        const bool enough_motion = net_disp >= 0.50 || net_rot >= 0.35;
        if (!high_geom_lock && (!enough_motion || (has_odom_ && best_h.from_global_search)))
        {
          prune_dead_hypotheses();
          return false;
        }
      }
    } else if (hypotheses_.size() > 1) {
      double competing_score = -1.0;
      double competing_ema = -1.0;
      for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
        if (static_cast<int>(i) == best_idx || !evals[i].ok) {
          continue;
        }
        if (is_distinct(evals[i].mr.pose, best_mr.pose)) {
          competing_score = std::max(competing_score, evals[i].mr.score);
          competing_ema = std::max(competing_ema, hypotheses_[i].ema_score);
        }
      }
      const bool ambiguous = competing_score >= 0.0 &&
        (best_score - competing_score) < cfg_.hyp_ambiguity_margin;
      if (ambiguous) {
        const int c = hypotheses_[best_idx].confirm_count;
        if (c < ambig_frames) {
          prune_dead_hypotheses();
          return false;
        }
        if (protect_continuity && is_far_from_anchor(best_mr.pose) &&
          hypotheses_[best_idx].ema_score < competing_ema + 0.02 &&
          c < ambig_frames * 2)
        {
          prune_dead_hypotheses();
          return false;
        }
      }
    }
  }

  if (!local_reanchored && !has_external_anchor_ &&
    (!first_fix_ || is_far_from_anchor(best_mr.pose)) &&
    !supports_new_basin(best_mr.pose, scan,
      hypotheses_[best_idx].from_global_search ? &best_mr.covariance : nullptr))
  {
    clear_hypotheses();
    return false;
  }

  {
    const auto & promoted_h = hypotheses_[static_cast<std::size_t>(best_idx)];
    std::ostringstream pmsg;
    pmsg << "req_id=" << promoted_h.source_request_id
         << " pose=" << best_mr.pose.x << "," << best_mr.pose.y << ","
         << wrap_angle(best_mr.pose.theta)
         << " score=" << best_mr.score << " inlier=" << best_mr.inlier_ratio
         << " confirm=" << promoted_h.confirm_count
         << " local_reanchored=" << local_reanchored;
    log_message(LogLevel::kInfo, "HYP_PROMOTE", pmsg.str());
  }
  has_external_anchor_ = false;
  last_pose_ = Pose2(best_mr.pose.x, best_mr.pose.y, wrap_angle(best_mr.pose.theta));
  Cov3 pose_cov = Cov3::Identity() * 0.04;
  if (is_valid_spd_cov3(best_mr.covariance)) {
    pose_cov = 0.5 * (best_mr.covariance + best_mr.covariance.transpose());
  }
  const double bias_var = std::max(1e-9, P4_(3, 3));
  P4_ = Cov4::Zero();
  P4_.topLeftCorner<3, 3>() = pose_cov;
  P4_(3, 3) = bias_var;
  state_ = LocState::TRACKING;
  manual_global_ = false;
  unverified_travel_m_ = -1.0;
  reset_local_recovery();
  recovery_views_.clear();
  reject_streak_ = 0;
  global_fail_streak_ = 0;
  stable_tracking_streak_ = 0;
  first_fix_ = true;
  clear_hypotheses();
  anomaly_window_.clear();

  out.pose = last_pose_;
  out.covariance = last_cov();
  out.state = state_;
  out.accepted = true;
  out.score = best_mr.score;
  out.inlier_ratio = best_mr.inlier_ratio;
  out.reject_streak = 0;
  return true;
}

void LocalizerCore::record_anomaly(bool is_bad)
{
  if (cfg_.anomaly_window <= 0) {
    return;
  }
  anomaly_window_.push_back(is_bad);
  while (static_cast<int>(anomaly_window_.size()) > cfg_.anomaly_window) {
    anomaly_window_.pop_front();
  }
}

int LocalizerCore::anomaly_count() const
{
  int cnt = 0;
  for (bool b : anomaly_window_) {
    if (b) {
      ++cnt;
    }
  }
  return cnt;
}

std::vector<LocalizerCore::GlobalEvalCand> LocalizerCore::evaluate_global_candidates(
  const GlobalResult & gres, const Scan & active_scan) const
{
  std::vector<Pose2> raw_cands;
  raw_cands.reserve(1 + gres.alternates.size());
  raw_cands.push_back(gres.pose);
  for (const auto & alt : gres.alternates) {
    if (is_finite_pose(alt)) {
      raw_cands.push_back(alt);
    }
  }

  MatchOptions cand_opt = recovery_options(*matcher_, active_scan, cfg_.match_opt);
  cand_opt.window_lin = std::max(cand_opt.window_lin, 0.20);
  cand_opt.window_ang = std::max(cand_opt.window_ang, 0.15);

  std::vector<GlobalEvalCand> cands;
  cands.reserve(raw_cands.size());

  for (std::size_t i = 0; i < raw_cands.size(); ++i) {
    const Pose2 & p0 = raw_cands[i];
    const MatchResult mr = matcher_->match(*field_, p0, active_scan, cand_opt);
    GlobalEvalCand ec;
    if (mr.valid && is_finite_pose(mr.pose) &&
      std::isfinite(mr.score) && std::isfinite(mr.inlier_ratio))
    {
      ec.pose = Pose2(mr.pose.x, mr.pose.y, wrap_angle(mr.pose.theta));
      const ScanObservation obs = evaluate_observation(
        *field_, ec.pose, active_scan, mr.score, mr.inlier_ratio,
        cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
      ec.eff_score = obs.global_rank_score();
      ec.inlier = obs.geom_inlier;
      ec.wall_visibility = obs.wall_visibility;
      ec.frontier_visibility = obs.frontier_visibility;
      if (is_valid_spd_cov3(mr.covariance)) {
        ec.cov = 0.5 * (mr.covariance + mr.covariance.transpose());
        ec.has_cov = true;
      }
    } else if (i == 0 && std::isfinite(gres.score)) {
      ec.pose = Pose2(p0.x, p0.y, wrap_angle(p0.theta));
      const double raw_in = compute_inlier_ratio(
        *field_, ec.pose, active_scan, cfg_.match_opt.inlier_gate);
      const ScanObservation obs = evaluate_observation(
        *field_, ec.pose, active_scan, gres.score, raw_in,
        cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
      ec.eff_score = obs.global_rank_score();
      ec.inlier = obs.geom_inlier;
      ec.wall_visibility = obs.wall_visibility;
      ec.frontier_visibility = obs.frontier_visibility;
    } else {
      continue;
    }
    if (i == 0 && local_recovery_.still) {
      // A fresh scan must still support the original peak. Avoid matching
      // the remaining modes on frames that cannot possibly lock it.
      if (!ec.has_cov || !local_recovery_.still->agrees(ec.pose)) {return {};}
      if (!supports_new_basin(ec.pose, active_scan, &ec.cov)) {
        // Limit the correction from a well supported live fit before
        // trying the original global seed. A deeply trimmed solve from
        // the latter can drift along a wall. Neither fit gets to trade
        // full-scan score or inliers for improved ray visibility.
        const auto refit = [&](const Pose2 & seed, double trim, double huber, int iterations) {
            auto opt = cand_opt;
            opt.trim_dist = std::min(opt.trim_dist, trim);
            opt.huber_delta = std::min(opt.huber_delta, huber);
            opt.max_iterations = std::min(opt.max_iterations, iterations);
            const auto fit = FieldGnMatcher{}.match(*field_, seed, active_scan, opt);
            if (!fit.valid || !is_finite_pose(fit.pose) || !is_valid_spd_cov3(fit.covariance) ||
              (ec.pose.trans() - fit.pose.trans()).norm() > .05 ||
              std::abs(wrap_angle(ec.pose.theta - fit.pose.theta)) > .03 ||
              !local_recovery_.still->agrees(fit.pose))
            {
              return false;
            }
            const auto obs = evaluate_observation(
              *field_, fit.pose, active_scan, fit.score, fit.inlier_ratio, opt.inlier_gate, true);
            if (!(obs.global_rank_score() >= ec.eff_score && obs.geom_inlier >= ec.inlier) ||
              !supports_new_basin(fit.pose, active_scan, &fit.covariance))
            {
              return false;
            }
            ec.pose = fit.pose;
            ec.eff_score = obs.global_rank_score();
            ec.inlier = obs.geom_inlier;
            ec.wall_visibility = obs.wall_visibility;
            ec.frontier_visibility = obs.frontier_visibility;
            ec.cov = fit.covariance;
            return true;
          };
        // A tight trim can discard a distant wall that constrains
        // translation. Try two bounded steps with those returns, or a
        // single step from the search seed before it drifts. Only the
        // solver weights change. Every proposal still needs the same
        // full-scan score, inliers, covariance and visibility checks.
        const double support = std::min(.20, 2. * cand_opt.inlier_gate);
        // Re-use only the pose of the original verified peak, never its
        // score or covariance. A fresh two-step solve on a cell-wide band
        // can recover a corner that was lost in the live coarse fit.
        const auto & winner = local_recovery_.still->winner;
        const double band = std::min(.05, field_->grid().resolution);
        if (!refit(ec.pose, .08, .07, 5) && !refit(ec.pose, .10, .05, 2) &&
          !refit(winner, band, .03, 2) && !refit(p0, .10, .05, 2) &&
          !refit(p0, .10, .03, cand_opt.max_iterations) &&
          !refit(ec.pose, support, .05, 2) && !refit(p0, .08, .07, 1))
        {
          return {};
        }
      }
    }
    if (ec.eff_score > 0.10) {
      cands.push_back(ec);
    }
  }

  std::sort(cands.begin(), cands.end(),
    [](const GlobalEvalCand & a, const GlobalEvalCand & b) {
      return a.eff_score > b.eff_score;
    });

  std::vector<GlobalEvalCand> dedup;
  dedup.reserve(cands.size());
  for (const auto & c : cands) {
    bool same = false;
    for (const auto & k : dedup) {
      if (std::hypot(c.pose.x - k.pose.x, c.pose.y - k.pose.y) < 0.50 &&
        std::abs(wrap_angle(c.pose.theta - k.pose.theta)) < 0.35)
      {
        same = true;
        break;
      }
    }
    if (!same) {
      dedup.push_back(c);
    }
  }

  if (dedup.empty()) {
    std::ostringstream msg;
    msg << "req_id=" << gres.request_id
        << " source=" << (gres.source.empty() ? "unknown" : gres.source)
        << " reason=no_usable_candidate timed_out=" << gres.timed_out
        << " expanded=" << gres.expanded_nodes << " raw_score=" << gres.score
        << " raw_candidates=" << raw_cands.size();
    log_message(LogLevel::kInfo, "GLOBAL_VERIFY", msg.str());
    return dedup;
  }

  // MapPrior 孪生区主动交叉验证：最优候选落在自相似区时，
  // 主动探测全部孪生锚点，防止 B&B 漏峰
  if (cfg_.use_map_prior && active_scan.points.size() >= 16) {
    const LocalMapPrior mp = field_->queryPrior(dedup[0].pose.x, dedup[0].pose.y);
    if (mp.has_twins) {
      for (const auto & tp : mp.twin_positions) {
        for (int m = 0; m < 4; ++m) {
          const Pose2 tseed(
            tp.x(), tp.y(), wrap_angle(dedup[0].pose.theta + m * (0.5 * kPi)));
          bool already_near = false;
          for (const auto & k : dedup) {
            if (std::hypot(tseed.x - k.pose.x, tseed.y - k.pose.y) < 1.2 &&
              std::abs(wrap_angle(tseed.theta - k.pose.theta)) < 0.45)
            {
              already_near = true;
              break;
            }
          }
          if (already_near) {continue;}
          const MatchResult tmr = matcher_->match(*field_, tseed, active_scan, cand_opt);
          if (!tmr.valid || !is_finite_pose(tmr.pose) ||
            !std::isfinite(tmr.score) || !std::isfinite(tmr.inlier_ratio))
          {
            continue;
          }
          GlobalEvalCand tc;
          tc.from_twin = true;
          tc.pose = Pose2(tmr.pose.x, tmr.pose.y, wrap_angle(tmr.pose.theta));
          const ScanObservation tobs = evaluate_observation(
            *field_, tc.pose, active_scan, tmr.score, tmr.inlier_ratio,
            cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
          tc.eff_score = tobs.global_rank_score();
          tc.inlier = tobs.geom_inlier;
          tc.wall_visibility = tobs.wall_visibility;
          tc.frontier_visibility = tobs.frontier_visibility;
          if (tc.eff_score >= cfg_.min_score) {
            if (is_valid_spd_cov3(tmr.covariance)) {
              tc.cov = 0.5 * (tmr.covariance + tmr.covariance.transpose());
              tc.has_cov = true;
            }
            dedup.push_back(tc);
          }
        }
      }
      std::sort(dedup.begin(), dedup.end(),
        [](const GlobalEvalCand & a, const GlobalEvalCand & b) {
          return a.eff_score > b.eff_score;
        });
    }
  }

  if (has_external_anchor_ ||
    (intensity_layer_ != nullptr && !intensity_layer_->empty() &&
    active_scan.hasIntensities()))
  {
    for (auto & d : dedup) {
      const double b = compute_reflector_and_anchor_bonus(
        intensity_layer_.get(), d.pose, active_scan,
        cfg_.reflector_intensity_thresh, cfg_.reflector_global_bonus,
        has_external_anchor_, external_anchor_pose_,
        external_anchor_radius_m_, external_anchor_bonus_);
      if (b > 0.0) {
        d.eff_score = std::min(1.0, d.eff_score + b);
      }
    }
    std::sort(dedup.begin(), dedup.end(),
      [](const GlobalEvalCand & a, const GlobalEvalCand & b) {
        return a.eff_score > b.eff_score;
      });
  }

  return dedup;
}

bool LocalizerCore::try_guard_global_jump(
  const GlobalEvalCand & best, const Scan & active_scan, bool uncertain, CoreOutput & out)
{
  if (!first_fix_ || (manual_global_ && !has_odom_) || has_external_anchor_) {
    return false;
  }
  const auto opt = recovery_options(*matcher_, active_scan, cfg_.match_opt);
  MatchResult local_mr = matcher_->match(*field_, last_pose_, active_scan, opt);
  const bool local_valid = local_mr.valid &&
    is_finite_pose(local_mr.pose) &&
    std::isfinite(local_mr.score) &&
    std::isfinite(local_mr.inlier_ratio);
  ScanObservation local_obs;
  if (local_valid) {
    local_obs = evaluate_observation(
      *field_, local_mr.pose, active_scan, local_mr.score, local_mr.inlier_ratio,
      cfg_.match_opt.inlier_gate, cfg_.use_visibility_check);
    local_mr.score = local_obs.global_rank_score();
  }
  const bool local_healthy = local_valid &&
    local_obs.wall_visibility >= cfg_.min_wall_visibility &&
    local_mr.score >= cfg_.min_score &&
    local_mr.inlier_ratio >= cfg_.min_inlier_ratio;
  if (!local_healthy ||
    std::hypot(local_mr.pose.x - last_pose_.x, local_mr.pose.y - last_pose_.y) >
    cfg_.global_jump_min_dist ||
    std::abs(wrap_angle(local_mr.pose.theta - last_pose_.theta)) > 0.8 ||
    (!uncertain && best.eff_score >= local_mr.score + cfg_.global_jump_score_margin))
  {
    return false;
  }

  const Cov3 cov = is_valid_spd_cov3(local_mr.covariance) ?
    local_mr.covariance : last_cov();
  commit_global_tracking_lock(
    local_mr.pose, cov, local_mr.score, local_mr.inlier_ratio, {}, out);
  return true;
}

void LocalizerCore::seed_ambiguous_hypotheses(
  const std::vector<GlobalEvalCand> & dedup, const GlobalResult & gres,
  bool needs_confirmation, bool check_heading, CoreOutput & out)
{
  const auto & best = dedup[0];
  clear_hypotheses();
  const double p_bg = std::clamp(cfg_.min_score, 0.10, 0.60);
  const double keep_floor = std::max(cfg_.min_score, best.eff_score - 0.20);
  for (const auto & d : dedup) {
    if (d.eff_score < keep_floor || hypotheses_.size() >= cfg_.max_hypotheses) {
      continue;
    }
    // 超时截断产生的低内点垃圾候选不得入队，避免阻断指数退避重试或旋转期单峰误锁
    if (needs_confirmation && (d.inlier < cfg_.min_inlier_ratio ||
      (cfg_.use_visibility_check && d.wall_visibility < cfg_.min_wall_visibility)))
    {
      continue;
    }
    Hypothesis h;
    h.pose = d.pose;
    h.seed_pose = d.pose;
    h.seed_odom = last_odom_;
    h.has_seed_odom = has_odom_;
    h.log_weight = 6.0 * std::log(std::max(d.eff_score, 0.05) / p_bg);
    h.confirm_count = (d.eff_score >= cfg_.hyp_min_score &&
      d.inlier >= cfg_.hyp_min_inlier) ? 1 : 0;
    h.last_score = d.eff_score;
    h.ema_score = d.eff_score;
    h.eval_count = 1;
    h.seeded_ambiguous = true;
    h.from_global_search = true;
    h.needs_confirmation = needs_confirmation;
    h.opposed_to_global_peak = check_heading &&
      std::abs(wrap_angle(d.pose.theta - gres.pose.theta)) > 0.5 * kPi;
    h.source_request_id = gres.request_id;
    hypotheses_.push_back(h);
  }
  if (has_odom_ && !first_fix_) {
    odom_at_last_scan_ = last_odom_;
  }
  state_ = LocState::GLOBAL;
  out.pose = last_pose_;
  out.covariance = last_cov();
  out.state = state_;
  out.accepted = false;
  out.score = best.eff_score;
  out.inlier_ratio = best.inlier;
  out.reject_streak = reject_streak_;
  if (!hypotheses_.empty()) {
    global_fail_streak_ = 0;
  } else {
    apply_global_timeout_if_needed(out);
  }
}

void LocalizerCore::commit_global_tracking_lock(
  const Pose2 & pose, const Cov3 & cov, double score, double inlier_ratio,
  const std::vector<Pose2> & backup_hyps, CoreOutput & out)
{
  last_pose_ = Pose2(pose.x, pose.y, wrap_angle(pose.theta));
  const double prev_bvar = std::isfinite(P4_(3, 3)) ? P4_(3, 3) : 0.0;
  P4_ = Cov4::Zero();
  P4_.topLeftCorner<3, 3>() = cov;
  P4_(3, 3) = std::max(std::max(1e-9, cfg_.gyro_bias_init_var), prev_bvar);
  const double max_b = std::max(0.0, cfg_.max_gyro_bias);
  gyro_bias_ = std::isfinite(gyro_bias_) ? std::clamp(gyro_bias_, -max_b, max_b) : 0.0;
  if (has_odom_) {
    odom_at_last_scan_ = last_odom_;
  }
  if (has_imu_) {
    imu_yaw_at_last_scan_ = imu_yaw_;
  }
  imu_dt_accum_ = 0.0;
  imu_consumed_ = true;
  state_ = LocState::TRACKING;
  manual_global_ = false;
  unverified_travel_m_ = -1.0;
  reset_local_recovery();
  recovery_views_.clear();
  reject_streak_ = 0;
  global_fail_streak_ = 0;
  stable_tracking_streak_ = 0;
  first_fix_ = true;
  clear_hypotheses();
  anomaly_window_.clear();
  if (!backup_hyps.empty()) {
    add_hypotheses(backup_hyps);
  }

  out.pose = last_pose_;
  out.covariance = last_cov();
  out.state = state_;
  out.accepted = true;
  out.score = score;
  out.inlier_ratio = inlier_ratio;
  out.reject_streak = 0;
}

void LocalizerCore::handle_legacy_global_fn(const Scan & active_scan, CoreOutput & out)
{
  Pose2 g{};
  double sc = 0.0;
  if (!global_fn_(active_scan, g, sc) || !is_finite_pose(g) || !std::isfinite(sc)) {
    return;
  }
  if (first_fix_ && !manual_global_) {
    const double jump_dist = std::hypot(g.x - last_pose_.x, g.y - last_pose_.y);
    if (jump_dist > cfg_.global_jump_min_dist) {
      const MatchResult local_mr = matcher_->match(
        *field_, last_pose_, active_scan, cfg_.match_opt);
      const bool local_healthy = local_mr.valid &&
        is_finite_pose(local_mr.pose) &&
        std::isfinite(local_mr.score) &&
        std::isfinite(local_mr.inlier_ratio) &&
        local_mr.score >= cfg_.min_score &&
        local_mr.inlier_ratio >= cfg_.min_inlier_ratio;
      if (local_healthy && sc < local_mr.score + cfg_.global_jump_score_margin) {
        last_pose_ = Pose2(
          local_mr.pose.x, local_mr.pose.y, wrap_angle(local_mr.pose.theta));
        state_ = LocState::TRACKING;
        reject_streak_ = 0;
        global_fail_streak_ = 0;
        stable_tracking_streak_ = 0;
        anomaly_window_.clear();
        add_hypotheses({g});

        out.pose = last_pose_;
        out.covariance = last_cov();
        out.state = state_;
        out.accepted = true;
        out.score = local_mr.score;
        out.inlier_ratio = local_mr.inlier_ratio;
        out.reject_streak = 0;
        return;
      }
    }
  }
  const Pose2 wrapped(g.x, g.y, wrap_angle(g.theta));
  const double inlier = compute_inlier_ratio(
    *field_, wrapped, active_scan, cfg_.match_opt.inlier_gate);
  commit_global_tracking_lock(wrapped, Cov3::Identity() * 0.04, sc, inlier, {}, out);
}

void LocalizerCore::apply_global_timeout_if_needed(CoreOutput & out)
{
  if (!out.accepted && state_ == LocState::GLOBAL && cfg_.global_timeout_scans > 0) {
    ++global_fail_streak_;
    if (global_fail_streak_ >= cfg_.global_timeout_scans) {
      state_ = LocState::LOST;
      manual_global_ = false;
      global_fail_streak_ = 0;
      out.state = state_;
      out.diag.global_timeout_lost = true;
    }
  }
}

bool LocalizerCore::try_local_recovery(const Scan & scan, CoreOutput & out)
{
  auto & track = local_recovery_;
  // Give the global worker a head start. Automatic recovery must see a
  // rejected global result before trying to continue the previous track.
  constexpr double kMaxTravelM = 5.0;
  if (!first_fix_ || !has_odom_ || !cfg_.use_visibility_check ||
    unverified_travel_m_ < 0.0 || unverified_travel_m_ > kMaxTravelM ||
    (!global_multi_fn_ && !builtin_global_enabled_) ||
    has_external_anchor_ || !hypotheses_.empty() || scan.points.size() < 160)
  {
    track.count = 0;
    return false;
  }
  if (!track.rejected && (!manual_global_ || track.warmup < 2)) {
    if (manual_global_) {++track.warmup;}
    return false;
  }
  return confirm_recovery(last_pose_, scan, out);
}

bool LocalizerCore::confirm_recovery(const Pose2 & prior, const Scan & scan, CoreOutput & out)
{
  auto & track = local_recovery_;
  bool balanced = false;
  auto opt = recovery_options(*matcher_, scan, cfg_.match_opt);
  MatchResult mr;
  ScanObservation obs;
  const auto match = [&](double radius) {
      // A single scan in a corridor can slide along the wall. Keep a
      // cold fix within one coarse translation step of the verified prior.
      if (!first_fix_) {radius = std::min(radius, detail::kColdGridStepM);}
      mr = matcher_->match(*field_, prior, scan, opt);
      if (!mr.valid || !is_finite_pose(mr.pose) || !std::isfinite(mr.score) ||
        !std::isfinite(mr.inlier_ratio) || !is_valid_spd_cov3(mr.covariance) ||
        std::hypot(mr.pose.x - prior.x, mr.pose.y - prior.y) >
        std::min(radius, cfg_.global_jump_min_dist) ||
        std::abs(wrap_angle(mr.pose.theta - prior.theta)) > 0.15)
      {
        return false;
      }
      obs = evaluate_observation(
        *field_, mr.pose, scan, mr.score, mr.inlier_ratio,
        cfg_.match_opt.inlier_gate, true);
      return obs.wall_visibility >= cfg_.min_wall_visibility &&
             obs.geom_inlier >= 0.35 && obs.static_inlier >= cfg_.min_inlier_ratio &&
             obs.static_score >= cfg_.min_score;
    };
  if (!match(0.4)) {
    // A second, bounded fit trims foreground returns before refining the walls.
    opt.window_lin = 0.30;
    opt.trim_dist = std::min(opt.trim_dist, 0.16);
    opt.huber_delta = std::min(opt.huber_delta, 0.05);
    if (!match(0.5)) {
      // An explicitly requested local recovery can start in dense foreground
      // clutter. Require the same live motion confirmation as a normal fit.
      if (!first_fix_ || !manual_global_ || !cfg_.enable_ieskf_tracking ||
        !(unverified_travel_m_ >= 0. && unverified_travel_m_ <= 2.5) ||
        !dynamic_cast<const ComposedMatcher *>(matcher_.get()))
      {
        track.count = 0;
        return false;
      }
      const auto fit = detail::fit_balanced(*field_, prior, scan, cfg_, true);
      if (!fit) {
        track.count = 0;
        return false;
      }
      mr.pose = fit->pose;
      mr.covariance = Cov3::Identity() * .0025;
      obs = fit->observation;
      balanced = true;
    }
  }
  // Compare against the first view, never a moving average that can slide
  // along a wall. Replayed stationary scans cannot provide motion evidence.
  const Pose2 motion = track.odom.inverse() * last_odom_;
  const Pose2 predicted = track.pose * motion;
  if (!track.count || std::hypot(predicted.x - mr.pose.x, predicted.y - mr.pose.y) > 0.12 ||
    std::abs(wrap_angle(predicted.theta - mr.pose.theta)) > 0.06)
  {
    track.pose = mr.pose;
    track.odom = last_odom_;
    track.count = 1;
    return false;
  }
  const int required = std::max({3, cfg_.recover_confirm_frames, cfg_.hyp_confirm_frames});
  if (track.count < required) {++track.count;}
  if (track.count < required ||
    (std::hypot(motion.x, motion.y) < 0.05 && std::abs(motion.theta) < 0.05))
  {
    return false;
  }
  if (!first_fix_ && !detail::cold_pose_visible(*field_, mr.pose, scan)) {
    track.count = 0;
    return false;
  }
  commit_global_tracking_lock(
    mr.pose, mr.covariance, obs.static_score, obs.static_inlier, {}, out);
  out.diag.local_recovery = true;
  out.diag.balanced_scan = balanced;
  out.diag.raw_score = obs.geom_score;
  out.diag.raw_inlier = obs.geom_inlier;
  out.diag.wall_visibility = obs.wall_visibility;
  out.diag.frontier_visibility = obs.frontier_visibility;
  out.diag.short_ratio = obs.short_ratio;
  out.diag.frontier_ratio = obs.frontier_ratio;
  return true;
}

bool LocalizerCore::handle_recovery_scan(const Scan & active_scan, CoreOutput & out)
{
  Pose2 delta{};
  bool imu_used = false;
  double dt_imu = 0.0;
  compute_motion_delta(delta, imu_used, dt_imu);
  if ((cfg_.odom_jump_max_trans > 0.0 &&
    std::hypot(delta.x, delta.y) > cfg_.odom_jump_max_trans) ||
    (cfg_.odom_jump_max_rot > 0.0 && std::abs(delta.theta) > cfg_.odom_jump_max_rot))
  {
    recovery_views_.clear();
    reset_local_recovery();
    unverified_travel_m_ = -1.0;
  } else if (unverified_travel_m_ >= 0.0) {
    unverified_travel_m_ += std::hypot(delta.x, delta.y);
  }
  std::optional<double> stationary_stamp;
  if (!first_fix_ && has_odom_ && cfg_.use_visibility_check && !has_external_anchor_ &&
    cold_start_fn_ && std::all_of(hypotheses_.begin(), hypotheses_.end(),
    [](const Hypothesis & h) {return h.from_global_search;}))
  {
    const auto step = cold_start_fn_(active_scan, last_odom_, cfg_);
    stationary_stamp = step.stationary_stamp;
    if (!stationary_stamp) {local_recovery_.still.reset();}
    const bool checking = step.phase == detail::ColdStartStep::kConfirming;
    if (checking || step.phase == detail::ColdStartStep::kSearching) {
      if (checking) {
        clear_hypotheses();
        if (confirm_recovery(step.prior, active_scan, out)) {return true;}
      } else {
        local_recovery_.count = 0;
        remember_recovery_view(active_scan);
        if (!hypotheses_.empty()) {
          propagate_hypotheses(delta);
          if (try_promote_hypotheses(active_scan, delta, out)) {return true;}
        }
      }
      apply_global_timeout_if_needed(out);
      if (out.diag.global_timeout_lost) {clear_hypotheses();}
      return true;
    }
  }
  remember_recovery_view(active_scan);
  if (first_fix_) {
    last_pose_ = last_pose_ * delta;
  }
  const bool moved = std::hypot(delta.x, delta.y) > 1e-6 || std::abs(delta.theta) > 1e-6;
  if (!moved) {
    local_recovery_.count = 0;
  } else if (try_local_recovery(active_scan, out)) {
    return true;
  }
  if (!hypotheses_.empty()) {
    propagate_hypotheses(delta);
    if (try_promote_hypotheses(active_scan, delta, out)) {
      return true;
    }
    // 仅当存在本轮匹配健康的活跃竞争假设时，才暂缓重跑全局搜索；
    // 超时、软召回或远端跳变候选若无法通过后续帧确认，放行更大预算的退避重搜。
    bool has_live_competing = false;
    for (const auto & h : hypotheses_) {
      if (h.needs_confirmation) {
        if (h.confirm_count > 0) {
          has_live_competing = true;
          break;
        }
        continue;
      }
      if (h.confirm_count > 0 || h.last_score >= cfg_.min_score) {
        has_live_competing = true;
        break;
      }
    }
    if (has_live_competing) {
      apply_global_timeout_if_needed(out);
      if (out.diag.global_timeout_lost) {clear_hypotheses();}
      return true;
    }
    if (global_multi_fn_ || builtin_global_enabled_ || global_fn_) {
      clear_hypotheses();
    }
  }

  if (global_multi_fn_ || builtin_global_enabled_) {
    const double eff_ang_step = (builtin_ang_step_ > 0.0) ?
      builtin_ang_step_ : compute_adaptive_ang_step(*field_, active_scan);
    // Recheck the complete set of modes on fresh scans before submitting
    // another search. This never contributes an independent global vote.
    auto & still = local_recovery_.still;
    if (still && (!stationary_stamp || *stationary_stamp <= still->stamp ||
      *stationary_stamp - still->stamp > 3.0))
    {
      still.reset();
    }
    const bool retry = still.has_value();
    GlobalResult gres;
    if (retry) {
      gres = still->search;
    } else if (global_multi_fn_) {
      gres = global_multi_fn_(active_scan);
    } else {
      gres = global_correlative(
        *field_, active_scan, builtin_beams_sub_, eff_ang_step, builtin_n_hyps_,
        builtin_max_time_ms_);
    }
    if (gres.valid && is_finite_pose(gres.pose)) {
      const std::vector<GlobalEvalCand> dedup = evaluate_global_candidates(gres, active_scan);
      if (!dedup.empty()) {
        const auto & best = dedup[0];
        double competing_eff = -1.0;
        for (std::size_t i = 1; i < dedup.size(); ++i) {
          const bool distinct =
            std::hypot(dedup[i].pose.x - best.pose.x, dedup[i].pose.y - best.pose.y) >= 0.8 ||
            std::abs(wrap_angle(dedup[i].pose.theta - best.pose.theta)) >= 0.35;
          if (distinct && !dedup[i].from_twin && dedup[i].eff_score >= cfg_.min_score &&
            dedup[i].inlier >= cfg_.min_inlier_ratio * 0.85)
          {
            competing_eff = std::max(competing_eff, dedup[i].eff_score);
          }
        }
        const bool ambiguous = competing_eff >= 0.0 &&
          (best.eff_score - competing_eff) < cfg_.hyp_ambiguity_margin;
        const bool timed_out_weak = gres.timed_out &&
          (best.eff_score < cfg_.hyp_min_score || best.inlier < cfg_.hyp_min_inlier);
        const bool timed_out_ambiguous = gres.timed_out && ambiguous;
        const bool soft_hyp_only = (gres.source == "atlas_bev_hyp");
        const bool below_min_floor =
          best.eff_score < cfg_.min_score ||
          best.inlier < cfg_.min_inlier_ratio ||
          (cfg_.use_visibility_check && best.wall_visibility < cfg_.min_wall_visibility);

        {
          std::ostringstream msg;
          msg << "req_id=" << gres.request_id << " stationary_retry=" << retry
              << " source=" << (gres.source.empty() ? "unknown" : gres.source)
              << " timed_out=" << gres.timed_out << " expanded=" << gres.expanded_nodes
              << " raw_score=" << gres.score << " candidates=" << dedup.size()
              << " best_pose=" << best.pose.x << "," << best.pose.y << "," << best.pose.theta
              << " best_score=" << best.eff_score << " inlier=" << best.inlier
              << " wall=" << best.wall_visibility << " frontier=" << best.frontier_visibility
              << " competing=" << competing_eff << " ambiguous=" << ambiguous
              << " timed_out_weak=" << timed_out_weak
              << " timed_out_ambiguous=" << timed_out_ambiguous
              << " min_score=" << cfg_.hyp_min_score << " min_inlier=" << cfg_.hyp_min_inlier;
          log_message(LogLevel::kInfo, "GLOBAL_VERIFY", msg.str());
        }
        const bool jump = first_fix_ && (
          std::hypot(best.pose.x - last_pose_.x, best.pose.y - last_pose_.y) >
          cfg_.global_jump_min_dist ||
          std::abs(wrap_angle(best.pose.theta - last_pose_.theta)) > 0.8);
        const bool uncertain = gres.timed_out || ambiguous || soft_hyp_only;
        const bool strong_still = stationary_stamp && !uncertain && !below_min_floor &&
          (gres.source == "bnb" || gres.source == "map_bev") && best.has_cov &&
          dynamic_cast<const ComposedMatcher *>(matcher_.get()) &&
          (gres.pose.trans() - best.pose.trans()).norm() <= .12 &&
          std::abs(wrap_angle(gres.pose.theta - best.pose.theta)) <= .05 &&
          best.eff_score >= std::max(.85, cfg_.hyp_min_score) &&
          best.inlier >= std::max(.80, cfg_.hyp_min_inlier) &&
          !best.from_twin && (dedup.size() == 1 ||
          best.eff_score - dedup[1].eff_score > cfg_.hyp_ambiguity_margin);
        if (retry && (!strong_still || !still->agrees(best.pose))) {
          still.reset();
          apply_global_timeout_if_needed(out);
          return true;
        }
        if ((jump || (has_odom_ && uncertain)) &&
          try_guard_global_jump(best, active_scan, uncertain, out))
        {
          return true;
        }
        // A truncated cold search can return only the mirrored corridor.
        // Consecutive local fits in that basin cannot exclude a missing rival.
        // Sparse real scans can also return a high-scoring mirrored mode.
        // The multi-view point budget only controls whether to run that search.
        const bool cold_search = !first_fix_ && has_odom_ && cfg_.use_visibility_check &&
          !has_external_anchor_ && active_scan.points.size() >= 16;
        const bool check_heading = cold_search && gres.source == "bnb";
        const bool reversed = check_heading &&
          std::abs(wrap_angle(best.pose.theta - gres.pose.theta)) > 0.5 * kPi;
        const bool unsupported = (!first_fix_ || jump) && !has_external_anchor_ &&
          ((cold_search && gres.timed_out) || reversed ||
          !supports_new_basin(best.pose, active_scan, uncertain ? nullptr : &best.cov));
        const bool weak_jump = jump && has_odom_ && !has_external_anchor_ &&
          (uncertain || best.eff_score < 0.85 || best.inlier < 0.75);
        if (timed_out_ambiguous || unsupported || weak_jump || (!uncertain && below_min_floor)) {
          if (unsupported && !reversed && strong_still && !retry) {
            still = StillRetry{std::move(gres), best.pose, *stationary_stamp};
          }
          local_recovery_.rejected = true;
          clear_hypotheses();
          if (has_odom_ && !first_fix_) {
            odom_at_last_scan_ = last_odom_;
          }
          if (state_ != LocState::LOST) {state_ = LocState::GLOBAL;}
          out.pose = last_pose_;
          out.covariance = last_cov();
          out.state = state_;
          out.accepted = false;
          out.score = best.eff_score;
          out.inlier_ratio = best.inlier;
          out.reject_streak = reject_streak_;
          apply_global_timeout_if_needed(out);
          return true;
        }
        const bool confirm_jump = jump && has_odom_ && !has_external_anchor_ &&
          active_scan.points.size() >= 16;
        if (uncertain || confirm_jump) {
          seed_ambiguous_hypotheses(
            dedup, gres, gres.timed_out || soft_hyp_only || confirm_jump, check_heading, out);
          return true;
        }
        has_external_anchor_ = false;
        std::vector<Pose2> twin_hyps;
        for (const auto & d : dedup) {
          if (d.from_twin && d.eff_score >= best.eff_score - cfg_.hyp_ambiguity_margin) {
            twin_hyps.push_back(d.pose);
          }
        }
        commit_global_tracking_lock(
          best.pose, best.has_cov ? best.cov : (Cov3::Identity() * 0.04),
          best.eff_score, best.inlier, twin_hyps, out);
        return true;
      }
    }
    apply_global_timeout_if_needed(out);
    return true;
  }

  if (global_fn_) {
    handle_legacy_global_fn(active_scan, out);
  }
  apply_global_timeout_if_needed(out);
  return true;
}

}  // namespace sloc
