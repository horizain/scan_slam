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

#include "tracking_support.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>
#include <utility>

#include "cold_start.hpp"

namespace sloc::detail {
namespace {

bool close_to(const Pose2& a, const Pose2& b, double distance, double angle) {
  return (a.trans() - b.trans()).norm() <= distance &&
         std::abs(wrap_angle(a.theta - b.theta)) <= angle;
}

MatchOptions local_options(const CoreConfig& cfg) {
  auto opt = cfg.match_opt;
  opt.trim_dist = std::min(opt.trim_dist, .16);
  opt.huber_delta = std::min(opt.huber_delta, .05);
  opt.max_iterations = std::min(opt.max_iterations, 10);
  return opt;
}

// Check the spread of map inliers, not all ICP correspondences. A single
// long wall plus a foreground object can explain both the overlap and the
// total variance while leaving translation along the wall unconstrained.
bool supports_translation(const MapField& field, const Pose2& pose, const Scan& scan, double gate) {
  const Eigen::Rotation2Dd rot(pose.theta);
  Vec2 sum = Vec2::Zero();
  Eigen::Matrix2d second = Eigen::Matrix2d::Zero();
  Eigen::Matrix2d normals = Eigen::Matrix2d::Zero();
  const double scale = 4. * field.grid().resolution;
  double count = 0.;
  for (const auto& point : scan.points) {
    const Vec2 p = pose.trans() + rot * point;
    const auto xy = field.grid().worldToGridF(p.x(), p.y());
    if (!(std::abs(field.sdf(xy.x(), xy.y())) < gate))
      continue;
    // Two parallel walls have a wide point distribution but leave motion
    // along the corridor unobservable. Average over four cells to avoid
    // counting stair steps in a rasterized diagonal wall as corners.
    const auto x = xy.x(), y = xy.y();
    const Vec2 n(field.sdf(x + 2., y) - field.sdf(x - 2., y),
                 field.sdf(x, y + 2.) - field.sdf(x, y - 2.));
    normals += n * n.transpose();
    ++count;
    sum += point;
    second += point * point.transpose();
  }
  if (count < 40)
    return false;
  // Require the weaker translation axis to have the equivalent of
  // three unit normals and at least 2.5% of the total gradient energy.
  normals /= scale * scale;
  if (!(normals.trace() > 0. &&
        normals.determinant() > std::max(3., .025 * normals.trace()) * normals.trace()))
    return false;
  const Eigen::Matrix2d cov = (second - sum * sum.transpose() / count) / count;
  // det / trace is a lower bound on the smaller eigenvalue.
  return cov.trace() > 0. && cov.determinant() > .05 * .05 * cov.trace();
}

// Keep the farther return in each cell so nearby clutter does not win
// merely because it occupies more angular samples. Preserve beam origins.
Scan balanced_scan(const Scan& scan) {
  std::map<std::pair<int, int>, std::size_t> bins;
  constexpr double cell = .05;
  for (std::size_t i = 0; i < scan.points.size(); ++i) {
    const auto& p = scan.points[i];
    if (!p.allFinite() || p.squaredNorm() > 36. * 36.)
      continue;
    const std::pair<int, int> key{static_cast<int>(std::lround(p.x() / cell)),
                                  static_cast<int>(std::lround(p.y() / cell))};
    auto [it, inserted] = bins.emplace(key, i);
    if (!inserted && scan.points[it->second].squaredNorm() < p.squaredNorm()) {
      it->second = i;
    }
  }
  Scan subset;
  const bool origins = scan.origins.size() == scan.points.size();
  subset.points.reserve(bins.size());
  if (origins)
    subset.origins.reserve(bins.size());
  for (const auto& entry : bins) {
    subset.points.push_back(scan.points[entry.second]);
    if (origins)
      subset.origins.push_back(scan.origins[entry.second]);
  }
  return subset;
}

// A single fixed reference avoids chaining two weak fits together. Only
// use the index on a retry. The ordinary map tracking path needs no index.
constexpr double kRadius = .10;
int cell_id(int x, int y) {
  return x * 1024 + y;
}
int bin(double value) {
  return static_cast<int>(std::floor(value / kRadius));
}

bool align(const std::vector<Vec2>& reference, const Scan& scan, Pose2& relative, double& overlap) {
  std::unordered_map<int, std::vector<Vec2>> bins;
  for (const auto& p : reference) {
    if (p.allFinite() && p.squaredNorm() <= 36. * 36.) {
      bins[cell_id(bin(p.x()), bin(p.y()))].push_back(p);
    }
  }
  // Two point-to-point iterations from the motion prediction. Demand a
  // broad baseline as well as coverage, rejecting compact foreground blobs.
  for (int step = 0; step < 2; ++step) {
    Eigen::Rotation2Dd rot(relative.theta);
    Vec2 a = Vec2::Zero(), b = Vec2::Zero();
    double count = 0., total = 0., energy = 0., dot = 0., cross = 0., spread = 0.;
    for (std::size_t i = 1; i < scan.points.size(); i += 5) {
      ++total;
      const Vec2 p = relative.trans() + rot * scan.points[i];
      if (!p.allFinite() || p.squaredNorm() > 37. * 37.)
        continue;
      const int x = bin(p.x()), y = bin(p.y());
      double best = kRadius * kRadius;
      const Vec2* nearest = nullptr;
      for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
          auto it = bins.find(cell_id(x + dx, y + dy));
          if (it == bins.end())
            continue;
          for (const auto& q : it->second) {
            const double distance = (q - p).squaredNorm();
            if (distance < best) {
              best = distance;
              nearest = &q;
            }
          }
        }
      }
      if (!nearest)
        continue;
      ++count;
      energy += best;
      a += p;
      b += *nearest;
      dot += p.dot(*nearest);
      cross += p.x() * nearest->y() - p.y() * nearest->x();
      spread += p.squaredNorm();
    }
    if (count < 40 || (spread - a.squaredNorm() / count) / count < .36)
      return false;
    overlap = count / total;
    if (step == 1 && energy / count > .035 * .035)
      return false;
    dot -= a.dot(b) / count;
    cross -= (a.x() * b.y() - a.y() * b.x()) / count;
    const double angle = std::atan2(cross, dot);
    const Vec2 tr = (b - Eigen::Rotation2Dd(angle) * a) / count;
    relative = Pose2(tr.x(), tr.y(), angle) * relative;
  }
  return true;
}

}  // namespace

bool agrees_with_wheel(const Pose2& pose, const Pose2& wheel) {
  return close_to(pose, wheel, .18, .065);
}

std::optional<MatchResult> try_single_grid_fit(
    const Matcher& matcher, const MapField& field, const Scan& scan, const Pose2& pred,
    const FieldGnMatcher::IeskfResult& attempt, const MatchOptions& opt, const CoreConfig& cfg) {
  // Keep the entire coarse window and the final full-scan GN fit. The
  // intermediate fine grid is expensive on dense scans, and redundant
  // when both the wheel prediction and the filter point at the same peak.
  const auto strong = [&](const MatchResult& m) {
    return m.valid && is_finite_pose(m.pose) && is_valid_spd_cov3(m.covariance) &&
           m.score >= std::max({.80, cfg.min_score, cfg.ieskf_fallback_min_score}) &&
           m.inlier_ratio >= std::max({.70, cfg.min_inlier_ratio, cfg.ieskf_fallback_min_inlier}) &&
           close_to(m.pose, pred, std::min(.10, opt.window_lin), std::min(.05, opt.window_ang));
  };
  if (!opt.correlative_two_stage || !cfg.use_visibility_check || !supports_cold_scan(scan) ||
      attempt.converged || !strong(attempt.match) || !dynamic_cast<const ComposedMatcher*>(&matcher))
    return {};
  auto coarse = opt;
  coarse.correlative_two_stage = false;
  // Use one translation sample per cell, as in dense recovery. Keep the
  // search window unchanged and bound the speculative GN iterations.
  coarse.step_lin = std::max(coarse.step_lin, std::min(.05, field.grid().resolution));
  coarse.step_ang = std::max(coarse.step_ang, .04);
  coarse.max_iterations = std::min(coarse.max_iterations, 10);
  const auto fit = matcher.match(field, pred, scan, coarse);
  if (!strong(fit) || !close_to(fit.pose, attempt.match.pose, .06, .03)) return {};
  return fit;
}

std::optional<TrackingFit> fit_balanced(const MapField& field, const Pose2& prior, const Scan& scan,
                                        const CoreConfig& cfg, bool confirming) {
  if (!supports_cold_scan(scan) || cfg.min_inlier_ratio > CoreConfig{}.min_inlier_ratio)
    return {};
  const auto subset = balanced_scan(scan);
  if (subset.points.size() < 64)
    return {};
  const auto opt = local_options(cfg);
  const auto m = FieldGnMatcher{}.match(field, prior, subset, opt);
  if (!m.valid || !is_valid_spd_cov3(m.covariance) ||
      !close_to(m.pose, prior, std::min(.12, cfg.global_jump_min_dist), .05))
    return {};
  auto obs =
      evaluate_observation(field, m.pose, subset, m.score, m.inlier_ratio, opt.inlier_gate, true);
  const double visibility = std::max(.90, cfg.min_wall_visibility);
  if (!(m.inlier_ratio >= .35 && obs.static_inlier >= cfg.min_inlier_ratio &&
        obs.static_score >= std::max(.60, cfg.min_score) && obs.wall_visibility >= visibility))
    return {};
  // Never let resampling conceal an obstruction in the original scan.
  const auto all = evaluate_observation(field, m.pose, scan, 0, 0, opt.inlier_gate, true);
  if (!(all.wall_visibility >= visibility && all.static_inlier >= (confirming ? .40 : .30) &&
        all.short_ratio > (confirming ? .25 : .40)) ||
      !supports_translation(field, m.pose, subset, opt.inlier_gate))
    return {};
  obs.wall_visibility = std::min(obs.wall_visibility, all.wall_visibility);
  obs.short_ratio = all.short_ratio;
  return TrackingFit{m.pose, obs, 0.};
}

std::optional<TrackingFit> fit_reference(const MapField& field, const Pose2& prior,
                                         const Scan& scan, const CoreConfig& cfg,
                                         const std::vector<Vec2>& reference,
                                         const Pose2& reference_pose, const Pose2& odom_prior,
                                         const Pose2* map_fix) {
  // Fine mode and callers requesting stricter map support keep their
  // original map-only inlier requirement.
  if (reference.empty() || !supports_cold_scan(scan) ||
      cfg.min_inlier_ratio > CoreConfig{}.min_inlier_ratio)
    return {};
  Pose2 relative = reference_pose.inverse() * prior;
  double overlap = 0.;
  if (!align(reference, scan, relative, overlap) || overlap < std::max(.84, cfg.min_inlier_ratio))
    return {};
  auto p = reference_pose * relative;
  // Verify a proposed reference against the raw inter-scan alignment.
  // A map refinement toward the same fix is not independent evidence.
  if (map_fix && !close_to(p, *map_fix, .05, .03))
    return {};
  const auto opt = local_options(cfg);
  auto obs = evaluate_observation(field, p, scan, 0, 0, opt.inlier_gate, true);
  const double visibility = std::max(.92, cfg.min_wall_visibility);
  // An unconstrained fit can slide down a wall. Only use the local map
  // refinement if it agrees with the inter-scan fit and improves support.
  const auto m = FieldGnMatcher{}.match(field, p, scan, opt);
  if (m.valid && is_valid_spd_cov3(m.covariance) && close_to(m.pose, p, .10, .045)) {
    auto refined =
        evaluate_observation(field, m.pose, scan, m.score, m.inlier_ratio, opt.inlier_gate, true);
    if (refined.wall_visibility >= visibility &&
        (obs.wall_visibility < visibility || refined.static_inlier >= obs.static_inlier)) {
      obs = refined;
      p = m.pose;
    }
  }
  if (!(obs.static_inlier >= .40 && obs.static_score >= std::max(.60, cfg.min_score) &&
        obs.wall_visibility >= visibility && agrees_with_wheel(p, odom_prior)) ||
      (map_fix && !close_to(p, *map_fix, .05, .03)) ||
      !supports_translation(field, p, scan, opt.inlier_gate))
    return {};
  // Report endpoint statistics for the actual pose, independently of
  // the scan-to-scan overlap. An ICP-only fit has no matcher statistics.
  if (obs.geom_score == 0.) {
    const auto points = transform_scan(p, scan);
    for (const auto& pt : points) {
      const auto xy = field.grid().worldToGridF(pt.x(), pt.y());
      obs.geom_score += field.surfaceLikelihoodAtF(xy.x(), xy.y());
      obs.geom_inlier += std::abs(field.sdf(xy.x(), xy.y())) < opt.inlier_gate;
    }
    obs.geom_score /= points.size();
    obs.geom_inlier /= points.size();
  }
  return TrackingFit{p, obs, overlap};
}
}  // namespace sloc::detail
