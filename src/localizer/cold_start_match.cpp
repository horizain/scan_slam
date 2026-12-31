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

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "cold_start.hpp"
#include "localizer_core_internal.hpp"
#include "scan_slam/common/logging.hpp"

namespace sloc::detail {

int cold_search_stride(const OccupancyGrid& grid) {
  if (!(grid.resolution >= .01 && grid.resolution <= kColdGridStepM)) {
    return 0;
  }
  const int stride = std::max(1, static_cast<int>(std::lround(kColdGridStepM / grid.resolution)));
  const int w = grid.width / stride, h = grid.height / stride;
  constexpr std::size_t kMaxCells = 160000;
  return w > 0 && h > 0 && static_cast<std::size_t>(w) * h <= kMaxCells ? stride : 0;
}

namespace {

using Clock = std::chrono::steady_clock;
using Cell = std::pair<int, int>;
// A single-view fix must satisfy the same obstruction bound as a multi-view fit.
constexpr double kMaxBlockedFraction = .13;
struct Ray {
  Vec2 end;
  Vec2 origin;
  double range{0};
};

Cell voxel(const Vec2& p, double size) {
  return {static_cast<int>(std::lround(p.x() / size)), static_cast<int>(std::lround(p.y() / size))};
}

template <typename T>
void thin(std::vector<T>& samples, std::size_t limit) {
  const auto n = samples.size();
  if (n <= limit) {
    return;
  }
  for (std::size_t i = 0; i < limit; ++i) {
    samples[i] = samples[(i * n + n / 2) / limit];
  }
  samples.resize(limit);
}

// Limit the vote of a nearby wall to one return per voxel. Keep each
// retained ray's physical origin, including motion between viewpoints.
struct Evidence {
  Scan surface;
  std::vector<Ray> distant;
  double ray_length{0.};
};

void add_view(const Pose2& pose, const Scan& scan, std::map<Cell, Ray>& voxels,
              std::vector<Ray>* distant) {
  const auto pts = transform_scan(pose, scan.points.begin(), scan.points.end());
  const bool origins = scan.origins.size() == pts.size();
  const Eigen::Rotation2Dd rot(pose.theta);
  for (std::size_t i = 0; i < pts.size(); i += 2) {
    Vec2 origin = pose.trans();
    if (origins) {
      origin += rot * scan.origins[i];
    }
    double length = (pts[i] - origin).norm();
    if (!(length > .1 && length <= 36.) || !origin.allFinite() || origin.norm() > 40.) {
      continue;
    }
    auto& v = voxels[voxel(pts[i], .15)];
    if (v.range < length) {
      v = {pts[i], origin, length};
    }
    if (distant && i % 8 == 0) {
      distant->push_back({pts[i], origin, length});
    }
  }
}

Evidence collect(const ColdViews& views) {
  std::map<Cell, Ray> voxels;
  Evidence result;
  const Pose2 base = views.back().odom.inverse();
  for (const auto& view : views) {
    add_view(base * view.odom, *view.scan, voxels, &result.distant);
  }
  std::vector<Ray> unique;
  unique.reserve(voxels.size());
  for (const auto& entry : voxels) {
    unique.push_back(entry.second);
  }
  thin(unique, 768);
  result.surface.points.reserve(unique.size());
  result.surface.origins.reserve(unique.size());
  for (const auto& ray : unique) {
    result.ray_length += ray.range;
    result.surface.points.push_back(ray.end);
    result.surface.origins.push_back(ray.origin);
  }
  auto& rays = result.distant;
  std::sort(rays.begin(), rays.end(), [](const Ray& a, const Ray& b) { return a.range > b.range; });
  rays.resize(rays.size() / 20);
  thin(rays, 256);
  return result;
}

bool distinct(const Pose2& a, const Pose2& b, double distance, double angle) {
  return (a.trans() - b.trans()).squaredNorm() >= distance * distance ||
         std::abs(wrap_angle(a.theta - b.theta)) >= angle;
}

// A corridor without a side opening does not determine the position along
// its axis. Check the narrowest extent, independent of the odometry frame.
bool has_structure(const std::vector<Vec2>& points, double trim_fraction) {
  if (points.size() < 40) {
    return false;
  }
  // Require multiple spatially distinct returns on both sides of each
  // projection. A few glass reflections should not turn a straight hallway
  // into an apparent intersection.
  const auto trim = static_cast<std::size_t>(trim_fraction * points.size());
  std::vector<double> projection(points.size());
  for (int i = 0; i < 36; ++i) {
    Vec2 axis(std::cos(i * kPi / 36), std::sin(i * kPi / 36));
    std::transform(points.begin(), points.end(), projection.begin(),
                   [&](const Vec2& p) { return axis.dot(p); });
    auto lo = projection.begin() + trim;
    auto hi = projection.end() - 1 - trim;
    std::nth_element(projection.begin(), lo, projection.end());
    std::nth_element(lo + 1, hi, projection.end());
    if (*hi - *lo < 3.5) {
      return false;
    }
  }
  return true;
}

using Raster = std::vector<std::uint8_t>;
using Sums = std::vector<std::int16_t>;
struct Peak {
  double score;
  Pose2 pose;
  bool supported{false};
};
double gaussian(double distance, double sigma) {
  const double r = distance / sigma;
  return std::exp(-.5 * r * r);
}

constexpr int kBlock = 32;
struct Span {
  int y;
  int begin;
  int end;
};

// A guard of one raster width on either side is enough for every
// horizontal shift with nonempty overlap. Keep the guard zero so beams
// falling outside the map contribute exactly as in a clipped row sum.
int row_pitch(int w) { return 3 * w; }

// Keep a tile of adjacent translations in registers across groups of four
// rows. Reordering rows is exact because only integer sums are accumulated.
// Each pair is at most 200 and fits in a byte. Widen before combining
// pairs so all 128 samples (at most 12800) fit in a signed 16-bit sum.
// GCC can vectorize the same integer loop at both widths. Dispatch at
// runtime on glibc x86 hosts. Other targets keep the native loop.
#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && !defined(__clang__) && \
    !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
__attribute__((target_clones("avx2", "default")))
#endif
void correlate(const Raster& field, int w, int h, const std::vector<Span>& spans,
               const std::vector<Vec2>& points, double angle, double resolution, Sums& sums) {
  const double c = std::cos(angle) / resolution, s = std::sin(angle) / resolution;
  const int pitch = row_pitch(w);
  struct Shift { int offset, dy; };
  std::vector<Shift> shifts;
  shifts.reserve(points.size());
  for (const auto& p : points) {
    const int dx = static_cast<int>(std::lround(c * p.x() - s * p.y()));
    const int dy = static_cast<int>(std::lround(s * p.x() + c * p.y()));
    if (dx > -w && dx < w && dy > -h && dy < h) {
      shifts.push_back({dy * pitch + dx, dy});
    }
  }
  // In descending dy order each row has one contiguous range of in-bounds
  // shifts. Both ends advance monotonically as the span rows increase.
  std::sort(shifts.begin(), shifts.end(),
            [](const Shift& a, const Shift& b) { return a.dy > b.dy; });
  std::size_t first = 0, last = 0;
  for (const auto& span : spans) {
    while (first < shifts.size() && span.y + shifts[first].dy >= h) {
      ++first;
    }
    last = std::max(last, first);
    while (last < shifts.size() && span.y + shifts[last].dy >= 0) {
      ++last;
    }
    const auto* origin = field.data() + span.y * pitch + w;
    auto* dst = sums.data() + span.y * w;
    if (w < kBlock) {
      std::fill(dst + span.begin, dst + span.end, 0);
      for (auto j = first; j < last; ++j) {
        const auto* src = origin + shifts[j].offset;
        for (int x = span.begin; x < span.end; ++x) {
          dst[x] += src[x];
        }
      }
      continue;
    }
    {
      const int x = span.begin;
      // Keep every load within one guarded row, including the final tile.
      const int start = std::min(x, w - kBlock);
      std::int16_t sum[kBlock]{};
      const auto* base = origin + start;
      auto j = first;
      for (; j + 4 <= last; j += 4) {
        const auto* r0 = base + shifts[j].offset;
        const auto* r1 = base + shifts[j + 1].offset;
        const auto* r2 = base + shifts[j + 2].offset;
        const auto* r3 = base + shifts[j + 3].offset;
        for (int k = 0; k < kBlock; ++k) {
          const auto a = static_cast<std::uint8_t>(r0[k] + r1[k]);
          const auto b = static_cast<std::uint8_t>(r2[k] + r3[k]);
          sum[k] += a + b;
        }
      }
      for (; j < last; ++j) {
        const auto* src = base + shifts[j].offset;
        for (int k = 0; k < kBlock; ++k) {
          sum[k] += src[k];
        }
      }
      // A final tile can overlap its predecessor. Restrict stores to
      // exactly the requested span, including the last column of the map.
      std::copy_n(sum + (x - start), std::min(kBlock, span.end - x), dst + x);
    }
  }
}

// Combine occupied endpoints with negative evidence from the interiors of
// the rays. This makes room in the shortlist for a genuine, partially mapped
// passage even when a different hallway explains both nearby walls better.
std::vector<Pose2> proposals(const MapField& field, const Scan& surface,
                             Clock::time_point deadline) {
  const auto& g = field.grid();
  const int stride = cold_search_stride(g);
  if (!stride) {
    return {};
  }
  const int w = g.width / stride, h = g.height / stride;
  const double resolution = g.resolution * stride;
  const int pitch = row_pitch(w);
  Raster hits(pitch * h), free(pitch * h);
  Sums hit_sum(w * h), free_sum(w * h);
  std::vector<int> valid;
  std::vector<Span> spans;
  constexpr int kMaxRadius = 12;
  const int r = std::min(kMaxRadius, static_cast<int>(std::ceil(.4 / g.resolution)));
  constexpr int kStrip = 256;
  static_assert(kStrip >= 2 * kMaxRadius + 1);
  std::uint8_t occupied[kStrip];
  for (int y = 0; y < h; ++y) {
    int band_begin = 0, band_end = 0;
    if (Clock::now() >= deadline) {
      return {};
    }
    for (int x = 0; x < w; ++x) {
      const int xx = x * stride + stride / 2, yy = y * stride + stride / 2, n = y * w + x;
      const auto cell = g.cells[static_cast<std::size_t>(yy) * g.width + xx];
      const double sdf = field.cellSdf(xx, yy);
      if (cell >= 0 && cell <= 65 && sdf > .22) {
        valid.push_back(n);
        // Start a tile at the first uncovered free origin. Never spend
        // an entire vector block on a gap between two rooms.
        if (spans.empty() || spans.back().y != y || x >= spans.back().end) {
          spans.push_back({y, x, std::min(w, x + kBlock)});
        }
      }
      double distance = std::max(0., sdf);
      if (cell < 0) {
        // The signed field of an unknown cell measures distance to free space.
        // Only a real mapped wall may give it endpoint support.
        distance = 1.;
        const int left = std::max(0, xx - r), right = std::min(g.width - 1, xx + r);
        const int bottom = std::max(0, yy - r), top = std::min(g.height - 1, yy + r);
        // Windows move right within a fixed band of rows. Only revisit
        // columns containing a wall, using the same occupancy predicate.
        if (right >= band_end) {
          band_begin = left;
          band_end = left + std::min(kStrip, g.width - left);
          std::fill_n(occupied, band_end - left, 0);
          for (int j = bottom; j <= top; ++j) {
            for (int i = 0; i < band_end - left; ++i) {
              occupied[i] |= g.occupied(left + i, j);
            }
          }
        }
        // Compare bounded integer distances first. Only the closest wall
        // contributes, so dense walls need at most one square root per cell.
        int nearest = 2 * r * r + 1;
        for (int i = left; i <= right; ++i) {
          const int dx = i - xx;
          if (!occupied[i - band_begin] || dx * dx >= nearest) {
            continue;
          }
          for (int j = bottom; j <= top; ++j) {
            if (g.occupied(i, j)) {
              const int dy = j - yy;
              nearest = std::min(nearest, dx * dx + dy * dy);
            }
          }
        }
        if (nearest <= 2 * r * r) {
          distance = std::min(1., g.resolution * std::sqrt(static_cast<double>(nearest)));
        }
      }
      const int index = y * pitch + w + x;
      hits[index] = static_cast<std::uint8_t>(std::lround(100 * gaussian(distance, .22)));
      const double cost =
          cell < 0 ? 100 * std::clamp(-sdf / .55, 0., 1.) : 60 * gaussian(distance, .13);
      free[index] = static_cast<std::uint8_t>(100 - std::lround(cost));
    }
  }
  std::map<Cell, Vec2> traversed;
  for (std::size_t i = 0; i < surface.points.size(); i++) {
    const Vec2 o = surface.origins[i], b = surface.points[i] - o;
    const double r = b.norm();
    for (double d = .15; d < r - .4; d += .25) {
      Vec2 p = o + (b / r) * d;
      traversed[voxel(p, .30)] = p;
    }
  }
  auto endpoints = surface.points;
  std::vector<Vec2> interior;
  interior.reserve(traversed.size());
  for (const auto& entry : traversed) {
    interior.push_back(entry.second);
  }
  if (interior.empty()) {
    return {};
  }
  thin(endpoints, 128);
  thin(interior, 128);
  std::vector<Peak> peaks;
  std::vector<std::pair<double, int>> scores;
  scores.reserve(valid.size());
  constexpr int kAngles = 126;
  for (int t = 0; t < kAngles; ++t) {
    if (Clock::now() >= deadline) {
      return {};
    }
    const double a = t * kTwoPi / kAngles;
    correlate(hits, w, h, spans, endpoints, a, resolution, hit_sum);
    correlate(free, w, h, spans, interior, a, resolution, free_sum);
    scores.clear();
    for (int n : valid) {
      const double score =
          .01 * hit_sum[n] / endpoints.size() - 1.4 * (1. - .01 * free_sum[n] / interior.size());
      if (score > .05) {
        scores.emplace_back(score, n);
      }
    }
    // Preserve descending (score, cell) order including ties. The unused
    // tail need not be sorted once we have 36 spatially distinct peaks.
    std::make_heap(scores.begin(), scores.end());
    const auto begin = peaks.size();
    while (!scores.empty()) {
      std::pop_heap(scores.begin(), scores.end());
      const auto [score, n] = scores.back();
      scores.pop_back();
      const auto xy = g.gridToWorld((n % w) * stride + stride / 2, (n / w) * stride + stride / 2);
      Pose2 p(xy.x(), xy.y(), wrap_angle(a));
      if (std::none_of(peaks.begin() + begin, peaks.end(),
                       [&](const Peak& k) { return !distinct(k.pose, p, .60, .18); })) {
        peaks.push_back({score, p});
        if (peaks.size() - begin >= 36) {
          break;
        }
      }
    }
  }
  std::stable_sort(peaks.begin(), peaks.end(),
                   [](const Peak& a, const Peak& b) { return a.score > b.score; });
  std::vector<Pose2> modes;
  std::map<Cell, int> counts;
  for (const auto& p : peaks) {
    if (std::any_of(modes.begin(), modes.end(),
                    [&](const Pose2& m) { return !distinct(m, p.pose, .68, .18); })) {
      continue;
    }
    const auto xy = g.worldToGridF(p.pose.x, p.pose.y);
    const Cell tile{static_cast<int>(std::floor(xy.x() * g.resolution / 4)),
                    static_cast<int>(std::floor(xy.y() * g.resolution / 4))};
    if (counts[tile] >= 3) {
      continue;
    }
    ++counts[tile];
    modes.push_back(p.pose);
    if (modes.size() == 32) {
      break;
    }
  }
  return modes;
}

struct Trace {
  double hit;
  double unknown;
  double blocked;
};

// Length behind the first incompatible wall matters more than the thickness
// of that wall. A ray passing a thin partition can end on another real wall.
Trace trace(const MapField& f, const Vec2& o, const Vec2& end) {
  const auto& g = f.grid();
  const Vec2 b = end - o;
  const double r = b.norm();
  if (!(r > .05)) {
    return {};
  }
  const Vec2 unit = b / r;
  double unknown = 0, blocked = 0;
  const double step = std::clamp(g.resolution, .025, .08);
  for (double d = .25; d < r - .25; d += step) {
    Vec2 p = o + unit * d;
    const auto cell = g.worldToGridIndex(p.x(), p.y());
    if (!g.inside(cell.x(), cell.y())) {
      unknown += step;
      continue;
    }
    const auto v = g.cells[static_cast<std::size_t>(cell.y()) * g.width + cell.x()];
    if (v < 0) {
      unknown += step;
    }
    if (v > 65 && blocked == 0.) {
      blocked = r - d;
    }
  }
  const auto q = g.worldToGridF(end.x(), end.y());
  const double hit = gaussian(f.sdf(q.x(), q.y()), .10) * f.surfaceLikelihoodAtF(q.x(), q.y());
  return {hit, unknown, blocked};
}

// A short moving window can leave an unmapped side opening long before it
// leaves the full history. Keep only returns seen again in the latest scan.
// A repeated beam at the same wheel pose is not independent evidence.
Scan passage_surface(const ColdViews& views, Vec2& axis, double& ray_length) {
  constexpr std::size_t kRecent = kMinColdViews + 1;
  const auto first = views.size() - std::min(kRecent, views.size());
  const auto base = views.back().odom.inverse();
  const Vec2 delta = (base * views[first].odom).trans();
  if (delta.norm() < kColdBaselineM) {
    return {};
  }
  axis = delta.normalized();
  std::map<Cell, Ray> history, latest;
  for (auto i = first; i + 1 < views.size(); ++i) {
    const auto pose = base * views[i].odom;
    if (pose.trans().norm() >= .4) {
      add_view(pose, *views[i].scan, history, nullptr);
    }
  }
  add_view({}, *views.back().scan, latest, nullptr);
  Scan surface;
  Vec2 lo = Vec2::Constant(std::numeric_limits<double>::infinity()), hi = -lo;
  for (const auto& [cell, ray] : latest) {
    if (!history.count(cell)) {
      continue;
    }
    const Vec2 pt(axis.dot(ray.end), axis.x() * ray.end.y() - axis.y() * ray.end.x());
    hi = hi.cwiseMax(pt);
    lo = lo.cwiseMin(pt);
    ray_length += ray.range;
    surface.points.push_back(ray.end);
    surface.origins.push_back(ray.origin);
  }
  // A long narrow return pattern can contain several door jambs even
  // though it cannot meet the junction width test used by has_structure.
  const Vec2 extent = hi - lo;
  if (surface.points.size() < 64 || surface.points.size() > 768 || extent.x() < 6. ||
      extent.y() > 3.5) {
    return {};
  }
  return surface;
}

// Coarse non-maximum suppression may have merged several positions along
// the passage. Refine along motion using all the recurrent endpoints.
Pose2 refine_passage(const MapField& field, const Scan& surface, const Pose2& p, const Vec2& axis) {
  const auto& grid = field.grid();
  const Eigen::Rotation2Dd rot(p.theta);
  const Vec2 step = .1 * (rot * axis);
  constexpr int kRadius = 5;  // half a metre on either side
  std::array<double, 2 * kRadius + 1> scores{};
  for (const auto& end : surface.points) {
    const Vec2 pt = p.trans() + rot * end;
    for (int i = -kRadius; i <= kRadius; ++i) {
      const Vec2 q = pt + i * step;
      const auto xy = grid.worldToGridF(q.x(), q.y());
      scores[i + kRadius] +=
          gaussian(field.sdf(xy.x(), xy.y()), .10) * field.surfaceLikelihoodAtF(xy.x(), xy.y());
    }
  }
  const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
  const Vec2 xy = p.trans() + (best - kRadius) * step;
  return {xy.x(), xy.y(), p.theta};
}

// Test both translations without refitting. Two separated landmarks must
// disappear in *both* directions. Parallel walls, a single opening or a
// coincident map boundary cannot provide that evidence on their own.
bool constrained_passage(const MapField& field, const Pose2& p, const std::vector<Vec2>& visible,
                         const Vec2& axis) {
  const auto& grid = field.grid();
  const Eigen::Rotation2Dd rot(p.theta);
  double lo = std::numeric_limits<double>::infinity(), hi = -lo;
  int neg = 0, pos = 0;
  for (const auto& point : visible) {
    const auto lost = [&](double shift) {
      const Vec2 w = p.trans() + rot * (point + shift * axis);
      const auto q = grid.worldToGridF(w.x(), w.y());
      return std::abs(field.sdf(q.x(), q.y())) > std::max(.15, 2. * grid.resolution);
    };
    const bool minus = lost(-.5), plus = lost(.5);
    neg += minus;
    pos += plus;
    if (minus && plus) {
      lo = std::min(lo, point.dot(axis));
      hi = std::max(hi, point.dot(axis));
    }
  }
  return neg >= 4 && pos >= 4 && hi - lo >= 2. * kColdBaselineM;
}

double verify(const MapField& field, const Evidence& e, const Pose2& p, double initial_heading,
              bool& supported, const Vec2* passage = nullptr) {
  const auto& grid = field.grid();
  auto cell = grid.worldToGridIndex(p.x, p.y);
  if (!grid.inside(cell.x(), cell.y()) || grid.occupied(cell.x(), cell.y()) ||
      grid.cells[static_cast<std::size_t>(cell.y()) * grid.width + cell.x()] < 0) {
    return -1.;
  }
  const Eigen::Rotation2Dd rot(p.theta);
  const auto world = [&](const Vec2& v) -> Vec2 { return p.trans() + rot * v; };
  std::vector<Vec2> visible;
  visible.reserve(e.surface.points.size());
  // A rigid transform preserves each ray length. Reject only when even
  // an entirely clear remainder cannot satisfy the existing hard limits.
  const double upper = e.ray_length + 1.e-6;
  double total = 0, blocked = 0, unknown = 0, hits = 0;
  for (std::size_t i = 0; i < e.surface.points.size(); i++) {
    const Vec2 a = world(e.surface.origins[i]), b = world(e.surface.points[i]);
    const auto tr = trace(field, a, b);
    const double r = (b - a).norm();
    if (tr.hit > .45 && tr.blocked < .4 && tr.unknown < .25) {
      visible.push_back(e.surface.points[i]);
    }
    total += r;
    blocked += tr.blocked;
    unknown += tr.unknown;
    if (unknown > .04 * upper || blocked > kMaxBlockedFraction * upper) {
      return -1.;
    }
    hits += tr.hit * std::max(0., 1. - tr.unknown / std::min(1., r) - tr.blocked / r);
  }
  hits /= e.surface.points.size();
  if (hits < .30 || unknown > .04 * total || blocked > kMaxBlockedFraction * total) {
    return -1.;
  }
  if (passage) {
    supported = unknown <= .02 * total && blocked <= .05 * total &&
                visible.size() >= .70 * e.surface.points.size() &&
                constrained_passage(field, p, visible, *passage);
    return hits - (1.5 * blocked + 4. * unknown) / total;
  }
  // Long views into side branches constrain corridor aliases. Range leverage
  // is the squared transverse component of the unit ray times its length.
  const Vec2 lateral(-std::sin(initial_heading), std::cos(initial_heading));
  double support = 0, weight = 0;
  for (const auto& ray : e.distant) {
    const auto tr = trace(field, world(ray.origin), world(ray.end));
    const double across = (ray.end - ray.origin).dot(lateral);
    const double w = across * across / ray.range;
    weight += w;
    if (tr.blocked < .5 && tr.unknown < .3) {
      support += tr.hit * w;
    }
  }
  if (weight <= 0.) {
    return -1.;
  }
  // Only the *matched*, unoccluded part of the scan can establish a
  // junction. Longitudinal returns with negligible sideways leverage can
  // score very well in a reversed hallway. Keep such candidates as rivals
  // so discarding one cannot manufacture a unique winner.
  const double transverse = support / weight;
  supported = unknown <= .02 * total && weight >= .20 * e.distant.size() &&
              hits + .5 * transverse >= .55 && has_structure(visible, .03);
  return hits - (1.5 * blocked + 4. * unknown) / total + .65 * transverse;
}

// A long pair of parallel walls can have excellent overlap even when the
// true section of corridor is missing from the map. Test the same visible
// endpoints at a half-metre displacement in every direction. No refitting:
// if 90% still hit, the scan does not distinguish the two translations.
bool distinguishes_translation(const MapField& field, const std::vector<Vec2>& hits) {
  if (hits.size() < 16) {
    return false;
  }
  const auto& grid = field.grid();
  constexpr int kDirections = 72;  // <= 2.2 cm lateral error at 0.5 m
  const double gate = std::max(.15, 2. * grid.resolution);
  for (int i = 0; i < kDirections; ++i) {
    const double angle = kTwoPi * i / kDirections;
    const Vec2 delta = .5 * Vec2(std::cos(angle), std::sin(angle));
    std::size_t lost = 0;
    for (const auto& p : hits) {
      const auto q = grid.worldToGridF(p.x() + delta.x(), p.y() + delta.y());
      if (std::abs(field.sdf(q.x(), q.y())) > gate && ++lost * 10 > hits.size()) {
        break;
      }
    }
    if (lost * 10 <= hits.size()) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool cold_pose_visible(const MapField& field, const Pose2& pose, const Scan& scan,
                       const Cov3* lock_cov) {
  if (!field.valid() || !is_finite_pose(pose)) {
    return false;
  }
  const auto& grid = field.grid();
  const auto xy = grid.worldToGridF(pose.x, pose.y);
  if (!(xy.x() >= -.5 && xy.x() < grid.width - .5 && xy.y() >= -.5 && xy.y() < grid.height - .5)) {
    return false;
  }
  // Bound foreground work. An endpoint behind a thin wall can have an
  // excellent likelihood even when most of its ray crosses another room.
  std::map<Cell, Ray> voxels;
  add_view({}, scan, voxels, nullptr);
  const Eigen::Rotation2Dd rot(pose.theta);
  const std::size_t step = std::max<std::size_t>(1, (voxels.size() + 255) / 256);
  struct Visibility {
    double total = 0., blocked = 0., unknown = 0.;
    std::size_t count = 0, visible = 0, occluded = 0;

    bool clear(double min_support) const {
      return count >= 40 && visible >= min_support * count && blocked <= .05 * total &&
             unknown <= .4 * total;
    }
  };
  // Only ask for additional evidence when the 2-sigma position uncertainty
  // spans a map cell. A missing/invalid covariance cannot certify precision.
  bool check_translation = false;
  if (lock_cov) {
    const auto& c = *lock_cov;
    const double max_var = .5 * (c(0, 0) + c(1, 1) +
                                 std::hypot(c(0, 0) - c(1, 1), c(0, 1) + c(1, 0)));
    check_translation = !is_valid_spd_cov3(c) || 4. * max_var >= grid.resolution * grid.resolution;
  }
  std::vector<Vec2> hits;
  const auto inspect = [&](const Vec2& offset, bool collect_hits = false) {
    Visibility v;
    std::size_t i = 0;
    for (const auto& entry : voxels) {
      if (i++ % step != 0) {
        continue;
      }
      const auto& ray = entry.second;
      const Vec2 endpoint = offset + rot * ray.end;
      const auto tr = trace(field, offset + rot * ray.origin, endpoint);
      ++v.count;
      if (tr.hit > .45 && tr.blocked < .4) {
        ++v.visible;
        if (collect_hits && tr.unknown < .25) {
          hits.push_back(endpoint);
        }
      } else if (tr.blocked > .5) {
        ++v.occluded;
      }
      v.total += ray.range;
      v.blocked += tr.blocked;
      v.unknown += tr.unknown;
    }
    return v;
  };
  const auto v = inspect(pose.trans(), check_translation);
  // Long rays down a hallway can dominate path length while a large
  // share of short rays go through a partition. Require two independent
  // visible endpoints per clearly occluded endpoint as well.
  if (!(v.total > 0.) || v.blocked > kMaxBlockedFraction * v.total || v.visible < 2 * v.occluded) {
    return false;
  }
  if (check_translation && !distinguishes_translation(field, hits)) {
    log_message(LogLevel::kInfo, "GLOBAL_VERIFY", "reason=unconstrained_translation");
    return false;
  }
  if (v.unknown <= .06 * v.total || v.clear(.8)) {
    return true;
  }
  // A sub-cell change in the fitted pose can make a bundle of rays graze
  // the corner of an occupied cell. For strong returns across unmapped floor
  // recheck the entire scan together, never move individual rays to avoid a
  // wall. Both axes must independently satisfy the original obstruction cap.
  if (v.count < 40 || v.visible < .9 * v.count || v.unknown > .4 * v.total) {
    return false;
  }
  const auto clear_axis = [&](const Vec2& shift) {
    return inspect(pose.trans() + shift).clear(.9) || inspect(pose.trans() - shift).clear(.9);
  };
  const double delta = std::min(.01, grid.resolution / 8.);
  return clear_axis(Vec2(delta, 0.)) && clear_axis(Vec2(0., delta));
}

GlobalResult match_cold_views(const MapField& field, const ColdQuery& query, double budget_ms,
                              bool* lacks_structure) {
  if (lacks_structure) {
    *lacks_structure = false;
  }
  GlobalResult result;
  result.source = "multi_view";
  const auto& views = query.views;
  if (!field.valid() || views.size() < kMinColdViews || views.size() > kMaxColdViews ||
      !cold_search_stride(field.grid())) {
    return result;
  }
  const auto limit =
      budget_ms > 0. && std::isfinite(budget_ms)
          ? Clock::now() +
                std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double, std::milli>(std::min(budget_ms, 60000.)))
          : Clock::time_point::max();
  const auto timed_out = [&]() {
    result.timed_out = Clock::now() >= limit;
    return result.timed_out;
  };
  for (const auto& v : views) {
    if (!v.scan || !supports_cold_scan(*v.scan) || !is_finite_pose(v.odom)) {
      return result;
    }
  }
  // Rotation in place can change the ranking without providing parallax.
  if ((views.front().odom.inverse() * views.back().odom).trans().norm() < kColdBaselineM) {
    return result;
  }
  // Both searches share the original deadline. A supported but ambiguous
  // winner in the full history must never be overruled by a shorter window.
  const auto search = [&](const Evidence& e, const Vec2* passage) {
    auto modes = proposals(field, e.surface, limit);
    if (timed_out() || modes.size() < 2) {
      return false;
    }
    ComposedMatcher matcher(std::make_shared<CorrelativeMatcher>(),
                            std::make_shared<FieldGnMatcher>());
    MatchOptions opt;
    opt.correlative_two_stage = false;
    opt.window_ang = .06;
    opt.window_lin = kColdGridStepM;
    opt.step_lin = .05;
    opt.trim_dist = .16;
    opt.huber_delta = .05;
    const double heading = wrap_angle(views.front().odom.theta - views.back().odom.theta);
    std::vector<Peak> ranked;
    ranked.reserve(modes.size());
    for (const auto& seed : modes) {
      if (timed_out()) {
        return false;
      }
      const auto m = matcher.match(field, seed, e.surface, opt);
      if (!m.valid || !is_finite_pose(m.pose) || distinct(m.pose, seed, .75, .17)) {
        continue;
      }
      bool supported = false;
      const auto pose = passage ? refine_passage(field, e.surface, m.pose, *passage) : m.pose;
      const double score = verify(field, e, pose, heading, supported, passage);
      ranked.push_back({score, pose, supported});
    }
    if (timed_out() || ranked.size() < 2) {
      return false;
    }
    const auto& best =
        *std::max_element(ranked.begin(), ranked.end(),
                          [](const Peak& a, const Peak& b) { return a.score < b.score; });
    double other = 0;
    for (const auto& mode : ranked) {
      if (distinct(best.pose, mode.pose, .8, .35)) {
        other = std::max(other, mode.score);
      }
    }
    result.pose = best.pose;
    result.score = std::clamp(best.score, 0., 1.);
    result.valid = best.supported && best.score >= (passage ? .70 : .35) &&
                   best.score - other >= std::max(.08, query.margin);
    return best.supported;
  };
  const auto e = collect(views);
  const bool usable = e.distant.size() >= 16 && has_structure(e.surface.points, .01);
  if (timed_out()) {
    return result;
  }
  if (usable && (search(e, nullptr) || result.timed_out)) {
    return result;
  }
  Vec2 axis;
  Evidence recent;
  recent.surface = passage_surface(views, axis, recent.ray_length);
  if (!timed_out() && !recent.surface.points.empty()) {
    search(recent, &axis);
    if (result.valid) {
      // Recheck the unfiltered current view. A reverse match can explain
      // repeated wall returns while contradicting the rest of the scan.
      bool supported = false;
      const auto current = collect({views.back()});
      const double score = verify(field, current, result.pose, 0., supported, &axis);
      result.valid =
          supported && score >= .60 && cold_pose_visible(field, result.pose, *views.back().scan);
      if (timed_out()) {
        result.valid = false;
      }
      if (result.valid) {
        log_message(LogLevel::kDebug, "COLD_PASSAGE", "verified recurrent endpoints");
      }
    }
  }
  if (lacks_structure) {
    *lacks_structure = !result.timed_out && !usable && !result.valid;
  }
  return result;
}

}  // namespace sloc::detail
