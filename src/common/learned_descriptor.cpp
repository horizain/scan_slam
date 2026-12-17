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

#include "scan_slam/common/learned_descriptor.hpp"

#include <algorithm>
#include <cmath>

namespace sloc {

namespace {

bool normalize_l2(LearnedDesc64& d) {
  double norm2 = 0.0;
  for (float v : d) {
    if (!std::isfinite(v)) {
      return false;
    }
    norm2 += static_cast<double>(v) * static_cast<double>(v);
  }
  if (!std::isfinite(norm2)) {
    return false;
  }
  if (norm2 <= 1e-12) {
    return true;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
  for (float& v : d) {
    v *= inv;
  }
  return true;
}

}  // namespace

PolarFourierDescriptorBackend::PolarFourierDescriptorBackend(double max_range_m)
    : max_range_m_(std::max(1.0, max_range_m)) {}

bool PolarFourierDescriptorBackend::extract(const Scan& scan, LearnedDesc64& out_desc) const {
  out_desc.fill(0.0f);
  if (scan.points.empty()) {
    return false;
  }

  constexpr int kRings = 8;
  constexpr int kHarmonics = 8;  // 8 x 8 = 64 维
  constexpr int kSectors = 64;
  std::array<std::array<float, kSectors>, kRings> hist{};

  int valid_pts = 0;
  const double inv_max_r = 1.0 / max_range_m_;
  for (const auto& pt : scan.points) {
    const double r = pt.norm();
    if (!std::isfinite(r) || r < 0.05 || r >= max_range_m_) {
      continue;
    }
    const int ring = std::clamp(static_cast<int>(r * inv_max_r * kRings), 0, kRings - 1);
    double ang = std::atan2(pt.y(), pt.x());
    if (ang < 0.0) {
      ang += kTwoPi;
    }
    const int sec = std::clamp(static_cast<int>(ang / kTwoPi * kSectors), 0, kSectors - 1);
    hist[static_cast<std::size_t>(ring)][static_cast<std::size_t>(sec)] += 1.0f;
    ++valid_pts;
  }
  if (valid_pts < 4) {
    return false;
  }

  // 对每个径向环的角向直方图计算 0..7 阶 DFT 幅值 |F_k|，对任意 2D 旋转严格不变
  for (int r = 0; r < kRings; ++r) {
    for (int k = 0; k < kHarmonics; ++k) {
      double re = 0.0;
      double im = 0.0;
      const double freq = kTwoPi * static_cast<double>(k) / static_cast<double>(kSectors);
      for (int s = 0; s < kSectors; ++s) {
        const double val =
            static_cast<double>(hist[static_cast<std::size_t>(r)][static_cast<std::size_t>(s)]);
        if (val == 0.0) {
          continue;
        }
        const double ph = freq * static_cast<double>(s);
        re += val * std::cos(ph);
        im -= val * std::sin(ph);
      }
      out_desc[static_cast<std::size_t>(r * kHarmonics + k)] =
          static_cast<float>(std::hypot(re, im));
    }
  }
  normalize_l2(out_desc);
  return true;
}

void LearnedDescriptorIndex::addPlace(int place_id, const Pose2& pose, const LearnedDesc64& desc) {
  LearnedDesc64 norm = desc;
  if (!normalize_l2(norm)) {
    return;
  }
  entries_.push_back({place_id, pose, norm});
}

std::vector<PlaceMatch> LearnedDescriptorIndex::queryTopK(const LearnedDesc64& query_desc,
                                                          std::size_t k) const {
  std::vector<PlaceMatch> out;
  if (entries_.empty() || k == 0u) {
    return out;
  }
  LearnedDesc64 q = query_desc;
  if (!normalize_l2(q)) {
    return out;
  }
  out.reserve(entries_.size());
  for (const auto& e : entries_) {
    double dot = 0.0;
    for (std::size_t i = 0; i < kLearnedDescDim; ++i) {
      dot += static_cast<double>(q[i]) * static_cast<double>(e.desc[i]);
    }
    out.push_back({e.place_id, e.pose, dot});
  }
  const std::size_t keep = std::min(k, out.size());
  std::partial_sort(
      out.begin(), out.begin() + static_cast<std::ptrdiff_t>(keep), out.end(),
      [](const PlaceMatch& a, const PlaceMatch& b) { return a.similarity > b.similarity; });
  out.resize(keep);
  return out;
}

double SemanticLandmarkMatcher::scoreCandidatePose(
    const Pose2& cand_pose, const std::vector<SemanticLandmark>& scan_landmarks,
    const std::vector<SemanticLandmark>& map_landmarks, double gate_m) {
  if (scan_landmarks.empty() || map_landmarks.empty() || gate_m <= 1e-6) {
    return 0.0;
  }
  const double cs = std::cos(cand_pose.theta);
  const double sn = std::sin(cand_pose.theta);
  const double inv_2s2 = 1.0 / (2.0 * (0.5 * gate_m) * (0.5 * gate_m));

  double total_w = 0.0;
  double matched_w = 0.0;
  for (const auto& sl : scan_landmarks) {
    const double w = std::clamp(sl.confidence, 0.05, 1.0);
    total_w += w;
    const double wx = cand_pose.x + cs * sl.x - sn * sl.y;
    const double wy = cand_pose.y + sn * sl.x + cs * sl.y;
    double best_d2 = gate_m * gate_m;
    double best_conf = 0.0;
    for (const auto& ml : map_landmarks) {
      if (ml.kind != sl.kind) {
        continue;
      }
      const double dx = wx - ml.x;
      const double dy = wy - ml.y;
      const double d2 = dx * dx + dy * dy;
      if (d2 <= best_d2) {
        best_d2 = d2;
        best_conf = std::clamp(ml.confidence, 0.05, 1.0);
      }
    }
    if (best_conf > 0.0) {
      matched_w += w * best_conf * std::exp(-best_d2 * inv_2s2);
    }
  }
  return (total_w > 0.0) ? std::clamp(matched_w / total_w, 0.0, 1.0) : 0.0;
}

}  // namespace sloc
