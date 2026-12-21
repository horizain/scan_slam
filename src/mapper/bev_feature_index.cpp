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

#include "scan_slam/mapper/bev_feature_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <utility>

namespace sloc
{

namespace
{

struct SamplePair
{
  double ax, ay, bx, by;
};

// 固定确定性 64 对局部几何采样模式（半径 1.2 m 内多尺度分布，零随机数平台差异）
const std::array<SamplePair, 64> & rbriefPattern()
{
  static const std::array<SamplePair, 64> kPat = []() {
      std::array<SamplePair, 64> pat{};
      std::uint64_t state = 0x9e3779b97f4a7c15ULL;
      auto next_u = [&]() -> double {
          state ^= state >> 12;
          state ^= state << 25;
          state ^= state >> 27;
          const std::uint64_t v = state * 2685821657736338717ULL;
          return static_cast<double>(v >> 11) * (1.0 / 9007199254740992.0);
        };
      for (std::size_t i = 0; i < 64u; ++i) {
        const double ra = 0.15 + 1.05 * std::sqrt(next_u());
        const double ta = 2.0 * kPi * next_u();
        const double rb = 0.15 + 1.05 * std::sqrt(next_u());
        const double tb = 2.0 * kPi * next_u();
        pat[i] = {
          ra * std::cos(ta), ra * std::sin(ta),
          rb * std::cos(tb), rb * std::sin(tb)};
      }
      return pat;
    }();
  return kPat;
}

inline int hammingDist64(std::uint64_t a, std::uint64_t b)
{
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll(a ^ b);
#else
  std::uint64_t x = a ^ b;
  int cnt = 0;
  while (x != 0u) {
    x &= (x - 1u);
    ++cnt;
  }
  return cnt;
#endif
}

}  // namespace

BevFeatureIndex::BevFeatureIndex(BevIndexConfig cfg)
: cfg_(cfg)
{
}

std::vector<BevKeypoint> BevFeatureIndex::extract(
  const SubmapGrid & grid, int submap_id) const
{
  std::vector<BevKeypoint> out;
  const auto & p8 = grid.quantizedProbData();
  const int W = grid.width();
  const int H = grid.height();
  if (W < 9 || H < 9 || p8.size() != static_cast<std::size_t>(W) * static_cast<std::size_t>(H)) {
    return out;
  }

  const double res = grid.resolution();
  // 统一在 ~5cm 尺度网格上做角点响应，保证 2.5cm 与 5cm 跨分辨率一致
  const int stride = std::max(1, static_cast<int>(std::lround(0.10 / res)));
  const int sw = W / stride;
  const int sh = H / stride;
  if (sw < 9 || sh < 9) {
    return out;
  }
  const double sres = res * static_cast<double>(stride);

  // 1. 构建 5cm 占据密度图（[0, 1] 浮点，未知与自由均为 0）
  std::vector<float> occ(static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh), 0.0f);
  for (int sy = 0; sy < sh; ++sy) {
    const int iy0 = sy * stride;
    const int iy1 = std::min(H, iy0 + stride);
    for (int sx = 0; sx < sw; ++sx) {
      const int ix0 = sx * stride;
      const int ix1 = std::min(W, ix0 + stride);
      float best = 0.0f;
      for (int y = iy0; y < iy1; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(W);
        for (int x = ix0; x < ix1; ++x) {
          const std::uint8_t v = p8[row + static_cast<std::size_t>(x)];
          if (v != 255u && v >= 140u) {
            best = std::max(best, static_cast<float>(v) * (1.0f / 254.0f));
          }
        }
      }
      occ[static_cast<std::size_t>(sy) * static_cast<std::size_t>(sw) +
        static_cast<std::size_t>(sx)] = best;
    }
  }

  // 2. 两遍 Chamfer 距离变换构建全图连续墙面距离场（~0.1ms），同时服务于角点响应与高熵 rBRIEF-64
  const float kInfDist = static_cast<float>(sw + sh);
  std::vector<float> desc_map(occ.size(), kInfDist);
  for (std::size_t i = 0; i < occ.size(); ++i) {
    if (occ[i] >= 0.55f) {
      desc_map[i] = 0.0f;
    }
  }
  for (int y = 0; y < sh; ++y) {
    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(sw);
    for (int x = 0; x < sw; ++x) {
      float d = desc_map[row + static_cast<std::size_t>(x)];
      if (x > 0) {
        d = std::min(d, desc_map[row + static_cast<std::size_t>(x - 1)] + 1.0f);
      }
      if (y > 0) {
        const std::size_t prev = static_cast<std::size_t>(y - 1) * static_cast<std::size_t>(sw);
        d = std::min(d, desc_map[prev + static_cast<std::size_t>(x)] + 1.0f);
        if (x > 0) {
          d = std::min(d, desc_map[prev + static_cast<std::size_t>(x - 1)] + 1.4142f);
        }
        if (x + 1 < sw) {
          d = std::min(d, desc_map[prev + static_cast<std::size_t>(x + 1)] + 1.4142f);
        }
      }
      desc_map[row + static_cast<std::size_t>(x)] = d;
    }
  }
  for (int y = sh - 1; y >= 0; --y) {
    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(sw);
    for (int x = sw - 1; x >= 0; --x) {
      float d = desc_map[row + static_cast<std::size_t>(x)];
      if (x + 1 < sw) {
        d = std::min(d, desc_map[row + static_cast<std::size_t>(x + 1)] + 1.0f);
      }
      if (y + 1 < sh) {
        const std::size_t next = static_cast<std::size_t>(y + 1) * static_cast<std::size_t>(sw);
        d = std::min(d, desc_map[next + static_cast<std::size_t>(x)] + 1.0f);
        if (x > 0) {
          d = std::min(d, desc_map[next + static_cast<std::size_t>(x - 1)] + 1.4142f);
        }
        if (x + 1 < sw) {
          d = std::min(d, desc_map[next + static_cast<std::size_t>(x + 1)] + 1.4142f);
        }
      }
      desc_map[row + static_cast<std::size_t>(x)] = d;
    }
  }

  // 3. 基于距离场结构张量的 Shi-Tomasi 角点响应（墙面平坦段 lmin≈0，墙角/门洞/柱体 lmin>>1）
  struct CandKp
  {
    int sx, sy;
    float score;
  };
  std::vector<CandKp> cands;
  cands.reserve(256u);
  for (int y = 4; y + 4 < sh; ++y) {
    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(sw);
    for (int x = 4; x + 4 < sw; ++x) {
      if (occ[row + static_cast<std::size_t>(x)] < 0.55f) {
        continue;
      }
      float sxx = 0.0f;
      float syy = 0.0f;
      float sxy = 0.0f;
      for (int dy = -1; dy <= 1; ++dy) {
        const std::size_t r0 = static_cast<std::size_t>(y + dy) * static_cast<std::size_t>(sw);
        const std::size_t rm = static_cast<std::size_t>(y + dy - 1) * static_cast<std::size_t>(sw);
        const std::size_t rp = static_cast<std::size_t>(y + dy + 1) * static_cast<std::size_t>(sw);
        for (int dx = -1; dx <= 1; ++dx) {
          const int cx = x + dx;
          const float gx = desc_map[r0 + static_cast<std::size_t>(cx + 1)] -
            desc_map[r0 + static_cast<std::size_t>(cx - 1)];
          const float gy = desc_map[rp + static_cast<std::size_t>(cx)] -
            desc_map[rm + static_cast<std::size_t>(cx)];
          sxx += gx * gx;
          syy += gy * gy;
          sxy += gx * gy;
        }
      }
      const float tr = sxx + syy;
      const float disc = std::sqrt(std::max(0.0f, (sxx - syy) * (sxx - syy) + 4.0f * sxy * sxy));
      const float lmin = 0.5f * (tr - disc);
      if (lmin > 0.25f) {
        cands.push_back({x, y, lmin});
      }
    }
  }
  if (cands.empty()) {
    return out;
  }
  std::sort(
    cands.begin(), cands.end(),
    [](const CandKp & a, const CandKp & b) {return a.score > b.score;});

  // 4. 空间 NMS 筛选 Top-K 独立关键点
  const double nms_r2 = cfg_.nms_radius_m * cfg_.nms_radius_m;
  const int max_kps = std::max(8, cfg_.max_keypoints_per_submap);
  std::vector<CandKp> kept;
  kept.reserve(static_cast<std::size_t>(max_kps));
  for (const auto & c : cands) {
    bool too_close = false;
    for (const auto & k : kept) {
      const double dx = static_cast<double>(c.sx - k.sx) * sres;
      const double dy = static_cast<double>(c.sy - k.sy) * sres;
      if (dx * dx + dy * dy < nms_r2) {
        too_close = true;
        break;
      }
    }
    if (!too_close) {
      kept.push_back(c);
      if (static_cast<int>(kept.size()) >= max_kps) {
        break;
      }
    }
  }



  auto sample_smooth = [&](double wx, double wy) -> float {
      const int sx = static_cast<int>(std::floor((wx - grid.originX()) / sres));
      const int sy = static_cast<int>(std::floor((wy - grid.originY()) / sres));
      if (static_cast<unsigned>(sx) >= static_cast<unsigned>(sw) ||
        static_cast<unsigned>(sy) >= static_cast<unsigned>(sh))
      {
        return kInfDist;
      }
      return desc_map[static_cast<std::size_t>(sy) * static_cast<std::size_t>(sw) +
             static_cast<std::size_t>(sx)];
    };

  // 5. 计算质心主方向 + 64-bit 旋转不变 rBRIEF 描述子
  const auto & pat = rbriefPattern();
  std::vector<BevKeypoint> raw_kps;
  raw_kps.reserve(kept.size());
  const int ori_r = std::max(3, static_cast<int>(std::lround(0.75 / sres)));
  for (const auto & k : kept) {
    double m10 = 0.0;
    double m01 = 0.0;
    for (int dy = -ori_r; dy <= ori_r; ++dy) {
      const int yy = k.sy + dy;
      if (yy < 0 || yy >= sh) {
        continue;
      }
      const std::size_t row = static_cast<std::size_t>(yy) * static_cast<std::size_t>(sw);
      for (int dx = -ori_r; dx <= ori_r; ++dx) {
        if (dx * dx + dy * dy > ori_r * ori_r) {
          continue;
        }
        const int xx = k.sx + dx;
        if (xx < 0 || xx >= sw) {
          continue;
        }
        const double val = static_cast<double>(occ[row + static_cast<std::size_t>(xx)]);
        m10 += static_cast<double>(dx) * val;
        m01 += static_cast<double>(dy) * val;
      }
    }
    const double ori = (std::hypot(m10, m01) > 1e-4) ? std::atan2(m01, m10) : 0.0;
    const double co = std::cos(ori);
    const double so = std::sin(ori);
    const double wx = grid.originX() + (static_cast<double>(k.sx) + 0.5) * sres;
    const double wy = grid.originY() + (static_cast<double>(k.sy) + 0.5) * sres;

    std::uint64_t desc = 0u;
    for (std::size_t b = 0; b < 64u; ++b) {
      const auto & sp = pat[b];
      const double pax = wx + co * sp.ax - so * sp.ay;
      const double pay = wy + so * sp.ax + co * sp.ay;
      const double pbx = wx + co * sp.bx - so * sp.by;
      const double pby = wy + so * sp.bx + co * sp.by;
      if (sample_smooth(pax, pay) > sample_smooth(pbx, pby)) {
        desc |= (std::uint64_t{1} << b);
      }
    }
    raw_kps.push_back({submap_id, wx, wy, ori, desc});
  }

  // 6. 自相似剪枝（Self-Similarity Pruning）：剔除同子图内与 >=2 个其他特征高度相似的重复结构
  out.reserve(raw_kps.size());
  for (std::size_t i = 0; i < raw_kps.size(); ++i) {
    int sim_cnt = 0;
    for (std::size_t j = 0; j < raw_kps.size(); ++j) {
      if (i == j) {
        continue;
      }
      if (hammingDist64(raw_kps[i].desc, raw_kps[j].desc) <= cfg_.self_sim_max_hamming) {
        ++sim_cnt;
        if (sim_cnt >= cfg_.self_sim_max_neighbors) {
          break;
        }
      }
    }
    if (sim_cnt < cfg_.self_sim_max_neighbors) {
      out.push_back(raw_kps[i]);
    }
  }
  return out;
}

void BevFeatureIndex::addSubmap(int submap_id, const SubmapGrid & grid)
{
  addSubmapFeatures(submap_id, extract(grid, submap_id));
}

void BevFeatureIndex::addSubmapFeatures(int submap_id, std::vector<BevKeypoint> features)
{
  removeSubmap(submap_id);
  if (features.empty()) {
    return;
  }
  for (auto & kp : features) {
    kp.submap_id = submap_id;
  }
  features_.insert(
    features_.end(),
    std::make_move_iterator(features.begin()),
    std::make_move_iterator(features.end()));
  ++submap_count_;
  tree_dirty_ = true;
}

void BevFeatureIndex::removeSubmap(int submap_id)
{
  const std::size_t before = features_.size();
  features_.erase(
    std::remove_if(
      features_.begin(), features_.end(),
      [submap_id](const BevKeypoint & kp) {return kp.submap_id == submap_id;}),
    features_.end());
  if (features_.size() != before) {
    if (submap_count_ > 0u) {
      --submap_count_;
    }
    tree_dirty_ = true;
  }
}

void BevFeatureIndex::clear()
{
  features_.clear();
  submap_count_ = 0u;
  root_.reset();
  tree_dirty_ = true;
}

std::unique_ptr<BevFeatureIndex::HbstNode> BevFeatureIndex::buildNode(
  std::vector<std::size_t> indices, int depth, std::uint64_t used_bits_mask) const
{
  auto node = std::make_unique<HbstNode>();
  if (static_cast<int>(indices.size()) <= std::max(4, cfg_.hbst_leaf_capacity) ||
    depth >= std::max(1, cfg_.hbst_max_depth))
  {
    node->leaf_indices = std::move(indices);
    return node;
  }

  // 选择最均衡的未用比特位作为分裂维度（最小化 |ones - N/2|）
  int best_bit = -1;
  std::size_t best_imbalance = std::numeric_limits<std::size_t>::max();
  const std::size_t half = indices.size() / 2u;
  for (int b = 0; b < 64; ++b) {
    const std::uint64_t mask = (std::uint64_t{1} << b);
    if ((used_bits_mask & mask) != 0u) {
      continue;
    }
    std::size_t ones = 0u;
    for (std::size_t idx : indices) {
      if ((features_[idx].desc & mask) != 0u) {
        ++ones;
      }
    }
    if (ones == 0u || ones == indices.size()) {
      continue;
    }
    const std::size_t imb = (ones > half) ? (ones - half) : (half - ones);
    if (imb < best_imbalance) {
      best_imbalance = imb;
      best_bit = b;
      if (imb == 0u) {
        break;
      }
    }
  }

  if (best_bit < 0) {
    node->leaf_indices = std::move(indices);
    return node;
  }

  const std::uint64_t split_mask = (std::uint64_t{1} << best_bit);
  std::vector<std::size_t> left_idx;
  std::vector<std::size_t> right_idx;
  left_idx.reserve(indices.size() / 2u + 1u);
  right_idx.reserve(indices.size() / 2u + 1u);
  for (std::size_t idx : indices) {
    if ((features_[idx].desc & split_mask) == 0u) {
      left_idx.push_back(idx);
    } else {
      right_idx.push_back(idx);
    }
  }
  node->split_bit = best_bit;
  const std::uint64_t next_mask = used_bits_mask | split_mask;
  node->left = buildNode(std::move(left_idx), depth + 1, next_mask);
  node->right = buildNode(std::move(right_idx), depth + 1, next_mask);
  return node;
}

void BevFeatureIndex::rebuildTreeIfNeeded() const
{
  if (!tree_dirty_) {
    return;
  }
  tree_dirty_ = false;
  if (features_.empty()) {
    root_.reset();
    return;
  }
  std::vector<std::size_t> all(features_.size());
  for (std::size_t i = 0; i < features_.size(); ++i) {
    all[i] = i;
  }
  root_ = buildNode(std::move(all), 0, 0u);
}

void BevFeatureIndex::searchTree(
  const HbstNode * node, std::uint64_t desc, int max_hamming,
  int max_submap_id, std::vector<std::pair<std::size_t, int>> & out) const
{
  if (!node) {
    return;
  }
  if (node->split_bit < 0) {
    for (std::size_t idx : node->leaf_indices) {
      if (features_[idx].submap_id > max_submap_id) {
        continue;
      }
      const int hd = hammingDist64(desc, features_[idx].desc);
      if (hd <= max_hamming) {
        out.emplace_back(idx, hd);
      }
    }
    return;
  }
  const bool bit_set = ((desc & (std::uint64_t{1} << node->split_bit)) != 0u);
  searchTree(bit_set ? node->right.get() : node->left.get(), desc, max_hamming, max_submap_id, out);
}

std::vector<BevMatchResult> BevFeatureIndex::query(
  const std::vector<BevKeypoint> & query_kps,
  int max_candidate_submap_id,
  int max_results) const
{
  std::vector<BevMatchResult> results;
  if (query_kps.size() < static_cast<std::size_t>(cfg_.min_ransac_inliers) ||
    features_.empty() || max_results <= 0)
  {
    return results;
  }
  rebuildTreeIfNeeded();
  if (!root_) {
    return results;
  }

  // 1. HBST 检索（含 1-bit 容错探测以抵抗噪声翻转）并按 submap_id 归集匹配点对
  struct MatchPair
  {
    std::size_t q_idx;
    std::size_t c_idx;
    int hamming;
  };
  std::unordered_map<int, std::vector<MatchPair>> per_submap;
  std::vector<std::pair<std::size_t, int>> leaf_hits;
  leaf_hits.reserve(32u);

  for (std::size_t qi = 0; qi < query_kps.size(); ++qi) {
    leaf_hits.clear();
    searchTree(root_.get(), query_kps[qi].desc, cfg_.match_max_hamming, max_candidate_submap_id, leaf_hits);
    if (leaf_hits.empty() && root_->split_bit >= 0) {
      // 根节点分裂位翻转探测一次，提升噪声边界召回
      const std::uint64_t flipped = query_kps[qi].desc ^ (std::uint64_t{1} << root_->split_bit);
      searchTree(root_.get(), flipped, cfg_.match_max_hamming, max_candidate_submap_id, leaf_hits);
    }
    // 对每个候选子图仅保留当前查询点的最近匹配
    std::unordered_map<int, std::pair<std::size_t, int>> best_per_sm;
    for (const auto & hit : leaf_hits) {
      const int sm_id = features_[hit.first].submap_id;
      auto it = best_per_sm.find(sm_id);
      if (it == best_per_sm.end() || hit.second < it->second.second) {
        best_per_sm[sm_id] = hit;
      }
    }
    for (const auto & kv : best_per_sm) {
      per_submap[kv.first].push_back({qi, kv.second.first, kv.second.second});
    }
  }

  // 2. 对投票数前 6 的候选子图运行确定性 2 点刚体 SE(2) RANSAC，直接解出相对位姿初值
  std::vector<std::pair<int, std::size_t>> voted;
  voted.reserve(per_submap.size());
  for (const auto & kv : per_submap) {
    if (static_cast<int>(kv.second.size()) >= cfg_.min_ransac_inliers) {
      voted.emplace_back(kv.first, kv.second.size());
    }
  }
  std::sort(
    voted.begin(), voted.end(),
    [](const auto & a, const auto & b) {return a.second > b.second;});
  if (voted.size() > 6u) {
    voted.resize(6u);
  }

  const double inlier_r2 = cfg_.ransac_inlier_dist_m * cfg_.ransac_inlier_dist_m;
  for (const auto & v : voted) {
    const int sm_id = v.first;
    const auto & pairs = per_submap[sm_id];
    const std::size_t M = pairs.size();
    int best_inliers = 0;
    Pose2 best_T{};

    for (std::size_t i = 0; i < M; ++i) {
      const auto & qi = query_kps[pairs[i].q_idx];
      const auto & ci = features_[pairs[i].c_idx];
      for (std::size_t j = i + 1u; j < M; ++j) {
        const auto & qj = query_kps[pairs[j].q_idx];
        const auto & cj = features_[pairs[j].c_idx];
        const double qdx = qj.wx - qi.wx;
        const double qdy = qj.wy - qi.wy;
        const double cdx = cj.wx - ci.wx;
        const double cdy = cj.wy - ci.wy;
        const double qlen = std::hypot(qdx, qdy);
        const double clen = std::hypot(cdx, cdy);
        if (qlen < 0.8 || std::abs(qlen - clen) > 0.20) {
          continue;
        }
        const double dth = wrap_angle(std::atan2(cdy, cdx) - std::atan2(qdy, qdx));
        const double ct = std::cos(dth);
        const double st = std::sin(dth);
        const double tx = ci.wx - (ct * qi.wx - st * qi.wy);
        const double ty = ci.wy - (st * qi.wx + ct * qi.wy);

        int inliers = 0;
        for (std::size_t k = 0; k < M; ++k) {
          const auto & qk = query_kps[pairs[k].q_idx];
          const auto & ck = features_[pairs[k].c_idx];
          const double px = tx + ct * qk.wx - st * qk.wy;
          const double py = ty + st * qk.wx + ct * qk.wy;
          const double ex = px - ck.wx;
          const double ey = py - ck.wy;
          if (ex * ex + ey * ey <= inlier_r2) {
            ++inliers;
          }
        }
        if (inliers > best_inliers) {
          best_inliers = inliers;
          best_T = Pose2(tx, ty, dth);
        }
      }
    }

    if (best_inliers >= cfg_.min_ransac_inliers) {
      results.push_back({sm_id, best_inliers, static_cast<int>(M), best_T});
    }
  }

  std::sort(
    results.begin(), results.end(),
    [](const BevMatchResult & a, const BevMatchResult & b) {
      if (a.inliers != b.inliers) {return a.inliers > b.inliers;}
      return a.raw_matches > b.raw_matches;
    });
  if (static_cast<int>(results.size()) > max_results) {
    results.resize(static_cast<std::size_t>(max_results));
  }
  return results;
}

}  // namespace sloc
