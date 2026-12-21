// Copyright 2026 horizain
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

#include "scan_slam/mapper/intensity_loop_index.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace sloc
{

namespace
{

double descNcc(
  const std::array<float, 16> & a,
  const std::array<float, 16> & b,
  bool reverse_a)
{
  double dot = 0.0;
  for (std::size_t i = 0; i < 16u; ++i) {
    const float va = reverse_a ? a[15u - i] : a[i];
    dot += static_cast<double>(va) * static_cast<double>(b[i]);
  }
  return dot / 16.0;
}

bool solveRigid2Point(
  const Vec2 & q1, const Vec2 & q2,
  const Vec2 & t1, const Vec2 & t2,
  Pose2 & T_t_q)
{
  const Vec2 dq = q2 - q1;
  const Vec2 dt = t2 - t1;
  const double lq = dq.norm();
  const double lt = dt.norm();
  if (lq < 1e-4 || lt < 1e-4 || std::abs(lq - lt) > 0.20) {
    return false;
  }
  const double ang_q = std::atan2(dq.y(), dq.x());
  const double ang_t = std::atan2(dt.y(), dt.x());
  const double th = wrap_angle(ang_t - ang_q);
  const double c = std::cos(th);
  const double s = std::sin(th);
  const Vec2 mid_q = 0.5 * (q1 + q2);
  const Vec2 mid_t = 0.5 * (t1 + t2);
  const double tx = mid_t.x() - (c * mid_q.x() - s * mid_q.y());
  const double ty = mid_t.y() - (s * mid_q.x() + c * mid_q.y());
  T_t_q = Pose2(tx, ty, th);
  return std::isfinite(tx) && std::isfinite(ty) && std::isfinite(th);
}

}  // namespace

IntensityLoopIndex::IntensityLoopIndex(IntensityLoopConfig cfg)
: cfg_(cfg)
{
}

IntensitySubmapFeatures IntensityLoopIndex::extract(
  int submap_id, const SubmapGrid & grid, const IntensityLoopConfig & cfg)
{
  IntensitySubmapFeatures out;
  out.submap_id = submap_id;
  const IntensityLayer2D & layer = grid.intensityLayer();
  if (layer.empty()) {
    return out;
  }

  const int w = layer.width();
  const int h = layer.height();
  const double res = layer.resolution();
  const double ox = layer.originX();
  const double oy = layer.originY();

  struct RawCand
  {
    int x;
    int y;
    double gx;
    double gy;
    double mag;
  };
  std::vector<RawCand> cands;

  for (int y = 2; y + 2 < h; ++y) {
    for (int x = 2; x + 2 < w; ++x) {
      double mc = 0.0, sc = 0.0;
      int oc = 0;
      if (!layer.cellStats(x, y, mc, sc, oc) || oc < 1) {
        continue;
      }
      // 在 2 格邻域内用有效强度的局部差分估强度梯度
      double gx = 0.0;
      double gy = 0.0;
      int cnt_x = 0;
      int cnt_y = 0;
      for (int d = 1; d <= 2; ++d) {
        double ml = 0.0, mr = 0.0, sl = 0.0, sr = 0.0;
        int ol = 0, or_ = 0;
        if (layer.cellStats(x - d, y, ml, sl, ol) && layer.cellStats(x + d, y, mr, sr, or_)) {
          gx += (mr - ml) / static_cast<double>(2 * d);
          ++cnt_x;
        }
        if (layer.cellStats(x, y - d, ml, sl, ol) && layer.cellStats(x, y + d, mr, sr, or_)) {
          gy += (mr - ml) / static_cast<double>(2 * d);
          ++cnt_y;
        }
      }
      if (cnt_x == 0 && cnt_y == 0) {
        continue;
      }
      if (cnt_x > 0) {gx /= static_cast<double>(cnt_x);}
      if (cnt_y > 0) {gy /= static_cast<double>(cnt_y);}
      const double mag = std::hypot(gx, gy);
      if (mag < cfg.min_gradient) {
        continue;
      }
      cands.push_back({x, y, gx, gy, mag});
    }
  }

  std::sort(
    cands.begin(), cands.end(),
    [](const RawCand & a, const RawCand & b) {return a.mag > b.mag;});

  // 空间非极大值抑制（0.30 m 间距），避免转折点扎堆在同一面小墙上
  const double nms_r2 = 0.30 * 0.30;
  const int max_kps = std::max(4, cfg.max_features_per_submap);
  out.keypoints.reserve(static_cast<std::size_t>(max_kps));

  for (const auto & c : cands) {
    if (static_cast<int>(out.keypoints.size()) >= max_kps) {
      break;
    }
    const double wx = ox + (static_cast<double>(c.x) + 0.5) * res;
    const double wy = oy + (static_cast<double>(c.y) + 0.5) * res;
    bool too_close = false;
    for (const auto & kp : out.keypoints) {
      const double dx = wx - kp.x;
      const double dy = wy - kp.y;
      if (dx * dx + dy * dy < nms_r2) {
        too_close = true;
        break;
      }
    }
    if (too_close) {
      continue;
    }

    // 沿主梯度方向采样 16 维短纹理序列（[-0.75m, +0.75m]，步长 0.10m）
    const double g_ang = std::atan2(c.gy, c.gx);
    const double cg = std::cos(g_ang);
    const double sg = std::sin(g_ang);
    std::array<double, 16> raw_seq{};
    int valid_cnt = 0;
    double sum = 0.0;
    for (int k = 0; k < 16; ++k) {
      const double off = -0.75 + 0.10 * static_cast<double>(k);
      double mv = 0.0;
      double mw = 0.0;
      if (layer.sampleWorld(wx + off * cg, wy + off * sg, mv, mw)) {
        raw_seq[static_cast<std::size_t>(k)] = mv;
        sum += mv;
        ++valid_cnt;
      } else {
        raw_seq[static_cast<std::size_t>(k)] = -1e9;
      }
    }
    if (valid_cnt < 8) {
      continue;
    }
    const double mean = sum / static_cast<double>(valid_cnt);
    double var = 0.0;
    for (double & v : raw_seq) {
      if (v < -1e8) {v = mean;}
      const double d = v - mean;
      var += d * d;
    }
    const double std_v = std::sqrt(var / 16.0);
    if (std_v < 1e-3) {
      continue;
    }

    IntensityKeypoint kp;
    kp.x = wx;
    kp.y = wy;
    kp.tangent_rad = g_ang;
    kp.strength = c.mag;
    for (std::size_t k = 0; k < 16u; ++k) {
      kp.desc[k] = static_cast<float>((raw_seq[k] - mean) / std_v);
    }
    out.keypoints.push_back(kp);
  }
  return out;
}

void IntensityLoopIndex::addFeatures(IntensitySubmapFeatures feats)
{
  if (feats.submap_id < 0 || feats.keypoints.empty()) {
    return;
  }
  const int id = feats.submap_id;
  submaps_[id] = std::move(feats);
}

void IntensityLoopIndex::addSubmap(int submap_id, const SubmapGrid & grid)
{
  addFeatures(extract(submap_id, grid, cfg_));
}

void IntensityLoopIndex::removeSubmap(int submap_id)
{
  submaps_.erase(submap_id);
}

void IntensityLoopIndex::clear()
{
  submaps_.clear();
}

std::vector<IntensityLoopMatch> IntensityLoopIndex::query(
  const IntensitySubmapFeatures & query_feats,
  int max_submap_id,
  int max_results) const
{
  std::vector<IntensityLoopMatch> out;
  if (query_feats.keypoints.size() < 2u || submaps_.empty() || max_results <= 0) {
    return out;
  }

  // 计算轻量 IDF 权重：抑制在过多历史子图中高度相似的常见重复纹理
  std::vector<double> q_idf(query_feats.keypoints.size(), 1.0);
  const double total_sm = static_cast<double>(std::max<std::size_t>(1u, submaps_.size()));
  for (std::size_t qi = 0; qi < query_feats.keypoints.size(); ++qi) {
    int df = 0;
    for (const auto & kv : submaps_) {
      if (kv.first > max_submap_id) {
        continue;
      }
      bool hit = false;
      for (const auto & tk : kv.second.keypoints) {
        const double sc = std::max(
          descNcc(query_feats.keypoints[qi].desc, tk.desc, false),
          descNcc(query_feats.keypoints[qi].desc, tk.desc, true));
        if (sc >= cfg_.min_desc_ncc) {
          hit = true;
          break;
        }
      }
      if (hit) {++df;}
    }
    q_idf[qi] = std::log((total_sm + 1.0) / (static_cast<double>(df) + 1.0)) + 0.25;
  }

  const double sep2 = cfg_.min_pair_sep_m * cfg_.min_pair_sep_m;
  const double inl2 = cfg_.inlier_dist_m * cfg_.inlier_dist_m;
  const double comp_sep2 = cfg_.competing_sep_m * cfg_.competing_sep_m;

  for (const auto & kv : submaps_) {
    const int target_id = kv.first;
    if (target_id > max_submap_id) {
      continue;
    }
    const auto & tkps = kv.second.keypoints;
    if (tkps.size() < 2u) {
      continue;
    }

    // 为每个查询点找前 2 个最佳描述子对应点（支持正/反序）
    struct Corr
    {
      std::size_t qi;
      std::size_t ti;
      double weight;
    };
    std::vector<Corr> corrs;
    corrs.reserve(query_feats.keypoints.size() * 2u);
    for (std::size_t qi = 0; qi < query_feats.keypoints.size(); ++qi) {
      int best1 = -1;
      int best2 = -1;
      double sc1 = cfg_.min_desc_ncc;
      double sc2 = cfg_.min_desc_ncc;
      for (std::size_t ti = 0; ti < tkps.size(); ++ti) {
        const double sc = std::max(
          descNcc(query_feats.keypoints[qi].desc, tkps[ti].desc, false),
          descNcc(query_feats.keypoints[qi].desc, tkps[ti].desc, true));
        if (sc > sc1) {
          sc2 = sc1;
          best2 = best1;
          sc1 = sc;
          best1 = static_cast<int>(ti);
        } else if (sc > sc2) {
          sc2 = sc;
          best2 = static_cast<int>(ti);
        }
      }
      if (best1 >= 0) {
        corrs.push_back({qi, static_cast<std::size_t>(best1), sc1 * q_idf[qi]});
      }
      if (best2 >= 0) {
        corrs.push_back({qi, static_cast<std::size_t>(best2), sc2 * q_idf[qi]});
      }
    }
    if (corrs.size() < static_cast<std::size_t>(std::max(2, cfg_.min_inliers))) {
      continue;
    }

    // 2-Point SE(2) RANSAC：同时记录主峰与空间分离的最佳竞争峰
    struct Hyp
    {
      Pose2 T;
      int inliers{0};
      double weighted_score{0.0};
    };
    std::vector<Hyp> hyps;
    const std::size_t max_c = std::min<std::size_t>(corrs.size(), 40u);
    for (std::size_t a = 0; a < max_c; ++a) {
      for (std::size_t b = a + 1u; b < max_c; ++b) {
        if (corrs[a].qi == corrs[b].qi || corrs[a].ti == corrs[b].ti) {
          continue;
        }
        const Vec2 q1(query_feats.keypoints[corrs[a].qi].x,
          query_feats.keypoints[corrs[a].qi].y);
        const Vec2 q2(query_feats.keypoints[corrs[b].qi].x,
          query_feats.keypoints[corrs[b].qi].y);
        if ((q2 - q1).squaredNorm() < sep2) {
          continue;
        }
        const Vec2 t1(tkps[corrs[a].ti].x, tkps[corrs[a].ti].y);
        const Vec2 t2(tkps[corrs[b].ti].x, tkps[corrs[b].ti].y);
        Pose2 cand_T;
        if (!solveRigid2Point(q1, q2, t1, t2, cand_T)) {
          continue;
        }
        const double ct = std::cos(cand_T.theta);
        const double st = std::sin(cand_T.theta);
        std::vector<double> best_w_by_qi(query_feats.keypoints.size(), -1.0);
        for (const auto & cr : corrs) {
          const auto & qk = query_feats.keypoints[cr.qi];
          const auto & tk = tkps[cr.ti];
          const double px = cand_T.x + ct * qk.x - st * qk.y;
          const double py = cand_T.y + st * qk.x + ct * qk.y;
          const double dx = px - tk.x;
          const double dy = py - tk.y;
          if (dx * dx + dy * dy <= inl2 && cr.weight > best_w_by_qi[cr.qi]) {
            best_w_by_qi[cr.qi] = cr.weight;
          }
        }
        int inl = 0;
        double wsum = 0.0;
        for (double wq : best_w_by_qi) {
          if (wq >= 0.0) {
            ++inl;
            wsum += wq;
          }
        }
        if (inl >= cfg_.min_inliers) {
          hyps.push_back({cand_T, inl, wsum});
        }
      }
    }

    if (hyps.empty()) {
      continue;
    }
    std::sort(
      hyps.begin(), hyps.end(),
      [](const Hyp & a, const Hyp & b) {
        if (a.inliers != b.inliers) {return a.inliers > b.inliers;}
        return a.weighted_score > b.weighted_score;
      });

    IntensityLoopMatch m;
    m.submap_id = target_id;
    m.inlier_count = hyps[0].inliers;
    m.score = hyps[0].weighted_score;
    m.T_target_query = hyps[0].T;

    // 查找与主峰空间/航向分离的最佳竞争峰（捕获重复走廊/180° 歧义）
    for (std::size_t h = 1u; h < hyps.size(); ++h) {
      const double dx = hyps[h].T.x - hyps[0].T.x;
      const double dy = hyps[h].T.y - hyps[0].T.y;
      const double dth = std::abs(wrap_angle(hyps[h].T.theta - hyps[0].T.theta));
      if (dx * dx + dy * dy >= comp_sep2 || dth >= 0.45) {
        m.has_competing_hint = true;
        m.competing_T_target_query = hyps[h].T;
        m.competing_inlier_count = hyps[h].inliers;
        break;
      }
    }
    out.push_back(m);
  }

  std::sort(
    out.begin(), out.end(),
    [](const IntensityLoopMatch & a, const IntensityLoopMatch & b) {
      if (a.inlier_count != b.inlier_count) {return a.inlier_count > b.inlier_count;}
      return a.score > b.score;
    });
  if (static_cast<int>(out.size()) > max_results) {
    out.resize(static_cast<std::size_t>(max_results));
  }
  return out;
}

}  // namespace sloc
