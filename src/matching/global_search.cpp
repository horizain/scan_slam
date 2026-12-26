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
// 全局相关性搜索（金字塔 Branch-and-Bound + uint8 LUT + 自适应角步长）
// ============================================================================
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "scan_slam/matching/matchers.hpp"

namespace sloc {

namespace {

inline bool pose_is_finite(const Pose2& p) {
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.theta);
}

inline bool pt_is_finite(const Vec2& pt) {
  return std::isfinite(pt.x()) && std::isfinite(pt.y());
}

void reorder_beams_bit_reversed(std::vector<Vec2>& pts) {
  std::vector<Vec2> reordered;
  reordered.reserve(pts.size());
  std::size_t pow2 = 1;
  int bits = 0;
  while (pow2 < pts.size()) {
    pow2 <<= 1;
    ++bits;
  }
  for (std::size_t k = 0; k < pow2; ++k) {
    std::size_t rev = 0;
    std::size_t v = k;
    for (int b = 0; b < bits; ++b) {
      rev = (rev << 1) | (v & 1u);
      v >>= 1;
    }
    if (rev < pts.size()) {
      reordered.push_back(pts[rev]);
    }
  }
  pts.swap(reordered);
}

double compute_range_p90(const std::vector<Vec2>& valid_pts) {
  std::vector<double> ranges;
  ranges.reserve(valid_pts.size());
  for (const auto& pt : valid_pts) {
    const double r = pt.norm();
    if (r > 1e-3) {
      ranges.push_back(r);
    }
  }
  if (ranges.empty()) {
    return 1.5;
  }
  const std::size_t idx90 = (ranges.size() * 9) / 10;
  std::nth_element(ranges.begin(), ranges.begin() + static_cast<std::ptrdiff_t>(idx90),
                   ranges.end());
  return std::max(1.5, ranges[idx90]);
}

// 计算扫描弦法向 36-bin 方向直方图并与地图墙向直方图做圆周相关，为每个候选航向打分
std::vector<float> compute_angle_orientation_scores(const MapField& field,
                                                    const std::vector<Vec2>& valid_pts, int n_ang,
                                                    double ang_step) {
  std::vector<float> scores(static_cast<std::size_t>(n_ang), 0.0f);
  constexpr int kBins = MapField::kWallOriBins;
  const auto& map_hist = field.wallOrientationHist();
  float map_sum = 0.0f;
  for (float v : map_hist) {
    map_sum += v;
  }
  if (map_sum < 1e-5f || valid_pts.size() < 16u) {
    return scores;
  }

  std::array<float, kBins> scan_hist{};
  const std::size_t stride = std::max<std::size_t>(1u, valid_pts.size() / 90u);
  constexpr double kBinScale = static_cast<double>(kBins) / kPi;
  int used = 0;
  for (std::size_t i = 0; i + stride < valid_pts.size(); ++i) {
    const Vec2 d = valid_pts[i + stride] - valid_pts[i];
    const double len = d.norm();
    if (len < 0.08 || len > 1.20) {
      continue;
    }
    double ang = std::atan2(d.x(), -d.y());
    if (ang < 0.0) {
      ang += kPi;
    }
    int bin = static_cast<int>(std::floor(ang * kBinScale)) % kBins;
    if (bin < 0) {
      bin += kBins;
    }
    scan_hist[static_cast<std::size_t>(bin)] += 1.0f;
    ++used;
  }
  if (used < 12) {
    return scores;
  }
  double norm2 = 0.0;
  for (float v : scan_hist) {
    norm2 += static_cast<double>(v) * static_cast<double>(v);
  }
  if (norm2 < 1e-12) {
    return scores;
  }
  const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm2));
  for (float& v : scan_hist) {
    v *= inv_norm;
  }

  // 圆周相关：扫描旋转 th 后，法向角平移 +th (mod pi)
  for (int a = 0; a < n_ang; ++a) {
    const double th = a * ang_step;
    const int shift = ((static_cast<int>(std::lround(th * kBinScale)) % kBins) + kBins) % kBins;
    float dot = 0.0f;
    for (int b = 0; b < kBins; ++b) {
      dot += scan_hist[static_cast<std::size_t>(b)] *
             map_hist[static_cast<std::size_t>((b + shift) % kBins)];
    }
    scores[static_cast<std::size_t>(a)] = dot;
  }
  return scores;
}

struct BnBNode {
  float bound;
  std::int16_t bx, by, aidx;
  std::uint8_t level;
  bool operator<(const BnBNode& o) const {
    return bound < o.bound;
  }
};

std::vector<int> prioritized_angles(int n_ang, const std::vector<float>& ang_ori_scores) {
  // 按主导墙向相关性降序遍历候选角度：预算吃紧时优先完成墙面法向对齐角度播种，无丢角风险
  std::vector<int> ang_order(static_cast<std::size_t>(n_ang));
  for (int a = 0; a < n_ang; ++a) {
    ang_order[static_cast<std::size_t>(a)] = a;
  }
  if (ang_ori_scores.size() == static_cast<std::size_t>(n_ang)) {
    std::stable_sort(ang_order.begin(), ang_order.end(), [&](int lhs, int rhs) {
      return ang_ori_scores[static_cast<std::size_t>(lhs)] >
             ang_ori_scores[static_cast<std::size_t>(rhs)];
    });
  }
  return ang_order;
}

template <typename AngVec, typename EvalFn, typename ElapsedFn>
std::vector<BnBNode> build_frontier_seeds(const MapField& field, int K, int n_ang, int free_xmin,
                                          int free_xmax, int free_ymin, int free_ymax,
                                          const AngVec& ang,
                                          const std::vector<float>& ang_ori_scores,
                                          EvalFn&& eval_block_bound, double seed_floor,
                                          bool use_time_budget, double max_time_ms,
                                          ElapsedFn&& elapsed_ms, bool& timed_out) {
  // 在判别力更强的 frontier 层（默认 min(K,5)，总播种规模超限自动抬高）直接播种，
  // 跳过顶层粗块大量 1.0 并列上界，并严格受墙钟预算约束防止慢平台播种阶段超时。
  int frontier_lv = std::min(K, 5);
  std::vector<std::pair<int, int>> active_blocks;
  while (true) {
    active_blocks.clear();
    const int G = 1 << frontier_lv;
    const int x0 = static_cast<int>(std::floor(free_xmin / static_cast<double>(G))) * G;
    const int y0 = static_cast<int>(std::floor(free_ymin / static_cast<double>(G))) * G;
    for (int by = y0; by <= free_ymax; by += G) {
      for (int bx = x0; bx <= free_xmax; bx += G) {
        if (field.hasFreeInBlock(bx, by, G)) {
          active_blocks.emplace_back(bx, by);
        }
      }
    }
    const std::size_t total_seeds = static_cast<std::size_t>(n_ang) * active_blocks.size();
    if (frontier_lv >= K || (active_blocks.size() <= 256u && total_seeds <= 32768u)) {
      break;
    }
    ++frontier_lv;
  }

  const auto ang_order = prioritized_angles(n_ang, ang_ori_scores);
  std::vector<BnBNode> seed_buf;
  seed_buf.reserve(static_cast<std::size_t>(n_ang) * active_blocks.size());
  for (int ord = 0; ord < n_ang; ++ord) {
    const int a = ang_order[static_cast<std::size_t>(ord)];
    const auto& A = ang[static_cast<std::size_t>(a)];
    for (const auto& blk : active_blocks) {
      const double sc = eval_block_bound(frontier_lv, blk.first, blk.second, A, seed_floor);
      if (sc > seed_floor) {
        seed_buf.push_back({static_cast<float>(sc), static_cast<std::int16_t>(blk.first),
                            static_cast<std::int16_t>(blk.second), static_cast<std::int16_t>(a),
                            static_cast<std::uint8_t>(frontier_lv)});
      }
    }
    if (use_time_budget && ((ord & 7) == 7) && elapsed_ms() >= 0.65 * max_time_ms) {
      timed_out = true;
      break;
    }
  }

  auto spatial_tie_hash = [](const BnBNode& nd) -> std::uint32_t {
    std::uint32_t h = static_cast<std::uint32_t>(nd.bx) * 73856093u ^
                      static_cast<std::uint32_t>(nd.by) * 19349663u ^
                      static_cast<std::uint32_t>(nd.aidx) * 83492791u;
    h ^= (h >> 16);
    h *= 0x7feb352du;
    h ^= (h >> 15);
    return h;
  };
  // 按上界升序入栈（栈顶最高），并列高分块按空间哈希打散防走廊扎堆
  std::sort(seed_buf.begin(), seed_buf.end(), [&](const BnBNode& a, const BnBNode& b) {
    if (a.bound != b.bound) {
      return a.bound < b.bound;
    }
    return spatial_tie_hash(a) < spatial_tie_hash(b);
  });
  return seed_buf;
}

constexpr double kBnbNmsLinM = 0.50;
constexpr double kBnbNmsAngRad = 0.35;

// 每 8 束一起检查左、右、下、上四个余量。global_correlative 已限制 W、H <= 32767，
// 各 16 位字段的最高位均为 0。相减时，从低到高第一个不足的字段必定置最高位，
// 向高位借位不影响“全部足够”的判定。
inline std::uint64_t bnb_margins(int l, int r, int b, int t) {
  return static_cast<std::uint64_t>(l) | (static_cast<std::uint64_t>(r) << 16) |
         (static_cast<std::uint64_t>(b) << 32) | (static_cast<std::uint64_t>(t) << 48);
}

struct BnbAngleData {
  std::vector<Eigen::Vector2i> cells;
  std::vector<std::int32_t> flat_offs;
  std::vector<std::uint64_t> margins;
  int min_cx{0}, max_cx{0}, min_cy{0}, max_cy{0};
  int dx_min{0}, dx_max{0}, dy_min{0}, dy_max{0};
};

struct BnbHyp {
  double score;
  int dx, dy, aidx;
};

// 内部全命中无分支 uint8 似然累加 + 部分和上界早停（统一 4 路标量展开：
// ARM64 Cortex-A72 实测 NEON 缺乏硬件 gather，手写 8 路打包反而慢 ~1.26%）
inline std::uint32_t eval_u8_inbounds_early_exit(const std::uint8_t* base, const std::int32_t* offs,
                                                 int n, std::uint32_t min_sum_u8) {
  std::uint32_t sum = 0u;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    sum += static_cast<std::uint32_t>(base[offs[i]]) +
           static_cast<std::uint32_t>(base[offs[i + 1]]) +
           static_cast<std::uint32_t>(base[offs[i + 2]]) +
           static_cast<std::uint32_t>(base[offs[i + 3]]);
    if (((i + 4) & 7) == 0 && min_sum_u8 > 0u) {
      if (sum + static_cast<std::uint32_t>(n - (i + 4)) * 255u <= min_sum_u8) {
        return 0u;
      }
    }
  }
  for (; i < n; ++i) {
    sum += static_cast<std::uint32_t>(base[offs[i]]);
  }
  return sum;
}

std::vector<BnbAngleData> build_bnb_angle_tables(const std::vector<Vec2>& sub_pts, int n_ang,
                                                 double ang_step, double resolution, int width,
                                                 int free_xmin, int free_xmax, int free_ymin,
                                                 int free_ymax) {
  std::vector<BnbAngleData> ang(static_cast<std::size_t>(n_ang));
  for (int a = 0; a < n_ang; ++a) {
    const double th = a * ang_step;
    const double cc = std::cos(th), ss = std::sin(th);
    auto& A = ang[static_cast<std::size_t>(a)];
    A.cells.reserve(sub_pts.size());
    A.flat_offs.reserve(sub_pts.size());
    bool first_pt = true;
    for (const auto& pt : sub_pts) {
      const int cx = static_cast<int>(std::lround((cc * pt.x() - ss * pt.y()) / resolution));
      const int cy = static_cast<int>(std::lround((ss * pt.x() + cc * pt.y()) / resolution));
      A.cells.push_back({cx, cy});
      A.flat_offs.push_back(static_cast<std::int32_t>(static_cast<std::int64_t>(cy) * width + cx));
      if (first_pt) {
        A.min_cx = A.max_cx = cx;
        A.min_cy = A.max_cy = cy;
        first_pt = false;
      } else {
        A.min_cx = std::min(A.min_cx, cx);
        A.max_cx = std::max(A.max_cx, cx);
        A.min_cy = std::min(A.min_cy, cy);
        A.max_cy = std::max(A.max_cy, cy);
      }
    }
    // 保留原始位反转顺序及每 8 束的早停位置。整数阈值相等时，改变检查位置
    // 可能影响浮点分数恰好高于 min_bound 的候选。超长束饱和后仍大于最大可用余量。
    A.margins.reserve(A.cells.size() / 8);
    for (std::size_t i = 0; i + 8 <= A.cells.size(); i += 8) {
      int l = 0, r = 0, b = 0, t = 0;
      for (std::size_t j = i; j < i + 8; ++j) {
        const int dx = std::clamp(A.cells[j].x(), -32767, 32767);
        const int dy = std::clamp(A.cells[j].y(), -32767, 32767);
        l = std::max(l, -dx);
        r = std::max(r, dx);
        b = std::max(b, -dy);
        t = std::max(t, dy);
      }
      A.margins.push_back(bnb_margins(l, r, b, t));
    }
    A.dx_min = free_xmin;
    A.dx_max = free_xmax;
    A.dy_min = free_ymin;
    A.dy_max = free_ymax;
  }
  return ang;
}

// 块上界打分：优先走 uint8 量化金字塔 + 内部无分支快路径 + 部分和早停
inline double eval_bnb_block_bound(const MapField& field, int W, int H, int n, double inv_n255,
                                   int level, int bx, int by, const BnbAngleData& A,
                                   double min_bound) {
  const std::uint8_t* plane = field.poolDataU8(level);
  const std::uint32_t min_sum_u8 =
      (min_bound > 0.0)
          ? static_cast<std::uint32_t>(std::floor(min_bound * 255.0 * static_cast<double>(n)))
          : 0u;
  if (plane != nullptr) {
    const int span = 1 << level;
    const std::uint8_t* base = plane + static_cast<std::size_t>(by) * static_cast<std::size_t>(W) +
                               static_cast<std::size_t>(bx);
    const auto* cells_ptr = A.cells.data();
    const auto* offs_ptr = A.flat_offs.data();
    const auto gather8 = [&](int i) {
      return static_cast<std::uint32_t>(base[offs_ptr[i]]) + base[offs_ptr[i + 1]] +
             base[offs_ptr[i + 2]] + base[offs_ptr[i + 3]] + base[offs_ptr[i + 4]] +
             base[offs_ptr[i + 5]] + base[offs_ptr[i + 6]] + base[offs_ptr[i + 7]];
    };
    const auto prunable = [&](std::uint32_t sum, int i) {
      return min_sum_u8 > 0u && sum + static_cast<std::uint32_t>(n - i - 8) * 255u <= min_sum_u8;
    };
    if (A.min_cx >= -bx && A.max_cx < W - bx && A.min_cy >= -by && A.max_cy < H - by) {
      std::uint32_t sum = 0u;
      int i = 0;
      for (; i + 8 <= n; i += 8) {
        sum += gather8(i);
        if (prunable(sum, i)) {
          return 0.0;
        }
      }
      for (; i < n; ++i) {
        sum += base[offs_ptr[i]];
      }
      return static_cast<double>(sum) * inv_n255;
    }
    std::uint32_t sum = 0u;
    constexpr std::uint64_t kSignBits = 0x8000800080008000ULL;
    const auto margins = bnb_margins(bx, W - 1 - bx, by, H - 1 - by);
    const auto add_checked = [&](int i) {
      const auto px = static_cast<std::int64_t>(cells_ptr[i].x()) + bx;
      const auto py = static_cast<std::int64_t>(cells_ptr[i].y()) + by;
      if (static_cast<std::uint64_t>(px) < static_cast<std::uint64_t>(W) &&
          static_cast<std::uint64_t>(py) < static_cast<std::uint64_t>(H)) {
        sum += static_cast<std::uint32_t>(base[offs_ptr[i]]);
      } else if (px < W && px + span > 0 && py < H && py + span > 0) {
        const auto cx = std::max<std::int64_t>(px, 0);
        const auto cy = std::max<std::int64_t>(py, 0);
        sum += static_cast<std::uint32_t>(
            plane[static_cast<std::size_t>(cy) * static_cast<std::size_t>(W) +
                  static_cast<std::size_t>(cx)]);
      }
    };
    int i = 0;
    for (; i + 8 <= n; i += 8) {
      if (((margins - A.margins[static_cast<std::size_t>(i / 8)]) & kSignBits) == 0) {
        sum += gather8(i);
      } else {
        for (int j = i; j < i + 8; ++j) {
          add_checked(j);
        }
      }
      if (prunable(sum, i)) {
        return 0.;
      }
    }
    for (; i < n; ++i) {
      add_checked(i);
    }
    return static_cast<double>(sum) * inv_n255;
  }

  const int span = 1 << level;
  double sc = 0.0;
  for (const auto& c : A.cells) {
    const int px = c.x() + bx;
    const int py = c.y() + by;
    if (px >= W || px + span <= 0 || py >= H || py + span <= 0) {
      continue;
    }
    sc += field.poolScore(level, std::max(px, 0), std::max(py, 0));
  }
  return sc / n;
}

// 维护 top-K 叶节点候选、空间+航向分桶配额 NMS 与剪枝下界 worst_kept
class BnbHypothesisPool {
 public:
  BnbHypothesisPool(int topk, double score_floor, double resolution, double ang_step,
                    double bucket_size_m)
      : topk_(topk),
        score_floor_(score_floor),
        resolution_(resolution),
        ang_step_(ang_step),
        bucket_size_m_(bucket_size_m),
        max_per_bucket_(std::min(topk, 2)),
        worst_kept_(score_floor) {
    hyps_.reserve(static_cast<std::size_t>(topk));
  }

  double worstKept() const {
    return worst_kept_;
  }
  bool empty() const {
    return hyps_.empty();
  }
  std::size_t size() const {
    return hyps_.size();
  }
  std::vector<BnbHyp>& hyps() {
    return hyps_;
  }

  void tryInsertLeaf(double sc, int bx, int by, int aidx) {
    if (sc <= 0.10 || sc <= worst_kept_) {
      return;
    }
    const BnbHyp cand{sc, bx, by, aidx};
    bool merged = false;
    for (auto& h : hyps_) {
      if (sameMode(h, cand)) {
        if (cand.score > h.score) {
          h = cand;
        }
        merged = true;
        break;
      }
    }
    if (!merged) {
      int bucket_cnt = 0;
      int worst_in_bucket = -1;
      for (std::size_t hi = 0; hi < hyps_.size(); ++hi) {
        if (sameBucket(hyps_[hi], cand)) {
          ++bucket_cnt;
          if (worst_in_bucket < 0 ||
              hyps_[hi].score < hyps_[static_cast<std::size_t>(worst_in_bucket)].score) {
            worst_in_bucket = static_cast<int>(hi);
          }
        }
      }
      if (bucket_cnt >= max_per_bucket_ && worst_in_bucket >= 0) {
        auto& wb = hyps_[static_cast<std::size_t>(worst_in_bucket)];
        if (cand.score > wb.score) {
          wb = cand;
        }
      } else if (static_cast<int>(hyps_.size()) < topk_) {
        hyps_.push_back(cand);
      } else {
        auto worst_it =
            std::min_element(hyps_.begin(), hyps_.end(),
                             [](const BnbHyp& a, const BnbHyp& b) { return a.score < b.score; });
        if (cand.score > worst_it->score) {
          *worst_it = cand;
        }
      }
    }
    updateBounds();
  }

 private:
  bool sameMode(const BnbHyp& a, const BnbHyp& b) const {
    const double dist_m = std::hypot((a.dx - b.dx) * resolution_, (a.dy - b.dy) * resolution_);
    const double dang = std::abs(wrap_angle((a.aidx - b.aidx) * ang_step_));
    return dist_m < kBnbNmsLinM && dang < kBnbNmsAngRad;
  }

  bool sameBucket(const BnbHyp& a, const BnbHyp& b) const {
    const double dx_m = std::abs(a.dx - b.dx) * resolution_;
    const double dy_m = std::abs(a.dy - b.dy) * resolution_;
    if (dx_m >= bucket_size_m_ || dy_m >= bucket_size_m_) {
      return false;
    }
    const double dang = std::abs(wrap_angle((a.aidx - b.aidx) * ang_step_));
    constexpr int kAngBuckets = 4;
    return dang < (kPi / kAngBuckets);
  }

  void updateBounds() {
    double w = hyps_.empty() ? 0.0 : hyps_[0].score;
    double b = 0.0;
    for (const auto& h : hyps_) {
      w = std::min(w, h.score);
      b = std::max(b, h.score);
    }
    const double rel_floor = (b > 0.35) ? (b - 0.15) : 0.0;
    if (static_cast<int>(hyps_.size()) < topk_) {
      worst_kept_ = std::max(score_floor_, rel_floor);
    } else {
      worst_kept_ = std::max({score_floor_, w, rel_floor});
    }
  }

  int topk_;
  double score_floor_;
  double resolution_;
  double ang_step_;
  double bucket_size_m_;
  int max_per_bucket_;
  double worst_kept_;
  std::vector<BnbHyp> hyps_;
};

// 每个假设：连续小窗口细修 + GN 亚像素抛光 + 全点集重评分 + 最终 NMS 去重
template <typename ElapsedFn>
void refine_and_dedup_bnb_hypotheses(const MapField& field, const OccupancyGrid& grid,
                                     const Scan& scan, const std::vector<Vec2>& valid_pts,
                                     double ang_step, int topk, bool use_time_budget,
                                     double max_time_ms, ElapsedFn&& elapsed_ms,
                                     std::vector<BnbHyp>& hyps, GlobalResult& out) {
  struct Refined {
    double score;
    Pose2 pose;
  };
  std::vector<Refined> refined;
  refined.reserve(hyps.size());
  // The 25 translations for each heading differ by whole cells. Round
  // interior points once. At half cells, edges and unknown cells preserve
  // the original floating-point lookup (including thin-wall correction).
  struct RotatedPoint {
    double x, y;
    int center;
  };
  const auto* like = field.likeData();
  std::vector<RotatedPoint> rot_pts;
  rot_pts.reserve(valid_pts.size());
  // 按粗分降序排列，确保时间熔断触发时优先精修最高分候选
  std::sort(hyps.begin(), hyps.end(),
            [](const BnbHyp& a, const BnbHyp& b) { return a.score > b.score; });
  const std::size_t min_polish = std::min<std::size_t>(hyps.size(), 6u);
  FieldGnMatcher gn_refiner;
  MatchOptions gn_opt;
  gn_opt.max_iterations = 10;
  const double inv_res = 1.0 / grid.resolution;
  const double n_valid_d = static_cast<double>(valid_pts.size());
  const std::size_t n_valid = valid_pts.size();

  for (std::size_t hi = 0; hi < hyps.size(); ++hi) {
    if (use_time_budget && hi >= 1u && elapsed_ms() >= max_time_ms) {
      out.timed_out = true;
      break;
    }
    if (use_time_budget && hi >= min_polish && elapsed_ms() >= 0.90 * max_time_ms) {
      out.timed_out = true;
      break;
    }
    const auto& hyp = hyps[hi];
    const double th0 = hyp.aidx * ang_step;
    const Eigen::Vector2d w0 = grid.gridToWorld(hyp.dx, hyp.dy);
    double best_sc = -1.0;
    double bx = w0.x(), by = w0.y(), bth = wrap_angle(th0);
    const double g0x = (w0.x() - grid.origin_x) * inv_res - 0.5;
    const double g0y = (w0.y() - grid.origin_y) * inv_res - 0.5;
    for (int dth = -4; dth <= 4; ++dth) {
      const double th = wrap_angle(th0 + dth * ang_step / 8.0);
      const double cc = std::cos(th) * inv_res;
      const double ss = std::sin(th) * inv_res;
      rot_pts.clear();
      for (const auto& pt : valid_pts) {
        const double x = g0x + cc * pt.x() - ss * pt.y();
        const double y = g0y + ss * pt.x() + cc * pt.y();
        int center = -1;
        if (x >= 2 && y >= 2 && x < grid.width - 3 && y < grid.height - 3) {
          const int ix = static_cast<int>(std::lround(x));
          const int iy = static_cast<int>(std::lround(y));
          // Dimensions are bounded by int16_t. This excludes rounding
          // across a half-integer even after adding the largest offset.
          if (std::abs(ix - x) < .5 - 1e-10 && std::abs(iy - y) < .5 - 1e-10) {
            center = iy * grid.width + ix;
          }
        }
        rot_pts.push_back({x, y, center});
      }
      for (int dy = -2; dy <= 2; ++dy) {
        const double dy_d = static_cast<double>(dy);
        for (int dx = -2; dx <= 2; ++dx) {
          const double dx_d = static_cast<double>(dx);
          const double need_sum = best_sc * n_valid_d;
          double sc_sum = 0.0;
          bool pruned = false;
          for (std::size_t pi = 0; pi < n_valid; ++pi) {
            const auto& pt = rot_pts[pi];
            const int cell = pt.center + dy * grid.width + dx;
            if (pt.center >= 0 && grid.cells[cell] >= 0) {
              sc_sum += like[cell];
            } else {
              sc_sum += field.surfaceLikelihoodAtF(pt.x + dx_d, pt.y + dy_d);
            }
            if (((pi + 1u) & 15u) == 0u && best_sc > 0.0 &&
                sc_sum + static_cast<double>(n_valid - 1u - pi) <= need_sum) {
              pruned = true;
              break;
            }
          }
          if (!pruned) {
            const double sc = sc_sum / n_valid_d;
            if (sc > best_sc) {
              best_sc = sc;
              bx = w0.x() + dx_d * grid.resolution;
              by = w0.y() + dy_d * grid.resolution;
              bth = th;
            }
          }
        }
      }
    }
    const MatchResult gn_res = gn_refiner.match(field, {bx, by, bth}, scan, gn_opt);
    if (gn_res.valid && pose_is_finite(gn_res.pose) && std::isfinite(gn_res.score) &&
        gn_res.score + 0.01 >= best_sc) {
      bx = gn_res.pose.x;
      by = gn_res.pose.y;
      bth = wrap_angle(gn_res.pose.theta);
      best_sc = std::max(best_sc, gn_res.score);
    }
    refined.push_back({best_sc, {bx, by, bth}});
  }
  std::sort(refined.begin(), refined.end(),
            [](const Refined& a, const Refined& b) { return a.score > b.score; });

  std::vector<Refined> dedup;
  dedup.reserve(static_cast<std::size_t>(topk));
  for (const auto& r : refined) {
    bool dup = false;
    for (const auto& kept : dedup) {
      const double dist_m = std::hypot(r.pose.x - kept.pose.x, r.pose.y - kept.pose.y);
      const double dang = std::abs(wrap_angle(r.pose.theta - kept.pose.theta));
      if (dist_m < kBnbNmsLinM && dang < kBnbNmsAngRad) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      dedup.push_back(r);
      if (static_cast<int>(dedup.size()) >= topk) {
        break;
      }
    }
  }
  if (dedup.empty()) {
    return;
  }

  out.pose = dedup[0].pose;
  out.score = dedup[0].score;
  for (std::size_t i = 1; i < dedup.size(); ++i) {
    out.alternates.push_back(dedup[i].pose);
  }
  out.valid = out.score > 0.10;
  if (out.valid) {
    out.source = "bnb";
  }
}

}  // namespace

// ============================================================================
// GlobalCorrelative —— 分支定界全局搜索（Cartographer MatchFullSubmap 思路）
//
// · 金字塔层存滑窗最大值 swmax_ → 对偏移块 [b, b+2^lv) 内任意离散位姿
//   提供紧致可采纳上界（越界光束按 0 分处理而非剔除整个位姿）；
// · 优先队列按上界出队，弹出 level-0 节点即精确得分；
// · 固定容量 top-K + 空间/角度 NMS 维护剪枝下界 worst_kept；
// · 末端小窗口细修（±2 格 / ±半角步长），产出交给跟踪匹配器。
// ============================================================================
GlobalResult global_correlative(const MapField& field, const Scan& scan, int beams_subsample,
                                double ang_step, int n_hypotheses, double max_time_ms,
                                double min_score_floor) {
  const auto t_start = std::chrono::steady_clock::now();
  const auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
        .count();
  };
  const bool use_time_budget = std::isfinite(max_time_ms) && max_time_ms > 0.0;

  GlobalResult out;
  if (!field.valid() || scan.points.empty() || !std::isfinite(ang_step) || ang_step <= 0.0) {
    return out;
  }
  const auto* grid = &field.grid();
  const int topk = std::max(1, n_hypotheses);
  const int W = grid->width, H = grid->height;

  // 收集有限点并降采样（B&B 用粗点集，末端重评分用全点集）
  std::vector<Vec2> valid_pts;
  valid_pts.reserve(scan.points.size());
  for (const auto& pt : scan.points) {
    if (pt_is_finite(pt)) {
      valid_pts.push_back(pt);
    }
  }
  if (valid_pts.size() < 5) {
    return out;
  }

  std::vector<Vec2> sub_pts;
  const std::size_t step = static_cast<std::size_t>(std::max(1, beams_subsample));
  for (std::size_t i = 0; i < valid_pts.size(); i += step) {
    sub_pts.push_back(valid_pts[i]);
  }
  const int n = static_cast<int>(sub_pts.size());
  if (n < 5) {
    return out;
  }
  // 低差异位反转重排光束顺序：前 16~32 束即均匀覆盖全视场，错误位姿更快触发精确上界早停
  reorder_beams_bit_reversed(sub_pts);
  const int K = field.poolLevels() - 1;
  if (K < 0) {
    return out;
  }

  int free_xmin = W, free_xmax = -1, free_ymin = H, free_ymax = -1;
  field.freeBounds(free_xmin, free_xmax, free_ymin, free_ymax);
  const std::size_t free_cells = field.freeCells();
  if (free_xmin > free_xmax || free_ymin > free_ymax) {
    return out;
  }

  constexpr int kMaxNodeIndex = std::numeric_limits<std::int16_t>::max();
  if (W > kMaxNodeIndex || H > kMaxNodeIndex) {
    return out;
  }
  const double raw_n_ang = std::ceil(kTwoPi / ang_step);
  if (!std::isfinite(raw_n_ang) || raw_n_ang <= 0.0 ||
      raw_n_ang > static_cast<double>(kMaxNodeIndex)) {
    return out;
  }
  const int n_ang = static_cast<int>(raw_n_ang);

  const std::vector<BnbAngleData> ang = build_bnb_angle_tables(
      sub_pts, n_ang, ang_step, grid->resolution, W, free_xmin, free_xmax, free_ymin, free_ymax);
  const double inv_n255 = 1.0 / (255.0 * static_cast<double>(n));
  auto eval_block_bound = [&](int level, int bx, int by, const BnbAngleData& A, double min_bound) {
    return eval_bnb_block_bound(field, W, H, n, inv_n255, level, bx, by, A, min_bound);
  };

  bool timed_out = false;
  const std::vector<float> ang_ori_scores =
      compute_angle_orientation_scores(field, valid_pts, n_ang, ang_step);
  const double score_floor =
      std::clamp(std::isfinite(min_score_floor) ? min_score_floor : 0.0, 0.0, 0.99);
  const double seed_floor = std::max(0.05, score_floor);
  // 空间+航向分桶配额：单桶硬封顶 2，桶尺度随可通行面积、地图跨度与射程 p90 自适应放大
  const double r_p90 = compute_range_p90(valid_pts);
  const double free_area_m2 = static_cast<double>(free_cells) * grid->resolution * grid->resolution;
  const double free_diag_m =
      std::hypot(static_cast<double>(free_xmax - free_xmin + 1) * grid->resolution,
                 static_cast<double>(free_ymax - free_ymin + 1) * grid->resolution);
  const double denom_slots = static_cast<double>(std::max(4, topk));
  const double area_bucket = 0.6 * std::sqrt(std::max(0.0, free_area_m2) / denom_slots);
  const double span_bucket = 0.75 * free_diag_m / denom_slots;
  const double range_bucket = 0.35 * r_p90;
  const double bucket_size_m =
      std::min(std::clamp(std::max({2.50, area_bucket, span_bucket, range_bucket}), 2.50, 20.0),
               std::max(1.25, 0.08 * free_diag_m));

  BnbHypothesisPool pool(topk, score_floor, grid->resolution, ang_step, bucket_size_m);

  // 单层地图没有可展开的上界块，逐行保留有限个候选，避免创建数千万个根节点。
  if (K == 0) {
    for (int a : prioritized_angles(n_ang, ang_ori_scores)) {
      for (int y = free_ymin; y <= free_ymax; ++y) {
        if (use_time_budget && elapsed_ms() >= 0.75 * max_time_ms) {
          out.timed_out = true;
          break;
        }
        for (int x = free_xmin; x <= free_xmax; ++x) {
          const auto cell = grid->cells[static_cast<std::size_t>(y) * W + x];
          if (cell < 0 || cell > 65 || !field.hasFreeInBlock(x, y, 1)) {
            continue;
          }
          ++out.expanded_nodes;
          const double sc = eval_block_bound(0, x, y, ang[a], std::max(0.10, pool.worstKept()));
          if (sc > 0.10 && sc > pool.worstKept()) {
            pool.tryInsertLeaf(sc, x, y, a);
          }
        }
      }
      if (out.timed_out) {
        break;
      }
    }
    if (!pool.empty() && (!use_time_budget || elapsed_ms() < max_time_ms)) {
      refine_and_dedup_bnb_hypotheses(field, *grid, scan, valid_pts, ang_step, topk,
                                      use_time_budget, max_time_ms, elapsed_ms, pool.hyps(), out);
    }
    out.timed_out = out.timed_out || (use_time_budget && elapsed_ms() >= max_time_ms);
    return out;
  }

  std::vector<BnBNode> stack = build_frontier_seeds(
      field, K, n_ang, free_xmin, free_xmax, free_ymin, free_ymax, ang, ang_ori_scores,
      eval_block_bound, seed_floor, use_time_budget, max_time_ms, elapsed_ms, timed_out);
  if (stack.empty()) {
    out.timed_out = timed_out || (use_time_budget && elapsed_ms() >= max_time_ms);
    return out;
  }

  // 有序深度优先分支定界（零堆开销、强缓存局部性、紧预算下极早直达 L0）
  std::int64_t expanded = 0;
  std::int64_t next_time_check = 2048;
  stack.reserve(stack.size() + 64u);

  while (!stack.empty()) {
    const BnBNode nd = stack.back();
    stack.pop_back();
    if (static_cast<double>(nd.bound) <= pool.worstKept()) {
      continue;
    }
    const auto& A = ang[static_cast<std::size_t>(nd.aidx)];
    if (nd.level == 0) {
      const int bx = nd.bx;
      const int by = nd.by;
      if (bx >= A.dx_min && bx <= A.dx_max && by >= A.dy_min && by <= A.dy_max) {
        const int8_t origin_cell =
            grid->cells[static_cast<std::size_t>(by) * static_cast<std::size_t>(W) +
                        static_cast<std::size_t>(bx)];
        if (origin_cell >= 0 && origin_cell <= 65) {
          pool.tryInsertLeaf(static_cast<double>(nd.bound), bx, by, nd.aidx);
        }
      }
      continue;
    }

    const int child_level = static_cast<int>(nd.level) - 1;
    const int h = 1 << child_level;
    const double min_thr = std::max(child_level == 0 ? 0.10 : 0.05, pool.worstKept());
    if (child_level == 0) {
      for (int dy = 0; dy < 2; ++dy) {
        const int by = static_cast<int>(nd.by) + dy * h;
        if (by > A.dy_max || by + h - 1 < A.dy_min) {
          continue;
        }
        for (int dx = 0; dx < 2; ++dx) {
          const int bx = static_cast<int>(nd.bx) + dx * h;
          if (bx > A.dx_max || bx + h - 1 < A.dx_min) {
            continue;
          }
          const int8_t origin_cell =
              grid->cells[static_cast<std::size_t>(by) * static_cast<std::size_t>(W) +
                          static_cast<std::size_t>(bx)];
          if (origin_cell < 0 || origin_cell > 65) {
            continue;
          }
          const double sc = eval_block_bound(0, bx, by, A, std::max(0.10, pool.worstKept()));
          ++expanded;
          if (sc > 0.10 && sc > pool.worstKept()) {
            pool.tryInsertLeaf(sc, bx, by, nd.aidx);
          }
        }
      }
    } else {
      BnBNode children[4];
      int nc = 0;
      for (int dy = 0; dy < 2; ++dy) {
        const int by = static_cast<int>(nd.by) + dy * h;
        if (by > A.dy_max || by + h - 1 < A.dy_min) {
          continue;
        }
        for (int dx = 0; dx < 2; ++dx) {
          const int bx = static_cast<int>(nd.bx) + dx * h;
          if (bx > A.dx_max || bx + h - 1 < A.dx_min) {
            continue;
          }
          if (!field.hasFreeInBlock(bx, by, h)) {
            continue;
          }
          const double sc = eval_block_bound(child_level, bx, by, A, min_thr);
          ++expanded;
          if (sc > 0.05 && sc > pool.worstKept()) {
            children[nc++] = {static_cast<float>(sc), static_cast<std::int16_t>(bx),
                              static_cast<std::int16_t>(by), nd.aidx,
                              static_cast<std::uint8_t>(child_level)};
          }
        }
      }
      // 4 子块按上界升序入栈，保证栈顶优先展开最高上界子块
      for (int i = 1; i < nc; ++i) {
        const BnBNode key = children[i];
        int j = i - 1;
        while (j >= 0 && children[j].bound > key.bound) {
          children[j + 1] = children[j];
          --j;
        }
        children[j + 1] = key;
      }
      for (int i = 0; i < nc; ++i) {
        stack.push_back(children[i]);
      }
    }

    if (use_time_budget && expanded >= next_time_check) {
      next_time_check = expanded + 2048;
      const double el = elapsed_ms();
      const double refine_reserve_cap_ms = std::max(0.0, 0.25 * max_time_ms);
      const double refine_reserve_ms =
          std::clamp(25.0 * static_cast<double>(pool.size()), std::min(60.0, refine_reserve_cap_ms),
                     refine_reserve_cap_ms);
      const double coarse_limit_ms = std::max(0.0, max_time_ms - refine_reserve_ms);
      if ((!pool.empty() && el >= coarse_limit_ms) || el >= max_time_ms) {
        timed_out = true;
        break;
      }
    }
    if (expanded > 30000000LL) {
      break;
    }
  }
  out.timed_out = timed_out || (use_time_budget && elapsed_ms() >= max_time_ms);
  out.expanded_nodes = expanded;
  if (pool.empty()) {
    return out;
  }

  refine_and_dedup_bnb_hypotheses(field, *grid, scan, valid_pts, ang_step, topk, use_time_budget,
                                  max_time_ms, elapsed_ms, pool.hyps(), out);
  out.timed_out = out.timed_out || (use_time_budget && elapsed_ms() >= max_time_ms);
  return out;
}

double compute_adaptive_ang_step(const MapField& field, const Scan& scan) {
  constexpr double kMinStep = 0.75 * kPi / 180.0;
  constexpr double kMaxStep = 3.0 * kPi / 180.0;
  constexpr double kFallback = 2.0 * kPi / 180.0;
  if (!field.valid() || scan.points.empty()) {
    return kFallback;
  }
  std::vector<double> ranges;
  ranges.reserve(scan.points.size());
  for (const auto& pt : scan.points) {
    if (pt_is_finite(pt)) {
      const double r = pt.norm();
      if (r > 1e-3) {
        ranges.push_back(r);
      }
    }
  }
  if (ranges.empty()) {
    return kFallback;
  }
  const std::size_t idx90 = (ranges.size() * 9) / 10;
  std::nth_element(ranges.begin(), ranges.begin() + static_cast<std::ptrdiff_t>(idx90),
                   ranges.end());
  const double r_p90 = std::max(1.5, ranges[idx90]);
  const double sigma = std::max(field.grid().resolution, field.sigma_m_);
  return std::clamp(0.85 * sigma / r_p90, kMinStep, kMaxStep);
}

MatchResult windowed_correlative_bnb(const MapField& field, const Pose2& prior, const Scan& scan,
                                     const MatchOptions& opt, double min_score_floor,
                                     double max_time_ms, bool* timed_out_out) {
  if (timed_out_out != nullptr) {
    *timed_out_out = false;
  }
  const auto t_start = std::chrono::steady_clock::now();
  const bool use_time_budget = std::isfinite(max_time_ms) && max_time_ms > 0.0;
  auto is_timed_out = [&]() {
    return use_time_budget &&
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
                   .count() >= max_time_ms;
  };
  MatchResult res;
  if (!field.valid() || !pose_is_finite(prior) || scan.points.empty() ||
      !std::isfinite(opt.step_lin) || opt.step_lin <= 0.0 || !std::isfinite(opt.step_ang) ||
      opt.step_ang <= 0.0 || !std::isfinite(opt.window_lin) || opt.window_lin < 0.0 ||
      !std::isfinite(opt.window_ang) || opt.window_ang < 0.0) {
    return res;
  }

  const int K = field.poolLevels() - 1;
  if (K < 0) {
    return res;
  }
  if (K == 0 && !use_time_budget) {
    CorrelativeMatcher fallback;
    return fallback.match(field, prior, scan, opt);
  }

  const auto* grid = &field.grid();
  const int W = grid->width;
  const int H = grid->height;
  constexpr int kMaxNodeIndex = std::numeric_limits<std::int16_t>::max();
  if (W <= 0 || H <= 0 || W > kMaxNodeIndex || H > kMaxNodeIndex) {
    return res;
  }

  std::vector<Vec2> valid_pts;
  valid_pts.reserve(scan.points.size());
  for (const auto& pt : scan.points) {
    if (pt_is_finite(pt)) {
      valid_pts.push_back(pt);
    }
  }
  const int n = static_cast<int>(valid_pts.size());
  if (n < 5) {
    return res;
  }
  reorder_beams_bit_reversed(valid_pts);

  const double inv_res = 1.0 / grid->resolution;
  const int prior_gx = static_cast<int>(std::lround((prior.x - grid->origin_x) * inv_res - 0.5));
  const int prior_gy = static_cast<int>(std::lround((prior.y - grid->origin_y) * inv_res - 0.5));
  const int win_cells = std::max(1, static_cast<int>(std::ceil(opt.window_lin * inv_res)));
  const int xmin = std::max(0, prior_gx - win_cells);
  const int xmax = std::min(W - 1, prior_gx + win_cells);
  const int ymin = std::max(0, prior_gy - win_cells);
  const int ymax = std::min(H - 1, prior_gy + win_cells);
  if (xmin > xmax || ymin > ymax) {
    return res;
  }

  const int n_ang_half = std::max(0, static_cast<int>(std::ceil(opt.window_ang / opt.step_ang)));
  const int n_ang = 2 * n_ang_half + 1;
  if (n_ang > kMaxNodeIndex) {
    return res;
  }

  struct LocalAngData {
    double th{0.0};
    std::vector<Eigen::Vector2i> cells;
    std::vector<std::int32_t> flat_offs;
    int min_cx{0}, max_cx{0}, min_cy{0}, max_cy{0};
  };
  std::vector<LocalAngData> ang(static_cast<std::size_t>(n_ang));
  for (int a = 0; a < n_ang; ++a) {
    if (use_time_budget && ((a & 15) == 15) && is_timed_out()) {
      if (timed_out_out != nullptr) {
        *timed_out_out = true;
      }
      return res;
    }
    const double th = wrap_angle(prior.theta + static_cast<double>(a - n_ang_half) * opt.step_ang);
    const double cc = std::cos(th);
    const double ss = std::sin(th);
    auto& A = ang[static_cast<std::size_t>(a)];
    A.th = th;
    A.cells.reserve(valid_pts.size());
    A.flat_offs.reserve(valid_pts.size());
    bool first_pt = true;
    for (const auto& pt : valid_pts) {
      if (!std::isfinite(pt.x()) || !std::isfinite(pt.y()) ||
          std::abs(pt.x()) > 1e5 || std::abs(pt.y()) > 1e5) {
        continue;
      }
      const std::int64_t cx64 =
          static_cast<std::int64_t>(std::llround((cc * pt.x() - ss * pt.y()) * inv_res));
      const std::int64_t cy64 =
          static_cast<std::int64_t>(std::llround((ss * pt.x() + cc * pt.y()) * inv_res));
      const int cx = static_cast<int>(std::clamp<std::int64_t>(cx64, -10000000, 10000000));
      const int cy = static_cast<int>(std::clamp<std::int64_t>(cy64, -10000000, 10000000));
      const std::int64_t off64 =
          static_cast<std::int64_t>(cy) * static_cast<std::int64_t>(W) +
          static_cast<std::int64_t>(cx);
      A.cells.push_back({cx, cy});
      A.flat_offs.push_back(static_cast<std::int32_t>(
          std::clamp<std::int64_t>(off64, -2000000000LL, 2000000000LL)));
      if (first_pt) {
        A.min_cx = A.max_cx = cx;
        A.min_cy = A.max_cy = cy;
        first_pt = false;
      } else {
        A.min_cx = std::min(A.min_cx, cx);
        A.max_cx = std::max(A.max_cx, cx);
        A.min_cy = std::min(A.min_cy, cy);
        A.max_cy = std::max(A.max_cy, cy);
      }
    }
  }

  const double inv_n255 = 1.0 / (255.0 * static_cast<double>(n));
  auto eval_block = [&](int level, int bx, int by, const LocalAngData& A, double min_bound) {
    const std::uint8_t* plane = field.poolDataU8(level);
    const std::uint32_t min_sum_u8 =
        (min_bound > 0.0)
            ? static_cast<std::uint32_t>(std::floor(min_bound * 255.0 * static_cast<double>(n)))
            : 0u;
    if (plane != nullptr) {
      if (bx + A.min_cx >= 0 && bx + A.max_cx < W && by + A.min_cy >= 0 && by + A.max_cy < H) {
        const std::uint8_t* base = plane +
                                   static_cast<std::size_t>(by) * static_cast<std::size_t>(W) +
                                   static_cast<std::size_t>(bx);
        return static_cast<double>(
                   eval_u8_inbounds_early_exit(base, A.flat_offs.data(), n, min_sum_u8)) *
               inv_n255;
      }
      const int span = 1 << level;
      const std::uint8_t* base = plane +
                                 static_cast<std::size_t>(by) * static_cast<std::size_t>(W) +
                                 static_cast<std::size_t>(bx);
      const auto* cells_ptr = A.cells.data();
      const auto* offs_ptr = A.flat_offs.data();
      std::uint32_t sum = 0u;
      for (int i = 0; i < n; ++i) {
        const int px = cells_ptr[i].x() + bx;
        const int py = cells_ptr[i].y() + by;
        if (static_cast<unsigned>(px) < static_cast<unsigned>(W) &&
            static_cast<unsigned>(py) < static_cast<unsigned>(H)) {
          sum += static_cast<std::uint32_t>(base[offs_ptr[i]]);
        } else if (px < W && px + span > 0 && py < H && py + span > 0) {
          const int cx = std::max(px, 0);
          const int cy = std::max(py, 0);
          sum += static_cast<std::uint32_t>(
              plane[static_cast<std::size_t>(cy) * static_cast<std::size_t>(W) +
                    static_cast<std::size_t>(cx)]);
        }
        if (((i + 1) & 7) == 0 && min_sum_u8 > 0u) {
          if (sum + static_cast<std::uint32_t>(n - 1 - i) * 255u <= min_sum_u8) {
            return 0.0;
          }
        }
      }
      return static_cast<double>(sum) * inv_n255;
    }
    const int span = 1 << level;
    double sc = 0.0;
    for (const auto& c : A.cells) {
      const int px = c.x() + bx;
      const int py = c.y() + by;
      if (px >= W || px + span <= 0 || py >= H || py + span <= 0) {
        continue;
      }
      sc += field.poolScore(level, std::max(px, 0), std::max(py, 0));
    }
    return sc / static_cast<double>(n);
  };

  // 选择适配局部窗口尺度的根金字塔层（通常 2^4 = 16 格 = 0.8 m）
  int root_lv = std::min(K, 1);
  const int target_span = std::min(16, std::max(4, win_cells / 2));
  while (root_lv < K && (1 << root_lv) < target_span) {
    ++root_lv;
  }
  const int root_G = 1 << root_lv;
  const int bx0 = (xmin / root_G) * root_G;
  const int by0 = (ymin / root_G) * root_G;

  const double prior_th = wrap_angle(prior.theta);
  const double prior_sig_lin2 = std::max(0.04, 4.0 * opt.window_lin * opt.window_lin);
  const double prior_sig_ang2 = std::max(0.01, 4.0 * opt.window_ang * opt.window_ang);
  const float* const like_f32 = field.likeData();

  // Level-0 精确浮点似然 + 与 CorrelativeMatcher 一致的弱运动先验破平局（MAP tie-breaker），
  // 防止重复走廊/相似房间内 uint8 量化平顶导致位姿跳向窗口边缘伪峰。
  // 因 prior_pen >= 0，level > 0 的原始 uint8 上界对 (sc - prior_pen) 仍严格可采纳。
  auto eval_leaf_map = [&](int gx, int gy, const LocalAngData& A, double& raw_sc_out) {
    double sc = 0.0;
    if (like_f32 != nullptr) {
      const auto* cells_ptr = A.cells.data();
      const auto* offs_ptr = A.flat_offs.data();
      if (gx + A.min_cx >= 0 && gx + A.max_cx < W && gy + A.min_cy >= 0 && gy + A.max_cy < H) {
        const float* base = like_f32 + static_cast<std::size_t>(gy) * static_cast<std::size_t>(W) +
                            static_cast<std::size_t>(gx);
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
          s += static_cast<double>(base[offs_ptr[i]]);
        }
        sc = s / static_cast<double>(n);
      } else {
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
          const int px = cells_ptr[i].x() + gx;
          const int py = cells_ptr[i].y() + gy;
          if (static_cast<unsigned>(px) < static_cast<unsigned>(W) &&
              static_cast<unsigned>(py) < static_cast<unsigned>(H)) {
            s += static_cast<double>(
                like_f32[static_cast<std::size_t>(py) * static_cast<std::size_t>(W) + px]);
          }
        }
        sc = s / static_cast<double>(n);
      }
    } else {
      sc = eval_block(0, gx, gy, A, 0.0);
    }
    raw_sc_out = sc;
    const Eigen::Vector2d wp = grid->gridToWorld(gx, gy);
    const double dx = wp.x() - prior.x;
    const double dy = wp.y() - prior.y;
    const double dth = wrap_angle(A.th - prior_th);
    const double prior_pen =
        0.002 * ((dx * dx + dy * dy) / prior_sig_lin2 + (dth * dth) / prior_sig_ang2);
    return sc - prior_pen;
  };

  const double floor_score =
      std::clamp(std::isfinite(min_score_floor) ? min_score_floor : 0.0, 0.0, 0.99);
  double best_map_score = floor_score;
  double best_raw_score = floor_score;
  bool found = false;
  int best_bx = prior_gx;
  int best_by = prior_gy;
  int best_a = n_ang_half;

  // 先评估先验格，迅速抬高下界以加速剪枝
  if (prior_gx >= xmin && prior_gx <= xmax && prior_gy >= ymin && prior_gy <= ymax) {
    double raw0 = 0.0;
    const double m0 =
        eval_leaf_map(prior_gx, prior_gy, ang[static_cast<std::size_t>(n_ang_half)], raw0);
    if (raw0 > floor_score && m0 > best_map_score) {
      best_map_score = m0;
      best_raw_score = raw0;
      found = true;
    }
  }

  std::vector<BnBNode> stack;
  stack.reserve(256u);
  bool timed_out = false;
  for (int a = 0; a < n_ang && !timed_out; ++a) {
    if (is_timed_out()) {
      timed_out = true;
      break;
    }
    const auto& A = ang[static_cast<std::size_t>(a)];
    for (int by = by0; by <= ymax; by += root_G) {
      if (is_timed_out()) {
        timed_out = true;
        break;
      }
      for (int bx = bx0; bx <= xmax; bx += root_G) {
        // 单层地图直接累积叶节点，避免无预算穷举回退和全窗口的候选排序。
        if (root_lv == 0) {
          double raw = 0.0;
          const double score = eval_leaf_map(bx, by, A, raw);
          if (score > best_map_score) {
            best_map_score = score;
            best_raw_score = raw;
            best_bx = bx;
            best_by = by;
            best_a = a;
            found = true;
          }
          continue;
        }
        const double ub = eval_block(root_lv, bx, by, A, best_map_score);
        if (ub > best_map_score) {
          stack.push_back({static_cast<float>(ub), static_cast<std::int16_t>(bx),
                           static_cast<std::int16_t>(by), static_cast<std::int16_t>(a),
                           static_cast<std::uint8_t>(root_lv)});
        }
      }
    }
  }
  timed_out = timed_out || is_timed_out();
  if (!timed_out) {
    std::sort(stack.begin(), stack.end());
  }

  std::array<BnBNode, 4> children{};
  std::int64_t expanded = 0;
  while (!timed_out && !stack.empty()) {
    if (use_time_budget && ((expanded & 255) == 0) && is_timed_out()) {
      timed_out = true;
      break;
    }
    ++expanded;
    const BnBNode nd = stack.back();
    stack.pop_back();
    if (static_cast<double>(nd.bound) <= best_map_score) {
      continue;
    }
    if (nd.level == 0u) {
      if (nd.bx >= xmin && nd.bx <= xmax && nd.by >= ymin && nd.by <= ymax) {
        double raw_sc = 0.0;
        const double map_sc =
            eval_leaf_map(nd.bx, nd.by, ang[static_cast<std::size_t>(nd.aidx)], raw_sc);
        if (raw_sc > floor_score && map_sc > best_map_score) {
          best_map_score = map_sc;
          best_raw_score = raw_sc;
          best_bx = nd.bx;
          best_by = nd.by;
          best_a = nd.aidx;
          found = true;
        }
      }
      continue;
    }
    const int child_lv = static_cast<int>(nd.level) - 1;
    const int half = 1 << child_lv;
    const auto& A = ang[static_cast<std::size_t>(nd.aidx)];
    int n_child = 0;
    for (int dy = 0; dy <= half; dy += half) {
      const int cy = static_cast<int>(nd.by) + dy;
      if (cy > ymax || cy + half - 1 < ymin) {
        continue;
      }
      for (int dx = 0; dx <= half; dx += half) {
        const int cx = static_cast<int>(nd.bx) + dx;
        if (cx > xmax || cx + half - 1 < xmin) {
          continue;
        }
        const double ub = eval_block(child_lv, cx, cy, A, best_map_score);
        if (ub > best_map_score) {
          children[static_cast<std::size_t>(n_child++)] = {
              static_cast<float>(ub), static_cast<std::int16_t>(cx), static_cast<std::int16_t>(cy),
              nd.aidx, static_cast<std::uint8_t>(child_lv)};
        }
      }
    }
    for (int i = 1; i < n_child; ++i) {
      const BnBNode key = children[static_cast<std::size_t>(i)];
      int j = i - 1;
      while (j >= 0 && key < children[static_cast<std::size_t>(j)]) {
        children[static_cast<std::size_t>(j + 1)] = children[static_cast<std::size_t>(j)];
        --j;
      }
      children[static_cast<std::size_t>(j + 1)] = key;
    }
    for (int c = 0; c < n_child; ++c) {
      stack.push_back(children[static_cast<std::size_t>(c)]);
    }
  }

  if (timed_out_out != nullptr) {
    *timed_out_out = timed_out || is_timed_out();
  }
  if (!found) {
    return res;
  }
  const Eigen::Vector2d wpos = grid->gridToWorld(best_bx, best_by);
  res.pose = Pose2(wpos.x(), wpos.y(), ang[static_cast<std::size_t>(best_a)].th);
  res.score = best_raw_score;
  res.valid = true;
  return res;
}

namespace {

std::array<float, 25> compute_scan_bev_desc_25(const Scan& scan) {
  std::array<float, 25> desc{};
  desc.fill(0.0f);
  constexpr double kMaxR = 16.0;
  constexpr int kRings = 16;
  constexpr int kSectors = 36;
  std::array<float, kRings> ring_hist{};
  ring_hist.fill(0.0f);
  std::array<float, kSectors> sec_sum{};
  std::array<int, kSectors> sec_cnt{};
  sec_sum.fill(0.0f);
  sec_cnt.fill(0);
  int cnt = 0;
  for (const auto& pt : scan.points) {
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    const double r = std::hypot(pt.x(), pt.y());
    if (r < 0.05 || r >= kMaxR) {
      continue;
    }
    const int rb = std::clamp(static_cast<int>(r), 0, kRings - 1);
    ring_hist[static_cast<std::size_t>(rb)] += 1.0f;
    double ang = std::atan2(pt.y(), pt.x());
    if (ang < 0.0) {
      ang += 2.0 * kPi;
    }
    const int sb = std::clamp(static_cast<int>(ang * (static_cast<double>(kSectors) / (2.0 * kPi))),
                              0, kSectors - 1);
    sec_sum[static_cast<std::size_t>(sb)] += static_cast<float>(r / kMaxR);
    sec_cnt[static_cast<std::size_t>(sb)] += 1;
    ++cnt;
  }
  if (cnt < 12) {
    return desc;
  }
  const float inv_n = 1.0f / static_cast<float>(cnt);
  for (int i = 0; i < kRings; ++i) {
    desc[static_cast<std::size_t>(i)] = ring_hist[static_cast<std::size_t>(i)] * inv_n;
  }
  std::array<double, kSectors> sec_r{};
  for (int m = 0; m < kSectors; ++m) {
    sec_r[static_cast<std::size_t>(m)] =
        (sec_cnt[static_cast<std::size_t>(m)] > 0)
            ? (static_cast<double>(sec_sum[static_cast<std::size_t>(m)]) /
               static_cast<double>(sec_cnt[static_cast<std::size_t>(m)]))
            : 0.0;
  }
  constexpr double kTwoPiOverM = 2.0 * kPi / static_cast<double>(kSectors);
  for (int k = 0; k < 9; ++k) {
    double re = 0.0, im = 0.0;
    for (int m = 0; m < kSectors; ++m) {
      const double phi = kTwoPiOverM * static_cast<double>(k * m);
      re += sec_r[static_cast<std::size_t>(m)] * std::cos(phi);
      im -= sec_r[static_cast<std::size_t>(m)] * std::sin(phi);
    }
    desc[static_cast<std::size_t>(kRings + k)] =
        static_cast<float>(std::hypot(re, im) / static_cast<double>(kSectors));
  }
  double n2 = 0.0;
  for (float v : desc) {
    n2 += static_cast<double>(v) * static_cast<double>(v);
  }
  if (n2 > 1e-12) {
    const float inv = static_cast<float>(1.0 / std::sqrt(n2));
    for (float& v : desc) {
      v *= inv;
    }
  }
  return desc;
}

}  // namespace

bool MapBevIndex::eligible(const Scan& scan, int beams_subsample, int top_k, double max_time_ms) {
  if (top_k <= 0 ||
      (std::isfinite(max_time_ms) && max_time_ms > 0.0 && kBudgetFraction * max_time_ms < 20.0)) {
    return false;
  }
  // 稀疏扫描在局部锚点中可能只有一个高分假峰。保留全图竞争，交给运动消歧。
  const auto step = static_cast<std::size_t>(std::max(1, beams_subsample));
  const auto finite = std::count_if(scan.points.begin(), scan.points.end(), pt_is_finite);
  return static_cast<std::size_t>(finite) / step >= 32u;
}

void MapBevIndex::build(const MapField& field, double anchor_step_m) {
  (void)buildWithin(field, anchor_step_m, 0.0);
}

bool MapBevIndex::buildWithin(const MapField& field, double anchor_step_m, double max_time_ms) {
  const auto start = std::chrono::steady_clock::now();
  const bool limited = std::isfinite(max_time_ms) && max_time_ms > 0.0;
  const auto expired = [&]() {
    return limited &&
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                   .count() >= max_time_ms;
  };
  anchors_.clear();
  if (!field.valid()) {
    return false;
  }
  const auto& grid = field.grid();
  const double res = grid.resolution;
  if (res <= 0.0 || grid.width <= 0 || grid.height <= 0) {
    return false;
  }
  // 收集自由空间锚点，并按 <= 2500 上限自适应步长保证万平米图建索引 < 20 ms
  double step_m = std::max(1.0, anchor_step_m);
  const double area_m2 =
      static_cast<double>(grid.width) * static_cast<double>(grid.height) * res * res;
  if (area_m2 / (step_m * step_m) > 2500.0) {
    step_m = std::sqrt(area_m2 / 2500.0);
  }
  const int step_c = std::max(1, static_cast<int>(std::lround(step_m / res)));

  // 预提取占据点（按 ~15 cm 降采样）以在局部 16 m 邻域内做快速 36 扇区射线可见模拟
  const int occ_stride = std::max(1, static_cast<int>(std::lround(0.15 / res)));
  constexpr double kMaxR = 16.0;
  constexpr int kRings = 16;
  constexpr int kSectors = 36;
  constexpr double kTwoPiOverM = 2.0 * kPi / static_cast<double>(kSectors);

  for (int cy = step_c / 2; cy < grid.height; cy += step_c) {
    for (int cx = step_c / 2; cx < grid.width; cx += step_c) {
      if (expired()) {
        anchors_.clear();
        return false;
      }
      if (grid.cells[static_cast<std::size_t>(cy) * grid.width + cx] != 0) {
        continue;
      }
      const Vec2 center = grid.gridToWorld(cx, cy);
      // 沿 36 个方位做虚拟短距射线步进，保证与真实 2D 激光首命中分布一致
      std::array<float, kRings> ring_hist{};
      ring_hist.fill(0.0f);
      std::array<double, kSectors> sec_r{};
      sec_r.fill(0.0);
      int hit_cnt = 0;
      const double ray_step = std::max(res, 0.10);
      for (int m = 0; m < kSectors; ++m) {
        const double ang = kTwoPiOverM * static_cast<double>(m);
        const double ca = std::cos(ang);
        const double sa = std::sin(ang);
        for (double r = 0.20; r < kMaxR; r += ray_step) {
          const int gx = static_cast<int>(std::floor((center.x() + ca * r - grid.origin_x) / res));
          const int gy = static_cast<int>(std::floor((center.y() + sa * r - grid.origin_y) / res));
          if (static_cast<unsigned>(gx) >= static_cast<unsigned>(grid.width) ||
              static_cast<unsigned>(gy) >= static_cast<unsigned>(grid.height)) {
            break;
          }
          const std::int8_t v = grid.cells[static_cast<std::size_t>(gy) * grid.width + gx];
          if (v >= 50) {
            const int rb = std::clamp(static_cast<int>(r), 0, kRings - 1);
            ring_hist[static_cast<std::size_t>(rb)] += 1.0f;
            sec_r[static_cast<std::size_t>(m)] = r / kMaxR;
            ++hit_cnt;
            break;
          }
        }
      }
      (void)occ_stride;
      if (hit_cnt < 10) {
        continue;
      }
      std::array<float, 25> desc{};
      const float inv_n = 1.0f / static_cast<float>(hit_cnt);
      for (int i = 0; i < kRings; ++i) {
        desc[static_cast<std::size_t>(i)] = ring_hist[static_cast<std::size_t>(i)] * inv_n;
      }
      for (int k = 0; k < 9; ++k) {
        double re = 0.0, im = 0.0;
        for (int m = 0; m < kSectors; ++m) {
          const double phi = kTwoPiOverM * static_cast<double>(k * m);
          re += sec_r[static_cast<std::size_t>(m)] * std::cos(phi);
          im -= sec_r[static_cast<std::size_t>(m)] * std::sin(phi);
        }
        desc[static_cast<std::size_t>(kRings + k)] =
            static_cast<float>(std::hypot(re, im) / static_cast<double>(kSectors));
      }
      double n2 = 0.0;
      for (float v : desc) {
        n2 += static_cast<double>(v) * static_cast<double>(v);
      }
      if (n2 > 1e-12) {
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (float& v : desc) {
          v *= inv;
        }
      }
      anchors_.push_back({center, desc});
    }
  }
  if (expired()) {
    anchors_.clear();
    return false;
  }
  return true;
}

std::vector<Vec2> MapBevIndex::queryTopK(const Scan& scan, int top_k, double min_sep_m) const {
  std::vector<Vec2> out;
  if (anchors_.empty() || top_k <= 0) {
    return out;
  }
  const auto q = compute_scan_bev_desc_25(scan);
  double qn2 = 0.0;
  for (float v : q) {
    qn2 += static_cast<double>(v) * static_cast<double>(v);
  }
  if (qn2 < 1e-9) {
    return out;
  }
  struct Scored {
    double sim;
    std::size_t idx;
  };
  std::vector<Scored> scored;
  scored.reserve(anchors_.size());
  for (std::size_t i = 0; i < anchors_.size(); ++i) {
    double dot = 0.0;
    for (int k = 0; k < 25; ++k) {
      dot += static_cast<double>(q[static_cast<std::size_t>(k)]) *
             static_cast<double>(anchors_[i].desc[static_cast<std::size_t>(k)]);
    }
    scored.push_back({dot, i});
  }
  std::sort(scored.begin(), scored.end(),
            [](const Scored& a, const Scored& b) { return a.sim > b.sim; });
  const double sep2 = min_sep_m * min_sep_m;
  for (const auto& sc : scored) {
    const Vec2& pos = anchors_[sc.idx].pos;
    bool far_enough = true;
    for (const auto& prev : out) {
      if ((pos - prev).squaredNorm() < sep2) {
        far_enough = false;
        break;
      }
    }
    if (far_enough) {
      out.push_back(pos);
      if (static_cast<int>(out.size()) >= top_k) {
        break;
      }
    }
  }
  return out;
}

GlobalResult global_relocalize_bev_first(const MapField& field, const MapBevIndex& bev_index,
                                         const Scan& scan, int beams_subsample, double ang_step,
                                         int n_hypotheses, double max_time_ms, int bev_top_k,
                                         double bev_min_accept_score) {
  const auto t0 = std::chrono::steady_clock::now();
  const bool has_time_budget = std::isfinite(max_time_ms) && max_time_ms > 0.0;
  const auto elapsed = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  const double bev_limit = MapBevIndex::kBudgetFraction * max_time_ms;
  const auto bev_expired = [&]() { return has_time_budget && elapsed() >= bev_limit; };
  if (!bev_index.empty() && field.valid() &&
      MapBevIndex::eligible(scan, beams_subsample, bev_top_k, max_time_ms)) {
    const auto anchors = bev_index.queryTopK(scan, bev_top_k, 2.5);
    if (!anchors.empty()) {
      MatchOptions wopt;
      wopt.window_lin = 1.6;
      wopt.window_ang = kPi;
      wopt.step_ang = std::max(0.03, ang_step);
      wopt.smooth_wall_back_unknown = true;
      FieldGnMatcher gn;
      MatchOptions gn_opt;
      gn_opt.max_iterations = 15;
      gn_opt.smooth_wall_back_unknown = true;

      struct BevCand {
        Pose2 pose{};
        double score{0.0};
        double inlier{0.0};
        double wall_vis{0.0};
      };
      // 先过滤非有限点再按步长抽样，避免含 NaN/Inf 的扫描或稀疏走廊扫描被过度降采样
      Scan coarse_scan;
      const std::size_t step = static_cast<std::size_t>(std::max(1, beams_subsample));
      coarse_scan.points.reserve((scan.points.size() + step - 1u) / step);
      std::size_t finite = 0;
      for (const auto& pt : scan.points) {
        if (pt_is_finite(pt) && finite++ % step == 0u) {
          coarse_scan.points.push_back(pt);
        }
      }

      std::vector<BevCand> cands;
      cands.reserve(anchors.size());
      // 保留 0.22 的离散粗搜到 GN 精修与次优峰裕度，防止竞争峰被过早剪枝破坏唯一峰校验
      const double score_floor =
          (bev_min_accept_score > 0.0) ? std::clamp(bev_min_accept_score - 0.22, 0.0, 0.60) : 0.0;
      bool bev_truncated = false;
      for (std::size_t ai = 0; ai < anchors.size(); ++ai) {
        const Vec2& anc = anchors[ai];
        double per_anchor_ms = 0.0;
        if (has_time_budget) {
          const double bev_rem_ms = bev_limit - elapsed();
          if (bev_rem_ms < 2.0) {
            bev_truncated = true;
            break;
          }
          const double rem_anchors = static_cast<double>(anchors.size() - ai);
          per_anchor_ms = std::min(bev_rem_ms, std::max(5.0, bev_rem_ms / rem_anchors));
        }
        bool anchor_timed_out = false;
        const MatchResult cand =
            windowed_correlative_bnb(field, Pose2(anc.x(), anc.y(), 0.0), coarse_scan, wopt,
                                     score_floor, per_anchor_ms, &anchor_timed_out);
        if (anchor_timed_out || bev_expired()) {
          bev_truncated = true;
          break;
        }
        if (!cand.valid) {
          continue;
        }
        const MatchResult refined = gn.match(field, cand.pose, scan, gn_opt);
        if (bev_expired()) {
          bev_truncated = true;
          break;
        }
        const Pose2 best_p = refined.valid ? refined.pose : cand.pose;
        const double best_s = refined.valid ? refined.score : cand.score;
        const double best_inl = refined.valid ? refined.inlier_ratio : cand.inlier_ratio;
        const double wvis =
            evaluate_beam_physics(field, best_p, scan, gn_opt.inlier_gate, true).wall_visibility;
        cands.push_back({best_p, best_s, best_inl, wvis});
      }
      if (!bev_truncated && !cands.empty() && !bev_expired()) {
        std::sort(cands.begin(), cands.end(),
                  [](const BevCand& a, const BevCand& b) { return a.score > b.score; });
        const BevCand& top = cands.front();

        // 防对称走廊/房间 180° 翻转与多峰过早短路：
        // 要求主峰通过射线可见性与内点率硬门，且相对所有空间分离次优峰与 180° 翻转孪生峰
        // 均具备 >= 0.04 的唯一峰裕度，否则回退全图 B&B 保留全部竞争假设交由运动消歧。
        double runner_up_score = -1.0;
        for (std::size_t i = 1u; i < cands.size(); ++i) {
          const double dp = std::hypot(cands[i].pose.x - top.pose.x, cands[i].pose.y - top.pose.y);
          const double da = std::abs(wrap_angle(cands[i].pose.theta - top.pose.theta));
          if (dp > 0.50 || da > 0.35) {
            runner_up_score = std::max(runner_up_score, cands[i].score);
          }
        }
        const Pose2 flip_seed(top.pose.x, top.pose.y, wrap_angle(top.pose.theta + kPi));
        const MatchResult flip_mr = gn.match(field, flip_seed, scan, gn_opt);
        if (flip_mr.valid && !bev_expired()) {
          const double flip_vis =
              evaluate_beam_physics(field, flip_mr.pose, scan, gn_opt.inlier_gate, true)
                  .wall_visibility;
          if (flip_vis >= 0.68) {
            runner_up_score = std::max(runner_up_score, flip_mr.score);
          }
        }
        const bool unique_peak = (runner_up_score < 0.0) || ((top.score - runner_up_score) >= 0.04);
        const bool physics_ok = (top.wall_vis >= 0.72) && (top.inlier >= 0.62);

        if (top.score >= bev_min_accept_score && physics_ok && unique_peak && !bev_expired()) {
          // 局部锚点缺席的峰无法参与上面的比较。用剩余预算在全图搜索竞争峰，
          // 只有全图首选与锚点同属一个模式时才采用 BEV 精修位姿。保留异地假设供运动消歧。
          const double left = has_time_budget ? max_time_ms - elapsed() : 0.0;
          GlobalResult checked;
          if (!has_time_budget || left > 0.0) {
            checked = global_correlative(field, scan, beams_subsample, ang_step, n_hypotheses, left,
                                         score_floor);
          }
          if (checked.timed_out || (has_time_budget && elapsed() >= max_time_ms)) {
            checked.valid = false;
            checked.timed_out = true;
            return checked;
          }
          if (checked.valid &&
              std::hypot(checked.pose.x - top.pose.x, checked.pose.y - top.pose.y) < kBnbNmsLinM &&
              std::abs(wrap_angle(checked.pose.theta - top.pose.theta)) < kBnbNmsAngRad) {
            checked.pose = top.pose;
            checked.score = top.score;
            checked.source = "map_bev";
          }
          return checked;
        }
      }
    }
  }

  // BEV 快速召回未达到高置信度门槛时，用剩余墙钟预算无缝回退全图 B&B
  const double remaining = has_time_budget ? max_time_ms - elapsed() : 0.0;
  GlobalResult result;
  if (!has_time_budget || remaining > 0.0) {
    result = global_correlative(field, scan, beams_subsample, ang_step, n_hypotheses, remaining);
  }
  if (has_time_budget && elapsed() >= max_time_ms) {
    result.timed_out = true;
  }
  return result;
}

}  // namespace sloc
