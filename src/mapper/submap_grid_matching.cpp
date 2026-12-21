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

#include "scan_slam/mapper/submap_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace sloc
{

namespace
{

const std::array<std::uint8_t, 256> & submap_prob_lut()
{
  static const std::array<std::uint8_t, 256> kLut = []() {
      std::array<std::uint8_t, 256> lut{};
      for (int v = 0; v < 255; ++v) {
        lut[static_cast<std::size_t>(v)] = static_cast<std::uint8_t>(v);
      }
      lut[255] = 25u;
      return lut;
    }();
  return kLut;
}

struct SubmapCorrelativeScratch
{
  std::vector<Vec2> ordered_pts;
  std::vector<float> rot_gx_f;
  std::vector<float> rot_gy_f;
  std::vector<int> base_gx;
  std::vector<int> base_gy;
  std::vector<std::int32_t> flat_offs;
};

void prepare_bit_reversed_scan(const std::vector<Vec2> & pts, SubmapCorrelativeScratch & ws)
{
  ws.ordered_pts.clear();
  ws.ordered_pts.reserve(pts.size());
  std::size_t pow2 = 1u;
  int bits = 0;
  while (pow2 < pts.size()) {
    pow2 <<= 1u;
    ++bits;
  }
  for (std::size_t k = 0; k < pow2; ++k) {
    std::size_t rev = 0u;
    std::size_t v = k;
    for (int b = 0; b < bits; ++b) {
      rev = (rev << 1u) | (v & 1u);
      v >>= 1u;
    }
    if (rev < pts.size()) {
      const auto & pt = pts[rev];
      if (std::isfinite(pt.x()) && std::isfinite(pt.y()) &&
        std::abs(pt.x()) <= 1e5 && std::abs(pt.y()) <= 1e5)
      {
        ws.ordered_pts.push_back(pt);
      }
    }
  }
  ws.rot_gx_f.resize(ws.ordered_pts.size());
  ws.rot_gy_f.resize(ws.ordered_pts.size());
  ws.base_gx.resize(ws.ordered_pts.size());
  ws.base_gy.resize(ws.ordered_pts.size());
  ws.flat_offs.resize(ws.ordered_pts.size());
}

Pose2 correlative_window_search_u8(
  const std::uint8_t * p8, int width, int height,
  double origin_x, double origin_y, double inv_res,
  const Pose2 & prior, const Pose2 & center,
  double wlin, double wang, double slin, double sang,
  double pen_w, double opt_wlin, double opt_wang,
  SubmapCorrelativeScratch & ws)
{
  const auto & lut = submap_prob_lut();
  const int n_pts = static_cast<int>(ws.ordered_pts.size());
  const double inv_n255 = 1.0 / (255.0 * static_cast<double>(n_pts));
  const double n255_d = 255.0 * static_cast<double>(n_pts);
  const double inv_wlin2 = 1.0 / std::max(0.01, opt_wlin * opt_wlin);
  const double inv_wang2 = 1.0 / std::max(0.005, opt_wang * opt_wang);

  const int nx = static_cast<int>(std::ceil(wlin / slin));
  const int na = static_cast<int>(std::ceil(wang / sang));
  const double step_g_d = slin * inv_res;
  const int step_g_i = static_cast<int>(std::lround(step_g_d));
  const bool int_step = (step_g_i >= 1) && (std::abs(step_g_d - step_g_i) < 1e-6);
  const float step_g_f = static_cast<float>(step_g_d);

  double best_score = -1.0;
  Pose2 local_best = center;

  auto eval_angle_slice = [&](int ia) {
      const double th = wrap_angle(center.theta + ia * sang);
      const double c = std::cos(th);
      const double s = std::sin(th);
      const double dth_p = wrap_angle(th - prior.theta);
      const double ang_pen = pen_w * (dth_p * dth_p) * inv_wang2;

      int min_gx = std::numeric_limits<int>::max();
      int max_gx = std::numeric_limits<int>::min();
      int min_gy = std::numeric_limits<int>::max();
      int max_gy = std::numeric_limits<int>::min();
      for (int i = 0; i < n_pts; ++i) {
        const auto & pt = ws.ordered_pts[static_cast<std::size_t>(i)];
        const double rx = c * pt.x() - s * pt.y();
        const double ry = s * pt.x() + c * pt.y();
        const double gx_d = (center.x + rx - origin_x) * inv_res;
        const double gy_d = (center.y + ry - origin_y) * inv_res;
        if (int_step) {
          const std::int64_t gx0_64 = static_cast<std::int64_t>(std::floor(gx_d));
          const std::int64_t gy0_64 = static_cast<std::int64_t>(std::floor(gy_d));
          const int gx0 = static_cast<int>(std::clamp<std::int64_t>(gx0_64, -10000000, 10000000));
          const int gy0 = static_cast<int>(std::clamp<std::int64_t>(gy0_64, -10000000, 10000000));
          ws.base_gx[static_cast<std::size_t>(i)] = gx0;
          ws.base_gy[static_cast<std::size_t>(i)] = gy0;
          const std::int64_t off64 =
            static_cast<std::int64_t>(gy0) * static_cast<std::int64_t>(width) +
            static_cast<std::int64_t>(gx0);
          ws.flat_offs[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(
            std::clamp<std::int64_t>(off64, -2000000000LL, 2000000000LL));
          min_gx = std::min(min_gx, gx0);
          max_gx = std::max(max_gx, gx0);
          min_gy = std::min(min_gy, gy0);
          max_gy = std::max(max_gy, gy0);
        } else {
          ws.rot_gx_f[static_cast<std::size_t>(i)] = static_cast<float>(gx_d);
          ws.rot_gy_f[static_cast<std::size_t>(i)] = static_cast<float>(gy_d);
        }
      }

      const std::int32_t * const offs_ptr = ws.flat_offs.data();
      const int * const bgx_ptr = ws.base_gx.data();
      const int * const bgy_ptr = ws.base_gy.data();
      const float * const fgx_ptr = ws.rot_gx_f.data();
      const float * const fgy_ptr = ws.rot_gy_f.data();

      for (int iy = -nx; iy <= nx; ++iy) {
        const double wy_base = center.y + iy * slin;
        const double dy_p = wy_base - prior.y;
        const double dy_pen = pen_w * (dy_p * dy_p) * inv_wlin2 + ang_pen;
        const int dy_g = iy * step_g_i;
        const float dy_f = static_cast<float>(iy) * step_g_f;

        for (int ix = -nx; ix <= nx; ++ix) {
#if defined(__ARM_NEON) || defined(__aarch64__)
          // ARM64 NEON 16 路水平连续扫窗：step_g_i == 1 时同一光束跨 16 个连续 ix 的
          // prob_u8 字节在内存中 100% 连续，单条 vld1q_u8 + vceqq_u8/vbslq_u8 完成无分支查表累加
          if (int_step && step_g_i == 1 && ix + 15 <= nx &&
            min_gx + ix >= 0 && max_gx + ix + 15 < width &&
            min_gy + dy_g >= 0 && max_gy + dy_g < height) {
            std::array<double, 16> dist_pens{};
            double min_pen = std::numeric_limits<double>::infinity();
            for (int k = 0; k < 16; ++k) {
              const double dx_p_k = (center.x + (ix + k) * slin) - prior.x;
              const double dp_k = dy_pen + pen_w * (dx_p_k * dx_p_k) * inv_wlin2;
              dist_pens[static_cast<std::size_t>(k)] = dp_k;
              if (dp_k < min_pen) {
                min_pen = dp_k;
              }
            }
            const double min_req = best_score + min_pen;
            const std::uint32_t strip_min_sum = (min_req > 0.0) ?
              static_cast<std::uint32_t>(std::floor(min_req * n255_d)) : 0u;
            if (strip_min_sum < static_cast<std::uint32_t>(n_pts) * 254u) {
              const std::uint8_t * const base =
                p8 + static_cast<std::ptrdiff_t>(dy_g) * width + ix;
              const uint8x16_t v255 = vdupq_n_u8(255u);
              const uint8x16_t v25 = vdupq_n_u8(25u);
              uint32x4_t s0 = vdupq_n_u32(0u);
              uint32x4_t s1 = vdupq_n_u32(0u);
              uint32x4_t s2 = vdupq_n_u32(0u);
              uint32x4_t s3 = vdupq_n_u32(0u);
              bool strip_pruned = false;
              for (int blk = 0; blk < n_pts; blk += 64) {
                const int blk_end = std::min(n_pts, blk + 64);
                uint16x8_t acc_lo = vdupq_n_u16(0u);
                uint16x8_t acc_hi = vdupq_n_u16(0u);
                for (int i = blk; i < blk_end; ++i) {
                  const uint8x16_t raw = vld1q_u8(base + offs_ptr[i]);
                  const uint8x16_t mapped = vbslq_u8(vceqq_u8(raw, v255), v25, raw);
                  acc_lo = vaddw_u8(acc_lo, vget_low_u8(mapped));
                  acc_hi = vaddw_u8(acc_hi, vget_high_u8(mapped));
                }
                s0 = vaddw_u16(s0, vget_low_u16(acc_lo));
                s1 = vaddw_u16(s1, vget_high_u16(acc_lo));
                s2 = vaddw_u16(s2, vget_low_u16(acc_hi));
                s3 = vaddw_u16(s3, vget_high_u16(acc_hi));
                if (strip_min_sum > 0u && blk_end < n_pts) {
                  const uint32x4_t vmax4 = vmaxq_u32(vmaxq_u32(s0, s1), vmaxq_u32(s2, s3));
#if defined(__aarch64__)
                  const std::uint32_t max_lane = vmaxvq_u32(vmax4);
#else
                  uint32x2_t vmax2 = vmax_u32(vget_low_u32(vmax4), vget_high_u32(vmax4));
                  vmax2 = vpmax_u32(vmax2, vmax2);
                  const std::uint32_t max_lane = vget_lane_u32(vmax2, 0);
#endif
                  if (max_lane + static_cast<std::uint32_t>(n_pts - blk_end) * 254u <=
                    strip_min_sum) {
                    strip_pruned = true;
                    break;
                  }
                }
              }
              if (!strip_pruned) {
                std::array<std::uint32_t, 16> sums{};
                vst1q_u32(sums.data(), s0);
                vst1q_u32(sums.data() + 4, s1);
                vst1q_u32(sums.data() + 8, s2);
                vst1q_u32(sums.data() + 12, s3);
                for (int k = 0; k < 16; ++k) {
                  const double avg_p =
                    static_cast<double>(sums[static_cast<std::size_t>(k)]) * inv_n255 -
                    dist_pens[static_cast<std::size_t>(k)];
                  if (avg_p > best_score) {
                    best_score = avg_p;
                    local_best = Pose2(center.x + (ix + k) * slin, wy_base, th);
                  }
                }
              }
            }
            ix += 15;
            continue;
          }
#endif
          const double wx_base = center.x + ix * slin;
          const double dx_p = wx_base - prior.x;
          const double dist_pen = dy_pen + pen_w * (dx_p * dx_p) * inv_wlin2;

          const double req_score = best_score + dist_pen;
          const std::uint32_t min_sum_u8 = (req_score > 0.0) ?
            static_cast<std::uint32_t>(std::floor(req_score * n255_d)) : 0u;
          if (min_sum_u8 >= static_cast<std::uint32_t>(n_pts) * 254u) {
            continue;
          }

          std::uint32_t sum_u8 = 0u;
          bool pruned = false;
          if (int_step) {
            const int dx_g = ix * step_g_i;
            if (min_gx + dx_g >= 0 && max_gx + dx_g < width &&
              min_gy + dy_g >= 0 && max_gy + dy_g < height)
            {
              const std::uint8_t * const base =
                p8 + static_cast<std::ptrdiff_t>(dy_g) * width + dx_g;
              int i = 0;
              for (; i + 4 <= n_pts; i += 4) {
                sum_u8 += static_cast<std::uint32_t>(lut[base[offs_ptr[i]]]) +
                  static_cast<std::uint32_t>(lut[base[offs_ptr[i + 1]]]) +
                  static_cast<std::uint32_t>(lut[base[offs_ptr[i + 2]]]) +
                  static_cast<std::uint32_t>(lut[base[offs_ptr[i + 3]]]);
                if (((i + 4) & 15) == 0 && min_sum_u8 > 0u) {
                  if (sum_u8 + static_cast<std::uint32_t>(n_pts - (i + 4)) * 254u <= min_sum_u8) {
                    pruned = true;
                    break;
                  }
                }
              }
              if (!pruned) {
                for (; i < n_pts; ++i) {
                  sum_u8 += static_cast<std::uint32_t>(lut[base[offs_ptr[i]]]);
                }
              }
            } else {
              for (int i = 0; i < n_pts; ++i) {
                const int gx = bgx_ptr[i] + dx_g;
                const int gy = bgy_ptr[i] + dy_g;
                if (static_cast<unsigned>(gx) < static_cast<unsigned>(width) &&
                  static_cast<unsigned>(gy) < static_cast<unsigned>(height))
                {
                  sum_u8 += static_cast<std::uint32_t>(
                    lut[p8[static_cast<std::size_t>(gy) * width + gx]]);
                } else {
                  sum_u8 += 25u;
                }
                if (((i + 1) & 15) == 0 && min_sum_u8 > 0u) {
                  if (sum_u8 + static_cast<std::uint32_t>(n_pts - 1 - i) * 254u <= min_sum_u8) {
                    pruned = true;
                    break;
                  }
                }
              }
            }
          } else {
            const float dx_f = static_cast<float>(ix) * step_g_f;
            for (int i = 0; i < n_pts; ++i) {
              const int gx = static_cast<int>(std::floor(fgx_ptr[i] + dx_f));
              const int gy = static_cast<int>(std::floor(fgy_ptr[i] + dy_f));
              if (static_cast<unsigned>(gx) < static_cast<unsigned>(width) &&
                static_cast<unsigned>(gy) < static_cast<unsigned>(height))
              {
                sum_u8 += static_cast<std::uint32_t>(
                  lut[p8[static_cast<std::size_t>(gy) * width + gx]]);
              } else {
                sum_u8 += 25u;
              }
              if (((i + 1) & 15) == 0 && min_sum_u8 > 0u) {
                if (sum_u8 + static_cast<std::uint32_t>(n_pts - 1 - i) * 254u <= min_sum_u8) {
                  pruned = true;
                  break;
                }
              }
            }
          }
          if (pruned) {
            continue;
          }
          const double avg_p = static_cast<double>(sum_u8) * inv_n255 - dist_pen;
          if (avg_p > best_score) {
            best_score = avg_p;
            local_best = Pose2(wx_base, wy_base, th);
          }
        }
      }
    };

  // 先搜中心角 ia=0，再向外对称展开，尽快抬高 best_score 剪枝下界
  eval_angle_slice(0);
  for (int da = 1; da <= na; ++da) {
    eval_angle_slice(da);
    eval_angle_slice(-da);
  }
  return local_best;
}


struct ScanDegeneracyInfo
{
  bool hard_degenerate{false};     // ratio < 0.055: 纯平行墙走廊，完全投影消除纵向回吸
  bool soft_degenerate{false};     // ratio < 0.11: 弱纵向约束，平滑衰减而非硬截断
  double ratio{1.0};               // lmin / lmax of intrinsic scan normal tensor
  double obs_weight{1.0};          // [0, 1] 沿退化主轴保留的 LiDAR 信息权重
  Eigen::Vector2d deg_dir_scan{1.0, 0.0};
};

ScanDegeneracyInfo analyze_scan_1d_degeneracy(const Scan & scan)
{
  ScanDegeneracyInfo info;
  if (scan.points.size() < 16u) {
    return info;
  }
  const std::size_t stride = std::max<std::size_t>(1u, scan.points.size() / 90u);
  Eigen::Matrix2d M_scan = Eigen::Matrix2d::Zero();
  int chord_used = 0;
  for (std::size_t i = 0; i + stride < scan.points.size(); ++i) {
    const Vec2 d = scan.points[i + stride] - scan.points[i];
    const double len = d.norm();
    if (!(len >= 0.08 && len <= 1.20)) {
      continue;
    }
    const Eigen::Vector2d n(-d.y() / len, d.x() / len);
    M_scan.noalias() += n * n.transpose();
    ++chord_used;
  }
  if (chord_used < 12) {
    return info;
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_sc(M_scan);
  if (eig_sc.info() != Eigen::Success) {
    return info;
  }
  const double lmin = std::max(0.0, eig_sc.eigenvalues()(0));
  const double lmax = std::max(1e-6, eig_sc.eigenvalues()(1));
  info.ratio = lmin / lmax;
  info.deg_dir_scan = eig_sc.eigenvectors().col(0).normalized();
  constexpr double kHardThresh = 0.055;
  constexpr double kSoftThresh = 0.110;
  if (info.ratio < kSoftThresh) {
    info.soft_degenerate = true;
    info.hard_degenerate = (info.ratio < kHardThresh);
    if (info.hard_degenerate) {
      info.obs_weight = 0.0;
    } else {
      const double t = (info.ratio - kHardThresh) / (kSoftThresh - kHardThresh);
      info.obs_weight = t * t;  // 平滑 C1 过渡，保留尽头墙/门框弱纵向信号
    }
  }
  return info;
}

Eigen::Vector2d rotate_dir(double theta, const Eigen::Vector2d & v)
{
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  return Eigen::Vector2d(c * v.x() - s * v.y(), s * v.x() + c * v.y());
}

void attenuate_degenerate_direction(
  const Eigen::Vector2d & deg_dir_sm, double obs_weight,
  Eigen::Matrix3d & H, Eigen::Vector3d & b)
{
  const double w = std::clamp(obs_weight, 0.0, 1.0);
  if (w >= 0.999) {
    return;
  }
  const double s = std::sqrt(w);
  Eigen::Vector3d u3(deg_dir_sm.x(), deg_dir_sm.y(), 0.0);
  // 线性变换 S = I - (1 - sqrt(w)) * u u^T 使 u 方向信息权重平滑缩放为 w，正交方向保持 1
  const Eigen::Matrix3d S = Eigen::Matrix3d::Identity() - (1.0 - s) * (u3 * u3.transpose());
  const Eigen::Matrix3d W = Eigen::Matrix3d::Identity() - (1.0 - w) * (u3 * u3.transpose());
  H = S * H * S;
  H = 0.5 * (H + H.transpose());
  b = W * b;
}

}  // namespace

MatchResult SubmapGrid::matchScan(
  const Pose2 & prior, const Scan & scan, const MatchOptions & opt) const
{
  MatchResult res;
  res.pose = prior;
  if (empty() || scan.points.empty()) {
    return res;
  }

  // 先验扫描几何退化检测（法向分布张量）：识别无特征长走廊退化方向，防止粗搜与精修沿墙向后回吸
  const ScanDegeneracyInfo deg_info = analyze_scan_1d_degeneracy(scan);
  const bool scan_1d_degenerate = deg_info.hard_degenerate;
  const Eigen::Vector2d deg_dir_scan = deg_info.deg_dir_scan;

  // Stage 1: 两级由粗到精 Correlative 捕获（uint8 LUT + 位反转重排 + 整数扁平偏移 + 上界早停）
  Pose2 best_pose = prior;
  const double inv_res = 1.0 / cfg_.resolution;
  const double coarse_lin = std::max(cfg_.resolution, opt.step_lin);
  const double coarse_ang = std::max(0.005, opt.step_ang);
  const std::uint8_t * const p8 = prob_u8_.data();
  thread_local SubmapCorrelativeScratch ws;
  prepare_bit_reversed_scan(scan.points, ws);

  best_pose = correlative_window_search_u8(
    p8, width_, height_, origin_x_, origin_y_, inv_res,
    prior, prior, opt.window_lin, opt.window_ang, coarse_lin, coarse_ang,
    2.0e-3, opt.window_lin, opt.window_ang, ws);
  // 细搜轮：在粗最优 ±1 粗步长内以单格分辨率 & 1/3 角步长重扫，避免高分栅格漏掉单格薄墙
  const double fine_lin = std::max(cfg_.resolution * 0.75, coarse_lin * 0.5);
  const double fine_ang = std::max(0.004, coarse_ang / 3.0);
  best_pose = correlative_window_search_u8(
    p8, width_, height_, origin_x_, origin_y_, inv_res,
    prior, best_pose, coarse_lin, coarse_ang, fine_lin, fine_ang,
    2.0e-3, opt.window_lin, opt.window_ang, ws);
  if (scan_1d_degenerate) {
    // 1D 走廊退化下保留横向与航向捕获，消除粗搜沿走廊前沿的纵向回吸偏移
    const Eigen::Vector2d u_sm = rotate_dir(best_pose.theta, deg_dir_scan);
    const Eigen::Vector2d dp(best_pose.x - prior.x, best_pose.y - prior.y);
    const double along = dp.dot(u_sm);
    best_pose.x -= along * u_sm.x();
    best_pose.y -= along * u_sm.y();
  }

  // Stage 2: 连续概率场 Gauss-Newton 精修（残差 r_i = 1 - P(T * p_i)，Huber 鲁棒核）
  auto match_prob_cell = [&](int ix, int iy) -> double {
      if (static_cast<unsigned>(ix) >= static_cast<unsigned>(width_) ||
        static_cast<unsigned>(iy) >= static_cast<unsigned>(height_))
      {
        return 0.10;
      }
      const std::uint8_t v = p8[static_cast<std::size_t>(iy) * width_ + ix];
      return (v == 255u) ? 0.10 : (static_cast<double>(v) * (1.0 / 254.0));
    };
  auto match_prob_world = [&](double wx, double wy, Eigen::Vector2d * grad) -> double {
      const double gx = (wx - origin_x_) * inv_res - 0.5;
      const double gy = (wy - origin_y_) * inv_res - 0.5;
      const int ix = static_cast<int>(std::floor(gx));
      const int iy = static_cast<int>(std::floor(gy));
      const double fx = gx - ix;
      const double fy = gy - iy;
      const double p00 = match_prob_cell(ix, iy);
      const double p10 = match_prob_cell(ix + 1, iy);
      const double p01 = match_prob_cell(ix, iy + 1);
      const double p11 = match_prob_cell(ix + 1, iy + 1);
      if (grad) {
        (*grad) <<
          ((1.0 - fy) * (p10 - p00) + fy * (p11 - p01)) * inv_res,
          ((1.0 - fx) * (p01 - p00) + fx * (p11 - p10)) * inv_res;
      }
      return (1.0 - fx) * (1.0 - fy) * p00 + fx * (1.0 - fy) * p10 +
             (1.0 - fx) * fy * p01 + fx * fy * p11;
    };
  Pose2 cur = best_pose;
  double lambda = 1e-3;
  Eigen::Matrix3d last_H_undamped = Eigen::Matrix3d::Zero();

  const int max_iters = std::max(1, opt.max_iterations);
  const double huber_d = std::max(0.05, opt.huber_delta);
  // 无先验锚定的 matchScan 在弱纵向约束过渡区（soft && !hard，如走廊远处尽头墙）
  // 回退至 prob_u8_ 以避免 TSDF 掠射偏置；纯 1D 硬退化（hard）下纵向已完全投影置零，
  // 保持 TSDF 以获得高精度法向与航向收敛
  const bool try_tsdf =
    cfg_.use_tsdf_matching && hasActiveTsdf() && num_inserts_ >= 1 &&
    (!deg_info.soft_degenerate || deg_info.hard_degenerate);
  bool used_tsdf_gn = false;

  if (try_tsdf) {
    const double tau = static_cast<double>(tsdf_trunc_);
    const double tsdf_huber = std::min(0.05, 0.4 * tau);
    int valid_tsdf_iters = 0;
    for (int iter = 0; iter < max_iters; ++iter) {
      const double c = std::cos(cur.theta);
      const double s = std::sin(cur.theta);
      Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
      Eigen::Vector3d b = Eigen::Vector3d::Zero();
      double cost = 0.0;
      int used_pts = 0;

      for (const auto & pt : scan.points) {
        if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
          continue;
        }
        const double rx = c * pt.x() - s * pt.y();
        const double ry = s * pt.x() + c * pt.y();
        const double wx = cur.x + rx;
        const double wy = cur.y + ry;

        double d = 0.0;
        Eigen::Vector2d grad;
        if (!tsdfAtWorld(wx, wy, d, &grad)) {
          continue;
        }
        if (std::abs(d) >= 0.98 * tau) {
          continue;
        }
        const double ad = std::abs(d);
        double w = (ad <= tsdf_huber) ? 1.0 : (tsdf_huber / ad);
        // 帧级动态点预剔除：初对齐后（iter >= 3）仅对落入极高置信自由区（prob <= 0.12）的大偏离外点降权
        if (iter >= 3 && num_inserts_ >= 8 && ad > 0.10) {
          const int cix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
          const int ciy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
          if (static_cast<unsigned>(cix) < static_cast<unsigned>(width_) &&
            static_cast<unsigned>(ciy) < static_cast<unsigned>(height_))
          {
            const std::uint8_t pv = p8[static_cast<std::size_t>(ciy) * width_ + cix];
            if (pv != 255u && pv <= 31u) {
              w *= 0.25;
            }
          }
        }

        // J = ∂d/∂(x, y, θ) = ∇TSDF · ∂(wx, wy)/∂(x, y, θ)
        Eigen::RowVector3d J;
        J(0) = grad.x();
        J(1) = grad.y();
        J(2) = -grad.x() * ry + grad.y() * rx;

        H.noalias() += w * (J.transpose() * J);
        b.noalias() += w * J.transpose() * d;
        cost += w * d * d;
        ++used_pts;
      }

      if (used_pts < 12) {
        break;
      }
      if (scan_1d_degenerate) {
        attenuate_degenerate_direction(
          rotate_dir(cur.theta, deg_dir_scan), 0.0, H, b);
      }
      used_tsdf_gn = true;
      ++valid_tsdf_iters;
      last_H_undamped = H;

      Eigen::Matrix3d H_damped = H;
      H_damped(0, 0) += lambda * std::max(1.0, H(0, 0));
      H_damped(1, 1) += lambda * std::max(1.0, H(1, 1));
      H_damped(2, 2) += lambda * std::max(1.0, H(2, 2));

      const Eigen::Vector3d dx = H_damped.ldlt().solve(-b);
      if (!dx.allFinite()) {
        break;
      }
      if (std::hypot(dx(0), dx(1)) > 0.25 || std::abs(dx(2)) > 0.25) {
        lambda = std::min(1e4, lambda * 5.0);
        continue;
      }

      const Pose2 cand(cur.x + dx(0), cur.y + dx(1), wrap_angle(cur.theta + dx(2)));
      double cand_cost = 0.0;
      int cand_used = 0;
      const double cc = std::cos(cand.theta);
      const double cs = std::sin(cand.theta);
      for (const auto & pt : scan.points) {
        if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
          continue;
        }
        const double wx = cand.x + cc * pt.x() - cs * pt.y();
        const double wy = cand.y + cs * pt.x() + cc * pt.y();
        double d = 0.0;
        if (!tsdfAtWorld(wx, wy, d, nullptr) || std::abs(d) >= 0.98 * tau) {
          continue;
        }
        const double ad = std::abs(d);
        const double w = (ad <= tsdf_huber) ? 1.0 : (tsdf_huber / ad);
        cand_cost += w * d * d;
        ++cand_used;
      }

      const int min_support = std::max(12, static_cast<int>(0.85 * used_pts));
      if (cand_used >= min_support &&
        (cand_cost / static_cast<double>(cand_used)) <=
        (cost / static_cast<double>(used_pts)) + 1e-9)
      {
        cur = cand;
        lambda = std::max(1e-6, lambda * 0.5);
        if (std::hypot(dx(0), dx(1)) < opt.converg_t && std::abs(dx(2)) < opt.converg_r) {
          break;
        }
      } else {
        lambda = std::min(1e4, lambda * 5.0);
      }
    }
    if (valid_tsdf_iters == 0) {
      used_tsdf_gn = false;
      cur = best_pose;
      lambda = 1e-3;
    }
  }

  if (!used_tsdf_gn) {
    for (int iter = 0; iter < max_iters; ++iter) {
      const double c = std::cos(cur.theta);
      const double s = std::sin(cur.theta);
      Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
      Eigen::Vector3d b = Eigen::Vector3d::Zero();
      double cost = 0.0;

      for (const auto & pt : scan.points) {
        if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
          continue;
        }
        const double rx = c * pt.x() - s * pt.y();
        const double ry = s * pt.x() + c * pt.y();
        const double wx = cur.x + rx;
        const double wy = cur.y + ry;

        Eigen::Vector2d grad;
        const double p = match_prob_world(wx, wy, &grad);
        const double r = 1.0 - p;
        const double ar = std::abs(r);
        const double w = (ar <= huber_d) ? 1.0 : (huber_d / ar);

        // J = ∂r/∂(x, y, θ) = -∇P · ∂(wx, wy)/∂(x, y, θ)
        Eigen::RowVector3d J;
        J(0) = -grad.x();
        J(1) = -grad.y();
        J(2) = -(-grad.x() * ry + grad.y() * rx);

        H.noalias() += w * (J.transpose() * J);
        b.noalias() += w * J.transpose() * r;
        cost += w * r * r;
      }

      if (scan_1d_degenerate) {
        attenuate_degenerate_direction(
          rotate_dir(cur.theta, deg_dir_scan), 0.0, H, b);
      }
      last_H_undamped = H;
      Eigen::Matrix3d H_damped = H;
      H_damped(0, 0) += lambda * std::max(1.0, H(0, 0));
      H_damped(1, 1) += lambda * std::max(1.0, H(1, 1));
      H_damped(2, 2) += lambda * std::max(1.0, H(2, 2));

      const Eigen::Vector3d dx = H_damped.ldlt().solve(-b);
      if (!dx.allFinite()) {
        break;
      }

      const Pose2 cand(cur.x + dx(0), cur.y + dx(1), wrap_angle(cur.theta + dx(2)));
      // 检验步长是否降低目标代价
      double cand_cost = 0.0;
      const double cc = std::cos(cand.theta);
      const double cs = std::sin(cand.theta);
      for (const auto & pt : scan.points) {
        if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
          continue;
        }
        const double wx = cand.x + cc * pt.x() - cs * pt.y();
        const double wy = cand.y + cs * pt.x() + cc * pt.y();
        const double r = 1.0 - match_prob_world(wx, wy, nullptr);
        const double ar = std::abs(r);
        const double w = (ar <= huber_d) ? 1.0 : (huber_d / ar);
        cand_cost += w * r * r;
      }

      if (cand_cost <= cost + 1e-9) {
        cur = cand;
        lambda = std::max(1e-6, lambda * 0.5);
        if (std::hypot(dx(0), dx(1)) < opt.converg_t && std::abs(dx(2)) < opt.converg_r) {
          break;
        }
      } else {
        lambda = std::min(1e4, lambda * 5.0);
      }
    }
  }

  // 评估最终得分、内点率与未阻尼 Hessian 诚实协方差
  double final_score = 0.0;
  int inliers = 0;
  const double c = std::cos(cur.theta);
  const double s = std::sin(cur.theta);
  for (const auto & pt : scan.points) {
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    const double wx = cur.x + c * pt.x() - s * pt.y();
    const double wy = cur.y + s * pt.x() + c * pt.y();
    const double p = probabilityAtWorld(wx, wy, nullptr);
    final_score += p;
    bool hit_inlier = (p >= 0.53);
    if (!hit_inlier) {
      const int nix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
      const int niy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
      for (int dy = -1; dy <= 1 && !hit_inlier; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (probabilityAtCell(nix + dx, niy + dy) >= cfg_.occ_thresh) {
            hit_inlier = true;
            break;
          }
        }
      }
    }
    if (hit_inlier) {
      ++inliers;
    }
  }

  res.pose = cur;
  res.score = final_score / static_cast<double>(scan.points.size());
  res.inlier_ratio = static_cast<double>(inliers) / static_cast<double>(scan.points.size());

  // 将概率场梯度按栅格分辨率归一化至米制尺度（与 FieldGnMatcher SDF 量纲对齐）
  // 并基于未阻尼 Hessian 求诚实各向异性协方差：退化方向方差如实膨胀至 ~12 m^2
  // TSDF 梯度天然满足 ||∇TSDF||≈1（量纲无关分辨率），按 0.25 映射到与概率场一致的米制信息尺度
  const double res_sq = cfg_.resolution * cfg_.resolution;
  const Eigen::Matrix3d H_metric = last_H_undamped * (used_tsdf_gn ? 0.25 : res_sq);

  // 检测 2D 平移几何退化（如无特征长走廊沿轴方向特征值显著弱于法向）
  Eigen::Matrix2d H_xy = H_metric.topLeftCorner(2, 2);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_xy(H_xy);
  bool corridor_degenerate = false;
  Eigen::Vector2d deg_dir(1.0, 0.0);
  if (scan_1d_degenerate) {
    corridor_degenerate = true;
    deg_dir = rotate_dir(cur.theta, deg_dir_scan);
  } else if (eig_xy.info() == Eigen::Success) {
    const double lmin = std::max(0.0, eig_xy.eigenvalues()(0));
    const double lmax = std::max(1e-6, eig_xy.eigenvalues()(1));
    if (lmin / lmax < 0.08) {
      corridor_degenerate = true;
      deg_dir = eig_xy.eigenvectors().col(0);
    }
  }

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(H_metric);
  if (eig.info() == Eigen::Success) {
    const Eigen::Vector3d & vals = eig.eigenvalues();
    const Eigen::Matrix3d & vecs = eig.eigenvectors();
    Eigen::Vector3d inv_vals;
    constexpr double kNoiseScale = 0.02;  // 约 1.5cm 量级物理观测缩放
    for (int k = 0; k < 3; ++k) {
      const double v = std::max(vals(k), 1e-4);
      inv_vals(k) = std::clamp(kNoiseScale / v, 1e-4, 12.0);
    }
    res.covariance = vecs * inv_vals.asDiagonal() * vecs.transpose();
    if (corridor_degenerate) {
      // 沿几何退化主轴显式注入高方差，保证上游各向异性先验融合沿退化轴信任里程计
      Eigen::Vector3d u3(deg_dir.x(), deg_dir.y(), 0.0);
      res.covariance.noalias() += 12.0 * (u3 * u3.transpose());
    }
  } else {
    res.covariance = Eigen::Matrix3d::Identity() * 0.25;
  }
  res.valid = std::isfinite(res.pose.x) && std::isfinite(res.pose.y) &&
    std::isfinite(res.pose.theta) && res.score > 0.25;
  return res;
}


SubmapGrid::IeskfMatchResult SubmapGrid::matchScanIeskf(
  const Pose2 & prior_in_sm,
  const Eigen::Matrix4d & P4_prior_sm,
  const Scan & scan,
  const MatchOptions & opt,
  double tsdf_obs_var) const
{
  IeskfMatchResult out;
  out.posterior_P4 = P4_prior_sm;
  if (empty() || scan.points.empty() || (!hasActiveTsdf() && tsdf_i8_.empty()) ||
    width_ < 2 || height_ < 2) {
    return out;
  }
  // 1D 走廊退化感知：采用连续退化子空间衰减（保留法向+航向 TSDF 精度，沿走廊纵向由先验 P_inv 锚定）
  const ScanDegeneracyInfo deg_info = analyze_scan_1d_degeneracy(scan);
  const bool scan_1d_degenerate = deg_info.hard_degenerate;
  const Eigen::Vector2d deg_dir_scan = deg_info.deg_dir_scan;
  bool hessian_degenerate = false;
  double hessian_obs_weight = 1.0;
  Eigen::Vector2d deg_dir_hessian(1.0, 0.0);

  Eigen::Matrix4d P_sym = 0.5 * (P4_prior_sm + P4_prior_sm.transpose());
  P_sym.diagonal().array() += 1e-9;
  Eigen::LDLT<Eigen::Matrix4d> p_ldlt(P_sym);
  if (p_ldlt.info() != Eigen::Success) {
    return out;
  }
  const Eigen::Matrix4d P_inv = p_ldlt.solve(Eigen::Matrix4d::Identity());
  if (!P_inv.allFinite()) {
    return out;
  }

  const double inv_res = 1.0 / cfg_.resolution;
  const double tau = static_cast<double>(tsdf_trunc_);
  const double tsdf_huber = std::max(0.03, std::min(opt.huber_delta, 0.5 * tau));
  const double inv_obs_var = 1.0 / std::max(1e-4, tsdf_obs_var);
  const int max_iters = std::clamp(opt.max_iterations, 4, 10);
  const std::uint8_t * p8 = prob_u8_.data();
  const bool has_p8 = !prob_u8_.empty();

  Pose2 cur = prior_in_sm;
  double db = 0.0;
  Eigen::Matrix3d last_H_lidar = Eigen::Matrix3d::Zero();
  double last_ravg = 0.0;
  int valid_iters = 0;

#if defined(__aarch64__)
  thread_local std::vector<double> px_buf;
  thread_local std::vector<double> py_buf;
  const std::size_t n_scan = scan.points.size();
  px_buf.resize(n_scan);
  py_buf.resize(n_scan);
  for (std::size_t i = 0; i < n_scan; ++i) {
    px_buf[i] = scan.points[i].x();
    py_buf[i] = scan.points[i].y();
  }
#endif

  for (int iter = 0; iter < max_iters; ++iter) {
    const double c = std::cos(cur.theta);
    const double s = std::sin(cur.theta);
    double h00 = 0.0, h01 = 0.0, h02 = 0.0;
    double h11 = 0.0, h12 = 0.0, h22 = 0.0;
    double b0 = 0.0, b1 = 0.0, b2 = 0.0;
    double r2_sum = 0.0;
    int used_pts = 0;

    auto accum_beam = [&](double rx, double ry, double wx, double wy) {
        if (!std::isfinite(wx) || !std::isfinite(wy)) {
          return;
        }
        double d = 0.0;
        Eigen::Vector2d grad;
        if (!tsdfAtWorld(wx, wy, d, &grad)) {
          return;
        }
        const double ad = std::abs(d);
        if (ad >= 0.98 * tau) {
          return;
        }
        double w = (ad <= tsdf_huber) ? 1.0 : (tsdf_huber / ad);
        if (has_p8) {
          const int cix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
          const int ciy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
          if (static_cast<unsigned>(cix) < static_cast<unsigned>(width_) &&
            static_cast<unsigned>(ciy) < static_cast<unsigned>(height_))
          {
            const std::uint8_t pv = p8[static_cast<std::size_t>(ciy) * width_ + cix];
            if (pv != 255u && pv <= 31u) {
              w *= 0.25;
            }
          }
        }
        const double j0 = grad.x();
        const double j1 = grad.y();
        const double j2 = -j0 * ry + j1 * rx;
        const double wj0 = w * j0;
        const double wj1 = w * j1;
        const double wj2 = w * j2;
        h00 += wj0 * j0;
        h01 += wj0 * j1;
        h02 += wj0 * j2;
        h11 += wj1 * j1;
        h12 += wj1 * j2;
        h22 += wj2 * j2;
        b0 += wj0 * d;
        b1 += wj1 * d;
        b2 += wj2 * d;
        r2_sum += d * d;
        ++used_pts;
      };

#if defined(__aarch64__)
    const float64x2_t vc = vdupq_n_f64(c);
    const float64x2_t vs = vdupq_n_f64(s);
    const float64x2_t vcx = vdupq_n_f64(cur.x);
    const float64x2_t vcy = vdupq_n_f64(cur.y);
    std::size_t i = 0;
    for (; i + 2u <= n_scan; i += 2u) {
      const float64x2_t vpx = vld1q_f64(px_buf.data() + i);
      const float64x2_t vpy = vld1q_f64(py_buf.data() + i);
      const float64x2_t vrx = vsubq_f64(vmulq_f64(vc, vpx), vmulq_f64(vs, vpy));
      const float64x2_t vry = vaddq_f64(vmulq_f64(vs, vpx), vmulq_f64(vc, vpy));
      const float64x2_t vwx = vaddq_f64(vcx, vrx);
      const float64x2_t vwy = vaddq_f64(vcy, vry);
      std::array<double, 2> rx2{}, ry2{}, wx2{}, wy2{};
      vst1q_f64(rx2.data(), vrx);
      vst1q_f64(ry2.data(), vry);
      vst1q_f64(wx2.data(), vwx);
      vst1q_f64(wy2.data(), vwy);
      accum_beam(rx2[0], ry2[0], wx2[0], wy2[0]);
      accum_beam(rx2[1], ry2[1], wx2[1], wy2[1]);
    }
    for (; i < n_scan; ++i) {
      const auto & pt = scan.points[i];
      const double rx = c * pt.x() - s * pt.y();
      const double ry = s * pt.x() + c * pt.y();
      accum_beam(rx, ry, cur.x + rx, cur.y + ry);
    }
#else
    for (const auto & pt : scan.points) {
      const double rx = c * pt.x() - s * pt.y();
      const double ry = s * pt.x() + c * pt.y();
      accum_beam(rx, ry, cur.x + rx, cur.y + ry);
    }
#endif
    Eigen::Matrix3d H_lidar;
    H_lidar << h00, h01, h02,
      h01, h11, h12,
      h02, h12, h22;
    Eigen::Vector3d b_lidar(b0, b1, b2);

    if (used_pts < 12) {
      return out;
    }
    if (iter == 0 && !deg_info.soft_degenerate) {
      const Eigen::Matrix2d H_xy = H_lidar.topLeftCorner<2, 2>();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_h(H_xy);
      if (eig_h.info() == Eigen::Success) {
        const double lmin = std::max(1e-6, eig_h.eigenvalues()(0));
        const double lmax = std::max(1e-6, eig_h.eigenvalues()(1));
        const double r_h = lmin / lmax;
        if (r_h < 0.065) {
          hessian_degenerate = true;
          deg_dir_hessian = eig_h.eigenvectors().col(0).normalized();
          if (r_h <= 0.03) {
            hessian_obs_weight = 0.0;
          } else {
            const double t = (r_h - 0.03) / (0.065 - 0.03);
            hessian_obs_weight = t * t;
          }
        }
      }
    }
    if (deg_info.soft_degenerate) {
      attenuate_degenerate_direction(
        rotate_dir(cur.theta, deg_dir_scan), deg_info.obs_weight, H_lidar, b_lidar);
    } else if (hessian_degenerate) {
      attenuate_degenerate_direction(deg_dir_hessian, hessian_obs_weight, H_lidar, b_lidar);
    }
    ++valid_iters;
    out.iterations = valid_iters;
    last_H_lidar = H_lidar;
    last_ravg = r2_sum / static_cast<double>(used_pts);

    Eigen::Vector4d dx_prior;
    dx_prior << cur.x - prior_in_sm.x,
      cur.y - prior_in_sm.y,
      wrap_angle(cur.theta - prior_in_sm.theta),
      db;

    Eigen::Matrix4d A = P_inv;
    A.topLeftCorner<3, 3>().noalias() += inv_obs_var * H_lidar;
    Eigen::Vector4d rhs = P_inv * dx_prior;
    rhs.head<3>().noalias() += inv_obs_var * b_lidar;

    const Eigen::Vector4d step = A.ldlt().solve(-rhs);
    if (!step.allFinite()) {
      return out;
    }
    // 单步信任域保护：若先验偏离过大导致步长越界，立即交由外层 Correlative 粗搜兜底
    if (std::hypot(step(0), step(1)) > 0.35 || std::abs(step(2)) > 0.30) {
      return out;
    }

    cur.x += step(0);
    cur.y += step(1);
    cur.theta = wrap_angle(cur.theta + step(2));
    db += step(3);

    if (std::hypot(step(0), step(1)) < opt.converg_t && std::abs(step(2)) < opt.converg_r) {
      out.converged = true;
      break;
    }
  }

  if (valid_iters == 0) {
    return out;
  }

  // 评估得分与内点率：在 TSDF 有效截断带内采用与 MapField (sigma=0.20m) 等价的高斯似然，
  // 对齐 FieldGnMatcher 评分尺度，避免贴墙收敛帧被概率均值门槛误拒
  double final_score = 0.0;
  int inliers = 0;
  const double c = std::cos(cur.theta);
  const double s = std::sin(cur.theta);
  constexpr double kInvTwoSigma2 = 1.0 / (2.0 * 0.20 * 0.20);
  for (const auto & pt : scan.points) {
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    const double wx = cur.x + c * pt.x() - s * pt.y();
    const double wy = cur.y + s * pt.x() + c * pt.y();
    const double p = probabilityAtWorld(wx, wy, nullptr);
    double d_tsdf = 0.0;
    double pt_score = p;
    if (tsdfAtWorld(wx, wy, d_tsdf, nullptr) && std::abs(d_tsdf) < 0.98 * tau) {
      const double g = std::exp(-(d_tsdf * d_tsdf) * kInvTwoSigma2);
      pt_score = std::max(p, g);
    }
    final_score += pt_score;
    bool hit_inlier = (p >= 0.53);
    if (!hit_inlier) {
      const int nix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
      const int niy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
      for (int dy = -1; dy <= 1 && !hit_inlier; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (probabilityAtCell(nix + dx, niy + dy) >= cfg_.occ_thresh) {
            hit_inlier = true;
            break;
          }
        }
      }
    }
    if (hit_inlier) {
      ++inliers;
    }
  }

  out.match.pose = cur;
  out.match.score = final_score / static_cast<double>(scan.points.size());
  out.match.inlier_ratio = static_cast<double>(inliers) / static_cast<double>(scan.points.size());
  out.gyro_bias_delta = db;

  const Eigen::Matrix3d H_metric = last_H_lidar * 0.25;
  Eigen::Matrix2d H_xy = H_metric.topLeftCorner(2, 2);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_xy(H_xy);
  bool corridor_degenerate = false;
  Eigen::Vector2d deg_dir(1.0, 0.0);
  if (scan_1d_degenerate) {
    corridor_degenerate = true;
    deg_dir = rotate_dir(cur.theta, deg_dir_scan);
  } else if (hessian_degenerate) {
    corridor_degenerate = true;
    deg_dir = deg_dir_hessian;
  } else if (eig_xy.info() == Eigen::Success) {
    const double lmin = std::max(0.0, eig_xy.eigenvalues()(0));
    const double lmax = std::max(1e-6, eig_xy.eigenvalues()(1));
    if (lmin / lmax < 0.08) {
      corridor_degenerate = true;
      deg_dir = eig_xy.eigenvectors().col(0);
    }
  }

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(H_metric);
  if (eig.info() == Eigen::Success) {
    const Eigen::Vector3d & vals = eig.eigenvalues();
    const Eigen::Matrix3d & vecs = eig.eigenvectors();
    Eigen::Vector3d inv_vals;
    constexpr double kNoiseScale = 0.02;
    for (int k = 0; k < 3; ++k) {
      const double v = std::max(vals(k), 1e-4);
      inv_vals(k) = std::clamp(kNoiseScale / v, 1e-4, 12.0);
    }
    out.match.covariance = vecs * inv_vals.asDiagonal() * vecs.transpose();
    if (corridor_degenerate) {
      Eigen::Vector3d u3(deg_dir.x(), deg_dir.y(), 0.0);
      out.match.covariance.noalias() += 12.0 * (u3 * u3.transpose());
    }
  } else {
    out.match.covariance = Eigen::Matrix3d::Identity() * 0.25;
  }

  // 与 FieldGnMatcher::matchIeskf 同口径：结合 TSDF 量化步长与实际残差方差构造
  // 诚实后验协方差并施加下限，防止单帧过自信导致跨子图边界连续马氏拒帧锁死
  const double quant_step = !hasActiveTsdf() ? (tau / 127.0) : (0.25 * cfg_.resolution);
  const double quant_var = quant_step * quant_step;
  const double eff_obs_var = std::max(
    std::max(1e-4, tsdf_obs_var), 2.0 * std::max(last_ravg, quant_var));
  Eigen::Matrix4d A_cov = P_inv;
  A_cov.topLeftCorner<3, 3>().noalias() += (1.0 / eff_obs_var) * last_H_lidar;
  Eigen::LDLT<Eigen::Matrix4d> a_ldlt(0.5 * (A_cov + A_cov.transpose()));
  if (a_ldlt.info() == Eigen::Success) {
    Eigen::Matrix4d P_post = a_ldlt.solve(Eigen::Matrix4d::Identity());
    if (P_post.allFinite()) {
      P_post = 0.5 * (P_post + P_post.transpose());
      P_post(0, 0) = std::max(P_post(0, 0), 1.0e-3);
      P_post(1, 1) = std::max(P_post(1, 1), 1.0e-3);
      P_post(2, 2) = std::max(P_post(2, 2), 2.0e-4);
      out.posterior_P4 = P_post;
    }
  }

  out.match.valid = std::isfinite(out.match.pose.x) && std::isfinite(out.match.pose.y) &&
    std::isfinite(out.match.pose.theta) && out.match.score > 0.25;
  return out;
}

SubmapGrid::TsdfNormalEquations SubmapGrid::evaluateTsdfNormalEquations(
  const Pose2 & pose_in_sm,
  const Scan & scan,
  double huber_delta,
  int point_subsample,
  bool apply_degeneracy_guard) const
{
  TsdfNormalEquations out;
  if (empty() || scan.points.empty() || (!hasActiveTsdf() && tsdf_i8_.empty()) ||
    width_ < 2 || height_ < 2)
  {
    return out;
  }

  const double inv_res = 1.0 / cfg_.resolution;
  const double tau = static_cast<double>(tsdf_trunc_);
  const double tsdf_huber = std::max(0.03, std::min(huber_delta, 0.5 * tau));
  const std::uint8_t * p8 = prob_u8_.data();
  const bool has_p8 = !prob_u8_.empty();
  const std::size_t step = static_cast<std::size_t>(std::max(1, point_subsample));

  const double c = std::cos(pose_in_sm.theta);
  const double s = std::sin(pose_in_sm.theta);
  double h00 = 0.0, h01 = 0.0, h02 = 0.0;
  double h11 = 0.0, h12 = 0.0, h22 = 0.0;
  double b0 = 0.0, b1 = 0.0, b2 = 0.0;
  double cost = 0.0;
  int used_pts = 0;

  for (std::size_t i = 0; i < scan.points.size(); i += step) {
    const auto & pt = scan.points[i];
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {
      continue;
    }
    const double rx = c * pt.x() - s * pt.y();
    const double ry = s * pt.x() + c * pt.y();
    const double wx = pose_in_sm.x + rx;
    const double wy = pose_in_sm.y + ry;
    double d = 0.0;
    Eigen::Vector2d grad;
    if (!tsdfAtWorld(wx, wy, d, &grad)) {
      continue;
    }
    const double ad = std::abs(d);
    if (ad >= 0.98 * tau) {
      continue;
    }
    double w = (ad <= tsdf_huber) ? 1.0 : (tsdf_huber / ad);
    if (has_p8) {
      const int cix = static_cast<int>(std::floor((wx - origin_x_) * inv_res));
      const int ciy = static_cast<int>(std::floor((wy - origin_y_) * inv_res));
      if (static_cast<unsigned>(cix) < static_cast<unsigned>(width_) &&
        static_cast<unsigned>(ciy) < static_cast<unsigned>(height_))
      {
        const std::uint8_t pv = p8[static_cast<std::size_t>(ciy) * width_ + cix];
        if (pv != 255u && pv <= 31u) {
          w *= 0.25;
        }
      }
    }
    const double j0 = grad.x();
    const double j1 = grad.y();
    const double j2 = -j0 * ry + j1 * rx;
    const double wj0 = w * j0;
    const double wj1 = w * j1;
    const double wj2 = w * j2;
    h00 += wj0 * j0;
    h01 += wj0 * j1;
    h02 += wj0 * j2;
    h11 += wj1 * j1;
    h12 += wj1 * j2;
    h22 += wj2 * j2;
    b0 += wj0 * d;
    b1 += wj1 * d;
    b2 += wj2 * d;
    cost += 0.5 * w * d * d;
    ++used_pts;
  }

  out.used_points = used_pts;
  if (used_pts < 8) {
    return out;
  }
  out.H << h00, h01, h02,
    h01, h11, h12,
    h02, h12, h22;
  out.b = Eigen::Vector3d(b0, b1, b2);
  out.cost = cost;

  if (apply_degeneracy_guard) {
    const ScanDegeneracyInfo deg_info = analyze_scan_1d_degeneracy(scan);
    if (deg_info.soft_degenerate) {
      out.degenerate = true;
      attenuate_degenerate_direction(
        rotate_dir(pose_in_sm.theta, deg_info.deg_dir_scan),
        deg_info.obs_weight, out.H, out.b);
    } else {
      const Eigen::Matrix2d H_xy = out.H.topLeftCorner<2, 2>();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_h(H_xy);
      if (eig_h.info() == Eigen::Success) {
        const double lmin = std::max(1e-6, eig_h.eigenvalues()(0));
        const double lmax = std::max(1e-6, eig_h.eigenvalues()(1));
        const double r_h = lmin / lmax;
        if (r_h < 0.065) {
          out.degenerate = true;
          const Eigen::Vector2d deg_dir = eig_h.eigenvectors().col(0).normalized();
          const double obs_w = (r_h <= 0.03) ? 0.0 :
            (((r_h - 0.03) / (0.065 - 0.03)) * ((r_h - 0.03) / (0.065 - 0.03)));
          attenuate_degenerate_direction(deg_dir, obs_w, out.H, out.b);
        }
      }
    }
  }
  return out;
}

}  // namespace sloc
