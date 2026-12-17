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

#pragma once
// ============================================================================
// SE(2) 位姿代数与扫描数据结构 —— 全库的公共底座
// ============================================================================
#include <numbers>

// C++ standard headers
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <vector>

#include "Eigen/Dense"

namespace sloc {

inline constexpr double kPi = std::numbers::pi;
inline constexpr double kTwoPi = 2.0 * kPi;

// O(1) 安全角度归一化至 (-kPi, kPi]；非有限输入（±inf / NaN）返回 0.0
inline double wrap_angle(double a) {
  if (!std::isfinite(a)) {
    return 0.0;
  }
  double r = std::remainder(a, kTwoPi);
  if (r <= -kPi) {
    r += kTwoPi;
  } else if (r > kPi) {
    r -= kTwoPi;
  }
  return r;
}

// ---------- SE(2) ----------
struct Pose2 {
  double x{0.0}, y{0.0}, theta{0.0};

  Pose2() = default;
  Pose2(double x_, double y_, double th_) : x(x_), y(y_), theta(th_) {}

  Pose2 operator*(const Pose2& o) const  // 本系位姿 o 复合到本位姿
  {
    const double c = std::cos(theta), s = std::sin(theta);
    return {x + c * o.x - s * o.y, y + s * o.x + c * o.y, wrap_angle(theta + o.theta)};
  }
  Pose2 inverse() const {
    const double c = std::cos(theta), s = std::sin(theta);
    return {-(c * x + s * y), -(-s * x + c * y), wrap_angle(-theta)};
  }
  Eigen::Vector2d trans() const {
    return {x, y};
  }
};

using Vec2 = Eigen::Vector2d;

// ---------- 扫描 ----------
struct Scan {
  std::vector<Vec2> points;
  // 可选逐束传感器原点（base_link 系）：空表示单雷达默认原点 (0,0)，零额外开销；
  // 多雷达场景下与 points 等长，供 beam_physics 按真实雷达位置做射线追踪防穿墙误拒。
  std::vector<Vec2> origins;  // 传感器系直角坐标点
  // 可选逐束反射强度与多雷达来源 ID（空表示无强度/单雷达，零额外开销）
  std::vector<float> intensities;
  std::vector<std::uint8_t> sensor_ids;

  bool hasIntensities() const {
    return !intensities.empty() && intensities.size() == points.size();
  }
};

// 传感器系点云 → 世界系（缓冲复用重载，避免热循环重复分配）
template <typename It>
inline void transform_scan(const Pose2& pose, It begin, It end, std::vector<Vec2>& out) {
  out.clear();
  if constexpr (std::random_access_iterator<It>) {
    out.reserve(static_cast<std::size_t>(std::distance(begin, end)));
  }
  const double c = std::cos(pose.theta), s = std::sin(pose.theta);
  for (It it = begin; it != end; ++it) {
    const double px = it->x(), py = it->y();
    out.emplace_back(pose.x + c * px - s * py, pose.y + s * px + c * py);
  }
}

template <typename It>
inline std::vector<Vec2> transform_scan(const Pose2& pose, It begin, It end) {
  std::vector<Vec2> out;
  transform_scan(pose, begin, end, out);
  return out;
}

inline void transform_scan(const Pose2& pose, const Scan& scan, std::vector<Vec2>& out) {
  transform_scan(pose, scan.points.begin(), scan.points.end(), out);
}

inline std::vector<Vec2> transform_scan(const Pose2& pose, const Scan& scan) {
  std::vector<Vec2> out;
  transform_scan(pose, scan, out);
  return out;
}

// 单点常速度 SE(2) 运动去畸变：将相对扫描锚点时刻 dt_s 采样的本体系点补偿回锚点时刻
inline Vec2 deskew_point(const Vec2& pt, double dt_s, double vx, double vy, double wz) {
  if (!std::isfinite(dt_s) || dt_s == 0.0) {
    return pt;
  }
  const double dth = wz * dt_s;
  const double c = std::cos(dth);
  const double s = std::sin(dth);
  return {c * pt.x() - s * pt.y() + vx * dt_s, s * pt.x() + c * pt.y() + vy * dt_s};
}

// 将源扫描的点与射线原点一并按 SE(2) 相对位姿 delta 变换至目标参考时刻坐标系
inline Scan transform_scan_with_origins(const Pose2& delta, const Scan& src) {
  Scan out;
  out.points.reserve(src.points.size());
  const bool has_origins = (src.origins.size() == src.points.size());
  if (has_origins) {
    out.origins.reserve(src.origins.size());
  }
  const double c = std::cos(delta.theta);
  const double s = std::sin(delta.theta);
  for (std::size_t i = 0; i < src.points.size(); ++i) {
    const Vec2& p = src.points[i];
    out.points.emplace_back(delta.x + c * p.x() - s * p.y(), delta.y + s * p.x() + c * p.y());
    if (has_origins) {
      const Vec2& o = src.origins[i];
      out.origins.emplace_back(delta.x + c * o.x() - s * o.y(), delta.y + s * o.x() + c * o.y());
    }
  }
  if (src.hasIntensities()) {
    out.intensities = src.intensities;
  }
  if (src.sensor_ids.size() == src.points.size()) {
    out.sensor_ids = src.sensor_ids;
  }
  return out;
}

// 副雷达点云已对齐主帧。仅拼接完整的逐束通道，避免部分强度被误配到其他雷达。
inline void append_aligned_scan(Scan& dst, const Scan& src) {
  if (src.points.empty()) {
    return;
  }
  const auto n = dst.points.size();
  auto append_channel = [&](auto& target, const auto& channel) {
    if (target.size() == n && channel.size() == src.points.size()) {
      target.insert(target.end(), channel.begin(), channel.end());
    } else {
      target.clear();
    }
  };
  append_channel(dst.origins, src.origins);
  append_channel(dst.intensities, src.intensities);
  append_channel(dst.sensor_ids, src.sensor_ids);
  dst.points.insert(dst.points.end(), src.points.begin(), src.points.end());
}

// 整帧扫描去畸变（rel_times_s 与 raw.points 等长；若为空或尺寸不匹配则原样返回）
inline Scan deskew_scan(const Scan& raw, const std::vector<double>& rel_times_s, double vx,
                        double vy, double wz) {
  if (rel_times_s.size() != raw.points.size() ||
      (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(wz)) ||
      (std::abs(vx) < 1e-9 && std::abs(vy) < 1e-9 && std::abs(wz) < 1e-9)) {
    return raw;
  }
  Scan out;
  out.points.reserve(raw.points.size());
  const bool has_origins = (raw.origins.size() == raw.points.size());
  if (has_origins) {
    out.origins.reserve(raw.origins.size());
  }
  for (std::size_t i = 0; i < raw.points.size(); ++i) {
    out.points.push_back(deskew_point(raw.points[i], rel_times_s[i], vx, vy, wz));
    if (has_origins) {
      out.origins.push_back(deskew_point(raw.origins[i], rel_times_s[i], vx, vy, wz));
    }
  }
  if (raw.intensities.size() == raw.points.size()) {
    out.intensities = raw.intensities;
  }
  if (raw.sensor_ids.size() == raw.points.size()) {
    out.sensor_ids = raw.sensor_ids;
  }
  return out;
}

struct ImuGyroSample {
  double stamp_s{0.0};
  double wz{0.0};
};

// 高频 IMU 逐束插值去畸变：按每束激光相对时间戳积分去零偏陀螺角速度，消除急转/加减速拖影；
// 若 IMU 缓冲未覆盖当前扫描窗口则自动回退至恒速 deskew_scan
inline Scan deskew_scan_with_imu(const Scan& raw, const std::vector<double>& rel_times_s,
                                 double scan_stamp_s, double vx, double vy, double fallback_wz,
                                 double gyro_bias, const std::vector<ImuGyroSample>& imu_samples) {
  if (raw.points.empty() || rel_times_s.size() != raw.points.size()) {
    return raw;
  }
  if (imu_samples.size() < 2u || !std::isfinite(scan_stamp_s) || !std::isfinite(gyro_bias) ||
      !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(fallback_wz)) {
    return deskew_scan(raw, rel_times_s, vx, vy, fallback_wz);
  }
  for (std::size_t i = 0; i < imu_samples.size(); ++i) {
    if (!std::isfinite(imu_samples[i].stamp_s) || !std::isfinite(imu_samples[i].wz) ||
        (i > 0u && imu_samples[i].stamp_s <= imu_samples[i - 1u].stamp_s)) {
      return deskew_scan(raw, rel_times_s, vx, vy, fallback_wz);
    }
  }
  constexpr double kImuEdgeTolS = 0.020;  // 允许 ≤20ms 边界传输滞后并用端点陀螺外推
  const double t_first = imu_samples.front().stamp_s;
  const double t_last = imu_samples.back().stamp_s;
  for (const auto dt : rel_times_s) {
    if (!std::isfinite(dt) || scan_stamp_s + std::min(0.0, dt) < t_first - kImuEdgeTolS ||
        scan_stamp_s + std::max(0.0, dt) > t_last + kImuEdgeTolS) {
      return deskew_scan(raw, rel_times_s, vx, vy, fallback_wz);
    }
  }

  auto integrate_yaw = [&](double t0, double t1) -> double {
    if (std::abs(t1 - t0) < 1e-9) {
      return 0.0;
    }
    const double sign = (t1 >= t0) ? 1.0 : -1.0;
    const double a = std::min(t0, t1);
    const double b = std::max(t0, t1);
    double yaw = 0.0;
    if (a < t_first) {
      const double hi = std::min(b, t_first);
      yaw += (imu_samples.front().wz - gyro_bias) * (hi - a);
    }
    if (b > t_last) {
      const double lo = std::max(a, t_last);
      yaw += (imu_samples.back().wz - gyro_bias) * (b - lo);
    }
    const double a_in = std::max(a, t_first);
    const double b_in = std::min(b, t_last);
    if (b_in > a_in) {
      const auto first =
          std::upper_bound(imu_samples.begin(), imu_samples.end(), a_in,
                           [](double t, const ImuGyroSample& s) { return t < s.stamp_s; });
      for (auto it = first; it != imu_samples.end(); ++it) {
        const auto k = static_cast<std::size_t>(it - imu_samples.begin() - 1);
        const double s0 = imu_samples[k].stamp_s;
        const double s1 = imu_samples[k + 1u].stamp_s;
        if (s0 >= b_in) {
          break;
        }
        if (s1 <= a_in || s1 <= s0) {
          continue;
        }
        const double lo = std::max(a_in, s0);
        const double hi = std::min(b_in, s1);
        const double w0 = imu_samples[k].wz - gyro_bias;
        const double w1 = imu_samples[k + 1u].wz - gyro_bias;
        const double frac_lo = (lo - s0) / (s1 - s0);
        const double frac_hi = (hi - s0) / (s1 - s0);
        const double w_lo = w0 + (w1 - w0) * frac_lo;
        const double w_hi = w0 + (w1 - w0) * frac_hi;
        yaw += 0.5 * (w_lo + w_hi) * (hi - lo);
      }
    }
    return sign * yaw;
  };

  Scan out;
  out.points.reserve(raw.points.size());
  const bool has_origins = (raw.origins.size() == raw.points.size());
  if (has_origins) {
    out.origins.reserve(raw.origins.size());
  }
  for (std::size_t i = 0; i < raw.points.size(); ++i) {
    const double dt = rel_times_s[i];
    const double dth = integrate_yaw(scan_stamp_s, scan_stamp_s + dt);
    const double c = std::cos(dth);
    const double s = std::sin(dth);
    const Vec2& pt = raw.points[i];
    out.points.emplace_back(c * pt.x() - s * pt.y() + vx * dt, s * pt.x() + c * pt.y() + vy * dt);
    if (has_origins) {
      const Vec2& org = raw.origins[i];
      out.origins.emplace_back(c * org.x() - s * org.y() + vx * dt,
                               s * org.x() + c * org.y() + vy * dt);
    }
  }
  if (raw.intensities.size() == raw.points.size()) {
    out.intensities = raw.intensities;
  }
  if (raw.sensor_ids.size() == raw.points.size()) {
    out.sensor_ids = raw.sensor_ids;
  }
  return out;
}

// 从四元数提取 roll / pitch（弧度，置零 yaw；四元数非法返回 false）
inline bool quat_to_roll_pitch(double w, double x, double y, double z, double& roll_out,
                               double& pitch_out) {
  if (!std::isfinite(w) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
    return false;
  }
  const double n2 = w * w + x * x + y * y + z * z;
  if (n2 < 1e-6) {
    return false;
  }
  const double inv = 1.0 / std::sqrt(n2);
  w *= inv;
  x *= inv;
  y *= inv;
  z *= inv;
  const double sinr_cosp = 2.0 * (w * x + y * z);
  const double cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
  roll_out = std::atan2(sinr_cosp, cosr_cosp);
  const double sinp = std::clamp(2.0 * (w * y - z * x), -1.0, 1.0);
  pitch_out = std::asin(sinp);
  return std::isfinite(roll_out) && std::isfinite(pitch_out);
}

// 坡道/起伏 2.5D 倾角投影补偿：先绕 X(roll) 再绕 Y(pitch) 旋平到水平面，
// 并按高度窗口 [min_z, max_z] 剔除打到斜坡地面或天花板的误击点。
inline bool project_3d_point_tilt_compensated(const Eigen::Vector3d& p_base, double roll,
                                              double pitch, double min_z, double max_z,
                                              Vec2& out_xy) {
  const double cr = std::cos(roll);
  const double sr = std::sin(roll);
  const double cp = std::cos(pitch);
  const double sp = std::sin(pitch);
  // p1 = Rx(roll) * p_base
  const double x1 = p_base.x();
  const double y1 = cr * p_base.y() - sr * p_base.z();
  const double z1 = sr * p_base.y() + cr * p_base.z();
  // p_h = Ry(pitch) * p1
  const double xh = cp * x1 + sp * z1;
  const double yh = y1;
  const double zh = -sp * x1 + cp * z1;
  if (min_z < max_z && (zh < min_z || zh > max_z)) {
    return false;
  }
  out_xy = Vec2(xh, yh);
  return true;
}

// 3x3 位姿协方差（x, y, θ），Eigen 默认列主序
using Cov3 = Eigen::Matrix3d;

}  // namespace sloc
