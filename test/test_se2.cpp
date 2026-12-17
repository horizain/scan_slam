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

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <list>
#include <vector>

#include "scan_slam/common/se2.hpp"

namespace
{

constexpr double kEps = 1e-12;

TEST(Se2Test, WrapAngleEdgeAndNonFiniteCases)
{
  EXPECT_NEAR(sloc::wrap_angle(0.0), 0.0, kEps);
  EXPECT_NEAR(sloc::wrap_angle(sloc::kPi), sloc::kPi, kEps);
  EXPECT_NEAR(sloc::wrap_angle(-sloc::kPi), sloc::kPi, kEps);
  EXPECT_NEAR(sloc::wrap_angle(3.0 * sloc::kPi), sloc::kPi, kEps);
  EXPECT_NEAR(sloc::wrap_angle(-3.0 * sloc::kPi), sloc::kPi, kEps);
  EXPECT_NEAR(sloc::wrap_angle(2.0 * sloc::kPi), 0.0, kEps);
  EXPECT_NEAR(sloc::wrap_angle(-2.0 * sloc::kPi), 0.0, kEps);

  // Huge finite angles must finish in O(1) and land in (-kPi, kPi]
  const double huge_pos = sloc::wrap_angle(1e9);
  const double huge_neg = sloc::wrap_angle(-1e9);
  EXPECT_TRUE(std::isfinite(huge_pos));
  EXPECT_TRUE(std::isfinite(huge_neg));
  EXPECT_GT(huge_pos, -sloc::kPi);
  EXPECT_LE(huge_pos, sloc::kPi);
  EXPECT_GT(huge_neg, -sloc::kPi);
  EXPECT_LE(huge_neg, sloc::kPi);

  // Non-finite inputs must return 0.0 in O(1) without hanging
  EXPECT_DOUBLE_EQ(
    sloc::wrap_angle(std::numeric_limits<double>::infinity()), 0.0);
  EXPECT_DOUBLE_EQ(
    sloc::wrap_angle(-std::numeric_limits<double>::infinity()), 0.0);
  EXPECT_DOUBLE_EQ(
    sloc::wrap_angle(std::numeric_limits<double>::quiet_NaN()), 0.0);
}

TEST(Se2Test, DefaultAndParameterizedPose)
{
  const sloc::Pose2 identity;
  EXPECT_DOUBLE_EQ(identity.x, 0.0);
  EXPECT_DOUBLE_EQ(identity.y, 0.0);
  EXPECT_DOUBLE_EQ(identity.theta, 0.0);
  EXPECT_DOUBLE_EQ(identity.trans().x(), 0.0);
  EXPECT_DOUBLE_EQ(identity.trans().y(), 0.0);

  const sloc::Pose2 p(1.5, -2.25, 0.5);
  EXPECT_DOUBLE_EQ(p.x, 1.5);
  EXPECT_DOUBLE_EQ(p.y, -2.25);
  EXPECT_DOUBLE_EQ(p.theta, 0.5);
  EXPECT_DOUBLE_EQ(p.trans().x(), 1.5);
  EXPECT_DOUBLE_EQ(p.trans().y(), -2.25);
}

TEST(Se2Test, CompositionAndAssociativity)
{
  const sloc::Pose2 p1(1.0, 2.0, sloc::kPi / 2.0);
  const sloc::Pose2 p2(3.0, 0.0, sloc::kPi / 4.0);
  const sloc::Pose2 p12 = p1 * p2;

  EXPECT_NEAR(p12.x, 1.0, kEps);
  EXPECT_NEAR(p12.y, 5.0, kEps);
  EXPECT_NEAR(p12.theta, 3.0 * sloc::kPi / 4.0, kEps);

  const sloc::Pose2 p3(-0.75, 1.25, -0.6);
  const sloc::Pose2 lhs = (p1 * p2) * p3;
  const sloc::Pose2 rhs = p1 * (p2 * p3);
  EXPECT_NEAR(lhs.x, rhs.x, kEps);
  EXPECT_NEAR(lhs.y, rhs.y, kEps);
  EXPECT_NEAR(lhs.theta, rhs.theta, kEps);

  // Repeated composition must keep theta bounded in (-kPi, kPi]
  sloc::Pose2 acc(0.0, 0.0, 0.0);
  const sloc::Pose2 step(0.1, 0.0, 2.5);
  for (int i = 0; i < 20; ++i) {
    acc = acc * step;
    EXPECT_GT(acc.theta, -sloc::kPi);
    EXPECT_LE(acc.theta, sloc::kPi);
  }
}

TEST(Se2Test, InverseCancelsPose)
{
  const sloc::Pose2 p(2.4, -1.7, 2.8);
  const sloc::Pose2 p_inv = p.inverse();
  EXPECT_GT(p_inv.theta, -sloc::kPi);
  EXPECT_LE(p_inv.theta, sloc::kPi);

  const sloc::Pose2 right = p * p_inv;
  EXPECT_NEAR(right.x, 0.0, kEps);
  EXPECT_NEAR(right.y, 0.0, kEps);
  EXPECT_NEAR(right.theta, 0.0, kEps);

  const sloc::Pose2 left = p_inv * p;
  EXPECT_NEAR(left.x, 0.0, kEps);
  EXPECT_NEAR(left.y, 0.0, kEps);
  EXPECT_NEAR(left.theta, 0.0, kEps);
}

TEST(Se2Test, TransformScanIteratorsAndBufferReuse)
{
  const std::vector<sloc::Vec2> empty_pts;
  const auto empty_out = sloc::transform_scan(
    sloc::Pose2(1.0, 2.0, 0.5), empty_pts.begin(), empty_pts.end());
  EXPECT_TRUE(empty_out.empty());

  // Non-random-access iterator (std::list) must work
  const std::list<sloc::Vec2> list_pts = {
    sloc::Vec2(1.0, 0.0),
    sloc::Vec2(0.0, 2.0),
    sloc::Vec2(-1.0, -1.0),
  };
  const sloc::Pose2 pose(10.0, -5.0, sloc::kPi / 2.0);
  const auto world = sloc::transform_scan(pose, list_pts.begin(), list_pts.end());

  ASSERT_EQ(world.size(), list_pts.size());
  EXPECT_NEAR(world[0].x(), 10.0, kEps);
  EXPECT_NEAR(world[0].y(), -4.0, kEps);
  EXPECT_NEAR(world[1].x(), 8.0, kEps);
  EXPECT_NEAR(world[1].y(), -5.0, kEps);
  EXPECT_NEAR(world[2].x(), 11.0, kEps);
  EXPECT_NEAR(world[2].y(), -6.0, kEps);

  // Buffer-reuse overload overwrites existing contents and preserves capacity
  sloc::Scan scan;
  scan.points.assign(list_pts.begin(), list_pts.end());
  std::vector<sloc::Vec2> buf(16, sloc::Vec2(99.0, 99.0));
  const std::size_t cap_before = buf.capacity();
  sloc::transform_scan(pose, scan, buf);
  ASSERT_EQ(buf.size(), scan.points.size());
  EXPECT_GE(buf.capacity(), cap_before);
  EXPECT_NEAR(buf[0].x(), 10.0, kEps);
  EXPECT_NEAR(buf[0].y(), -4.0, kEps);
}

TEST(Se2Test, DeskewScanCompensatesSpinAndTranslationDistortion)
{
  const double vx = 0.8;
  const double vy = 0.0;
  const double wz = 1.2;
  const double total_time = 0.10;
  const int num_beams = 36;
  const double dt_beam = total_time / static_cast<double>(num_beams);

  sloc::Scan raw;
  raw.points.reserve(num_beams);
  std::vector<double> rel_times;
  rel_times.reserve(num_beams);

  for (int i = 0; i < num_beams; ++i) {
    const double dt_i = static_cast<double>(i) * dt_beam;
    rel_times.push_back(dt_i);

    // Simulate robot pose at dt_i
    const double dth = wz * dt_i;
    const double c = std::cos(dth);
    const double s = std::sin(dth);
    const double rx = vx * dt_i;
    const double ry = vy * dt_i;

    // A static wall at x = 3.0 in world frame
    // In robot frame at dt_i, wall point position:
    // T_world_to_robot = inv(T_robot)
    // Here we just generate ray pointing towards x = 3.0 in world frame
    const double world_x = 3.0;
    const double world_y = 0.0 + static_cast<double>(i) * 0.05;

    // Transform world point into robot frame at dt_i
    const double dx = world_x - rx;
    const double dy = world_y - ry;
    const double local_x = c * dx + s * dy;
    const double local_y = -s * dx + c * dy;
    raw.points.emplace_back(local_x, local_y);
  }

  // 未去畸变的原始本体系点若直接当作 t=0 锚点系观测，2D 旋转+平移总畸变误差 > 0.25m
  double max_raw_error = 0.0;
  for (int i = 0; i < num_beams; ++i) {
    const auto & pt = raw.points[static_cast<std::size_t>(i)];
    const double wy_true = static_cast<double>(i) * 0.05;
    const double err = std::hypot(pt.x() - 3.0, pt.y() - wy_true);
    max_raw_error = std::max(max_raw_error, err);
  }
  EXPECT_GT(max_raw_error, 0.25);

  // Apply deskew_scan
  const sloc::Scan deskewed = sloc::deskew_scan(raw, rel_times, vx, vy, wz);
  ASSERT_EQ(deskewed.points.size(), raw.points.size());

  std::vector<double> errors;
  errors.reserve(num_beams);
  for (int i = 0; i < num_beams; ++i) {
    const auto & pt = deskewed.points[i];
    // Compensated back to anchor time (dt = 0), so robot pose is (0,0,0)
    // World x should be pt.x()
    const double err = std::abs(pt.x() - 3.0);
    errors.push_back(err);
  }

  std::sort(errors.begin(), errors.end());
  const double median_error = errors[num_beams / 2];
  const double max_deskew_error = errors.back();

  EXPECT_LT(median_error, 0.02);
  EXPECT_LT(max_deskew_error, 0.02);
}

TEST(Se2Test, TransformScanWithOriginsCompensatesCrossFrameMotion)
{
  sloc::Scan sec;
  sec.points.emplace_back(2.0, 0.0);
  sec.origins.emplace_back(0.3, 0.1);
  sec.intensities = {17.0f};
  sec.sensor_ids = {1u};

  // 副雷达晚于主雷达 150ms，底盘以 1.0 m/s 沿 X 前进（delta = +0.15m）
  const sloc::Pose2 delta(0.15, 0.0, 0.0);
  const sloc::Scan aligned = sloc::transform_scan_with_origins(delta, sec);
  ASSERT_EQ(aligned.points.size(), 1u);
  ASSERT_EQ(aligned.origins.size(), 1u);
  EXPECT_NEAR(aligned.points[0].x(), 2.15, 1e-9);
  EXPECT_NEAR(aligned.points[0].y(), 0.0, 1e-9);
  EXPECT_NEAR(aligned.origins[0].x(), 0.45, 1e-9);
  EXPECT_NEAR(aligned.origins[0].y(), 0.1, 1e-9);
  sloc::Scan combined = sec;
  combined.sensor_ids.front() = 0u;
  sloc::append_aligned_scan(combined, aligned);
  EXPECT_EQ(combined.sensor_ids, (std::vector<std::uint8_t>{0u, 1u}));
  EXPECT_EQ(combined.intensities, (std::vector<float>{17.0f, 17.0f}));
  sec.intensities.clear();
  sloc::append_aligned_scan(combined, sec);
  EXPECT_TRUE(combined.intensities.empty());
  EXPECT_EQ(combined.origins.size(), 3u);
}

}  // namespace

TEST(SE2, ImuTiltProjectionCompensatesPitchAndFiltersGround)
{
  // 10 deg nose-down pitch quaternion around Y axis
  const double pitch_deg = 10.0;
  const double pitch_rad = pitch_deg * M_PI / 180.0;
  const double qw = std::cos(0.5 * pitch_rad);
  const double qy = std::sin(0.5 * pitch_rad);
  double r = 0.0;
  double p = 0.0;
  ASSERT_TRUE(sloc::quat_to_roll_pitch(qw, 0.0, qy, 0.0, r, p));
  EXPECT_NEAR(r, 0.0, 1e-6);
  EXPECT_NEAR(p, pitch_rad, 1e-6);

  // Horizontal wall ray at 5.0m in sensor frame tilted 10 deg down -> z_h = -5*sin(10deg) ~ -0.87m
  sloc::Vec2 xy;
  EXPECT_FALSE(sloc::project_3d_point_tilt_compensated(
    Eigen::Vector3d(5.0, 0.0, 0.0), 0.0, pitch_rad, -0.15, 2.0, xy));

  // Level ray with small 3 deg pitch at 2.0m -> z_h = -0.105m (passes window), x_h = 2*cos(3deg)
  const double p3 = 3.0 * M_PI / 180.0;
  ASSERT_TRUE(sloc::project_3d_point_tilt_compensated(
    Eigen::Vector3d(2.0, 0.0, 0.0), 0.0, p3, -0.15, 2.0, xy));
  EXPECT_NEAR(xy.x(), 2.0 * std::cos(p3), 1e-6);
  EXPECT_NEAR(xy.y(), 0.0, 1e-6);
}

TEST(Se2Test, DeskewScanWithImuPiecewiseGyroIntegration)
{
  using namespace sloc;  // NOLINT
  Scan raw;
  raw.points.emplace_back(2.0, 0.0);
  raw.points.emplace_back(2.0, 0.0);
  const std::vector<double> rel_t = {0.0, 0.1};
  // 陀螺角速度从 1.0 rad/s 线性增至 3.0 rad/s（去零偏 0.2 rad/s 后均值为 1.8 rad/s -> 0.1s 积分 0.18 rad）
  const std::vector<ImuGyroSample> imu = {
    {10.0, 1.0},
    {10.05, 2.0},
    {10.10, 3.0},
  };
  const Scan out = deskew_scan_with_imu(raw, rel_t, 10.0, 0.0, 0.0, 0.0, 0.2, imu);
  ASSERT_EQ(out.points.size(), 2u);
  EXPECT_NEAR(out.points[0].x(), 2.0, 1e-6);
  EXPECT_NEAR(out.points[0].y(), 0.0, 1e-6);
  EXPECT_NEAR(out.points[1].x(), 2.0 * std::cos(0.18), 1e-4);
  EXPECT_NEAR(out.points[1].y(), 2.0 * std::sin(0.18), 1e-4);
}

TEST(Se2Test, PartialImuWindowFallsBackToConstantTwist)
{
  sloc::Scan raw;
  raw.points.emplace_back(2.0, 0.0);
  raw.origins.emplace_back(0.2, 0.0);
  for (const double dt : {-0.10, 0.10}) {
    const auto out = sloc::deskew_scan_with_imu(
      raw, {dt}, 10.0, 0.0, 0.0, 2.0, 0.0, {{9.95, 1.0}, {10.05, 1.0}});
    ASSERT_EQ(out.points.size(), 1u);
    EXPECT_NEAR(out.points[0].y(), 2.0 * std::sin(dt * 2.0), 1e-9);
    ASSERT_EQ(out.origins.size(), 1u);
    EXPECT_NEAR(out.origins[0].y(), 0.2 * std::sin(dt * 2.0), 1e-9);
  }
}
