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
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/core_api.hpp"

namespace
{

namespace fs = std::filesystem;

TEST(MapHashTest, DeterministicAndSensitiveToCellEdits)
{
  auto g1 = sloc::sim::make_warehouse(0.05);
  auto g2 = g1;
  sloc::MapField f1;
  sloc::MapField f2;
  ASSERT_TRUE(f1.build(g1, 0.20));
  ASSERT_TRUE(f2.build(g2, 0.20));
  EXPECT_EQ(f1.map_hash().size(), 16u);
  EXPECT_EQ(f1.map_hash(), f2.map_hash());

  // Flipping a single map cell must change map_hash
  g2.cells[g2.cells.size() / 2] = (g2.cells[g2.cells.size() / 2] == 0) ? 100 : 0;
  ASSERT_TRUE(f2.build(g2, 0.20));
  EXPECT_NE(f1.map_hash(), f2.map_hash());
}

TEST(PosePersistenceTest, AtomicRoundTripAndMapHashGuard)
{
  const fs::path dir = fs::temp_directory_path() / "sloc_pose_persist_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  const fs::path file = dir / "last_pose.json";

  const sloc::Pose2 saved(3.25, -1.75, 1.10);
  ASSERT_TRUE(sloc::save_persisted_pose(file.string(), "0123456789abcdef", saved, 123.5));
  EXPECT_FALSE(fs::exists(file.string() + ".tmp"));

  // Overwrite atomically and verify updated values + clean temp removal
  const sloc::Pose2 updated(4.50, -0.25, -0.75);
  ASSERT_TRUE(sloc::save_persisted_pose(file.string(), "0123456789abcdef", updated, 150.0));
  EXPECT_FALSE(fs::exists(file.string() + ".tmp"));
  ASSERT_TRUE(sloc::save_persisted_pose(file.string(), "0123456789abcdef", saved, 123.5));

  // Matching map_hash loads accurately
  sloc::PersistedPose loaded;
  ASSERT_TRUE(sloc::load_persisted_pose(file.string(), "0123456789abcdef", loaded));
  EXPECT_EQ(loaded.map_hash, "0123456789abcdef");
  EXPECT_NEAR(loaded.pose.x, saved.x, 1e-5);
  EXPECT_NEAR(loaded.pose.y, saved.y, 1e-5);
  EXPECT_NEAR(loaded.pose.theta, saved.theta, 1e-5);
  EXPECT_NEAR(loaded.stamp_s, 123.5, 1e-5);

  // Mismatched map_hash (e.g. switched floor/map) must reject cleanly
  EXPECT_FALSE(sloc::load_persisted_pose(file.string(), "fedcba9876543210", loaded));

  // Corrupt JSON must reject cleanly
  {
    std::ofstream bad(file, std::ios::trunc);
    bad << "{ broken json";
  }
  EXPECT_FALSE(sloc::load_persisted_pose(file.string(), "0123456789abcdef", loaded));
  fs::remove_all(dir, ec);
}

TEST(ScanFilterTest, CropsSelfOcclusionAndRemovesIsolatedOutliers)
{
  sloc::Scan raw;
  // 2 self-occlusion points inside robot body
  raw.points.emplace_back(0.05, 0.02);
  raw.points.emplace_back(-0.10, -0.05);
  // 6 valid continuous wall points spaced 0.05m apart
  for (int i = 0; i < 6; ++i) {
    raw.points.emplace_back(2.0, -0.15 + 0.05 * i);
  }
  // 1 isolated flying outlier far from neighbors
  raw.points.emplace_back(5.5, 4.2);

  sloc::ScanFilterConfig cfg;
  cfg.self_crop_radius = 0.25;
  cfg.outlier_radius = 0.15;
  cfg.outlier_min_neighbors = 1;
  cfg.outlier_window = 3;

  const sloc::Scan filtered = sloc::filter_scan(raw, cfg);
  ASSERT_EQ(filtered.points.size(), 6u);
  for (const auto & pt : filtered.points) {
    EXPECT_NEAR(pt.x(), 2.0, 1e-9);
  }

  // Disabled config acts as exact pass-through
  sloc::ScanFilterConfig off;
  const sloc::Scan passthrough = sloc::filter_scan(raw, off);
  EXPECT_EQ(passthrough.points.size(), raw.points.size());
}

TEST(MultiLidarOriginTest, FilterAndBeamPhysicsHonorPerBeamOrigins)
{
  const auto grid = sloc::sim::make_warehouse(0.05);
  sloc::MapField field;
  ASSERT_TRUE(field.build(grid, 0.20));

  const sloc::Pose2 robot_pose(6.0, 5.0, 0.2);
  const sloc::Vec2 o1(0.45, 0.30);
  const sloc::Vec2 o2(-0.45, -0.30);
  const double c = std::cos(robot_pose.theta);
  const double s = std::sin(robot_pose.theta);

  auto sim_from_origin = [&](const sloc::Vec2 & orig_b, sloc::Scan & dst) {
      const sloc::Pose2 sensor_w(
        robot_pose.x + c * orig_b.x() - s * orig_b.y(),
        robot_pose.y + s * orig_b.x() + c * orig_b.y(),
        robot_pose.theta);
      std::mt19937 rng(42);
      sloc::sim::ScanSimConfig scfg;
      scfg.beams = 90;
      scfg.noise_std = 0.0;
      const auto local = sloc::sim::make_scan(grid, sensor_w, scfg, rng);
      for (const auto & pt : local.points) {
        dst.points.emplace_back(pt.x() + orig_b.x(), pt.y() + orig_b.y());
        dst.origins.push_back(orig_b);
      }
    };

  sloc::Scan merged;
  sim_from_origin(o1, merged);
  sim_from_origin(o2, merged);
  ASSERT_EQ(merged.points.size(), merged.origins.size());
  ASSERT_GT(merged.points.size(), 50u);

  sloc::ScanFilterConfig fcfg;
  fcfg.self_crop_radius = 0.15;
  const sloc::Scan filtered = sloc::filter_scan(merged, fcfg);
  EXPECT_EQ(filtered.points.size(), filtered.origins.size());

  const auto stats = sloc::evaluate_beam_physics(field, robot_pose, filtered, 0.20, true);
  EXPECT_GT(stats.wall_visibility, 0.85);
}

TEST(ScanFilterTest, JumpEdgeAndGrazingAngleFilterRemovesVeilAndObliqueHits)
{
  sloc::Scan sc;
  for (int i = 0; i < 40; ++i) {
    const double y = -1.0 + 0.05 * static_cast<double>(i);
    if (i == 20) {
      sc.points.emplace_back(3.2, y);
      sc.intensities.push_back(5.0f);
    } else {
      sc.points.emplace_back(2.0, y);
      sc.intensities.push_back(50.0f);
    }
  }
  for (int j = 0; j < 15; ++j) {
    sc.points.emplace_back(2.0 + 0.08 * static_cast<double>(j), 0.05);
    sc.intensities.push_back(20.0f);
  }
  sloc::ScanFilterConfig cfg;
  cfg.jump_edge_thresh_m = 0.25;
  cfg.max_grazing_angle_deg = 78.0;
  const sloc::Scan out = sloc::filter_scan(sc, cfg);
  EXPECT_EQ(out.intensities.size(), out.points.size());
  EXPECT_LT(out.points.size(), sc.points.size() - 10u);
  for (const auto & pt : out.points) {
    EXPECT_FALSE(std::abs(pt.x() - 3.2) < 0.05 && std::abs(pt.y()) < 0.05);
  }
}

}  // namespace

TEST(ScanFilterTest, ProjectScanHorizontalCompensatesPitchAndRoll)
{
  sloc::Scan in;
  in.points.emplace_back(10.0, 0.0);
  in.points.emplace_back(0.0, 10.0);
  in.origins.emplace_back(0.0, 0.0);
  in.origins.emplace_back(0.0, 0.0);

  // 零倾角直通
  const sloc::Scan flat = sloc::project_scan_horizontal(in, 0.0, 0.0);
  ASSERT_EQ(flat.points.size(), 2u);
  EXPECT_NEAR(flat.points[0].x(), 10.0, 1e-9);
  EXPECT_NEAR(flat.points[1].y(), 10.0, 1e-9);

  // 15° 俯仰 + 10° 横滚应按 cos(pitch) / cos(roll) 投影收缩至水平面
  const double roll = 10.0 * M_PI / 180.0;
  const double pitch = 15.0 * M_PI / 180.0;
  const sloc::Scan proj = sloc::project_scan_horizontal(in, roll, pitch);
  ASSERT_EQ(proj.points.size(), 2u);
  ASSERT_EQ(proj.origins.size(), 2u);
  EXPECT_NEAR(proj.points[0].x(), 10.0 * std::cos(pitch), 1e-6);
  EXPECT_NEAR(proj.points[0].y(), 0.0, 1e-6);
  EXPECT_NEAR(proj.points[1].x(), 10.0 * std::sin(pitch) * std::sin(roll), 1e-6);
  EXPECT_NEAR(proj.points[1].y(), 10.0 * std::cos(roll), 1e-6);
}

TEST(PosePersistenceTest, OversizedFileIsRejected)
{
  const auto path =
    std::filesystem::temp_directory_path() / "sloc_oversized_pose_test.json";
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    std::string junk(70000u, 'a');
    ofs.write(junk.data(), static_cast<std::streamsize>(junk.size()));
  }
  sloc::PersistedPose out;
  EXPECT_FALSE(sloc::load_persisted_pose(path.string(), "", out));
  std::filesystem::remove(path);
}
