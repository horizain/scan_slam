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
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/core_api.hpp"

namespace
{

namespace fs = std::filesystem;

struct ScopedTempDir
{
  fs::path path;
  explicit ScopedTempDir(const std::string & name)
  : path(fs::temp_directory_path() / ("sloc_zone_test_" + name))
  {
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path, ec);
  }
  ~ScopedTempDir()
  {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

std::string make_sample_zones_json(
  const std::string & map_hash, const sloc::OccupancyGrid & grid)
{
  return std::string("{\n") +
         "  \"schema_version\": 1,\n" +
         "  \"map_hash\": \"" + map_hash + "\",\n" +
         "  \"map_meta\": {\n" +
         "    \"width\": " + std::to_string(grid.width) + ",\n" +
         "    \"height\": " + std::to_string(grid.height) + ",\n" +
         "    \"resolution\": " + std::to_string(grid.resolution) + ",\n" +
         "    \"origin_x\": " + std::to_string(grid.origin_x) + ",\n" +
         "    \"origin_y\": " + std::to_string(grid.origin_y) + "\n" +
         "  },\n" +
         "  \"profiles\": {\n" +
         "    \"elevator\": {\n" +
         "      \"min_inlier_ratio\": 0.35,\n" +
         "      \"scan_range_max\": 5.0\n" +
         "    }\n" +
         "  },\n" +
         "  \"zones\": [\n" +
         "    {\n" +
         "      \"id\": \"dock_1\",\n" +
         "      \"name\": \"charging_dock\",\n" +
         "      \"profile\": \"precision_dock\",\n" +
         "      \"priority\": 20,\n" +
         "      \"hysteresis_m\": 0.15,\n" +
         "      \"polygon\": [[8.0, 2.0], [12.0, 2.0], [12.0, 5.0], [8.0, 5.0]]\n" +
         "    },\n" +
         "    {\n" +
         "      \"id\": \"corridor_a\",\n" +
         "      \"name\": \"long_corridor\",\n" +
         "      \"profile\": \"corridor\",\n" +
         "      \"priority\": 10,\n" +
         "      \"hysteresis_m\": 0.15,\n" +
         "      \"polygon\": [[2.0, 2.0], [12.0, 2.0], [12.0, 5.0], [2.0, 5.0]]\n" +
         "    },\n" +
         "    {\n" +
         "      \"id\": \"elev_1\",\n" +
         "      \"name\": \"north_elevator\",\n" +
         "      \"profile\": \"elevator\",\n" +
         "      \"priority\": 15,\n" +
         "      \"overrides\": {\"min_score\": 0.31, \"unknown_future_key\": 42},\n" +
         "      \"polygon\": [[15.0, 15.0], [18.0, 15.0], [18.0, 18.0], [15.0, 18.0]]\n" +
         "    },\n" +
         "    {\n" +
         "      \"id\": \"glass_wall\",\n" +
         "      \"name\": \"lobby_glass\",\n" +
         "      \"scope\": \"scan_mask\",\n" +
         "      \"polygon\": [[5.0, 8.0], [7.0, 8.0], [7.0, 10.0], [5.0, 10.0]]\n" +
         "    },\n" +
         "    {\n" +
         "      \"id\": \"bad_poly\",\n" +
         "      \"polygon\": [[0.0, 0.0], [1.0, 1.0]]\n" +
         "    }\n" +
         "  ]\n" +
         "}\n";
}

TEST(SemanticZoneTest, ParsePriorityLayeringHysteresisAndValidation)
{
  const sloc::OccupancyGrid grid = sloc::sim::make_corridor(0.05);
  sloc::MapField field;
  ASSERT_TRUE(field.build(grid, 0.15));

  sloc::SemanticZoneMap zm;
  std::string err;
  ASSERT_TRUE(sloc::load_semantic_zones_json(
    make_sample_zones_json(field.map_hash(), grid), zm, &err)) << err;
  // bad_poly (< 3 vertices) must be dropped cleanly
  EXPECT_EQ(zm.size(), 4u);
  EXPECT_TRUE(zm.has_scan_mask_zones());

  // 1) Two-level map validation: exact hash -> minor pixel edit (meta only) -> different grid
  EXPECT_EQ(zm.validate_against(field, false), sloc::ZoneHashMatch::kExactHash);
  EXPECT_EQ(zm.validate_against(field, true), sloc::ZoneHashMatch::kExactHash);

  sloc::OccupancyGrid edited = grid;
  edited.cells[0] = (edited.cells[0] == 100) ? 0 : 100;
  sloc::MapField edited_field;
  ASSERT_TRUE(edited_field.build(edited, 0.15));
  EXPECT_EQ(zm.validate_against(edited_field, false), sloc::ZoneHashMatch::kMetaOnly);
  EXPECT_EQ(zm.validate_against(edited_field, true), sloc::ZoneHashMatch::kMismatch);

  const sloc::OccupancyGrid other = sloc::sim::make_warehouse(0.05);
  sloc::MapField other_field;
  ASSERT_TRUE(other_field.build(other, 0.15));
  EXPECT_EQ(zm.validate_against(other_field, false), sloc::ZoneHashMatch::kMismatch);

  // 2) Geometric hysteresis on corridor boundary y = 2.0 (hysteresis_m = 0.15)
  sloc::ZoneMask mask;
  mask = zm.evaluate_robot_zones(sloc::Pose2(5.0, 1.90, 0.0), mask);
  EXPECT_FALSE(mask.any());  // Outside: must not enter prematurely

  mask = zm.evaluate_robot_zones(sloc::Pose2(5.0, 2.50, 0.0), mask);
  EXPECT_EQ(zm.format_active_names(mask), "long_corridor");

  // 0.10 m outside boundary (< 0.15 m) -> stays active
  mask = zm.evaluate_robot_zones(sloc::Pose2(5.0, 1.90, 0.0), mask);
  EXPECT_EQ(zm.format_active_names(mask), "long_corridor");

  // 0.25 m outside boundary (> 0.15 m) -> exits cleanly
  mask = zm.evaluate_robot_zones(sloc::Pose2(5.0, 1.75, 0.0), mask);
  EXPECT_FALSE(mask.any());

  // 3) Overlap layering: corridor (prio 10) + charging_dock (prio 20)
  mask = zm.evaluate_robot_zones(sloc::Pose2(10.0, 3.0, 0.0), mask);
  EXPECT_EQ(zm.format_active_names(mask), "long_corridor,charging_dock");

  sloc::CoreConfig c_track;
  sloc::ScanFilterConfig f_track;
  zm.apply_policy(mask, sloc::LocState::TRACKING, false, 0.05, c_track, f_track);
  // Non-conflicting fields combine; conflicting global_jump_score_margin uses dock (0.30 > 0.25)
  EXPECT_EQ(c_track.hyp_ambiguous_confirm_frames, 8);
  EXPECT_DOUBLE_EQ(c_track.global_jump_score_margin, 0.30);
  EXPECT_DOUBLE_EQ(c_track.max_cov_eig, 0.25);
  EXPECT_DOUBLE_EQ(f_track.range_max, 6.0);

  // 4) Custom JSON profile ("elevator") + per-zone override
  sloc::ZoneMask elev_mask;
  elev_mask = zm.evaluate_robot_zones(sloc::Pose2(16.0, 16.0, 0.0), elev_mask);
  EXPECT_EQ(zm.format_active_names(elev_mask), "north_elevator");
  sloc::CoreConfig c_elev;
  sloc::ScanFilterConfig f_elev;
  zm.apply_policy(elev_mask, sloc::LocState::TRACKING, false, 0.05, c_elev, f_elev);
  EXPECT_DOUBLE_EQ(c_elev.min_inlier_ratio, 0.35);
  EXPECT_DOUBLE_EQ(c_elev.min_score, 0.31);
  EXPECT_DOUBLE_EQ(f_elev.range_max, 5.0);
}

TEST(SemanticZoneTest, StateMachineSafetyFallbackAndAutoGlobalGuard)
{
  const sloc::OccupancyGrid grid = sloc::sim::make_corridor(0.05);
  sloc::MapField field;
  ASSERT_TRUE(field.build(grid, 0.15));

  sloc::SemanticZoneMap zm;
  ASSERT_TRUE(sloc::load_semantic_zones_json(
    make_sample_zones_json(field.map_hash(), grid), zm));

  const sloc::ZoneMask mask = zm.evaluate_robot_zones(sloc::Pose2(10.0, 3.0, 0.0), {});
  ASSERT_TRUE(mask.any());

  const sloc::CoreConfig base_core;
  const sloc::ScanFilterConfig base_filter;

  // LOST, UNINIT, manual GLOBAL, or pos_sigma > 1.0 must strictly keep base config
  for (const auto st : {sloc::LocState::UNINIT, sloc::LocState::LOST}) {
    sloc::CoreConfig c = base_core;
    sloc::ScanFilterConfig f = base_filter;
    zm.apply_policy(mask, st, false, 0.05, c, f);
    EXPECT_DOUBLE_EQ(c.global_jump_score_margin, base_core.global_jump_score_margin);
    EXPECT_DOUBLE_EQ(f.range_max, base_filter.range_max);
  }
  {
    sloc::CoreConfig c = base_core;
    sloc::ScanFilterConfig f = base_filter;
    zm.apply_policy(mask, sloc::LocState::GLOBAL, true, 0.05, c, f);
    EXPECT_DOUBLE_EQ(c.global_jump_score_margin, base_core.global_jump_score_margin);
  }
  {
    sloc::CoreConfig c = base_core;
    sloc::ScanFilterConfig f = base_filter;
    zm.apply_policy(mask, sloc::LocState::TRACKING, false, 1.50, c, f);
    EXPECT_DOUBLE_EQ(c.global_jump_score_margin, base_core.global_jump_score_margin);
  }

  // Auto-triggered GLOBAL keeps ONLY jump-guard fields, not max_cov_eig or scan_range_max
  {
    sloc::CoreConfig c = base_core;
    sloc::ScanFilterConfig f = base_filter;
    zm.apply_policy(mask, sloc::LocState::GLOBAL, false, 0.20, c, f);
    EXPECT_DOUBLE_EQ(c.global_jump_score_margin, 0.30);
    EXPECT_EQ(c.hyp_ambiguous_confirm_frames, 8);
    EXPECT_DOUBLE_EQ(c.max_cov_eig, base_core.max_cov_eig);
    EXPECT_DOUBLE_EQ(f.range_max, base_filter.range_max);
  }
}

TEST(SemanticZoneTest, ScanMaskRespectsPoseRotationStateAndSafetyFloor)
{
  const sloc::OccupancyGrid grid = sloc::sim::make_corridor(0.05);
  sloc::MapField field;
  ASSERT_TRUE(field.build(grid, 0.15));

  sloc::SemanticZoneMap zm;
  ASSERT_TRUE(sloc::load_semantic_zones_json(
    make_sample_zones_json(field.map_hash(), grid), zm));

  // Glass scan_mask polygon is [5..7, 8..10].
  // Robot at (6.0, 6.0, pi/2): sensor +x points toward world +y (6.0, 6.0 + r).
  const sloc::Pose2 pose_pred(6.0, 6.0, 0.5 * sloc::kPi);
  sloc::Scan scan;
  // 25 safe points to the right/left (outside [5..7, 8..10])
  for (int i = 0; i < 25; ++i) {
    scan.points.emplace_back(0.0, 3.0 + 0.05 * static_cast<double>(i));
  }
  // 5 glass points ahead at x_sensor in [2.5, 3.5] -> world (6.0, 8.5..9.5) inside mask
  for (int i = 0; i < 5; ++i) {
    scan.points.emplace_back(2.5 + 0.2 * static_cast<double>(i), 0.0);
  }

  scan.intensities.assign(30u, 12.0f);
  scan.sensor_ids.assign(30u, 1u);
  // In TRACKING with low sigma: 5 glass points stripped, 25 safe points remain
  const sloc::Scan masked = zm.apply_scan_mask(scan, pose_pred, sloc::LocState::TRACKING, 0.05);
  EXPECT_EQ(masked.points.size(), 25u);
  EXPECT_EQ(masked.sensor_ids.size(), 25u);
  EXPECT_TRUE(masked.hasIntensities());

  // In DEGRADED or high sigma: masking disabled
  EXPECT_EQ(
    zm.apply_scan_mask(scan, pose_pred, sloc::LocState::DEGRADED, 0.05).points.size(), 30u);
  EXPECT_EQ(
    zm.apply_scan_mask(scan, pose_pred, sloc::LocState::TRACKING, 0.30).points.size(), 30u);

  // Over-masking safety floor: if almost all points fall inside mask, keep raw scan intact
  sloc::Scan mostly_glass;
  for (int i = 0; i < 25; ++i) {
    mostly_glass.points.emplace_back(2.5 + 0.03 * static_cast<double>(i), 0.0);
  }
  mostly_glass.points.emplace_back(0.0, 4.0);
  const sloc::Scan guarded = zm.apply_scan_mask(
    mostly_glass, pose_pred, sloc::LocState::TRACKING, 0.05, 20u, 0.15);
  EXPECT_EQ(guarded.points.size(), mostly_glass.points.size());
}

TEST(SemanticZoneTest, ScanFilterRangeMaxAndBlackboxActiveZonesSummary)
{
  // Verify ScanFilterConfig::range_max
  sloc::Scan s;
  s.points.emplace_back(2.0, 0.0);
  s.points.emplace_back(5.5, 0.0);
  s.points.emplace_back(8.0, 0.0);
  sloc::ScanFilterConfig fcfg;
  fcfg.range_max = 6.0;
  const sloc::Scan out_s = sloc::filter_scan(s, fcfg);
  ASSERT_EQ(out_s.points.size(), 2u);
  EXPECT_DOUBLE_EQ(out_s.points[1].x(), 5.5);

  // Verify LocalizerCore::is_manual_global() and BlackboxRecorder::set_active_zones()
  const sloc::OccupancyGrid grid = sloc::sim::make_warehouse(0.05);
  auto field = std::make_shared<sloc::MapField>();
  ASSERT_TRUE(field->build(grid, 0.15));

  sloc::LocalizerCore core;
  core.set_map(field);
  core.set_matcher(sloc::make_matcher("composed"));
  EXPECT_FALSE(core.is_manual_global());
  ASSERT_TRUE(core.request_global(true));
  EXPECT_TRUE(core.is_manual_global());

  ScopedTempDir tmp("bb_active_zones");
  sloc::BlackboxConfig bb_cfg;
  bb_cfg.output_dir = tmp.path.string();
  bb_cfg.pre_seconds = 0.5;
  bb_cfg.post_seconds = 0.1;
  bb_cfg.cooldown_s = 1.0;
  sloc::BlackboxRecorder rec(bb_cfg);
  rec.set_map_hash(field->map_hash());
  rec.set_active_zones("long_corridor,charging_dock");

  sloc::CoreOutput co;
  co.state = sloc::LocState::TRACKING;
  co.diag.reject_flags = sloc::GateFlag::kWallPhys;
  rec.record_scan(1.0, out_s, co);
  rec.record_scan(1.2, out_s, co);
  rec.flush_and_wait();
  ASSERT_EQ(rec.dump_count(), 1u);

  fs::path json_file;
  for (const auto & e : fs::directory_iterator(tmp.path)) {
    if (e.path().extension() == ".json") {
      json_file = e.path();
    }
  }
  ASSERT_FALSE(json_file.empty());
  std::ifstream ifs(json_file);
  const std::string jtxt(
    (std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  EXPECT_NE(jtxt.find("\"active_zones\": \"long_corridor,charging_dock\""), std::string::npos);
}

TEST(SemanticZoneTest, DeterministicJsonFuzzMutationsNeverCrashOrLeak)
{
  const sloc::OccupancyGrid grid = sloc::sim::make_corridor(0.05);
  sloc::MapField field;
  ASSERT_TRUE(field.build(grid, 0.15));
  const std::string seed = make_sample_zones_json(field.map_hash(), grid);

  std::mt19937 rng(20261129u);
  for (int iter = 0; iter < 100; ++iter) {
    std::string buf = seed;
    const int mode = iter % 4;
    if (mode == 0 && buf.size() > 1u) {
      buf.resize(rng() % buf.size());
    } else if (mode == 1) {
      const std::size_t n_flips = 1u + (rng() % 8u);
      for (std::size_t f = 0u; f < n_flips; ++f) {
        buf[rng() % buf.size()] = static_cast<char>(rng() & 0x7Fu);
      }
    } else if (mode == 2) {
      // Deep nesting guard (> kMaxJsonDepth)
      buf = std::string(32u, '[') + std::string(32u, ']');
    } else {
      buf.resize(rng() % 96u);
      for (char & c : buf) {
        c = static_cast<char>(rng() & 0xFFu);
      }
    }
    sloc::SemanticZoneMap zm;
    std::string err;
    (void)sloc::load_semantic_zones_json(buf, zm, &err);
  }
}

}  // namespace
