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

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>

#include <lifecycle_msgs/msg/state.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "gtest/gtest.h"
#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/sim_world.hpp"
#include "scan_slam/ros/mapper_node.hpp"

namespace
{

class MapperNodeTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    if (!rclcpp::ok()) {
      rclcpp::init(0, nullptr);
    }
  }
};

TEST_F(MapperNodeTest, LifecycleBuildMapAndSaveMapService)
{
  const auto out_base =
    (std::filesystem::temp_directory_path() / "sloc_test_mapper_node_map").string();
  const auto out_session =
    (std::filesystem::temp_directory_path() / "sloc_test_mapper_node.ssmap").string();

  rclcpp::NodeOptions opts;
  const std::vector<rclcpp::Parameter> overrides = {
    rclcpp::Parameter("autostart", false),
    rclcpp::Parameter("tf_broadcast", false),
    rclcpp::Parameter("map_publish_period_s", 0.2),
    rclcpp::Parameter("save_map_path", out_base),
    rclcpp::Parameter("save_session_path", out_session),
    rclcpp::Parameter("submap_num_scans", 12),
    rclcpp::Parameter("async_loop_closure", true),
  };
  opts.parameter_overrides(overrides);

  auto mapper = std::make_shared<sloc::MapperNode>(opts);
  ASSERT_EQ(
    mapper->configure().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(
    mapper->activate().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE);

  auto helper = std::make_shared<rclcpp::Node>("test_mapper_helper");
  auto scan_pub = helper->create_publisher<sensor_msgs::msg::LaserScan>(
    "scan", rclcpp::SensorDataQoS());
  auto odom_pub = helper->create_publisher<nav_msgs::msg::Odometry>(
    "odom", rclcpp::SensorDataQoS());

  std::atomic<bool> got_map{false};
  auto map_sub = helper->create_subscription<nav_msgs::msg::OccupancyGrid>(
    "map", rclcpp::QoS(1).transient_local().reliable(),
    [&](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
      if (msg && msg->info.width > 10 && msg->info.height > 10) {
        got_map.store(true, std::memory_order_release);
      }
    });
  auto save_cli = helper->create_client<std_srvs::srv::Trigger>("mapper/save_map");
  auto session_cli = helper->create_client<std_srvs::srv::Trigger>("mapper/save_session");

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(mapper->get_node_base_interface());
  exec.add_node(helper);

  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(42);
  constexpr int kBeams = 180;
  constexpr double kAngleMin = -sloc::kPi;
  constexpr double kAngleInc = sloc::kTwoPi / static_cast<double>(kBeams);

  for (int i = 0; i < 12; ++i) {
    const sloc::Pose2 p(3.0 + 0.3 * i, 15.0, 0.0);
    const rclcpp::Time t(static_cast<int64_t>(i + 1) * 100'000'000LL);

    nav_msgs::msg::Odometry odom;
    odom.header.stamp = t;
    odom.header.frame_id = "odom";
    odom.child_frame_id = "base_link";
    odom.pose.pose.position.x = 0.3 * i;
    odom.pose.pose.orientation.w = 1.0;
    odom_pub->publish(odom);

    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = t;
    scan.header.frame_id = "base_link";
    scan.angle_min = static_cast<float>(kAngleMin);
    scan.angle_max = static_cast<float>(kAngleMin + kAngleInc * (kBeams - 1));
    scan.angle_increment = static_cast<float>(kAngleInc);
    scan.range_min = 0.1f;
    scan.range_max = 12.0f;
    scan.ranges = sloc::sim::make_laser_ranges(
      world, p, kAngleMin, kAngleInc, kBeams, 0.1, 12.0, 0.0, rng);
    scan_pub->publish(scan);

    exec.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
  }

  // 等待周期 /map 发布并调用 mapper/save_map 服务
  for (int i = 0; i < 30 && !got_map.load(std::memory_order_acquire); ++i) {
    exec.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
  }
  EXPECT_TRUE(got_map.load(std::memory_order_acquire));

  ASSERT_TRUE(save_cli->wait_for_service(std::chrono::seconds(2)));
  auto fut = save_cli->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  for (int i = 0; i < 50; ++i) {
    if (fut.wait_for(std::chrono::milliseconds(20)) == std::future_status::ready) {
      break;
    }
    exec.spin_some();
  }
  ASSERT_EQ(fut.wait_for(std::chrono::milliseconds(10)), std::future_status::ready);
  const auto resp = fut.get();
  EXPECT_TRUE(resp->success) << resp->message;

  sloc::OccupancyGrid saved;
  std::string err;
  EXPECT_TRUE(sloc::load_map_yaml(out_base + ".yaml", saved, err)) << err;
  EXPECT_GT(saved.width, 10);
  EXPECT_GT(saved.height, 10);

  ASSERT_TRUE(session_cli->wait_for_service(std::chrono::seconds(2)));
  auto sfut = session_cli->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  for (int i = 0; i < 50; ++i) {
    if (sfut.wait_for(std::chrono::milliseconds(20)) == std::future_status::ready) {
      break;
    }
    exec.spin_some();
  }
  ASSERT_EQ(sfut.wait_for(std::chrono::milliseconds(10)), std::future_status::ready);
  const auto sresp = sfut.get();
  EXPECT_TRUE(sresp->success) << sresp->message;
  EXPECT_TRUE(std::filesystem::exists(out_session));

  EXPECT_EQ(
    mapper->deactivate().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  EXPECT_EQ(
    mapper->cleanup().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);

  std::error_code ec;
  std::filesystem::remove(out_base + ".yaml", ec);
  std::filesystem::remove(out_base + ".pgm", ec);
  std::filesystem::remove(out_session, ec);
}

TEST_F(MapperNodeTest, MultiThreadedPublishAndResetRaceSafe)
{
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
    rclcpp::Parameter("autostart", false),
    rclcpp::Parameter("tf_broadcast", false),
    rclcpp::Parameter("map_publish_period_s", 0.05),
    rclcpp::Parameter("submap_num_scans", 8),
    rclcpp::Parameter("async_loop_closure", true),
  });

  auto mapper = std::make_shared<sloc::MapperNode>(opts);
  ASSERT_EQ(
    mapper->configure().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(
    mapper->activate().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE);

  auto helper = std::make_shared<rclcpp::Node>("test_mapper_mt_helper");
  auto scan_pub = helper->create_publisher<sensor_msgs::msg::LaserScan>(
    "scan", rclcpp::SensorDataQoS());
  auto odom_pub = helper->create_publisher<nav_msgs::msg::Odometry>(
    "odom", rclcpp::SensorDataQoS());
  std::atomic<int> map_msgs{0};
  auto map_sub = helper->create_subscription<nav_msgs::msg::OccupancyGrid>(
    "map", rclcpp::QoS(1).transient_local().reliable(),
    [&](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
      if (msg && msg->info.width > 0 && msg->info.height > 0) {
        map_msgs.fetch_add(1, std::memory_order_relaxed);
      }
    });
  auto opt_cli = helper->create_client<std_srvs::srv::Trigger>("mapper/optimize_graph");
  auto reset_cli = helper->create_client<std_srvs::srv::Trigger>("mapper/reset");

  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 4);
  exec.add_node(mapper->get_node_base_interface());
  exec.add_node(helper);
  std::thread spin_thread([&]() {
    exec.spin();
  });

  ASSERT_TRUE(opt_cli->wait_for_service(std::chrono::seconds(2)));
  ASSERT_TRUE(reset_cli->wait_for_service(std::chrono::seconds(2)));

  const auto world = sloc::sim::make_warehouse(0.05);
  std::mt19937 rng(77);
  sloc::sim::ScanSimConfig scfg;
  scfg.beams = 180;
  for (int round = 0; round < 2; ++round) {
    for (int i = 0; i < 12; ++i) {
      const sloc::Pose2 p(3.0 + 0.15 * i, 3.0, 0.03 * i);
      const auto stamp = helper->now();
      nav_msgs::msg::Odometry om;
      om.header.stamp = stamp;
      om.header.frame_id = "odom";
      om.child_frame_id = "base_link";
      om.pose.pose.position.x = p.x;
      om.pose.pose.position.y = p.y;
      om.pose.pose.orientation.z = std::sin(0.5 * p.theta);
      om.pose.pose.orientation.w = std::cos(0.5 * p.theta);
      odom_pub->publish(om);

      const auto s = sloc::sim::make_scan(world, p, scfg, rng);
      sensor_msgs::msg::LaserScan ls;
      ls.header.stamp = stamp;
      ls.header.frame_id = "base_link";
      ls.angle_min = static_cast<float>(-sloc::kPi);
      ls.angle_max = static_cast<float>(sloc::kPi);
      ls.angle_increment = static_cast<float>(sloc::kTwoPi / 180.0);
      ls.range_min = 0.1f;
      ls.range_max = 12.0f;
      ls.ranges.assign(180, std::numeric_limits<float>::infinity());
      for (const auto & pt : s.points) {
        const double ang = std::atan2(pt.y(), pt.x());
        const int idx = static_cast<int>(std::floor((ang + sloc::kPi) / (sloc::kTwoPi / 180.0)));
        if (idx >= 0 && idx < 180) {
          ls.ranges[static_cast<std::size_t>(idx)] = static_cast<float>(pt.norm());
        }
      }
      scan_pub->publish(ls);
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    auto opt_fut = opt_cli->async_send_request(
      std::make_shared<std_srvs::srv::Trigger::Request>());
    auto rst_fut = reset_cli->async_send_request(
      std::make_shared<std_srvs::srv::Trigger::Request>());
    ASSERT_EQ(opt_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    ASSERT_EQ(rst_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(rst_fut.get()->success);
  }

  exec.cancel();
  spin_thread.join();
  EXPECT_GE(map_msgs.load(std::memory_order_relaxed), 1);

  EXPECT_EQ(
    mapper->deactivate().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  EXPECT_EQ(
    mapper->cleanup().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);
}


TEST_F(MapperNodeTest, DestroyWhileActiveCleansUpSafely)
{
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
    rclcpp::Parameter("autostart", false),
    rclcpp::Parameter("tf_broadcast", false),
    rclcpp::Parameter("map_publish_period_s", 0.2),
    rclcpp::Parameter("enable_resource_governor", false),
  });

  auto mapper = std::make_shared<sloc::MapperNode>(opts);
  ASSERT_EQ(
    mapper->configure().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(
    mapper->activate().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE);

  // Destroy without explicit deactivate/cleanup: destructor must reset timers and pipeline cleanly.
  mapper.reset();
  SUCCEED();
}

}  // namespace
