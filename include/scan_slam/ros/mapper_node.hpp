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
// MapperNode —— ROS 2 Jazzy 生命周期建图组件节点（与 LocalizerNode 对称）
//
// 算法编排全部委托给零 ROS 依赖的 sloc::MapperPipeline，本节点负责：
//   · Lifecycle 生命周期管理（支持 Nav2 lifecycle_manager 或 autostart）；
//   · /scan、/odom、/imu 订阅与 TF2 3D 外参投影；
//   · /map (transient_local) 定时发布、/mapper/pose、/mapper/status 与 map→odom TF；
//   · mapper/save_map、mapper/optimize_graph、mapper/reset 服务与路径话题触发保存。
// ============================================================================
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "scan_slam/mapper/mapper_pipeline.hpp"

namespace sloc
{

class MapperNode : public rclcpp_lifecycle::LifecycleNode
{
public:
  explicit MapperNode(const rclcpp::NodeOptions & opts);
  ~MapperNode() override;

  CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State &) override;
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State &) override;

private:
  static double quatToYaw(const geometry_msgs::msg::Quaternion & q);
  static Pose2 odomToPose(const nav_msgs::msg::Odometry & msg);

  void declareParameters();
  bool readParameters();
  bool buildPipelineConfig(MapperPipelineConfig & out) const;

  struct SecondaryScanCache
  {
    Scan scan;
    std::vector<double> rel_times;
    double stamp_s{0.0};
    bool valid{false};
  };

  bool parseLaserScan(
    const sensor_msgs::msg::LaserScan & msg,
    bool require_tf,
    Scan & out_scan,
    std::vector<double> & out_rel_times) const;
  void onScan(const sensor_msgs::msg::LaserScan::SharedPtr msg);
  void onSecondaryScan(std::size_t idx, const sensor_msgs::msg::LaserScan::SharedPtr msg);
  void onOdom(const nav_msgs::msg::Odometry::SharedPtr msg);
  void onImu(const sensor_msgs::msg::Imu::SharedPtr msg);
  void onSaveMapPath(const std_msgs::msg::String::SharedPtr msg);

  void onSaveMapSrv(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> req,
    std::shared_ptr<std_srvs::srv::Trigger::Response> res);
  void onSaveSessionSrv(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> req,
    std::shared_ptr<std_srvs::srv::Trigger::Response> res);
  void onOptimizeSrv(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> req,
    std::shared_ptr<std_srvs::srv::Trigger::Response> res);
  void onResetSrv(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> req,
    std::shared_ptr<std_srvs::srv::Trigger::Response> res);

  void publishMap();
  void publishPoseAndStatus(const rclcpp::Time & stamp, const MapperUpdate & upd);
  void broadcastMapToOdom(const rclcpp::Time & stamp, const Pose2 & map_to_odom);
  void resetResources();
  void onTfKeepalive();
  void onWatchdogTimer();

  // 节点参数
  bool autostart_{false};
  bool enable_bond_{false};
  std::string map_frame_{"map"};
  std::string odom_frame_{"odom"};
  std::string base_frame_{"base_link"};
  double laser_x_{0.0};
  double laser_y_{0.0};
  double laser_theta_{0.0};
  bool tf_broadcast_{true};
  double transform_tolerance_{0.1};
  double tf_publish_rate_{10.0};
  double tf_lookup_timeout_{0.05};
  double map_publish_period_s_{2.0};
  mutable std::mutex map_publish_mtx_;
  std::atomic<std::uint64_t> map_generation_{1};
  std::uint64_t last_published_map_generation_{0};
  std::uint64_t last_published_map_version_{0};
  double scan_timeout_{5.0};
  std::string save_map_path_{"/tmp/scan_mapper_map"};
  std::string save_session_path_{"/tmp/scan_mapper_session.ssmap"};
  std::string load_session_path_;
  int min_scan_points_{10};
  std::vector<std::string> scan_topics_;
  double multi_scan_sync_window_s_{0.15};

  MapperPipelineConfig pipe_cfg_{};

  std::atomic<bool> active_{false};
  mutable std::mutex pipeline_mtx_;
  std::shared_ptr<MapperPipeline> pipeline_;

  mutable std::mutex tf_cache_mtx_;
  bool has_tf_cache_{false};
  Pose2 cached_map_to_odom_{};
  bool has_scan_received_{false};
  bool scan_timed_out_{false};
  rclcpp::Time last_scan_rx_stamp_{0, 0, RCL_ROS_TIME};

  rclcpp::CallbackGroup::SharedPtr sensor_cb_group_;
  rclcpp::CallbackGroup::SharedPtr work_cb_group_;
  rclcpp::CallbackGroup::SharedPtr map_pub_cb_group_;
  rclcpp::CallbackGroup::SharedPtr tf_cb_group_;
  rclcpp::CallbackGroup::SharedPtr watchdog_cb_group_;

  mutable std::mutex ros_handles_mtx_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

  rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_pub_;
  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
    status_pub_;

  mutable std::mutex secondary_scans_mtx_;
  std::vector<SecondaryScanCache> secondary_scans_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr> secondary_scan_subs_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr save_path_sub_;

  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr save_map_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr save_session_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr optimize_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;

  rclcpp::TimerBase::SharedPtr map_timer_;
  rclcpp::TimerBase::SharedPtr tf_timer_;
  rclcpp::TimerBase::SharedPtr watchdog_timer_;
  rclcpp::TimerBase::SharedPtr autostart_timer_;
  // 可选依赖（bondcpp）统一收口至不透明成员，确保公开类布局与宏开关无关
  struct OptionalDeps;
  std::unique_ptr<OptionalDeps> opt_deps_;
};

}  // namespace sloc
