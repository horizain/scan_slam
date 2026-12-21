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
// LocalizerNode —— ROS 2 生命周期节点（可组合，Nav2 对齐）
//
// 核心算法编排统一委托给零 ROS 依赖的 sloc::LocalizerPipeline，本类仅负责
// ROS 2 生命周期、参数管理、话题/服务适配、TF2 外参/里程计查询与诊断发布。
// ============================================================================
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// ROS 2 headers
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/empty.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "scan_slam/localizer/localizer_pipeline.hpp"

namespace sloc {

class LocalizerNode : public rclcpp_lifecycle::LifecycleNode {
 public:
  explicit LocalizerNode(const rclcpp::NodeOptions& opts);
  ~LocalizerNode() override;

  // 生命周期回调
  CallbackReturn on_configure(const rclcpp_lifecycle::State&) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State&) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State&) override;
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State&) override;
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State&) override;

 private:
  struct OutputSnapshot {
    CoreOutput out;
    Pose2 map_to_odom;
    bool publish_tf{false};
    bool fine_on{false};
    bool odom_stale{false};
    bool tf_broadcast{true};
    double transform_tolerance{0.1};
    std::string map_frame;
    std::string odom_frame;
    std::string base_frame;
    std::vector<Pose2> hypotheses;
    double scan_ms{0.0};
    double match_cpu_ms{0.0};
    double global_cpu_ms{0.0};
    double mapbuild_cpu_ms{0.0};
    double gyro_bias{0.0};
    bool worker_busy{false};
    std::uint64_t worker_completed{0};
    std::uint64_t worker_dropped{0};
    std::size_t blackbox_dumps{0};
    bool governor_enabled{false};
    gov::GovernorStatus governor_status{};
    std::string map_hash;
    std::string active_zones;
    bool last_map_load_ok{true};
    std::string last_map_load_error;
    OnlineCalibStatus calib{};
  };

  // 工具方法
  static double quatToYaw(const geometry_msgs::msg::Quaternion& q);
  static bool isValidMatcherName(const std::string& name);
  Pose2 odomToPose(const nav_msgs::msg::Odometry& m) const;
  PipelineConfig buildPipelineConfigLocked() const;
  std::shared_ptr<LocalizerPipeline> getPipeline() const;

  // 参数声明、读取、校验与动态更新（实现位于 src/localizer_node_params.cpp）
  void declareParameters();
  bool readAndValidateParameters();
  rcl_interfaces::msg::SetParametersResult onSetParameters(
      const std::vector<rclcpp::Parameter>& params);

  // 资源统一清理（cleanup / shutdown / configure 失败回滚共用）
  void resetResources();

  // 统一建图与切图入口（委托 LocalizerPipeline 锁外构场与原子交换）
  bool applyMap(std::shared_ptr<OccupancyGrid> grid, bool keep_pose,
                const std::string& map_yaml_hint = "");
  bool loadMapFromYaml(const std::string& yaml_path);
  bool loadMapFromSsmap(const std::string& ssmap_path);

  // Odom 查询：优先 TF2，回退 LocalizerPipeline 插值缓冲
  bool lookupOdomAt(const rclcpp::Time& stamp, Pose2& out, bool& stale);

  // 回调
  void onMap(const nav_msgs::msg::OccupancyGrid::SharedPtr msg);
  void onOdom(const nav_msgs::msg::Odometry::SharedPtr msg);
  void onImu(const sensor_msgs::msg::Imu::SharedPtr msg);
  void onMapPath(const std_msgs::msg::String::SharedPtr msg);
  void onHypotheses(const geometry_msgs::msg::PoseArray::SharedPtr msg);
  void onScan(const sensor_msgs::msg::LaserScan::SharedPtr msg);
  void onSecondaryScan(std::size_t idx, const sensor_msgs::msg::LaserScan::SharedPtr msg);
  bool parseLaserScan(const sensor_msgs::msg::LaserScan& msg, bool populate_origins, Scan& out_scan,
                      rclcpp::Time& out_stamp, bool require_tf = false);
  void onInitialPose(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg);
  void onGlobalRelocalize(const std_srvs::srv::Trigger::Request::SharedPtr req,
                          std_srvs::srv::Trigger::Response::SharedPtr res);
  void onSetFineMode(const std_srvs::srv::SetBool::Request::SharedPtr req,
                     std_srvs::srv::SetBool::Response::SharedPtr res);
  void onNoMotionUpdate(const std_srvs::srv::Empty::Request::SharedPtr req,
                        std_srvs::srv::Empty::Response::SharedPtr res);
  void onTfKeepaliveTimer();
  void onWatchdogTimer();

  // 构造快照并在锁外发布 TF / 位姿 / 诊断 / 假设
  OutputSnapshot buildSnapshot(const LocalizerPipeline& pipe, const CoreOutput& out,
                               bool odom_stale, double scan_ms = 0.0) const;
  void publishOutputs(const OutputSnapshot& snap, const rclcpp::Time& stamp);

  // ---------- 生命周期与并发 ----------
  std::atomic<bool> active_{false};
  // 锁序约定（防死锁）：若需同时持锁，始终先 state_mtx_ 后 sensor_mtx_；
  // 高频 onOdom/onImu 仅短暂持 sensor_mtx_ 获取 pipeline 句柄，绝不阻塞于 onScan。
  mutable std::mutex state_mtx_;
  mutable std::mutex sensor_mtx_;
  rclcpp::CallbackGroup::SharedPtr sensor_cb_group_;
  rclcpp::CallbackGroup::SharedPtr work_cb_group_;
  rclcpp::CallbackGroup::SharedPtr watchdog_cb_group_;

  // ---------- 参数 ----------
  std::string map_topic_{"map"};
  std::string scan_topic_{"scan"};
  std::vector<std::string> scan_topics_{};
  double multi_scan_sync_window_s_{0.15};
  std::string odom_topic_{"odom"};
  std::string imu_topic_{"imu"};
  std::string initialpose_topic_{"initialpose"};
  std::string pose_topic_{"localizer/pose"};
  std::string status_topic_{"localizer/status"};
  std::string hypotheses_topic_{"localizer/hypotheses"};
  std::string global_hypotheses_topic_{"localizer/global_hypotheses"};
  std::string map_path_topic_{"localizer/map_path"};
  std::string global_relocalize_service_{"localizer/global_relocalize"};
  std::string set_fine_mode_service_{"localizer/set_fine_mode"};
  std::string nomotion_update_service_{"localizer/nomotion_update"};
  std::string load_map_service_{"localizer/load_map"};
  bool enable_bond_{false};

  std::string base_frame_{"base_link"};
  std::string odom_frame_{"odom"};
  std::string map_frame_{"map"};
  std::string matcher_name_{"composed"};
  double likelihood_sigma_{0.20};
  double ndt_voxel_{0.5};
  bool use_global_search_{true};
  bool global_async_{true};
  int global_beams_subsample_{3};
  double global_max_time_ms_{250.0};
  bool enable_bev_global_recall_{true};
  int global_worker_nice_{10};
  std::vector<int> global_worker_cpu_affinity_{};
  double global_retry_cooldown_s_{1.5};
  double global_retry_move_m_{0.15};
  bool blackbox_enabled_{false};
  bool enable_resource_governor_{true};
  bool governor_dry_run_{false};
  int governor_interval_ms_{1000};
  bool governor_only_current_process_{true};
  bool enable_active_shedding_{true};
  bool governor_enable_external_monitor_{true};
  bool governor_enable_core_audit_{true};
  bool governor_require_exclusive_core_{false};
  std::vector<int> governor_expected_exclusive_cpus_{};
  double governor_core_stolen_warn_pct_{10.0};
  bool lock_memory_{false};
  int rt_sched_fifo_priority_{0};
  std::string blackbox_output_dir_{"/tmp/scan_localizer_blackbox"};
  std::string pose_persist_path_{};
  std::string semantic_zones_path_{};
  std::string control_socket_path_{};
  bool semantic_zones_strict_hash_{false};
  double pose_persist_interval_s_{15.0};
  double transform_tolerance_{0.1};
  bool tf_broadcast_{true};
  double tf_publish_rate_{10.0};
  double tf_lookup_timeout_{0.05};
  int scan_subsample_{1};
  int min_scan_points_{10};
  double range_max_{0.0};  // 0 = 用消息自带 range_max
  double scan_self_crop_radius_{0.0};
  double scan_outlier_radius_{0.0};
  std::atomic<double> max_imu_dt_{0.5};
  double odom_timeout_{1.0};
  double scan_timeout_{0.0};
  double laser_x_{0.0};
  double laser_y_{0.0};
  double laser_theta_{0.0};
  bool use_imu_tilt_compensation_{false};
  double tilt_min_z_{-0.15};
  double tilt_max_z_{2.0};
  bool online_calib_enabled_{false};
  double online_calib_max_odom_scale_err_{0.05};
  double online_calib_max_ext_xy_m_{0.03};
  double online_calib_max_ext_yaw_deg_{1.5};
  bool map_keep_pose_{true};
  bool map_release_before_load_{false};
  int map_max_pool_levels_{8};
  int map_max_memory_mb_{0};
  std::string map_yaml_{};
  std::string map_ssmap_{};

  // ---------- 核心编排与少量 ROS 侧状态 ----------
  CoreConfig core_cfg_{};
  std::shared_ptr<LocalizerPipeline> pipeline_;
  bool has_imu_tilt_{false};
  double imu_roll_{0.0};
  double imu_pitch_{0.0};

  struct SecondaryScanCache {
    Scan scan;
    double stamp_s{0.0};
    bool valid{false};
  };
  std::vector<SecondaryScanCache> secondary_scans_;

  bool has_scan_received_{false};
  bool scan_timed_out_{false};
  rclcpp::Time last_scan_rx_stamp_{0, 0, RCL_ROS_TIME};

  // ---------- ROS 实体 ----------
  rclcpp::TimerBase::SharedPtr autostart_timer_;
  rclcpp::TimerBase::SharedPtr tf_keepalive_timer_;
  rclcpp::TimerBase::SharedPtr watchdog_timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr
      pose_pub_;
  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      status_pub_;
  mutable std::mutex ros_handles_mtx_;
  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseArray>::SharedPtr hypotheses_pub_;

  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr> secondary_scan_subs_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr map_path_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr hyp_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initpose_sub_;

  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr global_srv_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr fine_srv_;
  rclcpp::Service<std_srvs::srv::Empty>::SharedPtr nomotion_srv_;
  // 可选依赖（bondcpp / nav2_msgs）统一收口至不透明成员，确保公开类布局与宏开关无关
  struct OptionalDeps;
  std::unique_ptr<OptionalDeps> opt_deps_;
};

}  // namespace sloc
