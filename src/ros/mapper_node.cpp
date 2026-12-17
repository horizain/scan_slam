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

#include "scan_slam/ros/mapper_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <utility>

#ifdef SLOC_HAS_BOND
#include <bondcpp/bond.hpp>
#endif
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <lifecycle_msgs/msg/state.hpp>
#include <tf2/exceptions.hpp>
#include <tf2/time.hpp>
#include <tf2_ros/create_timer_ros.hpp>

#include "Eigen/Geometry"
#include "scan_slam/common/version.hpp"
#include "scan_slam/ros/ros_diag_helper.hpp"
#include "service_qos.hpp"

namespace sloc {

struct MapperNode::OptionalDeps {
#ifdef SLOC_HAS_BOND
  std::unique_ptr<bond::Bond> bond;
#endif
};

MapperNode::MapperNode(const rclcpp::NodeOptions& opts)
    : rclcpp_lifecycle::LifecycleNode("scan_mapper", opts),
      opt_deps_(std::make_unique<OptionalDeps>()) {
  declareParameters();
  sensor_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  work_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  map_pub_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  autostart_ = get_parameter("autostart").as_bool();

  if (autostart_) {
    autostart_timer_ = create_wall_timer(std::chrono::milliseconds(50), [this]() {
      if (autostart_timer_) {
        autostart_timer_->cancel();
      }
      if (get_current_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED) {
        if (configure().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
          (void)activate();
        }
      }
    });
  }
}

MapperNode::~MapperNode() = default;

double MapperNode::quatToYaw(const geometry_msgs::msg::Quaternion& q) {
  const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
  const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  return std::atan2(siny_cosp, cosy_cosp);
}

Pose2 MapperNode::odomToPose(const nav_msgs::msg::Odometry& msg) {
  return Pose2(msg.pose.pose.position.x, msg.pose.pose.position.y,
               quatToYaw(msg.pose.pose.orientation));
}

void MapperNode::declareParameters() {
  declare_parameter<bool>("autostart", false);
  declare_parameter<bool>("enable_bond", false);
  declare_parameter<std::string>("map_frame", "map");
  declare_parameter<std::string>("odom_frame", "odom");
  declare_parameter<std::string>("base_frame", "base_link");
  declare_parameter<double>("laser_x", 0.0);
  declare_parameter<double>("laser_y", 0.0);
  declare_parameter<double>("laser_theta", 0.0);
  declare_parameter<bool>("tf_broadcast", true);
  declare_parameter<double>("transform_tolerance", 0.1);
  declare_parameter<double>("tf_publish_rate", 10.0);
  declare_parameter<double>("tf_lookup_timeout", 0.05);
  declare_parameter<double>("map_publish_period_s", 2.0);
  declare_parameter<double>("scan_timeout", 5.0);
  declare_parameter<std::string>("save_map_path", "/tmp/scan_mapper_map");
  declare_parameter<std::string>("save_session_path", "/tmp/scan_mapper_session.ssmap");
  declare_parameter<std::string>("load_session_path", "");
  declare_parameter<int>("min_scan_points", 10);
  declare_parameter<std::vector<std::string>>("scan_topics", std::vector<std::string>{});
  declare_parameter<double>("multi_scan_sync_window_s", 0.15);

  // Submap 与前端参数
  declare_parameter<double>("resolution", 0.05);
  declare_parameter<double>("hit_prob", 0.65);
  declare_parameter<double>("miss_prob", 0.40);
  declare_parameter<double>("max_ray_range", 25.0);
  declare_parameter<double>("max_free_ray_range", 0.0);
  declare_parameter<int>("submap_num_scans", 45);
  declare_parameter<double>("keyframe_dist_m", 0.25);
  declare_parameter<double>("keyframe_ang_rad", 0.15);
  declare_parameter<int>("scan_subsample", 1);

  // 传感器滤波与 IMU 融合
  declare_parameter<double>("self_crop_radius", 0.0);
  declare_parameter<double>("range_max", 0.0);
  declare_parameter<double>("outlier_radius", 0.0);
  declare_parameter<bool>("use_imu", false);
  declare_parameter<bool>("use_continuous_time_frontend", false);
  declare_parameter<double>("ct_knot_dt_s", 0.05);
  declare_parameter<bool>("ct_estimate_time_offset", false);
  declare_parameter<int>("ct_window_size", 1);
  declare_parameter<double>("ct_odom_vel_weight", 10.0);
  declare_parameter<bool>("use_intensity_frontend", false);
  declare_parameter<bool>("use_intensity_loop", false);
  declare_parameter<int>("intensity_loop_max_features", 48);
  declare_parameter<int>("intensity_loop_max_candidates", 3);
  declare_parameter<std::string>("control_socket_path", "");
  declare_parameter<bool>("blackbox_enabled", false);
  declare_parameter<bool>("enable_resource_governor", true);
  declare_parameter<bool>("governor_dry_run", false);
  declare_parameter<int>("governor_interval_ms", 1000);
  declare_parameter<bool>("governor_only_current_process", true);
  declare_parameter<bool>("enable_active_shedding", true);
  declare_parameter<bool>("governor_enable_external_monitor", true);
  declare_parameter<bool>("governor_enable_core_audit", true);
  declare_parameter<bool>("governor_require_exclusive_core", false);
  declare_parameter<std::vector<int64_t>>("governor_expected_exclusive_cpus",
                                          std::vector<int64_t>{});
  declare_parameter<double>("governor_core_stolen_warn_pct", 10.0);
  declare_parameter<std::string>("blackbox_output_dir", "/tmp/scan_mapper_blackbox");
  declare_parameter<bool>("auto_record_enabled", true);
  declare_parameter<std::string>("auto_record_dir", "/tmp/scan_mapper_recordings");
  declare_parameter<int>("auto_record_max_files", 5);
  declare_parameter<int>("auto_record_max_file_mb", 0);
  declare_parameter<int>("auto_record_max_total_mb", 512);
  declare_parameter<bool>("auto_record_compress_rotated", true);
  declare_parameter<bool>("enable_tilt_projection", false);
  declare_parameter<double>("imu_bias_alpha", 0.08);
  declare_parameter<double>("odom_timeout", 1.0);
  declare_parameter<double>("max_imu_dt", 0.5);

  // 配准、各向异性先验融合与闭环参数
  declare_parameter<double>("match_window_lin", 0.20);
  declare_parameter<double>("match_window_ang", 0.15);
  declare_parameter<double>("min_match_score", 0.35);
  declare_parameter<double>("min_match_inlier_ratio", 0.05);
  declare_parameter<double>("min_write_overlap_ratio", 0.15);
  declare_parameter<bool>("use_anisotropic_prior_fusion", true);
  declare_parameter<double>("prior_trans_var", 2.5e-3);
  declare_parameter<double>("prior_rot_var", 1.5e-3);
  declare_parameter<bool>("enable_loop_closure", true);
  declare_parameter<bool>("async_loop_closure", true);
  declare_parameter<int>("loop_min_submap_gap", 2);
  declare_parameter<double>("loop_search_radius_m", 8.0);
  declare_parameter<double>("loop_window_lin", 1.5);
  declare_parameter<double>("loop_window_ang", 0.45);
  declare_parameter<double>("loop_min_score", 0.58);
  declare_parameter<double>("loop_min_inlier_ratio", 0.55);
  declare_parameter<double>("loop_min_visibility", 0.65);
  declare_parameter<double>("loop_max_cov_eig", 0.50);
  declare_parameter<int>("loop_check_every_n_keyframes", 3);
  declare_parameter<int>("loop_max_local_candidates", 6);
  declare_parameter<int>("global_loop_max_candidates", 3);
  declare_parameter<double>("global_loop_max_time_ms", 60.0);
  declare_parameter<int>("loop_max_edges_per_check", 2);
  declare_parameter<double>("loop_map_resolution_m", 0.05);
  declare_parameter<bool>("enable_coarse_loop_field", false);
  declare_parameter<int>("max_cached_loop_fields", 16);
  declare_parameter<bool>("final_map_reproject", false);
  declare_parameter<double>("reproj_max_free_ray_range", 8.0);
  declare_parameter<double>("reproj_max_hit_range", 9.5);
  declare_parameter<double>("reproj_grazing_angle_deg", 75.0);
  declare_parameter<int>("reproj_min_occ_hits", 2);
  declare_parameter<bool>("enable_map_auto_align", false);
  declare_parameter<bool>("enable_imu_scale_guard", true);
  declare_parameter<bool>("enable_joint_calib_opt", false);
  declare_parameter<bool>("enable_frontend_ieskf", false);
  declare_parameter<bool>("enable_local_fixed_lag_smoother", false);
  declare_parameter<int>("local_smoother_window_size", 6);
  declare_parameter<bool>("local_smoother_use_direct_tsdf", true);
  declare_parameter<double>("straight_yaw_bias_alarm_deg_per_100m", 1.5);
  declare_parameter<bool>("enable_dynamic_filter", true);
  declare_parameter<std::vector<int64_t>>("loop_worker_cpu_affinity", std::vector<int64_t>{});
  declare_parameter<int>("loop_worker_nice", 10);
}

void MapperNode::readParameters() {
  map_frame_ = get_parameter("map_frame").as_string();
  odom_frame_ = get_parameter("odom_frame").as_string();
  base_frame_ = get_parameter("base_frame").as_string();
  laser_x_ = get_parameter("laser_x").as_double();
  laser_y_ = get_parameter("laser_y").as_double();
  laser_theta_ = get_parameter("laser_theta").as_double();
  tf_broadcast_ = get_parameter("tf_broadcast").as_bool();
  transform_tolerance_ = std::max(0.0, get_parameter("transform_tolerance").as_double());
  tf_publish_rate_ = std::max(0.0, get_parameter("tf_publish_rate").as_double());
  tf_lookup_timeout_ = std::max(0.0, get_parameter("tf_lookup_timeout").as_double());
  enable_bond_ = get_parameter("enable_bond").as_bool();
  map_publish_period_s_ = std::max(0.2, get_parameter("map_publish_period_s").as_double());
  scan_timeout_ = get_parameter("scan_timeout").as_double();
  save_map_path_ = get_parameter("save_map_path").as_string();
  save_session_path_ = get_parameter("save_session_path").as_string();
  load_session_path_ = get_parameter("load_session_path").as_string();
  min_scan_points_ = std::max(5, static_cast<int>(get_parameter("min_scan_points").as_int()));
  scan_topics_ = get_parameter("scan_topics").as_string_array();
  multi_scan_sync_window_s_ = std::max(0.01, get_parameter("multi_scan_sync_window_s").as_double());
  pipe_cfg_ = buildPipelineConfig();
}

MapperPipelineConfig MapperNode::buildPipelineConfig() const {
  MapperPipelineConfig cfg;
  cfg.core.submap.resolution = std::max(0.01, get_parameter("resolution").as_double());
  cfg.core.submap.hit_prob = get_parameter("hit_prob").as_double();
  cfg.core.submap.miss_prob = get_parameter("miss_prob").as_double();
  cfg.core.submap.max_ray_range = get_parameter("max_ray_range").as_double();
  cfg.core.submap.max_free_ray_range = get_parameter("max_free_ray_range").as_double();
  cfg.core.submap_num_scans = static_cast<int>(get_parameter("submap_num_scans").as_int());
  cfg.core.keyframe_dist_m = get_parameter("keyframe_dist_m").as_double();
  cfg.core.keyframe_ang_rad = get_parameter("keyframe_ang_rad").as_double();
  cfg.core.scan_subsample = static_cast<int>(get_parameter("scan_subsample").as_int());

  cfg.core.scan_filter.self_crop_radius = get_parameter("self_crop_radius").as_double();
  cfg.core.scan_filter.range_max = get_parameter("range_max").as_double();
  cfg.core.scan_filter.outlier_radius = get_parameter("outlier_radius").as_double();

  cfg.core.use_imu = get_parameter("use_imu").as_bool();
  cfg.core.use_continuous_time_frontend = get_parameter("use_continuous_time_frontend").as_bool();
  cfg.core.ct_frontend.knot_dt_s = get_parameter("ct_knot_dt_s").as_double();
  cfg.core.ct_frontend.estimate_time_offset = get_parameter("ct_estimate_time_offset").as_bool();
  cfg.core.ct_frontend.window_size =
      std::clamp(static_cast<int>(get_parameter("ct_window_size").as_int()), 1, 5);
  cfg.core.ct_frontend.odom_vel_weight =
      std::max(0.0, get_parameter("ct_odom_vel_weight").as_double());
  cfg.core.use_intensity_frontend = get_parameter("use_intensity_frontend").as_bool();
  cfg.core.use_intensity_loop = get_parameter("use_intensity_loop").as_bool();
  cfg.core.intensity_loop.max_features_per_submap =
      static_cast<int>(get_parameter("intensity_loop_max_features").as_int());
  cfg.core.intensity_loop.max_candidates =
      static_cast<int>(get_parameter("intensity_loop_max_candidates").as_int());
  cfg.control_socket_path = get_parameter("control_socket_path").as_string();
  cfg.blackbox.enabled = get_parameter("blackbox_enabled").as_bool();
  cfg.enable_resource_governor = get_parameter("enable_resource_governor").as_bool();
  cfg.governor.dry_run = get_parameter("governor_dry_run").as_bool();
  cfg.governor.interval_ms = static_cast<int>(get_parameter("governor_interval_ms").as_int());
  cfg.governor.only_current_process = get_parameter("governor_only_current_process").as_bool();
  cfg.enable_active_shedding = get_parameter("enable_active_shedding").as_bool();
  cfg.governor.enable_external_monitor =
      get_parameter("governor_enable_external_monitor").as_bool();
  cfg.governor.enable_core_audit = get_parameter("governor_enable_core_audit").as_bool();
  cfg.governor.require_exclusive_core = get_parameter("governor_require_exclusive_core").as_bool();
  for (int64_t cpu : get_parameter("governor_expected_exclusive_cpus").as_integer_array()) {
    if (cpu >= 0 && cpu <= 1023) {
      cfg.governor.expected_exclusive_cpus.push_back(static_cast<int>(cpu));
    }
  }
  cfg.governor.core_stolen_warn_pct = get_parameter("governor_core_stolen_warn_pct").as_double();
  cfg.blackbox.output_dir = get_parameter("blackbox_output_dir").as_string();
  cfg.blackbox.role = "mapper";
  cfg.auto_record.enabled = get_parameter("auto_record_enabled").as_bool();
  cfg.auto_record.output_dir = get_parameter("auto_record_dir").as_string();
  cfg.auto_record.max_files = static_cast<std::size_t>(
      std::max<int64_t>(0, get_parameter("auto_record_max_files").as_int()));
  cfg.auto_record.max_file_mb = static_cast<std::size_t>(
      std::max<int64_t>(0, get_parameter("auto_record_max_file_mb").as_int()));
  cfg.auto_record.max_total_mb = static_cast<std::size_t>(
      std::max<int64_t>(0, get_parameter("auto_record_max_total_mb").as_int()));
  cfg.auto_record.compress_rotated = get_parameter("auto_record_compress_rotated").as_bool();
  cfg.core.enable_tilt_projection = get_parameter("enable_tilt_projection").as_bool();
  cfg.core.imu_bias_alpha = get_parameter("imu_bias_alpha").as_double();
  cfg.odom_timeout_s = get_parameter("odom_timeout").as_double();
  cfg.max_imu_dt_s = get_parameter("max_imu_dt").as_double();

  cfg.core.match_window_lin = get_parameter("match_window_lin").as_double();
  cfg.core.match_window_ang = get_parameter("match_window_ang").as_double();
  cfg.core.min_match_score = get_parameter("min_match_score").as_double();
  cfg.core.min_match_inlier_ratio = get_parameter("min_match_inlier_ratio").as_double();
  cfg.core.min_write_overlap_ratio = get_parameter("min_write_overlap_ratio").as_double();
  cfg.core.use_anisotropic_prior_fusion = get_parameter("use_anisotropic_prior_fusion").as_bool();
  cfg.core.prior_trans_var = get_parameter("prior_trans_var").as_double();
  cfg.core.prior_rot_var = get_parameter("prior_rot_var").as_double();

  cfg.core.enable_loop_closure = get_parameter("enable_loop_closure").as_bool();
  cfg.core.async_loop_closure = get_parameter("async_loop_closure").as_bool();
  cfg.core.loop_min_submap_gap = static_cast<int>(get_parameter("loop_min_submap_gap").as_int());
  cfg.core.loop_search_radius_m = get_parameter("loop_search_radius_m").as_double();
  cfg.core.loop_window_lin = get_parameter("loop_window_lin").as_double();
  cfg.core.loop_window_ang = get_parameter("loop_window_ang").as_double();
  cfg.core.loop_min_score = get_parameter("loop_min_score").as_double();
  cfg.core.loop_min_inlier_ratio = get_parameter("loop_min_inlier_ratio").as_double();
  cfg.core.loop_min_visibility = get_parameter("loop_min_visibility").as_double();
  cfg.core.loop_max_cov_eig = get_parameter("loop_max_cov_eig").as_double();
  cfg.core.loop_check_every_n_keyframes =
      static_cast<int>(get_parameter("loop_check_every_n_keyframes").as_int());
  cfg.core.loop_max_local_candidates =
      static_cast<int>(get_parameter("loop_max_local_candidates").as_int());
  cfg.core.global_loop_max_candidates =
      static_cast<int>(get_parameter("global_loop_max_candidates").as_int());
  cfg.core.global_loop_max_time_ms = get_parameter("global_loop_max_time_ms").as_double();
  cfg.core.loop_max_edges_per_check =
      static_cast<int>(get_parameter("loop_max_edges_per_check").as_int());
  cfg.core.loop_map_resolution_m = get_parameter("loop_map_resolution_m").as_double();
  cfg.core.enable_coarse_loop_field = get_parameter("enable_coarse_loop_field").as_bool();
  cfg.core.max_cached_loop_fields =
      static_cast<int>(get_parameter("max_cached_loop_fields").as_int());
  cfg.core.final_map_reproject = get_parameter("final_map_reproject").as_bool();
  cfg.core.reproj_max_free_ray_range = get_parameter("reproj_max_free_ray_range").as_double();
  cfg.core.reproj_max_hit_range = get_parameter("reproj_max_hit_range").as_double();
  cfg.core.reproj_grazing_angle_deg = get_parameter("reproj_grazing_angle_deg").as_double();
  cfg.core.reproj_min_occ_hits = static_cast<int>(get_parameter("reproj_min_occ_hits").as_int());
  cfg.core.enable_map_auto_align = get_parameter("enable_map_auto_align").as_bool();
  cfg.core.enable_imu_scale_guard = get_parameter("enable_imu_scale_guard").as_bool();
  cfg.core.graph_opt.enable_joint_calib_opt = get_parameter("enable_joint_calib_opt").as_bool();
  cfg.core.enable_frontend_ieskf = get_parameter("enable_frontend_ieskf").as_bool();
  cfg.core.local_smoother.enabled = get_parameter("enable_local_fixed_lag_smoother").as_bool();
  cfg.core.local_smoother.window_size =
      static_cast<int>(get_parameter("local_smoother_window_size").as_int());
  cfg.core.local_smoother.use_direct_tsdf_factors =
      get_parameter("local_smoother_use_direct_tsdf").as_bool();
  cfg.core.straight_yaw_bias_alarm_deg_per_100m =
      std::max(0.1, get_parameter("straight_yaw_bias_alarm_deg_per_100m").as_double());
  cfg.core.submap.enable_dynamic_filter = get_parameter("enable_dynamic_filter").as_bool();

  const auto aff = get_parameter("loop_worker_cpu_affinity").as_integer_array();
  cfg.loop_worker.cpu_affinity.clear();
  for (int64_t cpu : aff) {
    cfg.loop_worker.cpu_affinity.push_back(static_cast<int>(cpu));
  }
  cfg.loop_worker.nice_value = static_cast<int>(get_parameter("loop_worker_nice").as_int());
  return cfg;
}

MapperNode::CallbackReturn MapperNode::on_configure(const rclcpp_lifecycle::State&) {
  readParameters();

  auto next_pipe = std::make_shared<MapperPipeline>(pipe_cfg_);
  if (!load_session_path_.empty()) {
    std::string err;
    if (!next_pipe->load_session(load_session_path_, err)) {
      RCLCPP_ERROR(get_logger(), "Failed to load .ssmap session '%s': %s",
                   load_session_path_.c_str(), err.c_str());
      return CallbackReturn::FAILURE;
    }
    RCLCPP_INFO(get_logger(), "Loaded .ssmap session '%s' for continuation",
                load_session_path_.c_str());
  }
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipeline_ = std::move(next_pipe);
  }
  {
    std::lock_guard<std::mutex> lk(tf_cache_mtx_);
    has_tf_cache_ = false;
    has_scan_received_ = false;
    scan_timed_out_ = false;
    last_scan_rx_stamp_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
  }

  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  auto timer_iface = std::make_shared<tf2_ros::CreateTimerROS>(get_node_base_interface(),
                                                               get_node_timers_interface());
  tf_buffer_->setCreateTimerInterface(timer_iface);
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
  tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(shared_from_this());

  map_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>(
      "map", rclcpp::QoS(1).transient_local().reliable());
  pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("mapper/pose", rclcpp::QoS(10));
  status_pub_ =
      create_publisher<diagnostic_msgs::msg::DiagnosticArray>("mapper/status", rclcpp::QoS(10));

  rclcpp::SubscriptionOptions sensor_sub_opts;
  sensor_sub_opts.callback_group = sensor_cb_group_;
  rclcpp::SubscriptionOptions work_sub_opts;
  work_sub_opts.callback_group = work_cb_group_;

  const std::string primary_scan_topic =
      scan_topics_.empty() ? std::string("scan") : scan_topics_[0];
  scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      primary_scan_topic, rclcpp::SensorDataQoS(),
      std::bind(&MapperNode::onScan, this, std::placeholders::_1), work_sub_opts);
  secondary_scan_subs_.clear();
  if (scan_topics_.size() >= 2u) {
    const std::size_t n_sec = scan_topics_.size() - 1u;
    {
      std::lock_guard<std::mutex> slk(secondary_scans_mtx_);
      secondary_scans_.assign(n_sec, SecondaryScanCache{});
    }
    secondary_scan_subs_.reserve(n_sec);
    for (std::size_t idx = 0; idx < n_sec; ++idx) {
      secondary_scan_subs_.push_back(create_subscription<sensor_msgs::msg::LaserScan>(
          scan_topics_[idx + 1u], rclcpp::SensorDataQoS(),
          [this, idx](const sensor_msgs::msg::LaserScan::SharedPtr msg) {
            onSecondaryScan(idx, msg);
          },
          sensor_sub_opts));
    }
  }
  odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "odom", rclcpp::SensorDataQoS(), std::bind(&MapperNode::onOdom, this, std::placeholders::_1),
      sensor_sub_opts);
  imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      "imu", rclcpp::SensorDataQoS(), std::bind(&MapperNode::onImu, this, std::placeholders::_1),
      sensor_sub_opts);
  save_path_sub_ = create_subscription<std_msgs::msg::String>(
      "mapper/save_map_path", rclcpp::QoS(1),
      std::bind(&MapperNode::onSaveMapPath, this, std::placeholders::_1), work_sub_opts);

  save_map_srv_ = create_service<std_srvs::srv::Trigger>(
      "mapper/save_map",
      std::bind(&MapperNode::onSaveMapSrv, this, std::placeholders::_1, std::placeholders::_2),
      service_qos(), work_cb_group_);
  save_session_srv_ = create_service<std_srvs::srv::Trigger>(
      "mapper/save_session",
      std::bind(&MapperNode::onSaveSessionSrv, this, std::placeholders::_1, std::placeholders::_2),
      service_qos(), work_cb_group_);
  optimize_srv_ = create_service<std_srvs::srv::Trigger>(
      "mapper/optimize_graph",
      std::bind(&MapperNode::onOptimizeSrv, this, std::placeholders::_1, std::placeholders::_2),
      service_qos(), work_cb_group_);
  reset_srv_ = create_service<std_srvs::srv::Trigger>(
      "mapper/reset",
      std::bind(&MapperNode::onResetSrv, this, std::placeholders::_1, std::placeholders::_2),
      service_qos(), work_cb_group_);

  RCLCPP_INFO(get_logger(),
              "scan_mapper %s configured (res=%.3fm, submap=%d, imu=%s, async_loop=%s) [%s]",
              sloc::version_string(), pipe_cfg_.core.submap.resolution,
              pipe_cfg_.core.submap_num_scans, pipe_cfg_.core.use_imu ? "on" : "off",
              pipe_cfg_.core.async_loop_closure ? "on" : "off", sloc::version_banner());
  return CallbackReturn::SUCCESS;
}

MapperNode::CallbackReturn MapperNode::on_activate(const rclcpp_lifecycle::State&) {
  {
    std::lock_guard<std::mutex> lk(tf_cache_mtx_);
    has_scan_received_ = false;
    scan_timed_out_ = false;
    last_scan_rx_stamp_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
  }
  {
    std::lock_guard<std::mutex> slk(secondary_scans_mtx_);
    for (auto& sec : secondary_scans_) {
      sec.valid = false;
      sec.scan = Scan{};
      sec.rel_times.clear();
    }
  }
  if (map_pub_) {
    map_pub_->on_activate();
  }
  if (pose_pub_) {
    pose_pub_->on_activate();
  }
  if (status_pub_) {
    status_pub_->on_activate();
  }
  active_.store(true, std::memory_order_release);

  map_timer_ = create_wall_timer(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::duration<double>(map_publish_period_s_)),
                                 std::bind(&MapperNode::publishMap, this), map_pub_cb_group_);

  if (tf_broadcast_ && tf_publish_rate_ > 0.0) {
    tf_timer_ = create_wall_timer(std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::duration<double>(1.0 / tf_publish_rate_)),
                                  std::bind(&MapperNode::onTfKeepalive, this), work_cb_group_);
  }

  watchdog_timer_ = create_wall_timer(
      std::chrono::seconds(1), std::bind(&MapperNode::onWatchdogTimer, this), work_cb_group_);

#ifdef SLOC_HAS_BOND
  if (enable_bond_ && opt_deps_) {
    opt_deps_->bond = std::make_unique<bond::Bond>("bond", get_name(), shared_from_this());
    opt_deps_->bond->setHeartbeatPeriod(0.10);
    opt_deps_->bond->setHeartbeatTimeout(4.0);
    opt_deps_->bond->start();
  }
#endif

  RCLCPP_INFO(get_logger(), "scan_mapper activated");
  return CallbackReturn::SUCCESS;
}

MapperNode::CallbackReturn MapperNode::on_deactivate(const rclcpp_lifecycle::State&) {
  active_.store(false, std::memory_order_release);
#ifdef SLOC_HAS_BOND
  if (opt_deps_ && opt_deps_->bond) {
    opt_deps_->bond->breakBond();
    opt_deps_->bond.reset();
  }
#endif
  if (map_timer_) {
    map_timer_->cancel();
  }
  if (tf_timer_) {
    tf_timer_->cancel();
  }
  if (watchdog_timer_) {
    watchdog_timer_->cancel();
  }
  if (map_pub_) {
    map_pub_->on_deactivate();
  }
  if (pose_pub_) {
    pose_pub_->on_deactivate();
  }
  if (status_pub_) {
    status_pub_->on_deactivate();
  }
  {
    std::lock_guard<std::mutex> lk(tf_cache_mtx_);
    has_scan_received_ = false;
    scan_timed_out_ = false;
  }
  {
    std::lock_guard<std::mutex> slk(secondary_scans_mtx_);
    for (auto& sec : secondary_scans_) {
      sec.valid = false;
      sec.scan = Scan{};
      sec.rel_times.clear();
    }
  }
  RCLCPP_INFO(get_logger(), "scan_mapper deactivated");
  return CallbackReturn::SUCCESS;
}

MapperNode::CallbackReturn MapperNode::on_cleanup(const rclcpp_lifecycle::State&) {
  active_.store(false, std::memory_order_release);
#ifdef SLOC_HAS_BOND
  if (opt_deps_ && opt_deps_->bond) {
    opt_deps_->bond->breakBond();
    opt_deps_->bond.reset();
  }
#endif
  map_timer_.reset();
  tf_timer_.reset();
  watchdog_timer_.reset();
  scan_sub_.reset();
  secondary_scan_subs_.clear();
  {
    std::lock_guard<std::mutex> slk(secondary_scans_mtx_);
    secondary_scans_.clear();
  }
  odom_sub_.reset();
  imu_sub_.reset();
  save_path_sub_.reset();
  save_map_srv_.reset();
  save_session_srv_.reset();
  optimize_srv_.reset();
  reset_srv_.reset();
  map_pub_.reset();
  pose_pub_.reset();
  status_pub_.reset();
  tf_broadcaster_.reset();
  tf_listener_.reset();
  tf_buffer_.reset();
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipeline_.reset();
  }
  {
    const std::uint64_t next_gen = map_generation_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    std::lock_guard<std::mutex> lk(map_publish_mtx_);
    last_published_map_generation_ = next_gen;
    last_published_map_version_ = 0u;
  }
  {
    std::lock_guard<std::mutex> lk(tf_cache_mtx_);
    has_tf_cache_ = false;
  }
  return CallbackReturn::SUCCESS;
}

MapperNode::CallbackReturn MapperNode::on_shutdown(const rclcpp_lifecycle::State& state) {
  return on_cleanup(state);
}

void MapperNode::onOdom(const nav_msgs::msg::Odometry::SharedPtr msg) {
  if (!active_.load(std::memory_order_acquire) || !msg) {
    return;
  }
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    return;
  }
  const double stamp_s = rclcpp::Time(msg->header.stamp).seconds();
  pipe->push_odom(stamp_s, odomToPose(*msg), msg->twist.twist.linear.x, msg->twist.twist.linear.y,
                  msg->twist.twist.angular.z);
}

void MapperNode::onImu(const sensor_msgs::msg::Imu::SharedPtr msg) {
  if (!active_.load(std::memory_order_acquire) || !msg) {
    return;
  }
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    return;
  }
  const double stamp_s = rclcpp::Time(msg->header.stamp).seconds();
  (void)pipe->push_imu_gyro(stamp_s, msg->angular_velocity.z);
}

bool MapperNode::parseLaserScan(const sensor_msgs::msg::LaserScan& msg, bool require_tf,
                                Scan& out_scan, std::vector<double>& out_rel_times) const {
  // 查询 TF2 3D 外参（base_frame -> scan.frame_id），单雷达无 TF 时回退 2D 安装参数
  Eigen::Isometry3d T_base_laser = Eigen::Isometry3d::Identity();
  bool have_tf_extrinsic = (msg.header.frame_id.empty() || msg.header.frame_id == base_frame_);
  if (tf_buffer_ && !have_tf_extrinsic) {
    try {
      const auto tf =
          tf_buffer_->lookupTransform(base_frame_, msg.header.frame_id, tf2::TimePointZero,
                                      tf2::durationFromSec(tf_lookup_timeout_));
      Eigen::Quaterniond q(tf.transform.rotation.w, tf.transform.rotation.x,
                           tf.transform.rotation.y, tf.transform.rotation.z);
      if (q.norm() > 1e-6) {
        q.normalize();
        T_base_laser.linear() = q.toRotationMatrix();
        T_base_laser.translation() = Eigen::Vector3d(
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z);
        have_tf_extrinsic = true;
      }
    } catch (const tf2::TransformException&) {
      have_tf_extrinsic = false;
    }
  }
  if (!have_tf_extrinsic) {
    if (require_tf) {
      return false;
    }
    T_base_laser.linear() =
        Eigen::AngleAxisd(laser_theta_, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    T_base_laser.translation() = Eigen::Vector3d(laser_x_, laser_y_, 0.0);
  }

  out_scan.points.clear();
  out_scan.origins.clear();
  out_scan.intensities.clear();
  out_scan.sensor_ids.clear();
  out_rel_times.clear();
  out_scan.points.reserve(msg.ranges.size());
  out_scan.origins.reserve(msg.ranges.size());
  const bool has_intens = (msg.intensities.size() == msg.ranges.size() && !msg.intensities.empty());
  if (has_intens) {
    out_scan.intensities.reserve(msg.ranges.size());
  }
  const Vec2 origin_base(T_base_laser.translation().x(), T_base_laser.translation().y());
  const bool use_rel_times =
      std::isfinite(msg.time_increment) && std::abs(msg.time_increment) > 1e-9;
  if (use_rel_times) {
    out_rel_times.reserve(msg.ranges.size());
  }

  for (std::size_t i = 0; i < msg.ranges.size(); ++i) {
    const float r = msg.ranges[i];
    if (!std::isfinite(r) || r <= 0.0f || r < msg.range_min || r > msg.range_max) {
      continue;
    }
    const double ang = msg.angle_min + static_cast<double>(i) * msg.angle_increment;
    if (!std::isfinite(ang)) {
      continue;
    }
    const Eigen::Vector3d p_laser(r * std::cos(ang), r * std::sin(ang), 0.0);
    const Eigen::Vector3d p_base = T_base_laser * p_laser;
    out_scan.points.emplace_back(p_base.x(), p_base.y());
    out_scan.origins.push_back(origin_base);
    if (has_intens) {
      out_scan.intensities.push_back(msg.intensities[i]);
    }
    if (use_rel_times) {
      out_rel_times.push_back(static_cast<double>(i) * static_cast<double>(msg.time_increment));
    }
  }
  return !out_scan.points.empty();
}

void MapperNode::onSecondaryScan(std::size_t idx,
                                 const sensor_msgs::msg::LaserScan::SharedPtr msg) {
  if (!active_.load(std::memory_order_acquire) || !msg) {
    return;
  }
  Scan parsed;
  std::vector<double> rel_times;
  if (!parseLaserScan(*msg, /*require_tf=*/true, parsed, rel_times)) {
    std::shared_ptr<MapperPipeline> pipe;
    {
      std::lock_guard<std::mutex> lk(pipeline_mtx_);
      pipe = pipeline_;
    }
    if (pipe) {
      const rclcpp::Time st(msg->header.stamp);
      const double ts = st.nanoseconds() > 0 ? st.seconds() : now().seconds();
      pipe->report_external_fault(
          make_fault(ts, FaultSource::kMapper, FaultSeverity::kWarn,
                     FaultCode::kRosTfExtrinsicFailed, static_cast<double>(idx), 0.0,
                     "secondary lidar TF extrinsic lookup or scan parse failed"));
    }
    return;
  }
  const rclcpp::Time stamp(msg->header.stamp);
  const double stamp_s = stamp.nanoseconds() > 0 ? stamp.seconds() : now().seconds();
  std::lock_guard<std::mutex> slk(secondary_scans_mtx_);
  if (idx < secondary_scans_.size()) {
    parsed.sensor_ids.assign(parsed.points.size(), static_cast<std::uint8_t>(idx + 1u));
    secondary_scans_[idx].scan = std::move(parsed);
    secondary_scans_[idx].rel_times = std::move(rel_times);
    secondary_scans_[idx].stamp_s = stamp_s;
    secondary_scans_[idx].valid = true;
  }
}

void MapperNode::onScan(const sensor_msgs::msg::LaserScan::SharedPtr msg) {
  if (!active_.load(std::memory_order_acquire) || !msg) {
    return;
  }
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    return;
  }

  const bool multi_lidar = (scan_topics_.size() >= 2u);
  Scan scan;
  std::vector<double> rel_times;
  const bool parsed_ok = parseLaserScan(*msg, /*require_tf=*/false, scan, rel_times);

  rclcpp::Time stamp(msg->header.stamp);
  if (stamp.nanoseconds() == 0) {
    stamp = now();
  }
  const double stamp_s = stamp.seconds();
  if (!parsed_ok) {
    pipe->report_external_fault(
        make_fault(stamp_s, FaultSource::kMapper, FaultSeverity::kWarn,
                   FaultCode::kEmptyOrInvalidScan, static_cast<double>(msg->ranges.size()), 0.0,
                   "primary lidar parseLaserScan produced zero valid points"));
  }

  // 多雷达同步融合：将同步窗口内副雷达点云与各自安装原点经时间戳运动补偿后合并至主帧
  if (multi_lidar) {
    scan.sensor_ids.assign(scan.points.size(), 0u);
    std::vector<SecondaryScanCache> sec_copy;
    {
      std::lock_guard<std::mutex> slk(secondary_scans_mtx_);
      for (const auto& sec : secondary_scans_) {
        if (!sec.valid || sec.scan.points.empty()) {
          continue;
        }
        if (std::abs(stamp_s - sec.stamp_s) <= multi_scan_sync_window_s_) {
          sec_copy.push_back(sec);
        }
      }
    }
    Pose2 odom_primary{};
    bool has_primary_odom = false;
    if (tf_buffer_ && !sec_copy.empty()) {
      try {
        const auto tf_p =
            tf_buffer_->lookupTransform(odom_frame_, base_frame_, tf2::timeFromSec(stamp_s),
                                        tf2::durationFromSec(tf_lookup_timeout_));
        odom_primary = Pose2(tf_p.transform.translation.x, tf_p.transform.translation.y,
                             quatToYaw(tf_p.transform.rotation));
        has_primary_odom = true;
      } catch (const tf2::TransformException&) {
        has_primary_odom = false;
      }
    }
    for (const auto& sec : sec_copy) {
      Pose2 delta_p_to_s{};
      bool aligned_by_tf = false;
      if (has_primary_odom && tf_buffer_ && std::abs(sec.stamp_s - stamp_s) > 1e-4) {
        try {
          const auto tf_s =
              tf_buffer_->lookupTransform(odom_frame_, base_frame_, tf2::timeFromSec(sec.stamp_s),
                                          tf2::durationFromSec(tf_lookup_timeout_));
          const Pose2 odom_sec(tf_s.transform.translation.x, tf_s.transform.translation.y,
                               quatToYaw(tf_s.transform.rotation));
          delta_p_to_s = odom_primary.inverse() * odom_sec;
          aligned_by_tf = true;
        } catch (const tf2::TransformException&) {
          delta_p_to_s = Pose2{};
        }
      }
      // TF 已补偿帧间偏移时只保留逐束时间，避免后续去畸变重复补偿。
      const double dt = aligned_by_tf ? 0.0 : sec.stamp_s - stamp_s;
      const bool timed = sec.rel_times.size() == sec.scan.points.size();
      if (!rel_times.empty() || timed || dt != 0.0) {
        rel_times.resize(scan.points.size(), 0.0);
        for (std::size_t i = 0; i < sec.scan.points.size(); ++i) {
          rel_times.push_back(dt + (timed ? sec.rel_times[i] : 0.0));
        }
      }
      append_aligned_scan(scan, transform_scan_with_origins(delta_p_to_s, sec.scan));
    }
  }

  if (static_cast<int>(scan.points.size()) < min_scan_points_) {
    return;
  }

  // 优先按扫描时间戳查 TF2 odom->base_link；失败则交由 MapperPipeline 内部缓冲插值
  MapperUpdate upd;
  bool used_tf_odom = false;
  if (tf_buffer_) {
    try {
      const auto tf =
          tf_buffer_->lookupTransform(odom_frame_, base_frame_, tf2::timeFromSec(stamp_s),
                                      tf2::durationFromSec(tf_lookup_timeout_));
      const Pose2 odom_at_scan(tf.transform.translation.x, tf.transform.translation.y,
                               quatToYaw(tf.transform.rotation));
      upd = pipe->process_scan_with_odom(stamp_s, scan, true, odom_at_scan, rel_times);
      used_tf_odom = true;
    } catch (const tf2::TransformException&) {
      used_tf_odom = false;
    }
  }
  if (!used_tf_odom) {
    upd = pipe->process_scan(stamp_s, scan, rel_times);
  }

  const Pose2 m2o = pipe->map_to_odom();
  const rclcpp::Time rx_now = now();
  {
    std::lock_guard<std::mutex> lk(tf_cache_mtx_);
    cached_map_to_odom_ = m2o;
    has_tf_cache_ = true;
    has_scan_received_ = true;
    scan_timed_out_ = false;
    last_scan_rx_stamp_ = rx_now;
  }

  if (tf_broadcast_) {
    broadcastMapToOdom(stamp, m2o);
  }
  publishPoseAndStatus(stamp, upd);
}

void MapperNode::onSaveMapPath(const std_msgs::msg::String::SharedPtr msg) {
  if (!active_.load(std::memory_order_acquire) || !msg || msg->data.empty()) {
    return;
  }
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    return;
  }
  std::string err;
  if (pipe->finalize_and_save_map(msg->data, err)) {
    RCLCPP_INFO(get_logger(), "Saved map to %s.{yaml,pgm}", msg->data.c_str());
    publishMap();
  } else {
    RCLCPP_ERROR(get_logger(), "Failed to save map to %s: %s", msg->data.c_str(), err.c_str());
  }
}

void MapperNode::onSaveMapSrv(const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                              std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    res->success = false;
    res->message = "MapperPipeline not configured";
    return;
  }
  std::string err;
  if (pipe->finalize_and_save_map(save_map_path_, err)) {
    publishMap();
    res->success = true;
    res->message = "Saved map to " + save_map_path_ + ".yaml/.pgm";
  } else {
    res->success = false;
    res->message = err;
  }
}

void MapperNode::onSaveSessionSrv(const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                  std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    res->success = false;
    res->message = "MapperPipeline not configured";
    return;
  }
  std::string err;
  if (pipe->save_session(save_session_path_, err)) {
    res->success = true;
    res->message = "Saved session to " + save_session_path_;
  } else {
    res->success = false;
    res->message = err;
  }
}

void MapperNode::onOptimizeSrv(const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                               std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    res->success = false;
    res->message = "MapperPipeline not configured";
    return;
  }
  const bool idle = pipe->wait_async_idle(5000);
  publishMap();
  const auto diag = pipe->diagnostics();
  res->success = idle;
  res->message = "keyframes=" + std::to_string(diag.num_keyframes) +
                 " loops=" + std::to_string(diag.num_loop_closures);
}

void MapperNode::onResetSrv(const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                            std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    res->success = false;
    res->message = "MapperPipeline not configured";
    return;
  }
  const std::uint64_t next_gen = map_generation_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
  pipe->reset();
  {
    std::lock_guard<std::mutex> lk(map_publish_mtx_);
    last_published_map_generation_ = next_gen;
    last_published_map_version_ = 0u;
  }
  {
    std::lock_guard<std::mutex> lk(tf_cache_mtx_);
    has_tf_cache_ = false;
  }
  res->success = true;
  res->message = "Mapper reset";
}

void MapperNode::publishMap() {
  if (!active_.load(std::memory_order_acquire) || !map_pub_ || !map_pub_->is_activated()) {
    return;
  }
  std::shared_ptr<MapperPipeline> pipe;
  {
    std::lock_guard<std::mutex> lk(pipeline_mtx_);
    pipe = pipeline_;
  }
  if (!pipe) {
    return;
  }

  const std::uint64_t gen_before = map_generation_.load(std::memory_order_acquire);
  std::uint64_t map_ver = 0u;
  const OccupancyGrid grid = pipe->poll_async_global_map(&map_ver);
  if (grid.width <= 0 || grid.height <= 0 || grid.cells.empty()) {
    return;
  }

  nav_msgs::msg::OccupancyGrid msg;
  msg.header.stamp = now();
  msg.header.frame_id = map_frame_;
  msg.info.map_load_time = msg.header.stamp;
  msg.info.resolution = static_cast<float>(grid.resolution);
  msg.info.width = static_cast<uint32_t>(grid.width);
  msg.info.height = static_cast<uint32_t>(grid.height);
  msg.info.origin.position.x = grid.origin_x;
  msg.info.origin.position.y = grid.origin_y;
  msg.info.origin.position.z = 0.0;
  msg.info.origin.orientation.w = 1.0;
  msg.data = grid.cells;

  std::lock_guard<std::mutex> pub_lk(map_publish_mtx_);
  if (!active_.load(std::memory_order_acquire) || !map_pub_ || !map_pub_->is_activated()) {
    return;
  }
  const std::uint64_t gen_now = map_generation_.load(std::memory_order_acquire);
  if (gen_now != gen_before) {
    // 轮询期间发生了重置/切换代次，丢弃旧代地图
    return;
  }
  if (gen_now == last_published_map_generation_ && map_ver != 0u &&
      map_ver <= last_published_map_version_) {
    return;
  }
  map_pub_->publish(msg);
  last_published_map_generation_ = gen_now;
  last_published_map_version_ = map_ver;
}

void MapperNode::publishPoseAndStatus(const rclcpp::Time& stamp, const MapperUpdate& upd) {
  if (pose_pub_ && pose_pub_->is_activated()) {
    geometry_msgs::msg::PoseStamped pmsg;
    pmsg.header.stamp = stamp;
    pmsg.header.frame_id = map_frame_;
    pmsg.pose.position.x = upd.pose.x;
    pmsg.pose.position.y = upd.pose.y;
    pmsg.pose.position.z = 0.0;
    pmsg.pose.orientation.z = std::sin(0.5 * upd.pose.theta);
    pmsg.pose.orientation.w = std::cos(0.5 * upd.pose.theta);
    pose_pub_->publish(pmsg);
  }

  if (status_pub_ && status_pub_->is_activated()) {
    std::shared_ptr<MapperPipeline> pipe;
    {
      std::lock_guard<std::mutex> lk(pipeline_mtx_);
      pipe = pipeline_;
    }
    if (!pipe) {
      return;
    }
    const auto d = pipe->diagnostics();

    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = stamp;
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = "scan_mapper";
    if (!upd.match_accepted || !upd.map_write_allowed) {
      st.level = (upd.consecutive_match_failures >= 5)
                     ? diagnostic_msgs::msg::DiagnosticStatus::ERROR
                     : diagnostic_msgs::msg::DiagnosticStatus::WARN;
      st.message =
          (upd.consecutive_match_failures >= 5) ? "MATCH_LOST_NO_WRITE" : "MATCH_REJECTED_NO_WRITE";
    } else {
      st.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
      st.message = "MAPPING";
    }

    auto add_kv = [&](const std::string& k, const std::string& v) {
      diagnostic_msgs::msg::KeyValue kv;
      kv.key = k;
      kv.value = v;
      st.values.push_back(std::move(kv));
    };
    add_kv("keyframes", std::to_string(d.num_keyframes));
    add_kv("finished_submaps", std::to_string(d.num_finished_submaps));
    add_kv("loop_closures", std::to_string(d.num_loop_closures));
    add_kv("match_score", std::to_string(upd.match_score));
    add_kv("match_inlier_ratio", std::to_string(upd.match_inlier_ratio));
    add_kv("known_overlap_ratio", std::to_string(upd.known_overlap_ratio));
    add_kv("match_accepted", upd.match_accepted ? "true" : "false");
    add_kv("map_write_allowed", upd.map_write_allowed ? "true" : "false");
    add_kv("consecutive_match_failures", std::to_string(upd.consecutive_match_failures));
    add_kv("gyro_bias", std::to_string(d.gyro_bias));
    add_kv("worker_busy", d.worker_busy ? "true" : "false");
    add_kv("worker_completed", std::to_string(d.worker_completed));
    add_kv("worker_dropped", std::to_string(d.worker_dropped));
    add_kv("match_cpu_ms", std::to_string(d.match_cpu_ms));
    add_kv("loop_cpu_ms", std::to_string(d.loop_cpu_ms));
    add_kv("mapbuild_cpu_ms", std::to_string(d.mapbuild_cpu_ms));
    if (d.governor_enabled) {
      append_governor_diagnostics(st, d.governor_status, "MAPPING (governor shedding)");
    }

    arr.status.push_back(std::move(st));
    status_pub_->publish(arr);
  }
}

void MapperNode::broadcastMapToOdom(const rclcpp::Time& stamp, const Pose2& map_to_odom) {
  if (!tf_broadcaster_) {
    return;
  }
  geometry_msgs::msg::TransformStamped tf;
  tf.header.stamp = stamp + rclcpp::Duration::from_seconds(transform_tolerance_);
  tf.header.frame_id = map_frame_;
  tf.child_frame_id = odom_frame_;
  tf.transform.translation.x = map_to_odom.x;
  tf.transform.translation.y = map_to_odom.y;
  tf.transform.translation.z = 0.0;
  tf.transform.rotation.z = std::sin(0.5 * map_to_odom.theta);
  tf.transform.rotation.w = std::cos(0.5 * map_to_odom.theta);
  tf_broadcaster_->sendTransform(tf);
}

void MapperNode::onTfKeepalive() {
  if (!active_.load(std::memory_order_acquire) || !tf_broadcast_) {
    return;
  }
  Pose2 m2o;
  {
    std::lock_guard<std::mutex> lk(tf_cache_mtx_);
    if (!has_tf_cache_ || scan_timed_out_) {
      return;
    }
    m2o = cached_map_to_odom_;
  }
  broadcastMapToOdom(now(), m2o);
}

void MapperNode::onWatchdogTimer() {
  if (!active_.load(std::memory_order_acquire) || scan_timeout_ <= 0.0) {
    return;
  }
  const rclcpp::Time t_now = now();
  double scan_age_s = 0.0;
  bool timed_out = false;
  {
    std::lock_guard<std::mutex> lk(tf_cache_mtx_);
    if (!has_scan_received_) {
      scan_timed_out_ = false;
      return;
    }
    scan_age_s = (t_now - last_scan_rx_stamp_).seconds();
    if (scan_age_s > scan_timeout_) {
      scan_timed_out_ = true;
      timed_out = true;
    } else {
      scan_timed_out_ = false;
    }
  }
  if (!timed_out || !status_pub_ || !status_pub_->is_activated()) {
    return;
  }
  RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                       "scan stream timeout: %.2f s since last scan (> %.2f s)", scan_age_s,
                       scan_timeout_);

  diagnostic_msgs::msg::DiagnosticArray arr;
  arr.header.stamp = t_now;
  diagnostic_msgs::msg::DiagnosticStatus st;
  st.name = "scan_mapper";
  st.hardware_id = base_frame_;
  st.level = diagnostic_msgs::msg::DiagnosticStatus::ERROR;
  st.message = "SCAN_TIMEOUT";
  diagnostic_msgs::msg::KeyValue kv;
  kv.key = "scan_age_s";
  kv.value = std::to_string(scan_age_s);
  st.values.push_back(kv);
  kv.key = "scan_timeout_s";
  kv.value = std::to_string(scan_timeout_);
  st.values.push_back(kv);
  arr.status.push_back(std::move(st));
  status_pub_->publish(arr);
}

}  // namespace sloc

#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(sloc::MapperNode)
