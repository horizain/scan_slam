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
// LocalizerNode 实现
// ============================================================================
#include "scan_slam/ros/localizer_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <utility>

#ifdef SLOC_HAS_BOND
#include <bondcpp/bond.hpp>
#endif
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <lifecycle_msgs/msg/state.hpp>
#ifdef SLOC_HAS_NAV2_MSGS
#include <nav2_msgs/srv/load_map.hpp>
#endif
#include <tf2/exceptions.hpp>
#include <tf2/time.hpp>
#include <tf2_ros/create_timer_ros.hpp>

#include "Eigen/Geometry"
#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/map_io.hpp"
#include "scan_slam/common/systemd_notify.hpp"
#include "scan_slam/common/version.hpp"
#include "scan_slam/ros/ros_diag_helper.hpp"
#include "scan_slam/ros/ros_node_utils.hpp"
#include "service_qos.hpp"

namespace sloc {

namespace {

constexpr double kMaxOriginYawRad = 1e-3;
constexpr double kDegPerRad = 180.0 / kPi;

bool isFinitePositive(double v) {
  return std::isfinite(v) && v > 0.0;
}

}  // namespace

struct LocalizerNode::OptionalDeps {
#ifdef SLOC_HAS_NAV2_MSGS
  rclcpp::Service<nav2_msgs::srv::LoadMap>::SharedPtr load_map_srv;
#endif
#ifdef SLOC_HAS_BOND
  std::unique_ptr<bond::Bond> bond;
#endif
};

LocalizerNode::LocalizerNode(const rclcpp::NodeOptions& opts)
    : rclcpp_lifecycle::LifecycleNode("scan_localizer", opts),
      opt_deps_(std::make_unique<OptionalDeps>()) {
  declareParameters();
  sensor_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  work_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  watchdog_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

  if (get_parameter("autostart").as_bool()) {
    autostart_timer_ = create_wall_timer(
        std::chrono::milliseconds(0),
        [this]() {
          if (autostart_timer_) {
            autostart_timer_->cancel();
          }
          if (get_current_state().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED) {
            return;
          }
          this->configure();
          if (get_current_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
            this->activate();
          } else {
            RCLCPP_ERROR(get_logger(),
                         "autostart configure() did not reach INACTIVE; skipping activate()");
          }
        },
        work_cb_group_);
  }
}

LocalizerNode::~LocalizerNode() {
  resetResources();
}

double LocalizerNode::quatToYaw(const geometry_msgs::msg::Quaternion& q) {
  return quat_to_yaw(q);
}

bool LocalizerNode::isValidMatcherName(const std::string& name) {
  return name == "composed" || name == "correlative" || name == "field_gn" || name == "icp_p2p" ||
         name == "ndt";
}

PipelineConfig LocalizerNode::buildPipelineConfigLocked() const {
  PipelineConfig pcfg;
  pcfg.core = core_cfg_;
  pcfg.filter.self_crop_radius = scan_self_crop_radius_;
  pcfg.filter.outlier_radius = scan_outlier_radius_;
  pcfg.matcher_name = matcher_name_;
  pcfg.likelihood_sigma = likelihood_sigma_;
  pcfg.ndt_voxel = ndt_voxel_;
  pcfg.map_max_pool_levels = map_max_pool_levels_;
  pcfg.map_max_memory_mb = static_cast<std::size_t>(std::max(0, map_max_memory_mb_));
  pcfg.map_release_before_load = map_release_before_load_;
  pcfg.use_global_search = use_global_search_;
  pcfg.global_async = global_async_;
  pcfg.global_worker.beams_subsample = global_beams_subsample_;
  pcfg.global_worker.ang_step = 0.0;
  pcfg.global_worker.n_hypotheses = 8;
  pcfg.global_worker.max_time_ms = global_max_time_ms_;
  pcfg.global_worker.enable_bev_recall = enable_bev_global_recall_;
  pcfg.global_worker.nice_value = global_worker_nice_;
  pcfg.global_worker.cpu_affinity = global_worker_cpu_affinity_;
  pcfg.global_retry_cooldown_s = global_retry_cooldown_s_;
  pcfg.global_retry_move_m = global_retry_move_m_;
  pcfg.odom_timeout_s = odom_timeout_;
  pcfg.blackbox.enabled = blackbox_enabled_;
  pcfg.enable_resource_governor = enable_resource_governor_;
  pcfg.governor.dry_run = governor_dry_run_;
  pcfg.governor.interval_ms = governor_interval_ms_;
  pcfg.governor.only_current_process = governor_only_current_process_;
  pcfg.enable_active_shedding = enable_active_shedding_;
  pcfg.governor.enable_external_monitor = governor_enable_external_monitor_;
  pcfg.governor.enable_core_audit = governor_enable_core_audit_;
  pcfg.governor.require_exclusive_core = governor_require_exclusive_core_;
  pcfg.governor.expected_exclusive_cpus = governor_expected_exclusive_cpus_;
  pcfg.governor.core_stolen_warn_pct = governor_core_stolen_warn_pct_;
  pcfg.lock_memory = lock_memory_;
  pcfg.rt_sched_fifo_priority = rt_sched_fifo_priority_;
  pcfg.blackbox.output_dir = blackbox_output_dir_;
  pcfg.pose_persist_path = pose_persist_path_;
  pcfg.pose_persist_interval_s = pose_persist_interval_s_;
  pcfg.semantic_zones_path = semantic_zones_path_;
  pcfg.control_socket_path = control_socket_path_;
  pcfg.semantic_zones_strict_hash = semantic_zones_strict_hash_;
  pcfg.online_calib.enabled = online_calib_enabled_;
  pcfg.online_calib.max_odom_linear_scale_err = online_calib_max_odom_scale_err_;
  pcfg.online_calib.max_odom_angular_scale_err = online_calib_max_odom_scale_err_;
  pcfg.online_calib.max_extrinsic_xy_m = online_calib_max_ext_xy_m_;
  pcfg.online_calib.max_extrinsic_yaw_rad = online_calib_max_ext_yaw_deg_ * kPi / 180.0;
  return pcfg;
}

std::shared_ptr<LocalizerPipeline> LocalizerNode::getPipeline() const {
  std::lock_guard<std::mutex> slk(sensor_mtx_);
  return pipeline_;
}

Pose2 LocalizerNode::odomToPose(const nav_msgs::msg::Odometry& m) const {
  return odom_to_pose(m);
}

void LocalizerNode::resetResources() {
  active_.store(false);
  sloc::set_log_callback(nullptr);

  if (autostart_timer_) {
    autostart_timer_->cancel();
    autostart_timer_.reset();
  }
  if (tf_keepalive_timer_) {
    tf_keepalive_timer_->cancel();
    tf_keepalive_timer_.reset();
  }
  if (watchdog_timer_) {
    watchdog_timer_->cancel();
    watchdog_timer_.reset();
  }
  if (param_cb_handle_) {
    remove_on_set_parameters_callback(param_cb_handle_.get());
    param_cb_handle_.reset();
  }

  map_sub_.reset();
  scan_sub_.reset();
  secondary_scan_subs_.clear();
  odom_sub_.reset();
  imu_sub_.reset();
  map_path_sub_.reset();
  hyp_sub_.reset();
  initpose_sub_.reset();

  global_srv_.reset();
  fine_srv_.reset();
  nomotion_srv_.reset();
  if (opt_deps_) {
#ifdef SLOC_HAS_NAV2_MSGS
    opt_deps_->load_map_srv.reset();
#endif
#ifdef SLOC_HAS_BOND
    if (opt_deps_->bond) {
      opt_deps_->bond->breakBond();
      opt_deps_->bond.reset();
    }
#endif
  }

  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr
      old_pose_pub;
  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      old_status_pub;
  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseArray>::SharedPtr
      old_hypotheses_pub;
  std::shared_ptr<tf2_ros::TransformBroadcaster> old_tf_broadcaster;
  std::shared_ptr<tf2_ros::TransformListener> old_tf_listener;
  std::shared_ptr<tf2_ros::Buffer> old_tf_buffer;
  {
    std::lock_guard<std::mutex> hlk(ros_handles_mtx_);
    old_pose_pub = std::move(pose_pub_);
    old_status_pub = std::move(status_pub_);
    old_hypotheses_pub = std::move(hypotheses_pub_);
    old_tf_broadcaster = std::move(tf_broadcaster_);
    old_tf_listener = std::move(tf_listener_);
    old_tf_buffer = std::move(tf_buffer_);
  }
  old_pose_pub.reset();
  old_status_pub.reset();
  old_hypotheses_pub.reset();
  old_tf_broadcaster.reset();
  old_tf_listener.reset();
  old_tf_buffer.reset();

  std::shared_ptr<LocalizerPipeline> old_pipeline;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    {
      std::lock_guard<std::mutex> slk(sensor_mtx_);
      old_pipeline = std::move(pipeline_);
      has_imu_tilt_ = false;
      imu_roll_ = 0.0;
      imu_pitch_ = 0.0;
      secondary_scans_.clear();
    }
    has_scan_received_ = false;
    scan_timed_out_ = false;
    last_scan_rx_stamp_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
  }
}

LocalizerNode::CallbackReturn LocalizerNode::on_configure(const rclcpp_lifecycle::State&) {
  if (!readAndValidateParameters()) {
    return CallbackReturn::FAILURE;
  }

  RCLCPP_INFO(get_logger(), "configuring scan_localizer %s (matcher=%s) [%s]",
              sloc::version_string(), matcher_name_.c_str(), sloc::version_banner());
  {
    const auto logger = get_logger();
    sloc::set_log_callback([logger](sloc::LogLevel level, const char* tag, const std::string& msg) {
      if (level == sloc::LogLevel::kError) {
        RCLCPP_ERROR(logger, "[%s] %s", tag, msg.c_str());
      } else if (level == sloc::LogLevel::kWarn) {
        RCLCPP_WARN(logger, "[%s] %s", tag, msg.c_str());
      } else if (level == sloc::LogLevel::kInfo) {
        RCLCPP_INFO(logger, "[%s] %s", tag, msg.c_str());
      }
    });
  }

  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    auto next_pipe = std::make_shared<LocalizerPipeline>(buildPipelineConfigLocked());
    {
      std::lock_guard<std::mutex> slk(sensor_mtx_);
      pipeline_ = std::move(next_pipe);
      has_imu_tilt_ = false;
      imu_roll_ = 0.0;
      imu_pitch_ = 0.0;
      secondary_scans_.clear();
    }
    has_scan_received_ = false;
    scan_timed_out_ = false;
    last_scan_rx_stamp_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
  }

  auto new_pose_pub =
      create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(pose_topic_, 10);
  auto new_status_pub = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(status_topic_, 10);
  auto new_hypotheses_pub = create_publisher<geometry_msgs::msg::PoseArray>(hypotheses_topic_, 10);

  auto new_tf_broadcaster = std::make_shared<tf2_ros::TransformBroadcaster>(this);
  auto new_tf_buffer = std::make_shared<tf2_ros::Buffer>(get_clock());
  auto timer_iface = std::make_shared<tf2_ros::CreateTimerROS>(get_node_base_interface(),
                                                               get_node_timers_interface());
  new_tf_buffer->setCreateTimerInterface(timer_iface);
  auto new_tf_listener = std::make_shared<tf2_ros::TransformListener>(*new_tf_buffer);
  {
    std::lock_guard<std::mutex> hlk(ros_handles_mtx_);
    pose_pub_ = std::move(new_pose_pub);
    status_pub_ = std::move(new_status_pub);
    hypotheses_pub_ = std::move(new_hypotheses_pub);
    tf_broadcaster_ = std::move(new_tf_broadcaster);
    tf_buffer_ = std::move(new_tf_buffer);
    tf_listener_ = std::move(new_tf_listener);
  }

  rclcpp::SubscriptionOptions sensor_sub_opts;
  sensor_sub_opts.callback_group = sensor_cb_group_;
  rclcpp::SubscriptionOptions work_sub_opts;
  work_sub_opts.callback_group = work_cb_group_;

  // map：transient_local QoS，支持 map_server 动态重载
  rclcpp::QoS map_qos(rclcpp::KeepLast(1));
  map_qos.transient_local();
  map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      map_topic_, map_qos, [this](const nav_msgs::msg::OccupancyGrid::SharedPtr m) { onMap(m); },
      work_sub_opts);

  // scan：单雷达用 scan_topic_；多雷达（scan_topics_.size() >= 2）首话题为主触发源
  const std::string primary_scan_topic = scan_topics_.empty() ? scan_topic_ : scan_topics_[0];
  scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      primary_scan_topic, rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::LaserScan::SharedPtr m) { onScan(m); }, work_sub_opts);
  secondary_scan_subs_.clear();
  if (scan_topics_.size() >= 2u) {
    const std::size_t n_sec = scan_topics_.size() - 1u;
    {
      std::lock_guard<std::mutex> slk(sensor_mtx_);
      secondary_scans_.assign(n_sec, SecondaryScanCache{});
    }
    secondary_scan_subs_.reserve(n_sec);
    for (std::size_t idx = 0; idx < n_sec; ++idx) {
      secondary_scan_subs_.push_back(create_subscription<sensor_msgs::msg::LaserScan>(
          scan_topics_[idx + 1u], rclcpp::SensorDataQoS(),
          [this, idx](const sensor_msgs::msg::LaserScan::SharedPtr m) { onSecondaryScan(idx, m); },
          sensor_sub_opts));
    }
  }

  // odom / imu：独立高频传感器回调组
  odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, 50, [this](const nav_msgs::msg::Odometry::SharedPtr m) { onOdom(m); },
      sensor_sub_opts);
  imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      imu_topic_, rclcpp::SensorDataQoS().keep_last(50),
      [this](const sensor_msgs::msg::Imu::SharedPtr m) { onImu(m); }, sensor_sub_opts);

  // 地图热切换、外部全局假设与初始位姿
  map_path_sub_ = create_subscription<std_msgs::msg::String>(
      map_path_topic_, 10, [this](const std_msgs::msg::String::SharedPtr m) { onMapPath(m); },
      work_sub_opts);
  hyp_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      global_hypotheses_topic_, 10,
      [this](const geometry_msgs::msg::PoseArray::SharedPtr m) { onHypotheses(m); }, work_sub_opts);
  initpose_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      initialpose_topic_, 10,
      [this](const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr m) {
        onInitialPose(m);
      },
      work_sub_opts);

  // 服务
  global_srv_ = create_service<std_srvs::srv::Trigger>(
      global_relocalize_service_,
      [this](const std_srvs::srv::Trigger::Request::SharedPtr req,
             std_srvs::srv::Trigger::Response::SharedPtr res) { onGlobalRelocalize(req, res); },
      service_qos(), work_cb_group_);
  fine_srv_ = create_service<std_srvs::srv::SetBool>(
      set_fine_mode_service_,
      [this](const std_srvs::srv::SetBool::Request::SharedPtr req,
             std_srvs::srv::SetBool::Response::SharedPtr res) { onSetFineMode(req, res); },
      service_qos(), work_cb_group_);
  nomotion_srv_ = create_service<std_srvs::srv::Empty>(
      nomotion_update_service_,
      [this](const std_srvs::srv::Empty::Request::SharedPtr req,
             std_srvs::srv::Empty::Response::SharedPtr res) { onNoMotionUpdate(req, res); },
      service_qos(), work_cb_group_);

#ifdef SLOC_HAS_NAV2_MSGS
  opt_deps_->load_map_srv = create_service<nav2_msgs::srv::LoadMap>(
      load_map_service_,
      [this](const nav2_msgs::srv::LoadMap::Request::SharedPtr req,
             nav2_msgs::srv::LoadMap::Response::SharedPtr res) {
        if (!req || req->map_url.empty()) {
          res->result = nav2_msgs::srv::LoadMap::Response::RESULT_INVALID_MAP_DATA;
          return;
        }
        const bool is_ssmap = req->map_url.size() >= 6 &&
                              req->map_url.compare(req->map_url.size() - 6, 6, ".ssmap") == 0;
        const bool ok = is_ssmap ? loadMapFromSsmap(req->map_url) : loadMapFromYaml(req->map_url);
        res->result = ok ? nav2_msgs::srv::LoadMap::Response::RESULT_SUCCESS
                         : nav2_msgs::srv::LoadMap::Response::RESULT_INVALID_MAP_DATA;
      },
      service_qos(), work_cb_group_);
#endif

  // TF 保活定时器
  if (tf_publish_rate_ > 0.0) {
    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / tf_publish_rate_));
    tf_keepalive_timer_ = create_wall_timer(
        period, [this]() { onTfKeepaliveTimer(); }, work_cb_group_);
  }

  // 独立 1 Hz 雷达断流看门狗（不依赖 tf_publish_rate，使用节点 ROS 时钟兼容 use_sim_time）
  watchdog_timer_ = create_wall_timer(
      std::chrono::seconds(1), [this]() { onWatchdogTimer(); }, watchdog_cb_group_);

  // 动态参数校验与热更新回调
  param_cb_handle_ = add_on_set_parameters_callback(
      [this](const std::vector<rclcpp::Parameter>& params) { return onSetParameters(params); });

  // 若配置了 map_ssmap 或 map_yaml，直接加载（优先 .ssmap）；失败则返回 FAILURE 并回滚资源
  if (!map_ssmap_.empty()) {
    if (!loadMapFromSsmap(map_ssmap_)) {
      RCLCPP_ERROR(get_logger(), "map_ssmap load FAILED: %s", map_ssmap_.c_str());
      resetResources();
      return CallbackReturn::FAILURE;
    }
    RCLCPP_INFO(get_logger(), "atlas loaded from ssmap: %s", map_ssmap_.c_str());
  } else if (!map_yaml_.empty()) {
    if (!loadMapFromYaml(map_yaml_)) {
      RCLCPP_ERROR(get_logger(), "map_yaml load FAILED: %s", map_yaml_.c_str());
      resetResources();
      return CallbackReturn::FAILURE;
    }
    RCLCPP_INFO(get_logger(), "map loaded from yaml: %s", map_yaml_.c_str());
  }

  RCLCPP_INFO(get_logger(), "configured. waiting for map on '%s' and scans on '%s'",
              map_topic_.c_str(), scan_topic_.c_str());
  return CallbackReturn::SUCCESS;
}

LocalizerNode::CallbackReturn LocalizerNode::on_activate(const rclcpp_lifecycle::State&) {
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    has_scan_received_ = false;
    scan_timed_out_ = false;
    last_scan_rx_stamp_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
  }
  {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    for (auto& sc : secondary_scans_) {
      sc.valid = false;
      sc.scan = Scan{};
    }
  }
  if (pose_pub_) {
    pose_pub_->on_activate();
  }
  if (status_pub_) {
    status_pub_->on_activate();
  }
  if (hypotheses_pub_) {
    hypotheses_pub_->on_activate();
  }
  active_.store(true);
#ifdef SLOC_HAS_BOND
  if (enable_bond_ && opt_deps_) {
    opt_deps_->bond = std::make_unique<bond::Bond>("bond", get_name(), shared_from_this());
    opt_deps_->bond->setHeartbeatPeriod(0.10);
    opt_deps_->bond->setHeartbeatTimeout(4.0);
    opt_deps_->bond->start();
  }
#endif
  RCLCPP_INFO(get_logger(), "activated");
  (void)sd_notify_ready();
  return CallbackReturn::SUCCESS;
}

LocalizerNode::CallbackReturn LocalizerNode::on_deactivate(const rclcpp_lifecycle::State&) {
  active_.store(false);
#ifdef SLOC_HAS_BOND
  if (opt_deps_ && opt_deps_->bond) {
    opt_deps_->bond->breakBond();
    opt_deps_->bond.reset();
  }
#endif
  if (pose_pub_) {
    pose_pub_->on_deactivate();
  }
  if (status_pub_) {
    status_pub_->on_deactivate();
  }
  if (hypotheses_pub_) {
    hypotheses_pub_->on_deactivate();
  }
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    has_scan_received_ = false;
    scan_timed_out_ = false;
    last_scan_rx_stamp_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
  }
  {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    for (auto& sc : secondary_scans_) {
      sc.valid = false;
      sc.scan = Scan{};
    }
  }
  RCLCPP_INFO(get_logger(), "deactivated");
  return CallbackReturn::SUCCESS;
}

LocalizerNode::CallbackReturn LocalizerNode::on_cleanup(const rclcpp_lifecycle::State&) {
  resetResources();
  RCLCPP_INFO(get_logger(), "cleaned up");
  return CallbackReturn::SUCCESS;
}

LocalizerNode::CallbackReturn LocalizerNode::on_shutdown(const rclcpp_lifecycle::State&) {
  (void)sd_notify_stopping();
  resetResources();
  RCLCPP_INFO(get_logger(), "shut down");
  return CallbackReturn::SUCCESS;
}

bool LocalizerNode::applyMap(std::shared_ptr<OccupancyGrid> grid, bool keep_pose,
                             const std::string& map_yaml_hint) {
  auto pipe = getPipeline();
  if (!pipe) {
    return false;
  }
  if (!grid || grid->width <= 0 || grid->height <= 0 || !isFinitePositive(grid->resolution)) {
    RCLCPP_ERROR(get_logger(), "applyMap: invalid grid dimensions/resolution");
    return false;
  }
  const int map_w = grid->width;
  const int map_h = grid->height;
  const double map_res = grid->resolution;
  const double map_ox = grid->origin_x;
  const double map_oy = grid->origin_y;
  const bool first = !pipe->has_map();

  if (!pipe->load_map(std::move(grid), keep_pose, "", map_yaml_hint)) {
    RCLCPP_ERROR(get_logger(), "applyMap: LocalizerPipeline::load_map failed");
    return false;
  }
  const char* switch_tag = "";
  if (!first) {
    switch_tag = keep_pose ? " [switched, keep_pose]" : " [switched, global_relocalize]";
  }
  RCLCPP_INFO(get_logger(), "map applied: %dx%d @ %.3fm origin(%.2f,%.2f)%s", map_w, map_h, map_res,
              map_ox, map_oy, switch_tag);
  return true;
}

bool LocalizerNode::loadMapFromYaml(const std::string& yaml_path) {
  auto pipe = getPipeline();
  if (!pipe) {
    return false;
  }
  bool keep_pose = true;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    keep_pose = map_keep_pose_;
  }
  if (!pipe->load_map_yaml(yaml_path, keep_pose)) {
    const auto diag = pipe->diagnostics_snapshot();
    RCLCPP_ERROR(get_logger(), "load_map_yaml(%s): %s", yaml_path.c_str(),
                 diag.last_map_load_error.c_str());
    return false;
  }
  return true;
}

bool LocalizerNode::loadMapFromSsmap(const std::string& ssmap_path) {
  auto pipe = getPipeline();
  if (!pipe) {
    return false;
  }
  bool keep_pose = true;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    keep_pose = map_keep_pose_;
  }
  if (!pipe->load_ssmap(ssmap_path, keep_pose)) {
    const auto diag = pipe->diagnostics_snapshot();
    RCLCPP_ERROR(get_logger(), "load_ssmap(%s): %s", ssmap_path.c_str(),
                 diag.last_map_load_error.c_str());
    return false;
  }
  return true;
}

void LocalizerNode::onMap(const nav_msgs::msg::OccupancyGrid::SharedPtr m) {
  if (!m) {
    return;
  }
  if (m->info.width == 0 || m->info.height == 0 || !isFinitePositive(m->info.resolution)) {
    RCLCPP_ERROR(get_logger(), "invalid /map metadata: %ux%u res=%.4f", m->info.width,
                 m->info.height, m->info.resolution);
    return;
  }
  const std::size_t expected =
      static_cast<std::size_t>(m->info.width) * static_cast<std::size_t>(m->info.height);
  if (m->data.size() != expected) {
    RCLCPP_ERROR(get_logger(), "invalid /map data size: %zu != %zu", m->data.size(), expected);
    return;
  }
  const double origin_yaw = quatToYaw(m->info.origin.orientation);
  if (std::abs(origin_yaw) > kMaxOriginYawRad) {
    RCLCPP_WARN(get_logger(), "rejecting /map with non-zero origin orientation yaw=%.4f rad",
                origin_yaw);
    return;
  }

  auto grid = std::make_shared<OccupancyGrid>();
  grid->width = static_cast<int>(m->info.width);
  grid->height = static_cast<int>(m->info.height);
  grid->resolution = m->info.resolution;
  // 标准 ROS 左下角原点约定（与 T1.1/T1.2 一致）
  grid->origin_x = m->info.origin.position.x;
  grid->origin_y = m->info.origin.position.y;
  grid->cells = m->data;

  bool keep_pose = true;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    keep_pose = map_keep_pose_;
  }
  applyMap(std::move(grid), keep_pose);
}

void LocalizerNode::onOdom(const nav_msgs::msg::Odometry::SharedPtr m) {
  if (!m) {
    return;
  }
  auto pipe = getPipeline();
  if (!pipe) {
    return;
  }
  const Pose2 pose = odomToPose(*m);
  rclcpp::Time stamp(m->header.stamp);
  if (stamp.nanoseconds() == 0) {
    stamp = now();
  }
  pipe->push_odom(stamp.seconds(), pose, m->twist.twist.linear.x, m->twist.twist.linear.y,
                  m->twist.twist.angular.z);
}

void LocalizerNode::onImu(const sensor_msgs::msg::Imu::SharedPtr m) {
  if (!m) {
    return;
  }
  const double wz = m->angular_velocity.z;
  if (!std::isfinite(wz)) {
    return;
  }
  auto pipe = getPipeline();
  if (!pipe) {
    return;
  }
  rclcpp::Time stamp(m->header.stamp);
  if (stamp.nanoseconds() == 0) {
    stamp = now();
  }
  const double max_dt = max_imu_dt_.load();
  double bad_dt = 0.0;
  double roll_sample = 0.0;
  double pitch_sample = 0.0;
  if (m->orientation_covariance[0] >= 0.0 &&
      quat_to_roll_pitch(m->orientation.w, m->orientation.x, m->orientation.y, m->orientation.z,
                         roll_sample, pitch_sample) &&
      std::isfinite(roll_sample) && std::isfinite(pitch_sample)) {
    {
      std::lock_guard<std::mutex> lk(sensor_mtx_);
      imu_roll_ = roll_sample;
      imu_pitch_ = pitch_sample;
      has_imu_tilt_ = true;
    }
    pipe->push_imu_tilt(roll_sample, pitch_sample);
  }
  if (!pipe->push_imu_gyro(stamp.seconds(), wz, max_dt, &bad_dt)) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "dropping IMU sample with invalid dt=%.4f s (max=%.3f s)", bad_dt, max_dt);
  }
}

void LocalizerNode::onMapPath(const std_msgs::msg::String::SharedPtr m) {
  if (!m || m->data.empty()) {
    return;
  }
  RCLCPP_INFO(get_logger(), "map switch requested: %s", m->data.c_str());
  const bool is_ssmap =
      m->data.size() >= 6 && m->data.compare(m->data.size() - 6, 6, ".ssmap") == 0;
  if (is_ssmap) {
    loadMapFromSsmap(m->data);
  } else {
    loadMapFromYaml(m->data);
  }
}

void LocalizerNode::onHypotheses(const geometry_msgs::msg::PoseArray::SharedPtr m) {
  if (!m) {
    return;
  }
  auto pipe = getPipeline();
  if (!pipe) {
    return;
  }
  std::string map_frame;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    map_frame = map_frame_;
  }
  if (!m->header.frame_id.empty() && m->header.frame_id != map_frame) {
    RCLCPP_WARN(get_logger(), "ignoring global_hypotheses in frame '%s' (expected '%s')",
                m->header.frame_id.c_str(), map_frame.c_str());
    return;
  }
  std::vector<Pose2> ext_poses;
  ext_poses.reserve(m->poses.size());
  for (const auto& p : m->poses) {
    const double yaw = quatToYaw(p.orientation);
    if (std::isfinite(p.position.x) && std::isfinite(p.position.y) && std::isfinite(yaw)) {
      ext_poses.emplace_back(p.position.x, p.position.y, yaw);
    }
  }
  if (ext_poses.empty()) {
    return;
  }
  pipe->add_hypotheses(ext_poses);
  RCLCPP_INFO(get_logger(), "external hypotheses received: %zu", ext_poses.size());
}

bool LocalizerNode::lookupOdomAt(const rclcpp::Time& stamp, Pose2& out, bool& stale) {
  stale = false;
  std::string odom_frame;
  std::string base_frame;
  double timeout = 0.05;
  double timeout_s = 1.0;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    odom_frame = odom_frame_;
    base_frame = base_frame_;
    timeout = tf_lookup_timeout_;
    timeout_s = odom_timeout_;
  }

  // 1) 优先查 TF2 odom_frame -> base_frame
  std::shared_ptr<tf2_ros::Buffer> tf_buffer;
  {
    std::lock_guard<std::mutex> hlk(ros_handles_mtx_);
    tf_buffer = tf_buffer_;
  }
  if (tf_buffer) {
    try {
      tf2::TimePoint query = tf2::TimePointZero;
      if (stamp.nanoseconds() != 0) {
        query = tf2::TimePoint(std::chrono::nanoseconds(stamp.nanoseconds()));
      }
      const auto tf =
          tf_buffer->lookupTransform(odom_frame, base_frame, query, tf2::durationFromSec(timeout));
      out = Pose2(tf.transform.translation.x, tf.transform.translation.y,
                  quatToYaw(tf.transform.rotation));
      return true;
    } catch (const tf2::TransformException&) {
      // 回退至 LocalizerPipeline 里程计环形缓冲插值
    }
  }

  auto pipe = getPipeline();
  if (!pipe) {
    return false;
  }
  const double query_s = stamp.nanoseconds() > 0 ? stamp.seconds() : 0.0;
  double stale_age_s = 0.0;
  if (!pipe->lookup_odom(query_s, out, timeout_s, stale, stale_age_s)) {
    return false;
  }
  if (stale) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "odom is stale/out-of-range by %.3f s (timeout=%.2f s); falling back to odomless",
        stale_age_s, timeout_s);
    return false;
  }
  return true;
}

bool LocalizerNode::parseLaserScan(const sensor_msgs::msg::LaserScan& msg, bool populate_origins,
                                   Scan& out_scan, rclcpp::Time& out_stamp, bool require_tf) {
  std::string base_frame;
  int subsample = 1;
  double range_max_override = 0.0;
  double tf_timeout = 0.05;
  double lx = 0.0;
  double ly = 0.0;
  double lth = 0.0;
  bool use_tilt = false;
  double tilt_min_z = -0.15;
  double tilt_max_z = 2.0;
  ScanFilterConfig filter_cfg;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    base_frame = base_frame_;
    subsample = scan_subsample_;
    range_max_override = range_max_;
    tf_timeout = tf_lookup_timeout_;
    lx = laser_x_;
    ly = laser_y_;
    lth = laser_theta_;
    use_tilt = use_imu_tilt_compensation_;
    tilt_min_z = tilt_min_z_;
    tilt_max_z = tilt_max_z_;
    filter_cfg.self_crop_radius = scan_self_crop_radius_;
    filter_cfg.outlier_radius = scan_outlier_radius_;
  }
  double cur_roll = 0.0;
  double cur_pitch = 0.0;
  bool apply_tilt = false;
  if (use_tilt) {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    if (has_imu_tilt_) {
      cur_roll = imu_roll_;
      cur_pitch = imu_pitch_;
      apply_tilt = true;
    }
  }

  out_stamp = rclcpp::Time(msg.header.stamp);
  bool use_3d_tf = false;
  Eigen::Matrix3d R_bl = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t_bl = Eigen::Vector3d::Zero();
  std::shared_ptr<tf2_ros::Buffer> tf_buffer;
  {
    std::lock_guard<std::mutex> hlk(ros_handles_mtx_);
    tf_buffer = tf_buffer_;
  }
  if (tf_buffer && !msg.header.frame_id.empty() && msg.header.frame_id != base_frame) {
    try {
      tf2::TimePoint query = tf2::TimePointZero;
      if (out_stamp.nanoseconds() != 0) {
        query = tf2::TimePoint(std::chrono::nanoseconds(out_stamp.nanoseconds()));
      }
      geometry_msgs::msg::TransformStamped tf;
      try {
        tf = tf_buffer->lookupTransform(base_frame, msg.header.frame_id, query,
                                        tf2::durationFromSec(tf_timeout));
      } catch (const tf2::ExtrapolationException&) {
        tf = tf_buffer->lookupTransform(base_frame, msg.header.frame_id, tf2::TimePointZero,
                                        tf2::durationFromSec(tf_timeout));
      }
      const auto& q = tf.transform.rotation;
      Eigen::Quaterniond eq(q.w, q.x, q.y, q.z);
      if (eq.norm() > 1e-6) {
        eq.normalize();
        R_bl = eq.toRotationMatrix();
        t_bl = Eigen::Vector3d(tf.transform.translation.x, tf.transform.translation.y,
                               tf.transform.translation.z);
        use_3d_tf = true;
      }
    } catch (const tf2::TransformException&) {
      use_3d_tf = false;
    }
  }
  const bool need_tf_lookup = !msg.header.frame_id.empty() && msg.header.frame_id != base_frame;
  if (require_tf && need_tf_lookup && !use_3d_tf) {
    return false;
  }

  const Vec2 origin_b = use_3d_tf ? Vec2(t_bl.x(), t_bl.y()) : Vec2(lx, ly);
  double rmax = 1e6;
  if (range_max_override > 0.0) {
    rmax = range_max_override;
  } else if (std::isfinite(msg.range_max) && msg.range_max > 0.0) {
    rmax = static_cast<double>(msg.range_max);
  }
  double rmin = 0.0;
  if (std::isfinite(msg.range_min) && msg.range_min > 0.0) {
    rmin = static_cast<double>(msg.range_min);
  }
  const int n = static_cast<int>(msg.ranges.size());
  const int step = std::max(1, subsample);
  out_scan.points.clear();
  out_scan.origins.clear();
  out_scan.intensities.clear();
  out_scan.sensor_ids.clear();
  const bool has_intensities = msg.intensities.size() == msg.ranges.size();
  out_scan.points.reserve(static_cast<std::size_t>(n / step + 1));
  if (populate_origins) {
    out_scan.origins.reserve(static_cast<std::size_t>(n / step + 1));
  }

  double beam_dt = 0.0;
  const bool valid_inc = std::isfinite(msg.time_increment) && msg.time_increment > 0.0f &&
                         static_cast<double>(n) * static_cast<double>(msg.time_increment) <= 0.5;
  const bool valid_scan_t =
      std::isfinite(msg.scan_time) && msg.scan_time > 0.0f && msg.scan_time <= 0.5 && n > 1;
  if (valid_inc) {
    beam_dt = static_cast<double>(msg.time_increment);
  } else if (valid_scan_t) {
    beam_dt = static_cast<double>(msg.scan_time) / static_cast<double>(n);
  }

  double vx = 0.0;
  double vy = 0.0;
  double wz = 0.0;
  if (beam_dt > 0.0) {
    auto pipe = getPipeline();
    if (pipe) {
      const double q_s = out_stamp.nanoseconds() > 0 ? out_stamp.seconds() : 0.0;
      pipe->estimate_twist(q_s, max_imu_dt_.load(), vx, vy, wz);
    }
  }

  const double lc = std::cos(lth);
  const double ls = std::sin(lth);
  for (int i = 0; i < n; i += step) {
    const double r = static_cast<double>(msg.ranges[static_cast<std::size_t>(i)]);
    if (!std::isfinite(r) || r <= 0.0 || r < rmin || r >= rmax) {
      continue;
    }
    const double a = static_cast<double>(msg.angle_min) +
                     static_cast<double>(msg.angle_increment) * static_cast<double>(i);
    if (!std::isfinite(a)) {
      continue;
    }
    const double px = r * std::cos(a);
    const double py = r * std::sin(a);
    double bx = 0.0;
    double by = 0.0;
    Eigen::Vector3d p_base(0.0, 0.0, 0.0);
    if (use_3d_tf) {
      p_base = R_bl * Eigen::Vector3d(px, py, 0.0) + t_bl;
    } else {
      p_base.x() = lx + lc * px - ls * py;
      p_base.y() = ly + ls * px + lc * py;
    }
    if (apply_tilt) {
      Vec2 horiz;
      if (!project_3d_point_tilt_compensated(p_base, cur_roll, cur_pitch, tilt_min_z, tilt_max_z,
                                             horiz)) {
        continue;
      }
      bx = horiz.x();
      by = horiz.y();
    } else {
      bx = p_base.x();
      by = p_base.y();
    }
    if (has_intensities) {
      out_scan.intensities.push_back(msg.intensities[static_cast<std::size_t>(i)]);
    }
    if (beam_dt > 0.0) {
      const double dt_i = static_cast<double>(i) * beam_dt;
      const Vec2 deskewed = deskew_point(Vec2(bx, by), dt_i, vx, vy, wz);
      out_scan.points.emplace_back(deskewed.x(), deskewed.y());
      if (populate_origins) {
        out_scan.origins.push_back(deskew_point(origin_b, dt_i, vx, vy, wz));
      }
    } else {
      out_scan.points.emplace_back(bx, by);
      if (populate_origins) {
        out_scan.origins.push_back(origin_b);
      }
    }
  }
  if (filter_cfg.active()) {
    out_scan = filter_scan(out_scan, filter_cfg);
  }
  return !out_scan.points.empty();
}

void LocalizerNode::onSecondaryScan(std::size_t idx,
                                    const sensor_msgs::msg::LaserScan::SharedPtr m) {
  if (!active_.load() || !m) {
    return;
  }
  Scan parsed;
  rclcpp::Time stamp(0, 0, get_clock()->get_clock_type());
  if (!parseLaserScan(*m, true, parsed, stamp, /*require_tf=*/true)) {
    auto pipe = getPipeline();
    if (pipe) {
      const double ts = stamp.nanoseconds() > 0 ? stamp.seconds() : now().seconds();
      pipe->report_external_fault(
          make_fault(ts, FaultSource::kLocalizer, FaultSeverity::kWarn,
                     FaultCode::kRosTfExtrinsicFailed, static_cast<double>(idx), 0.0,
                     "secondary lidar TF extrinsic lookup or scan parse failed"));
    }
    return;
  }
  const double stamp_s = stamp.nanoseconds() > 0 ? stamp.seconds() : now().seconds();
  std::lock_guard<std::mutex> slk(sensor_mtx_);
  if (idx < secondary_scans_.size()) {
    parsed.sensor_ids.assign(parsed.points.size(), static_cast<std::uint8_t>(idx + 1u));
    secondary_scans_[idx].scan = std::move(parsed);
    secondary_scans_[idx].stamp_s = stamp_s;
    secondary_scans_[idx].valid = true;
  }
}

void LocalizerNode::onScan(const sensor_msgs::msg::LaserScan::SharedPtr m) {
  if (!active_.load() || !m) {
    return;
  }
  auto pipe = getPipeline();
  if (!pipe || !pipe->has_map()) {
    return;
  }

  int min_pts = 10;
  bool multi_lidar = false;
  double sync_win_s = 0.15;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    min_pts = min_scan_points_;
    multi_lidar = (scan_topics_.size() >= 2u);
    sync_win_s = multi_scan_sync_window_s_;
  }

  Scan scan;
  rclcpp::Time scan_stamp(0, 0, get_clock()->get_clock_type());
  if (!parseLaserScan(*m, multi_lidar, scan, scan_stamp)) {
    const double ts = scan_stamp.nanoseconds() > 0 ? scan_stamp.seconds() : now().seconds();
    pipe->report_external_fault(make_fault(ts, FaultSource::kLocalizer, FaultSeverity::kWarn,
                                           FaultCode::kEmptyOrInvalidScan,
                                           static_cast<double>(m->ranges.size()), 0.0,
                                           "primary lidar parseLaserScan failed or empty"));
  }

  if (multi_lidar) {
    scan.sensor_ids.assign(scan.points.size(), 0u);
    const double primary_s = scan_stamp.nanoseconds() > 0 ? scan_stamp.seconds() : now().seconds();
    std::vector<SecondaryScanCache> sec_copy;
    {
      std::lock_guard<std::mutex> slk(sensor_mtx_);
      for (const auto& sec : secondary_scans_) {
        if (!sec.valid || sec.scan.points.empty()) {
          continue;
        }
        if (std::abs(primary_s - sec.stamp_s) <= sync_win_s) {
          sec_copy.push_back(sec);
        }
      }
    }
    Pose2 odom_primary{};
    bool stale_p = false;
    double age_p = 0.0;
    const bool has_p_odom =
        pipe->lookup_odom(primary_s, odom_primary, sync_win_s, stale_p, age_p) && !stale_p;
    double vx = 0.0;
    double vy = 0.0;
    double wz = 0.0;
    pipe->estimate_twist(primary_s, max_imu_dt_.load(), vx, vy, wz);

    for (const auto& sec : sec_copy) {
      const double dt = sec.stamp_s - primary_s;
      Pose2 delta_p_to_s{};
      if (std::abs(dt) > 1e-4) {
        Pose2 odom_sec{};
        bool stale_s = false;
        double age_s = 0.0;
        const bool has_s_odom =
            has_p_odom && pipe->lookup_odom(sec.stamp_s, odom_sec, sync_win_s, stale_s, age_s) &&
            !stale_s;
        if (has_s_odom) {
          delta_p_to_s = odom_primary.inverse() * odom_sec;
        } else {
          delta_p_to_s = Pose2(vx * dt, vy * dt, wrap_angle(wz * dt));
        }
      }
      const Scan aligned =
          (std::abs(dt) > 1e-4) ? transform_scan_with_origins(delta_p_to_s, sec.scan) : sec.scan;
      append_aligned_scan(scan, aligned);
    }
  }
  if (static_cast<int>(scan.points.size()) < min_pts) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "dropping scan with %zu valid points (< min_scan_points=%d)",
                         scan.points.size(), min_pts);
    return;
  }

  Pose2 odom_at_scan{};
  bool odom_stale = false;
  const bool have_odom = lookupOdomAt(scan_stamp, odom_at_scan, odom_stale);

  const rclcpp::Time rx_now = now();
  const rclcpp::Time eff_scan_stamp = scan_stamp.nanoseconds() == 0 ? rx_now : scan_stamp;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    has_scan_received_ = true;
    scan_timed_out_ = false;
    last_scan_rx_stamp_ = rx_now;
  }

  const std::uint64_t map_epoch_before = pipe->map_epoch();
  double scan_ms = 0.0;
  const CoreOutput out = pipe->process_scan_with_odom(eff_scan_stamp.seconds(), scan, have_odom,
                                                      odom_at_scan, true, &scan_ms);
  const std::uint64_t map_epoch_after = pipe->map_epoch();
  if (map_epoch_after != map_epoch_before) {
    return;
  }
  const OutputSnapshot snap = buildSnapshot(*pipe, out, odom_stale, scan_ms);
  if (pipe->map_epoch() != map_epoch_after) {
    return;
  }
  publishOutputs(snap, eff_scan_stamp);
}

void LocalizerNode::onInitialPose(
    const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr m) {
  if (!m) {
    return;
  }
  auto pipe = getPipeline();
  if (!pipe) {
    return;
  }
  std::string map_frame;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    map_frame = map_frame_;
  }
  if (!m->header.frame_id.empty() && m->header.frame_id != map_frame) {
    RCLCPP_WARN(get_logger(), "ignoring initialpose in frame '%s' (expected '%s')",
                m->header.frame_id.c_str(), map_frame.c_str());
    return;
  }

  const auto& p = m->pose.pose.position;
  const Pose2 pose(p.x, p.y, quatToYaw(m->pose.pose.orientation));

  constexpr int kIdx[3] = {0, 1, 5};
  Cov3 cov = Cov3::Zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      cov(i, j) = m->pose.covariance[static_cast<std::size_t>(6 * kIdx[i] + kIdx[j])];
    }
  }

  pipe->set_initial_pose(pose, cov);
  RCLCPP_INFO(get_logger(), "initial pose set: (%.2f, %.2f, %.1f deg)", pose.x, pose.y,
              pose.theta * kDegPerRad);
}

void LocalizerNode::onGlobalRelocalize(const std_srvs::srv::Trigger::Request::SharedPtr,
                                       std_srvs::srv::Trigger::Response::SharedPtr res) {
  auto pipe = getPipeline();
  if (!pipe) {
    res->success = false;
    res->message = "not configured";
    return;
  }
  const bool ok = pipe->request_global(true, now().seconds());
  res->success = ok;
  if (ok) {
    res->message = "global relocalization requested";
  } else {
    res->message = "global relocalization rejected (not ready or already active)";
  }
}

void LocalizerNode::onSetFineMode(const std_srvs::srv::SetBool::Request::SharedPtr req,
                                  std_srvs::srv::SetBool::Response::SharedPtr res) {
  auto pipe = getPipeline();
  if (!pipe) {
    res->success = false;
    res->message = "not configured";
    return;
  }
  pipe->set_fine_mode(req->data);
  res->success = true;
  res->message = req->data ? "fine mode (docking) enabled" : "fine mode disabled";
  RCLCPP_INFO(get_logger(), "%s", res->message.c_str());
}

void LocalizerNode::onNoMotionUpdate(const std_srvs::srv::Empty::Request::SharedPtr,
                                     std_srvs::srv::Empty::Response::SharedPtr) {
  if (!active_.load()) {
    return;
  }
  auto pipe = getPipeline();
  if (!pipe || !pipe->has_map()) {
    return;
  }

  const rclcpp::Time update_stamp = now();
  double scan_timeout_s = 0.0;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    if (!has_scan_received_) {
      return;
    }
    scan_timeout_s = scan_timeout_;
    if (scan_timed_out_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "ignoring nomotion_update: laser scan stream has timed out");
      return;
    }
    if (scan_timeout_s > 0.0 && last_scan_rx_stamp_.nanoseconds() > 0) {
      const double scan_age_s = (update_stamp - last_scan_rx_stamp_).seconds();
      if (!std::isfinite(scan_age_s) || scan_age_s > scan_timeout_s) {
        scan_timed_out_ = true;
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "ignoring nomotion_update: cached scan age %.2fs exceeds scan_timeout %.2fs",
            scan_age_s, scan_timeout_s);
        return;
      }
    }
  }

  const std::uint64_t map_epoch_before = pipe->map_epoch();
  CoreOutput out;
  double scan_ms = 0.0;
  if (!pipe->nomotion_update(update_stamp.seconds(), out, &scan_ms, scan_timeout_s)) {
    return;
  }
  if (pipe->map_epoch() != map_epoch_before) {
    return;
  }
  const OutputSnapshot snap = buildSnapshot(*pipe, out, false, scan_ms);
  if (pipe->map_epoch() != map_epoch_before) {
    return;
  }
  publishOutputs(snap, update_stamp);
}

void LocalizerNode::onTfKeepaliveTimer() {
  if (!active_.load()) {
    return;
  }
  auto pipe = getPipeline();
  if (!pipe || !pipe->has_map() || pipe->state() == LocState::UNINIT) {
    return;
  }

  double tol = 0.1;
  std::string map_frame;
  std::string odom_frame;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    if (!active_.load() || !tf_broadcast_ || scan_timed_out_) {
      return;
    }
    tol = transform_tolerance_;
    map_frame = map_frame_;
    odom_frame = odom_frame_;
  }
  const Pose2 mo = pipe->map_to_odom();

  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster;
  {
    std::lock_guard<std::mutex> hlk(ros_handles_mtx_);
    tf_broadcaster = tf_broadcaster_;
  }
  if (!tf_broadcaster) {
    return;
  }
  geometry_msgs::msg::TransformStamped tf;
  tf.header.stamp = now() + rclcpp::Duration::from_seconds(tol);
  tf.header.frame_id = map_frame;
  tf.child_frame_id = odom_frame;
  tf.transform.translation.x = mo.x;
  tf.transform.translation.y = mo.y;
  tf.transform.rotation.z = std::sin(0.5 * mo.theta);
  tf.transform.rotation.w = std::cos(0.5 * mo.theta);
  tf_broadcaster->sendTransform(tf);
}

void LocalizerNode::onWatchdogTimer() {
  // 校验核心锁未死锁后向 systemd 喂狗（WatchdogSec）
  {
    auto pipe = getPipeline();
    std::lock_guard<std::mutex> lk(state_mtx_);
    (void)pipe;
  }
  (void)sd_notify_watchdog();

  if (!active_.load()) {
    return;
  }

  const rclcpp::Time t_now = now();
  double scan_age_s = 0.0;
  double timeout_s = 0.0;
  std::string base_frame;
  bool timed_out = false;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    timeout_s = scan_timeout_;
    if (timeout_s <= 0.0 || !has_scan_received_) {
      scan_timed_out_ = false;
      return;
    }
    scan_age_s = (t_now - last_scan_rx_stamp_).seconds();
    if (scan_age_s > timeout_s) {
      scan_timed_out_ = true;
      timed_out = true;
      base_frame = base_frame_;
    } else {
      scan_timed_out_ = false;
    }
  }

  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      status_pub;
  {
    std::lock_guard<std::mutex> hlk(ros_handles_mtx_);
    status_pub = status_pub_;
  }
  if (!timed_out || !status_pub || !status_pub->is_activated()) {
    return;
  }

  RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                       "scan stream timeout: %.2f s since last scan (> %.2f s)", scan_age_s,
                       timeout_s);

  using diagnostic_msgs::msg::DiagnosticStatus;
  diagnostic_msgs::msg::DiagnosticArray da;
  da.header.stamp = t_now;
  DiagnosticStatus st;
  st.name = "scan_localizer";
  st.hardware_id = base_frame;
  st.level = DiagnosticStatus::ERROR;
  st.message = "SCAN_TIMEOUT";
  diagnostic_msgs::msg::KeyValue kv;
  kv.key = "scan_age_s";
  kv.value = std::to_string(scan_age_s);
  st.values.push_back(kv);
  kv.key = "scan_timeout_s";
  kv.value = std::to_string(timeout_s);
  st.values.push_back(kv);
  da.status.push_back(std::move(st));
  status_pub->publish(da);
}

LocalizerNode::OutputSnapshot LocalizerNode::buildSnapshot(const LocalizerPipeline& pipe,
                                                           const CoreOutput& out, bool odom_stale,
                                                           double scan_ms) const {
  const PipelineDiagnostics diag = pipe.diagnostics_snapshot(&out);
  OutputSnapshot snap;
  snap.out = out;
  snap.scan_ms = scan_ms;
  snap.match_cpu_ms = diag.match_cpu_ms;
  snap.global_cpu_ms = diag.global_cpu_ms;
  snap.mapbuild_cpu_ms = diag.mapbuild_cpu_ms;
  snap.gyro_bias = diag.gyro_bias;
  snap.worker_busy = diag.worker_busy;
  snap.worker_completed = diag.worker_completed;
  snap.worker_dropped = diag.worker_dropped;
  snap.blackbox_dumps = diag.blackbox_dumps;
  snap.governor_enabled = diag.governor_enabled;
  snap.governor_status = diag.governor_status;
  snap.map_hash = diag.map_hash;
  snap.active_zones = diag.active_zones;
  snap.fine_on = diag.fine_on;
  snap.odom_stale = odom_stale;
  snap.last_map_load_ok = diag.last_map_load_ok;
  snap.last_map_load_error = diag.last_map_load_error;
  snap.hypotheses = diag.hypotheses;
  snap.calib = diag.calib;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    snap.tf_broadcast = tf_broadcast_;
    snap.transform_tolerance = transform_tolerance_;
    snap.map_frame = map_frame_;
    snap.odom_frame = odom_frame_;
    snap.base_frame = base_frame_;
  }
  snap.publish_tf = snap.tf_broadcast && diag.state != LocState::UNINIT;
  if (snap.publish_tf) {
    snap.map_to_odom = diag.map_to_odom;
  }
  return snap;
}

void LocalizerNode::publishOutputs(const OutputSnapshot& snap, const rclcpp::Time& stamp) {
  if (!active_.load()) {
    return;
  }

  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster;
  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr
      pose_pub;
  rclcpp_lifecycle::LifecyclePublisher<geometry_msgs::msg::PoseArray>::SharedPtr hypotheses_pub;
  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      status_pub;
  {
    std::lock_guard<std::mutex> hlk(ros_handles_mtx_);
    tf_broadcaster = tf_broadcaster_;
    pose_pub = pose_pub_;
    hypotheses_pub = hypotheses_pub_;
    status_pub = status_pub_;
  }

  // 1) TF: map -> odom
  if (snap.publish_tf && tf_broadcaster) {
    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp = stamp + rclcpp::Duration::from_seconds(snap.transform_tolerance);
    tf.header.frame_id = snap.map_frame;
    tf.child_frame_id = snap.odom_frame;
    tf.transform.translation.x = snap.map_to_odom.x;
    tf.transform.translation.y = snap.map_to_odom.y;
    tf.transform.rotation.z = std::sin(0.5 * snap.map_to_odom.theta);
    tf.transform.rotation.w = std::cos(0.5 * snap.map_to_odom.theta);
    tf_broadcaster->sendTransform(tf);
  }

  // 2) PoseWithCovarianceStamped（标准 6×6 槽位：{0, 1, 5} -> (x, y, yaw)）
  if (pose_pub && pose_pub->is_activated()) {
    geometry_msgs::msg::PoseWithCovarianceStamped pm;
    pm.header.stamp = stamp;
    pm.header.frame_id = snap.map_frame;
    pm.pose.pose.position.x = snap.out.pose.x;
    pm.pose.pose.position.y = snap.out.pose.y;
    pm.pose.pose.orientation.z = std::sin(0.5 * snap.out.pose.theta);
    pm.pose.pose.orientation.w = std::cos(0.5 * snap.out.pose.theta);
    pm.pose.covariance.fill(0.0);
    constexpr int kIdx[3] = {0, 1, 5};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        pm.pose.covariance[static_cast<std::size_t>(6 * kIdx[i] + kIdx[j])] =
            snap.out.covariance(i, j);
      }
    }
    pose_pub->publish(pm);
  }

  // 3) Hypotheses PoseArray（用于 RViz 可视化）
  if (hypotheses_pub && hypotheses_pub->is_activated()) {
    geometry_msgs::msg::PoseArray pa;
    pa.header.stamp = stamp;
    pa.header.frame_id = snap.map_frame;
    pa.poses.reserve(snap.hypotheses.size());
    for (const auto& h : snap.hypotheses) {
      geometry_msgs::msg::Pose pose_msg;
      pose_msg.position.x = h.x;
      pose_msg.position.y = h.y;
      pose_msg.orientation.z = std::sin(0.5 * h.theta);
      pose_msg.orientation.w = std::cos(0.5 * h.theta);
      pa.poses.push_back(pose_msg);
    }
    hypotheses_pub->publish(pa);
  }

  // 4) DiagnosticArray（使用标准 DiagnosticStatus 常量）
  if (status_pub && status_pub->is_activated()) {
    using diagnostic_msgs::msg::DiagnosticStatus;
    diagnostic_msgs::msg::DiagnosticArray da;
    da.header.stamp = stamp;
    DiagnosticStatus st;
    st.name = "scan_localizer";
    st.hardware_id = snap.base_frame;
    switch (snap.out.state) {
      case LocState::TRACKING:
        st.level = snap.odom_stale ? DiagnosticStatus::WARN : DiagnosticStatus::OK;
        st.message = snap.odom_stale ? "TRACKING (odom stale)" : "TRACKING";
        break;
      case LocState::DEGRADED:
        st.level = DiagnosticStatus::WARN;
        st.message = "DEGRADED";
        break;
      case LocState::LOST:
        st.level = DiagnosticStatus::ERROR;
        st.message = "LOST";
        break;
      case LocState::GLOBAL:
        st.level = DiagnosticStatus::WARN;
        st.message = "GLOBAL";
        break;
      default:
        st.level = DiagnosticStatus::STALE;
        st.message = "UNINIT";
        break;
    }
    diagnostic_msgs::msg::KeyValue kv;
    kv.key = "score";
    kv.value = std::to_string(snap.out.score);
    st.values.push_back(kv);
    kv.key = "inlier";
    kv.value = std::to_string(snap.out.inlier_ratio);
    st.values.push_back(kv);
    kv.key = "accepted";
    kv.value = snap.out.accepted ? "1" : "0";
    st.values.push_back(kv);
    kv.key = "reject_streak";
    kv.value = std::to_string(snap.out.reject_streak);
    st.values.push_back(kv);
    kv.key = "reject_flags";
    kv.value = std::to_string(snap.out.diag.reject_flags);
    st.values.push_back(kv);
    kv.key = "raw_score";
    kv.value = std::to_string(snap.out.diag.raw_score);
    st.values.push_back(kv);
    kv.key = "wall_visibility";
    kv.value = std::to_string(snap.out.diag.wall_visibility);
    st.values.push_back(kv);
    kv.key = "frontier_visibility";
    kv.value = std::to_string(snap.out.diag.frontier_visibility);
    st.values.push_back(kv);
    kv.key = "short_ratio";
    kv.value = std::to_string(snap.out.diag.short_ratio);
    st.values.push_back(kv);
    kv.key = "mahal_dist";
    kv.value = std::to_string(snap.out.diag.mahal_dist);
    st.values.push_back(kv);
    kv.key = "fine_mode";
    kv.value = snap.fine_on ? "1" : "0";
    st.values.push_back(kv);
    kv.key = "odom_stale";
    kv.value = snap.odom_stale ? "1" : "0";
    st.values.push_back(kv);
    kv.key = "tf_broadcast";
    kv.value = snap.tf_broadcast ? "1" : "0";
    st.values.push_back(kv);
    kv.key = "scan_ms";
    kv.value = std::to_string(snap.scan_ms);
    st.values.push_back(kv);
    kv.key = "match_cpu_ms";
    kv.value = std::to_string(snap.match_cpu_ms);
    st.values.push_back(kv);
    kv.key = "global_cpu_ms";
    kv.value = std::to_string(snap.global_cpu_ms);
    st.values.push_back(kv);
    kv.key = "mapbuild_cpu_ms";
    kv.value = std::to_string(snap.mapbuild_cpu_ms);
    st.values.push_back(kv);
    kv.key = "gyro_bias";
    kv.value = std::to_string(snap.gyro_bias);
    st.values.push_back(kv);
    kv.key = "worker_busy";
    kv.value = snap.worker_busy ? "1" : "0";
    st.values.push_back(kv);
    kv.key = "worker_completed";
    kv.value = std::to_string(snap.worker_completed);
    st.values.push_back(kv);
    kv.key = "worker_dropped";
    kv.value = std::to_string(snap.worker_dropped);
    st.values.push_back(kv);
    if (snap.governor_enabled) {
      append_governor_diagnostics(st, snap.governor_status);
    }
    kv.key = "blackbox_dumps";
    kv.value = std::to_string(snap.blackbox_dumps);
    st.values.push_back(kv);
    kv.key = "version";
    kv.value = sloc::version_string();
    st.values.push_back(kv);
    kv.key = "git_branch";
    kv.value = sloc::git_branch_string();
    st.values.push_back(kv);
    kv.key = "git_commit";
    kv.value = sloc::git_commit_string();
    st.values.push_back(kv);
    kv.key = "build_type";
    kv.value = sloc::build_type_string();
    st.values.push_back(kv);
    kv.key = "map_hash";
    kv.value = snap.map_hash;
    st.values.push_back(kv);
    kv.key = "active_zones";
    kv.value = snap.active_zones;
    st.values.push_back(kv);
    kv.key = "last_map_load_ok";
    kv.value = snap.last_map_load_ok ? "1" : "0";
    st.values.push_back(kv);
    if (!snap.last_map_load_error.empty()) {
      kv.key = "last_map_load_error";
      kv.value = snap.last_map_load_error;
      st.values.push_back(kv);
    }
    if (snap.calib.enabled) {
      kv.key = "calib_alarm";
      kv.value = calib_alarm_name(snap.calib.alarm);
      st.values.push_back(kv);
      kv.key = "calib_odom_lin_scale";
      kv.value = std::to_string(snap.calib.odom_linear_scale);
      st.values.push_back(kv);
      kv.key = "calib_odom_ang_scale";
      kv.value = std::to_string(snap.calib.odom_angular_scale);
      st.values.push_back(kv);
      kv.key = "calib_ext_dx_m";
      kv.value = std::to_string(snap.calib.extrinsic_dx_m);
      st.values.push_back(kv);
      kv.key = "calib_ext_dy_m";
      kv.value = std::to_string(snap.calib.extrinsic_dy_m);
      st.values.push_back(kv);
      kv.key = "calib_ext_dyaw_deg";
      kv.value = std::to_string(snap.calib.extrinsic_dyaw_rad * kDegPerRad);
      st.values.push_back(kv);
      if (snap.calib.alarm != CalibAlarm::kNone) {
        if (st.level == DiagnosticStatus::OK) {
          st.level = DiagnosticStatus::WARN;
          st.message = std::string("TRACKING (") + calib_alarm_name(snap.calib.alarm) + ")";
        }
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "online calibration alarm [%s]: odom_scale=(%.4f, %.4f) "
                             "ext_drift=(%.3fm, %.3fm, %.2f deg)",
                             calib_alarm_name(snap.calib.alarm), snap.calib.odom_linear_scale,
                             snap.calib.odom_angular_scale, snap.calib.extrinsic_dx_m,
                             snap.calib.extrinsic_dy_m, snap.calib.extrinsic_dyaw_rad * kDegPerRad);
      }
    }
    da.status.push_back(st);
    status_pub->publish(da);
  }
}

}  // namespace sloc

#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(sloc::LocalizerNode)
