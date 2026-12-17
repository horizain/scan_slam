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
// LocalizerNode 参数声明、读取校验与动态热更新（从 localizer_node.cpp 拆分）
// ============================================================================
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "scan_slam/ros/localizer_node.hpp"

namespace sloc {
namespace {

bool isFinitePositive(double v) {
  return std::isfinite(v) && v > 0.0;
}

bool isFiniteNonNegative(double v) {
  return std::isfinite(v) && v >= 0.0;
}

bool isReadOnlyAfterConfigure(const std::string& name) {
  return name == "autostart" || name == "map_topic" || name == "scan_topic" ||
         name == "odom_topic" || name == "imu_topic" || name == "initialpose_topic" ||
         name == "pose_topic" || name == "status_topic" || name == "hypotheses_topic" ||
         name == "global_hypotheses_topic" || name == "map_path_topic" ||
         name == "global_relocalize_service" || name == "set_fine_mode_service" ||
         name == "nomotion_update_service" || name == "base_frame" || name == "odom_frame" ||
         name == "map_frame" || name == "map_yaml" || name == "map_ssmap" ||
         name == "likelihood_sigma" || name == "ndt_voxel" || name == "tf_publish_rate" ||
         name == "global_async" || name == "blackbox_enabled" || name == "blackbox_output_dir" ||
         name == "pose_persist_path" || name == "semantic_zones_path" ||
         name == "control_socket_path" || name == "enable_active_shedding" ||
         name == "enable_bond" || name == "enable_resource_governor" ||
         name == "governor_core_stolen_warn_pct" || name == "governor_dry_run" ||
         name == "governor_enable_core_audit" || name == "governor_enable_external_monitor" ||
         name == "governor_expected_exclusive_cpus" || name == "governor_interval_ms" ||
         name == "governor_only_current_process" || name == "governor_require_exclusive_core" ||
         name == "load_map_service" || name == "lock_memory" || name == "map_max_memory_mb" ||
         name == "map_max_pool_levels" || name == "map_release_before_load" ||
         name == "multi_scan_sync_window_s" || name == "rt_sched_fifo_priority" ||
         name == "scan_topics" || name == "tilt_max_z" || name == "tilt_min_z" ||
         name == "use_imu_tilt_compensation";
}
}  // namespace

void LocalizerNode::declareParameters() {
  // 话题与服务（默认相对名，支持命名空间隔离）
  declare_parameter<std::string>("map_topic", map_topic_);
  declare_parameter<std::string>("scan_topic", scan_topic_);
  declare_parameter<std::vector<std::string>>("scan_topics", std::vector<std::string>{});
  declare_parameter<double>("multi_scan_sync_window_s", multi_scan_sync_window_s_);
  declare_parameter<std::string>("odom_topic", odom_topic_);
  declare_parameter<std::string>("imu_topic", imu_topic_);
  declare_parameter<std::string>("initialpose_topic", initialpose_topic_);
  declare_parameter<std::string>("pose_topic", pose_topic_);
  declare_parameter<std::string>("status_topic", status_topic_);
  declare_parameter<std::string>("hypotheses_topic", hypotheses_topic_);
  declare_parameter<std::string>("global_hypotheses_topic", global_hypotheses_topic_);
  declare_parameter<std::string>("map_path_topic", map_path_topic_);
  declare_parameter<std::string>("global_relocalize_service", global_relocalize_service_);
  declare_parameter<std::string>("set_fine_mode_service", set_fine_mode_service_);
  declare_parameter<std::string>("nomotion_update_service", nomotion_update_service_);
  declare_parameter<std::string>("load_map_service", load_map_service_);
  declare_parameter<bool>("enable_bond", enable_bond_);

  // 坐标系
  declare_parameter<std::string>("base_frame", base_frame_);
  declare_parameter<std::string>("odom_frame", odom_frame_);
  declare_parameter<std::string>("map_frame", map_frame_);

  // 匹配器与地图场
  declare_parameter<std::string>("matcher", matcher_name_);
  declare_parameter<double>("likelihood_sigma", likelihood_sigma_);
  declare_parameter<double>("ndt_voxel", ndt_voxel_);
  declare_parameter<bool>("use_global_search", use_global_search_);
  declare_parameter<bool>("global_async", global_async_);
  declare_parameter<int>("global_beams_subsample", global_beams_subsample_);
  declare_parameter<double>("global_max_time_ms", global_max_time_ms_);
  declare_parameter<int>("global_worker_nice", global_worker_nice_);
  declare_parameter<std::vector<int64_t>>("global_worker_cpu_affinity", std::vector<int64_t>{});
  declare_parameter<double>("global_retry_cooldown_s", global_retry_cooldown_s_);
  declare_parameter<double>("global_retry_move_m", global_retry_move_m_);
  // P0 协方差下限、高置信度 kMahal 软门控与里程计跳变防护
  declare_parameter<double>("min_pred_trans_var", core_cfg_.min_pred_trans_var);
  declare_parameter<double>("min_pred_rot_var", core_cfg_.min_pred_rot_var);
  declare_parameter<double>("mahal_soft_min_score", core_cfg_.mahal_soft_min_score);
  declare_parameter<double>("mahal_soft_min_inlier", core_cfg_.mahal_soft_min_inlier);
  declare_parameter<double>("mahal_soft_max_cond", core_cfg_.mahal_soft_max_cond);
  declare_parameter<double>("odom_jump_max_trans", core_cfg_.odom_jump_max_trans);
  declare_parameter<double>("odom_jump_max_rot", core_cfg_.odom_jump_max_rot);
  declare_parameter<bool>("blackbox_enabled", blackbox_enabled_);
  declare_parameter<bool>("enable_resource_governor", enable_resource_governor_);
  declare_parameter<bool>("governor_dry_run", governor_dry_run_);
  declare_parameter<int>("governor_interval_ms", governor_interval_ms_);
  declare_parameter<bool>("governor_only_current_process", governor_only_current_process_);
  declare_parameter<bool>("enable_active_shedding", enable_active_shedding_);
  declare_parameter<bool>("governor_enable_external_monitor", governor_enable_external_monitor_);
  declare_parameter<bool>("governor_enable_core_audit", governor_enable_core_audit_);
  declare_parameter<bool>("governor_require_exclusive_core", governor_require_exclusive_core_);
  declare_parameter<std::vector<int64_t>>("governor_expected_exclusive_cpus",
                                          std::vector<int64_t>{});
  declare_parameter<double>("governor_core_stolen_warn_pct", governor_core_stolen_warn_pct_);
  declare_parameter<bool>("lock_memory", lock_memory_);
  declare_parameter<int>("rt_sched_fifo_priority", rt_sched_fifo_priority_);
  declare_parameter<std::string>("blackbox_output_dir", blackbox_output_dir_);
  declare_parameter<std::string>("pose_persist_path", pose_persist_path_);
  declare_parameter<double>("pose_persist_interval_s", pose_persist_interval_s_);
  declare_parameter<std::string>("semantic_zones_path", semantic_zones_path_);
  declare_parameter<std::string>("control_socket_path", control_socket_path_);
  declare_parameter<bool>("semantic_zones_strict_hash", semantic_zones_strict_hash_);

  // TF 与扫描预处理
  declare_parameter<double>("transform_tolerance", transform_tolerance_);
  declare_parameter<bool>("tf_broadcast", tf_broadcast_);
  declare_parameter<double>("tf_publish_rate", tf_publish_rate_);
  declare_parameter<double>("tf_lookup_timeout", tf_lookup_timeout_);
  declare_parameter<int>("scan_subsample", scan_subsample_);
  declare_parameter<int>("min_scan_points", min_scan_points_);
  declare_parameter<double>("range_max_override", range_max_);
  declare_parameter<double>("scan_self_crop_radius", scan_self_crop_radius_);
  declare_parameter<double>("scan_outlier_radius", scan_outlier_radius_);
  declare_parameter<double>("max_imu_dt", max_imu_dt_.load());
  declare_parameter<double>("odom_timeout", odom_timeout_);
  declare_parameter<double>("scan_timeout", scan_timeout_);

  // 传感器外参回退（无 TF 时使用）
  declare_parameter<double>("laser_x", laser_x_);
  declare_parameter<double>("laser_y", laser_y_);
  declare_parameter<double>("laser_theta", laser_theta_);
  declare_parameter<bool>("use_imu_tilt_compensation", use_imu_tilt_compensation_);
  declare_parameter<double>("tilt_min_z", tilt_min_z_);
  declare_parameter<double>("tilt_max_z", tilt_max_z_);
  declare_parameter<bool>("online_calib_enabled", online_calib_enabled_);
  declare_parameter<double>("online_calib_max_odom_scale_err", online_calib_max_odom_scale_err_);
  declare_parameter<double>("online_calib_max_ext_xy_m", online_calib_max_ext_xy_m_);
  declare_parameter<double>("online_calib_max_ext_yaw_deg", online_calib_max_ext_yaw_deg_);

  // 地图管理
  declare_parameter<std::string>("map_yaml", map_yaml_);
  declare_parameter<std::string>("map_ssmap", map_ssmap_);
  declare_parameter<bool>("map_keep_pose", map_keep_pose_);
  declare_parameter<bool>("map_release_before_load", map_release_before_load_);
  declare_parameter<int>("map_max_pool_levels", map_max_pool_levels_);
  declare_parameter<int>("map_max_memory_mb", map_max_memory_mb_);

  // 门限与状态机
  declare_parameter<double>("min_inlier_ratio", core_cfg_.min_inlier_ratio);
  declare_parameter<double>("min_score", core_cfg_.min_score);
  declare_parameter<double>("mahal_gate", core_cfg_.mahal_gate);
  declare_parameter<double>("max_cov_eig", core_cfg_.max_cov_eig);
  declare_parameter<int>("degraded_after", core_cfg_.degraded_after);
  declare_parameter<int>("lost_after", core_cfg_.lost_after);
  declare_parameter<int>("recover_confirm_frames", core_cfg_.recover_confirm_frames);
  declare_parameter<int>("global_timeout_scans", core_cfg_.global_timeout_scans);
  declare_parameter<double>("max_pred_trans_var", core_cfg_.max_pred_trans_var);
  declare_parameter<double>("max_pred_rot_var", core_cfg_.max_pred_rot_var);

  // 预测噪声与 IMU 融合
  declare_parameter<bool>("use_imu", core_cfg_.use_imu_yaw);
  declare_parameter<bool>("enable_imu_scale_guard", core_cfg_.enable_imu_scale_guard);
  declare_parameter<bool>("enable_ieskf_tracking", core_cfg_.enable_ieskf_tracking);
  declare_parameter<bool>("enable_lifelong_session_submap",
                          core_cfg_.enable_lifelong_session_submap);
  declare_parameter<int>("lifelong_submap_max_scans", core_cfg_.lifelong_submap_max_scans);
  declare_parameter<double>("lifelong_keyframe_dist_m", core_cfg_.lifelong_keyframe_dist_m);
  declare_parameter<double>("lifelong_keyframe_ang_rad", core_cfg_.lifelong_keyframe_ang_rad);
  declare_parameter<double>("lifelong_fallback_min_score", core_cfg_.lifelong_fallback_min_score);
  declare_parameter<bool>("enable_bev_global_recall", true);
  declare_parameter<double>("odom_trans_var_per_m", core_cfg_.odom_trans_var_per_m);
  declare_parameter<double>("odom_rot_var_per_rad", core_cfg_.odom_rot_var_per_rad);
  declare_parameter<double>("odom_rot_var_per_m", core_cfg_.odom_rot_var_per_m);
  declare_parameter<double>("imu_rot_var_per_rad", core_cfg_.imu_rot_var_per_rad);

  // 匹配器选项
  declare_parameter<double>("match_window_lin", core_cfg_.match_opt.window_lin);
  declare_parameter<double>("match_window_ang", core_cfg_.match_opt.window_ang);
  declare_parameter<double>("match_step_lin", core_cfg_.match_opt.step_lin);
  declare_parameter<double>("match_step_ang", core_cfg_.match_opt.step_ang);
  declare_parameter<double>("huber_delta", core_cfg_.match_opt.huber_delta);
  declare_parameter<double>("trim_dist", core_cfg_.match_opt.trim_dist);

  // autostart：默认 false 以适配 Nav2 lifecycle_manager；演示/测试可在 launch 覆写 true
  declare_parameter<bool>("autostart", false);
}

bool LocalizerNode::readAndValidateParameters() {
  const std::string map_topic = get_parameter("map_topic").as_string();
  const std::string scan_topic = get_parameter("scan_topic").as_string();
  const auto scan_topics = get_parameter("scan_topics").as_string_array();
  const double multi_scan_sync_window_s = get_parameter("multi_scan_sync_window_s").as_double();
  const std::string odom_topic = get_parameter("odom_topic").as_string();
  const std::string imu_topic = get_parameter("imu_topic").as_string();
  const std::string initialpose_topic = get_parameter("initialpose_topic").as_string();
  const std::string pose_topic = get_parameter("pose_topic").as_string();
  const std::string status_topic = get_parameter("status_topic").as_string();
  const std::string hypotheses_topic = get_parameter("hypotheses_topic").as_string();
  const std::string global_hypotheses_topic = get_parameter("global_hypotheses_topic").as_string();
  const std::string map_path_topic = get_parameter("map_path_topic").as_string();
  const std::string global_srv = get_parameter("global_relocalize_service").as_string();
  const std::string fine_srv = get_parameter("set_fine_mode_service").as_string();
  const std::string nomotion_srv = get_parameter("nomotion_update_service").as_string();
  const std::string load_map_srv = get_parameter("load_map_service").as_string();
  const bool enable_bond = get_parameter("enable_bond").as_bool();

  const std::string base_frame = get_parameter("base_frame").as_string();
  const std::string odom_frame = get_parameter("odom_frame").as_string();
  const std::string map_frame = get_parameter("map_frame").as_string();
  const std::string matcher_name = get_parameter("matcher").as_string();

  const double likelihood_sigma = get_parameter("likelihood_sigma").as_double();
  const double ndt_voxel = get_parameter("ndt_voxel").as_double();
  const bool use_global_search = get_parameter("use_global_search").as_bool();
  const bool global_async = get_parameter("global_async").as_bool();
  const int global_beams_subsample =
      static_cast<int>(get_parameter("global_beams_subsample").as_int());
  const double global_max_time_ms = get_parameter("global_max_time_ms").as_double();
  const bool enable_bev_global_recall = get_parameter("enable_bev_global_recall").as_bool();
  const int global_worker_nice = static_cast<int>(get_parameter("global_worker_nice").as_int());
  const auto raw_cpu_aff = get_parameter("global_worker_cpu_affinity").as_integer_array();
  std::vector<int> global_worker_cpu_affinity;
  global_worker_cpu_affinity.reserve(raw_cpu_aff.size());
  for (int64_t cpu : raw_cpu_aff) {
    if (cpu < 0 || cpu > 1023) {
      RCLCPP_ERROR(get_logger(), "global_worker_cpu_affinity entry %s out of [0, 1023]",
                   std::to_string(cpu).c_str());
      return false;
    }
    global_worker_cpu_affinity.push_back(static_cast<int>(cpu));
  }
  const double global_retry_cooldown_s = get_parameter("global_retry_cooldown_s").as_double();
  const double global_retry_move_m = get_parameter("global_retry_move_m").as_double();
  const bool blackbox_enabled = get_parameter("blackbox_enabled").as_bool();
  enable_resource_governor_ = get_parameter("enable_resource_governor").as_bool();
  governor_dry_run_ = get_parameter("governor_dry_run").as_bool();
  governor_interval_ms_ = static_cast<int>(get_parameter("governor_interval_ms").as_int());
  governor_only_current_process_ = get_parameter("governor_only_current_process").as_bool();
  enable_active_shedding_ = get_parameter("enable_active_shedding").as_bool();
  governor_enable_external_monitor_ = get_parameter("governor_enable_external_monitor").as_bool();
  governor_enable_core_audit_ = get_parameter("governor_enable_core_audit").as_bool();
  governor_require_exclusive_core_ = get_parameter("governor_require_exclusive_core").as_bool();
  const auto raw_excl_cpus = get_parameter("governor_expected_exclusive_cpus").as_integer_array();
  governor_expected_exclusive_cpus_.clear();
  governor_expected_exclusive_cpus_.reserve(raw_excl_cpus.size());
  for (int64_t cpu : raw_excl_cpus) {
    if (cpu < 0 || cpu > 1023) {
      RCLCPP_ERROR(get_logger(), "governor_expected_exclusive_cpus entry %s out of [0, 1023]",
                   std::to_string(cpu).c_str());
      return false;
    }
    governor_expected_exclusive_cpus_.push_back(static_cast<int>(cpu));
  }
  governor_core_stolen_warn_pct_ = get_parameter("governor_core_stolen_warn_pct").as_double();
  lock_memory_ = get_parameter("lock_memory").as_bool();
  rt_sched_fifo_priority_ = static_cast<int>(get_parameter("rt_sched_fifo_priority").as_int());
  if (rt_sched_fifo_priority_ < 0 || rt_sched_fifo_priority_ > 80) {
    RCLCPP_ERROR(get_logger(), "rt_sched_fifo_priority (%d) out of [0, 80]",
                 rt_sched_fifo_priority_);
    return false;
  }
  const std::string blackbox_output_dir = get_parameter("blackbox_output_dir").as_string();
  const std::string pose_persist_path = get_parameter("pose_persist_path").as_string();
  const double pose_persist_interval_s = get_parameter("pose_persist_interval_s").as_double();
  const std::string semantic_zones_path = get_parameter("semantic_zones_path").as_string();
  const std::string control_socket_path = get_parameter("control_socket_path").as_string();
  const bool semantic_zones_strict_hash = get_parameter("semantic_zones_strict_hash").as_bool();
  const double transform_tolerance = get_parameter("transform_tolerance").as_double();
  const bool tf_broadcast = get_parameter("tf_broadcast").as_bool();
  const double tf_publish_rate = get_parameter("tf_publish_rate").as_double();
  const double tf_lookup_timeout = get_parameter("tf_lookup_timeout").as_double();
  const int scan_subsample = static_cast<int>(get_parameter("scan_subsample").as_int());
  const int min_scan_points = static_cast<int>(get_parameter("min_scan_points").as_int());
  const double range_max = get_parameter("range_max_override").as_double();
  const double scan_self_crop_radius = get_parameter("scan_self_crop_radius").as_double();
  const double scan_outlier_radius = get_parameter("scan_outlier_radius").as_double();
  const double max_imu_dt = get_parameter("max_imu_dt").as_double();
  const double odom_timeout = get_parameter("odom_timeout").as_double();
  const double scan_timeout = get_parameter("scan_timeout").as_double();
  const double laser_x = get_parameter("laser_x").as_double();
  const double laser_y = get_parameter("laser_y").as_double();
  const double laser_theta = get_parameter("laser_theta").as_double();
  const bool use_imu_tilt_compensation = get_parameter("use_imu_tilt_compensation").as_bool();
  const double tilt_min_z = get_parameter("tilt_min_z").as_double();
  const double tilt_max_z = get_parameter("tilt_max_z").as_double();
  const bool online_calib_enabled = get_parameter("online_calib_enabled").as_bool();
  const double online_calib_max_odom_scale_err =
      get_parameter("online_calib_max_odom_scale_err").as_double();
  const double online_calib_max_ext_xy_m = get_parameter("online_calib_max_ext_xy_m").as_double();
  const double online_calib_max_ext_yaw_deg =
      get_parameter("online_calib_max_ext_yaw_deg").as_double();
  const std::string map_yaml = get_parameter("map_yaml").as_string();
  const std::string map_ssmap = get_parameter("map_ssmap").as_string();
  const bool map_keep_pose = get_parameter("map_keep_pose").as_bool();
  const bool map_release_before_load = get_parameter("map_release_before_load").as_bool();
  const int map_max_pool_levels = get_parameter("map_max_pool_levels").as_int();
  const int map_max_memory_mb = get_parameter("map_max_memory_mb").as_int();

  CoreConfig cfg{};
  cfg.min_inlier_ratio = get_parameter("min_inlier_ratio").as_double();
  cfg.min_score = get_parameter("min_score").as_double();
  cfg.mahal_gate = get_parameter("mahal_gate").as_double();
  cfg.max_cov_eig = get_parameter("max_cov_eig").as_double();
  cfg.degraded_after = static_cast<int>(get_parameter("degraded_after").as_int());
  cfg.lost_after = static_cast<int>(get_parameter("lost_after").as_int());
  cfg.recover_confirm_frames = static_cast<int>(get_parameter("recover_confirm_frames").as_int());
  cfg.global_timeout_scans = static_cast<int>(get_parameter("global_timeout_scans").as_int());
  cfg.max_pred_trans_var = get_parameter("max_pred_trans_var").as_double();
  cfg.max_pred_rot_var = get_parameter("max_pred_rot_var").as_double();
  cfg.use_imu_yaw = get_parameter("use_imu").as_bool();
  cfg.enable_imu_scale_guard = get_parameter("enable_imu_scale_guard").as_bool();
  cfg.enable_ieskf_tracking = get_parameter("enable_ieskf_tracking").as_bool();
  cfg.enable_lifelong_session_submap = get_parameter("enable_lifelong_session_submap").as_bool();
  cfg.lifelong_submap_max_scans =
      static_cast<int>(get_parameter("lifelong_submap_max_scans").as_int());
  cfg.lifelong_keyframe_dist_m = get_parameter("lifelong_keyframe_dist_m").as_double();
  cfg.lifelong_keyframe_ang_rad = get_parameter("lifelong_keyframe_ang_rad").as_double();
  cfg.lifelong_fallback_min_score = get_parameter("lifelong_fallback_min_score").as_double();
  cfg.min_pred_trans_var = get_parameter("min_pred_trans_var").as_double();
  cfg.min_pred_rot_var = get_parameter("min_pred_rot_var").as_double();
  cfg.mahal_soft_min_score = get_parameter("mahal_soft_min_score").as_double();
  cfg.mahal_soft_min_inlier = get_parameter("mahal_soft_min_inlier").as_double();
  cfg.mahal_soft_max_cond = get_parameter("mahal_soft_max_cond").as_double();
  cfg.odom_jump_max_trans = get_parameter("odom_jump_max_trans").as_double();
  cfg.odom_jump_max_rot = get_parameter("odom_jump_max_rot").as_double();
  cfg.odom_trans_var_per_m = get_parameter("odom_trans_var_per_m").as_double();
  cfg.odom_rot_var_per_rad = get_parameter("odom_rot_var_per_rad").as_double();
  cfg.odom_rot_var_per_m = get_parameter("odom_rot_var_per_m").as_double();
  cfg.imu_rot_var_per_rad = get_parameter("imu_rot_var_per_rad").as_double();
  cfg.match_opt.window_lin = get_parameter("match_window_lin").as_double();
  cfg.match_opt.window_ang = get_parameter("match_window_ang").as_double();
  cfg.match_opt.step_lin = get_parameter("match_step_lin").as_double();
  cfg.match_opt.step_ang = get_parameter("match_step_ang").as_double();
  cfg.match_opt.huber_delta = get_parameter("huber_delta").as_double();
  cfg.match_opt.trim_dist = get_parameter("trim_dist").as_double();

  if (!isValidMatcherName(matcher_name)) {
    RCLCPP_ERROR(get_logger(), "invalid matcher '%s'", matcher_name.c_str());
    return false;
  }
  if (base_frame.empty() || odom_frame.empty() || map_frame.empty()) {
    RCLCPP_ERROR(get_logger(), "frame names must be non-empty");
    return false;
  }
  if (!isFinitePositive(likelihood_sigma) || !isFinitePositive(ndt_voxel) ||
      !isFiniteNonNegative(transform_tolerance) || !isFiniteNonNegative(tf_publish_rate) ||
      !isFiniteNonNegative(tf_lookup_timeout) || scan_subsample < 1 || min_scan_points < 3 ||
      !isFiniteNonNegative(range_max) || !isFiniteNonNegative(scan_self_crop_radius) ||
      !isFiniteNonNegative(scan_outlier_radius) || !isFiniteNonNegative(pose_persist_interval_s) ||
      global_beams_subsample < 1 || !isFiniteNonNegative(global_max_time_ms) ||
      !isFinitePositive(max_imu_dt) || !isFinitePositive(odom_timeout) ||
      !isFiniteNonNegative(scan_timeout) || !isFinitePositive(multi_scan_sync_window_s) ||
      map_max_pool_levels < 1 || map_max_pool_levels > 16 || map_max_memory_mb < 0 ||
      !std::isfinite(laser_x) || !std::isfinite(laser_y) || !std::isfinite(laser_theta) ||
      !std::isfinite(tilt_min_z) || !std::isfinite(tilt_max_z)) {
    RCLCPP_ERROR(get_logger(), "invalid sensor/TF numeric parameter out of range");
    return false;
  }
  if (!std::isfinite(cfg.min_inlier_ratio) || cfg.min_inlier_ratio <= 0.0 ||
      cfg.min_inlier_ratio > 1.0 || !std::isfinite(cfg.min_score) || cfg.min_score < 0.0 ||
      cfg.min_score > 1.0 || !isFinitePositive(cfg.mahal_gate) ||
      !isFinitePositive(cfg.max_cov_eig) || cfg.degraded_after < 1 ||
      cfg.lost_after < cfg.degraded_after || cfg.recover_confirm_frames < 1 ||
      cfg.global_timeout_scans < 0 || !isFiniteNonNegative(cfg.min_pred_trans_var) ||
      !isFiniteNonNegative(cfg.min_pred_rot_var) || !std::isfinite(cfg.mahal_soft_min_score) ||
      cfg.mahal_soft_min_score < 0.0 || cfg.mahal_soft_min_score > 1.0 ||
      !std::isfinite(cfg.mahal_soft_min_inlier) || cfg.mahal_soft_min_inlier < 0.0 ||
      cfg.mahal_soft_min_inlier > 1.0 || !isFinitePositive(cfg.mahal_soft_max_cond) ||
      !isFiniteNonNegative(cfg.odom_jump_max_trans) ||
      !isFiniteNonNegative(cfg.odom_jump_max_rot) || !isFiniteNonNegative(cfg.max_pred_trans_var) ||
      !isFiniteNonNegative(cfg.max_pred_rot_var) ||
      (cfg.max_pred_trans_var > 0.0 && cfg.max_pred_trans_var < cfg.min_pred_trans_var) ||
      (cfg.max_pred_rot_var > 0.0 && cfg.max_pred_rot_var < cfg.min_pred_rot_var) ||
      !isFinitePositive(cfg.odom_trans_var_per_m) || !isFinitePositive(cfg.odom_rot_var_per_rad) ||
      !isFinitePositive(cfg.odom_rot_var_per_m) || !isFinitePositive(cfg.imu_rot_var_per_rad) ||
      !isFinitePositive(cfg.match_opt.window_lin) || !isFinitePositive(cfg.match_opt.window_ang) ||
      !isFinitePositive(cfg.match_opt.step_lin) || !isFinitePositive(cfg.match_opt.step_ang) ||
      !isFinitePositive(cfg.match_opt.huber_delta) || !isFinitePositive(cfg.match_opt.trim_dist)) {
    RCLCPP_ERROR(get_logger(), "invalid core/matcher numeric parameter out of range");
    return false;
  }

  std::lock_guard<std::mutex> lk(state_mtx_);
  map_topic_ = map_topic;
  scan_topic_ = scan_topic;
  scan_topics_ = scan_topics;
  multi_scan_sync_window_s_ = multi_scan_sync_window_s;
  odom_topic_ = odom_topic;
  imu_topic_ = imu_topic;
  initialpose_topic_ = initialpose_topic;
  pose_topic_ = pose_topic;
  status_topic_ = status_topic;
  hypotheses_topic_ = hypotheses_topic;
  global_hypotheses_topic_ = global_hypotheses_topic;
  map_path_topic_ = map_path_topic;
  global_relocalize_service_ = global_srv;
  set_fine_mode_service_ = fine_srv;
  nomotion_update_service_ = nomotion_srv;
  load_map_service_ = load_map_srv;
  enable_bond_ = enable_bond;

  base_frame_ = base_frame;
  odom_frame_ = odom_frame;
  map_frame_ = map_frame;
  matcher_name_ = matcher_name;
  likelihood_sigma_ = likelihood_sigma;
  ndt_voxel_ = ndt_voxel;
  use_global_search_ = use_global_search;
  global_async_ = global_async;
  global_beams_subsample_ = global_beams_subsample;
  global_max_time_ms_ = global_max_time_ms;
  enable_bev_global_recall_ = enable_bev_global_recall;
  global_worker_nice_ = global_worker_nice;
  global_worker_cpu_affinity_ = std::move(global_worker_cpu_affinity);
  global_retry_cooldown_s_ = std::max(0.0, global_retry_cooldown_s);
  global_retry_move_m_ = std::max(0.0, global_retry_move_m);
  blackbox_enabled_ = blackbox_enabled;
  blackbox_output_dir_ = blackbox_output_dir;
  pose_persist_path_ = pose_persist_path;
  pose_persist_interval_s_ = pose_persist_interval_s;
  semantic_zones_path_ = semantic_zones_path;
  control_socket_path_ = control_socket_path;
  semantic_zones_strict_hash_ = semantic_zones_strict_hash;
  transform_tolerance_ = transform_tolerance;
  tf_broadcast_ = tf_broadcast;
  tf_publish_rate_ = tf_publish_rate;
  tf_lookup_timeout_ = tf_lookup_timeout;
  scan_subsample_ = scan_subsample;
  min_scan_points_ = min_scan_points;
  range_max_ = range_max;
  scan_self_crop_radius_ = scan_self_crop_radius;
  scan_outlier_radius_ = scan_outlier_radius;
  max_imu_dt_.store(max_imu_dt);
  odom_timeout_ = odom_timeout;
  scan_timeout_ = scan_timeout;
  laser_x_ = laser_x;
  laser_y_ = laser_y;
  laser_theta_ = laser_theta;
  use_imu_tilt_compensation_ = use_imu_tilt_compensation;
  tilt_min_z_ = tilt_min_z;
  tilt_max_z_ = tilt_max_z;
  online_calib_enabled_ = online_calib_enabled;
  online_calib_max_odom_scale_err_ = online_calib_max_odom_scale_err;
  online_calib_max_ext_xy_m_ = online_calib_max_ext_xy_m;
  online_calib_max_ext_yaw_deg_ = online_calib_max_ext_yaw_deg;
  map_yaml_ = map_yaml;
  map_ssmap_ = map_ssmap;
  map_keep_pose_ = map_keep_pose;
  map_release_before_load_ = map_release_before_load;
  map_max_pool_levels_ = map_max_pool_levels;
  map_max_memory_mb_ = map_max_memory_mb;
  core_cfg_ = cfg;
  return true;
}

namespace {
bool applyLifelongParam(const rclcpp::Parameter& p, sloc::CoreConfig& next_cfg, bool& core_changed,
                        std::string& err_reason) {
  const auto& name = p.get_name();
  if (name == "enable_lifelong_session_submap") {
    next_cfg.enable_lifelong_session_submap = p.as_bool();
    core_changed = true;
    return true;
  }
  if (name == "lifelong_submap_max_scans") {
    const int v = static_cast<int>(p.as_int());
    if (v < 5) {
      err_reason = "lifelong_submap_max_scans must be >= 5";
      return false;
    }
    next_cfg.lifelong_submap_max_scans = v;
    core_changed = true;
    return true;
  }
  if (name == "lifelong_keyframe_dist_m") {
    const double v = p.as_double();
    if (!std::isfinite(v) || v <= 0.0) {
      err_reason = "lifelong_keyframe_dist_m must be > 0";
      return false;
    }
    next_cfg.lifelong_keyframe_dist_m = v;
    core_changed = true;
    return true;
  }
  if (name == "lifelong_keyframe_ang_rad") {
    const double v = p.as_double();
    if (!std::isfinite(v) || v <= 0.0) {
      err_reason = "lifelong_keyframe_ang_rad must be > 0";
      return false;
    }
    next_cfg.lifelong_keyframe_ang_rad = v;
    core_changed = true;
    return true;
  }
  if (name == "lifelong_fallback_min_score") {
    const double v = p.as_double();
    if (!std::isfinite(v) || v <= 0.0 || v > 1.0) {
      err_reason = "lifelong_fallback_min_score must be in (0, 1]";
      return false;
    }
    next_cfg.lifelong_fallback_min_score = v;
    core_changed = true;
    return true;
  }
  if (name == "odom_trans_var_per_m" || name == "odom_rot_var_per_rad" ||
      name == "odom_rot_var_per_m" || name == "imu_rot_var_per_rad") {
    const double v = p.as_double();
    if (!std::isfinite(v) || v <= 0.0) {
      err_reason = name + " must be > 0";
      return false;
    }
    if (name == "odom_trans_var_per_m") {
      next_cfg.odom_trans_var_per_m = v;
    } else if (name == "odom_rot_var_per_rad") {
      next_cfg.odom_rot_var_per_rad = v;
    } else if (name == "odom_rot_var_per_m") {
      next_cfg.odom_rot_var_per_m = v;
    } else {
      next_cfg.imu_rot_var_per_rad = v;
    }
    core_changed = true;
    return true;
  }
  return true;
}
}  // namespace

rcl_interfaces::msg::SetParametersResult LocalizerNode::onSetParameters(
    const std::vector<rclcpp::Parameter>& params) {
  rcl_interfaces::msg::SetParametersResult res;
  res.successful = true;

  std::lock_guard<std::mutex> lk(state_mtx_);
  CoreConfig next_cfg = core_cfg_;
  bool next_use_global = use_global_search_;
  int next_global_beams_subsample = global_beams_subsample_;
  double next_global_max_time_ms = global_max_time_ms_;
  bool next_enable_bev_global_recall = enable_bev_global_recall_;
  int next_global_worker_nice = global_worker_nice_;
  std::vector<int> next_cpu_affinity = global_worker_cpu_affinity_;
  double next_global_retry_cooldown = global_retry_cooldown_s_;
  double next_global_retry_move = global_retry_move_m_;
  double next_tf_tol = transform_tolerance_;
  bool next_tf_broadcast = tf_broadcast_;
  double next_tf_lookup_timeout = tf_lookup_timeout_;
  int next_scan_subsample = scan_subsample_;
  int next_min_scan_points = min_scan_points_;
  double next_range_max = range_max_;
  double next_scan_self_crop = scan_self_crop_radius_;
  double next_scan_outlier = scan_outlier_radius_;
  double next_pose_persist_interval = pose_persist_interval_s_;
  bool next_zones_strict_hash = semantic_zones_strict_hash_;
  double next_max_imu_dt = max_imu_dt_.load();
  double next_odom_timeout = odom_timeout_;
  double next_scan_timeout = scan_timeout_;
  double next_laser_x = laser_x_;
  double next_laser_y = laser_y_;
  double next_laser_theta = laser_theta_;
  bool next_online_calib_enabled = online_calib_enabled_;
  double next_online_calib_odom_err = online_calib_max_odom_scale_err_;
  double next_online_calib_ext_xy = online_calib_max_ext_xy_m_;
  double next_online_calib_ext_yaw_deg = online_calib_max_ext_yaw_deg_;
  bool calib_changed = false;
  bool next_map_keep_pose = map_keep_pose_;
  std::string next_matcher = matcher_name_;
  bool matcher_changed = false;
  bool core_changed = false;
  bool worker_changed = false;

  auto reject = [&res](const std::string& msg) {
    res.successful = false;
    res.reason = msg;
    return res;
  };

  for (const auto& p : params) {
    const std::string& name = p.get_name();
    if (isReadOnlyAfterConfigure(name)) {
      return reject("parameter '" + name + "' is read-only after configure()");
    }
    if (name == "matcher") {
      const std::string val = p.as_string();
      if (!isValidMatcherName(val)) {
        return reject("invalid matcher name: " + val);
      }
      if (val != next_matcher) {
        next_matcher = val;
        matcher_changed = true;
      }
    } else if (name == "min_inlier_ratio") {
      const double v = p.as_double();
      if (!std::isfinite(v) || v <= 0.0 || v > 1.0) {
        return reject("min_inlier_ratio must be in (0, 1]");
      }
      next_cfg.min_inlier_ratio = v;
      core_changed = true;
    } else if (name == "min_score") {
      const double v = p.as_double();
      if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
        return reject("min_score must be in [0, 1]");
      }
      next_cfg.min_score = v;
      core_changed = true;
    } else if (name == "mahal_gate") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("mahal_gate must be > 0");
      }
      next_cfg.mahal_gate = v;
      core_changed = true;
    } else if (name == "max_cov_eig") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("max_cov_eig must be > 0");
      }
      next_cfg.max_cov_eig = v;
      core_changed = true;
    } else if (name == "degraded_after") {
      const int v = static_cast<int>(p.as_int());
      if (v < 1) {
        return reject("degraded_after must be >= 1");
      }
      next_cfg.degraded_after = v;
      core_changed = true;
    } else if (name == "lost_after") {
      const int v = static_cast<int>(p.as_int());
      if (v < 1) {
        return reject("lost_after must be >= 1");
      }
      next_cfg.lost_after = v;
      core_changed = true;
    } else if (name == "recover_confirm_frames") {
      const int v = static_cast<int>(p.as_int());
      if (v < 1) {
        return reject("recover_confirm_frames must be >= 1");
      }
      next_cfg.recover_confirm_frames = v;
      core_changed = true;
    } else if (name == "global_timeout_scans") {
      const int v = static_cast<int>(p.as_int());
      if (v < 0) {
        return reject("global_timeout_scans must be >= 0");
      }
      next_cfg.global_timeout_scans = v;
      core_changed = true;
    } else if (name == "max_pred_trans_var") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("max_pred_trans_var must be >= 0");
      }
      next_cfg.max_pred_trans_var = v;
      core_changed = true;
    } else if (name == "max_pred_rot_var") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("max_pred_rot_var must be >= 0");
      }
      next_cfg.max_pred_rot_var = v;
      core_changed = true;
    } else if (name == "odom_trans_var_per_m" || name == "odom_rot_var_per_rad" ||  // NOLINT
               name == "odom_rot_var_per_m" || name == "imu_rot_var_per_rad") {
      std::string err_reason;
      if (!applyLifelongParam(p, next_cfg, core_changed, err_reason)) {
        return reject(err_reason);
      }
    } else if (name == "use_imu") {
      next_cfg.use_imu_yaw = p.as_bool();
    } else if (name == "enable_imu_scale_guard") {
      next_cfg.enable_imu_scale_guard = p.as_bool();
    } else if (name == "enable_ieskf_tracking") {
      next_cfg.enable_ieskf_tracking = p.as_bool();
      core_changed = true;
    } else if (name == "enable_lifelong_session_submap" || name == "lifelong_submap_max_scans" ||
               name == "lifelong_keyframe_dist_m" || name == "lifelong_keyframe_ang_rad" ||
               name == "lifelong_fallback_min_score") {
      std::string err_reason;
      if (!applyLifelongParam(p, next_cfg, core_changed, err_reason)) {
        return reject(err_reason);
      }
    } else if (name == "match_window_lin") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("match_window_lin must be > 0");
      }
      next_cfg.match_opt.window_lin = v;
      core_changed = true;
    } else if (name == "match_window_ang") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("match_window_ang must be > 0");
      }
      next_cfg.match_opt.window_ang = v;
      core_changed = true;
    } else if (name == "match_step_lin") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("match_step_lin must be > 0");
      }
      next_cfg.match_opt.step_lin = v;
      core_changed = true;
    } else if (name == "match_step_ang") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("match_step_ang must be > 0");
      }
      next_cfg.match_opt.step_ang = v;
      core_changed = true;
    } else if (name == "huber_delta") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("huber_delta must be > 0");
      }
      next_cfg.match_opt.huber_delta = v;
      core_changed = true;
    } else if (name == "trim_dist") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("trim_dist must be > 0");
      }
      next_cfg.match_opt.trim_dist = v;
      core_changed = true;
    } else if (name == "transform_tolerance") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("transform_tolerance must be >= 0");
      }
      next_tf_tol = v;
    } else if (name == "tf_broadcast") {
      next_tf_broadcast = p.as_bool();
    } else if (name == "tf_lookup_timeout") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("tf_lookup_timeout must be >= 0");
      }
      next_tf_lookup_timeout = v;
    } else if (name == "use_global_search") {
      next_use_global = p.as_bool();
    } else if (name == "global_beams_subsample") {
      const int v = static_cast<int>(p.as_int());
      if (v < 1) {
        return reject("global_beams_subsample must be >= 1");
      }
      next_global_beams_subsample = v;
      worker_changed = true;
    } else if (name == "global_max_time_ms") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("global_max_time_ms must be >= 0");
      }
      next_global_max_time_ms = v;
      worker_changed = true;
    } else if (name == "enable_bev_global_recall") {
      next_enable_bev_global_recall = p.as_bool();
      worker_changed = true;
    } else if (name == "global_worker_nice") {
      const int v = static_cast<int>(p.as_int());
      if (v < -20 || v > 19) {
        return reject("global_worker_nice must be in [-20, 19]");
      }
      next_global_worker_nice = v;
      worker_changed = true;
    } else if (name == "global_worker_cpu_affinity") {
      const auto arr = p.as_integer_array();
      std::vector<int> parsed;
      parsed.reserve(arr.size());
      for (int64_t cpu : arr) {
        if (cpu < 0 || cpu > 1023) {
          return reject("global_worker_cpu_affinity entries must be in [0, 1023]");
        }
        parsed.push_back(static_cast<int>(cpu));
      }
      next_cpu_affinity = std::move(parsed);
      worker_changed = true;
    } else if (name == "global_retry_cooldown_s") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("global_retry_cooldown_s must be >= 0");
      }
      next_global_retry_cooldown = v;
    } else if (name == "global_retry_move_m") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("global_retry_move_m must be >= 0");
      }
      next_global_retry_move = v;
    } else if (name == "min_pred_trans_var") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("min_pred_trans_var must be >= 0");
      }
      next_cfg.min_pred_trans_var = v;
      core_changed = true;
    } else if (name == "min_pred_rot_var") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("min_pred_rot_var must be >= 0");
      }
      next_cfg.min_pred_rot_var = v;
      core_changed = true;
    } else if (name == "mahal_soft_min_score") {
      const double v = p.as_double();
      if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
        return reject("mahal_soft_min_score must be in [0, 1]");
      }
      next_cfg.mahal_soft_min_score = v;
      core_changed = true;
    } else if (name == "mahal_soft_min_inlier") {
      const double v = p.as_double();
      if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
        return reject("mahal_soft_min_inlier must be in [0, 1]");
      }
      next_cfg.mahal_soft_min_inlier = v;
      core_changed = true;
    } else if (name == "mahal_soft_max_cond") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("mahal_soft_max_cond must be > 0");
      }
      next_cfg.mahal_soft_max_cond = v;
      core_changed = true;
    } else if (name == "odom_jump_max_trans") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("odom_jump_max_trans must be >= 0");
      }
      next_cfg.odom_jump_max_trans = v;
      core_changed = true;
    } else if (name == "odom_jump_max_rot") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("odom_jump_max_rot must be >= 0");
      }
      next_cfg.odom_jump_max_rot = v;
      core_changed = true;
    } else if (name == "scan_subsample") {
      const int v = static_cast<int>(p.as_int());
      if (v < 1) {
        return reject("scan_subsample must be >= 1");
      }
      next_scan_subsample = v;
    } else if (name == "min_scan_points") {
      const int v = static_cast<int>(p.as_int());
      if (v < 3) {
        return reject("min_scan_points must be >= 3");
      }
      next_min_scan_points = v;
    } else if (name == "range_max_override") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("range_max_override must be >= 0");
      }
      next_range_max = v;
    } else if (name == "scan_self_crop_radius") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("scan_self_crop_radius must be >= 0");
      }
      next_scan_self_crop = v;
    } else if (name == "scan_outlier_radius") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("scan_outlier_radius must be >= 0");
      }
      next_scan_outlier = v;
    } else if (name == "pose_persist_interval_s") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("pose_persist_interval_s must be >= 0");
      }
      next_pose_persist_interval = v;
    } else if (name == "semantic_zones_strict_hash") {
      next_zones_strict_hash = p.as_bool();
    } else if (name == "max_imu_dt") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("max_imu_dt must be > 0");
      }
      next_max_imu_dt = v;
    } else if (name == "odom_timeout") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("odom_timeout must be > 0");
      }
      next_odom_timeout = v;
    } else if (name == "scan_timeout") {
      const double v = p.as_double();
      if (!isFiniteNonNegative(v)) {
        return reject("scan_timeout must be >= 0");
      }
      next_scan_timeout = v;
    } else if (name == "laser_x") {
      const double v = p.as_double();
      if (!std::isfinite(v)) {
        return reject("laser_x must be finite");
      }
      next_laser_x = v;
    } else if (name == "laser_y") {
      const double v = p.as_double();
      if (!std::isfinite(v)) {
        return reject("laser_y must be finite");
      }
      next_laser_y = v;
    } else if (name == "laser_theta") {
      const double v = p.as_double();
      if (!std::isfinite(v)) {
        return reject("laser_theta must be finite");
      }
      next_laser_theta = v;
    } else if (name == "map_keep_pose") {
      next_map_keep_pose = p.as_bool();
    } else if (name == "online_calib_enabled") {
      next_online_calib_enabled = p.as_bool();
      calib_changed = true;
    } else if (name == "online_calib_max_odom_scale_err") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("online_calib_max_odom_scale_err must be positive");
      }
      next_online_calib_odom_err = v;
      calib_changed = true;
    } else if (name == "online_calib_max_ext_xy_m") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("online_calib_max_ext_xy_m must be positive");
      }
      next_online_calib_ext_xy = v;
      calib_changed = true;
    } else if (name == "online_calib_max_ext_yaw_deg") {
      const double v = p.as_double();
      if (!isFinitePositive(v)) {
        return reject("online_calib_max_ext_yaw_deg must be positive");
      }
      next_online_calib_ext_yaw_deg = v;
      calib_changed = true;
    }
  }

  if (next_cfg.lost_after < next_cfg.degraded_after) {
    return reject("lost_after must be >= degraded_after");
  }
  if (next_cfg.max_pred_trans_var > 0.0 &&
      next_cfg.max_pred_trans_var < next_cfg.min_pred_trans_var) {
    return reject("max_pred_trans_var must be >= min_pred_trans_var");
  }
  if (next_cfg.max_pred_rot_var > 0.0 && next_cfg.max_pred_rot_var < next_cfg.min_pred_rot_var) {
    return reject("max_pred_rot_var must be >= min_pred_rot_var");
  }

  if (matcher_changed && pipeline_) {
    if (!pipeline_->set_matcher(next_matcher)) {
      return reject("failed to construct matcher: " + next_matcher);
    }
  }

  matcher_name_ = next_matcher;
  core_cfg_ = next_cfg;
  use_global_search_ = next_use_global;
  global_beams_subsample_ = next_global_beams_subsample;
  global_max_time_ms_ = next_global_max_time_ms;
  enable_bev_global_recall_ = next_enable_bev_global_recall;
  global_worker_nice_ = next_global_worker_nice;
  global_worker_cpu_affinity_ = std::move(next_cpu_affinity);
  global_retry_cooldown_s_ = next_global_retry_cooldown;
  global_retry_move_m_ = next_global_retry_move;
  transform_tolerance_ = next_tf_tol;
  tf_broadcast_ = next_tf_broadcast;
  tf_lookup_timeout_ = next_tf_lookup_timeout;
  scan_subsample_ = next_scan_subsample;
  min_scan_points_ = next_min_scan_points;
  range_max_ = next_range_max;
  scan_self_crop_radius_ = next_scan_self_crop;
  scan_outlier_radius_ = next_scan_outlier;
  pose_persist_interval_s_ = next_pose_persist_interval;
  semantic_zones_strict_hash_ = next_zones_strict_hash;
  max_imu_dt_.store(next_max_imu_dt);
  odom_timeout_ = next_odom_timeout;
  scan_timeout_ = next_scan_timeout;
  laser_x_ = next_laser_x;
  laser_y_ = next_laser_y;
  laser_theta_ = next_laser_theta;
  map_keep_pose_ = next_map_keep_pose;
  online_calib_enabled_ = next_online_calib_enabled;
  online_calib_max_odom_scale_err_ = next_online_calib_odom_err;
  online_calib_max_ext_xy_m_ = next_online_calib_ext_xy;
  online_calib_max_ext_yaw_deg_ = next_online_calib_ext_yaw_deg;

  if (pipeline_) {
    ScanFilterConfig fcfg;
    fcfg.self_crop_radius = scan_self_crop_radius_;
    fcfg.outlier_radius = scan_outlier_radius_;
    pipeline_->update_runtime_config(core_cfg_, fcfg, use_global_search_, global_retry_cooldown_s_,
                                     global_retry_move_m_, odom_timeout_, pose_persist_interval_s_,
                                     semantic_zones_strict_hash_);
    if (worker_changed) {
      GlobalWorkerConfig wcfg;
      wcfg.beams_subsample = global_beams_subsample_;
      wcfg.ang_step = 0.0;
      wcfg.n_hypotheses = 8;
      wcfg.max_time_ms = global_max_time_ms_;
      wcfg.enable_bev_recall = enable_bev_global_recall_;
      wcfg.nice_value = global_worker_nice_;
      wcfg.cpu_affinity = global_worker_cpu_affinity_;
      pipeline_->update_global_worker(wcfg);
    }
    if (calib_changed) {
      OnlineCalibConfig ccfg;
      ccfg.enabled = online_calib_enabled_;
      ccfg.max_odom_linear_scale_err = online_calib_max_odom_scale_err_;
      ccfg.max_odom_angular_scale_err = online_calib_max_odom_scale_err_;
      ccfg.max_extrinsic_xy_m = online_calib_max_ext_xy_m_;
      ccfg.max_extrinsic_yaw_rad = online_calib_max_ext_yaw_deg_ * kPi / 180.0;
      pipeline_->set_online_calib_config(ccfg);
    }
  }
  static_cast<void>(core_changed);

  return res;
}
}  // namespace sloc
