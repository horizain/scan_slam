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

#include "scan_slam/localizer/localizer_pipeline.hpp"


#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <utility>

#include "global_retry_budget.hpp"
#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/pipeline_ops_helper.hpp"
#include "scan_slam/mapper/mapper_core.hpp"
#include "scan_slam/common/thread_utils.hpp"

namespace sloc
{

namespace
{

constexpr double kExternalHypWindowLin = 0.30;
constexpr double kExternalHypWindowAng = 0.20;
constexpr double kExternalHypMinScore = 0.85;
constexpr double kAlternateMinSepM = 0.30;
constexpr int kStableTrackingClearFrames = 3;

bool is_finite_positive(double v)
{
  return std::isfinite(v) && v > 0.0;
}

}  // namespace

CoreConfig LocalizerPipeline::build_fine_config(const CoreConfig & base)
{
  CoreConfig fine = base;
  fine.match_opt.window_lin = 0.10;
  fine.match_opt.window_ang = 0.05;
  fine.match_opt.huber_delta = 0.05;
  fine.match_opt.trim_dist = 0.20;
  fine.match_opt.max_iterations = 30;
  fine.min_inlier_ratio = 0.75;
  return fine;
}

LocalizerPipeline::LocalizerPipeline(PipelineConfig cfg)
: cfg_(std::move(cfg)), calib_monitor_(cfg_.online_calib)
{
  effective_filter_cfg_ = cfg_.filter;
  core_ = std::make_unique<LocalizerCore>(cfg_.core);
  core_->set_global_multi_fn(
    [this](const Scan & s) {
      if (cfg_.use_global_search) {
        return run_global_locked(s, active_scan_stamp_s_);
      }
      return GlobalResult{};
    });
  if (cfg_.use_global_search && cfg_.global_async) {
    global_worker_ = std::make_unique<AsyncGlobalWorker>(cfg_.global_worker);
  }
  if (cfg_.blackbox.enabled) {
    BlackboxConfig bb_cfg = cfg_.blackbox;
    if (bb_cfg.role.empty()) {bb_cfg.role = "localizer";}
    blackbox_ = std::make_shared<BlackboxRecorder>(bb_cfg);
    std::ostringstream coss;
    coss << "{\"matcher\":\"" << cfg_.matcher_name
         << "\",\"min_score\":" << cfg_.core.min_score
         << ",\"min_inlier\":" << cfg_.core.min_inlier_ratio
         << ",\"use_imu\":" << (cfg_.core.use_imu_yaw ? "true" : "false")
         << ",\"use_intensity\":" << (cfg_.core.use_intensity_frontend ? "true" : "false")
         << ",\"odom_timeout_s\":" << cfg_.odom_timeout_s << "}";
    blackbox_->set_config_json(coss.str());
  }
  if (cfg_.enable_resource_governor) {
    cfg_.governor.disk_watch_path = resolve_disk_watch_path(
      cfg_.governor.disk_watch_path, cfg_.blackbox.output_dir);
    governor_ = std::make_unique<gov::ResourceGovernor>(cfg_.governor);
    wire_pipeline_governor(
      *governor_, FaultSource::kLocalizer, governor_shed_level_, latest_scan_stamp_s_,
      blackbox_, recorder_,
      [this](const FaultEvent & ev, bool trigger_bb) {emit_fault(ev, trigger_bb);});
    governor_->start();
  }
  if (!cfg_.control_socket_path.empty()) {
    std::string ipc_err;
    static_cast<void>(start_control_ipc(cfg_.control_socket_path, ipc_err));
  }
}

LocalizerPipeline::~LocalizerPipeline()
{
  if (governor_) {
    governor_->stop();
  }
  stop_control_ipc();
  stop_recording();
  stop_lifelong_worker();
  global_worker_.reset();
  blackbox_.reset();
}

bool LocalizerPipeline::load_map(
  const OccupancyGrid & grid, bool keep_pose,
  const std::string & zones_json_path)
{
  auto copy = std::make_shared<OccupancyGrid>(grid);
  return load_map(std::move(copy), keep_pose, zones_json_path, "");
}

bool LocalizerPipeline::load_map(
  std::shared_ptr<OccupancyGrid> grid, bool keep_pose,
  const std::string & zones_json_path,
  const std::string & map_yaml_hint)
{
  if (!grid || grid->width <= 0 || grid->height <= 0 ||
    !is_finite_positive(grid->resolution))
  {
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, 0.0, 0.0, "invalid map dimensions or resolution"), true);
    return false;
  }
  const std::size_t expected_cells =
    static_cast<std::size_t>(grid->width) *
    static_cast<std::size_t>(grid->height);
  if (grid->cells.size() != expected_cells) {
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, static_cast<double>(grid->cells.size()),
      static_cast<double>(expected_cells), "map cell buffer size mismatch"), true);
    return false;
  }

  double sigma = 0.20;
  std::string matcher_name;
  double ndt_voxel = 0.5;
  std::string zones_cfg;
  bool zones_strict_hash = false;
  int pool_levels = 1;
  std::size_t max_mem_mb = 0;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    sigma = cfg_.likelihood_sigma;
    matcher_name = cfg_.matcher_name;
    ndt_voxel = cfg_.ndt_voxel;
    zones_cfg = cfg_.semantic_zones_path;
    zones_strict_hash = cfg_.semantic_zones_strict_hash;
    pool_levels = cfg_.use_global_search ?
      std::clamp(cfg_.map_max_pool_levels, 1, 16) : 1;
    max_mem_mb = cfg_.map_max_memory_mb;
    if (cfg_.map_release_before_load && field_ != nullptr) {
      if (global_worker_) {global_worker_->invalidate();}
      field_.reset();
      grid_.reset();
      matcher_.reset();
      core_->set_map(nullptr);
      core_->set_matcher(nullptr);
    }
  }

  const ThreadCpuTimer mapbuild_cpu;
  auto field = std::make_shared<MapField>();
  if (!field->build(
      grid, sigma, 65, 25, pool_levels, true, max_mem_mb))
  {
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      last_map_load_ok_ = false;
      last_map_load_error_ =
        "MapField::build failed (invalid map or memory limit exceeded)";
    }
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, static_cast<double>(max_mem_mb), 0.0,
      "MapField::build failed"), true);
    return false;
  }
  auto matcher = make_matcher(matcher_name, grid.get(), ndt_voxel);
  if (!matcher) {
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, 0.0, 0.0, "make_matcher failed: " + matcher_name), true);
    return false;
  }
  const double mapbuild_cpu_ms = mapbuild_cpu.elapsed_ms();

  std::string eff_zones_path =
    zones_json_path.empty() ? zones_cfg : zones_json_path;
  if (eff_zones_path.empty() && !map_yaml_hint.empty()) {
    namespace fs = std::filesystem;
    fs::path zp(map_yaml_hint);
    zp.replace_extension(".zones.json");
    std::error_code ec;
    if (fs::exists(zp, ec) && !ec) {
      eff_zones_path = zp.string();
    }
  }

  std::shared_ptr<SemanticZoneMap> loaded_zones;
  if (!eff_zones_path.empty()) {
    auto zm = std::make_shared<SemanticZoneMap>();
    std::string zerr;
    if (load_semantic_zones_file(eff_zones_path, *zm, &zerr)) {
      const auto hm = zm->validate_against(*field, zones_strict_hash);
      if (hm == ZoneHashMatch::kExactHash || hm == ZoneHashMatch::kUnchecked ||
        hm == ZoneHashMatch::kMetaOnly)
      {
        loaded_zones = std::move(zm);
      } else {
        emit_fault(make_fault(
          active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kError,
          FaultCode::kLocSemanticZoneLoadFailed, static_cast<double>(hm), 0.0,
          "semantic zones hash validation failed: " + eff_zones_path));
      }
    } else {
      emit_fault(make_fault(
        active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kError,
        FaultCode::kLocSemanticZoneLoadFailed, 0.0, 0.0,
        "load_semantic_zones_file failed: " + zerr));
    }
  }

  std::lock_guard<std::mutex> lk(state_mtx_);
  const bool first = (field_ == nullptr);
  grid_ = std::move(grid);
  field_ = std::move(field);
  invalidate_lifelong_worker_locked();
  atlas_.reset();
  core_->set_submap_atlas(nullptr);
  matcher_ = std::move(matcher);
  pending_hypotheses_.clear();
  global_alternates_.clear();
  stable_tracking_count_ = 0;
  if (global_worker_) {global_worker_->invalidate();}
  retry_gate_.reset();
  global_timeout_streak_ = 0;
  calib_monitor_.break_continuity();
  core_->set_map(field_);
  core_->set_matcher(matcher_);
  zone_map_ = std::move(loaded_zones);
  active_zone_mask_.clear();
  active_zones_str_.clear();
  last_zone_eval_state_ = core_->state();
  last_zone_manual_global_ = core_->is_manual_global();
  sync_effective_config_locked();
  if (blackbox_) {
    blackbox_->set_map_hash(field_->map_hash());
    blackbox_->set_active_zones("");
  }
  last_mapbuild_cpu_ms_ = mapbuild_cpu_ms;
  last_map_load_ok_ = true;
  last_map_load_error_.clear();

  if (first && !cfg_.pose_persist_path.empty() &&
    core_->state() == LocState::UNINIT)
  {
    PersistedPose saved;
    if (load_persisted_pose(cfg_.pose_persist_path, field_->map_hash(), saved)) {
      pending_hypotheses_.push_back(saved.pose);
    } else {
      std::error_code pec;
      if (std::filesystem::exists(cfg_.pose_persist_path, pec) && !pec) {
        emit_fault(make_fault(
          active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kWarn,
          FaultCode::kLocPosePersistLoadFailed, 0.0, 0.0,
          "persisted pose load or hash check failed"));
      }
    }
  }
  if (!first && !keep_pose) {
    core_->request_global(true);
  }
  return true;
}


bool LocalizerPipeline::register_zone_patch(
  const std::string & zone_id,
  const OccupancyGrid & patch_grid,
  double likelihood_sigma)
{
  if (zone_id.empty() || patch_grid.width <= 0 || patch_grid.height <= 0 ||
    patch_grid.resolution <= 0.0)
  {
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocZonePatchFailed, 0.0, 0.0, "invalid zone patch grid: " + zone_id));
    return false;
  }
  auto f = std::make_shared<MapField>();
  const double sigma = std::clamp(likelihood_sigma, 0.03, 0.50);
  if (!f->build(patch_grid, sigma, cfg_.map_max_pool_levels, cfg_.map_max_memory_mb)) {
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocZonePatchFailed, sigma, 0.0, "zone patch MapField::build failed: " + zone_id));
    return false;
  }
  std::lock_guard<std::mutex> lk(state_mtx_);
  zone_patches_[zone_id] = std::move(f);
  if (zone_map_ && active_zone_mask_.any()) {
    sync_effective_config_locked();
  }
  return true;
}

bool LocalizerPipeline::register_zone_patch_yaml(
  const std::string & zone_id,
  const std::string & yaml_path,
  double likelihood_sigma)
{
  OccupancyGrid g;
  std::string err;
  if (!sloc::load_map_yaml(yaml_path, g, err)) {
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocZonePatchFailed, 0.0, 0.0, "zone patch yaml load failed: " + err));
    return false;
  }
  return register_zone_patch(zone_id, g, likelihood_sigma);
}

void LocalizerPipeline::clear_zone_patches()
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  zone_patches_.clear();
  if (!active_patch_zone_.empty()) {
    active_patch_zone_.clear();
    if (core_ && field_) {
      core_->set_map(field_);
    }
  }
}

bool LocalizerPipeline::load_map_yaml(
  const std::string & yaml_path, bool keep_pose,
  const std::string & zones_json_path)
{
  auto grid = std::make_shared<OccupancyGrid>();
  std::string err;
  if (!sloc::load_map_yaml(yaml_path, *grid, err)) {
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      last_map_load_ok_ = false;
      last_map_load_error_ = err;
    }
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, 0.0, 0.0, "load_map_yaml failed: " + err), true);
    return false;
  }
  return load_map(std::move(grid), keep_pose, zones_json_path, yaml_path);
}

bool LocalizerPipeline::load_ssmap(
  const std::string & ssmap_path, bool keep_pose,
  const std::string & zones_json_path)
{
  std::string err;
  auto atlas = SubmapAtlas::loadFromSsmap(ssmap_path, err, true);
  if (!atlas || atlas->empty()) {
    const std::string bak_path = ssmap_path + ".bak";
    std::error_code ec;
    if (std::filesystem::exists(bak_path, ec) && !ec) {
      std::string bak_err;
      auto bak_atlas = SubmapAtlas::loadFromSsmap(bak_path, bak_err, true);
      if (bak_atlas && !bak_atlas->empty()) {
        emit_fault(make_fault(
          active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kWarn,
          FaultCode::kLocMapLoadFailed, 0.0, 0.0,
          "load_ssmap primary failed (" + err + "), rolled back to backup: " + bak_path), true);
        atlas = std::move(bak_atlas);
      } else {
        err += " (backup fallback failed: " + bak_err + ")";
      }
    }
  }
  if (!atlas || atlas->empty()) {
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      last_map_load_ok_ = false;
      last_map_load_error_ = err.empty() ? "empty ssmap atlas" : err;
    }
    emit_fault(make_fault(
      active_scan_stamp_s_, FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, 0.0, 0.0, "load_ssmap failed: " + err), true);
    return false;
  }
  auto grid = std::make_shared<OccupancyGrid>(atlas->buildGlobalOccupancyGrid());
  if (!load_map(std::move(grid), keep_pose, zones_json_path, ssmap_path)) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    invalidate_lifelong_worker_locked();
    atlas_ = std::move(atlas);
    core_->set_submap_atlas(atlas_);
  }
  return true;
}

bool LocalizerPipeline::switch_map(
  const std::string & map_path,
  bool has_init_pose,
  const Pose2 & init_pose,
  const std::string & zones_json_path)
{
  if (map_path.empty()) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    if (global_worker_) {global_worker_->invalidate();}
    retry_gate_.reset();
    global_timeout_streak_ = 0;
    pending_hypotheses_.clear();
    global_alternates_.clear();
    stable_tracking_count_ = 0;
    calib_monitor_.break_continuity();
    if (core_) {
      core_->clear_external_anchor();
    }
  }
  const bool is_ssmap = map_path.size() >= 6u &&
    map_path.compare(map_path.size() - 6u, 6u, ".ssmap") == 0;
  const bool ok = is_ssmap ?
    load_ssmap(map_path, false, zones_json_path) :
    load_map_yaml(map_path, false, zones_json_path);
  if (!ok) {
    return false;
  }
  if (has_init_pose) {
    set_initial_pose(init_pose);
  } else if (cfg_.use_global_search) {
    (void)request_global(true, 0.0);
  }
  return true;
}

void LocalizerPipeline::invalidate_lifelong_worker_locked()
{
  std::lock_guard<std::mutex> lk(lifelong_mtx_);
  ++lifelong_epoch_;
  lifelong_has_pending_ = false;
  lifelong_pending_ = LifelongBuildJob{};
  lifelong_ready_atlas_.reset();
  lifelong_ready_field_.reset();
  lifelong_ready_epoch_ = 0u;
}

void LocalizerPipeline::submit_lifelong_patch_locked(std::shared_ptr<const SubmapGrid> patch)
{
  if (!atlas_ || !patch || patch->empty()) {
    return;
  }
  const int pool_levels = cfg_.use_global_search ?
    std::max(1, cfg_.map_max_pool_levels) : 1;
  LifelongBuildJob job;
  job.base_atlas = atlas_;
  job.patch = std::move(patch);
  job.likelihood_sigma = cfg_.likelihood_sigma;
  job.pool_levels = pool_levels;
  job.max_memory_mb = cfg_.map_max_memory_mb;
  {
    std::lock_guard<std::mutex> lk(lifelong_mtx_);
    if (!lifelong_worker_.joinable()) {
      lifelong_stop_ = false;
      lifelong_worker_ = std::thread(&LocalizerPipeline::lifelong_worker_loop, this);
    }
    job.epoch = lifelong_epoch_;
    lifelong_pending_ = std::move(job);
    lifelong_has_pending_ = true;
  }
  lifelong_cv_.notify_one();
}

void LocalizerPipeline::apply_ready_lifelong_patch_locked()
{
  std::shared_ptr<SubmapAtlas> ready_atlas;
  std::shared_ptr<MapField> ready_field;
  {
    std::lock_guard<std::mutex> lk(lifelong_mtx_);
    if (!lifelong_ready_atlas_ || lifelong_ready_epoch_ != lifelong_epoch_) {
      lifelong_ready_atlas_.reset();
      lifelong_ready_field_.reset();
      return;
    }
    ready_atlas = std::move(lifelong_ready_atlas_);
    ready_field = std::move(lifelong_ready_field_);
  }
  atlas_ = std::move(ready_atlas);
  if (ready_field) {
    field_ = std::move(ready_field);
  }
  if (core_) {
    core_->hot_swap_lifelong_map(atlas_, field_);
  }
}

void LocalizerPipeline::lifelong_worker_loop()
{
  const ScopedThreadName scoped_name("sloc_lifelong");
  for (;;) {
    LifelongBuildJob job;
    {
      std::unique_lock<std::mutex> lk(lifelong_mtx_);
      lifelong_cv_.wait(lk, [this]() {return lifelong_stop_ || lifelong_has_pending_;});
      if (lifelong_stop_) {
        return;
      }
      job = std::move(lifelong_pending_);
      lifelong_has_pending_ = false;
      lifelong_busy_ = true;
      // 连续补丁链式叠加：若同代际已有就绪的新图集，在其上继续融合防止丢弃前序补丁
      if (lifelong_ready_atlas_ && lifelong_ready_epoch_ == job.epoch) {
        job.base_atlas = lifelong_ready_atlas_;
      }
    }

    int updated_sm = 0;
    bool tripped = false;
    std::shared_ptr<SubmapAtlas> next_atlas;
    std::shared_ptr<MapField> next_field;
    if (job.base_atlas && job.patch) {
      next_atlas = job.base_atlas->withSessionSubmapPatch(
        *job.patch, 0.55, SubmapGrid::LifelongMergeOptions{}, &updated_sm, &tripped);
      if (next_atlas && updated_sm > 0) {
        next_field = next_atlas->buildGlobalMapField(
          job.likelihood_sigma, job.pool_levels, job.max_memory_mb);
      }
    }

    {
      std::lock_guard<std::mutex> lk(lifelong_mtx_);
      lifelong_busy_ = false;
      if (!lifelong_stop_ && next_atlas && updated_sm > 0 && job.epoch == lifelong_epoch_) {
        lifelong_ready_atlas_ = std::move(next_atlas);
        lifelong_ready_field_ = std::move(next_field);
        lifelong_ready_epoch_ = job.epoch;
      }
    }
    lifelong_cv_.notify_all();
  }
}

void LocalizerPipeline::stop_lifelong_worker()
{
  {
    std::lock_guard<std::mutex> lk(lifelong_mtx_);
    lifelong_stop_ = true;
    lifelong_has_pending_ = false;
    lifelong_pending_ = LifelongBuildJob{};
    lifelong_ready_atlas_.reset();
    lifelong_ready_field_.reset();
  }
  lifelong_cv_.notify_all();
  if (lifelong_worker_.joinable()) {
    lifelong_worker_.join();
  }
}

bool LocalizerPipeline::wait_lifelong_idle(int timeout_ms)
{
  bool idle = false;
  {
    std::unique_lock<std::mutex> lk(lifelong_mtx_);
    auto pred = [this]() {return !lifelong_has_pending_ && !lifelong_busy_;};
    if (timeout_ms <= 0) {
      lifelong_cv_.wait(lk, pred);
      idle = true;
    } else {
      idle = lifelong_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred);
    }
  }
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    apply_ready_lifelong_patch_locked();
  }
  return idle;
}

std::shared_ptr<const SubmapGrid> LocalizerPipeline::export_lifelong_session_submap() const
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_ ? core_->session_submap_snapshot() : nullptr;
}

bool LocalizerPipeline::commit_lifelong_updates_to_ssmap(
  const std::string & in_ssmap_path,
  const std::string & out_ssmap_path,
  std::string & err,
  double blend_alpha,
  const SubmapGrid::LifelongMergeOptions & opt) const
{
  {
    std::unique_lock<std::mutex> lk(lifelong_mtx_);
    lifelong_cv_.wait_for(
      lk, std::chrono::milliseconds(3000),
      [this]() {return !lifelong_has_pending_ && !lifelong_busy_;});
  }
  std::shared_ptr<const SubmapAtlas> atlas_snap;
  std::shared_ptr<const SubmapGrid> sess;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    atlas_snap = atlas_;
    {
      std::lock_guard<std::mutex> llk(lifelong_mtx_);
      if (lifelong_ready_atlas_ && lifelong_ready_epoch_ == lifelong_epoch_) {
        atlas_snap = lifelong_ready_atlas_;
      }
    }
    sess = core_ ? core_->session_submap_snapshot() : nullptr;
  }
  const bool has_dirty = atlas_snap && atlas_snap->hasDirtySubmaps();
  if (!has_dirty && (!sess || sess->empty())) {
    err = "commit_lifelong_updates_to_ssmap: no lifelong session submap available";
    return false;
  }
  MapperConfig mcfg;
  mcfg.async_loop_closure = false;
  MapperCore mapper(mcfg);
  if (!mapper.loadSession(in_ssmap_path, err)) {
    return false;
  }
  int total_updated = 0;
  if (has_dirty) {
    for (int sid : atlas_snap->dirtySubmapIds()) {
      const AtlasSubmap * sm = atlas_snap->findById(sid);
      if (sm != nullptr && sm->grid && mapper.replaceFinishedSubmapGrid(sid, sm->grid)) {
        ++total_updated;
      }
    }
  }
  bool guard_tripped = false;
  if (sess && !sess->empty()) {
    total_updated += mapper.mergeSessionSubmap(*sess, blend_alpha, opt, &guard_tripped);
  }
  if (guard_tripped && total_updated == 0) {
    err = "commit_lifelong_updates_to_ssmap: aborted by lifelong change-ratio circuit breaker";
    return false;
  }
  return mapper.saveSession(out_ssmap_path, err);
}

void LocalizerPipeline::push_imu_tilt(double roll_rad, double pitch_rad)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (core_) {
    core_->on_imu_tilt(roll_rad, pitch_rad);
  }
}

void LocalizerPipeline::set_external_anchor(
  const Pose2 & pose, double radius_m, double score_bonus)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (core_) {
    core_->set_external_anchor(pose, radius_m, score_bonus);
  }
}

void LocalizerPipeline::clear_external_anchor()
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (core_) {
    core_->clear_external_anchor();
  }
}

void LocalizerPipeline::set_initial_pose(const Pose2 & pose, const Cov3 & cov)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (global_worker_) {global_worker_->invalidate();}
  retry_gate_.reset();
  global_timeout_streak_ = 0;
  calib_monitor_.break_continuity();
  pending_hypotheses_.clear();
  global_alternates_.clear();
  stable_tracking_count_ = 0;
  core_->set_initial_pose(pose, cov);
}

void LocalizerPipeline::add_hypotheses(const std::vector<Pose2> & poses)
{
  if (poses.empty()) {return;}
  std::lock_guard<std::mutex> lk(state_mtx_);
  stable_tracking_count_ = 0;
  if (core_->state() == LocState::TRACKING ||
    core_->state() == LocState::DEGRADED)
  {
    core_->add_hypotheses(poses);
    pending_hypotheses_.clear();
  } else {
    pending_hypotheses_ = poses;
    if (core_->state() == LocState::UNINIT && field_ != nullptr) {
      core_->request_global(true);
    }
  }
}

bool LocalizerPipeline::request_global(bool manual, double trigger_stamp_s)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  const bool ok = core_->request_global(manual);
  if (ok) {
    stable_tracking_count_ = 0;
    if (global_worker_) {global_worker_->invalidate();}
    retry_gate_.reset();
    calib_monitor_.break_continuity();
    if (blackbox_) {
      double stamp_s = trigger_stamp_s;
      if (active_scan_stamp_s_ > 0.0) {
        stamp_s = active_scan_stamp_s_;
      }
      blackbox_->trigger(stamp_s, BlackboxTrigger::kExternalRequest);
    }
  }
  return ok;
}

void LocalizerPipeline::set_fine_mode(bool on)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  fine_on_ = on;
  sync_effective_config_locked();
}

bool LocalizerPipeline::set_matcher(const std::string & name)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (grid_) {
    auto m = make_matcher(name, grid_.get(), cfg_.ndt_voxel);
    if (!m) {return false;}
    matcher_ = std::move(m);
    core_->set_matcher(matcher_);
  }
  cfg_.matcher_name = name;
  return true;
}

void LocalizerPipeline::update_runtime_config(
  const CoreConfig & core_cfg,
  const ScanFilterConfig & filter_cfg,
  bool use_global_search,
  double global_retry_cooldown_s,
  double global_retry_move_m,
  double odom_timeout_s,
  double pose_persist_interval_s,
  bool semantic_zones_strict_hash)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  cfg_.core = core_cfg;
  cfg_.filter = filter_cfg;
  cfg_.use_global_search = use_global_search;
  cfg_.global_retry_cooldown_s = std::max(0.0, global_retry_cooldown_s);
  cfg_.global_retry_move_m = std::max(0.0, global_retry_move_m);
  cfg_.odom_timeout_s = odom_timeout_s;
  cfg_.pose_persist_interval_s = pose_persist_interval_s;
  cfg_.semantic_zones_strict_hash = semantic_zones_strict_hash;
  sync_effective_config_locked();
}

void LocalizerPipeline::update_global_worker(const GlobalWorkerConfig & wcfg)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  cfg_.global_worker = wcfg;
  global_timeout_streak_ = 0;
  if (global_worker_) {
    global_worker_->update_config(wcfg);
  }
}

void LocalizerPipeline::set_online_calib_config(const OnlineCalibConfig & cfg)
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  cfg_.online_calib = cfg;
  calib_monitor_.set_config(cfg);
}

void LocalizerPipeline::reset_online_calib()
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  calib_monitor_.reset();
}

void LocalizerPipeline::push_odom(
  double stamp_s, const Pose2 & odom_pose,
  double vx, double vy, double wz)
{
  double iy = 0.0;
  bool ist = false;
  std::shared_ptr<BlackboxRecorder> bb;
  if (recorder_.is_recording()) {
    recorder_.record_odom(stamp_s, odom_pose, vx, vy, wz);
  }
  {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    odom_sync_.push(stamp_s, odom_pose, vx, vy, wz);
    odom_ever_received_ = true;
    iy = imu_yaw_;
    ist = imu_started_;
    bb = blackbox_;
  }
  if (bb) {
    bb->record_odom(stamp_s, odom_pose, iy, ist, vx, vy, wz);
  }
}

bool LocalizerPipeline::push_imu_gyro(
  double stamp_s, double wz, double max_dt_s, double * rejected_dt_out)
{
  recorder_.record_imu(stamp_s, wz);
  if (!std::isfinite(stamp_s) || !std::isfinite(wz)) {
    emit_fault(make_fault(
      0.0, FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kImuNonFinite, 0.0, 0.0, "non-finite IMU stamp or wz"));
    return true;
  }
  if (blackbox_) {
    blackbox_->record_imu(stamp_s, wz);
  }
  double rejected_dt = 0.0;
  bool dt_rejected = false;
  {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    if (!imu_started_) {
      imu_started_ = true;
      last_imu_stamp_s_ = stamp_s;
      last_imu_wz_ = wz;
      return true;
    }
    const double dt = stamp_s - last_imu_stamp_s_;
    if (dt <= 0.0 || (max_dt_s > 0.0 && dt > max_dt_s)) {
      last_imu_stamp_s_ = stamp_s;
      last_imu_wz_ = wz;
      if (rejected_dt_out != nullptr) {
        *rejected_dt_out = dt;
      }
      rejected_dt = dt;
      dt_rejected = true;
    } else {
      const double prev_wz = last_imu_wz_;
      last_imu_stamp_s_ = stamp_s;
      last_imu_wz_ = wz;
      imu_yaw_ += 0.5 * (prev_wz + wz) * dt;
      pending_imu_dt_ += dt;
      has_pending_imu_ = true;
    }
  }
  if (dt_rejected) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
      FaultCode::kImuDtRejected, rejected_dt, max_dt_s, "IMU dt out of valid range"));
    return false;
  }
  return true;
}

bool LocalizerPipeline::lookup_odom(
  double stamp_s, Pose2 & out, double timeout_s,
  bool & stale, double & stale_age_s) const
{
  std::lock_guard<std::mutex> slk(sensor_mtx_);
  return odom_sync_.lookup(stamp_s, out, timeout_s, stale, stale_age_s);
}

void LocalizerPipeline::estimate_twist(
  double stamp_s, double max_imu_dt_s,
  double & vx, double & vy, double & wz) const
{
  bool use_imu = false;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    use_imu = cfg_.core.use_imu_yaw && (!core_ || !core_->imu_scale_anomaly_detected());
  }
  std::lock_guard<std::mutex> slk(sensor_mtx_);
  const double query_s = stamp_s > 0.0 ? stamp_s : odom_sync_.latest_stamp();
  odom_sync_.estimate_twist(query_s, vx, vy, wz);
  if (use_imu && imu_started_ &&
    (query_s - last_imu_stamp_s_) < max_imu_dt_s)
  {
    wz = last_imu_wz_;
  }
}

CoreOutput LocalizerPipeline::process_scan(
  double stamp_s, const Scan & scan,
  const std::vector<double> & rel_times_s)
{
  Scan active_scan = scan;
  if (rel_times_s.size() == scan.points.size() && !rel_times_s.empty()) {
    double vx = 0.0;
    double vy = 0.0;
    double wz = 0.0;
    {
      std::lock_guard<std::mutex> slk(sensor_mtx_);
      odom_sync_.estimate_twist(stamp_s, vx, vy, wz);
    }
    active_scan = deskew_scan(active_scan, rel_times_s, vx, vy, wz);
  }

  Pose2 odom_at_scan{};
  bool odom_stale = false;
  double stale_age_s = 0.0;
  bool have_odom = false;
  bool found = false;
  bool ever_odom = false;
  {
    std::lock_guard<std::mutex> slk(sensor_mtx_);
    found = odom_sync_.lookup(
      stamp_s, odom_at_scan, cfg_.odom_timeout_s, odom_stale, stale_age_s);
    ever_odom = odom_ever_received_;
    have_odom = found && !odom_stale;
  }
  if (odom_stale) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
      FaultCode::kOdomStale, stale_age_s, cfg_.odom_timeout_s, "odom lookup stale"), true);
  } else if (!found && ever_odom) {
    emit_fault(make_fault(
      stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
      FaultCode::kOdomUnavailable, 0.0, 0.0, "odom unavailable at scan stamp"));
  }
  return process_scan_with_odom(
    stamp_s, active_scan, have_odom, odom_at_scan, false, nullptr);
}


namespace
{
Scan fuse_stacked_scans(
  const Pose2 & cur_odom,
  const std::deque<std::pair<Pose2, Scan>> & entries)
{
  if (entries.size() <= 1u) {
    return entries.empty() ? Scan{} : entries.back().second;
  }
  // 以当前帧各束为锚点，仅融合历史帧中落在同一物理表面（距离 <= 0.12 m）的近邻观测，
  // 杜绝墙角/遮挡边界跨深度平均产生悬空鬼影，同时保持束数与顺序不变。
  const Scan & cur = entries.back().second;
  if (cur.points.empty()) {
    return cur;
  }
  constexpr int kBins = 720;
  constexpr double kInvBin = static_cast<double>(kBins) / (2.0 * M_PI);
  constexpr double kGate2 = 0.08 * 0.08;

  std::vector<Vec2> sum_pts = cur.points;
  std::vector<int> cnt(cur.points.size(), 1);
  const bool has_int = cur.hasIntensities();
  std::vector<double> sum_int(cur.points.size(), 0.0);
  if (has_int) {
    for (std::size_t i = 0; i < cur.points.size(); ++i) {
      sum_int[i] = static_cast<double>(cur.intensities[i]);
    }
  }

  // 建立当前帧极角桶索引（每桶 1°）
  std::vector<std::vector<std::size_t>> bin_anchors(static_cast<std::size_t>(kBins));
  for (std::size_t i = 0; i < cur.points.size(); ++i) {
    double ang = std::atan2(cur.points[i].y(), cur.points[i].x()) + M_PI;
    if (ang >= 2.0 * M_PI) {ang -= 2.0 * M_PI;}
    const int b = std::clamp(static_cast<int>(ang * kInvBin), 0, kBins - 1);
    bin_anchors[static_cast<std::size_t>(b)].push_back(i);
  }

  const Pose2 inv_cur = cur_odom.inverse();
  for (std::size_t ei = 0; ei + 1u < entries.size(); ++ei) {
    const Pose2 rel = inv_cur * entries[ei].first;
    const double c = std::cos(rel.theta);
    const double s_ang = std::sin(rel.theta);
    const Scan & hist = entries[ei].second;
    const bool hist_int = has_int && hist.hasIntensities();
    for (std::size_t j = 0; j < hist.points.size(); ++j) {
      const Vec2 hp(
        rel.x + c * hist.points[j].x() - s_ang * hist.points[j].y(),
        rel.y + s_ang * hist.points[j].x() + c * hist.points[j].y());
      double ang = std::atan2(hp.y(), hp.x()) + M_PI;
      if (ang >= 2.0 * M_PI) {ang -= 2.0 * M_PI;}
      const int b0 = std::clamp(static_cast<int>(ang * kInvBin), 0, kBins - 1);
      int best_idx = -1;
      double best_d2 = kGate2;
      for (int db = -1; db <= 1; ++db) {
        const int b = (b0 + db + kBins) % kBins;
        for (const std::size_t ai : bin_anchors[static_cast<std::size_t>(b)]) {
          const double d2 = (cur.points[ai] - hp).squaredNorm();
          if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = static_cast<int>(ai);
          }
        }
      }
      if (best_idx >= 0) {
        const auto bi = static_cast<std::size_t>(best_idx);
        sum_pts[bi] += hp;
        if (hist_int) {
          sum_int[bi] += static_cast<double>(hist.intensities[j]);
        }
        ++cnt[bi];
      }
    }
  }

  Scan out = cur;
  for (std::size_t i = 0; i < out.points.size(); ++i) {
    const double inv_n = 1.0 / static_cast<double>(cnt[i]);
    out.points[i] = sum_pts[i] * inv_n;
    if (has_int) {
      out.intensities[i] = static_cast<float>(sum_int[i] * inv_n);
    }
  }
  return out;
}
}  // namespace

CoreOutput LocalizerPipeline::process_scan_with_odom(
  double stamp_s, const Scan & scan,
  bool have_odom, const Pose2 & odom_at_scan,
  bool prefiltered_base_scan, double * scan_ms_out)
{
  const ScopedThreadName scoped_name("sloc_match");
  Scan active_scan = scan;
  CoreOutput out;
  bool should_persist = false;
  std::string persist_path;
  std::string persist_hash;
  Pose2 persist_pose{};
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    if (!field_) {
      emit_fault(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
        FaultCode::kLocNoMap, 0.0, 0.0, "scan received before map loaded"));
      return out;
    }
    if (last_scan_stamp_s_ > -1e17) {
      if (stamp_s < last_scan_stamp_s_) {
        emit_fault(make_fault(
          stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
          FaultCode::kTimestampRollback, stamp_s, last_scan_stamp_s_,
          "scan timestamp rolled back"), false, BlackboxTrigger::kNone, false);
      } else if (governor_) {
        governor_->report_scan_dt_ms((stamp_s - last_scan_stamp_s_) * 1000.0);
      }
    }
    last_scan_stamp_s_ = stamp_s;
    latest_scan_stamp_s_.store(stamp_s, std::memory_order_release);
    if (scan.points.empty()) {
      emit_fault(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
        FaultCode::kEmptyOrInvalidScan, 0.0, 0.0, "empty input scan"), true);
    }
    active_scan_stamp_s_ = stamp_s;
    if (have_odom) {
      core_->on_odom(odom_at_scan);
    } else {
      core_->on_odom_unavailable();
    }
    {
      std::lock_guard<std::mutex> slk(sensor_mtx_);
      if (has_pending_imu_) {
        core_->on_imu_yaw(imu_yaw_, pending_imu_dt_);
        pending_imu_dt_ = 0.0;
        has_pending_imu_ = false;
      }
    }
    if (zone_map_) {
      Pose2 pose_pred = core_->pose();
      if (have_odom) {
        pose_pred = core_->map_to_odom() * odom_at_scan;
      }
      const LocState cur_state = core_->state();
      const bool cur_manual = core_->is_manual_global();
      const auto cov = core_->last_cov();
      const double pos_sigma = std::sqrt(
        std::max(0.0, std::max(cov(0, 0), cov(1, 1))));
      const ZoneMask new_mask =
        zone_map_->evaluate_robot_zones(pose_pred, active_zone_mask_);
      if (new_mask != active_zone_mask_ ||
        cur_state != last_zone_eval_state_ ||
        cur_manual != last_zone_manual_global_)
      {
        const bool mask_changed = (new_mask != active_zone_mask_);
        active_zone_mask_ = new_mask;
        last_zone_eval_state_ = cur_state;
        last_zone_manual_global_ = cur_manual;
        if (mask_changed) {
          active_zones_str_ = zone_map_->format_active_names(active_zone_mask_);
          if (blackbox_) {blackbox_->set_active_zones(active_zones_str_);}
        }
        sync_effective_config_locked();
      }
      if (prefiltered_base_scan) {
        if (effective_filter_cfg_.range_max > 0.0 ||
          effective_filter_cfg_.outlier_radius != cfg_.filter.outlier_radius ||
          effective_filter_cfg_.jump_edge_thresh_m != cfg_.filter.jump_edge_thresh_m ||
          effective_filter_cfg_.max_grazing_angle_deg != cfg_.filter.max_grazing_angle_deg)
        {
          active_scan = filter_scan(active_scan, effective_filter_cfg_);
        }
      }
      if (zone_map_->has_scan_mask_zones()) {
        active_scan = zone_map_->apply_scan_mask(
          active_scan, pose_pred, cur_state, pos_sigma);
      }
    }
    if (!prefiltered_base_scan && effective_filter_cfg_.active()) {
      active_scan = filter_scan(active_scan, effective_filter_cfg_);
    }

    last_scan_ = active_scan;
    has_last_scan_ = true;

    const auto t_scan0 = std::chrono::steady_clock::now();
    const ThreadCpuTimer match_cpu;
    const int eff_stack = std::clamp(
      zone_map_ ? active_stack_frames_ : cfg_.scan_stack_frames, 1, 8);
    if (eff_stack > 1 && have_odom) {
      bool low_speed = true;
      if (!scan_stack_buf_.empty()) {
        const auto & prev = scan_stack_buf_.back();
        const double dt = stamp_s - prev.stamp_s;
        if (dt > 1e-3 && dt < 2.0) {
          const Pose2 d = prev.odom.inverse() * odom_at_scan;
          const double lin_v = std::hypot(d.x, d.y) / dt;
          const double ang_v = std::abs(d.theta) / dt;
          if (lin_v > cfg_.scan_stack_max_speed_mps ||
            ang_v > cfg_.scan_stack_max_yaw_rate_rps)
          {
            low_speed = false;
          }
        } else if (dt <= 0.0 || dt >= 2.0) {
          low_speed = false;
        }
      }
      if (!low_speed) {
        scan_stack_buf_.clear();
      }
      scan_stack_buf_.push_back({stamp_s, odom_at_scan, active_scan});
      while (static_cast<int>(scan_stack_buf_.size()) > eff_stack) {
        scan_stack_buf_.pop_front();
      }
      if (scan_stack_buf_.size() >= 2u) {
        std::deque<std::pair<Pose2, Scan>> pairs;
        for (const auto & e : scan_stack_buf_) {
          pairs.emplace_back(e.odom, e.scan);
        }
        active_scan = fuse_stacked_scans(odom_at_scan, pairs);
      }
    } else if (!scan_stack_buf_.empty()) {
      scan_stack_buf_.clear();
    }
    if (recorder_.is_recording()) {
      recorder_.record_scan(
        stamp_s, have_odom ? odom_at_scan : Pose2{}, scan, have_odom);
    }
    if (cfg_.enable_active_shedding &&
      governor_shed_level_.load(std::memory_order_acquire) >= 2 &&
      !fine_on_ && active_scan.points.size() > 180u)
    {
      Scan shed_scan;
      const std::size_t npts = active_scan.points.size();
      const bool has_int = active_scan.hasIntensities();
      shed_scan.points.reserve((npts + 1u) / 2u);
      if (has_int) {shed_scan.intensities.reserve((npts + 1u) / 2u);}
      for (std::size_t i = 0; i < npts; i += 2u) {
        shed_scan.points.push_back(active_scan.points[i]);
        if (has_int) {shed_scan.intensities.push_back(active_scan.intensities[i]);}
      }
      out = core_->on_scan(shed_scan);
    } else {
      out = core_->on_scan(active_scan);
    }
    last_match_cpu_ms_ = match_cpu.elapsed_ms();
    apply_ready_lifelong_patch_locked();
    if (atlas_) {
      if (auto patch = core_->take_completed_session_patch()) {
        submit_lifelong_patch_locked(std::move(patch));
      }
    }
    if (recorder_.is_recording()) {
      RecordedLocalizerResult lres{};
      lres.stamp_s = stamp_s;
      lres.pose = out.pose;
      lres.map_to_odom = core_->map_to_odom();
      lres.score = static_cast<float>(out.score);
      lres.inlier_ratio = static_cast<float>(out.inlier_ratio);
      lres.raw_score = static_cast<float>(out.diag.raw_score);
      lres.raw_inlier = static_cast<float>(out.diag.raw_inlier);
      lres.wall_visibility = static_cast<float>(out.diag.wall_visibility);
      lres.frontier_visibility = static_cast<float>(out.diag.frontier_visibility);
      lres.short_ratio = static_cast<float>(out.diag.short_ratio);
      lres.frontier_ratio = static_cast<float>(out.diag.frontier_ratio);
      lres.mahal_dist = static_cast<float>(out.diag.mahal_dist);
      lres.match_cpu_ms = static_cast<float>(last_match_cpu_ms_);
      lres.gyro_bias = static_cast<float>(core_->gyro_bias());
      lres.reject_streak = out.reject_streak;
      lres.reject_flags = out.diag.reject_flags;
      lres.state = static_cast<std::uint8_t>(out.state);
      lres.accepted = out.accepted;
      lres.fine_on = fine_on_;
      lres.odom_jump = out.diag.odom_jump;
      lres.kidnap_triggered = out.diag.kidnap_triggered;
      lres.ekf_solve_failed = out.diag.ekf_solve_failed;
      lres.ekf_update_clamped = out.diag.ekf_update_clamped;
      lres.gyro_bias_saturated = out.diag.gyro_bias_saturated;
      lres.global_timeout_lost = out.diag.global_timeout_lost;
      recorder_.record_localizer_result(lres);
      if (last_sys_stat_stamp_s_ < -1e17 || (stamp_s - last_sys_stat_stamp_s_) >= 1.0) {
        last_sys_stat_stamp_s_ = stamp_s;
        RecordedSysStat st{};
        st.stamp_s = stamp_s;
        st.rss_mb = read_process_rss_mb();
        st.match_cpu_ms = static_cast<float>(last_match_cpu_ms_);
        st.worker_cpu_ms = static_cast<float>(
          global_worker_ ? global_worker_->last_cpu_ms() : 0.0);
        st.queue_depth = static_cast<std::uint32_t>(recorder_.queue_depth());
        st.recorder_dropped = recorder_.dropped_records();
        st.worker_dropped = global_worker_ ? global_worker_->dropped_count() : 0u;
        st.total_faults = total_faults();
        if (governor_) {
          populate_sys_stat_from_governor(governor_->last_status(), st);
        }
        recorder_.record_sys_stat(st);
      }
    }
    const double scan_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t_scan0).count();
    if (scan_ms_out != nullptr) {
      *scan_ms_out = scan_ms;
    }
    if (out.state == LocState::TRACKING && out.accepted) {
      retry_gate_.reset();
    }
    calib_monitor_.update(
      out.pose, odom_at_scan,
      have_odom && out.state == LocState::TRACKING && out.accepted,
      out.score, out.inlier_ratio);
    const auto cstat = calib_monitor_.status();
    if (cstat.alarm != last_calib_alarm_) {
      if (cstat.alarm == CalibAlarm::kOdomScaleDrift || cstat.alarm == CalibAlarm::kBoth) {
        emit_fault(make_fault(
          stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
          FaultCode::kCalibOdomScaleDrift, cstat.odom_linear_scale, cstat.odom_angular_scale,
          "online calib alarm: odom scale drift"), true);
      }
      if (cstat.alarm == CalibAlarm::kExtrinsicLoosened || cstat.alarm == CalibAlarm::kBoth) {
        emit_fault(make_fault(
          stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
          FaultCode::kCalibExtrinsicLoosened,
          std::hypot(cstat.extrinsic_dx_m, cstat.extrinsic_dy_m), cstat.extrinsic_dyaw_rad,
          "online calib alarm: lidar extrinsic loosened"), true);
      }
      last_calib_alarm_ = cstat.alarm;
    }
    if (global_worker_) {
      const std::uint64_t wd = global_worker_->dropped_count();
      if (wd > last_worker_dropped_) {
        emit_fault(make_fault(
          stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
          FaultCode::kLocGlobalWorkerDropped, static_cast<double>(wd - last_worker_dropped_),
          static_cast<double>(wd), "async global worker dropped request"));
        last_worker_dropped_ = wd;
      }
    }
    {
      const std::uint64_t rd = recorder_.dropped_records();
      if (rd > last_recorder_dropped_) {
        emit_fault(make_fault(
          stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
          FaultCode::kRecorderDropped, static_cast<double>(rd - last_recorder_dropped_),
          static_cast<double>(rd), "slocds recorder queue full dropped records"));
        last_recorder_dropped_ = rd;
      }
      const std::uint64_t rw = recorder_.write_errors();
      if (rw > last_recorder_write_errors_) {
        emit_fault(make_fault(
          stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
          FaultCode::kRecorderWriteFailed, static_cast<double>(rw - last_recorder_write_errors_),
          static_cast<double>(rw), "slocds recorder write error"));
        last_recorder_write_errors_ = rw;
      }
    }
    record_core_output_faults(stamp_s, out, last_reported_state_);
    last_reported_state_ = out.state;
    if (blackbox_) {
      const bool recovering = out.state == LocState::GLOBAL || out.state == LocState::LOST;
      if (recovering && (!global_capture_active_ || stamp_s < last_global_checkpoint_s_ ||
        stamp_s - last_global_checkpoint_s_ >= 20.0))
      {
        blackbox_->checkpoint_global(stamp_s, true);
        global_capture_active_ = true;
        last_global_checkpoint_s_ = stamp_s;
      }
      blackbox_->record_scan(stamp_s, active_scan, out);
      if (!recovering && global_capture_active_) {
        blackbox_->checkpoint_global(stamp_s, false);
        global_capture_active_ = false;
      }
    }
    if (out.state == LocState::TRACKING && out.accepted &&
      out.reject_streak == 0)
    {
      ++stable_tracking_count_;
      if (stable_tracking_count_ >= kStableTrackingClearFrames) {
        global_timeout_streak_ = 0;
        if (!pending_hypotheses_.empty() || !global_alternates_.empty()) {
          pending_hypotheses_.clear();
          global_alternates_.clear();
        }
      }
      if (!cfg_.pose_persist_path.empty() && out.score >= 0.65 &&
        (stamp_s < last_pose_persist_s_ ||
        (stamp_s - last_pose_persist_s_) >= cfg_.pose_persist_interval_s))
      {
        should_persist = true;
        persist_path = cfg_.pose_persist_path;
        persist_hash = field_->map_hash();
        persist_pose = out.pose;
        last_pose_persist_s_ = stamp_s;
      }
    } else {
      stable_tracking_count_ = 0;
    }
  }
  if (should_persist) {
    if (!save_persisted_pose(persist_path, persist_hash, persist_pose, stamp_s)) {
      emit_fault(make_fault(
        stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
        FaultCode::kLocPosePersistSaveFailed, 0.0, 0.0,
        "save_persisted_pose failed: " + persist_path));
    }
  }
  return out;
}

bool LocalizerPipeline::nomotion_update(
  double stamp_s, CoreOutput & out, double * scan_ms_out)
{
  const ScopedThreadName scoped_name("sloc_match");
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (!field_ || !has_last_scan_) {return false;}
  active_scan_stamp_s_ = stamp_s;
  const auto t_scan0 = std::chrono::steady_clock::now();
  const ThreadCpuTimer match_cpu;
  out = core_->on_scan(last_scan_);
  last_match_cpu_ms_ = match_cpu.elapsed_ms();
  const double scan_ms = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - t_scan0).count();
  if (scan_ms_out != nullptr) {
    *scan_ms_out = scan_ms;
  }
  record_core_output_faults(stamp_s, out, last_reported_state_);
  last_reported_state_ = out.state;
  if (blackbox_) {
    blackbox_->record_scan(stamp_s, last_scan_, out);
  }
  return true;
}

GlobalResult LocalizerPipeline::run_global_locked(
  const Scan & scan, double cur_stamp_s)
{
  GlobalResult out;
  if (!field_ || !matcher_) {return out;}

  if (!pending_hypotheses_.empty()) {
    MatchOptions vo = cfg_.core.match_opt;
    vo.window_lin = kExternalHypWindowLin;
    vo.window_ang = kExternalHypWindowAng;
    struct ExtCand
    {
      double score;
      Pose2 pose;
    };
    std::vector<ExtCand> verified;
    for (const auto & h : pending_hypotheses_) {
      const auto r = matcher_->match(*field_, h, scan, vo);
      if (r.valid && std::isfinite(r.score)) {
        double vis = 1.0;
        if (cfg_.core.use_visibility_check && scan.points.size() >= 16u) {
          vis = beam_visibility_consistency(*field_, r.pose, scan, true);
        }
        const double eff_s = r.score * vis;
        if (eff_s >= cfg_.core.hyp_min_score) {
          verified.push_back({eff_s, r.pose});
        }
      }
    }
    pending_hypotheses_.clear();
    std::sort(
      verified.begin(), verified.end(),
      [](const ExtCand & a, const ExtCand & b) {return a.score > b.score;});
    if (!verified.empty() && verified[0].score >= kExternalHypMinScore) {
      out.valid = true;
      out.pose = verified[0].pose;
      out.score = verified[0].score;
      global_alternates_.clear();
      for (std::size_t i = 1; i < verified.size(); ++i) {
        out.alternates.push_back(verified[i].pose);
        if (std::hypot(
            verified[i].pose.x - out.pose.x,
            verified[i].pose.y - out.pose.y) > kAlternateMinSepM)
        {
          global_alternates_.push_back(verified[i].pose);
        }
      }
      return out;
    }
  }

  GlobalResult g;
  if (cfg_.global_async && global_worker_) {
    GlobalWorkerResult wres;
    if (global_worker_->poll_result(wres)) {
      global_timeout_streak_ = detail::timeout_streak_after_result(
        global_timeout_streak_, wres.result);
      if (wres.result.valid) {
        g = std::move(wres.result);
        g.request_id = wres.request_id;
        Pose2 odom_delta{};
        bool has_delta = false;
        {
          std::lock_guard<std::mutex> slk(sensor_mtx_);
          has_delta = odom_sync_.compute_delta(wres.stamp_s, cur_stamp_s, odom_delta);
        }
        const Pose2 raw_pose = g.pose;
        if (has_delta) {
          OdomSyncBuffer::extrapolate_global_result(g, odom_delta);
        }
        std::ostringstream result_log;
        result_log << "id=" << wres.request_id
                   << " source=" << (g.source.empty() ? "unknown" : g.source)
                   << " timed_out=" << g.timed_out
                   << " expanded=" << g.expanded_nodes << " raw_score=" << g.score
                   << " raw_pose=" << raw_pose.x << "," << raw_pose.y << "," << raw_pose.theta
                   << " odom_ok=" << has_delta << " odom_delta=" << odom_delta.x << ","
                   << odom_delta.y << "," << odom_delta.theta << " pose=" << g.pose.x << ","
                   << g.pose.y << "," << g.pose.theta << " alternates=" << g.alternates.size()
                   << " age_s=" << cur_stamp_s - wres.stamp_s
                   << " timeout_streak=" << global_timeout_streak_
                   << " next_budget_ms=" << effective_global_budget_ms_locked();
        log_message(LogLevel::kInfo, "GLOBAL_RESULT", result_log.str());
      } else {
        if (wres.result.timed_out) {
          emit_fault(make_fault(
            cur_stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
            FaultCode::kLocGlobalSearchTimeout, wres.elapsed_ms,
            static_cast<double>(global_timeout_streak_), "async global search timed out"), true);
        }
        emit_fault(make_fault(
          cur_stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
          FaultCode::kLocGlobalSearchFailed, wres.elapsed_ms,
          static_cast<double>(wres.result.expanded_nodes),
          "async global search returned invalid result"), true);
        const double next_budget_ms = effective_global_budget_ms_locked();
        if (cur_stamp_s < last_global_fail_log_s_ ||
          (cur_stamp_s - last_global_fail_log_s_) >= 1.0)
        {
          last_global_fail_log_s_ = cur_stamp_s;
          log_message(
            LogLevel::kWarn, "LocalizerPipeline",
            "async global search returned invalid result (elapsed_ms=" +
            std::to_string(wres.elapsed_ms) +
            ", timed_out=" + std::string(wres.result.timed_out ? "true" : "false") +
            ", expanded=" + std::to_string(wres.result.expanded_nodes) +
            ", timeout_streak=" + std::to_string(global_timeout_streak_) +
            ", next_budget_ms=" + std::to_string(next_budget_ms) + ")");
        }
      }
    }
    if (!g.valid) {
      Pose2 cur_odom{};
      bool has_cur = false;
      {
        std::lock_guard<std::mutex> slk(sensor_mtx_);
        has_cur = odom_sync_.latest_pose(cur_odom);
      }
      if (retry_gate_.should_submit(
          cur_stamp_s, has_cur, cur_odom, global_worker_->is_busy(),
          cfg_.global_retry_cooldown_s, cfg_.global_retry_move_m))
      {
        global_worker_->submit(
          cur_stamp_s, field_, scan, effective_global_budget_ms_locked(), atlas_);
        retry_gate_.mark_submitted(cur_stamp_s, has_cur, cur_odom);
      }
      return out;
    }
  } else {
    const ThreadCpuTimer global_cpu;
    const double budget_ms = effective_global_budget_ms_locked();
    if (atlas_ && !atlas_->empty() && cfg_.global_worker.enable_bev_recall &&
      cfg_.global_worker.enable_atlas_bev_single_scan)
    {
      g = try_atlas_bev_relocalize(
        *atlas_, *field_, scan, std::min(80.0, budget_ms), cfg_.global_worker.bev_top_k);
    }
    if (!g.valid) {
      const double ang_step = compute_adaptive_ang_step(*field_, scan);
      g = global_correlative(
        *field_, scan, std::max(1, cfg_.global_worker.beams_subsample),
        ang_step, 8, budget_ms);
    }
    last_sync_global_cpu_ms_ = global_cpu.elapsed_ms();
    global_timeout_streak_ = detail::timeout_streak_after_result(global_timeout_streak_, g);
    if (g.timed_out) {
      emit_fault(make_fault(
        cur_stamp_s, FaultSource::kLocalizer, FaultSeverity::kWarn,
        FaultCode::kLocGlobalSearchTimeout, last_sync_global_cpu_ms_,
        static_cast<double>(global_timeout_streak_), "sync global search timed out"), true);
    }
    if (!g.valid) {
      emit_fault(make_fault(
        cur_stamp_s, FaultSource::kLocalizer, FaultSeverity::kError,
        FaultCode::kLocGlobalSearchFailed, last_sync_global_cpu_ms_,
        static_cast<double>(g.expanded_nodes), "sync global search returned invalid result"), true);
    }
  }
  if (!g.valid) {return out;}

  global_alternates_.clear();
  for (const auto & a : g.alternates) {
    const double d = std::hypot(a.x - g.pose.x, a.y - g.pose.y);
    if (d > kAlternateMinSepM) {
      global_alternates_.push_back(a);
    }
  }
  return g;
}

double LocalizerPipeline::effective_global_budget_ms_locked() const
{
  const double base = cfg_.global_worker.max_time_ms;
  if (!std::isfinite(base) || base <= 0.0 || global_timeout_streak_ <= 0) {
    return base;
  }
  const double mult = static_cast<double>(1 << std::min(global_timeout_streak_, 4));
  const double cap = std::max(6000.0, base * 4.0);
  return std::min(base * mult, cap);
}

void LocalizerPipeline::sync_effective_config_locked()
{
  CoreConfig eff_core = cfg_.core;
  ScanFilterConfig eff_filter = cfg_.filter;
  active_stack_frames_ = cfg_.scan_stack_frames;
  if (zone_map_ && active_zone_mask_.any()) {
    const auto cov = core_->last_cov();
    const double pos_sigma = std::sqrt(
      std::max(0.0, std::max(cov(0, 0), cov(1, 1))));
    zone_map_->apply_policy(
      active_zone_mask_, core_->state(), core_->is_manual_global(),
      pos_sigma, eff_core, eff_filter);
  }
  if (fine_on_) {
    eff_core = build_fine_config(eff_core);
  }
  effective_filter_cfg_ = eff_filter;
  core_->set_options(eff_core);
  if (field_ && !zone_patches_.empty()) {
    std::string target_patch_id;
    std::shared_ptr<const MapField> target_patch_field;
    int best_prio = -1000000;
    if (zone_map_ && active_zone_mask_.any()) {
      const auto & zs = zone_map_->zones();
      for (std::size_t i = 0; i < zs.size() && i < kMaxSemanticZones; ++i) {
        if (!active_zone_mask_.test(i) || zs[i].scope != ZoneScope::kRobotPose) {
          continue;
        }
        auto it = zone_patches_.find(zs[i].id);
        if (it == zone_patches_.end()) {
          it = zone_patches_.find(zs[i].name);
        }
        if (it != zone_patches_.end() && zs[i].priority >= best_prio) {
          best_prio = zs[i].priority;
          target_patch_id = it->first;
          target_patch_field = it->second;
        }
      }
    }
    if (target_patch_field) {
      if (active_patch_zone_ != target_patch_id) {
        active_patch_zone_ = target_patch_id;
        core_->set_map(target_patch_field);
      }
    } else if (!active_patch_zone_.empty()) {
      active_patch_zone_.clear();
      core_->set_map(field_);
    }
  }
}

bool LocalizerPipeline::has_map() const
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  return field_ != nullptr;
}

bool LocalizerPipeline::fine_mode() const
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  return fine_on_;
}

LocState LocalizerPipeline::state() const
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_->state();
}

Pose2 LocalizerPipeline::pose() const
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_->pose();
}

Pose2 LocalizerPipeline::map_to_odom() const
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  return core_->map_to_odom();
}

std::string LocalizerPipeline::map_hash() const
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  return field_ ? field_->map_hash() : std::string{};
}

std::string LocalizerPipeline::active_zones() const
{
  std::lock_guard<std::mutex> lk(state_mtx_);
  return active_zones_str_;
}

PipelineDiagnostics LocalizerPipeline::diagnostics_snapshot(
  const CoreOutput * out) const
{
  PipelineDiagnostics diag;
  std::lock_guard<std::mutex> lk(state_mtx_);
  diag.state = core_->state();
  if (diag.state != LocState::UNINIT) {
    diag.map_to_odom = core_->map_to_odom();
  }
  diag.fine_on = fine_on_;
  diag.gyro_bias = core_->gyro_bias();
  diag.ieskf_direct_frames = core_->ieskf_direct_frames();
  diag.ieskf_fallback_frames = core_->ieskf_fallback_frames();
  diag.submap_ieskf_frames = core_->submap_ieskf_frames();
  diag.lifelong_session_frames = core_->lifelong_session_frames();
  diag.lifelong_atlas_patches = atlas_ ? atlas_->lifelongPatchCount() : 0u;
  diag.atlas_submap_count = atlas_ ? atlas_->numSubmaps() : 0u;
  if (global_worker_) {
    diag.worker_busy = global_worker_->is_busy();
    diag.worker_completed = global_worker_->completed_count();
    diag.worker_dropped = global_worker_->dropped_count();
  }
  if (blackbox_) {
    diag.blackbox_dumps = blackbox_->dump_count();
  }
  diag.total_faults = total_faults();
  diag.governor_enabled = (governor_ != nullptr);
  if (governor_) {
    diag.governor_status = governor_->last_status();
  }
  if (field_) {
    diag.map_hash = field_->map_hash();
  }
  diag.active_zones = active_zones_str_;
  diag.active_patch_zone = active_patch_zone_;
  diag.last_map_load_ok = last_map_load_ok_;
  diag.last_map_load_error = last_map_load_error_;

  if (out != nullptr && out->state != LocState::UNINIT) {
    diag.hypotheses.push_back(out->pose);
  }
  for (const auto & h : pending_hypotheses_) {
    diag.hypotheses.push_back(h);
  }
  for (const auto & h : global_alternates_) {
    diag.hypotheses.push_back(h);
  }
  const auto core_hyps = core_->hypothesis_poses();
  diag.hypotheses.insert(
    diag.hypotheses.end(), core_hyps.begin(), core_hyps.end());
  diag.calib = calib_monitor_.status();
  diag.match_cpu_ms = last_match_cpu_ms_;
  diag.global_cpu_ms =
    global_worker_ ? global_worker_->last_cpu_ms() : last_sync_global_cpu_ms_;
  diag.mapbuild_cpu_ms = last_mapbuild_cpu_ms_;
  return diag;
}


}  // namespace sloc
