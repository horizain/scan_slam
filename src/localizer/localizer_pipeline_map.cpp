// Copyright 2026 horizain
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
#include <memory>
#include <string>
#include <utility>

#include "cold_start.hpp"
#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/thread_utils.hpp"
#include "scan_slam/map/ssmap_session_commit.hpp"

namespace sloc
{

namespace
{

bool is_finite_positive(double v)
{
  return std::isfinite(v) && v > 0.0;
}

}  // namespace

bool LocalizerPipeline::load_map(
  const OccupancyGrid & grid, bool keep_pose,
  const std::string & zones_json_path)
{
  const auto request = begin_map_request();
  return load_map_internal(
    std::make_shared<OccupancyGrid>(grid), nullptr, keep_pose, zones_json_path, "", request);
}

bool LocalizerPipeline::load_map(
  std::shared_ptr<OccupancyGrid> grid, bool keep_pose,
  const std::string & zones_json_path,
  const std::string & map_yaml_hint)
{
  return load_map_internal(
    std::move(grid), nullptr, keep_pose, zones_json_path, map_yaml_hint, begin_map_request());
}

LocalizerPipeline::MapRequest LocalizerPipeline::begin_map_request(
  bool switching, const Pose2 * initial_pose)
{
  // 在文件读取前分配序号，旧请求晚完成时不得清空或覆盖新地图。
  std::lock_guard<std::mutex> lk(state_mtx_);
  return {++map_load_seq_, switching, initial_pose};
}

bool LocalizerPipeline::load_map_internal(
  std::shared_ptr<OccupancyGrid> grid,
  std::shared_ptr<SubmapAtlas> atlas,
  bool keep_pose,
  const std::string & zones_json_path,
  const std::string & map_yaml_hint, MapRequest request)
{
  if (!grid || grid->width <= 0 || grid->height <= 0 ||
    !is_finite_positive(grid->resolution))
  {
    emit_fault(make_fault(
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, 0.0, 0.0, "invalid map dimensions or resolution"), true);
    return false;
  }
  const std::size_t expected_cells =
    static_cast<std::size_t>(grid->width) *
    static_cast<std::size_t>(grid->height);
  if (grid->cells.size() != expected_cells) {
    emit_fault(make_fault(
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kCritical,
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
    if (request.seq != map_load_seq_) {return false;}
    sigma = cfg_.likelihood_sigma;
    matcher_name = cfg_.matcher_name;
    ndt_voxel = cfg_.ndt_voxel;
    zones_cfg = cfg_.semantic_zones_path;
    zones_strict_hash = cfg_.semantic_zones_strict_hash;
    pool_levels = cfg_.use_global_search ?
      std::clamp(cfg_.map_max_pool_levels, 1, 16) : 1;
    max_mem_mb = cfg_.map_max_memory_mb;
    if (field_ != nullptr) {
      had_map_ever_ = true;
    }
    if (cfg_.map_release_before_load && field_ != nullptr) {
      if (global_worker_) {global_worker_->invalidate();}
      invalidate_lifelong_worker_locked();
      field_.reset();
      atlas_.reset();
      matcher_.reset();
      if (cold_start_) {cold_start_->reset();}
      core_->set_map(nullptr);
      core_->set_submap_atlas(nullptr);
      core_->set_matcher(nullptr);
      ++map_epoch_;
    }
  }

  const ThreadCpuTimer mapbuild_cpu;
  auto field = std::make_shared<MapField>();
  if (!field->build(
      grid, sigma, 65, 25, pool_levels, true, max_mem_mb))
  {
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      if (request.seq != map_load_seq_) {return false;}
      last_map_load_ok_ = false;
      last_map_load_error_ =
        "MapField::build failed (invalid map or memory limit exceeded)";
    }
    emit_fault(make_fault(
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, static_cast<double>(max_mem_mb), 0.0,
      "MapField::build failed"), true);
    return false;
  }
  auto matcher = make_matcher(matcher_name, grid.get(), ndt_voxel);
  if (!matcher) {
    emit_fault(make_fault(
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kCritical,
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
          latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kError,
          FaultCode::kLocSemanticZoneLoadFailed, static_cast<double>(hm), 0.0,
          "semantic zones hash validation failed: " + eff_zones_path));
      }
    } else {
      emit_fault(make_fault(
        latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kError,
        FaultCode::kLocSemanticZoneLoadFailed, 0.0, 0.0,
        "load_semantic_zones_file failed: " + zerr));
    }
  }

  std::lock_guard<std::mutex> lk(state_mtx_);
  if (request.seq != map_load_seq_) {
    // 已有更新的切图请求接管，丢弃过时的后台构建结果以防跨地图混用
    return false;
  }
  const bool first = !had_map_ever_ && (field_ == nullptr);
  had_map_ever_ = true;
  field_ = std::move(field);
  invalidate_lifelong_worker_locked();
  atlas_ = std::move(atlas);
  core_->set_submap_atlas(atlas_);
  matcher_ = std::move(matcher);
  ++map_epoch_;
  if (cold_start_) {cold_start_->reset();}
  pending_hypotheses_.clear();
  global_alternates_.clear();
  stable_tracking_count_ = 0;
  if (global_worker_) {global_worker_->invalidate();}
  retry_gate_.reset();
  global_timeout_streak_ = 0;
  calib_monitor_.break_continuity();
  core_->set_map(field_);
  core_->set_matcher(matcher_);
  // 旧地图上的缓存扫描和局部补丁不能在新坐标系中继续参与匹配。
  last_scan_ = Scan{};
  has_last_scan_ = false;
  last_scan_stamp_s_ = -1e18;
  scan_stack_buf_.clear();
  active_patch_zone_.clear();
  if (!first) {
    zone_patches_.clear();
    core_->clear_external_anchor();
  }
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
          latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kWarn,
          FaultCode::kLocPosePersistLoadFailed, 0.0, 0.0,
          "persisted pose load or hash check failed"));
      }
    }
  }
  // 在同一临界区提交地图和初始位姿，避免并行切图把旧位姿写到新图。
  if (request.initial_pose) {
    pending_hypotheses_.clear();
    core_->set_initial_pose(*request.initial_pose);
  } else if ((!first && !keep_pose) || (request.switching && cfg_.use_global_search)) {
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
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocZonePatchFailed, 0.0, 0.0, "invalid zone patch grid: " + zone_id));
    return false;
  }
  auto f = std::make_shared<MapField>();
  const double sigma = std::clamp(likelihood_sigma, 0.03, 0.50);
  int pool_levels = 1;
  std::size_t max_mem_mb = 0u;
  std::uint64_t epoch = 0u;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    epoch = map_epoch_;
    pool_levels = cfg_.use_global_search ?
      std::clamp(cfg_.map_max_pool_levels, 1, 16) : 1;
    max_mem_mb = cfg_.map_max_memory_mb;
  }
  if (!f->build(patch_grid, sigma, 65, 25, pool_levels, true, max_mem_mb)) {
    emit_fault(make_fault(
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kError,
      FaultCode::kLocZonePatchFailed, sigma, 0.0, "zone patch MapField::build failed: " + zone_id));
    return false;
  }
  std::lock_guard<std::mutex> lk(state_mtx_);
  if (epoch != map_epoch_) {return false;}
  zone_patches_[zone_id] = std::move(f);
  if (active_patch_zone_ == zone_id) {active_patch_zone_.clear();}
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
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kError,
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
  return load_yaml_internal(yaml_path, keep_pose, zones_json_path, begin_map_request());
}

bool LocalizerPipeline::load_yaml_internal(
  const std::string & yaml_path, bool keep_pose,
  const std::string & zones_json_path, MapRequest request)
{
  auto grid = std::make_shared<OccupancyGrid>();
  std::string err;
  if (!sloc::load_map_yaml(yaml_path, *grid, err)) {
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      if (request.seq != map_load_seq_) {return false;}
      last_map_load_ok_ = false;
      last_map_load_error_ = err;
    }
    emit_fault(make_fault(
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, 0.0, 0.0, "load_map_yaml failed: " + err), true);
    return false;
  }
  return load_map_internal(
    std::move(grid), nullptr, keep_pose, zones_json_path, yaml_path, request);
}

bool LocalizerPipeline::load_ssmap(
  const std::string & ssmap_path, bool keep_pose,
  const std::string & zones_json_path)
{
  return load_ssmap_internal(ssmap_path, keep_pose, zones_json_path, begin_map_request());
}

bool LocalizerPipeline::load_ssmap_internal(
  const std::string & ssmap_path, bool keep_pose,
  const std::string & zones_json_path, MapRequest request)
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
          latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kWarn,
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
      if (request.seq != map_load_seq_) {return false;}
      last_map_load_ok_ = false;
      last_map_load_error_ = err.empty() ? "empty ssmap atlas" : err;
    }
    emit_fault(make_fault(
      latest_scan_stamp_s_.load(), FaultSource::kLocalizer, FaultSeverity::kCritical,
      FaultCode::kLocMapLoadFailed, 0.0, 0.0, "load_ssmap failed: " + err), true);
    return false;
  }
  auto grid = std::make_shared<OccupancyGrid>(atlas->buildGlobalOccupancyGrid());
  return load_map_internal(
    std::move(grid), std::move(atlas), keep_pose, zones_json_path, ssmap_path, request);
}

bool LocalizerPipeline::switch_map(
  const std::string & map_path,
  bool has_init_pose,
  const Pose2 & init_pose,
  const std::string & zones_json_path)
{
  if (map_path.empty() ||
    (has_init_pose && (!std::isfinite(init_pose.x) || !std::isfinite(init_pose.y) ||
    !std::isfinite(init_pose.theta))))
  {
    return false;
  }
  const auto request = begin_map_request(true, has_init_pose ? &init_pose : nullptr);
  return map_path.ends_with(".ssmap") ?
    load_ssmap_internal(map_path, false, zones_json_path, request) :
    load_yaml_internal(map_path, false, zones_json_path, request);
}

void LocalizerPipeline::invalidate_lifelong_worker_locked()
{
  std::lock_guard<std::mutex> lk(lifelong_mtx_);
  ++lifelong_epoch_;
  lifelong_submitted_ = 0;
  lifelong_processed_ = 0;
  lifelong_queue_waits_ = 0;
  lifelong_queue_.clear();
  lifelong_latest_atlas_.reset();
  lifelong_latest_epoch_ = 0u;
  lifelong_ready_atlas_.reset();
  lifelong_ready_field_.reset();
  lifelong_ready_matcher_.reset();
  lifelong_ready_epoch_ = 0u;
}

bool LocalizerPipeline::prepare_lifelong_patch_locked(
  std::shared_ptr<const SubmapGrid> patch, LifelongBuildJob & job_out)
{
  if (!atlas_ || !patch || patch->empty()) {
    return false;
  }
  const int pool_levels = cfg_.use_global_search ?
    std::clamp(cfg_.map_max_pool_levels, 1, 16) : 1;
  job_out = LifelongBuildJob{};
  job_out.base_atlas = atlas_;
  job_out.patch = std::move(patch);
  job_out.likelihood_sigma = cfg_.likelihood_sigma;
  job_out.pool_levels = pool_levels;
  job_out.max_memory_mb = cfg_.map_max_memory_mb;
  job_out.rebuild_ndt = (cfg_.matcher_name == "ndt");
  job_out.ndt_voxel = cfg_.ndt_voxel;
  {
    std::lock_guard<std::mutex> lk(lifelong_mtx_);
    job_out.epoch = lifelong_epoch_;
  }
  return true;
}

void LocalizerPipeline::enqueue_lifelong_job(LifelongBuildJob && job)
{
  if (!job.base_atlas || !job.patch || job.patch->empty()) {
    return;
  }
  {
    std::unique_lock<std::mutex> lk(lifelong_mtx_);
    if (lifelong_stop_ || job.epoch != lifelong_epoch_) {
      return;
    }
    if (!lifelong_worker_.joinable()) {
      lifelong_stop_ = false;
      lifelong_worker_ = std::thread(&LocalizerPipeline::lifelong_worker_loop, this);
    }
    if (!lifelong_latest_atlas_ || lifelong_latest_epoch_ != lifelong_epoch_) {
      lifelong_latest_atlas_ = job.base_atlas;
      lifelong_latest_epoch_ = lifelong_epoch_;
    }
    constexpr std::size_t kMaxLifelongQueueDepth = 16u;
    if (lifelong_queue_.size() >= kMaxLifelongQueueDepth) {
      // 补丁可能来自不同区域，不允许以最新帧覆盖；背压等待在 state_mtx_ 之外执行，
      // 避免阻塞 pose()/diagnostics/IPC 读路径。
      ++lifelong_queue_waits_;
      lifelong_cv_.wait(lk, [this, epoch = job.epoch]() {
          return lifelong_stop_ || epoch != lifelong_epoch_ ||
                 lifelong_queue_.size() < kMaxLifelongQueueDepth;
        });
      if (lifelong_stop_ || job.epoch != lifelong_epoch_) {
        return;
      }
    }
    lifelong_queue_.push_back(std::move(job));
    ++lifelong_submitted_;
  }
  lifelong_cv_.notify_all();
}

void LocalizerPipeline::apply_ready_lifelong_patch_locked()
{
  std::shared_ptr<SubmapAtlas> ready_atlas;
  std::shared_ptr<MapField> ready_field;
  std::shared_ptr<Matcher> ready_matcher;
  {
    std::lock_guard<std::mutex> lk(lifelong_mtx_);
    if (!lifelong_ready_atlas_ || !lifelong_ready_field_ ||
      lifelong_ready_epoch_ != lifelong_epoch_)
    {
      lifelong_ready_atlas_.reset();
      lifelong_ready_field_.reset();
      lifelong_ready_matcher_.reset();
      return;
    }
    ready_atlas = std::move(lifelong_ready_atlas_);
    ready_field = std::move(lifelong_ready_field_);
    ready_matcher = std::move(lifelong_ready_matcher_);
  }
  atlas_ = std::move(ready_atlas);
  if (ready_field) {
    field_ = std::move(ready_field);
  }
  if (cfg_.matcher_name == "ndt") {
    if (!ready_matcher && field_) {
      ready_matcher = make_matcher("ndt", &field_->grid(), cfg_.ndt_voxel);
    }
    if (ready_matcher) {
      matcher_ = std::move(ready_matcher);
      if (core_) {
        core_->set_matcher(matcher_);
      }
    }
  }
  if (core_) {
    core_->hot_swap_lifelong_map(atlas_, active_patch_zone_.empty() ? field_ : nullptr);
  }
}

void LocalizerPipeline::lifelong_worker_loop()
{
  const ScopedThreadName scoped_name("sloc_lifelong");
  for (;;) {
    std::deque<LifelongBuildJob> batch;
    {
      std::unique_lock<std::mutex> lk(lifelong_mtx_);
      lifelong_cv_.wait(lk, [this]() {return lifelong_stop_ || !lifelong_queue_.empty();});
      if (lifelong_stop_) {
        return;
      }
      batch.swap(lifelong_queue_);
      lifelong_busy_ = true;
      if (lifelong_latest_atlas_ && lifelong_latest_epoch_ == batch.front().epoch) {
        batch.front().base_atlas = lifelong_latest_atlas_;
      }
    }
    lifelong_cv_.notify_all();

    // 同一代际内按提交顺序融合，每批只重建一次定位场。无变化的补丁不能覆盖先前的成果。
    const auto & job = batch.back();
    auto base = batch.front().base_atlas;
    std::shared_ptr<SubmapAtlas> next_atlas;
    for (const auto & item : batch) {
      auto updated = base->withSessionSubmapPatch(
        *item.patch, 0.55, SubmapGrid::LifelongMergeOptions{});
      if (updated) {
        next_atlas = std::move(updated);
        base = next_atlas;
      }
    }

    std::shared_ptr<MapField> next_field;
    std::shared_ptr<Matcher> next_matcher;
    if (next_atlas) {
      next_field = next_atlas->buildGlobalMapField(
        job.likelihood_sigma, job.pool_levels, job.max_memory_mb);
      if (next_field && job.rebuild_ndt) {
        next_matcher = make_matcher("ndt", &next_field->grid(), job.ndt_voxel);
      }
    }
    {
      std::lock_guard<std::mutex> lk(lifelong_mtx_);
      lifelong_busy_ = false;
      if (!lifelong_stop_ && job.epoch == lifelong_epoch_) {
        lifelong_processed_ += batch.size();
      }
      if (!lifelong_stop_ && next_atlas && job.epoch == lifelong_epoch_) {
        lifelong_latest_atlas_ = next_atlas;
        lifelong_latest_epoch_ = job.epoch;
        // 保留已融合的补丁供持久化与下一次重建；仅发布完整的一组定位数据。
        if (next_field && (!job.rebuild_ndt || next_matcher)) {
          lifelong_ready_atlas_ = std::move(next_atlas);
          lifelong_ready_field_ = std::move(next_field);
          lifelong_ready_matcher_ = std::move(next_matcher);
          lifelong_ready_epoch_ = job.epoch;
        }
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
    lifelong_queue_.clear();
    lifelong_latest_atlas_.reset();
    lifelong_latest_epoch_ = 0u;
    lifelong_ready_atlas_.reset();
    lifelong_ready_field_.reset();
    lifelong_ready_matcher_.reset();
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
    auto pred = [this]() {return lifelong_queue_.empty() && !lifelong_busy_;};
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
    if (!lifelong_cv_.wait_for(
        lk, std::chrono::milliseconds(3000),
        [this]() {return lifelong_queue_.empty() && !lifelong_busy_;}))
    {
      err = "commit_lifelong_updates_to_ssmap: timed out waiting for map updates";
      return false;
    }
  }
  std::shared_ptr<const SubmapAtlas> atlas_snap;
  std::shared_ptr<const SubmapGrid> sess;
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    atlas_snap = atlas_;
    {
      std::lock_guard<std::mutex> llk(lifelong_mtx_);
      if (lifelong_busy_ || !lifelong_queue_.empty()) {
        err = "commit_lifelong_updates_to_ssmap: new map updates pending";
        return false;
      }
      if (lifelong_latest_atlas_ && lifelong_latest_epoch_ == lifelong_epoch_) {
        atlas_snap = lifelong_latest_atlas_;
      }
    }
    sess = core_ ? core_->session_submap_snapshot() : nullptr;
  }
  const bool has_dirty = atlas_snap && atlas_snap->hasDirtySubmaps();
  if (!has_dirty && (!sess || sess->empty())) {
    err = "commit_lifelong_updates_to_ssmap: no lifelong session submap available";
    return false;
  }
  std::vector<std::pair<int, std::shared_ptr<const SubmapGrid>>> dirty_submaps;
  if (has_dirty) {
    for (int sid : atlas_snap->dirtySubmapIds()) {
      const AtlasSubmap * sm = atlas_snap->findById(sid);
      if (sm != nullptr && sm->grid) {
        dirty_submaps.emplace_back(sid, sm->grid);
      }
    }
  }
  return commit_ssmap_lifelong_patches(
    in_ssmap_path, out_ssmap_path, dirty_submaps,
    (sess && !sess->empty()) ? sess.get() : nullptr,
    blend_alpha, opt, err);
}

}  // namespace sloc
