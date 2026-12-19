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

#include "scan_slam/mapper/async_loop_worker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

#include "scan_slam/common/thread_utils.hpp"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#endif

namespace sloc
{

bool GraphSyncDelta::applyTo(PoseGraph2D & graph) const
{
  if (full_reset) {
    graph.clear();
  }
  if (graph.numNodes() != base_node_count || graph.numEdges() != base_edge_count) {
    return false;
  }
  for (const auto & [id, pose] : revisions.nodes) {
    if (static_cast<std::size_t>(id) >= base_node_count) {
      return false;
    }
    graph.setNodePose(id, pose);
  }
  for (const auto & [ids, measurement] : revisions.sequential) {
    if (!graph.updateSequentialEdgeMeasurement(ids.first, ids.second, measurement)) {
      return false;
    }
  }
  for (const auto & nd : added_nodes) {
    (void)graph.addNode(nd.pose, nd.fixed);
  }
  for (const auto & ed : added_edges) {
    graph.addEdge(ed);
  }
  return true;
}

AsyncLoopWorker::AsyncLoopWorker(LoopWorkerConfig cfg)
: cfg_(std::move(cfg))
{
  worker_ = std::thread(&AsyncLoopWorker::worker_loop, this);
}

AsyncLoopWorker::~AsyncLoopWorker()
{
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stop_ = true;
    has_pending_ = false;
    pending_graph_deltas_.clear();
    pending_builds_.clear();
  }
  job_cv_.notify_all();
  idle_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

void AsyncLoopWorker::apply_thread_isolation()
{
  if (!cfg_.thread_name.empty()) {
    (void)set_current_thread_name(cfg_.thread_name);
  }
#if defined(__linux__)
  if (!cfg_.cpu_affinity.empty()) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int cpu : cfg_.cpu_affinity) {
      if (cpu >= 0 && cpu < CPU_SETSIZE) {
        CPU_SET(cpu, &cpuset);
      }
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
  }
  if (cfg_.nice_value != 0) {
    (void)setpriority(PRIO_PROCESS, 0, cfg_.nice_value);
  }
#endif
}

Eigen::Matrix3d AsyncLoopWorker::covarianceToInfo(const Cov3 & cov, double scale)
{
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(0.5 * (cov + cov.transpose()));
  if (eig.info() != Eigen::Success) {
    return Eigen::Matrix3d::Identity() * 50.0 * scale;
  }
  Eigen::Vector3d inv_vals;
  for (int k = 0; k < 3; ++k) {
    const double v = std::clamp(eig.eigenvalues()(k), 1.0e-3, 25.0);
    inv_vals(k) = scale / v;
  }
  return eig.eigenvectors() * inv_vals.asDiagonal() * eig.eigenvectors().transpose();
}

namespace
{

// 基于多束跨距弦法向结构张量计算扫描自身 2D 几何可观性比值 λ_min / λ_max（抗 1cm 测距噪声）
double scanObservabilityRatio(const Scan & scan)
{
  if (scan.points.size() < 16u) {
    return 0.0;
  }
  const std::size_t stride = std::max<std::size_t>(1u, scan.points.size() / 90u);
  Eigen::Matrix2d M = Eigen::Matrix2d::Zero();
  int used = 0;
  for (std::size_t i = 0; i + stride < scan.points.size(); ++i) {
    const Vec2 d = scan.points[i + stride] - scan.points[i];
    const double len = d.norm();
    if (len < 0.08 || len > 1.20) {
      continue;
    }
    const Vec2 n(-d.y() / len, d.x() / len);
    M.noalias() += n * n.transpose();
    ++used;
  }
  if (used < 12) {
    return 0.0;
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(M);
  if (eig.info() != Eigen::Success) {
    return 0.0;
  }
  const double lmin = std::max(0.0, eig.eigenvalues()(0));
  const double lmax = std::max(1e-6, eig.eigenvalues()(1));
  return lmin / lmax;
}

}  // namespace

bool AsyncLoopWorker::isWellConditionedCov(const Cov3 & cov, double max_eig)
{
  const Eigen::Matrix2d cov_block = cov.topLeftCorner(2, 2);
  const Eigen::Matrix2d cov_xy = 0.5 * (cov_block + cov_block.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig_cov(cov_xy);
  if (eig_cov.info() != Eigen::Success) {
    return false;
  }
  const double cov_min = std::max(1e-5, eig_cov.eigenvalues()(0));
  const double cov_max = eig_cov.eigenvalues()(1);
      return cov_max <= max_eig && cov_max <= 10.0 * cov_min;
}

static void runAsyncGraphOpt(
  const LoopJob & job,
  PoseGraph2D * external_graph,
  LoopWorkerResult * res_ptr)
{
  LoopWorkerResult & res = *res_ptr;
  // 命中闭环且启用异步图优化时，按残差与批次决定立即求解或合并延后：
  // 全局闭环 / 大残差闭环立即拉回，小残差局部闭环累计满批次后统一优化，降低求解与底图缓存失效频次。
  const PoseGraph2D & opt_graph =
    (external_graph != nullptr && external_graph->numNodes() >= 2u) ?
    *external_graph : job.graph_snapshot;
  if (res.found && job.run_async_opt && opt_graph.numNodes() >= 2u) {
    bool should_opt = res.used_global_fallback;
    if (!should_opt &&
      res.edge.from_id >= 0 && res.edge.to_id >= 0 &&
      static_cast<std::size_t>(res.edge.from_id) < opt_graph.numNodes() &&
      static_cast<std::size_t>(res.edge.to_id) < opt_graph.numNodes())
    {
      const Pose2 pi = opt_graph.nodePose(res.edge.from_id);
      const Pose2 pj = opt_graph.nodePose(res.edge.to_id);
      const Pose2 pred = pi.inverse() * pj;
      const Pose2 innov = res.edge.measurement.inverse() * pred;
      const bool large_residual =
        std::hypot(innov.x, innov.y) >= job.async_opt_immediate_trans_m ||
        std::abs(wrap_angle(innov.theta)) >= job.async_opt_immediate_rot_rad;
      const int new_edges = 1 + static_cast<int>(res.extra_edges.size());
      const bool batch_ready =
        (job.pending_unoptimized_loop_edges + new_edges) >=
        std::max(1, job.async_opt_batch_edges);
      should_opt = large_residual || batch_ready;
    } else if (!should_opt) {
      should_opt = true;
    }

    if (should_opt) {
      PoseGraph2D g = opt_graph;
      const std::size_t primary_edge_idx = g.edges().size();
      g.addEdge(res.edge);
      for (const auto & ex : res.extra_edges) {
        if (ex.from_id >= 0 && ex.to_id >= 0 &&
          static_cast<std::size_t>(ex.from_id) < g.numNodes() &&
          static_cast<std::size_t>(ex.to_id) < g.numNodes() &&
          ex.from_id != ex.to_id)
        {
          g.addEdge(ex);
        }
      }
      // 后台异步闭环仅回传优化位姿，关闭联合标定附加 3 维稠密边与回代方差计算；
      // 大图在线优化自动切换子图锚点级凝聚求解，将数千关键帧压缩至数十子图节点
      PoseGraphOptions precheck_opt = job.graph_opt;
      precheck_opt.enable_joint_calib_opt = false;
      const std::size_t min_kfs = static_cast<std::size_t>(
        std::max(32, precheck_opt.submap_opt_min_keyframes));
      PoseGraphStats opt_stats;
      if (job.submap_anchor_kf_ids.size() >= 3u &&
        (precheck_opt.enable_submap_level_opt || g.numNodes() >= min_kfs)) {
        opt_stats = g.optimizeSubmapCondensed(job.submap_anchor_kf_ids, precheck_opt);
      } else {
        opt_stats = g.optimize(precheck_opt);
      }
      res.gnc_rejected_details = std::move(opt_stats.gnc_rejected_details);
      if (external_graph != nullptr) {
        external_graph->syncGncStateFrom(g);
      }
      if (primary_edge_idx < g.edges().size()) {
        const auto & primary_e = g.edges()[primary_edge_idx];
        if (primary_e.is_loop_closure &&
          primary_e.from_id == res.edge.from_id && primary_e.to_id == res.edge.to_id)
        {
          res.edge.gnc_reject_streak = primary_e.gnc_reject_streak;
          res.edge.gnc_dormant = primary_e.gnc_dormant;
        }
      }
      const std::size_t n_nodes = g.numNodes();
      res.optimized_poses.reserve(n_nodes);
      for (std::size_t i = 0; i < n_nodes; ++i) {
        res.optimized_poses.push_back(g.nodePose(static_cast<int>(i)));
      }
    } else {
      res.deferred_opt = true;
    }
  }
}

LoopWorkerResult AsyncLoopWorker::evaluateJob(
  const LoopJob & job,
  const Matcher & local_matcher,
  const Matcher & fine_matcher,
  PoseGraph2D * external_graph)
{
  const auto t0 = std::chrono::steady_clock::now();
  const ThreadCpuTimer cpu_timer;
  LoopWorkerResult res;
  res.request_id = job.request_id;
  res.epoch = job.epoch;
  res.kf_id = job.kf_id;

  auto accept_match = [&](
    const LoopCandidateSnapshot & cand,
    const MatchResult & mr,
    double min_score,
    double min_inlier,
    double min_vis,
    bool is_global) -> bool
    {
      if (!mr.valid || mr.score < min_score || mr.inlier_ratio < min_inlier) {
        return false;
      }
      // 精修器可越过粗搜窗口。两个相邻扫描可能收敛到同一个重复结构，
      // 即使通过多帧一致性检查也不能作为局部回环放行。大漂移交给全局验证。
      if (!is_global) {
        const double dx = mr.pose.x - cand.prior_in_sm.x;
        const double dy = mr.pose.y - cand.prior_in_sm.y;
        const double da = mr.pose.theta - cand.prior_in_sm.theta;
        if (!(std::abs(dx) <= job.match_opt.window_lin &&
          std::abs(dy) <= job.match_opt.window_lin &&
          std::isfinite(da) && std::abs(wrap_angle(da)) <= job.match_opt.window_ang))
        {
          return false;
        }
      }
      if (!isWellConditionedCov(mr.covariance, job.max_cov_eig)) {
        return false;
      }
      const BeamPhysicsStats bp = evaluate_beam_physics(
        *cand.field, mr.pose, job.scan, job.match_opt.inlier_gate, true);
      if (bp.wall_visibility < min_vis) {
        return false;
      }

      // 关键帧级重锚定：将闭环约束挂接到子图内空间最近的成员关键帧及其入图局部精确位姿，
      // 消除 45 帧子图首尾内部漂移与长力臂杠杆放大效应
      int edge_from_id = cand.anchor_kf_id;
      Pose2 edge_ref_pose = cand.anchor_pose_at_creation;
      if (cand.member_kfs && !cand.member_kfs->empty()) {
        double best_d2 = std::numeric_limits<double>::infinity();
        for (const auto & mk : *cand.member_kfs) {
          const double dx = mk.pose_in_sm.x - mr.pose.x;
          const double dy = mk.pose_in_sm.y - mr.pose.y;
          const double d2 = dx * dx + dy * dy;
          if (d2 < best_d2) {
            best_d2 = d2;
            edge_from_id = mk.kf_id;
            edge_ref_pose = mk.pose_in_sm;
          }
        }
      }

      PoseEdge2D edge;
      edge.from_id = edge_from_id;
      edge.to_id = job.kf_id;
      edge.measurement = edge_ref_pose.inverse() * mr.pose;
      const double rc = std::cos(edge_ref_pose.theta);
      const double rs = std::sin(edge_ref_pose.theta);
      Eigen::Matrix3d R_T = Eigen::Matrix3d::Identity();
      R_T(0, 0) = rc;
      R_T(0, 1) = rs;
      R_T(1, 0) = -rs;
      R_T(1, 1) = rc;
      const Cov3 local_cov = R_T * mr.covariance * R_T.transpose();
      edge.information = covarianceToInfo(local_cov, job.info_scale);
      edge.is_loop_closure = true;

      res.found = true;
      res.used_global_fallback = is_global;
      res.matched_submap_id = cand.submap_id;
      res.edge = edge;
      res.score = mr.score;
      res.visibility = bp.wall_visibility;
      return true;
    };

  // Pass 0: 后台异步完成冻结子图压缩、BEV 特征提取与 MapField 构建（严格只读消费原图，零数据竞争）
  std::vector<LoopCandidateSnapshot> resolved_candidates = job.candidates;
  auto build_field = [&](const PendingSubmapBuild & pb) {
      if (!pb.grid || pb.grid->empty()) {
        return;
      }
      std::shared_ptr<const SubmapGrid> src_grid = pb.grid;
      if (pb.compress_on_build) {
        auto comp = pb.grid->createCompressedCopy();
        BuiltSubmapFreezeData fd;
        fd.submap_id = pb.submap_id;
        fd.compressed_grid = comp;
        fd.bev_descriptor = comp->computeBevDescriptor(comp->centerWorld());
        fd.has_bev_descriptor = true;
        if (pb.build_bev_features) {
          fd.bev_keypoints = BevFeatureIndex(pb.bev_cfg).extract(*comp, pb.submap_id);
        }
        res.built_freezes.push_back(std::move(fd));
        src_grid = std::move(comp);
      }
      auto occ = std::make_shared<OccupancyGrid>(
        (pb.target_res > 0.0) ?
            src_grid->toOccupancyGridForLoop(pb.target_res) :
            src_grid->toOccupancyGrid());
      auto field = std::make_shared<MapField>();
      if (field->build(occ, pb.sigma_m, 65, 25, 5, true, 0u, false)) {
        if (!src_grid->quantizedTsdfData().empty()) {
          field->applySubpixelTsdf(
            src_grid->quantizedTsdfData(),
            src_grid->width(),
            src_grid->height(),
            src_grid->resolution(),
            src_grid->tsdfTruncM());
        }
        for (auto & cand : resolved_candidates) {
          if (cand.submap_id == pb.submap_id && (!cand.field || !cand.field->valid())) {
            cand.field = field;
          }
        }
        res.built_fields.emplace_back(pb.submap_id, std::move(field));
        if (pb.build_intensity_features) {
          auto feats = IntensityLoopIndex::extract(
            pb.submap_id, *src_grid, pb.intensity_loop_cfg);
          if (!feats.keypoints.empty()) {
            res.built_intensity_features.push_back(std::move(feats));
          }
        }
      }
    };
  // Plain cache misses are demand-loaded. A candidate beyond the local
  // evaluation budget may still be needed for the global pass. Freeze and
  // feature extraction jobs must complete even if no search uses the field.
  std::vector<const PendingSubmapBuild *> reloads;
  for (const auto & pb : job.pending_submap_builds) {
    const auto cand = std::find_if(
      resolved_candidates.begin(), resolved_candidates.end(),
      [&](const LoopCandidateSnapshot & c) {return c.submap_id == pb.submap_id;});
    if (cand != resolved_candidates.end() &&
      !pb.compress_on_build && !pb.build_bev_features && !pb.build_intensity_features)
    {
      reloads.push_back(&pb);
    } else {
      build_field(pb);
    }
  }

  // 粗精分离：粗搜（宽窗 Correlative / 全局 B&B）使用空间体素粗点云去近距冗余，
  // 精修（Field-GN）与射线物理校验（beam_physics）保留全量 job.scan 以维持亚像素精度。
  const bool has_coarse_scan = !job.coarse_scan.points.empty();
  const Scan & coarse_scan = has_coarse_scan ? job.coarse_scan : job.scan;

  // 物理退化拦截：仅含平行侧墙的 1D 退化扫描不得建立全秩 2D 闭环边（避免子图截断边界假刚度）
  const double scan_obs_ratio = scanObservabilityRatio(job.scan);
  const bool local_obs_ok = (scan_obs_ratio >= 0.08);
  const bool global_obs_ok = (scan_obs_ratio >= 0.18);

  // Pass 1: 局部宽窗多候选择优（粗搜用 coarse_scan 捕获，命中后在全量 job.scan 上精修）
  std::vector<int> local_evaluated_ids;
  if (local_obs_ok) {
    struct LocalAcceptedHit
    {
      double quality{0.0};
      int submap_id{-1};
      Pose2 delta_in_kf{};
      PoseEdge2D edge{};
      double score{0.0};
      double visibility{0.0};
    };
    const int max_eval = std::max(1, job.max_local_candidates_eval);
    int evaluated = 0;
    std::vector<LocalAcceptedHit> local_hits;
    for (const auto & cand : resolved_candidates) {
      if (evaluated >= max_eval) {
        break;
      }
      if (!cand.local_window_eligible) {
        continue;
      }
      if (!cand.field || !cand.field->valid()) {
        const auto it = std::find_if(
          reloads.begin(), reloads.end(),
          [&](const auto * pb) {return pb->submap_id == cand.submap_id;});
        if (it != reloads.end()) {
          build_field(**it);
          reloads.erase(it);
        }
        if (!cand.field || !cand.field->valid()) {
          continue;
        }
      }
      ++evaluated;
      local_evaluated_ids.push_back(cand.submap_id);
      MatchResult mr;
      if (cand.field->poolLevels() > 1) {
        const double bnb_floor = std::max(0.0, job.min_score * 0.78);
        mr = windowed_correlative_bnb(
          *cand.field, cand.prior_in_sm, coarse_scan, job.match_opt, bnb_floor);
        if (mr.valid) {
          const MatchResult refined = fine_matcher.match(
            *cand.field, mr.pose, job.scan, job.match_opt);
          if (refined.valid) {
            mr = refined;
          }
        }
      } else {
        mr = local_matcher.match(
          *cand.field, cand.prior_in_sm, coarse_scan, job.match_opt);
        if (has_coarse_scan && mr.valid) {
          const MatchResult refined = fine_matcher.match(
            *cand.field, mr.pose, job.scan, job.match_opt);
          if (refined.valid) {
            mr = refined;
          }
        }
      }
      res.found = false;
      if (accept_match(
          cand, mr, job.min_score, job.min_inlier_ratio, job.min_visibility, false))
      {
        LocalAcceptedHit hit;
        hit.quality = res.score + 0.25 * res.visibility;
        hit.submap_id = res.matched_submap_id;
        hit.delta_in_kf = cand.prior_in_sm.inverse() * mr.pose;
        hit.edge = res.edge;
        hit.score = res.score;
        hit.visibility = res.visibility;
        local_hits.push_back(std::move(hit));
      }
      res.found = false;
    }
    if (!local_hits.empty()) {
      std::stable_sort(
        local_hits.begin(), local_hits.end(),
        [](const LocalAcceptedHit & a, const LocalAcceptedHit & b) {
          if (a.quality != b.quality) {
            return a.quality > b.quality;
          }
          return a.score > b.score;
        });
      const auto & best = local_hits.front();
      res.found = true;
      res.used_global_fallback = false;
      res.matched_submap_id = best.submap_id;
      res.edge = best.edge;
      res.score = best.score;
      res.visibility = best.visibility;

      const int max_edges = std::max(1, job.max_loop_edges_per_job);
      if (max_edges > 1 && local_hits.size() > 1u) {
        std::vector<int> used_from_ids;
        used_from_ids.reserve(static_cast<std::size_t>(max_edges));
        used_from_ids.push_back(best.edge.from_id);
        for (std::size_t k = 1u;
          k < local_hits.size() &&
          1 + static_cast<int>(res.extra_edges.size()) < max_edges;
          ++k)
        {
          const auto & cand_hit = local_hits[k];
          if (std::find(used_from_ids.begin(), used_from_ids.end(), cand_hit.edge.from_id) !=
            used_from_ids.end())
          {
            continue;
          }
          const Pose2 diff = best.delta_in_kf.inverse() * cand_hit.delta_in_kf;
          const double tight_lin = std::min(job.pairwise_consistency_lin_m, 0.10);
          const double tight_ang = std::min(job.pairwise_consistency_ang_rad, 0.04);
          if (cand_hit.score + 0.04 >= best.score &&
            diff.trans().norm() <= tight_lin &&
            std::abs(wrap_angle(diff.theta)) <= tight_ang)
          {
            PoseEdge2D ex = cand_hit.edge;
            ex.information *= 0.5;
            res.extra_edges.push_back(std::move(ex));
            used_from_ids.push_back(cand_hit.edge.from_id);
          }
        }
      }
    }
  }

  // 旁路统计：在几何退化门控前记录反射纹理回环初值候选数与被退化门控拦截数
  for (const auto & cand : resolved_candidates) {
    if (cand.has_intensity_pose_hint) {
      ++res.intensity_hints_evaluated;
      if (!global_obs_ok) {
        ++res.intensity_hints_blocked_by_obs;
      }
    }
  }

  if (!res.found && global_obs_ok && job.allow_global_fallback) {
    for (const auto * pb : reloads) {
      build_field(*pb);
    }
  }

  // Pass 1.5a: 反射纹理对应点 RANSAC SE(2) 初值快路径（含竞争峰复核，失败自动回退 B&B）
  if (global_obs_ok && !res.found && job.allow_global_fallback) {
    const auto ti0 = std::chrono::steady_clock::now();
    for (const auto & cand : resolved_candidates) {
      if (!cand.has_intensity_pose_hint || !cand.field || !cand.field->valid()) {
        continue;
      }
      MatchOptions hint_opt = job.match_opt;
      hint_opt.window_lin = std::max(hint_opt.window_lin, 0.85);
      hint_opt.window_ang = std::max(hint_opt.window_ang, 0.30);
      MatchResult mr = local_matcher.match(
        *cand.field, cand.intensity_pose_hint_in_sm, coarse_scan, hint_opt);
      if (has_coarse_scan && mr.valid) {
        const MatchResult refined = fine_matcher.match(
          *cand.field, mr.pose, job.scan, hint_opt);
        if (refined.valid) {
          mr = refined;
        }
      }
      bool competing_clear = true;
      if (mr.valid && cand.has_intensity_competing_hint) {
        MatchResult mr_comp = local_matcher.match(
          *cand.field, cand.intensity_competing_hint_in_sm, coarse_scan, hint_opt);
        if (has_coarse_scan && mr_comp.valid) {
          const MatchResult refined_comp = fine_matcher.match(
            *cand.field, mr_comp.pose, job.scan, hint_opt);
          if (refined_comp.valid) {
            mr_comp = refined_comp;
          }
        }
        if (mr_comp.valid &&
          (mr.score - mr_comp.score) < job.global_min_peak_margin)
        {
          competing_clear = false;
        }
      }
      if (competing_clear && accept_match(
          cand, mr,
          job.global_min_score,
          job.global_min_inlier_ratio,
          job.global_min_visibility,
          true))
      {
        res.used_intensity_pose_hint = true;
        break;
      }
    }
    const auto ti1 = std::chrono::steady_clock::now();
    res.intensity_retrieval_ms +=
      std::chrono::duration<double, std::milli>(ti1 - ti0).count();
  }

  // Pass 1.5b: MapClosures BEV 特征树 + RANSAC 直接 SE(2) 初值快路径（绕开耗时 360° B&B 穷搜）
  if (global_obs_ok && !res.found && job.allow_global_fallback) {
    for (const auto & cand : resolved_candidates) {
      if (!cand.has_bev_pose_hint || !cand.field || !cand.field->valid()) {
        continue;
      }
      MatchOptions hint_opt = job.match_opt;
      hint_opt.window_lin = std::max(hint_opt.window_lin, 1.0);
      hint_opt.window_ang = std::max(hint_opt.window_ang, 0.35);
      MatchResult mr = local_matcher.match(
        *cand.field, cand.bev_pose_hint_in_sm, coarse_scan, hint_opt);
      if (has_coarse_scan && mr.valid) {
        const MatchResult refined = fine_matcher.match(
          *cand.field, mr.pose, job.scan, hint_opt);
        if (refined.valid) {
          mr = refined;
        }
      }
      if (accept_match(
          cand, mr,
          job.global_min_score,
          job.global_min_inlier_ratio,
          job.global_min_visibility,
          true))
      {
        break;
      }
    }
  }

  // Pass 2: 大漂移无先验 B&B 全局重定位兜底
  // 调度策略：待二帧确认优先 + Pass 1 已检近邻去重 + 拓扑分散采样
  if (global_obs_ok && !res.found && job.allow_global_fallback && job.global_max_candidates > 0) {
    auto was_local_eval = [&](int sm_id) {
        return std::find(local_evaluated_ids.begin(), local_evaluated_ids.end(), sm_id) !=
               local_evaluated_ids.end();
      };
    std::vector<std::size_t> tier_confirm;
    std::vector<std::size_t> tier0;
    std::vector<std::size_t> tier1;
    for (std::size_t i = 0; i < resolved_candidates.size(); ++i) {
      const auto & c = resolved_candidates[i];
      if (!c.field || !c.field->valid()) {
        continue;
      }
      if (c.pending_global_confirm) {
        tier_confirm.push_back(i);
      } else if (was_local_eval(c.submap_id) && c.submap_gap < 6) {
        tier1.push_back(i);
      } else {
        tier0.push_back(i);
      }
    }
    auto by_dist = [&](std::size_t a, std::size_t b) {
        return resolved_candidates[a].dist_to_prior < resolved_candidates[b].dist_to_prior;
      };
    std::sort(tier_confirm.begin(), tier_confirm.end(), by_dist);
    std::sort(tier0.begin(), tier0.end(), by_dist);
    std::sort(tier1.begin(), tier1.end(), by_dist);

    const int min_sep = std::max(1, job.global_min_submap_sep);
    std::vector<std::size_t> selected;
    selected.reserve(static_cast<std::size_t>(job.global_max_candidates));
    auto pick_from = [&](const std::vector<std::size_t> & pool, bool enforce_sep) {
        for (std::size_t idx : pool) {
          if (static_cast<int>(selected.size()) >= job.global_max_candidates) {
            break;
          }
          if (std::find(selected.begin(), selected.end(), idx) != selected.end()) {
            continue;
          }
          if (enforce_sep) {
            const int sm_id = resolved_candidates[idx].submap_id;
            bool too_close = false;
            for (std::size_t sidx : selected) {
              if (std::abs(sm_id - resolved_candidates[sidx].submap_id) < min_sep) {
                too_close = true;
                break;
              }
            }
            if (too_close) {
              continue;
            }
          }
          selected.push_back(idx);
        }
      };
    pick_from(tier_confirm, false);
    if (!job.global_confirm_only) {
      // 先保留 1 个最近距离优先名额（保障小/中地图近邻回环不退化）
      if (!tier0.empty() && static_cast<int>(selected.size()) < job.global_max_candidates) {
        const int target_cap = std::min(
          job.global_max_candidates, static_cast<int>(selected.size()) + 1);
        for (std::size_t idx : tier0) {
          if (static_cast<int>(selected.size()) >= target_cap) {
            break;
          }
          if (std::find(selected.begin(), selected.end(), idx) != selected.end()) {
            continue;
          }
          bool too_close = false;
          for (std::size_t sidx : selected) {
            if (std::abs(
                resolved_candidates[idx].submap_id -
                resolved_candidates[sidx].submap_id) < min_sep)
            {
              too_close = true;
              break;
            }
          }
          if (!too_close) {
            selected.push_back(idx);
          }
        }
      }
      // 再为大外环远拓扑分支预留 1 个高置信旋转不变描述子召回名额（突破大漂移先验距离排序瓶颈）
      if (static_cast<int>(selected.size()) < job.global_max_candidates &&
        job.global_min_descriptor_sim > 0.0)
      {
        std::size_t best_desc_idx = resolved_candidates.size();
        double best_desc_sim = job.global_min_descriptor_sim;
        for (std::size_t idx : tier0) {
          const auto & c = resolved_candidates[idx];
          if (c.submap_gap < 10) {
            continue;
          }
          if (std::find(selected.begin(), selected.end(), idx) != selected.end()) {
            continue;
          }
          bool too_close = false;
          for (std::size_t sidx : selected) {
            if (std::abs(c.submap_id - resolved_candidates[sidx].submap_id) < min_sep) {
              too_close = true;
              break;
            }
          }
          if (too_close) {
            continue;
          }
          if (c.descriptor_sim >= best_desc_sim) {
            best_desc_sim = c.descriptor_sim;
            best_desc_idx = idx;
          }
        }
        if (best_desc_idx < resolved_candidates.size()) {
          selected.push_back(best_desc_idx);
        }
      }
      pick_from(tier0, true);
      pick_from(tier0, false);
      pick_from(tier1, true);
      pick_from(tier1, false);
    }

    const int beams_sub = std::max(1, job.global_beams_subsample);
    // 安全下界剪枝：留足主峰门限、对称竞争峰间距与粗细落差裕量，
    // 确保所有可能影响 unique_peak 的竞争次优峰均被保留，同时对无关子图提前早停
    const double safe_score_floor = std::clamp(
      job.global_min_score - job.global_min_peak_margin - 0.22, 0.0, 0.50);
    for (std::size_t idx : selected) {
      const auto & cand = resolved_candidates[idx];
      const double ang_step = compute_adaptive_ang_step(*cand.field, coarse_scan);
      const GlobalResult gr = global_correlative(
        *cand.field, coarse_scan, beams_sub, ang_step, 4,
        job.global_max_time_ms, safe_score_floor);
      if (!gr.valid) {
        continue;
      }

      // 精修 B&B 主峰与全部次优峰，检查对称歧义峰间距（拦截走廊/对称货架 180° 假闭环）
      std::vector<Pose2> seeds;
      seeds.reserve(1 + gr.alternates.size());
      seeds.push_back(gr.pose);
      for (const auto & alt : gr.alternates) {
        seeds.push_back(alt);
      }

      MatchResult best_mr;
      double best_score = -1.0;
      double runner_up_score = -1.0;
      for (const auto & seed : seeds) {
        const MatchResult mr = fine_matcher.match(*cand.field, seed, job.scan, job.match_opt);
        if (!mr.valid) {
          continue;
        }
        if (mr.score > best_score) {
          // 仅把空间上明显分离 (>0.5m 或 >20°) 的次优峰计为对称竞争峰
          if (best_score > 0.0) {
            const double dp = std::hypot(mr.pose.x - best_mr.pose.x, mr.pose.y - best_mr.pose.y);
            const double da = std::abs(wrap_angle(mr.pose.theta - best_mr.pose.theta));
            if (dp > 0.5 || da > 0.35) {
              runner_up_score = std::max(runner_up_score, best_score);
            }
          }
          best_score = mr.score;
          best_mr = mr;
        } else {
          const double dp = std::hypot(mr.pose.x - best_mr.pose.x, mr.pose.y - best_mr.pose.y);
          const double da = std::abs(wrap_angle(mr.pose.theta - best_mr.pose.theta));
          if (dp > 0.5 || da > 0.35) {
            runner_up_score = std::max(runner_up_score, mr.score);
          }
        }
      }

      const bool unique_peak =
        (runner_up_score < 0.0) ||
        ((best_score - runner_up_score) >= job.global_min_peak_margin);
      if (unique_peak && best_score > 0.0) {
        (void)accept_match(
          cand, best_mr,
          job.global_min_score,
          job.global_min_inlier_ratio,
          job.global_min_visibility,
          true);
      }
      if (res.found) {
        break;
      }
    }
  }

  res.local_evaluated_ids = std::move(local_evaluated_ids);
  runAsyncGraphOpt(job, external_graph, &res);

  const auto t1 = std::chrono::steady_clock::now();
  res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  res.cpu_ms = cpu_timer.elapsed_ms();
  return res;
}

void AsyncLoopWorker::enqueue_submap_build(PendingSubmapBuild build_job)
{
  {
    std::lock_guard<std::mutex> lk(mtx_);
    pending_builds_.push_back(std::move(build_job));
    busy_.store(true, std::memory_order_release);
  }
  job_cv_.notify_one();
}

std::uint64_t AsyncLoopWorker::submit(LoopJob job, std::vector<PendingSubmapBuild> freezes)
{
  std::uint64_t id = 0;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (has_pending_) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
    }
    // 无损合并位姿图增量：即使 Latest-Only 覆盖旧闭环检测任务，也不丢失任何历史节点或边增量
    if (job.has_graph_delta) {
      if (job.graph_delta.full_reset) {
        pending_graph_deltas_.clear();
      }
      pending_graph_deltas_.push_back(std::move(job.graph_delta));
      job.has_graph_delta = false;
    }
    id = next_id_++;
    job.request_id = id;
    job.epoch = epoch_;
    // Do not make a loop wait behind the expensive freeze from its own
    // scan. If older builds are queued, retain the normal fair alternation.
    loop_before_builds_ = pending_builds_.empty();
    for (auto & freeze : freezes) {
      pending_builds_.push_back(std::move(freeze));
    }
    pending_job_ = std::move(job);
    has_pending_ = true;
    busy_.store(true, std::memory_order_release);
  }
  job_cv_.notify_one();
  return id;
}

std::vector<LoopWorkerResult> AsyncLoopWorker::drain_results()
{
  std::vector<LoopWorkerResult> out;
  std::lock_guard<std::mutex> lk(mtx_);
  while (!results_.empty()) {
    if (results_.front().epoch == epoch_) {
      out.push_back(std::move(results_.front()));
    }
    results_.pop_front();
  }
  return out;
}

bool AsyncLoopWorker::wait_idle(int timeout_ms)
{
  std::unique_lock<std::mutex> lk(mtx_);
  return idle_cv_.wait_for(
    lk,
    std::chrono::milliseconds(std::max(1, timeout_ms)),
    [&]() {return !has_pending_ && pending_builds_.empty() && !running_;});
}

void AsyncLoopWorker::invalidate()
{
  {
    std::lock_guard<std::mutex> lk(mtx_);
    ++epoch_;
    if (has_pending_) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      has_pending_ = false;
    }
    loop_before_builds_ = false;
    pending_graph_deltas_.clear();
    worker_graph_reset_pending_ = true;
    pending_builds_.clear();
    results_.clear();
    last_cpu_us_.store(0u, std::memory_order_release);
  }
  idle_cv_.notify_all();
}

void AsyncLoopWorker::worker_loop()
{
  apply_thread_isolation();

  auto fine = std::make_shared<FieldGnMatcher>();
  ComposedMatcher local_matcher(std::make_shared<CorrelativeMatcher>(), fine);
  PoseGraph2D worker_graph;
  std::uint64_t worker_graph_epoch = 0;
  bool worker_graph_valid = false;

  bool prefer_loop_next = false;
  while (true) {
    bool do_build = false;
    PendingSubmapBuild build_item;
    std::uint64_t build_epoch = 0;
    LoopJob job;
    std::deque<GraphSyncDelta> graph_deltas;
    bool reset_worker_graph = false;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      job_cv_.wait(lk, [&]() {return stop_ || !pending_builds_.empty() || has_pending_;});
      if (stop_) {
        break;
      }
      if (worker_graph_reset_pending_) {
        reset_worker_graph = true;
        worker_graph_reset_pending_ = false;
      }
      const bool take_loop = has_pending_ &&
        (pending_builds_.empty() || loop_before_builds_ || prefer_loop_next);
      if (!take_loop && !pending_builds_.empty()) {
        build_item = std::move(pending_builds_.front());
        pending_builds_.pop_front();
        build_epoch = epoch_;
        do_build = true;
        prefer_loop_next = true;
      } else {
        job = std::move(pending_job_);
        has_pending_ = false;
        loop_before_builds_ = false;
        graph_deltas.swap(pending_graph_deltas_);
        prefer_loop_next = false;
      }
      running_ = true;
      busy_.store(true, std::memory_order_release);
    }

    if (reset_worker_graph) {
      worker_graph.clear();
      worker_graph_valid = false;
    }
    for (const auto & delta : graph_deltas) {
      const bool same_epoch = worker_graph_valid && delta.graph_epoch == worker_graph_epoch;
      worker_graph_valid = (delta.full_reset || same_epoch) && delta.applyTo(worker_graph);
      if (worker_graph_valid) {
        worker_graph_epoch = delta.graph_epoch;
      } else {
        worker_graph.clear();
      }
    }

    LoopWorkerResult res;
    if (do_build) {
      res.epoch = build_epoch;
      if (build_item.grid && !build_item.grid->empty()) {
        std::shared_ptr<const SubmapGrid> src_grid = build_item.grid;
        if (build_item.compress_on_build) {
          auto comp = build_item.grid->createCompressedCopy();
          BuiltSubmapFreezeData fd;
          fd.submap_id = build_item.submap_id;
          fd.compressed_grid = comp;
          fd.bev_descriptor = comp->computeBevDescriptor(comp->centerWorld());
          fd.has_bev_descriptor = true;
          if (build_item.build_bev_features) {
            fd.bev_keypoints =
              BevFeatureIndex(build_item.bev_cfg).extract(*comp, build_item.submap_id);
          }
          res.built_freezes.push_back(std::move(fd));
          src_grid = std::move(comp);
        }
        auto occ = std::make_shared<OccupancyGrid>(
          (build_item.target_res > 0.0) ?
          src_grid->toOccupancyGridForLoop(build_item.target_res) :
          src_grid->toOccupancyGrid());
        auto field = std::make_shared<MapField>();
        if (field->build(occ, build_item.sigma_m, 65, 25, 5, true, 0u, false)) {
          if (!src_grid->quantizedTsdfData().empty()) {
            field->applySubpixelTsdf(
              src_grid->quantizedTsdfData(),
              src_grid->width(),
              src_grid->height(),
              src_grid->resolution(),
              src_grid->tsdfTruncM());
          }
          res.built_fields.emplace_back(build_item.submap_id, std::move(field));
          if (build_item.build_intensity_features) {
            auto feats = IntensityLoopIndex::extract(
              build_item.submap_id, *src_grid, build_item.intensity_loop_cfg);
            if (!feats.keypoints.empty()) {
              res.built_intensity_features.push_back(std::move(feats));
            }
          }
        }
      }
      completed_.fetch_add(1, std::memory_order_relaxed);
    } else {
      PoseGraph2D * ext_graph =
        (worker_graph_valid && worker_graph.numNodes() >= 2u) ? &worker_graph : nullptr;
      res = evaluateJob(job, local_matcher, *fine, ext_graph);
      last_cpu_us_.store(
        static_cast<std::uint64_t>(std::max(0.0, res.cpu_ms * 1e3)),
        std::memory_order_release);

      completed_.fetch_add(1, std::memory_order_relaxed);
      if (res.found) {
        found_.fetch_add(1, std::memory_order_relaxed);
        if (res.used_global_fallback) {
          global_found_.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }

    bool notify_idle = false;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (res.epoch == epoch_ && (res.found || !res.built_fields.empty() ||
        !res.built_freezes.empty() || !res.built_intensity_features.empty())) {
        if (results_.size() >= cfg_.max_queued_results) {
          results_.pop_front();
        }
        results_.push_back(std::move(res));
      }
      running_ = false;
      if (!has_pending_ && pending_builds_.empty()) {
        busy_.store(false, std::memory_order_release);
        notify_idle = true;
      }
    }
    if (notify_idle) {
      idle_cv_.notify_all();
    }
  }
}

}  // namespace sloc
