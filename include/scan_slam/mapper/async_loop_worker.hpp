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
// AsyncLoopWorker —— 后台异步闭环检测隔离工作线程（零 ROS 依赖）
//
// 面向 RK3399 / RPi4 等边缘平台设计（与 AsyncGlobalWorker 同构）：
//   · 常驻单工作线程，消除频繁建/毁线程开销；
//   · Latest-Only 单槽待处理队列：后端忙碌时覆盖旧请求，不阻塞建图前端；
//   · 两级闭环流水线：优先局部宽窗 ComposedMatcher；若未命中且启用大漂移兜底，
//     自动触发基于滑窗最大值栈的 global_correlative B&B 全局搜索 + Field-GN 精修；
//   · 只消费前端冻结后的不可变子图快照，天然满足 ThreadSanitizer 零数据竞争。
// ============================================================================
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <thread>
#include <vector>

#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/mapper/bev_feature_index.hpp"
#include "scan_slam/mapper/pose_graph_2d.hpp"
#include "scan_slam/mapper/intensity_loop_index.hpp"
#include "scan_slam/mapper/submap_grid.hpp"
#include "scan_slam/matching/matchers.hpp"

namespace sloc
{

struct LoopWorkerConfig
{
  std::vector<int> cpu_affinity;  // Linux 绑核列表（空表示不绑核）
  int nice_value{10};             // Linux 降权 nice 值（0 表示不调整）
  std::size_t max_queued_results{64};
  std::string thread_name{"smap_loop"};  // OS 线程名（Linux 最长 15 字符）
};

struct SubmapMemberKf
{
  int kf_id{0};
  Pose2 pose_in_sm{};
};

struct LoopCandidateSnapshot
{
  int submap_id{0};
  int anchor_kf_id{0};
  Pose2 anchor_pose_at_creation{};
  std::shared_ptr<const std::vector<SubmapMemberKf>> member_kfs;
  Pose2 prior_in_sm{};
  bool local_window_eligible{true};  // true 表示在局部搜索半径内，优先走宽窗路径
  double dist_to_prior{0.0};         // 与当前位姿距离，供 Pass 2 全局 B&B 优先排序
  int submap_gap{0};                 // 当前子图与候选子图的拓扑间隔
  double descriptor_sim{0.0};        // 旋转不变 2D 几何描述子余弦相似度 [0, 1]
  bool pending_global_confirm{false};  // 该子图存在待二帧确认的全局闭环候选
  bool has_bev_pose_hint{false};       // MapClosures BEV 特征树 + RANSAC 直接解出的 SE(2) 初值
  Pose2 bev_pose_hint_in_sm{};
  int bev_inlier_count{0};
  bool has_intensity_pose_hint{false};
  Pose2 intensity_pose_hint_in_sm{};
  bool has_intensity_competing_hint{false};
  Pose2 intensity_competing_hint_in_sm{};
  int intensity_inlier_count{0};
  std::shared_ptr<const MapField> field;
};

struct GraphNodeDelta
{
  Pose2 pose{};
  bool fixed{false};
};

// 同步间隔可跨多个平滑窗口。按旧节点/顺序边合并，只传输最后一次写回。
struct GraphRevisions
{
  std::map<int, Pose2> nodes;
  std::map<std::pair<int, int>, Pose2> sequential;
};

struct GraphSyncDelta
{
  std::uint64_t graph_epoch{0};
  bool full_reset{false};
  std::size_t base_node_count{0};
  std::size_t base_edge_count{0};
  std::vector<GraphNodeDelta> added_nodes;
  std::vector<PoseEdge2D> added_edges;
  GraphRevisions revisions;
  bool applyTo(PoseGraph2D & graph) const;
};

struct PendingSubmapBuild
{
  int submap_id{0};
  double sigma_m{0.20};
  double target_res{0.05};
  std::shared_ptr<const SubmapGrid> grid;
  std::uint64_t grid_generation{1};
  bool compress_on_build{false};
  bool build_bev_features{false};
  BevIndexConfig bev_cfg{};
  bool build_intensity_features{false};
  IntensityLoopConfig intensity_loop_cfg{};
};

struct BuiltSubmapFreezeData
{
  int submap_id{0};
  std::shared_ptr<SubmapGrid> compressed_grid;
  std::array<float, 25> bev_descriptor{};
  bool has_bev_descriptor{false};
  std::vector<BevKeypoint> bev_keypoints;
  std::uint64_t grid_generation{1};
};

struct BuiltSubmapField
{
  int submap_id{0};
  std::shared_ptr<MapField> field;
  std::uint64_t grid_generation{1};
};

struct LoopJob
{
  std::uint64_t request_id{0};
  std::uint64_t epoch{0};
  int kf_id{0};
  Scan scan;
  // 可选空间体素粗搜点云（空则回退 scan）：粗搜去近距冗余，精修与物理校验保留全量 scan
  Scan coarse_scan;
  std::vector<LoopCandidateSnapshot> candidates;
  MatchOptions match_opt{};
  double min_score{0.58};
  double min_inlier_ratio{0.55};
  double min_visibility{0.65};
  double max_cov_eig{0.50};
  double info_scale{0.5};
  int max_local_candidates_eval{6};
  int max_loop_edges_per_job{2};
  double pairwise_consistency_lin_m{0.35};
  double pairwise_consistency_ang_rad{0.15};

  // 大漂移无先验 B&B 全局闭环兜底参数（仅在局部宽窗未命中时触发）
  bool allow_global_fallback{false};
  bool global_confirm_only{false};
  int global_beams_subsample{3};
  double global_max_time_ms{60.0};
  double global_min_score{0.70};
  double global_min_inlier_ratio{0.68};
  double global_min_visibility{0.80};
  double global_min_peak_margin{0.04};
  int global_max_candidates{3};
  int global_min_submap_sep{4};
  double global_min_descriptor_sim{0.92};

  // 后台异步构建冻结子图 MapField 与异步位姿图求解快照（彻底移出前端主线程）
  std::vector<PendingSubmapBuild> pending_submap_builds;
  bool run_async_opt{false};
  int pending_unoptimized_loop_edges{0};
  int async_opt_batch_edges{4};
  double async_opt_immediate_trans_m{0.10};
  double async_opt_immediate_rot_rad{0.026};
  PoseGraph2D graph_snapshot{};
  bool has_graph_delta{false};
  GraphSyncDelta graph_delta{};
  std::vector<int> submap_anchor_kf_ids;
  PoseGraphOptions graph_opt{};
};

struct LoopWorkerResult
{
  std::uint64_t request_id{0};
  std::uint64_t epoch{0};
  int kf_id{0};
  bool found{false};
  bool used_global_fallback{false};
  int matched_submap_id{-1};
  PoseEdge2D edge{};
  std::vector<PoseEdge2D> extra_edges;
  double score{0.0};
  double visibility{0.0};
  double elapsed_ms{0.0};
  double cpu_ms{0.0};
  std::vector<Pose2> optimized_poses;
  std::vector<GncRejectedEdge> gnc_rejected_details;
  bool deferred_opt{false};
  std::vector<BuiltSubmapField> built_fields;
  std::vector<BuiltSubmapFreezeData> built_freezes;
  std::vector<IntensitySubmapFeatures> built_intensity_features;
  int intensity_hints_evaluated{0};
  int intensity_hints_blocked_by_obs{0};
  bool used_intensity_pose_hint{false};
  double intensity_retrieval_ms{0.0};
  // Refresh only fields the worker actually evaluated, in evaluation order.
  std::vector<int> local_evaluated_ids;
};

class AsyncLoopWorker
{
public:
  explicit AsyncLoopWorker(LoopWorkerConfig cfg = {});
  ~AsyncLoopWorker();

  AsyncLoopWorker(const AsyncLoopWorker &) = delete;
  AsyncLoopWorker & operator=(const AsyncLoopWorker &) = delete;

  // 统一闭环评估内核（供后台线程与同步 MapperCore 共用，保证双路径语义一致）
  static LoopWorkerResult evaluateJob(
    const LoopJob & job,
    const Matcher & local_matcher,
    const Matcher & fine_matcher,
    PoseGraph2D * external_graph = nullptr);

  // 前端线程提交异步闭环检测任务（Latest-Only 单槽覆盖）
  // A freeze from the same scan runs after the loop. Its FIFO lifetime is
  // independent of the latest-only loop slot.
  std::uint64_t submit(LoopJob job, std::vector<PendingSubmapBuild> freezes = {});

  // 前端线程提交冻结子图异步 MapField 构建任务（FIFO 队列，不因闭环 Latest-Only 覆盖丢弃）
  void enqueue_submap_build(PendingSubmapBuild build_job);

  // 前端线程非阻塞拉取全部已完成闭环结果（自动过滤陈旧 epoch）
  std::vector<LoopWorkerResult> drain_results();

  // 阻塞等待后台线程空闲（待处理槽为空且无正在执行任务），用于收尾保存地图与测试
  bool wait_idle(int timeout_ms = 5000);

  // 递增代际号并丢弃待执行与未消费结果（reset 时调用）
  void invalidate();

  bool is_busy() const {return busy_.load(std::memory_order_acquire);}
  std::uint64_t dropped_count() const {return dropped_.load(std::memory_order_acquire);}
  std::uint64_t completed_count() const {return completed_.load(std::memory_order_acquire);}
  std::uint64_t found_count() const {return found_.load(std::memory_order_acquire);}
  std::uint64_t global_found_count() const
  {
    return global_found_.load(std::memory_order_acquire);
  }
  double last_cpu_ms() const
  {
    return static_cast<double>(last_cpu_us_.load(std::memory_order_acquire)) * 1e-3;
  }

private:
  void apply_thread_isolation();
  void worker_loop();
  static Eigen::Matrix3d covarianceToInfo(const Cov3 & cov, double scale);
  static bool isWellConditionedCov(const Cov3 & cov, double max_eig);

  std::mutex mtx_;
  std::condition_variable job_cv_;
  std::condition_variable idle_cv_;

  LoopWorkerConfig cfg_{};
  bool stop_{false};
  bool has_pending_{false};
  bool loop_before_builds_{false};
  bool running_{false};
  LoopJob pending_job_{};
  std::deque<GraphSyncDelta> pending_graph_deltas_;
  bool worker_graph_reset_pending_{false};
  std::deque<PendingSubmapBuild> pending_builds_;
  std::deque<LoopWorkerResult> results_;
  std::uint64_t next_id_{1};
  std::uint64_t epoch_{0};

  std::atomic<bool> busy_{false};
  std::atomic<std::uint64_t> dropped_{0};
  std::atomic<std::uint64_t> completed_{0};
  std::atomic<std::uint64_t> found_{0};
  std::atomic<std::uint64_t> global_found_{0};
  std::atomic<std::uint64_t> last_cpu_us_{0};
  std::thread worker_;
};

}  // namespace sloc
