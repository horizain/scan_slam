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
// AsyncGlobalWorker —— 异步全局重定位隔离工作线程（ROS 无关）
//
// 面向 RK3399 等异构多核边缘端设计：
// - 常驻单工作线程，消除频繁创建/销毁线程的开销；
// - Latest-Only 单槽覆盖队列：重定位耗时期间积压的旧扫描直接丢弃，只处理最新帧；
// - 支持 Linux pthread_setaffinity_np 绑核与 nice 降优先级，避免抢占 TRACKING
//   与底盘控制回路；
// - 透传 max_time_ms 墙钟熔断预算至 global_correlative，锁死 P99 长尾耗时。
// ============================================================================
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "scan_slam/matching/matchers.hpp"

namespace sloc {

class SubmapAtlas;
namespace detail {
struct ColdQuery;
}  // namespace detail

// 使用 SubmapAtlas 的子图级 HBST BEV 索引执行 O(log M) 全局候选召回与物理门控验证
GlobalResult try_atlas_bev_relocalize(const SubmapAtlas& atlas, const MapField& field,
                                      const Scan& scan, double max_time_ms = 80.0, int top_k = 5);

struct GlobalWorkerConfig {
  int beams_subsample{3};
  double ang_step{0.0};  // <=0 表示按有效射程 p90 与 σ 自动推导
  int n_hypotheses{8};
  double max_time_ms{220.0};  // 墙钟熔断预算 (ms)，<=0 表示不限
  bool enable_bev_recall{true};  // 开启旋转不变 BEV 描述子 Top-K 快速召回（未命中无缝回退全图 B&B）
  // 单帧冷启动默认跳过子图 HBST BEV（单帧稀疏特征与多帧子图分布差异大），直走 MapBevIndex
  bool enable_atlas_bev_single_scan{false};
  int bev_top_k{6};
  std::vector<int> cpu_affinity;  // Linux 绑核列表（例如 RK3399 可设 {5} 或 {2, 3}）
  int nice_value{10};  // Linux 调度 nice 降权值（越大优先级越低，0 表示不调整）
  std::string thread_name{"sloc_global"};  // OS 线程名（Linux 最长 15 字符）
};

struct GlobalWorkerResult {
  std::uint64_t request_id{0};
  double stamp_s{0.0};
  double elapsed_ms{0.0};
  double cpu_ms{0.0};
  GlobalResult result{};
  std::shared_ptr<const Scan> cold_view;
  bool cold_lacks_structure{false};
};

class AsyncGlobalWorker {
 public:
  explicit AsyncGlobalWorker(GlobalWorkerConfig cfg = {});
  ~AsyncGlobalWorker();

  AsyncGlobalWorker(const AsyncGlobalWorker&) = delete;
  AsyncGlobalWorker& operator=(const AsyncGlobalWorker&) = delete;

  // 实时线程调用：提交全局重定位请求（若前一待处理槽尚未开始，直接覆盖防积压；
  // max_time_ms_override >= 0 时仅对本次任务覆写墙钟预算，用于超时退避重试）
  // A cold query returns 0 if a previous job or its result still owns the slot.
  std::uint64_t submit(double stamp_s, std::shared_ptr<const MapField> field, Scan scan,
                       double max_time_ms_override = -1.0,
                       std::shared_ptr<const SubmapAtlas> atlas = nullptr,
                       std::shared_ptr<const detail::ColdQuery> cold = nullptr,
                       bool stationary_retry = false);

  // 实时线程调用：非阻塞拉取最新完成的重定位结果（兼容任意类型）
  bool poll_result(GlobalWorkerResult& out);

  // 按任务类型分通道拉取，避免单帧搜索与多视角冷启动互相消费丢结果
  bool poll_normal_result(GlobalWorkerResult& out);
  bool poll_cold_result(GlobalWorkerResult& out);

  // 同步等待下一份结果（供测试或阻塞式恢复调用）
  bool wait_result(GlobalWorkerResult& out, int timeout_ms = 5000);

  // 动态更新参数（下一次搜索生效）
  void update_config(const GlobalWorkerConfig& cfg);

  // 递增代际号并丢弃待执行及已完成但尚未消费的结果（切图/重设位姿/重入 GLOBAL 时防陈旧污染）
  void invalidate();

  bool is_busy() const {
    return busy_.load(std::memory_order_acquire);
  }
  std::uint64_t dropped_count() const {
    return dropped_.load(std::memory_order_acquire);
  }
  std::uint64_t completed_count() const {
    return completed_.load(std::memory_order_acquire);
  }
  double last_cpu_ms() const {
    return static_cast<double>(last_cpu_us_.load(std::memory_order_acquire)) * 1e-3;
  }

 private:
  struct Job {
    std::uint64_t request_id{0};
    std::uint64_t epoch{0};
    double stamp_s{0.0};
    double max_time_ms_override{-1.0};
    std::shared_ptr<const MapField> field;
    std::shared_ptr<const SubmapAtlas> atlas;
    Scan scan;
    std::shared_ptr<const detail::ColdQuery> cold;
    bool stationary_retry{false};
  };

  void apply_thread_isolation();
  void worker_loop();

  std::mutex mtx_;
  std::condition_variable job_cv_;
  std::condition_variable res_cv_;
  GlobalWorkerConfig cfg_;
  bool stop_{false};
  bool isolation_dirty_{false};
  bool bev_cache_dirty_{false};
  bool has_pending_{false};
  bool running_{false};
  Job pending_job_{};
  bool has_normal_result_{false};
  GlobalWorkerResult latest_normal_result_{};
  bool has_cold_result_{false};
  GlobalWorkerResult latest_cold_result_{};
  bool last_result_was_cold_{false};
  std::uint64_t next_id_{1};
  std::uint64_t epoch_{0};
  std::weak_ptr<const MapField> cached_bev_field_;
  MapBevIndex cached_bev_index_{};

  std::atomic<bool> busy_{false};
  std::atomic<std::uint64_t> dropped_{0};
  std::atomic<std::uint64_t> completed_{0};
  std::atomic<std::uint64_t> last_cpu_us_{0};
  std::thread worker_;
};

}  // namespace sloc
