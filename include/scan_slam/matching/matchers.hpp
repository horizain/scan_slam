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
// 扫描匹配器组件族（scan-to-map，已知地图定位）
//
//   CorrelativeMatcher      Olson 窗口穷举（两级分辨率），捕获范围大
//   FieldGnMatcher          SDF 连续场 GN（点-线等价），残差=SDF插值，无数据关联
//   IcpP2pMatcher           经典 ICP：SDF 下降找最近障碍单元 + 解析 SE(2) GN
//   NdtMatcher              2D NDT：占据单元体素高斯，D2P 分数最大化
//   ComposedMatcher         Correlative(捕获) → FieldGn(精修)：两级流水线
//   GlobalCorrelative       金字塔 max-pool 全局搜索（冷启动重定位）
// ============================================================================
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/se2.hpp"

namespace sloc {

struct MatchResult {
  Pose2 pose;
  double score{0.0};  // 归一化平均似然 [0,1]
  Cov3 covariance{Cov3::Identity()};
  double inlier_ratio{0.0};  // SDF<inlier_gate 的点占比
  bool valid{false};
};

struct MatchOptions {
  // correlative
  double window_lin{0.15};  // ± m（跟踪窗口，按 odom 一周期误差给）
  double window_ang{0.10};  // ± rad
  double step_lin{0.03};    // 粗搜步长
  double step_ang{0.02};    // 粗搜角步长
  bool correlative_two_stage{true};  // 仅需要粗捕获再接 GN 精修时可设为 false 跳过细轮 SDF+exp
                                     // 精修通用
  int max_iterations{20};
  double converg_t{1e-4};    // m
  double converg_r{1e-5};    // rad
  double huber_delta{0.10};  // m
  double trim_dist{0.50};    // m：残差截断（动态物体抑制）
                             // NDT
  double ndt_voxel{0.5};     // m
                             // 门限输出
  double inlier_gate{0.10};  // m
  // 静态地图定位默认开启：平滑紧邻薄墙背面的未知格似然断崖；
  // 稀疏建图子图闭环可设为 false 保持严格已知格门控。
  bool smooth_wall_back_unknown{true};
};

class Matcher {
 public:
  virtual ~Matcher() = default;
  virtual MatchResult match(const MapField& field, const Pose2& prior, const Scan& scan,
                            const MatchOptions& opt) const = 0;
};

// ---------- Olson 相关性匹配（窗口穷举，两级） ----------
class CorrelativeMatcher : public Matcher {
 public:
  MatchResult match(const MapField& field, const Pose2& prior, const Scan& scan,
                    const MatchOptions& opt) const override;
};

// ---------- SDF 连续场高斯-牛顿（点-线等价） ----------
class FieldGnMatcher : public Matcher {
 public:
  struct IeskfResult {
    MatchResult match{};
    double gyro_bias_delta{0.0};
    Eigen::Matrix4d posterior_P4{Eigen::Matrix4d::Identity()};
    int iterations{0};
    bool converged{false};
  };

  MatchResult match(const MapField& field, const Pose2& prior, const Scan& scan,
                    const MatchOptions& opt) const override;

  // 2D Wheel-IMU-LiDAR 紧耦合迭代误差状态卡尔曼更新（直接对 MapField SDF 残差迭代）
  IeskfResult matchIeskf(const MapField& field, const Pose2& prior, const Eigen::Matrix4d& P4_prior,
                         const Scan& scan, const MatchOptions& opt,
                         double sdf_obs_var = 0.04) const;
};

// ---------- 经典 ICP（点到点，最近单元对应） ----------
class IcpP2pMatcher : public Matcher {
 public:
  MatchResult match(const MapField& field, const Pose2& prior, const Scan& scan,
                    const MatchOptions& opt) const override;
};

// ---------- 2D NDT（D2P 分数最大化，解析 GN） ----------
class NdtMatcher : public Matcher {
 public:
  // 从占据单元预构建体素高斯；无效地图或非正体素尺寸返回 false
  bool build(const OccupancyGrid& grid, double voxel_m);
  MatchResult match(const MapField& field, const Pose2& prior, const Scan& scan,
                    const MatchOptions& opt) const override;

 private:
  struct Gauss {
    Eigen::Vector2d mu;
    Eigen::Matrix2d cov, cov_inv;
  };
  std::vector<Gauss> gauss_;
  std::vector<int> voxel_gauss_idx_;  // 体素 → gauss_ 索引（-1 空）
  double voxel_m_{0.5};
  int voxel_w_{0};
  int voxel_h_{0};
  double origin_x_{0.0};
  double origin_y_{0.0};
};

// ---------- 组合：粗捕获 + 精修 ----------
class ComposedMatcher : public Matcher {
 public:
  explicit ComposedMatcher(std::shared_ptr<Matcher> coarse, std::shared_ptr<Matcher> fine)
      : coarse_(std::move(coarse)), fine_(std::move(fine)) {}
  MatchResult match(const MapField& field, const Pose2& prior, const Scan& scan,
                    const MatchOptions& opt) const override;

 private:
  std::shared_ptr<Matcher> coarse_, fine_;
};

// ---------- 全局搜索（金字塔 B&B，冷启动）----------
struct GlobalResult {
  Pose2 pose;
  double score{0.0};
  bool valid{false};
  bool timed_out{false};
  std::int64_t expanded_nodes{0};
  std::uint64_t request_id{0};
  // 重定位结果来源标签（atlas_bev | map_bev | bnb | external_hyp），用于冷启动与恢复归因
  std::string source{};
  // 重复结构环境（货架阵列等）会给出多个高分假设：交给后续帧确认
  std::vector<Pose2> alternates;
};
GlobalResult global_correlative(const MapField& field, const Scan& scan, int beams_subsample,
                                double ang_step, int n_hypotheses, double max_time_ms = 0.0,
                                double min_score_floor = 0.0);

// 按扫描有效量程 p90 与似然场平滑尺度 σ 物理推导全局粗搜自适应角步长 ∈ [0.75°, 3.0°]
double compute_adaptive_ang_step(const MapField& field, const Scan& scan);

// 局部窗口分支定界相关性搜索（复用 MapField 滑窗最大值金字塔 + uint8 LUT + 下界剪枝）
MatchResult windowed_correlative_bnb(const MapField& field, const Pose2& prior, const Scan& scan,
                                     const MatchOptions& opt, double min_score_floor = 0.0,
                                     double max_time_ms = 0.0, bool* timed_out_out = nullptr);

// 四态物理波束评估结果（基于精确 SDF 球面跳跃追踪）：
//   1) STATIC_HIT    : 射线经自由空间命中真实墙面
//   2) Z_SHORT       : 自由空间内提前截断的新增动态遮挡（从有效静态内点分母中合理扣除）
//   3) CLUTTER_PASS  : 穿过局部建图残影团块但终点落在后方真实墙面（免除穿墙重罚）
//   4) CONTRADICTION : 穿墙射入未知灰区或悬空外溢（按超额矛盾比例施加指数似然惩罚）
struct BeamPhysicsStats {
  double visibility{1.0};       // 综合可见性似然（wall * frontier）∈ [0.05, 1.0]
  double wall_visibility{1.0};  // 仅含穿墙/穿墙入未知硬矛盾的可见性 ∈ [0.05, 1.0]
  double frontier_visibility{1.0};  // 零穿墙纯前沿外溢的地图覆盖度折扣 ∈ [0.62, 1.0]
  double static_score{0.0};  // 扣除合理 z_short 前景遮挡后的有效静态平均似然 ∈ [0, 1]
  double static_inlier_ratio{0.0};  // 扣除合理 z_short 前景遮挡后的有效静态内点率 ∈ [0, 1]
  double short_ratio{0.0};     // 前景动态遮挡占比 ∈ [0, 1]
  double frontier_ratio{0.0};  // 零穿墙前沿外溢占比 ∈ [0, 1]
  int n_static{0};
  int n_short{0};
  int n_clutter_pass{0};
  int n_contradict{0};
  int n_frontier_unk{0};  // 零穿墙纯自由前沿射出地图外/未建图开口的光束数
};

BeamPhysicsStats evaluate_beam_physics(const MapField& field, const Pose2& pose, const Scan& scan,
                                       double inlier_gate, bool check_occupied = true);

// 光束内部自由空间 / 穿墙 / 未知区一致性因子 ∈ [0.05, 1.0]：
// 用于识别“仅靠侧墙端点得分虚高、但长光束穿墙或射出地图外未知灰区”的反向/错位假峰。
double beam_visibility_consistency(const MapField& field, const Pose2& pose, const Scan& scan,
                                   bool check_occupied = true);

// 工厂：名字 → 匹配器（配置驱动，供 ROS 节点参数选择）
// grid 供 NDT 等需要预构建的匹配器使用；可为 nullptr（此时 "ndt" 返回空）
std::shared_ptr<Matcher> make_matcher(const std::string& name, const OccupancyGrid* grid = nullptr,
                                      double ndt_voxel = 0.5);

// 静态全局地图旋转不变 25 维 BEV 描述子空间索引（加速万平米级冷启动/绑架重定位）
class MapBevIndex {
 public:
  void build(const MapField& field, double anchor_step_m = 2.0);
  // 超时丢弃部分索引，防止缺失的竞争峰被误判为唯一峰。
  bool buildWithin(const MapField& field, double anchor_step_m, double max_time_ms);
  static bool eligible(const Scan& scan, int beams_subsample, int top_k, double max_time_ms);
  static constexpr double kBudgetFraction = 0.30;
  bool empty() const {
    return anchors_.empty();
  }
  std::size_t size() const {
    return anchors_.size();
  }
  std::vector<Vec2> queryTopK(const Scan& scan, int top_k = 6, double min_sep_m = 2.5) const;

 private:
  struct Anchor {
    Vec2 pos;
    std::array<float, 25> desc;
  };
  std::vector<Anchor> anchors_;
};

// BEV Top-K 局部窗口 B&B 快速重定位（未达高置信门槛时无缝回退全图 global_correlative）
GlobalResult global_relocalize_bev_first(const MapField& field, const MapBevIndex& bev_index,
                                         const Scan& scan, int beams_subsample = 3,
                                         double ang_step = 0.05, int n_hypotheses = 8,
                                         double max_time_ms = 0.0, int bev_top_k = 6,
                                         double bev_min_accept_score = 0.68);

}  // namespace sloc
