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
// SubmapGrid —— 动态 Log-Odds 概率子图（零 ROS 依赖）
//
// 面向 2D 激光 SLAM 建图前端：
//   · Bresenham 射线追踪增量更新（Hit 增占据、Miss 擦除动态障碍）；
//   · 按需动态扩容，保证建图轨迹不越界；
//   · 双线性概率插值与解析梯度，直接支撑 Scan-to-Submap 粗搜 + GN 精修；
//   · 子图冻结后一键导出标准 OccupancyGrid 与 sloc::MapField（供 B&B 闭环搜索）。
// ============================================================================
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "scan_slam/common/intensity_layer.hpp"
#include "scan_slam/common/map_field.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/map/sparse_tsdf_2d.hpp"
#include "scan_slam/matching/matchers.hpp"

namespace sloc
{

struct SubmapConfig
{
  double resolution{0.05};        // 栅格分辨率 (m/cell)
  double hit_prob{0.65};          // 激光命中占据更新概率
  double miss_prob{0.40};         // 激光穿过空闲更新概率
  double min_prob{0.10};          // 概率下界（防过度自信）
  double max_prob{0.92};          // 概率上界
  double occ_thresh{0.55};        // 导出占据阈值
  double free_thresh{0.45};       // 导出空闲阈值
  int padding_cells{32};          // 扩容单侧预留边距 (cells)
  double max_ray_range{25.0};      // 障碍物命中参与建图的最大激光距离 (m)
  double max_free_ray_range{0.0};  // 自由空间涂白截断距离 (m)，<=0 随 max_ray_range
  int min_occ_hits{1};             // 导出占据格最少命中帧数（全图重投影自动设 2）
  bool dedup_log_odds_per_scan{false};  // 单帧 log-odds 按格去重（全图重投影开启）
  double tsdf_trunc_m{0.15};      // 2D 连续 TSDF 截断带宽 (m)，解耦分辨率与捕获盆
  bool use_tsdf_matching{true};   // 活跃子图前端配准是否启用连续 TSDF 亚栅格精修
  bool use_intensity_layer{false};  // 是否按需构建轻量 2D 反射强度层（默认关闭零开销）
  // 高动态场景建图去鬼影（基于多帧自由空间穿透与命中/穿透一致性）
  bool enable_dynamic_filter{true};       // 默认开启：抑制并净化移动行人/叉车鬼影
  int dynamic_free_miss_min{4};           // 已确认空闲栅格最少穿透次数（在线抑制动态命中）
  int dynamic_carve_miss_min{5};          // 冻结/导出净化鬼影所需最少穿透次数
  double dynamic_min_static_ratio{0.25};  // 静态障碍最低命中占比 hit/(hit+miss)
  double dynamic_hit_weight{0.20};        // 落入已确认空闲区的疑似动态点命中降权系数
  int dynamic_recover_hit_streak{4};      // 连续命中帧数达到该阈值即解除动态抑制并保护为静态墙
};

// Lifelong 增量回写保护参数：硬墙体防擦除 + 单子图改写占比漂移熔断
struct LifelongMergeOptions
{
  double static_wall_protect_prob{0.85};
  double static_wall_max_drop{0.08};
  double max_changed_ratio{0.35};
  std::size_t min_overlap_cells_for_guard{20u};
  double significant_prob_delta{0.20};
};

class SubmapGrid
{
public:
  explicit SubmapGrid(
    int id,
    const Pose2 & anchor_pose,
    const SubmapConfig & cfg = {});

  // 从 .ssmap 持久化压缩数据直接恢复已冻结子图（零拷贝 1B/格量化概率表）
  static std::shared_ptr<SubmapGrid> fromCompressed(
    int id,
    const Pose2 & anchor_pose,
    const SubmapConfig & cfg,
    int width,
    int height,
    double origin_x,
    double origin_y,
    int num_inserts,
    std::vector<std::uint8_t> prob_u8,
    std::vector<std::int8_t> tsdf_i8 = {},
    float tsdf_trunc_m = 0.15f);

  int id() const {return id_;}
  const Pose2 & anchorPose() const {return anchor_pose_;}
  int numInserts() const {return num_inserts_;}
  std::uint64_t dynamicPointsFiltered() const {return dynamic_points_filtered_;}
  bool empty() const {return width_ == 0 || height_ == 0;}
  int width() const {return width_;}
  int height() const {return height_;}
  double resolution() const {return cfg_.resolution;}
  double originX() const {return origin_x_;}
  double originY() const {return origin_y_;}

  // 按已知世界系包围盒一次性预分配栅格，避免终态全图重投影触发多次 2x swap 扩容峰值
  void reserveBounds(double min_wx, double min_wy, double max_wx, double max_wy);

  // 以世界系位姿将一帧激光插入子图（Bresenham 射线 Hit/Miss 更新）
  void insertScan(const Pose2 & pose_in_world, const Scan & scan);

  // 查询整数格占据概率（未观测返回 0.5）
  double probabilityAtCell(int ix, int iy) const;

  // 直接读取原始 1B/格量化概率缓存（0..254；255 表示未观测），供子图级拼图高速查表
  const std::vector<std::uint8_t> & quantizedProbData() const {return prob_u8_;}

  // 读取冻结后保留的 1B/格量化连续 TSDF（-128 未观测，[-127, 127] 映射 [-tau, +tau]）
  const std::vector<std::int8_t> & quantizedTsdfData() const {return tsdf_i8_;}
  double tsdfTruncM() const {return static_cast<double>(tsdf_trunc_);}
  bool hasActiveTsdf() const {return !sparse_tsdf_.empty();}
  std::size_t activeTsdfMemoryBytes() const {return sparse_tsdf_.memoryBytes();}
  std::size_t activeTsdfChunks() const {return sparse_tsdf_.numAllocatedChunks();}
  const IntensityLayer2D & intensityLayer() const {return intensity_layer_;}
  IntensityRefineResult refineTangentialWithIntensity(
    const Pose2 & pose_in_world,
    const Scan & scan,
    const Eigen::Vector2d & tangent_dir,
    const IntensityFrontendConfig & cfg = {}) const
  {
    return intensity_layer_.refineAlongDirection(pose_in_world, scan, tangent_dir, cfg);
  }

  // 查询世界系坐标 (wx, wy) 处的双线性插值占据概率与可选解析梯度 ∂P/∂(wx, wy)
  double probabilityAtWorld(
    double wx, double wy, Eigen::Vector2d * grad = nullptr) const;

  // 查询世界系坐标 (wx, wy) 处的连续 2D TSDF 有符号距离 (m) 与解析梯度（有效返回 true）
  bool tsdfAtWorld(
    double wx, double wy, double & dist_m, Eigen::Vector2d * grad = nullptr) const;

  // 计算扫描端点落在已观测栅格（prob_u8 != 255）内的比例 [0, 1]
  double computeKnownOverlapRatio(const Pose2 & pose_in_world, const Scan & scan) const;

  // 两级 Scan-to-Submap 配准：粗窗 Correlative 捕获 → 概率场 Gauss-Newton 精修
  MatchResult matchScan(
    const Pose2 & prior, const Scan & scan, const MatchOptions & opt) const;

  // 2D Wheel-IMU-LiDAR 紧耦合迭代误差状态卡尔曼更新（IESKF，直接对 TSDF 残差迭代）
  struct IeskfMatchResult
  {
    MatchResult match{};
    double gyro_bias_delta{0.0};
    Eigen::Matrix4d posterior_P4{Eigen::Matrix4d::Identity()};
    int iterations{0};
    bool converged{false};
  };

  IeskfMatchResult matchScanIeskf(
    const Pose2 & prior_in_sm,
    const Eigen::Matrix4d & P4_prior_sm,
    const Scan & scan,
    const MatchOptions & opt,
    double tsdf_obs_var = 0.08) const;

  // 计算指定子图系位姿处的连续 TSDF 残差正规方程 (H, b) 与 Huber 鲁棒代价（含 1D 走廊退化子空间平滑衰减）
  struct TsdfNormalEquations
  {
    Eigen::Matrix3d H{Eigen::Matrix3d::Zero()};
    Eigen::Vector3d b{Eigen::Vector3d::Zero()};
    double cost{0.0};
    int used_points{0};
    bool degenerate{false};
  };

  TsdfNormalEquations evaluateTsdfNormalEquations(
    const Pose2 & pose_in_sm,
    const Scan & scan,
    double huber_delta = 0.10,
    int point_subsample = 1,
    bool apply_degeneracy_guard = true) const;

  // 计算已观测区域的几何中心（世界系），供闭环空间近邻筛选
  Vec2 centerWorld() const;

  // 提取以 center_world 为原点的 25 维旋转不变 360° 局部地图 BEV 几何描述子
  // （16 径向占据密度环 + 9 阶极坐标 DFT 幅值谱，克服单帧 180° 激光逆向重访视角盲区）
  std::array<float, 25> computeBevDescriptor(const Vec2 & center_world) const;

  // 导出 ROS 标准左下角原点 OccupancyGrid（-1 未知 / 0 空闲 / 100 占据）
  OccupancyGrid toOccupancyGrid() const;

  // 导出降采样至 target_res 的闭环专用 OccupancyGrid（将 2.5cm 建图与 5cm 闭环场解耦）
  OccupancyGrid toOccupancyGridForLoop(double target_res) const;

  // 冻结压缩：释放 float log_odds_ 与 observed_，仅保留 1 B/格量化概率表（内存降 83%）
  void compressOnFreeze();

  // 无副作用后台压缩拷贝：只读消费当前活跃栅格并生成等价已冻结压缩副本（零数据竞争）
  std::shared_ptr<SubmapGrid> createCompressedCopy() const;

  using LifelongMergeOptions = sloc::LifelongMergeOptions;

  // Lifelong 闭环增量融合：将世界系局部会话子图（含变化障碍/扫空）融合进当前先验子图并输出新压缩副本
  std::shared_ptr<SubmapGrid> mergeWorldGridAndCompress(
    const Pose2 & sm_to_world,
    const SubmapGrid & world_grid,
    double blend_alpha = 0.65,
    bool * changed_out = nullptr,
    const LifelongMergeOptions & opt = LifelongMergeOptions{},
    bool * guard_tripped_out = nullptr) const;

  // 冻结子图并构建完整 MapField（target_res <= 0 时沿用建图分辨率）
  std::shared_ptr<MapField> freezeToMapField(
    double sigma_m = 0.20, double target_res = 0.0);
  bool finished() const {return finished_;}
  std::shared_ptr<MapField> cachedMapField() const {return frozen_field_;}
  // 释放子图内部强引用的 MapField 缓存，配合 MapperCore LRU 驱逐真正回收内存
  void releaseCachedMapField() {frozen_field_.reset();}

private:
  static float probToLogOdds(double p);
  static double logOddsToProb(float l);

  void ensureBounds(double min_wx, double min_wy, double max_wx, double max_wy);
  void updateCell(
    int ix, int iy, float delta_l, bool count_obs = true, std::uint16_t scan_stamp = 0u);
  bool isDynamicGhostCell(std::size_t idx) const;
  void updateTsdfCell(int ix, int iy, float sd_m, float weight);
  void traceRay(int x0, int y0, int x1, int y1, std::uint16_t scan_stamp = 0u);
  void updateRayTsdf(double ox, double oy, double hx, double hy);

  int id_{0};
  Pose2 anchor_pose_{};
  SubmapConfig cfg_{};
  float l_hit_{0.0f};
  float l_miss_{0.0f};
  float l_min_{0.0f};
  float l_max_{0.0f};
  float tsdf_trunc_{0.15f};

  int width_{0};
  int height_{0};
  int origin_gx_{0};
  int origin_gy_{0};
  double origin_x_{0.0};
  double origin_y_{0.0};
  std::vector<float> log_odds_;
  std::vector<std::uint8_t> prob_u8_;  // 量化概率缓存 [0..254]（255 表示未观测，冻结后唯一保留）
  std::vector<std::uint8_t> observed_;
  std::vector<std::uint8_t> hit_count_;        // 活跃期单格命中计数（按帧去重，冻结后释放）
  std::vector<std::uint8_t> miss_count_;       // 活跃期单格自由空间穿透计数（按帧去重，冻结后释放）
  std::vector<std::uint8_t> hit_streak_;       // 活跃期连续命中帧计数（用于恢复真实墙体，冻结后释放）
  std::vector<std::uint16_t> hit_scan_stamp_;  // 活跃期帧内命中去重邮戳（冻结后释放）
  std::vector<std::uint16_t> miss_scan_stamp_;  // 活跃期帧内穿透去重邮戳（冻结后释放）
  SparseTsdf2D sparse_tsdf_;           // 活跃期稀疏 8x8 哈希块双层 TSDF（冻结后清空释放）
  std::vector<std::int8_t> tsdf_i8_;   // 冻结后保留的 1B/格量化 TSDF（供后端 MapField 亚像素精修）
  bool compressed_{false};
  int num_inserts_{0};
  std::uint64_t dynamic_points_filtered_{0};

  bool finished_{false};
  std::shared_ptr<MapField> frozen_field_;
  IntensityLayer2D intensity_layer_;
};

}  // namespace sloc
