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
// 地图场（MapField）：占据栅格 → 带符号距离场(SDF) → 似然场 → 金字塔
//
// 一次预计算，喂饱全部匹配组件：
//   · correlative 粗匹配：似然场查表打分 + max-pool 金字塔加速全局搜索
//   · field-GN(点-线)精修：SDF 双线性插值即残差，梯度即雅可比（无需数据关联）
//   · ICP-P2P：SDF 梯度下降找最近障碍单元（无需 kd-tree）
//   · PF：似然场即观测模型
// ============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "scan_slam/common/se2.hpp"

namespace sloc {

// 1D 精确平方欧氏距离下包络（供 2D EDT 与单元测试调用）
void edt1d(const std::vector<std::int64_t>& f, std::vector<std::int64_t>& out);

// ---------- 占据栅格（统一 ROS 标准左下角原点约定） ----------
struct OccupancyGrid {
  int width{0}, height{0};
  double resolution{0.05};              // m/cell
  double origin_x{0.0}, origin_y{0.0};  // cell (0,0) 左下角世界坐标
  std::vector<int8_t> cells;            // -1 unknown, 0 free, 100 occupied

  bool occupied(int ix, int iy, int occ_thresh = 65) const {
    return cells[static_cast<std::size_t>(iy) * width + ix] > occ_thresh;
  }
  bool inside(int ix, int iy) const {
    return ix >= 0 && iy >= 0 && ix < width && iy < height;
  }
  // 世界 → 栅格整数索引（向下取整，对齐 ROS 胞元矩形 [origin+i·res, origin+(i+1)·res)）
  Eigen::Vector2i worldToGridIndex(double wx, double wy) const {
    return {static_cast<int>(std::floor((wx - origin_x) / resolution)),
            static_cast<int>(std::floor((wy - origin_y) / resolution))};
  }
  // 世界 → 连续格心坐标（用于格心上的双线性插值；格 (i,j) 中心映射到 (i,j)）
  Eigen::Vector2d worldToGridF(double wx, double wy) const {
    return {(wx - origin_x) / resolution - 0.5, (wy - origin_y) / resolution - 0.5};
  }
  // 连续格心坐标 → 世界坐标（格 (i,j) 中心 = origin + (i + 0.5)·res）
  Eigen::Vector2d gridToWorld(double gx, double gy) const {
    return {origin_x + (gx + 0.5) * resolution, origin_y + (gy + 0.5) * resolution};
  }
};

// 地图局部几何先验（MapField::build 时自动在 <20ms 内离线生成，零人工调参）：
//   · localizability  : 结构张量特征值比 κ = λ_min/λ_max ∈ [0,1]（0=走廊/单墙退化，1=满约束）
//   · degenerate_axis : 最小刚度主轴单位向量（如走廊纵向方向）
//   · has_twins       : 是否存在远距离（>=3m）360° 几何轮廓自相似孪生区
//   · twin_positions  : 自相似孪生锚点世界坐标列表（供多假设主动播种防漏峰）
struct LocalMapPrior {
  double localizability{1.0};
  Eigen::Vector2d degenerate_axis{1.0, 0.0};
  bool has_twins{false};
  std::vector<Eigen::Vector2d> twin_positions;
};

// ---------- 带符号距离场 + 似然场 + 金字塔 + 自动地图先验 ----------
class MapField {
 public:
  // sigma_m: 似然场平滑尺度(m)；支持自定义占据/自由阈值、最大金字塔层数与可选跳过逆向 EDT
  static std::size_t estimateMemoryBytes(int width, int height, int max_pool_levels = 8);

  bool build(std::shared_ptr<const OccupancyGrid> grid, double sigma_m = 0.20,
             int occupied_thresh = 65, int free_thresh = 25, int max_pool_levels = 8,
             bool compute_free_edt = true, std::size_t max_memory_mb = 0,
             bool compute_free_ps = true);

  // 便捷重载：复制一份共享所有权，避免调用方局部变量析构导致悬空指针
  bool build(const OccupancyGrid& grid, double sigma_m = 0.20, int occupied_thresh = 65,
             int free_thresh = 25, int max_pool_levels = 8, bool compute_free_edt = true,
             std::size_t max_memory_mb = 0, bool compute_free_ps = true);

  std::size_t residentMemoryBytes() const {
    if (!grid_) {
      return 0u;
    }
    const std::size_t n =
        static_cast<std::size_t>(grid_->width) * static_cast<std::size_t>(grid_->height);
    const std::size_t base = n * (sizeof(float) + sizeof(float) + sizeof(std::int8_t) +
                                  swmax_u8_.size() * sizeof(std::uint8_t));
    return base + free_ps_.size() * sizeof(std::int32_t) +
           free_blk_bits_.size() * sizeof(std::uint64_t);
  }

  bool valid() const {
    return valid_ && grid_ != nullptr;
  }
  const OccupancyGrid& grid() const {
    return *grid_;
  }
  std::shared_ptr<const OccupancyGrid> gridPtr() const {
    return grid_;
  }

  // 用冻结子图保留的 1B 量化连续 TSDF 亚像素精修墙面窄带 SDF（消除二值化 ±半格偏心）
  void applySubpixelTsdf(const std::vector<std::int8_t>& tsdf_i8, int tsdf_w, int tsdf_h,
                         double tsdf_res, double tsdf_trunc_m);

  // SDF(m)：>0 自由空间距墙距离，=0 障碍表面，<0 墙体内部深度/未知区，双线性插值
  // grad: 插值解析梯度（指向 SDF 增大方向，单位 m/m）
  double sdf(double gx, double gy, Eigen::Vector2d* grad = nullptr) const;

  // 整数格 O(1) 精确 SDF 读取（供射线球面跳跃追踪快速步进使用）
  inline float cellSdf(int ix, int iy) const {
    if (!valid_ || !grid_->inside(ix, iy)) {
      return 0.0f;
    }
    const std::size_t idx = static_cast<std::size_t>(iy) * static_cast<std::size_t>(grid_->width) +
                            static_cast<std::size_t>(ix);
    return sdf_cells_[idx];
  }

  // 似然打分：点(栅格系) → [0,1]（build 时未知/灰区已写入 unknown_score_，单次查表）
  inline double likelihood(int ix, int iy) const {
    if (!valid_ || !grid_->inside(ix, iy)) {
      return 0.0;
    }
    const std::size_t idx = static_cast<std::size_t>(iy) * static_cast<std::size_t>(grid_->width) +
                            static_cast<std::size_t>(ix);
    return like_[idx];
  }
  double likelihoodAtF(double gx, double gy) const {
    if (!valid_ || !std::isfinite(gx) || !std::isfinite(gy) || gx < -0.5 || gy < -0.5 ||
        gx >= static_cast<double>(grid_->width) - 0.5 ||
        gy >= static_cast<double>(grid_->height) - 0.5) {
      return 0.0;
    }
    return likelihood(static_cast<int>(std::lround(gx)), static_cast<int>(std::lround(gy)));
  }

  // 面向薄墙背面平滑的观测似然：已知自由/占据格与 likelihoodAtF 一致；
  // 若点落入紧邻已知墙体背面 2 格内（<=min(0.10m, 2*res)）的未知格，
  // 按到最近已知障碍格心的连续欧氏距离计算高斯似然，消除 1 格薄墙背面
  // unknown_score_ 断崖；开放前沿（无近邻墙体）与深穿墙未知区保持 unknown_score_。
  double surfaceLikelihoodAtF(double gx, double gy) const;

  // 梯度下降（自由区）/ 梯度上升（障碍内部）到最近障碍表面单元
  Eigen::Vector2i descendToObstacle(int ix, int iy) const;

  // 滑动窗口最大值栈（Carto PrecomputationGrid 思路）：
  // 仅保留紧凑 uint8 上界金字塔（1 B/格，大地图节省 75% 内存），0 层精确复用 like_。
  int poolLevels() const {
    return static_cast<int>(swmax_u8_.size());
  }
  int poolWidth(int) const {
    return grid_ ? grid_->width : 0;
  }
  int poolHeight(int) const {
    return grid_ ? grid_->height : 0;
  }
  int poolFactor(int level) const {
    if (level < 0 || level >= 31) {
      return 0;
    }
    return static_cast<int>(std::size_t{1} << static_cast<std::size_t>(level));
  }
  double poolScore(int level, int px, int py) const {
    if (!valid_ || level < 0 || level >= static_cast<int>(swmax_u8_.size())) {
      return 0.0;
    }
    const int w = grid_->width, h = grid_->height;
    px = std::min(std::max(px, 0), w - 1);
    py = std::min(std::max(py, 0), h - 1);
    const std::size_t idx =
        static_cast<std::size_t>(py) * static_cast<std::size_t>(w) + static_cast<std::size_t>(px);
    if (level == 0) {
      return like_[idx];
    }
    return static_cast<double>(swmax_u8_[static_cast<std::size_t>(level)][idx]) / 255.0;
  }

  // 零检查只读 uint8 量化金字塔指针（1 B/格，适配 RK3399 L2 缓存与 NEON 批量查表）
  const std::uint8_t* poolDataU8(int level) const {
    if (!valid_ || level < 0 || level >= static_cast<int>(swmax_u8_.size())) {
      return nullptr;
    }
    return swmax_u8_[static_cast<std::size_t>(level)].data();
  }
  const std::uint8_t* likeDataU8() const {
    return poolDataU8(0);
  }
  // 零检查只读 float 似然场 / SDF 指针（与 likelihood / sdf 数值严格一致）
  const float* likeData() const {
    return valid_ ? like_.data() : nullptr;
  }
  const float* sdfData() const {
    return valid_ ? sdf_cells_.data() : nullptr;
  }

  // 预计算可通行空间（0 <= cell <= occupied_thresh）包围盒与 O(1) 块存在性查询
  std::size_t freeCells() const {
    return free_cells_;
  }
  void freeBounds(int& xmin, int& xmax, int& ymin, int& ymax) const {
    xmin = free_xmin_;
    xmax = free_xmax_;
    ymin = free_ymin_;
    ymax = free_ymax_;
  }
  inline bool hasFreeInBlock(int bx, int by, int span) const {
    if (!valid_ || span <= 0 || free_cells_ == 0u) {
      return false;
    }
    if (free_ps_.empty()) {
      const int x1 = bx + span - 1;
      const int y1 = by + span - 1;
      if (x1 < free_xmin_ || bx > free_xmax_ || y1 < free_ymin_ || by > free_ymax_) {
        return false;
      }
      if (free_blk_bits_.empty() || free_blk_w_ <= 0 || free_blk_h_ <= 0) {
        return true;
      }
      const int cx0 = std::max(0, bx);
      const int cy0 = std::max(0, by);
      const int cx1 = std::min(grid_->width - 1, x1);
      const int cy1 = std::min(grid_->height - 1, y1);
      if (cx0 > cx1 || cy0 > cy1) {
        return false;
      }
      const int gx0 = cx0 >> kFreeBlockShift;
      const int gx1 = cx1 >> kFreeBlockShift;
      const int gy0 = cy0 >> kFreeBlockShift;
      const int gy1 = cy1 >> kFreeBlockShift;
      for (int gy = gy0; gy <= gy1; ++gy) {
        const std::size_t row_base =
            static_cast<std::size_t>(gy) * static_cast<std::size_t>(free_blk_w_);
        const std::size_t b0 = row_base + static_cast<std::size_t>(gx0);
        const std::size_t b1 = row_base + static_cast<std::size_t>(gx1);
        std::size_t w0 = b0 >> 6;
        const std::size_t w1 = b1 >> 6;
        const std::uint64_t m0 = (~std::uint64_t{0}) << (b0 & 63u);
        const std::uint64_t m1 = (~std::uint64_t{0}) >> (63u - (b1 & 63u));
        if (w0 == w1) {
          if ((free_blk_bits_[w0] & (m0 & m1)) != 0u) {
            return true;
          }
        } else {
          if ((free_blk_bits_[w0] & m0) != 0u) {
            return true;
          }
          for (++w0; w0 < w1; ++w0) {
            if (free_blk_bits_[w0] != 0u) {
              return true;
            }
          }
          if ((free_blk_bits_[w1] & m1) != 0u) {
            return true;
          }
        }
      }
      return false;
    }
    const int w = grid_->width;
    const int h = grid_->height;
    const int x0 = std::max(0, bx);
    const int y0 = std::max(0, by);
    const int x1 = std::min(w, bx + span);
    const int y1 = std::min(h, by + span);
    if (x0 >= x1 || y0 >= y1) {
      return false;
    }
    const std::size_t stride = static_cast<std::size_t>(w + 1);
    const std::int32_t cnt =
        free_ps_[static_cast<std::size_t>(y1) * stride + static_cast<std::size_t>(x1)] -
        free_ps_[static_cast<std::size_t>(y0) * stride + static_cast<std::size_t>(x1)] -
        free_ps_[static_cast<std::size_t>(y1) * stride + static_cast<std::size_t>(x0)] +
        free_ps_[static_cast<std::size_t>(y0) * stride + static_cast<std::size_t>(x0)];
    return cnt > 0;
  }

  // 预计算地图墙面法向 36-bin 方向直方图（5° 分辨率，[0, pi)，L2 归一化），供全局搜索主导朝向排序
  static constexpr int kWallOriBins = 36;
  const std::array<float, kWallOriBins>& wallOrientationHist() const {
    return wall_ori_hist_;
  }

  // O(1) 查询世界坐标 (wx, wy) 处的地图可定位性、退化主轴与对称孪生区先验
  LocalMapPrior queryPrior(double wx, double wy) const;

  double sigma_m() const {
    return sigma_m_;
  }
  // 地图内容 64 位 FNV-1a 十六进制短指纹（用于换图防错配、断电记忆与黑盒溯源）
  const std::string& map_hash() const {
    return map_hash_;
  }
  double sigma_m_{0.20};
  double unknown_score_{0.10};

 private:
  void buildMapPrior();

  std::shared_ptr<const OccupancyGrid> grid_;
  bool valid_{false};
  int occupied_thresh_{65};
  int free_thresh_{25};
  std::vector<float> sdf_cells_;                     // m，=0 于障碍表面
  std::vector<float> like_;                          // [0,1]
  std::vector<std::vector<std::uint8_t>> swmax_u8_;  // ceil(255*swmax) 紧致上界金字塔
  static constexpr int kFreeBlockShift = 2;  // 4x4 栅格 -> 1 bit（内存仅为 free_ps_ 的 1/512）
  std::vector<std::int32_t> free_ps_;        // (H+1)*(W+1) 可通行栅格 2D 前缀和
  int free_blk_w_{0};
  int free_blk_h_{0};
  std::vector<std::uint64_t> free_blk_bits_;  // compute_free_ps=false 时的 1-bit 粗块空闲掩码
  std::size_t free_cells_{0};
  int free_xmin_{0}, free_xmax_{-1}, free_ymin_{0}, free_ymax_{-1};
  std::array<float, kWallOriBins> wall_ori_hist_{};

  struct PriorCell {
    float kappa{1.0f};
    float deg_x{1.0f};
    float deg_y{0.0f};
    std::vector<Eigen::Vector2f> twins;
  };
  double prior_block_m_{1.0};
  int prior_w_{0};
  int prior_h_{0};
  std::vector<PriorCell> prior_grid_;
  std::string map_hash_;
};

// 构建辅助：从世界系线段栅格化出占据单元（仿真/工具用）
void rasterize_segment(OccupancyGrid& grid, double x0, double y0, double x1, double y1);

}  // namespace sloc
