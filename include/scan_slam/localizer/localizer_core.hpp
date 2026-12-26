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
// LocalizerCore —— 定位核心状态机（ROS 无关，可独立单测）
//
//   UNINIT ──initial_pose──► TRACKING ──连续拒绝──► DEGRADED ──连续拒绝──► LOST
//                              ▲  │                    │                     │
//                              └──┼────────────────────┘ 匹配恢复            │
//                                 └─► GLOBAL ◄─────────┴─── request_global() ┘
//                                      (全局搜索 / 多假设验证恢复)
//
// 4 状态各向异性 EKF：[x, y, theta, b_g]^T（在线估计陀螺零偏 b_g），
// 完整 SE(2) 雅可比预测 + Joseph 形式协方差更新 + 4 道门控 +
// 多假设队列 + 滑动窗口主动绑架检测。
// ============================================================================
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "scan_slam/common/intensity_layer.hpp"
#include "scan_slam/common/imu_scale_guard.hpp"
#include "scan_slam/common/loc_state.hpp"
#include "scan_slam/common/se2.hpp"
#include "scan_slam/localizer/submap_atlas.hpp"
#include "scan_slam/matching/matchers.hpp"

namespace sloc
{

using Cov4 = Eigen::Matrix4d;

namespace detail
{
struct ColdStartStep;
}  // namespace detail


struct CoreConfig
{
  // 正交门限（几何 / 硬物理矛盾 / 协方差 / 马氏距离各自独立判门）
  double min_inlier_ratio{0.60};
  double min_score{0.35};
  double min_wall_visibility{0.50};  // 硬物理一致性门限（仅拦截穿墙/穿墙入未知矛盾）
  double mahal_gate{9.0};            // χ²(3) 3σ ≈ 9.35
  double max_cov_eig{1.0};           // 匹配协方差最小特征值上限 (m²)
  // 预测协方差（odom 滑移 + 速度耦合时序抖动物理模型）
  double odom_trans_var_per_m{4e-4};     // (0.02m/m)²
  double odom_trans_var_per_rad{2e-3};   // 原地旋转引起的横向平移过程噪声 (m²/rad)
  double odom_rot_var_per_rad{1e-3};
  double odom_rot_var_per_m{2e-3};
  double sync_jitter_ratio{0.15};        // 传感器-里程计时钟相对抖动比例 σ_t / Δt
  // 预测协方差下限 + 高置信度 kMahal 软门控 + 里程计跳变防护
  double min_pred_trans_var{2.25e-4};    // 预测平移方差下限 (0.015 m)²，防静止坍缩
  double min_pred_rot_var{2.25e-4};      // 预测航向方差下限 (0.015 rad)²
  double max_pred_trans_var{4.0};        // 连续拒帧外推平移方差上界 (m²)，<=0 关闭
  double max_pred_rot_var{1.0};          // 连续拒帧外推航向方差上界 (rad²)，<=0 关闭
  double mahal_soft_min_score{0.85};     // 仅触发 kMahal 时允许软化门控的最低几何得分
  double mahal_soft_min_inlier{0.80};    // 仅触发 kMahal 时允许软化门控的最低内点率
  double mahal_soft_max_cond{25.0};      // 仅非退化匹配（λ_max/λ_min <= 上限）才允许软化
  double odom_jump_max_trans{0.30};      // 单帧里程计位移突变阈值 (m)，<=0 关闭
  double odom_jump_max_rot{0.45};        // 单帧里程计转角突变阈值 (rad)，<=0 关闭
  // IMU 融合（可选）：陀螺积分 Δyaw 替换轮式 Δθ（平移仍取轮式）
  bool use_imu_yaw{false};
  bool enable_imu_scale_guard{true};  // 自动检测 IMU 陀螺尺度失配并熔断回退 Odom
  // 可选已知地图反射纹理切向修正（默认关闭零开销；仅在走廊退化且加载伴随强度层时触发）
  bool use_intensity_frontend{false};
  IntensityFrontendConfig intensity_frontend{};
  double imu_rot_var_per_rad{2e-5};      // MEMS 陀螺短时精度高两个数量级
  // 4D EKF 陀螺零偏估计（状态 [x, y, theta, b_g]^T）
  double gyro_bias_init_var{1e-2};       // 初始零偏方差 (rad/s)²
  double gyro_bias_rw_var_per_s{1e-6};   // 零偏随机游走过程噪声 (rad²/s³)
  double max_gyro_bias{0.5};             // 零偏物理限幅 (rad/s)
  // 无里程计模式（无 /odom 时以恒定平移 + 可选 IMU 航向预测）
  bool allow_odomless{true};
  double odomless_trans_var{0.04};       // 无 odom 每帧平移过程噪声 (m²)
  double odomless_rot_var{0.01};         // 无 odom 且无 IMU 每帧航向过程噪声 (rad²)
  // 状态机
  int degraded_after{5};           // 连续拒绝 N 帧进 DEGRADED
  int lost_after{60};              // 累计连续拒绝达到 N 帧进 LOST（应 >= degraded_after）
  int recover_confirm_frames{1};   // DEGRADED 恢复至 TRACKING 需连续通过帧数（量产建议 2~3）
  int global_timeout_scans{0};     // GLOBAL 无活跃竞争假设且持续未恢复升级 LOST 帧数（<=0 关闭）
  // 修正平滑 / 可选步长限幅
  double slew_alpha{0.7};          // 保留兼容字段（已由各向异性 EKF 取代）
  double max_update_trans{0.0};    // 可选单帧最大平移修正 (m)，<=0 不限幅
  double max_update_rot{0.0};      // 可选单帧最大航向修正 (rad)，<=0 不限幅
  // 运动门控序贯贝叶斯多假设队列（兼容保留历史确认帧参数以适配外部显式覆写）
  double hyp_promote_posterior{0.95};    // 贝叶斯后验晋升置信度门槛 (1 - α)
  int hyp_confirm_frames{2};             // 候选假设最小确认帧数下限
  int hyp_ambiguous_confirm_frames{6};   // 无真实几何扫描时的兼容歧义确认帧数
  double hyp_ambiguity_margin{0.08};     // 初始播种多峰平手判定裕度
  double hyp_min_score{0.70};            // 候选假设得分门槛
  double hyp_min_inlier{0.65};           // 候选假设内点率门槛
  std::size_t max_hypotheses{8};         // 候选假设数量上限
  // 主动绑架检测（滑动窗口低分 / 匹配失效监测）
  int anomaly_window{10};          // 滑动窗口长度（<=0 关闭）
  int anomaly_bad_threshold{8};    // 窗口内异常帧数达到阈值即主动触发 GLOBAL
  double anomaly_low_score{0.25};  // 极低分异常阈值
  int degraded_to_global_frames{10};  // 连续停留在 DEGRADED 无法恢复 TRACKING 时升级 GLOBAL
  int severe_kidnap_frames{5};        // 连续极低分且穿墙硬矛盾（wvis<0.25）达到该帧数立即触发 GLOBAL
  // 自动全局重定位远距离跳变安全保护（防对称走廊误跳）
  double global_jump_min_dist{1.0};       // 远距离跳变判定阈值 (m)
  double global_jump_score_margin{0.10};  // 远距离候选需显著优于当前局部匹配的得分裕度
  // 射线物理可见性一致性校验与自动地图先验/自适应搜窗
  bool use_visibility_check{true};
  bool use_map_prior{true};        // 启用 MapField 离线结构张量退化先验与孪生主动播种
  bool adaptive_window{true};      // 按先验协方差 sqrt(P_pred) 动态缩放局部粗搜窗
  // 2D Wheel-IMU-LiDAR 紧耦合 IESKF 跟踪快路径（平稳帧跳过粗搜，边界帧自动回退粗搜）
  bool enable_ieskf_tracking{false};
  double ieskf_fallback_min_score{0.62};
  double ieskf_fallback_min_inlier{0.58};
  double ieskf_sdf_obs_var{0.04};
  // 终身定位（Lifelong）：在静态先验子图之上叠加轻量滑动局部会话子图，吸收货架/托盘半静态变化
  bool enable_lifelong_session_submap{false};
  int lifelong_submap_max_scans{40};
  double lifelong_keyframe_dist_m{0.25};
  double lifelong_keyframe_ang_rad{0.15};
  double lifelong_fallback_min_score{0.58};
  // 过坡/颠簸超倾角门控与纵向退化诊断阈值
  double max_tilt_rad{0.1745};                 // 约 10°（<=0 关闭）：超限时膨胀观测协方差，信任里程计/IMU
  double longitudinal_degrade_sigma_m{0.35};   // 协方差主轴标准差超限且各向异性比 >4 时标记纵向退化
  // 冷启动对称歧义运动消歧门槛（存在竞争假峰且位移/转角不足时禁止静止误晋升）
  double cold_ambig_min_disp_m{0.80};
  double cold_ambig_min_rot_rad{0.35};
  // 反光柱（强度层）冷启动确定性加分参数
  double reflector_intensity_thresh{180.0};
  double reflector_global_bonus{0.08};
  // 匹配器选项（跟踪窗口基准）
  MatchOptions match_opt{};
};

class LocalizerCore {
public:
  explicit LocalizerCore(CoreConfig cfg = {});

  void set_map(std::shared_ptr<const MapField> field);
  void set_submap_atlas(std::shared_ptr<const SubmapAtlas> atlas);
  // Lifelong 在线热更新：仅切换 atlas_ 与 field_，保留跟踪状态与会话双缓冲
  void hot_swap_lifelong_map(
    std::shared_ptr<const SubmapAtlas> atlas, std::shared_ptr<const MapField> field);
  void set_intensity_layer(std::shared_ptr<const IntensityLayer2D> layer);
  void set_matcher(std::shared_ptr<const Matcher> m);
  void set_initial_pose(const Pose2 & p);
  void set_initial_pose(const Pose2 & p, const Cov3 & cov);
  void set_options(const CoreConfig & cfg);     // 热更新（fine mode 等）

  // 请求进入全局重定位：
  // - 无 map/matcher 或重复请求时返回 false。手动请求可接管一次自动恢复
  // - manual=true 允许跨区重定位；manual=false 为自动异常恢复（启用连续性保护）
  bool request_global(bool manual = true);

  // 全局搜索回调（UNINIT / LOST / GLOBAL 时由外层驱动或启用内置多峰 B&B 搜索）
  using GlobalFn =
    std::function<bool(const Scan &, Pose2 & out, double & score)>;
  using GlobalMultiFn =
    std::function<GlobalResult(const Scan &)>;
  void set_global_fn(GlobalFn fn);
  void set_global_multi_fn(GlobalMultiFn fn);
  // ang_step <= 0.0 表示按扫描量程 p90 与 σ 自动推导物理角步长
  void enable_builtin_global(
    bool enable = true, int beams_subsample = 3,
    double ang_step = 0.0, int n_hypotheses = 8,
    double max_time_ms = 0.0);

  // 多假设候选队列（随 odom/IMU 传播，DEGRADED/LOST/GLOBAL 下多帧验证晋升）
  void add_hypotheses(const std::vector<Pose2> & hyps);
  void clear_hypotheses();
  std::size_t hypothesis_count() const {return hypotheses_.size();}
  std::vector<Pose2> hypothesis_poses() const;

  // odom：odom 系 base 位姿（消息时刻）
  void on_odom(const Pose2 & odom_pose);
  void on_odom_unavailable();

  // IMU：陀螺积分 yaw（任意固定系；首帧双锚定杜绝跳变）
  void on_imu_yaw(double integrated_yaw);
  void on_imu_yaw(double integrated_yaw, double dt);
  // IMU：原始角速度 wz (rad/s) 与步长 dt (s)
  void on_imu_gyro(double wz, double dt);
  void on_imu_tilt(double roll_rad, double pitch_rad);
  // 外部冷启动锚点先验（如充电桩二维码/UWB 工位坐标）：重定位成功后自动清除
  void set_external_anchor(
    const Pose2 & pose, double radius_m = 2.0, double score_bonus = 0.10);
  void clear_external_anchor();

  // 每帧扫描处理；scan 为传感器系（= base 系，安装偏移由外层处理）
  CoreOutput on_scan(const Scan & scan);

  LocState state() const {return state_;}
  bool is_manual_global() const {return manual_global_;}
  Pose2 pose() const {return last_pose_;}
  Cov3 last_cov() const {return P4_.topLeftCorner<3, 3>();}
  double gyro_bias() const {return gyro_bias_;}
  double gyro_bias_var() const {return P4_(3, 3);}
  bool imu_scale_anomaly_detected() const {return imu_scale_guard_.tripped();}
  double last_imu_scale_ratio() const {return imu_scale_guard_.last_scale_ratio();}
  std::uint64_t ieskf_direct_frames() const {return ieskf_direct_frames_;}
  std::uint64_t ieskf_fallback_frames() const {return ieskf_fallback_frames_;}
  std::uint64_t submap_ieskf_frames() const {return submap_ieskf_frames_;}
  std::uint64_t lifelong_session_frames() const {return lifelong_session_frames_;}
  std::shared_ptr<const SubmapGrid> session_submap_snapshot() const;
  // 取出刚满窗轮转且已动态鬼影净化的会话子图补丁（供 Pipeline 在线热更新 Atlas）
  std::shared_ptr<const SubmapGrid> take_completed_session_patch();
  // map→odom TF（供 ROS 层发布；基于上一帧扫描时刻锚定的 odom，不受帧间 odom 抖动影响）
  Pose2 map_to_odom() const;

private:
  struct Hypothesis
  {
    Pose2 pose;
    double log_weight{0.0};
    int confirm_count{0};
    double last_score{0.0};
    double ema_score{0.0};
    int eval_count{0};
    Pose2 seed_pose{};
    Pose2 seed_odom{};
    bool has_seed_odom{false};
    bool seeded_ambiguous{false};
    bool from_global_search{false};
    bool needs_confirmation{false};
    bool opposed_to_global_peak{false};
    std::uint64_t source_request_id{0};
  };

  void compute_motion_delta(
    Pose2 & delta, bool & imu_used, double & dt_imu,
    double * raw_odom_dyaw_out = nullptr, double * raw_imu_dyaw_out = nullptr);
  MatchOptions build_adaptive_match_options(
    bool odom_jump, bool imu_used, double dt_imu,
    double raw_dtrans, double raw_drot, const Cov4 & P4_pred) const;
  struct PredictionStep
  {
    Pose2 delta{};
    Pose2 pred{};
    Cov4 P4_pred{Cov4::Identity()};
    bool imu_used{false};
    double dt_imu{0.0};
    double raw_odom_dyaw{0.0};
    double raw_imu_dyaw{0.0};
    double raw_dtrans{0.0};
    double raw_drot{0.0};
    double prev_theta{0.0};
    bool odom_jump{false};
  };
  PredictionStep predict_pose_and_cov();
  CoreOutput apply_ieskf_posterior(
    const Pose2 & pred, const FieldGnMatcher::IeskfResult & ieskf_res, CoreOutput & out);
  bool apply_ekf_posterior(
    const Pose2 & pred, const Cov4 & P4_pred, const Eigen::Vector3d & innov,
    const Cov3 & R, const Eigen::LDLT<Cov3> & ldlt, bool odom_jump,
    const Scan & active_scan, CoreOutput & out);
  bool try_submap_native_ieskf(
    const Pose2 & pred, const Cov4 & P4_pred, const Scan & scan, const MatchOptions & opt,
    FieldGnMatcher::IeskfResult & out_res, bool & used_session_submap) const;
  bool try_ieskf_fast_path(
    const Pose2 & pred, const Cov4 & P4_pred, const Scan & scan, const MatchOptions & opt,
    FieldGnMatcher::IeskfResult & out_res);
  CoreOutput finalize_rejected_frame(
    const Pose2 & pred, const Cov4 & P4_pred, const Scan & active_scan,
    const Pose2 & delta, bool high_geom_conf, bool gate_mahal,
    const Eigen::Vector3d & innov, double max_local_xy, double max_local_th,
    const Pose2 & mr_pose, CoreOutput & out);
  void update_session_submap(
    const Pose2 & pose, const Scan & scan, bool verified_by_static_map,
    double raw_score, double raw_inlier, double wall_vis, bool odom_jump);
  void check_imu_scale_anomaly(
    double prev_theta, double matched_theta, double raw_imu_dyaw,
    double dt_imu, double raw_odom_dyaw, double inlier_ratio,
    Cov4 & P4_pred, FrameDiagnostics & diag);
  struct GlobalEvalCand
  {
    Pose2 pose;
    double eff_score{0.0};
    double inlier{0.0};
    double wall_visibility{1.0};
    double frontier_visibility{1.0};
    Cov3 cov{Cov3::Identity() * 0.04};
    bool has_cov{false};
    bool from_twin{false};
  };

  std::vector<GlobalEvalCand> evaluate_global_candidates(
    const GlobalResult & gres, const Scan & active_scan) const;
  bool try_guard_global_jump(
    const GlobalEvalCand & best, const Scan & active_scan, bool uncertain, CoreOutput & out);
  void seed_ambiguous_hypotheses(
    const std::vector<GlobalEvalCand> & dedup, const GlobalResult & gres,
    bool needs_confirmation, bool check_heading, CoreOutput & out);
  void commit_global_tracking_lock(
    const Pose2 & pose, const Cov3 & cov, double score, double inlier_ratio,
    const std::vector<Pose2> & backup_hyps, CoreOutput & out);
  void handle_legacy_global_fn(const Scan & active_scan, CoreOutput & out);
  void apply_global_timeout_if_needed(CoreOutput & out);
  bool handle_recovery_scan(const Scan & active_scan, CoreOutput & out);
  bool try_promote_hypotheses(
    const Scan & scan, const Pose2 & motion_delta, CoreOutput & out);
  void propagate_hypotheses(const Pose2 & delta);
  void record_anomaly(bool is_bad);
  int anomaly_count() const;

  CoreConfig cfg_;
  std::shared_ptr<const MapField> field_;
  std::shared_ptr<const SubmapAtlas> atlas_;
  std::shared_ptr<const IntensityLayer2D> intensity_layer_;
  std::shared_ptr<const Matcher> matcher_;
  GlobalFn global_fn_;
  GlobalMultiFn global_multi_fn_;
  bool builtin_global_enabled_{false};
  int builtin_beams_sub_{3};
  double builtin_ang_step_{0.0};
  int builtin_n_hyps_{8};
  double builtin_max_time_ms_{0.0};

  LocState state_{LocState::UNINIT};
  Pose2 last_pose_{};          // map 系
  Cov4 P4_{Cov4::Identity()};  // 4×4 协方差 [x, y, theta, b_g]
  double gyro_bias_{0.0};      // 在线估计陀螺零偏 (rad/s)
  Pose2 last_odom_{};          // 最新 odom 位姿
  Pose2 odom_at_last_scan_{};  // 上一帧扫描时刻锚定的 odom 位姿
  bool has_odom_{false};
  // IMU 状态
  double imu_yaw_{0.0};
  double imu_yaw_at_last_scan_{0.0};
  double imu_dt_accum_{0.0};
  ImuScaleGuard imu_scale_guard_{};
  std::uint64_t ieskf_direct_frames_{0};
  std::uint64_t ieskf_fallback_frames_{0};
  std::uint64_t submap_ieskf_frames_{0};
  std::uint64_t lifelong_session_frames_{0};
  std::shared_ptr<SubmapGrid> session_submap_;
  std::shared_ptr<SubmapGrid> prev_session_submap_;
  std::shared_ptr<const SubmapGrid> completed_session_patch_;
  int degraded_streak_{0};
  int severe_kidnap_streak_{0};
  Pose2 last_session_kf_pose_{};
  bool has_session_kf_{false};
  bool has_imu_{false};
  bool has_imu_tilt_{false};
  double imu_roll_{0.0};
  double imu_pitch_{0.0};
  bool has_external_anchor_{false};
  Pose2 external_anchor_pose_{};
  double external_anchor_radius_m_{2.0};
  double external_anchor_bonus_{0.10};
  bool imu_consumed_{true};    // true=上一帧已消费，新帧需重新积累
  int reject_streak_{0};
  int stable_tracking_streak_{0};
  int global_fail_streak_{0};
  bool first_fix_{false};
  bool manual_global_{false};
  bool has_mahal_soft_cand_{false};
  Pose2 mahal_soft_cand_pose_{};

  struct StillRetry
  {
    GlobalResult search;
    Pose2 winner;
    double stamp;

    bool agrees(const Pose2 & pose) const
    {
      return (pose.trans() - winner.trans()).norm() <= .12 &&
             std::abs(wrap_angle(pose.theta - winner.theta)) <= .05;
    }
  };
  struct LocalRecovery
  {
    Pose2 pose;
    Pose2 odom;
    int count{0};
    int warmup{0};
    bool rejected{false};
    std::optional<StillRetry> still;
  };
  LocalRecovery local_recovery_;
  struct TrackingAnchor
  {
    std::vector<Vec2> points;
    Pose2 pose, odom;
    int frames{-1};
    bool reference_only{false};
    double travel{0.};
  };
  TrackingAnchor tracking_anchor_;
  void reset_local_recovery();
  void remember_tracking_scan(const Scan & scan, const FrameDiagnostics & diag);
  bool retry_tracking(
    const Pose2 & pred, const Cov4 & predicted_cov, const Scan & scan, CoreOutput & out);
  // Distance since observed tracking. Requests must not renew a stale anchor.
  double unverified_travel_m_{-1.0};
  bool try_local_recovery(const Scan & scan, CoreOutput & out);
  bool confirm_recovery(const Pose2 & prior, const Scan & scan, CoreOutput & out);
  friend class LocalizerPipeline;
  using ColdStartFn = std::function<detail::ColdStartStep(
      const Scan &, const Pose2 &, const CoreConfig &)>;
  ColdStartFn cold_start_fn_;

  struct RecoveryView
  {
    Pose2 odom;
    Scan rays;
  };
  std::deque<RecoveryView> recovery_views_;
  void remember_recovery_view(const Scan & scan);
  bool supports_new_basin(
    const Pose2 & pose, const Scan & scan, const Cov3 * lock_cov = nullptr) const;

  std::vector<Hypothesis> hypotheses_;
  std::deque<bool> anomaly_window_;
};

}  // namespace sloc
