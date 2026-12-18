# 长走廊退化与对称重定位改进说明（通用泛化 vs 工程优化评估）

本文记录 2026-11-26 基于实车（RK3399，`10.6.128.107`，49m × 28m 办公地图、约 36m 直线走廊）实测暴露的问题、针对性修改以及对改动性质（算法通用泛化提升 vs 场景工程优化）的评估，便于后续跨场景演进。

---

## 一、实测暴露的典型问题

1. **仅靠端点似然场导致 180° 走廊翻转得分虚高（`score ≈ 0.89`）**  
   位于走廊一端反向面对另一端时，左右侧墙依然能给出高端点似然分；少量射向走廊开口外侧（穿透端墙进入 `-1` 未建图灰区）的光束在纯端点似然场下不扣分。
2. **走廊内散落静态残影/桌椅触发物理一致性误杀**  
   初版射线可见性检查把擦过廊内 ~0.25–0.5m 障碍块后继续命中远端地图墙的光束按整段剩余距离计惩罚，导致正常沿走廊行驶（`FieldGnMatcher` 原始 `score = 0.81..0.92`、`inlier = 0.75..0.92`）时终分跌至 `0.10..0.44` 并频繁失锁重搜。
3. **长对称走廊横向/纵向退化耦合与次优局部极小**  
   - 纵向缺乏约束时 `FieldGnMatcher` Hessian 条件数失衡；转向叠加传感器/里程计时延极易误触 `MAHAL_GATE`。  
   - 对称候选与刚被连续否定的失效锚点共存时，自动恢复容易快速抢跑或被旧 `hasAnchor` 拉回错位点；落入 70~80 分次优局部解后缺乏后台逃逸机制；`global_correlative` 默认仅取 `top-12` 易被走廊某 6m 区段相邻重复峰占满。

---

## 二、改动性质评估：通用泛化提升 vs 场景工程优化

总体来看，约 **70% 属于定位算法通用泛化能力的补齐**（修正原有似然场和状态机的理论/逻辑漏洞），约 **30% 属于针对当前长走廊结构、动态杂物特征及嵌入式算力预算的工程调参**。

### 1. 属于“算法通用泛化能力提升”的改动

| 模块 | 改动与符号 | 通用意义 |
|---|---|---|
| 退化感知协方差 | `src/matchers.cpp` 中 `cov_from_hessian` 针对 `Hxy` 高条件数特征分解抬升弱轴方差下界 | 解决所有一维约束退化场景（走廊、单边墙、隧道）过自信与 `MAHAL_GATE` 误拒 |
| 射线可见性一致性 | `include/scan_localizer/matchers.hpp` / `src/matchers.cpp` 新增 `beam_visibility_consistency`；`global_correlative` 在 `level == 0` 跳过 `origin_cell < 0` | 将“端点贴墙”升级为“端点似然 + 射线路经自由/已知空间物理一致性”，任意建图边界与局部地图都能抑制反朝向/区外假峰 |
| 手动/自动恢复隔离与多峰迟滞 | `include/scan_localizer/localizer_core.hpp` / `src/localizer_core.cpp` 中 `request_global(bool manual)`、`hyp_ambiguity_margin`（`0.08`）、`hyp_ambiguous_confirm_frames`（`6`）、连续锚点校验、`last_pose_` 外推 | 区分显式人工重定位与自动异常恢复，避免静止或对称区“2 帧草率跨区跳变” |
| 窗口外健康匹配与失效锚点清理 | `scan_localizer_sdp_bridge/src/bridge.cpp` 中 `WINDOW_OUT` 软计数递增滑窗、`superiorJumpStreak`、`probeSuperiorMode` 与 `rejected >= hardLimit` 清空 `hasAnchor` | 通用修复两类状态机死锁：短时滑移误记失锁，以及跌入次优局部解后无法逃逸或被失效锚点反拉 |

### 2. 属于“针对特殊场景 / 硬件平台的工程优化”的部分

| 位置 | 当前实现 / 参数 | 场景假设与后续注意点 |
|---|---|---|
| `src/matchers.cpp` (`beam_visibility_consistency`) | `eff_unk_depth`（`unk_len >= 2.5m && end_unknown` 或 `>= 4.0m`，`min_unk_beams = max(3, used/50)`）与 `wall_pierce_depth`（`occ_len >= 0.55m`，`min_occ_beams = max(12, used/12)`，`occ_ratio >= 0.12`）分离 | 经验阈值围绕“走廊宽约 2m、偶发 0.5m 桌椅/行人遮挡、反朝向长射线深穿未知区 >10m”权衡；若用于极窄隔间或大面积货架搬空的动态仓库，需下调或外置为参数 |
| `scan_localizer_sdp_bridge/src/bridge.cpp` (`searchGlobal`) | `global_correlative` 粗峰配额 `12 -> 24`，精修去重保留最多 `6` 个空间分离假设（`0.55m / 0.30rad`） | 针对 30m+ 长走廊对称峰密集问题并兼顾 RK3399 `~240–450ms` 耗时上限；面向百米级超大厂房时，固定 `top-24` 仍可能不足，后续应改为按区域分散覆盖的 NMS |
| `scan_localizer_sdp_bridge/src/bridge.cpp` (`AdaptiveMatcher`, `coreConfig`) | `odom_trans_var_per_rad = 1.5e-2`、`odom_rot_var_per_rad = 1.5e-2`、GN 协方差最小下限 `(6.25e-4, 6.25e-4, 4.0e-4)`、`winLin >= 0.25m, winAng >= 0.20rad` | 针对当前底盘 ~10Hz 激光/里程计时序滞后与转向侧偏的标定 |

---

## 三、验证记录

在最终代码修改后完成以下验证：

1. **x86_64 单元测试**：
   - `scan_localizer` 非 ROS 单测（`ctest -R "^(test_se2|test_map_io|test_map_field|test_matchers|test_particle_filter|test_localizer_core|test_sim_world|test_benchmark_regression)$"`）：**8/8 通过**（含 `BeamVisibilityPenalizesOutOfMapAndWallPiercingCorridorFlip`、`AutoGlobalContinuityAndSymmetryAmbiguityGuard`、`CorridorLongitudinalLagRelaxesMahalGate`；`localizer_node_component` 因当前构建容器为 ROS Humble 未编入此轮检查）。
   - `scan_localizer_sdp_bridge`：`bridge` 与 `bridge_reference` **2/2 通过**。
2. **RK3399 目标板（`10.6.128.107`）验证与实车联调**：
   - 板端运行交叉编译产物 `test_bridge`：**25/25** 项匹配与生命周期检查全部通过（`auto recovery ms: cold=82.6286, lost=523.511, spam_req=508.962, occluded=591.754`，`fast rotation: 20/20 fresh matches`）。
   - 更新 `/usr/lib/aarch64-linux-gnu/libscan_localizer_sdp_bridge.so.1` 后实车运行验证：`15:40:03` 触发全局搜索后 `1063ms` 内完成多假设晋升（`GLOBAL->TRACKING score=0.96 inlier=0.95`），随后连续穿越此前易误拒走廊段（`-23.1m -> -13.3m`），连续窗口汇总 `acc=33/33`、`39/40`、`36/36`，均值匹配分 `0.92..0.93`，内点均值 `0.90..0.93`，实时 `/api/core/slam/v1/localization/quality` 为 `93`。

---

## 四、后续可演进方向

- 将 `beam_visibility_consistency` 的未知外溢与障碍穿行比例阈值抽离为可配置参数，方便在极小房间与高动态仓储场景间切换。
- 为 `global_correlative` 增加基于网格分桶的强制空间多样性保留，从算法层解决超大规模对称地图 `top-K` 被单一局域占满的问题。

## RK3588 实录回归

使用独立提供的 `merged.slocraw`、`map.yaml`、`map.pgm`。三个文件应位于同一目录，
SHA-256 清单见 `test/test_rk_relocalization.py`。普通 CI 运行门控单测，
有录包的环境可串行运行以下 1× 测试。重定位约需 19 分钟，建图约需 21 分钟，
建图评估需安装 NumPy 和 SciPy。

```sh
cmake -S . -B build -DSLOC_BUILD_ROS=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rk_relocalization_replay scan_mapper_dataset_eval -j4
export SCAN_SLAM_RK_REPLAY_DIR=/path/to/recording
python3 test/test_rk_relocalization.py -v
python3 test/test_mapper_revisit.py -v
```

交叉编译时可设置 `SCAN_SLAM_RK_REPLAY_BIN` 指向板上可执行文件。也可以分别运行
`rk_relocalization_replay merged.slocraw map.yaml full` 和
`rk_relocalization_replay merged.slocraw map.yaml cold`，将标准输出保存为 CSV。
前者在 6671 帧中每隔 133 帧请求全局定位，共 50 次。后者按固定窗口重建定位器，
分别从零开始。另一个模式 `hard` 从第 3325 帧独立冷启动，连续运行到第 4920 帧，
每隔 133 帧请求一次，共 12 次。在下一帧到达后仍未处理当前帧时直接报错，
避免按最新帧回放时漏帧影响统计。`shifted` 每段重建定位器并把轮速原点移到起点，
用于检查结果对里程计坐标系的依赖。CSV 保留原始轮速坐标供外部评估。
各模式都使用逐帧里程计并独立积分陀螺仪，定位器不使用建图轨迹作为初值。

如需加跑约 58 分钟的扩展组，使用
`SCAN_SLAM_RK_SWEEP=1 python3 test/test_rk_relocalization.py -v`。
扩展组分为 `sweep0` 到 `sweep3` 四批，涵盖标准冷启动的 9 个起点，
全程按两个不同步长取样，重复走廊再加密，共 271 个不重复起点。各窗口可重叠，
不应当作 271 条独立路线。所有跟踪帧都要通过物理与重合轨迹校验。
标准 9 段都必须连续跟踪至少三帧。扩展组至少 163 个窗口须达到同一条件，
取自 #169 在本地 x86 上回放同一份录包且通过校验的稳定恢复数。

- 全局搜索在限时模式下将每个候选的粗搜采样量限制在 256 束以内，前台精配准和物理校验使用原扫描。
- 手动全局请求有里程计时也检查连续性。搜索超时的结果需要后续帧确认。
  有效远距回波充足时，用当前帧及最多四个分离视点复核新位置。
  关闭可见性检查会同时关闭远距校验。相似走廊证据不足时可能保持 GLOBAL 或 LOST。
- 首次恢复要求 TRACKING 且 accepted。迟到按输出晚于下一帧计划到达时间统计。
  未恢复和忙碌请求保留在总数中。用轮速、陀螺仪和建图参考检查反向跳变，
  并检查已恢复后的整段跟踪，避免仅统计第一次锁定。
- 已跟踪且里程计连续的情况下，局部复核要求至少三个运动帧的实测匹配与首帧外推一致。
  冷启动、里程计中断或跳变、累计未验证行程超过 5 m 时停用这条路径。
  遮挡修正仅用于局部观测，不提高全局候选排名，也不用于放宽大幅修正的马氏距离门限。
- `full` 和 `hard` 中的 3990、4123、4256、4389 四个请求均需受理，且各自在下一次请求前
  至少连续三帧成功跟踪。检查所有成功帧与轮速轨迹的偏差和相邻成功帧间的里程计、陀螺仪增量。
  最长空窗从首个未成功跟踪的时间戳算到下次成功或录包结束，跨请求连续统计，需小于 58.55 s。
  困难段 12 次均须稳定恢复，首次恢复耗时按录包时间差加输出延迟、减去请求起始延迟，
  以线性插值统计 P95，要求低于 8.64 s。
- `cold` 中的 9 次冷启动各有 133 帧，均需至少连续三帧成功跟踪。第 3857、3990、4123、
  4389 帧起步的窗口还要与 `full` 有共同跟踪帧，重合帧的偏差不得超过 1 m 和 0.2 rad。
  `shifted` 包含 17 个起点，其中上述四段也必须恢复。其余窗口允许在证据不足时
  保持未定位。两种模式都检查所有与 `full` 重合的跟踪帧、每个锁定帧的轮速偏差以及
  同一窗口内的运动连续性。第 4005 帧起步用于检查沿走廊长轴滑动的风险。
- `aliases` 直接向定位器提供第 3900、4559–4561 帧出现过的反向候选，使用真实扫描、
  相对里程计和正常匹配器，验证单个候选独占搜索结果时也无法锁定。另以第 1335 帧的
  正确候选作对照。可见性检查同时统计穿墙路径长度和被墙遮挡的独立端点数量。
  第 3897 帧起步时，测试分别在第 3900 帧送入已超时和未超时的同一个候选。
  对启用可见性检查、有里程计、无外部锚点的实测扫描（至少 16 点），冷启动时超时的搜索结果须
  重新搜索，避免只在截断后留下的错误位置做局部确认。该保护也覆盖 360 束等点数不足以
  启用多视点搜索的扫描。
  从第 3353、3364 帧起步，另在第 3355、3366、3368 帧注入经过轮速补偿的完整候选集。
  同样条件下，若局部精配准选出的朝向与分支定界搜索主峰相差超过 90°，
  须用新的全局观测确认。歧义池仍保留反向候选参与竞争，运动后按入池时的朝向判断。
- 异步全局搜索启用可见性检查、里程计连续且没有外部锚点时，首次定位可累积最多 20 个视点。
  多视点搜索同时检查端点、射线穿墙、未知区域和竞争位置。两个相距至少 0.9 m 的视点
  搜索结果须与相对运动一致，之后仍需用实时扫描确认。超时的多视点搜索不能参与确认。
  普通搜索和多视点搜索共用后台线程。窗口就绪且仍在移动时，穿插的单帧重试至多使用
  500 ms 的限时预算。停车后恢复原有退避预算。首次定位需要完整搜索时，
  若连续四次超时后预算仍不足 500 ms，异步重试至少给 500 ms。首次搜索、
  已有定位、外部锚点、同步搜索和不限时模式不增加预算。
- 建图的异步回环与子图冻结按同一帧提交。局部匹配按需加载候选场，避免加载未用的全局场。
  在默认离散前端配置下，若回环返回时中间仅有 1–4 帧可靠、尚未写入地图的扫描
  （每帧最多 4096 点），使用原始增量在修正后的子图坐标系重算后验。不会重复积分
  IMU、追加关键帧或等待后台任务。空帧、写图被拒、超出缓存、写入关键帧和图重置都会
  使缓存失效。已发布的历史位姿不会回写，因此不同调度下仍可能有短时偏差。
  测试可在板端另用 `taskset -c 0-3` 与 `taskset -c 4-7` 分别运行，覆盖高低算力调度。
- 建图分别以 1 Hz、4 Hz 发布地图，输入都保持 1×。每轮先独立检查丢帧、回访支持率
  和尾段跳变，再按世界坐标比较两轮结果。双向墙点在 5 cm 内重合的比例均需至少 98%，
  同一时间戳的轨迹位置偏差均方根不得超过 2 cm，峰值不得超过 15 cm，航向峰值不得超过 0.05 rad。
- 该录包的建图参考与最终地图存在局部偏移，位置接近只表示与参考吻合。
  5 米位置检查同时要求与里程计和建图参考冲突。测试阈值仅针对这套数据及
  这块 RK3588S 上的回放条件，不能推算现场绝对误锁率。
