# scan_slam 架构与长期维护指南

本文档面向长期维护者，聚焦**模块依赖边界、多线程锁序约定、二进制格式兼容规范**与 **CI 质量门禁**。日常部署、调参与现场运维请参见：
- 根目录 [README.md](../README.md)
- [CLI / TUI 现场运维与控制手册](cli_tui_guide.md)
- [分层配置、Launch 启动与嵌入式部署指南](configuration_and_deployment.md)
- [离线诊断、标定与 1:1 复现工具链指南](tools_and_diagnostics.md)

![scan_slam 系统分层架构与运维观测闭环](images/system_architecture.png)

---

## 1. 分层依赖边界（严禁反向依赖）

核心算法库 `scan_slam_core` 严格保持 **零 ROS 2 依赖**（`-DSLOC_BUILD_ROS=OFF` 可独立编译与单测），依赖方向严格单向：

```text
common/  (SE2, MapField, ScanFilter, ImuScaleGuard, FaultEvent, ControlIPC,
          SLOCRAW1, SysProcSnapshot, LocState, OnlineCalibMonitor, BlackboxRecorder)
   ▲
   ├── governor/   (ResourceGovernor, ProcMonitor, PolicyEngine, CgroupController, PipelineOpsHelper)
   ├── matching/   (Correlative / CSM / G2O-GN / ParticleFilter / GlobalSearch)
   │      ▲
   │      └── map/ (共享地图数据与 .ssmap 持久化契约: SubmapGrid, BevFeatureIndex,
   │                GlobalMapStitcher, SsmapSessionCommit)
   │               ▲
   │               ├── localizer/ (SubmapAtlas -> LocalizerCore -> LocalizerPipeline)
   │               └── mapper/    (PoseGraph2D -> MapperCore -> MapperPipeline)
   │                                                      ▲
   └──────────────────────────────────────────────────────┴── ros/ (LocalizerNode, MapperNode)
```

### 编译单元拆分规范
- 单文件尽量控制在 **~1,000 行以内**，单函数非注释行数严格 **< 500 行**（`ament_cpplint` 硬上限）。
- `MapperCore` 已按职责拆分为 3 个编译单元：`mapper_core.cpp`（前端配准与子图）、`mapper_core_loop.cpp`（闭环、空间哈希与 LRU）、`mapper_core_map.cpp`（全局拼接、重投影、对齐与导出）；`LocalizerNode` 参数声明与热更新隔离在 `localizer_node_params.cpp`。

---

## 2. 多线程锁层级约定（防死锁铁律）

任何新增代码若需同时持有两把及以上互斥锁，**必须严格遵守以下全序层级**，禁止反向加锁：

| 模块 | 严格锁序（由外到内） | 职责边界 |
| :--- | :--- | :--- |
| `LocalizerPipeline` | `state_mtx_` → `sensor_mtx_` | `state_mtx_` 保护核心位姿/配置；`sensor_mtx_` 仅短暂保护 odom/IMU 同步缓冲，高频传感器回调绝不持 `state_mtx_`。 |
| `MapperPipeline` | `state_mtx_` → `sensor_mtx_` | 同上；`map_cache_mtx_` 与 `fault_mtx_` 均为叶节点锁（持锁期间禁止再申请其它锁）。 |
| `LocalizerNode` | `state_mtx_` → `sensor_mtx_` | 高频 `onOdom`/`onImu` 仅短暂持 `sensor_mtx_` 获取 pipeline 句柄，不阻塞于 `onScan`。 |
| `MapperNode` | `pipeline_mtx_` / `tf_cache_mtx_` / `secondary_scans_mtx_` | 三者均为独立短临界区叶锁，禁止嵌套持有。 |
| `BlackboxRecorder` | `ring_mtx_` / `job_mtx_` | 环形缓冲写入仅持 `ring_mtx_`；后台落盘任务队列仅持 `job_mtx_`，两锁不嵌套。 |

---

## 3. 二进制格式向后兼容约定

所有持久化二进制文件均以固定魔数与版本号开头，变更字段时必须遵循：

| 格式 | 魔数 / 扩展名 | 用途 | 兼容规范 |
| :--- | :--- | :--- | :--- |
| 无损录制流 | `SLOCRAW1` (`.slocraw` / `.slocds`) | 原始传感器 + 算法结果 + 故障 + 整机健康流（逐帧 IEEE CRC32） | 仅允许以新帧类型 Tag 追加扩展；不得修改已有 Tag 的字段布局；遇断电残帧必须容错截断（`truncated_tail=true`）。 |
| 黑匣子事故包 | `SLOCBB03` (`.slocbb`) | 自描述异常前/后窗事故包（含地图指纹、外部进程 Top-N、尾部 CRC32） | 若需破坏性字段变更，必须递增魔数版本号（如 `SLOCBB04`）并在 `tools/inspect_blackbox.py` 保留旧版只读兼容。 |
| 建图会话 | `.ssmap` | 关键帧、冻结子图与位姿图二进制持久化 | 头部携带格式版本；结构变化时递增版本号并显式拒绝不兼容旧版本，禁止静默错读。 |

---

## 4. 参数管理与 CI 质量门禁

仓库当前运行 **7 路 GitHub Actions CI**：

1. **Lint (Fast)**：`bash ./tools/check_lint.sh`（CJK 显示宽 ≤ 120、Python ≤ 99、函数体 ≤ 500 行、Copyright 头与语法）。
2. **Core Unit Tests & Blackbox Tool**：`-DSCAN_SLAM_WERROR=ON` 零告警编译 + 全部核心 GTest + Python 工具链单测 + **`test/test_config_consistency.py`**（YAML ↔ C++ `declare_parameter` 双向校验）+ **`test/test_architecture_deps.py`**（模块单向依赖守卫）。
3. **Core Unit Tests (ASan + UBSan)**：全量地址与未定义行为消毒 + 内存泄漏检测。
4. **Core Unit Tests (TSan)**：并发流水线、异步工作线程与缓冲数据竞争检测。
5. **ARM64 (RK3399 NEON) Cross-Compile**：`aarch64-linux-gnu-g++` 交叉编译 + QEMU NEON 烟雾测试。
6. **ROS 2 Jazzy Build, Test & Lint**：完整 `colcon build`、`colcon test` 与 `ament_{cpplint,flake8,pep257,lint_cmake,copyright,xmllint}`。
7. **Static Analysis (clang-tidy)**：基于 `.clang-tidy` 对全部核心 `.cpp` 强制拦截 `use-after-move`、悬空句柄、死循环与隐式容器拷贝。

### 提 PR 前本地快速自检
```bash
# 1. 快速静态检查（无 ROS 也可跑）
bash ./tools/check_lint.sh

# 2. YAML 与 C++ 参数声明一致性校验
PYTHONPATH=. python3 -B test/test_config_consistency.py -v

# 3. 独立核心构建 + 回归测试（顺序执行避免并发调度抖动）
cmake -S . -B build -DSLOC_BUILD_ROS=OFF -DBUILD_TESTING=ON -DSCAN_SLAM_WERROR=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```
