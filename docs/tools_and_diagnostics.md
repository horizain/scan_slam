# 离线诊断、标定与 1:1 复现工具链指南

`scan_slam` 在 `tools/` 目录下提供了一套完整的无 ROS 2 依赖运维工具链，覆盖**在线控制、无损录制体检、黑匣子事故复盘、产线标定、地图退化区预分析、数据集回放与 cgroup v2 资源治理**。

---

## 一、工具全景总览

| 工具脚本 | 主要用途 | 输入 | 输出 |
| :--- | :--- | :--- | :--- |
| `tools/scan_slam_ctl.py` | UDS 旁路控制 CLI & curses TUI 仪表盘 | 活跃 UDS Socket | 实时面板 / JSON / 控制回执（详见 [CLI/TUI 手册](cli_tui_guide.md)） |
| `tools/inspect_recording.py` | `SLOCRAW1` 录制校验、**硬件/软件归因体检（`sensor_health`）**与在线 vs 回放逐帧 Diff | `.slocraw` / `.slocraw.gz` | 体检报告 / JSON / CSV / Diff JSON |
| `tools/inspect_blackbox.py` | `SLOCBB03` 黑匣子事故包校验、2×2 诊断出图、导出可回放数据流 | `.slocbb` | 摘要 / 2×2 PNG / CSV / `.slocraw` / `.slocds` |
| `tools/calibrate_extrinsics_and_odom.py` | 产线 2D 雷达外参与里程计线/角尺度一键标定与 PASS/FAIL 门禁 | 同步运动对 CSV | JSON 标定证书 + `site_override.yaml` |
| `tools/analyze_map_zones.py` | 基于 Fisher 信息矩阵特征值比值的地图退化区离线分析 | ROS 地图 `.yaml` | `zones.json` + 可选退化预览 PNG |
| `tools/bag_to_slocds.py` | 将 ROS 1 (`.bag`) 或 ROS 2 (`.db3` / `.mcap`) 转换为 `.slocds` | ROS bag | `.slocds` + 可选 TUM GT |
| `tools/eval_public_datasets.py` | 公开数据集（Intel / MIT CSAIL / ACES / FR079）离线建图评估与 CI 门禁 | 公开/本地数据集 | Markdown / JSON 评测报告 |
| `tools/eval_lidar_intensity.py` | 2D 激光反射强度信噪比离线盲测（决定是否开启 `use_intensity_*`） | 含 `INTENSITY` 的 `.slocds` | 盲测报告 JSON |
| `tools/run_acceptance_drill.py` | 生产出厂验收与连续耐力压测演练 | `scan_*_benchmark` 可执行文件 | 验收报告 JSON |
| `tools/setup_cgroup_v2.sh` | 在 Linux / RK3399 上配置 cgroup v2 CPU 与 cpuset 委派以启用硬限流 | `--check` / `--user` / `--service` | systemd drop-in / 权限检查 |
| `tools/check_lint.sh` | 推送前本地一键格式化（`clang-format`）与静态 Lint 检查 | 仓库源码 | 零 ROS / ament lint 结果 |

---

## 二、无损录制体检与 1:1 离线自动 Diff（`inspect_recording.py`）

`MapperPipeline` 默认开启 `auto_record_enabled: true` 且 `auto_record_max_file_mb: 0`（单次建图不中途轮转压缩，消除录制队列背压），产物为逐帧带 IEEE CRC32 校验的 `SLOCRAW1` 文件。

### 2.1 一键体检与软硬件归因（`sensor_health`）

```bash
# 终端查看录制完整性、帧间隔异常、队列丢包、告警统计与 sensor_health 软硬件归因
python3 tools/inspect_recording.py /var/log/scan_mapper/recordings/run.slocraw

# 同时导出结构化 JSON 摘要与在线算法逐帧时间线 CSV
python3 tools/inspect_recording.py /tmp/run.slocraw \
  --json-out /tmp/summary.json \
  --csv-out /tmp/online_algo.csv
```

`sensor_health` 自动核算以下关键体检项，帮助把**硬件/标定问题**与**软件算力瓶颈**直接剥离：
- **直行偏航率（`straight_yaw_bias_deg_per_100m`）**：识别左右轮径差、胎压不均导致的开环直行缓慢偏航（建议硬件准入红线 `< 1° / 100 m`）。
- **左右转对称性**：对比左转与右转角速度比例，捕获底盘机械/编码器不对称。
- **时间同步互相关滞后（`time_sync_lag_ms`）**：计算 `ω_odom / ω_imu` 与 `ω_scan` 的互相关峰值偏移，直接拦截时钟不同步或驱动延迟（建议 `≤ 10 ms`）。
- **IMU 总航向差与归因提示（`attribution_hints`）**：结合 `scan_dt` 异常、`worker_dropped` 与三源一致性自动输出排查建议。

### 2.2 离线 1:1 回放与新旧算法逐帧自动 Diff

```bash
# 1. 建图离线 1:1 回放（--sync 消除后台异步调度差异，复现算法确定性上限）
./build/scan_mapper_dataset_eval \
  --input /tmp/run.slocraw \
  --sync \
  --algo-csv /tmp/replay_map.csv \
  --map-out /tmp/replay_map

# 2. 对比车端在线结果与离线新算法结果
python3 tools/inspect_recording.py /tmp/run.slocraw \
  --compare-csv /tmp/replay_map.csv \
  --diff-out /tmp/diff_map.json

# 定位离线 1:1 回放与 Diff：
./build/scan_localizer_dataset_eval \
  --input /tmp/bb.slocraw \
  --map /maps/warehouse.yaml \
  --algo-csv /tmp/replay_loc.csv
python3 tools/inspect_recording.py /tmp/bb.slocraw \
  --compare-csv /tmp/replay_loc.csv \
  --diff-out /tmp/diff_loc.json
```

### 2.3 实机时序模拟回放（`--realtime` / `--rate`）

离线极速回放往往以 10×–20× 倍速灌入数据，会导致异步闭环/全局重定位单槽被高频覆盖，无法真实反映实机 1× 实时调度与并发负载。`scan_mapper_dataset_eval` 与 `scan_localizer_dataset_eval` 现均支持**实机时序模拟回放**（基于零 ROS 的 `ReplayPacer`）：

```bash
# 1. 建图 1x 实机时序模拟回放 + 暴露 UDS Socket，另一终端可直接连 TUI 实时观测
./build/scan_mapper_dataset_eval \
  --input /tmp/run.slocraw \
  --profile pro \
  --realtime \
  --control-sock /tmp/scan_slam_mapper.sock \
  --enable-governor \
  --json-out /tmp/realtime_eval.json

# 另一终端实时挂载 TUI 观察 MatchTrd/WorkTrd 火花图、worker_dropped 与 CPU/Temp：
python3 tools/scan_slam_ctl.py -m

# 2. 2x 倍速压测 + 模拟 ROS 2 SensorDataQoS (KeepLast(1)) 过载掉帧
./build/scan_mapper_dataset_eval --input /tmp/run.slocraw --rate 2.0 --drop-late

# 3. 定位 1x 实机时序模拟（按真实时间戳交错推进 Odom/IMU/Scan，自动启用异步全局重定位）
./build/scan_localizer_dataset_eval \
  --input /tmp/bb.slocraw \
  --map /maps/warehouse.yaml \
  --realtime \
  --control-sock /tmp/scan_slam_localizer.sock \
  --summary-json /tmp/loc_rt.json
```

新增回放选项与指标说明：
- `--realtime` / `--rate <mult>`：`1.0` 为 1× 实机实时速率，`2.0` 为 2× 倍速，`0.5` 为慢放，`<= 0` 保持默认极速模式。
- `--max-gap-s <sec>`：异常时间戳断层/暂停钳位上限（默认 `2.0 s`），防止录制暂停导致回放卡死。
- `--drop-late`：模拟实机 `KeepLast(1)` 队列语义——当前端处理滞后超过下一帧到达时刻时丢弃过期扫描并计入 `dropped_late_scans`。
- `--control-sock <path>` / `--enable-governor`：在回放进程中挂载 UDS 控制面与资源治理器，实现与实机一致的在线观测与降载模拟。
- 汇总输出新增 `worker_dropped`、`playback_rate`、`realtime_sim`、`pacing_overruns`、`pacing_max_lag_ms`、`pacing_mean_lag_ms`、`dropped_late_scans`。

---

## 三、黑匣子事故复盘（`inspect_blackbox.py`）

当定位失锁、异常跳变或通过 `scan_slam_ctl.py blackbox-trigger` 手动触发时，系统落盘自描述 `SLOCBB03` 事故包（包含触发前/后窗口原始传感器、地图指纹、故障事件、6 维整机健康与 Top-N 外部进程快照，尾部带 CRC32）。

```bash
# 1. 板端零依赖快速校验 CRC32 并打印故障摘要与 GateFlag 拒因统计
python3 tools/inspect_blackbox.py /var/log/scan_localizer/blackbox/bb_*.slocbb

# 2. 仅校验文件完整性（适合巡检脚本）
python3 tools/inspect_blackbox.py fault.slocbb --verify-only

# 3. 电脑端生成 2×2 诊断图（轨迹/得分与内点率/耗时/触发帧激光叠图）并导出 CSV
python3 tools/inspect_blackbox.py fault.slocbb \
  --map /maps/warehouse.yaml \
  --csv /tmp/diag.csv \
  --export-faults /tmp/faults.csv \
  --plot /tmp/diag_2x2.png

# 4. 无损导出为 SLOCRAW1 或 .slocds，直接喂给 scan_localizer_dataset_eval 复现
python3 tools/inspect_blackbox.py fault.slocbb --export-slocraw /tmp/bb.slocraw
python3 tools/inspect_blackbox.py fault.slocbb --export-slocds /tmp/bb.slocds
```

---

## 四、产线标定与地图退化区预分析

### 4.1 产线外参 + 里程计标定（`calibrate_extrinsics_and_odom.py`）

完整工位操作流程请参见 [产线外参标定与出厂验收 SOP](production_calibration_sop.md)。核心命令：

```bash
python3 tools/calibrate_extrinsics_and_odom.py \
  --csv /tmp/calib_pairs.csv \
  --sn AGV-2026-0042 \
  --nominal-x 0.25 --nominal-y 0.0 --nominal-theta 0.0 \
  --output-json /tmp/AGV-2026-0042_cert.json \
  --output-yaml /tmp/AGV-2026-0042_site_override.yaml
```

自动执行硬性机械公差门禁（`|Δxy| > 20 mm`、`|Δθ| > 1.5°` 或轮径尺度偏差 `> 3%` 直接 `FAIL` 退回返工），通过后自动产出“一机一档”覆写配置。

### 4.2 离线地图退化区分析（`analyze_map_zones.py`）

对建好的静态地图做全局射线模拟与 Fisher 信息矩阵特征值比值（`λ_min / λ_max`）分析，自动圈定长走廊等几何退化区域并生成 `zones.json`，供 `LocalizerNode` 运行期加载：

```bash
python3 tools/analyze_map_zones.py /maps/warehouse.yaml \
  --output /maps/warehouse.zones.json \
  --preview-png /tmp/warehouse_zones.png \
  --step-m 0.5 --range-max 12.0 --ratio-thresh 0.08 --min-length-m 6.0
```

---

## 五、公开数据集评估、反射强度盲测与出厂耐力演练

```bash
# 1. ROS bag 转 .slocds（支持 ROS 1 .bag 与 ROS 2 .db3/.mcap）
python3 tools/bag_to_slocds.py /data/run_bag /tmp/run.slocds --with-intensity

# 2. 激光反射强度信噪比离线盲测（判断雷达强度通道是否适合开启 use_intensity_frontend / use_intensity_loop）
python3 tools/eval_lidar_intensity.py --slocds /tmp/run.slocds --json-out /tmp/intensity_report.json
# 或运行内置合成盲测基准：
python3 tools/eval_lidar_intensity.py --demo-synthetic

# 3. 公开数据集（Intel / MIT CSAIL / ACES / FR079）离线建图回归评估
# --ci-gate 要求实际匹配的参考关系或轨迹点达到 --min-coverage（默认 0.95）。
# 使用 --input 时同时提供 --relations 和 --max-rel-trans，或 --gt-tum 和 --max-ate-rmse。
# 截断输入时请选用同一时间段的参考数据。没有有效真值、ATE 少于两点或指标非有限均失败。
python3 tools/eval_public_datasets.py \
  --eval-bin ./build/scan_mapper_dataset_eval \
  --datasets intel,mit_csail \
  --profile pro \
  --report-md /tmp/public_eval.md \
  --ci-gate

# 4. 生产出厂连续耐力压测（默认 --quick，生产验收加 --full）
python3 tools/run_acceptance_drill.py \
  --binary ./build/scan_slam_benchmark \
  --mapper-binary ./build/scan_mapper_benchmark \
  --repeat 3 \
  --output-json /tmp/acceptance.json
```

---

## 六、Linux cgroup v2 授权与代码提交前 Lint

线程池只移动同一资源域内的线程。启动方需先让进程位于 `GovernorConfig::cgroup_root` 对应的线程域，默认路径为 `/sys/fs/cgroup/robot_governor`。委派目录权限或添加 systemd 的 `Delegate=` 并不会自动移动进程。已有的 memory 或 io 子树委派可能阻止切换至 threaded，建议使用独立的 CPU 线程域。治理器不会关闭已有控制器或迁移整个进程。配置或入池失败时仍尝试设置线程亲和性和 nice。每次治理采样都读取各池的 `cgroup.threads`。只有存在受管线程且全部归属正确时，`cgroup_active` 才为真。迁出线程在下一周期重试，TID 复用通过启动时间识别。

```bash
# 检查并配置 cgroup v2 CPU 与 cpuset 委派（解锁 ResourceGovernor 硬限流）
./tools/setup_cgroup_v2.sh --check
sudo ./tools/setup_cgroup_v2.sh --user "$USER"
# 或为 systemd 服务安装 Delegate=cpu cpuset drop-in：
sudo ./tools/setup_cgroup_v2.sh --service scan_slam.service

# 提交 PR 前本地静态检查与自动格式化
bash ./tools/check_lint.sh --format
# 安装为本地 git pre-push 钩子：
bash ./tools/check_lint.sh --install-hook
```
