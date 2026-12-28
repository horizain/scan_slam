# `scan_slam_ctl` CLI / TUI 现场运维与控制手册

`tools/scan_slam_ctl.py` 是 `scan_slam` 内置的**零第三方依赖、零 ROS 2 依赖**旁路控制工具，直接通过本机 Unix Domain Socket（UDS，默认权限 `0600`）以单行 JSON-Line 协议与运行中的 `scan_localizer_node` 或 `scan_mapper_node` 通信。即使在无 ROS 环境、SSH 弱网终端或机器人板端（RK3399 / RK3588）上，也可开箱即用。

---

## 一、快速上手

```bash
# 1. 无参启动：自动探测活跃 Socket 并进入交互式 curses TUI（无 TTY 时自动降级为编号菜单）
python3 tools/scan_slam_ctl.py

# 2. 按节点角色直接连接
python3 tools/scan_slam_ctl.py -m              # 连接建图节点（Mapper）进入 TUI
python3 tools/scan_slam_ctl.py -l              # 连接定位节点（Localizer）进入 TUI

# 3. 一键巡检本机所有活跃节点
python3 tools/scan_slam_ctl.py nodes -P

# 4. 人类可读面板与持续监控（watch 模式）
python3 tools/scan_slam_ctl.py -m -P status
python3 tools/scan_slam_ctl.py -m -P -w --refresh 0.5 status

# 5. 默认纯 JSON 输出（100% 兼容脚本与 jq 管道）
python3 tools/scan_slam_ctl.py -l status | jq '.state, .match_cpu_ms'
```

---

## 二、Socket 自动探测与角色识别机制

当未显式传入 `--sock` 时，`scan_slam_ctl.py` 按以下优先级自动定位目标 UDS 套接字：

1. **命令行显式指定**：`--sock /path/to/custom.sock`（最高优先级）。
2. **环境变量覆盖**：
   - `SLOC_LOCALIZER_CONTROL_SOCKET`（定位节点）
   - `SLOC_MAPPER_CONTROL_SOCKET`（建图节点）
   - `SLOC_CONTROL_SOCKET`（通用回退）
3. **标准候选路径与通配扫描**：
   - `/tmp/scan_slam_localizer.sock`、`/tmp/scan_slam_mapper.sock`
   - `/opt/scan-slam/control/localizer.sock`、`/opt/scan-slam/control/mapper.sock`
   - `/run/scan_slam/localizer.sock`、`/run/scan_slam/mapper.sock`
   - 以及上述三个目录下的 `*.sock` 通配文件。
4. **角色自动识别**：
   - 先根据 Socket 文件名是否包含 `mapper` / `localizer` 推断初始角色；
   - 收到 `status` 响应后，自动根据响应字段二次精准判定（含 `num_keyframes` / `num_finished_submaps` 识别为 `MAPPER`，含 `fine_on` / `active_zones` 识别为 `LOCALIZER`）。

> **提示**：同时运行定位与建图节点，或通过 `-t auto` 进入 TUI 时，按 **`Tab`** 键可在所有已发现的节点 Socket 间一键切换，并自动清空旧节点的趋势火花图历史。

---

## 三、交互式 TUI 仪表盘详解

### 3.1 响应式布局与终端兼容性

- **宽屏双栏卡片布局（终端宽度 ≥ 92 列且高度 ≥ 10 行）**：左侧展示 `SLAM (MAPPER / LOCALIZER)` 核心状态、位姿、耗时与趋势火花图；右侧展示 `Recording & System` 录制状态、告警统计、Governor CPU/温度阈值进度条与系统资源压力。
- **窄屏自动堆叠布局（< 92 列）**：自动切换为单列纵向排版，保证小屏 SSH 窗口不截断、不崩溃。
- **字符集自适应**：检测终端编码为 UTF-8 时使用 `┌─┐│└┘` 框线、`█░` 进度条与 `▁▂▃▄▅▆▇█` 火花图；非 UTF-8 终端自动回退至 ASCII（`+-|`、`#-`、`._-:=+*#`）。
- **无 TTY / 无 curses 自动降级**：在管道、CI 或极简串口终端中（或显式指定 `--plain`），自动降级为功能对等的编号交互菜单（`[1]Status ... [0]Switch Node [q]Quit`）。

### 3.2 Tab 1：Overview（实时概览与趋势火花图）

#### 建图模式（Mapper）

![Mapper TUI 宽屏双栏卡片视图](images/tui_overview_mapper.png)

- **左侧 `SLAM (MAPPER)` 卡片**：
  - `Pose`：当前 `map` 系位姿 `(x, y)` 与航向角（度）。
  - `Graph`：关键帧数 `kf`、已冻结子图数 `submaps`、局部闭环数 `loops` 与全局闭环数 `G`。
  - `Match / Loop`：前端单帧匹配 CPU 耗时与后台异步闭环单次耗时（ms）。
  - `Worker`：异步闭环丢弃计数 `dropped`（`> 0` 自动黄字高亮，`≥ 10` 自动红字告警）。
  - `MatchTrd` / `WorkTrd`：最近 32 次采样的前端匹配与后台闭环耗时趋势火花图。
- **右侧 `Recording & System` 卡片**：
  - `Record`：录制状态（`REC` 绿字加粗 / `IDLE`）、已录扫描帧数 `scans` 与录制队列丢弃数 `drop`。
  - `Faults`：累计故障事件数与黑匣子落盘次数（`> 0` 黄字高亮）。
  - `CPU / Temp`：带绿/黄/红阈值变色的可视化进度条（CPU ≥ 65% 黄 / ≥ 85% 红；温度 ≥ 68°C 黄 / ≥ 80°C 红），以及当前降载档位 `shed` 与 Governor 状态 `state`。
  - `Memory / Load/PSI`：可用内存 `avail`、磁盘剩余空间 `disk`、1 分钟负载 `load`、Linux PSI `psi_c` 与内核唤醒抖动 `jit`。
  - `CPUTrd`：最近 32 次整机 CPU 趋势火花图。

#### 定位模式（Localizer）

![Localizer TUI 宽屏双栏卡片视图](images/tui_overview_localizer.png)

- **左侧 `SLAM (LOCALIZER)` 卡片**：
  - `State`：定位状态机（`TRACKING` 绿字、`DEGRADED` 黄字、`LOST`/`RELOCALIZING`/`UNINIT` 红字）与精修模式开关 `fine=ON/OFF`。
  - `Zones`：当前生效的语义区域 `active_zones` 与局部高精补丁 `patch`。
  - `Timing`：前端匹配耗时 `match` 与后台全局重定位耗时 `global`。
  - `GyroBias`：4D EKF 在线估计的陀螺仪零偏 `b_g`（rad/s）与异步丢任务计数。

### 3.3 Tab 2：Faults（告警流分级过滤与滚动）与 Tab 3：Sys-Procs（外部进程监控）

![TUI Faults 告警过滤与 Sys-Procs 进程视图](images/tui_faults_and_procs.png)

- **Tab 2（Faults）**：
  - 按最新时间倒序展示故障事件，按严重级别自动着色（`ERROR/CRITICAL/FATAL` 红字加粗、`WARN/WARNING` 黄字、`INFO` 默认）。
  - 按 **`v`** 键循环切换过滤级别：`ALL` → `WARN+` → `ERROR+`。
  - 按 **`↑`/`↓`** 或 **`j`/`k`** 翻页滚动历史告警，标题行实时显示当前窗口区间 `[1-6/14]`。
- **Tab 3（Sys-Procs）**：
  - 展示资源治理器最近一次整机健康抓拍的 Top CPU 与 Top Memory 进程列表（带 8 格 CPU 占比进度条）。
  - 按 **`f`** 键可向节点下发 `{"cmd":"sys_procs","refresh":true}`，立即触发一次按需 `/proc` 全系统扫描。
  - 处于 Linux 不可中断睡眠态 **`[D]`** 的阻塞线程（常见于磁盘/存储 I/O 卡顿）自动标红加粗。

### 3.4 帮助浮窗与快捷键总表

![TUI 快捷键帮助浮窗与 CLI 人类可读模式](images/tui_help_and_cli_pretty.png)

| 快捷键 | 适用范围 | 功能说明 |
| :--- | :--- | :--- |
| `1` / `2` / `3` | 全局 | 切换视图页签：`Overview` / `Faults` / `Sys-Procs` |
| `Tab` | 全局 | 重新扫描并轮换当前连接的 `scan_slam` UDS Socket |
| `Space` | 全局 | 暂停 / 恢复定时自动刷新（顶栏显示 `[PAUSED]`） |
| `+` / `-` | 全局 | 按 `0.2s` 步长调慢 / 调快刷新间隔（范围 `0.2s–5.0s`） |
| `f` | 全局 | 立即手动刷新；在 Tab 3 时同时触发一次实时 `/proc` 外部进程扫描 |
| `v` | 全局 / Tab 2 | 循环切换告警过滤级别：`ALL` → `WARN+` → `ERROR+` |
| `↑`/`↓` 或 `j`/`k` | Tab 2 | 上下滚动告警事件列表 |
| `r` | 全局 | 启动 / 停止 `SLOCRAW1` 无损录制（启动时底部提示确认路径，默认带时间戳且 `max_mb=0` 不中途轮转） |
| `b` | 全局 | 手动触发一次 `SLOCBB03` 黑匣子事故快照落盘（可输入备注 `detail`） |
| `m` / `a` | Mapper | 保存全局地图（`.pgm` + `.yaml`）；`a` 额外开启 `auto_align: true` 主轴拉平 |
| `s` | Mapper | 保存 `.ssmap` 二进制建图会话（用于后续多会话续建） |
| `g` | Localizer | 触发一次后台 B&B 全局重定位 |
| `p` | Localizer | 交互式输入 `key=val` 热更新运行期参数（如 `fine_mode=true min_score=0.6`） |
| `?` / `h` / `Esc` | 全局 | 打开或关闭快捷键帮助浮窗 |
| `q` | 全局 | 退出 TUI |

> 底部状态栏会以 `[HH:MM:SS]` 时间戳 + 绿/红颜色回执展示每次操作的执行结果，长耗时操作（`save_map` / `save_session`）自动将 Socket 超时放宽至 ≥ 30 秒。

---

## 四、CLI 全量命令与选项参考

### 4.1 全局选项

| 选项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--sock PATH` | 自动探测 | 显式指定 UDS Socket 文件路径 |
| `-t, --target {auto,mapper,localizer}` | `auto` | 按节点角色自动探测 Socket |
| `-m, --mapper` | — | `--target mapper` 快捷方式 |
| `-l, --localizer` | — | `--target localizer` 快捷方式 |
| `--timeout SEC` | `5.0` | UDS 请求超时时间（秒） |
| `--refresh SEC` | `1.0` | TUI 与 `-w/--watch` 刷新间隔（秒，最小 `0.2`） |
| `--plain` | `false` | 强制使用无 curses 的纯文本编号菜单 |
| `-P, --pretty` | `false` | 将单次 CLI 输出渲染为人类可读面板（含进度条与 ANSI 配色；设 `NO_COLOR=1` 可禁色） |
| `-w, --watch` | `false` | 配合 `status` / `faults` / `sys-procs` 按 `--refresh` 周期清屏持续刷新 |

### 4.2 子命令一览

| 子命令 | 适用节点 | 典型示例 | 说明 |
| :--- | :--- | :--- | :--- |
| `tui`（或省略） | 通用 | `scan_slam_ctl.py -m --refresh 0.5` | 启动交互式 TUI 仪表盘 |
| `nodes` | 通用 | `scan_slam_ctl.py nodes -P` | 探测并探活本机全部 `scan_slam` UDS 节点 |
| `status` | 通用 | `scan_slam_ctl.py -m -P status` | 查询实时位姿、耗时、录制、告警与 Governor 健康状态 |
| `faults` | 通用 | `scan_slam_ctl.py -l -P faults` | 查询近期结构化告警事件列表 |
| `sys-procs` | 通用 | `scan_slam_ctl.py -m -P sys-procs --refresh` | 查询整机健康摘要与 Top-N 外部 CPU/内存进程（`--refresh` 强制重扫 `/proc`） |
| `record-start` | 通用 | `scan_slam_ctl.py -m record-start --out /tmp/run.slocraw` | 启动异步 `SLOCRAW1` 无损录制；省略 `--out` 自动生成带时间戳路径；支持 `--max-mb`（默认 `0` 不轮转）与 `--max-files`（默认 `5`） |
| `record-stop` | 通用 | `scan_slam_ctl.py -m record-stop` | 停止当前录制并刷新落盘 |
| `blackbox-trigger` | 通用 | `scan_slam_ctl.py -l blackbox-trigger --detail dock_slip` | 手动触发一次 `SLOCBB03` 黑匣子快照 |
| `save-map` | Mapper | `scan_slam_ctl.py -m save-map --out /tmp/f1 --align` | 结束待处理闭环并导出 `.pgm/.yaml`；`--align` 开启主轴拉平 |
| `save-session` | Mapper | `scan_slam_ctl.py -m save-session --out /tmp/f1.ssmap` | 保存二进制 `.ssmap` 多会话建图档案 |
| `export-patch` | Mapper | `scan_slam_ctl.py -m export-patch --roi 10,14,-2,2 --res 0.02 --margin 1.0` | 从建图会话导出局部 ROI 高分辨率补丁图 |
| `set` | Localizer | `scan_slam_ctl.py -l set fine_mode=true min_score=0.55` | 以 `key=value` 简写热更新运行期参数（自动解析 bool/int/float/str） |
| `set-param` | Localizer | `scan_slam_ctl.py -l set-param '{"scan_stack_frames":3}'` | 以原始 JSON 对象热更新运行期参数 |
| `relocalize` | Localizer | `scan_slam_ctl.py -l relocalize` | 触发异步 B&B 全局重定位 |
| `register-patch` | Localizer | `scan_slam_ctl.py -l register-patch --zone dock_a --yaml /maps/dock_a.yaml --sigma 0.08` | 为指定语义区域热注册高精局部补丁地图 |
| `clear-patches` | Localizer | `scan_slam_ctl.py -l clear-patches` | 清除所有已注册的局部补丁地图 |
| `raw` | 通用 | `scan_slam_ctl.py -m raw '{"cmd":"status"}'` | 直接向 UDS 发送原始 JSON 指令（便于调试与协议扩展） |

---

## 五、运行期热调参白名单（`set` / `set-param`）

`LocalizerPipeline` UDS 服务端（`src/localizer/localizer_pipeline_ipc.cpp`）支持在不重启节点的前提下安全热更新以下参数，服务端自动执行范围钳位并加锁同步生效配置：

| 参数键名 | 类型 | 服务端安全钳位范围 | 作用说明 |
| :--- | :--- | :--- | :--- |
| `fine_mode` | `bool` | `true` / `false` | 开关对接精修模式（收紧搜索窗、截断距离与内点率门限） |
| `min_score` | `float` | `[0.05, 0.99]` | 匹配得分准入门限 |
| `min_inlier_ratio` | `float` | `[0.05, 0.99]` | 激光内点比例准入门限 |
| `jump_edge_thresh_m` | `float` | `≥ 0.0` | 激光跳变边缘滤波阈值（m） |
| `max_grazing_angle_deg` | `float` | `[0.0, 89.5]` | 掠射角剔除上限（度） |
| `scan_stack_frames` | `int` | `[1, 8]` | 多帧激光叠加帧数 |
| `use_intensity_frontend` | `bool` | `true` / `false` | 前端是否启用激光反射强度辅助匹配 |

---

## 六、自动化脚本集成与退出码约定

- **退出码**：
  - `0`：指令执行成功（服务端返回 `"ok": true`），或 `nodes` / TUI 正常退出。
  - `1`：Socket 不可达、超时或服务端返回 `"ok": false`。
  - `2`：本地参数解析错误（如非法 JSON、`key=value` 格式错误或 ROI 坐标数量不为 4）。
- **默认输出路径模板**（省略 `--out` 时自动生成）：
  - 地图：`/tmp/scan_slam_map_<YYYYMMDD_HHMMSS>`
  - 会话：`/tmp/scan_slam_session_<YYYYMMDD_HHMMSS>.ssmap`
  - 录制：`/tmp/scan_slam_<role>_<YYYYMMDD_HHMMSS>.slocraw`
  - 局部补丁：`/tmp/scan_slam_patch_<YYYYMMDD_HHMMSS>`
- **运维脚本示例**：

```bash
# 建图结束自动化流水线：拉平存图 -> 停录 -> 立即跑软硬件归因体检
set -e
OUT_BASE="/data/maps/floor1_$(date +%Y%m%d_%H%M%S)"
python3 tools/scan_slam_ctl.py -m save-map --out "${OUT_BASE}" --align
python3 tools/scan_slam_ctl.py -m record-stop
LATEST_RAW=$(ls -t /var/log/scan_mapper/recordings/*.slocraw* | head -n 1)
python3 tools/inspect_recording.py "${LATEST_RAW}" --json-out "${OUT_BASE}_health.json"
```

---

## 七、常见排障

| 现象 | 常见原因 | 处理方式 |
| :--- | :--- | :--- |
| `Status: OFFLINE (socket error: Permission denied)` | UDS Socket 默认权限为 `0600`，当前用户与运行节点的用户不一致 | 切换到运行 `scan_slam` 的同一用户执行（如 `sudo -u robot python3 tools/scan_slam_ctl.py`） |
| `No active scan_slam UDS sockets found` | 节点未启用 `control_socket_path`（仅 `*_prod.yaml` 默认开启或自定义路径不在标准扫描目录） | 检查启动参数中的 `control_socket_path`，或显式传入 `--sock /path/to.sock` |
| 串口 / 非交互环境无法启动 curses | 缺少 TTY 或 `$TERM` 未设置 | 自动降级为编号菜单；也可直接加 `--plain` 或使用 `-P status` |
| 终端框线出现乱码 | 终端 `LANG` / `LC_ALL` 非 UTF-8 | 设置 `export LANG=C.UTF-8`，工具亦会自动检测并回退 ASCII 字符集 |

## cyber_sdp 建图模式

在运行新版 cyber_sdp 的机器人上使用节点控制端点 `/opt/scan-slam/control/mapping.sock`。
独立 Mapper 或 Localizer 不提供这个端点。使用 `-m status` 和 `-l status` 查看各自的算法状态。

```bash
scan_slam_ctl.py mapping status
scan_slam_ctl.py mapping save /data/maps/office  # 新建指定目录，继续建图
scan_slam_ctl.py mapping stop                    # 自动保存并切换到定位
scan_slam_ctl.py mapping start                   # 同一进程内从刚保存的会话续建
```

`save` 和 `stop` 都可以省略目录，默认在 `/data/maps/scan_slam` 下创建带时间戳的目录。
返回的 `last_saved` 指向最近一次成功保存的目录，包含地图、会话和位姿。
`mapping reset` 会直接丢弃内存中的进度并重新建图。仅在明确需要清图时使用。

### 使用存档定位

在停车、确认没有导航任务后，若仍在建图，先执行 `scan_slam_ctl.py mapping stop`。
随后用 `scan_slam_ctl.py mapping load /data/maps/office` 加载存档。默认使用存档位姿，
机器人位置有变时追加 `--pose X Y YAW`，以米和弧度给出当前在该地图中的位姿。
通过 `mapping status` 的 `active_archive` 核对加载目录，再用 `-l status` 检查跟踪状态。
`last_saved` 仅表示最近保存的目录，可能与当前加载目录不同。此时 `mapping start` 会从加载的会话续建。
