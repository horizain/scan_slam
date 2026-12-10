# robot-rt-tuning（量产系统底座实时围栏包）

`robot-rt-tuning` 是与 `scan_slam` 配套的系统底座 `.deb` 包（`Architecture: all`），用于在产线/现场一键固化 Linux OS 隔离围栏，避免定位主线程被外部进程、硬件中断、动态降频或 `apt-daily` 磁盘 I/O 抢占。

## 包含内容

1. **反选式 `systemd` 核隔离（`/etc/systemd/system.conf.d/10-robot-cpu-affinity.conf`）**
   - 根据板卡在线核心拓扑自动推导定位独占核与系统核：
     - `lite` 挡位：定位独占 `[2, 3]`，其余在线核心（如 RK3399 的 `0,1,4,5` 或 RK3588 的 `0,1,4,5,6,7`）归系统与其他业务服务使用。
     - `pro` 挡位：定位独占 `[2, 4]`（1 大 + 1 小），其余在线核心归系统使用；若部署在 4 核板（无 CPU 4）则自动安全回退至 `[2, 3]`。
2. **硬件中断与网卡 RPS 隔离（`robot-rt-tuning.service` -> `apply_runtime.sh`）**
   - 安装时关闭 `irqbalance`；每次开机在 `scan-localizer.service` 启动前，将可迁移的 `/proc/irq/*/smp_affinity_list` 与 `/sys/class/net/*/queues/rx-*/rps_cpus` 统一固定到管家小核 `CPU 0-1`。
3. **调频锁定与 cgroup v2 托管**
   - 将 CPU 调频策略锁定为 `performance`，并自动初始化 `/sys/fs/cgroup/robot_governor` 供 `ResourceGovernor` 使用。
4. **定位服务模板（`scan-localizer.service`）与产线自检（`robot-rt-check`）**
   - 为 `scan-localizer.service` 授予 `CAP_SYS_NICE`、`CAP_SYS_RESOURCE`、`LimitNICE=-20`、`OOMScoreAdjust=-500` 及 `Delegate=cpu cpuset memory`。
   - 提供 `robot-rt-check` 命令一键核查 OS 围栏合规性，与 `scan_slam` 内置 `ResourceGovernor` 运行时审计形成闭环。

## 打包与部署

```bash
# 1. 在任意 Ubuntu/Debian 开发机或 CI 上打包（无架构依赖，产物为 all.deb）
./packaging/build_rt_tuning_deb.sh

# 2. 在目标板（RK3399 / RK3588 / 树莓派4 / x86 工控机）安装
sudo apt install ./robot-rt-tuning_*.deb

# 3. 如需切换 Pro 挡位（默认 lite）
sudo sed -i 's/^ROBOT_PROFILE=.*/ROBOT_PROFILE=pro/' /etc/default/robot-rt-tuning
sudo /usr/local/lib/robot-rt-tuning/apply_profile.sh

# 4. 重启一次使 PID 1 的全局 CPUAffinity 生效，并执行产线自检
sudo reboot
robot-rt-check
```
