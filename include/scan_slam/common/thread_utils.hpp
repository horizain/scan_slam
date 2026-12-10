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
// thread_utils.hpp —— 轻量跨平台线程命名与 CPU 计时原语（零 ROS 依赖）
//
// · Linux 线程命名：pthread_setname_np / pthread_getname_np（自动截断至 15 字符）
// · Linux 线程 CPU 计时：clock_gettime(CLOCK_THREAD_CPUTIME_ID) 精确度量当前线程
//   实际消耗的 CPU 时间（不含睡眠与锁等待），便于诊断输出与算力监控。
// ============================================================================
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>

namespace sloc
{

inline constexpr std::size_t kMaxOsThreadNameLen = 15;

// 设置当前 OS 线程名（超长自动截断至 15 字节；空名忽略）
inline bool set_current_thread_name(std::string_view name)
{
  if (name.empty()) {
    return false;
  }
#if defined(__linux__)
  char buf[kMaxOsThreadNameLen + 1];
  const std::size_t n = std::min(name.size(), kMaxOsThreadNameLen);
  std::memcpy(buf, name.data(), n);
  buf[n] = '\0';
  return pthread_setname_np(pthread_self(), buf) == 0;
#else
  (void)name;
  return false;
#endif
}

// 读取当前 OS 线程名（非 Linux 返回空串）
inline std::string get_current_thread_name()
{
#if defined(__linux__)
  char buf[kMaxOsThreadNameLen + 1];
  std::memset(buf, 0, sizeof(buf));
  if (pthread_getname_np(pthread_self(), buf, sizeof(buf)) == 0) {
    return std::string(buf);
  }
#endif
  return {};
}

// 读取当前线程累计消耗的 CPU 时间 (ms)；非 Linux 回退单调墙钟
inline double thread_cpu_time_ms()
{
#if defined(__linux__)
  struct timespec ts {};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
    return static_cast<double>(ts.tv_sec) * 1e3 +
           static_cast<double>(ts.tv_nsec) * 1e-6;
  }
#endif
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::milli>(now).count();
}

// 轻量线程级 CPU 计时器（基于 CLOCK_THREAD_CPUTIME_ID，剔除睡眠与阻塞等待）
class ThreadCpuTimer
{
public:
  ThreadCpuTimer()
  : start_ms_(thread_cpu_time_ms()) {}

  double elapsed_ms() const
  {
    const double dt = thread_cpu_time_ms() - start_ms_;
    return dt > 0.0 ? dt : 0.0;
  }

private:
  double start_ms_{0.0};
};

// RAII 作用域线程名：进入作用域时切换 OS 线程名，离开时自动恢复原名
class ScopedThreadName
{
public:
  explicit ScopedThreadName(std::string_view name)
  {
    if (name.empty()) {
      return;
    }
    prev_name_ = get_current_thread_name();
    if (!prev_name_.empty() && prev_name_ != name) {
      active_ = set_current_thread_name(name);
    } else if (prev_name_.empty()) {
      active_ = set_current_thread_name(name);
    }
  }

  ~ScopedThreadName()
  {
    if (active_ && !prev_name_.empty()) {
      (void)set_current_thread_name(prev_name_);
    }
  }

  ScopedThreadName(const ScopedThreadName &) = delete;
  ScopedThreadName & operator=(const ScopedThreadName &) = delete;

private:
  std::string prev_name_;
  bool active_{false};
};

// 锁定当前进程全部已映射及后续分配内存至物理 RAM，消除运行期主缺页 (pgmajfault) 尖刺
// 依赖 CAP_IPC_LOCK 或 LimitMEMLOCK=infinity；无权限时安全返回 false 并写入 err_out
inline bool lock_process_memory(std::string * err_out = nullptr)
{
#if defined(__linux__)
  if (::mlockall(MCL_CURRENT | MCL_FUTURE) == 0) {
    return true;
  }
  if (err_out != nullptr) {
    *err_out = std::strerror(errno);
  }
  return false;
#else
  if (err_out != nullptr) {
    *err_out = "unsupported platform";
  }
  return false;
#endif
}

// 将当前线程调度策略设为 SCHED_FIFO（优先级安全钳位至 [1, 80]，低于内核关键线程）
// 依赖 CAP_SYS_NICE；priority <= 0 或无权限时安全返回 false
inline bool set_current_thread_sched_fifo(int priority, std::string * err_out = nullptr)
{
  if (priority <= 0) {
    if (err_out != nullptr) {
      *err_out = "priority must be > 0";
    }
    return false;
  }
#if defined(__linux__)
  const int pmin = std::max(1, ::sched_get_priority_min(SCHED_FIFO));
  const int pmax = std::min(80, ::sched_get_priority_max(SCHED_FIFO));
  struct sched_param sp {};
  sp.sched_priority = std::clamp(priority, pmin, pmax);
  const int rc = ::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &sp);
  if (rc == 0) {
    return true;
  }
  if (err_out != nullptr) {
    *err_out = std::strerror(rc);
  }
  return false;
#else
  (void)priority;
  if (err_out != nullptr) {
    *err_out = "unsupported platform";
  }
  return false;
#endif
}

// RAII 作用域 SCHED_FIFO 实时优先级：仅在作用域内提升当前线程，离开时自动恢复原策略
// 防止 MultiThreadedExecutor 复用线程时把 SCHED_FIFO 泄漏到 LoadMap 等非实时回调
class ScopedRealtimePriority
{
public:
  explicit ScopedRealtimePriority(int priority, std::string * err_out = nullptr)
  {
    if (priority <= 0) {
      return;
    }
#if defined(__linux__)
    if (::pthread_getschedparam(::pthread_self(), &prev_policy_, &prev_param_) != 0) {
      if (err_out != nullptr) {
        *err_out = "pthread_getschedparam failed";
      }
      return;
    }
    if (set_current_thread_sched_fifo(priority, err_out)) {
      active_ = true;
    }
#else
    (void)priority;
    if (err_out != nullptr) {
      *err_out = "unsupported platform";
    }
#endif
  }

  ~ScopedRealtimePriority()
  {
#if defined(__linux__)
    if (active_) {
      (void)::pthread_setschedparam(::pthread_self(), prev_policy_, &prev_param_);
    }
#endif
  }

  bool active() const {return active_;}

  ScopedRealtimePriority(const ScopedRealtimePriority &) = delete;
  ScopedRealtimePriority & operator=(const ScopedRealtimePriority &) = delete;

private:
#if defined(__linux__)
  int prev_policy_{SCHED_OTHER};
  struct sched_param prev_param_{};
#endif
  bool active_{false};
};

}  // namespace sloc
